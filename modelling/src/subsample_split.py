"""Reduce HI-Small to about 750,000 transfers while preserving account histories.

Sampling individual transfers could leave gaps in an account's activity.
Instead, this script selects accounts called seeds and keeps every transfer
they sent or received from 1 to 10 September 2022. It also keeps every transfer
labelled as laundering in that window. Other accounts may appear only as
counterparties, so their histories can be incomplete.

Keeping all positives makes laundering more common in the sample. Each row
therefore carries a weight that estimates how many transfers it represents.
Selection uses labels from the entire window, so later activity can influence
which account histories enter training.

The default mode exports the sample without splitting it. The time mode tests
performance on later dates. The group mode tests performance across groups
of linked schemes. Both use the same transfers but assign them differently
to training, validation and test sets for preprocessing.

Input
    modelling/data/processed/hi_small_joined.parquet from join_sql.py.

Outputs
    Each mode writes to modelling/data/processed/sample/<mode>/ with accounts.parquet
    and report.txt. The default mode writes sample.parquet. The time and group
    modes write train.parquet, val.parquet and test.parquet. WRITE_CSV controls
    the additional transaction CSV files.

Run from the repository root
    uv run --locked python modelling/src/subsample_split.py
    uv run --locked python modelling/src/subsample_split.py time
    uv run --locked python modelling/src/subsample_split.py group
"""

import sys
import time
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa

# ==============================================================================
# Settings
# ==============================================================================
# "sample": one file, no split (default)
# "time"  : train 1-6 Sept, val 7 Sept, test 8-10 Sept (schemes moved whole to later split)
# "group" : keep scheme clusters and owner groups intact across splits.
SPLIT_MODE = sys.argv[1] if len(sys.argv) > 1 else "sample"
if SPLIT_MODE not in ("sample", "time", "group"):
    raise SystemExit(f"mode must be 'sample', 'time' or 'group', not {SPLIT_MODE!r}")

# Input and output paths
ROOT = Path(__file__).resolve().parents[1]
JOINED = ROOT / "data" / "processed" / "hi_small_joined.parquet"
OUT = ROOT / "data" / "processed" / "sample" / SPLIT_MODE  # separate folder per mode

# Account sampling targets an approximate row count because each draw selects a history.
TARGET_ROWS = 750_000
Q = 0.03  # share of clean accounts drawn (used only if TARGET_ROWS is None)
Q_MIN = 0.01  # below this, weighted metrics get too noisy
Q_OPTIONS = [0.0, 0.01, 0.02, 0.03, 0.05, 0.10]
SEED = "capstone-2026"  # Fixed across modes to reproduce the same account draw.
HUB_MIN_CPTY = 500  # accounts with this many counterparties are hubs

# Exclusive date boundaries for the observation window and temporal splits
DATA_END = "2022-09-11"

TRAIN_END = "2022-09-07"  # time mode only: train = 1-6 Sept
VAL_END = "2022-09-08"  # Validation covers 7 September, testing covers 8-10 September.

GROUP_FRACTIONS = (0.70, 0.15, 0.15)  # group mode: train / val / test

WRITE_CSV = True

# Break timestamp ties consistently when exporting transactions.
ORDER_KEY = (
    '"Timestamp", acct_from, acct_to, "Amount Paid", "Amount Received", '
    '"Payment Format", "Payment Currency", "Receiving Currency"'
)


def unif(expr):
    """Map a seeded identifier to a repeatable draw in [0, 1).

    The first 12 hexadecimal digits give a 48-bit integer. Dividing by 2**48
    gives the same draw for that identifier regardless of input row order.
    """
    return f"(CAST(('0x' || substr(md5({expr}), 1, 12)) AS UBIGINT) / 281474976710656.0)"


# ==============================================================================
# Setup
# ==============================================================================
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()
log_lines = []


def say(msg=""):
    """Write a line to the console and retain it for the sample report."""
    print(msg)
    log_lines.append(msg)


def step(msg):
    """Report progress for the current processing stage."""
    say(f"[{time.time() - t0:6.1f}s] {msg}")


con = duckdb.connect()


def scalar(sql):
    """Return the single value produced by an aggregate query."""
    return con.execute(sql).fetchone()[0]


# ==============================================================================
# 1. Observation window and truncated schemes
# ==============================================================================
# Regular background activity stops on 10 September. The remaining days
# contain a high proportion of laundering transfers from ongoing schemes.
# Including those days would change the estimated prevalence.
step("reading joined file, dropping 11-18 Sept residue...")
# Schemes still running after 10 Sept lose their later transfers to the residue
# cut. They stay in the data (truncated) and are flagged, because the agent's case
# reconstruction cannot be scored against their full pattern-file rows.
con.execute(f"""
    CREATE TABLE base AS
    SELECT
        *,
        CAST("From Bank" AS VARCHAR) || ':' || "Account"   AS acct_from,
        CAST("To Bank"   AS VARCHAR) || ':' || "Account.1" AS acct_to,
        COALESCE("Attempt ID" IN (
            SELECT DISTINCT "Attempt ID" FROM '{JOINED.as_posix()}'
            WHERE "Timestamp" >= TIMESTAMP '{DATA_END}' AND "Attempt ID" IS NOT NULL
        ), FALSE) AS scheme_truncated
    FROM '{JOINED.as_posix()}'
    WHERE "Timestamp" < TIMESTAMP '{DATA_END}'
""")
n_all = scalar(f"SELECT COUNT(*) FROM '{JOINED.as_posix()}'")
pos_all = scalar(f"""SELECT SUM("Is Laundering") FROM '{JOINED.as_posix()}'""")
n_base = scalar("SELECT COUNT(*) FROM base")
pos_base = scalar('SELECT SUM("Is Laundering") FROM base')
say(f"   joined file: {n_all:,} rows, {pos_all:,} positives")
say(
    f"   after residue drop: {n_base:,} rows, {pos_base:,} positives "
    f"({n_all - n_base:,} rows and {pos_all - pos_base:,} positives dropped)"
)

# ==============================================================================
# 2. Account profiles and seed selection
# ==============================================================================
# Select accounts to preserve each seed's history within the retained window.
# Eligible non-hubs touching laundering are always seeds. Other non-hubs are
# selected with probability Q. Exclude hubs from the draw because a single hub
# can dominate the sample. Counterparties may have only partial histories.
# Account key is bank + account number: 8 account numbers exist at two banks.
step("profiling accounts...")
# Count activity from both perspectives. A transfer from A to B contributes
# B to A's counterparties and A to B's. Repeated transfers count only once
# when determining how many distinct counterparties each account has.
con.execute("""
    CREATE TABLE ends AS
    SELECT acct_from AS acct, acct_to   AS cpty, "Is Laundering" AS lau FROM base
    UNION ALL
    SELECT acct_to   AS acct, acct_from AS cpty, "Is Laundering" AS lau FROM base
""")
con.execute(f"""
    CREATE TABLE acct AS
    SELECT
        acct,
        COUNT(*)                         AS appearances,
        COUNT(DISTINCT cpty)             AS n_cpty,
        MAX(lau)                         AS touches_laundering,
        COUNT(DISTINCT cpty) >= {HUB_MIN_CPTY} AS is_hub,
        -- reproducible uniform draw in [0, 1) per account
        {unif(f"acct || '{SEED}'")} AS u
    FROM ends
    GROUP BY acct
""")
con.execute("DROP TABLE ends")

n_acct = scalar("SELECT COUNT(*) FROM acct")
n_hub = scalar("SELECT COUNT(*) FROM acct WHERE is_hub")
n_lau = scalar("SELECT COUNT(*) FROM acct WHERE touches_laundering = 1 AND NOT is_hub")
n_lau_hub = scalar("SELECT COUNT(*) FROM acct WHERE touches_laundering = 1 AND is_hub")
hub_rows = scalar("SELECT SUM(appearances) FROM acct WHERE is_hub")
say(f"   accounts: {n_acct:,}")
say(
    f"   hubs (>= {HUB_MIN_CPTY} counterparties): {n_hub:,}, "
    f"{hub_rows:,} row-appearances"
)
say(
    f"   laundering accounts kept as seeds: {n_lau:,} "
    f"(+ {n_lau_hub} hubs touching laundering, not seeded)"
)


def in_side(side, q):
    """SQL: is this side's account a seed at fraction q?  side = 'f' or 't'."""
    return f"(NOT hub_{side} AND (lau_{side} = 1 OR u_{side} < {q}))"


def p_side(side, q):
    """SQL: probability this side's account was drawn as a seed."""
    return f"(CASE WHEN hub_{side} THEN 0.0 WHEN lau_{side} = 1 THEN 1.0 ELSE {q} END)"


con.execute("""
    CREATE TABLE rows AS
    SELECT b.*,
           f.is_hub AS hub_f, f.touches_laundering AS lau_f, f.u AS u_f,
           t.is_hub AS hub_t, t.touches_laundering AS lau_t, t.u AS u_t
    FROM base b
    JOIN acct f ON b.acct_from = f.acct
    JOIN acct t ON b.acct_to   = t.acct
""")
assert scalar("SELECT COUNT(*) FROM rows") == n_base, "account profile join changed row count"
con.execute("DROP TABLE base")


# ==============================================================================
# 3. Select the sampling fraction
# ==============================================================================
def size_at(q):
    """Count all retained rows and positives for a candidate seed fraction."""
    return con.execute(f"""
        SELECT COUNT(*), SUM("Is Laundering") FROM rows
        WHERE {in_side("f", q)} OR {in_side("t", q)} OR "Is Laundering" = 1
    """).fetchone()


base_rate = pos_base / n_base
# At Q = 0 the sample already includes all positive transfers and the full
# histories of non-hub accounts involved in them. This sets the minimum size.
floor_rows = size_at(0.0)[0]

if TARGET_ROWS is not None:
    step(f"finding Q for ~{TARGET_ROWS:,} rows...")
    if TARGET_ROWS <= floor_rows:
        raise SystemExit(
            f"TARGET_ROWS = {TARGET_ROWS:,} is at or below the floor of {floor_rows:,} rows "
            "(the full histories of the laundering accounts alone). Raise TARGET_ROWS."
        )
    # Each account keeps its draw as Q changes. Increasing Q can only add
    # accounts, so binary search can narrow the range around the target.
    lo, hi = 0.0, 1.0
    for _ in range(25):
        mid = (lo + hi) / 2
        if size_at(mid)[0] < TARGET_ROWS:
            lo = mid
        else:
            hi = mid
    Q = round(hi, 5)
    step(f"Q = {Q} gives {size_at(Q)[0]:,} rows")
    if Q < Q_MIN:
        say(
            f"   WARNING: Q = {Q} is below {Q_MIN}. Too few clean accounts are drawn and "
            "weighted metrics will be noisy. Raise TARGET_ROWS."
        )

step("size table for different Q...")
say("")
say(
    f"   {'Q':>7}  {'rows':>10}  {'positives':>9}  {'rate %':>7}  {'enrichment':>10}  {'% of data':>9}"
)
for q in sorted(set(Q_OPTIONS + [Q])):
    n, p = size_at(q)
    mark = "  <- chosen" if q == Q else ("  <- floor (not usable)" if q == 0 else "")
    say(
        f"   {q:>7.4f}  {n:>10,}  {p:>9,}  {100 * p / n:>7.3f}  {p / n / base_rate:>9.1f}x  "
        f"{100 * n / n_base:>8.1f}%{mark}"
    )
say(f"   full (residue dropped): {n_base:,} rows, {100 * base_rate:.4f}% laundering")
say("")

# ==============================================================================
# 4. Build sample
# ==============================================================================
# Keep transfers involving a seed and all positive transfers, even between hubs.
# For other transfers, inclusion requires at least one selected endpoint. A
# self-transfer has only one draw. Weight by inverse inclusion probability to
# estimate population metrics for reachable rows. Clean hub-to-hub transfers
# have zero inclusion probability and cannot be recovered through weighting.
step(f"building sample at Q = {Q} ...")
in_f, in_t = in_side("f", Q), in_side("t", Q)
p_f, p_t = p_side("f", Q), p_side("t", Q)

# For two different accounts, a negative transfer is missed only if neither
# account is selected. Subtract that probability from one to get incl_prob.
# A transfer with incl_prob = 0.1 represents ten transfers in weighted totals.
con.execute(f"""
    CREATE TABLE sample AS
    SELECT
        * EXCLUDE (hub_f, lau_f, u_f, hub_t, lau_t, u_t),
        CAST({in_f} AS TINYINT) AS seed_from,
        CAST({in_t} AS TINYINT) AS seed_to,
        CASE WHEN "Is Laundering" = 1 THEN 1.0
             WHEN acct_from = acct_to THEN {p_f}
             ELSE 1 - (1 - {p_f}) * (1 - {p_t}) END AS incl_prob
    FROM rows
    WHERE {in_f} OR {in_t} OR "Is Laundering" = 1
""")
con.execute("ALTER TABLE sample ADD COLUMN weight DOUBLE")
con.execute("UPDATE sample SET weight = 1.0 / incl_prob")

unreachable = scalar("""SELECT COUNT(*) FROM rows
                     WHERE hub_f AND hub_t AND "Is Laundering" = 0""")
n_s = scalar("SELECT COUNT(*) FROM sample")
pos_s = scalar('SELECT SUM("Is Laundering") FROM sample')
w_rows = scalar("SELECT SUM(weight) FROM sample")
w_rate = scalar('SELECT SUM(weight * "Is Laundering") / SUM(weight) FROM sample')
step(f"sample: {n_s:,} rows, {pos_s:,} positives")
con.execute("DROP TABLE rows")

# ==============================================================================
# 5. Split
# ==============================================================================
# Use dates for the primary holdout, moving a whole scheme to its latest split.
# For robustness, group schemes sharing accounts and keep each cluster together.
# Allocate groups with positives by cumulative positive counts and clean groups
# by reproducible draws. Random row splits could leak scheme information.
if SPLIT_MODE == "sample":
    step("no split (sample mode)...")
    con.execute(f"""
        CREATE TABLE split AS
        SELECT *, 'all' AS split FROM sample
        ORDER BY {ORDER_KEY}
    """)
    con.execute("DROP TABLE sample")

elif SPLIT_MODE == "time":
    # A scheme running from 6 to 8 September belongs entirely to test.
    # This keeps its early transfers out of training while preserving their
    # actual timestamps for later checks against the evaluation window.
    step("time split, schemes kept whole...")
    con.execute("""
        CREATE TABLE scheme_end AS
        SELECT "Attempt ID", MAX("Timestamp") AS last_ts, MIN("Timestamp") AS first_ts
        FROM sample WHERE "Attempt ID" IS NOT NULL
        GROUP BY 1
    """)
    SPLIT_OF = """CASE WHEN {c} < TIMESTAMP '%s' THEN 'train'
                       WHEN {c} < TIMESTAMP '%s' THEN 'val'
                       ELSE 'test' END""" % (TRAIN_END, VAL_END)
    con.execute(f"""
        CREATE TABLE split AS
        SELECT s.*,
               CASE WHEN e.last_ts IS NOT NULL THEN {SPLIT_OF.format(c="e.last_ts")}
                    ELSE {SPLIT_OF.format(c='s."Timestamp"')} END AS split,
               e."Attempt ID" IS NOT NULL
                 AND {SPLIT_OF.format(c="e.first_ts")} <> {SPLIT_OF.format(c="e.last_ts")}
                 AS scheme_moved
        FROM sample s
        LEFT JOIN scheme_end e ON s."Attempt ID" = e."Attempt ID"
        ORDER BY {ORDER_KEY}
    """)
    con.execute("DROP TABLE sample")
    moved = scalar('SELECT COUNT(DISTINCT "Attempt ID") FROM split WHERE scheme_moved')
    moved_rows = scalar(f"""SELECT COUNT(*) FROM split WHERE scheme_moved
                        AND split <> {SPLIT_OF.format(c='"Timestamp"')}""")

elif SPLIT_MODE == "group":
    step("group split: assigning scheme clusters and owner groups...")

    # Union-find connects each scheme to its participating accounts. If two
    # schemes share an account, they end up in the same cluster. This also
    # holds for indirect links through a third scheme.
    links = con.execute("""
        SELECT DISTINCT CAST("Attempt ID" AS BIGINT), acct_from, acct_to
        FROM sample WHERE "Attempt ID" IS NOT NULL
        ORDER BY 1, 2, 3
    """).fetchall()
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        # The smaller name always becomes the root, so a cluster's name is the
        # smallest member's name - the same whatever order the links arrive in.
        ra, rb = find(a), find(b)
        if ra != rb:
            ra, rb = min(ra, rb), max(ra, rb)
            parent[rb] = ra

    for att, a_f, a_t in links:
        node = f"scheme:{int(att)}"
        union(node, a_f)
        union(node, a_t)

    # Register both lookups so SQL can find a cluster by account or scheme ID.
    accts = sorted(k for k in parent if not k.startswith("scheme:"))
    atts = sorted(int(k.split(":")[1]) for k in parent if k.startswith("scheme:"))
    acct_cluster = pa.table({"acct": accts, "grp": ["cluster:" + find(k) for k in accts]})
    att_cluster = pa.table(
        {
            "att": pa.array(atts, type=pa.int64()),
            "grp": ["cluster:" + find(f"scheme:{a}") for a in atts],
        }
    )
    con.register("acct_cluster", acct_cluster)
    con.register("att_cluster", att_cluster)
    n_clusters = len(set(att_cluster.column("grp").to_pylist()))

    # Each transfer needs one group for splitting. A known scheme takes priority.
    # Otherwise the sender owns the row unless the receiver is the only seed.
    # The owner inherits its scheme cluster if it belongs to one.
    con.execute("""
        CREATE TABLE owned AS
        SELECT s.*,
               COALESCE(ac.grp, oc.grp,
                        'acct:' || CASE WHEN s.seed_from = 1 OR s.seed_to = 0
                                        THEN s.acct_from ELSE s.acct_to END) AS grp
        FROM sample s
        LEFT JOIN att_cluster ac ON CAST(s."Attempt ID" AS BIGINT) = ac.att
        LEFT JOIN acct_cluster oc
               ON oc.acct = CASE WHEN s.seed_from = 1 OR s.seed_to = 0
                                 THEN s.acct_from ELSE s.acct_to END
    """)
    con.execute("DROP TABLE sample")

    # Groups vary in size. Allocate groups containing positives by cumulative
    # positive count to approximate the target proportions without splitting
    # a group. Assign the remaining groups directly by their seeded draws.
    f_tr, f_va, _ = GROUP_FRACTIONS
    con.execute(f"""
        CREATE TABLE grp_split AS
        WITH g AS (
            SELECT grp, SUM("Is Laundering") AS pos,
                   {unif(f"grp || '{SEED}-split'")} AS u
            FROM owned GROUP BY grp
        ),
        lau AS (
            SELECT grp,
                   SUM(pos) OVER (ORDER BY u, grp ROWS UNBOUNDED PRECEDING)
                     / SUM(pos) OVER () AS cum
            FROM g WHERE pos > 0
        )
        SELECT grp, CASE WHEN cum <= {f_tr} THEN 'train'
                         WHEN cum <= {f_tr + f_va} THEN 'val' ELSE 'test' END AS split
        FROM lau
        UNION ALL
        SELECT grp, CASE WHEN u < {f_tr} THEN 'train'
                         WHEN u < {f_tr + f_va} THEN 'val' ELSE 'test' END
        FROM g WHERE pos = 0
    """)
    con.execute(f"""
        CREATE TABLE split AS
        SELECT o.*, gs.split
        FROM owned o JOIN grp_split gs USING (grp)
        ORDER BY {ORDER_KEY}
    """)
    con.execute("DROP TABLE owned")

    # An account can appear as a counterparty outside its own group. Measure
    # this overlap separately from overlap among known scheme participants.
    acct_multi = scalar("""
        SELECT COUNT(*) FROM (
            SELECT a, COUNT(DISTINCT split) AS k FROM (
                SELECT acct_from AS a, split FROM split WHERE seed_from = 1
                UNION ALL SELECT acct_to, split FROM split WHERE seed_to = 1)
            GROUP BY a) WHERE k > 1
    """)
    lau_acct_multi = scalar("""
        SELECT COUNT(*) FROM (
            SELECT a, COUNT(DISTINCT split) AS k FROM (
                SELECT acct_from AS a, split FROM split WHERE "Attempt ID" IS NOT NULL
                UNION ALL SELECT acct_to, split FROM split WHERE "Attempt ID" IS NOT NULL)
            GROUP BY a) WHERE k > 1
    """)

# ==============================================================================
# 6. Report
# ==============================================================================
# Interpret the results with three limitations in mind.
# - Seed selection uses labels across the full window. Future positives can
#   influence which account histories enter training, even with a time split.
# - Large weights on rare sampled rows can increase precision variance.
# - Ten synthetic days cannot establish robustness to long-term distribution drift.
say("")
say("================ SAMPLE REPORT ================")
say(f"Q = {Q}, seed = '{SEED}', hub threshold = {HUB_MIN_CPTY} counterparties")
say(f"rows: {n_s:,}  ({100 * n_s / n_base:.1f}% of {n_base:,})")
say(f"positives: {pos_s:,} of {pos_base:,}  (retention {pos_s / pos_base:.4f}, must be 1.0000)")
say(
    f"sample laundering rate: {100 * pos_s / n_s:.3f}%  vs full {100 * base_rate:.4f}%  "
    f"-> {pos_s / n_s / base_rate:.1f}x enriched"
)
say(f"WEIGHTED rate: {100 * w_rate:.4f}%   (should be close to {100 * base_rate:.4f}%)")
say(f"weighted row total: {w_rows:,.0f}   (should be close to {n_base - unreachable:,})")
say(
    f"clean hub-to-hub rows that can never be sampled: {unreachable:,} "
    f"({100 * unreachable / n_base:.2f}% of data)"
)
say("")
say(f"mode: {SPLIT_MODE}")
if SPLIT_MODE == "sample":
    say("no split - one file. Split later with the time or group mode.")
    dates = {"all": "1-10 Sep"}
elif SPLIT_MODE == "time":
    say(
        f"schemes crossing a split boundary, moved whole to the later split: {moved} "
        f"({moved_rows:,} rows dated earlier than their split)"
    )
    dates = {"train": "1-6 Sep", "val": "7 Sep", "test": "8-10 Sep"}
else:
    say(f"scheme clusters (schemes sharing accounts merged): {n_clusters}")
    say(f"scheme accounts appearing in more than one split: {lau_acct_multi}  (should be 0)")
    say(
        f"full-history accounts appearing in more than one split: {acct_multi:,} "
        f"- as the counterparty side only; their own sent rows are all in one split"
    )
    dates = {
        k: f"{int(100 * f)}% groups" for k, f in zip(("train", "val", "test"), GROUP_FRACTIONS)
    }
say("")

hdr = (
    f"{'split':<6} {'':<14} {'rows':>9} {'pos':>6} {'rate %':>7} "
    f"{'w-rate %':>8} {'schemes':>7} {'unexpl.':>7}"
)
say(hdr)
say("-" * len(hdr))
SPLITS = ("all",) if SPLIT_MODE == "sample" else ("train", "val", "test")
for sp in SPLITS:
    r = con.execute(f"""
        SELECT COUNT(*), SUM("Is Laundering"),
               SUM(weight * "Is Laundering") / SUM(weight),
               COUNT(DISTINCT "Attempt ID"),
               SUM(CASE WHEN "Is Laundering" = 1 AND "Attempt ID" IS NULL THEN 1 ELSE 0 END)
        FROM split WHERE split = '{sp}'
    """).fetchone()
    say(
        f"{sp:<6} {dates[sp]:<14} {r[0]:>9,} {r[1]:>6,} {100 * r[1] / r[0]:>7.3f} "
        f"{100 * r[2]:>8.4f} {r[3]:>7,} {r[4]:>7,}"
    )

# Count how many schemes have all their retained transfers in one split.
sch = con.execute("""
    SELECT COUNT(*) AS n,
           SUM(CASE WHEN n_split = 1 THEN 1 ELSE 0 END) AS one_split
    FROM (SELECT "Attempt ID", COUNT(DISTINCT split) AS n_split
          FROM split WHERE "Attempt ID" IS NOT NULL GROUP BY 1)
""").fetchone()
say("")
n_trunc = scalar('SELECT COUNT(DISTINCT "Attempt ID") FROM split WHERE scheme_truncated')
n_gone = (
    scalar(f"""SELECT COUNT(DISTINCT "Attempt ID") FROM '{JOINED.as_posix()}'
                WHERE "Attempt ID" IS NOT NULL""")
    - sch[0]
)
say(f"schemes in sample: {sch[0]}  (of 370; {n_gone} lie wholly in the dropped residue)")
say(
    f"  of which TRUNCATED by the 11 Sept cut: {n_trunc}  (flag `scheme_truncated`; "
    "exclude from agent case-reconstruction scoring)"
)
say(f"schemes entirely inside one split: {sch[1]} of {sch[0]}")

n_seed_acct = scalar("""
    SELECT COUNT(DISTINCT a) FROM (
        SELECT acct_from AS a FROM split WHERE seed_from = 1
        UNION SELECT acct_to FROM split WHERE seed_to = 1)
""")
n_any_acct = scalar("""
    SELECT COUNT(DISTINCT a) FROM (
        SELECT acct_from AS a FROM split UNION SELECT acct_to FROM split)
""")
say(
    f"accounts in sample: {n_any_acct:,}  -  full history: {n_seed_acct:,}  -  "
    f"partial (counterparty only): {n_any_acct - n_seed_acct:,}"
)

say("")
say("KNOWN LIMITATIONS")
say("* Seed selection used labels from the whole 1-10 Sept window, so train and test")
say("  are not fully independent in construction. Weighting adjusts for unequal")
say("  inclusion probabilities but cannot remove this dependence.")
say(
    f"* Weighted precision is high-variance: each sampled clean row stands for up to "
    f"{1 / Q:,.0f} real rows,"
)
say("  each positive for one. Transfers involving the same account can be correlated.")
if SPLIT_MODE == "time":
    say("* Ten synthetic days cannot establish robustness to long-term changes.")
    say("* Schemes crossing a boundary go whole to the later split, so some test rows are")
    say("  dated before 8 Sept. Split membership alone does not determine the date.")

# Compare timestamps, endpoints, rounded amounts and payment formats across runs.
# This fingerprint does not cover labels, weights or split assignments.
fingerprint = scalar(f"""
    SELECT md5(string_agg(
        CAST(epoch("Timestamp") AS BIGINT) || '|' || acct_from || '|' || acct_to || '|' ||
        CAST(round("Amount Paid" * 10000) AS BIGINT) || '|' || "Payment Format",
        ',' ORDER BY {ORDER_KEY}))
    FROM split
""")
say("")
say(f"duckdb version: {duckdb.__version__}")
say(f"SAMPLE FINGERPRINT: {fingerprint}   (selected transaction fields only)")

assert pos_s == pos_base, "positives lost - should be impossible by construction"
assert sch[1] == sch[0], "a scheme is split across train/val/test"

# ==============================================================================
# 7. Save
# ==============================================================================
# Downstream features must use only strictly earlier events from the full joined
# history. Seed flags describe sample coverage. Exclude truncated schemes when
# assessing complete reconstruction. Keep Attempt ID and Pattern Type for grouping
# and evaluation only, as their presence can reveal the target.
step("saving...")
# In time mode, scheme_moved marks every row of a scheme spanning a boundary.
# Only rows whose own date belongs to an earlier split count towards moved_rows.
drop_cols = "split" + (", grp" if SPLIT_MODE == "group" else "")
for sp in SPLITS:
    name = "sample" if sp == "all" else sp
    sel = f"""SELECT * EXCLUDE ({drop_cols}) FROM split WHERE split = '{sp}' ORDER BY {ORDER_KEY}"""
    pq = OUT / f"{name}.parquet"
    con.execute(f"""COPY ({sel}) TO '{pq.as_posix()}' (FORMAT PARQUET)""")
    if WRITE_CSV:
        # Use consistent date, missing-value and line-ending formats across platforms.
        pd.read_parquet(pq, dtype_backend="numpy_nullable").to_csv(
            OUT / f"{name}.csv",
            index=False,
            lineterminator="\n",
            na_rep="",
            date_format="%Y-%m-%d %H:%M:%S",
        )

# full_history records which accounts were selected as seeds. Only those
# accounts are guaranteed complete coverage within the retained window.
con.execute(f"""
    COPY (
        SELECT a.acct, a.appearances, a.n_cpty, a.touches_laundering, a.is_hub,
               a.acct IN (SELECT acct_from FROM split WHERE seed_from = 1
                          UNION SELECT acct_to FROM split WHERE seed_to = 1) AS full_history
        FROM acct a
        WHERE a.acct IN (SELECT acct_from FROM split UNION SELECT acct_to FROM split)
        ORDER BY a.acct
    ) TO '{(OUT / "accounts.parquet").as_posix()}' (FORMAT PARQUET)
""")
(OUT / "report.txt").write_text("\n".join(log_lines), encoding="utf-8")
step(f"done -> {OUT}")
