"""Validate the account sample before using it to train and evaluate models.

The HI-Small sample keeps every transaction labelled as laundering and the
full history of the selected accounts within the study window. This script
compares the exported sample with the joined dataset to check that those
guarantees hold after sampling and splitting. It also compares weighted
sample statistics with the corresponding population statistics and checks
the split rules for the selected mode.

Inputs
    The joined HI-Small Parquet file in modelling/data/processed/ and the
    transaction and account exports in modelling/data/processed/sample/<mode>/.

Output
    A PASS or FAIL for each check, a comparison of sample and population
    statistics, and a final count of checks passed.

Run from the repository root
    uv run --locked python modelling/src/verify_sample.py        # Unsplit sample
    uv run --locked python modelling/src/verify_sample.py time   # Temporal split
    uv run --locked python modelling/src/verify_sample.py group  # Grouped split
"""

import sys
from pathlib import Path

import duckdb

# Select the export folder for the requested mode. With no argument, verify
# the unsplit sample. Resolve paths relative to modelling/ so they work from
# any working directory.
MODE = sys.argv[1] if len(sys.argv) > 1 else "sample"
ROOT = Path(__file__).resolve().parents[1]
JOINED = ROOT / "data" / "processed" / "hi_small_joined.parquet"
OUTD = (ROOT / "data" / "processed" / "sample" / MODE).as_posix()
J = f"'{JOINED.as_posix()}'"
# These exclusive cutoffs are the same as in subsample_split.py.
TRAIN_END, VAL_END = "2022-09-07", "2022-09-08"

# Keep intermediate tables in memory and collect the outcome of each check.
c = duckdb.connect()
results = []


def fetch_one(sql):
    """Run a query and return its first row, or None if it returns no rows."""
    return c.execute(sql).fetchone()


def check(name, got, exp, ok=None):
    """Record one validation outcome and its diagnostic details."""
    ok = (got == exp) if ok is None else ok
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: got {got}  expected {exp}")


# ==============================================================================
# Source transactions and sample files
# ==============================================================================
# Apply the sampler's study-window cutoff. Identify each endpoint by bank
# and account together, and label sample rows by their source file.
c.execute(f"""CREATE TABLE fulld AS SELECT *,
    CAST("From Bank" AS VARCHAR)||':'||"Account" AS xf, CAST("To Bank" AS VARCHAR)||':'||"Account.1" AS xt
    FROM {J} WHERE Timestamp < TIMESTAMP '2022-09-11'""")
FILES = {"all": "sample"} if MODE == "sample" else {"train": "train", "val": "val", "test": "test"}
c.execute(
    "CREATE TABLE s AS "
    + " UNION ALL BY NAME ".join(
        f"SELECT *, '{sp}' AS sp FROM '{OUTD}/{name}.parquet'" for sp, name in FILES.items()
    )
)
KEY = '"Timestamp","From Bank","Account","To Bank","Account.1","Amount Paid","Amount Received","Payment Format"'

# Compare the source counts with the expected HI-Small totals after the cutoff.
# The sample should have roughly 750,000 rows, within 0.1% of the target.
print(f"\n========== VALIDATION: {MODE} ==========")
n_full, pos_full = fetch_one('SELECT COUNT(*), SUM("Is Laundering") FROM fulld')
check("residue dropped: rows left", n_full, 5_077_228)
check("residue dropped: positives left", pos_full, 4_522)
check(
    "no rows on/after 11 Sept in sample",
    fetch_one("SELECT COUNT(*) FROM s WHERE Timestamp >= TIMESTAMP '2022-09-11'")[0],
    0,
)

n_s = fetch_one("SELECT COUNT(*) FROM s")[0]
check("sample size ~750k (+-0.1%)", n_s, 750_000, abs(n_s - 750_000) < 750)
# ==============================================================================
# Row provenance and positive retention
# ==============================================================================
# Compare multiplicities because matching keys alone would miss duplicated transfers.
c.execute(f"CREATE TABLE fk AS SELECT {KEY}, COUNT(*) k FROM fulld GROUP BY ALL")
c.execute(f"CREATE TABLE sk AS SELECT {KEY}, COUNT(*) k FROM s GROUP BY ALL")
check(
    "sample rows not in full file", fetch_one(f"SELECT COUNT(*) FROM sk ANTI JOIN fk USING ({KEY})")[0], 0
)
check(
    "sample rows over-represented vs full (duplicates)",
    fetch_one(f"SELECT COUNT(*) FROM sk JOIN fk USING ({KEY}) WHERE sk.k > fk.k")[0],
    0,
)
check("positives in sample", fetch_one('SELECT SUM("Is Laundering") FROM s')[0], pos_full)
# Some labelled transactions lack an Attempt ID. Check their count separately
# because they are excluded from the per-scheme checks below.
check(
    "unexplained positives in sample (no Attempt ID)",
    fetch_one('SELECT COUNT(*) FROM s WHERE "Is Laundering"=1 AND "Attempt ID" IS NULL')[0],
    fetch_one('SELECT COUNT(*) FROM fulld WHERE "Is Laundering"=1 AND "Attempt ID" IS NULL')[0],
)

# ==============================================================================
# Scheme completeness and truncation
# ==============================================================================
# Compare row counts per scheme inside the study window. Count schemes with
# transactions on both sides of the cutoff and compare that total with the
# number flagged in the sample.
check(
    "every scheme complete (sample rows == full rows, pre-cut)",
    fetch_one("""SELECT COUNT(*) FROM (SELECT "Attempt ID", COUNT(*) n FROM fulld WHERE "Attempt ID" IS NOT NULL GROUP BY 1) f
           FULL JOIN (SELECT "Attempt ID", COUNT(*) n FROM s WHERE "Attempt ID" IS NOT NULL GROUP BY 1) x
           USING ("Attempt ID") WHERE f.n IS DISTINCT FROM x.n""")[0],
    0,
)
check("schemes in sample", fetch_one('SELECT COUNT(DISTINCT "Attempt ID") FROM s')[0], 363)
check(
    "schemes spanning >1 split",
    fetch_one(
        'SELECT COUNT(*) FROM (SELECT "Attempt ID" FROM s WHERE "Attempt ID" IS NOT NULL GROUP BY 1 HAVING COUNT(DISTINCT sp)>1)'
    )[0],
    0,
)
trunc_true = fetch_one(f"""SELECT COUNT(DISTINCT "Attempt ID") FROM {J} WHERE "Attempt ID" IN
    (SELECT "Attempt ID" FROM {J} WHERE Timestamp >= TIMESTAMP '2022-09-11')
    AND Timestamp < TIMESTAMP '2022-09-11'""")[0]
check(
    "scheme_truncated flags the right schemes",
    fetch_one('SELECT COUNT(DISTINCT "Attempt ID") FROM s WHERE scheme_truncated')[0],
    trunc_true,
)
check(
    "scheme_truncated never set on non-scheme rows",
    fetch_one('SELECT COUNT(*) FROM s WHERE scheme_truncated AND "Attempt ID" IS NULL')[0],
    0,
)

# ==============================================================================
# Seed history coverage
# ==============================================================================
# Reconstruct the seed list from both endpoints. Count self-transfers once
# per account when comparing the sizes of account histories.
c.execute("""CREATE TABLE seeds AS SELECT acct_from a FROM s WHERE seed_from=1
             UNION SELECT acct_to FROM s WHERE seed_to=1""")
c.execute(
    """CREATE TABLE e_full AS SELECT xf a FROM fulld UNION ALL SELECT xt FROM fulld WHERE xf<>xt"""
)
c.execute(
    """CREATE TABLE e_s AS SELECT acct_from a FROM s UNION ALL SELECT acct_to FROM s WHERE acct_from<>acct_to"""
)
check(
    "seed accounts whose history is incomplete",
    fetch_one("""SELECT COUNT(*) FROM (SELECT a, COUNT(*) n FROM e_full WHERE a IN (SELECT a FROM seeds) GROUP BY a) f
           JOIN (SELECT a, COUNT(*) n FROM e_s WHERE a IN (SELECT a FROM seeds) GROUP BY a) x USING (a)
           WHERE f.n <> x.n""")[0],
    0,
)
check(
    "seed flag consistent per account (seed_from vs seed_to)",
    fetch_one("""SELECT COUNT(*) FROM (SELECT acct_from a, seed_from v FROM s UNION SELECT acct_to, seed_to FROM s)
           GROUP BY a HAVING COUNT(DISTINCT v)>1""")
    is None,
    True,
)
check(
    "rows with neither side a seed and not laundering",
    fetch_one('SELECT COUNT(*) FROM s WHERE seed_from=0 AND seed_to=0 AND "Is Laundering"=0')[0],
    0,
)
# Identify accounts that appear in a labelled transaction and accounts with
# at least 500 distinct counterparties. The sampler excludes the latter from
# seed selection, even when they appear in a labelled transaction.
lau_accts = '(SELECT xf FROM fulld WHERE "Is Laundering"=1 UNION SELECT xt FROM fulld WHERE "Is Laundering"=1)'
hubs = "(SELECT a FROM (SELECT a, COUNT(DISTINCT b) k FROM (SELECT xf a, xt b FROM fulld UNION ALL SELECT xt, xf FROM fulld) GROUP BY a) WHERE k>=500)"
check(
    "non-hub laundering accounts all seeded",
    fetch_one(
        f"SELECT COUNT(*) FROM {lau_accts} l(a) WHERE a NOT IN {hubs} AND a NOT IN (SELECT a FROM seeds)"
    )[0],
    0,
)
check("hubs never seeded", fetch_one(f"SELECT COUNT(*) FROM seeds WHERE a IN {hubs}")[0], 0)

# ==============================================================================
# Inclusion weights and population estimates
# ==============================================================================
# Every positive transaction is kept, so its weight should be one. The total
# weight estimates the population size within the study window.
check(
    "positive rows have weight exactly 1",
    fetch_one('SELECT COUNT(*) FROM s WHERE "Is Laundering"=1 AND weight<>1')[0],
    0,
)
check("no weight below 1", fetch_one("SELECT COUNT(*) FROM s WHERE weight < 1")[0], 0)
w_n = fetch_one("SELECT SUM(weight) FROM s")[0]
check("weighted row total within 2% of full", round(w_n), n_full, abs(w_n / n_full - 1) < 0.02)

print("\n-- representativeness: weighted sample vs full (residue dropped) --")
print(f"{'measure':<44}{'full':>10}{'sample(w)':>11}{'sample(raw)':>12}")


def rate(where, tbl, w):
    """Return the laundering percentage within a filtered group, optionally weighted."""
    wcol = "weight" if w else "1"
    return fetch_one(f'SELECT 100*SUM({wcol}*"Is Laundering")/SUM({wcol}) FROM {tbl} WHERE {where}')[0]


def share(where, tbl, w):
    """Return the percentage of total row weight matching the filter, optionally unweighted."""
    wcol = "weight" if w else "1"
    return fetch_one(f"SELECT 100*SUM(CASE WHEN {where} THEN {wcol} ELSE 0 END)/SUM({wcol}) FROM {tbl}")[0]


rows = [
    ("laundering rate %, overall", "TRUE", rate),
    ("laundering rate %, cross-border", "cross_border", rate),
    ("laundering rate %, same jurisdiction", "NOT cross_border", rate),
    ("laundering rate %, cross-bank (name)", "cross_bank", rate),
    ("laundering rate %, same bank (name)", "NOT cross_bank", rate),
    ("laundering rate %, same entity", "same_entity", rate),
    ("laundering rate %, different entity", "NOT same_entity", rate),
    ("laundering rate %, ACH", "\"Payment Format\"='ACH'", rate),
    ("share % rows ACH", "\"Payment Format\"='ACH'", share),
    ("share % rows Reinvestment", "\"Payment Format\"='Reinvestment'", share),
    ("share % rows Wire", "\"Payment Format\"='Wire'", share),
    ("share % rows Cheque", "\"Payment Format\"='Cheque'", share),
    ("share % rows self-transfer", "self_transfer", share),
    ("share % rows cross-border", "cross_border", share),
    ("share % rows cross-currency", '"Payment Currency"<>"Receiving Currency"', share),
]
# Compare weighted estimates and raw sample statistics with the population.
# The tolerance covers all shares and laundering rates above 0.01%.
worst = 0
for name, where, fn in rows:
    f, sw, sr = fn(where, "fulld", False), fn(where, "s", True), fn(where, "s", False)
    rel = abs(sw / f - 1) if f else 0
    worst = max(worst, rel) if "rate" not in name or f > 0.01 else worst
    print(f"{name:<44}{f:>10.4f}{sw:>11.4f}{sr:>12.4f}   ({100 * rel:+.1f}% rel)")
# Report the median payment amount among transactions labelled as legitimate
# in the source and in the sample.
fm = fetch_one('SELECT MEDIAN("Amount Paid") FROM fulld WHERE "Is Laundering"=0')[0]
sm = fetch_one('SELECT MEDIAN("Amount Paid") FROM s WHERE "Is Laundering"=0')[0]
print(f"{'median amount, clean rows (unweighted)':<44}{fm:>10.2f}{sm:>23.2f}")
check("weighted measures within 10% relative of full", f"{100 * worst:.1f}%", "<10%", worst < 0.10)

# ==============================================================================
# Time boundaries and group separation
# ==============================================================================
# In time mode, an entire scheme can move to a later split. Check date windows
# for rows without the scheme flag and check that all moves go forward.
# In group mode, check whether scheme accounts span multiple splits.
if MODE == "time":
    bounds = {
        "train": ("2022-09-01", TRAIN_END),
        "val": (TRAIN_END, VAL_END),
        "test": (VAL_END, "2022-09-11"),
    }
    bad = 0
    for sp, (lo, hi) in bounds.items():
        bad += fetch_one(f"""SELECT COUNT(*) FROM s WHERE sp='{sp}' AND NOT scheme_moved
                     AND NOT (Timestamp >= TIMESTAMP '{lo}' AND Timestamp < TIMESTAMP '{hi}')""")[0]
    check("non-moved rows dated inside their split window", bad, 0)
    order = "CASE {c} WHEN 'train' THEN 0 WHEN 'val' THEN 1 ELSE 2 END"
    own = f"""CASE WHEN Timestamp < TIMESTAMP '{TRAIN_END}' THEN 'train'
                  WHEN Timestamp < TIMESTAMP '{VAL_END}' THEN 'val' ELSE 'test' END"""
    check(
        "moved rows only ever go LATER, never earlier",
        fetch_one(f"SELECT COUNT(*) FROM s WHERE {order.format(c='sp')} < {order.format(c=own)}")[0],
        0,
    )
    check(
        "train contains no row dated after its window (no future in train)",
        fetch_one(f"SELECT COUNT(*) FROM s WHERE sp='train' AND Timestamp >= TIMESTAMP '{TRAIN_END}'")[0],
        0,
    )
elif MODE == "group":
    check(
        "scheme accounts in >1 split",
        fetch_one("""SELECT COUNT(*) FROM (SELECT a FROM (SELECT acct_from a, sp FROM s WHERE "Attempt ID" IS NOT NULL
               UNION ALL SELECT acct_to, sp FROM s WHERE "Attempt ID" IS NOT NULL) GROUP BY a HAVING COUNT(DISTINCT sp)>1)""")[
            0
        ],
        0,
    )
    check(
        "grp helper column not in outputs",
        "grp" in [r[0] for r in c.execute("DESCRIBE s").fetchall()],
        False,
    )

# ==============================================================================
# Exported files and deterministic ordering
# ==============================================================================
# Check for duplicate account records and compare the number marked as having
# full history with the number of seeds reconstructed from the transactions.
acc = c.execute(
    f"SELECT COUNT(*), COUNT(DISTINCT acct), SUM(CAST(full_history AS INT)) FROM '{OUTD}/accounts.parquet'"
).fetchone()
check("accounts.parquet: one row per account", acc[0], acc[1])
check(
    "accounts.parquet: full_history count == seed accounts",
    acc[2],
    fetch_one("SELECT COUNT(*) FROM seeds")[0],
)
ORDER_KEY = (
    '"Timestamp", acct_from, acct_to, "Amount Paid", "Amount Received", '
    '"Payment Format", "Payment Currency", "Receiving Currency"'
)
# For each transaction export, compare CSV and Parquet row counts and verify
# that the stored Parquet row order follows the sampler's sort key.
for name in FILES.values():
    check(
        f"{name}.csv rows == {name}.parquet rows",
        fetch_one(f"SELECT COUNT(*) FROM read_csv_auto('{OUTD}/{name}.csv')")[0],
        fetch_one(f"SELECT COUNT(*) FROM '{OUTD}/{name}.parquet'")[0],
    )
    # A unique sort key breaks ties and lets us verify the stored row order.
    check(
        f"{name}.parquet sort key unique",
        fetch_one(f"SELECT COUNT(*) - COUNT(DISTINCT ({ORDER_KEY})) FROM '{OUTD}/{name}.parquet'")[0],
        0,
    )
    check(
        f"{name}.parquet stored in key order (same order on every machine)",
        fetch_one(f"""SELECT COUNT(*) FROM (SELECT file_row_number,
                  row_number() OVER (ORDER BY {ORDER_KEY}) - 1 AS r
                  FROM read_parquet('{OUTD}/{name}.parquet', file_row_number=true))
                WHERE file_row_number <> r""")[0],
        0,
    )

# Summarise the size, raw and weighted laundering rates, and scheme counts
# for each split so the reader can compare the exported sets.
print("\n-- split table --")
print(
    c.execute("""SELECT sp, COUNT(*) rows, SUM("Is Laundering") pos,
    ROUND(100*SUM("Is Laundering")/SUM(1.0*1),3) raw_rate, ROUND(100*SUM(weight*"Is Laundering")/SUM(weight),4) w_rate,
    COUNT(DISTINCT "Attempt ID") schemes, COUNT(DISTINCT CASE WHEN scheme_truncated THEN "Attempt ID" END) truncated
    FROM s GROUP BY sp ORDER BY CASE sp WHEN 'train' THEN 0 WHEN 'val' THEN 1 ELSE 2 END""")
    .df()
    .to_string(index=False)
)
print(f"\n{sum(results)} / {len(results)} checks passed")
