"""Combine the three IBM HI-Small files into one table for analysis and sampling.

The transaction file records money moving between accounts. The accounts file
identifies the banks and account holders. The patterns file groups some transfers
into known laundering schemes. This script connects those records so that each
row describes a transfer, both parties and any matching scheme.

DuckDB removes exact duplicate transactions before looking up the two accounts.
It then attaches scheme details and derives four indicators describing the
relationship between the parties. The join must preserve one row per distinct
transaction, including transfers that have no entry in the patterns file.

Inputs
    HI-Small_Trans.csv, HI-Small_accounts.csv and HI-Small_Patterns.txt from the
    data directory resolved by eda_utils (local fallback: modelling/data/raw/).

Outputs
    Both files go to modelling/data/processed/. The EDA and subsample_split.py
    read hi_small_joined.parquet. verify_join.py checks hi_small_joined.csv
    against the raw files and compares it with the Parquet export.

Run from the repository root
    uv run --locked python modelling/src/join_sql.py
"""

import time
from pathlib import Path
import duckdb
import eda_utils
import pandas as pd

# Input and output paths
ROOT = Path(__file__).resolve().parents[1]

RAW = eda_utils.DATA_DIR  # Kaggle download (kagglehub) if available, else data/raw/
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PARQUET = OUT_DIR / "hi_small_joined.parquet"
CSV = OUT_DIR / "hi_small_joined.csv"

TRANS_CSV = (RAW / "HI-Small_Trans.csv").as_posix()
ACC_CSV = (RAW / "HI-Small_accounts.csv").as_posix()

# Expected counts for the IBM HI-Small dataset
EXPECTED_SOURCE_ROWS = 5_078_345
EXPECTED_DUPLICATES = 9
EXPECTED_POSITIVES = 5_177
EXPECTED_PATTERN_ROWS = 3_209
EXPECTED_ATTEMPTS = 370

# Execution timer
t0 = time.time()


def step(msg):
    """Report progress for the current processing stage."""
    print(f"[{time.time() - t0:6.1f}s] {msg}")


def first_df(result, must_have):
    """eda_utils functions return a DataFrame or (DataFrame, report)."""
    if isinstance(result, pd.DataFrame):
        return result
    frames = [x for x in result if isinstance(x, pd.DataFrame)]
    frames = [f for f in frames if must_have in f.columns] or frames
    return frames[0]


con = duckdb.connect()

# ==============================================================================
# 1. Raw tables
# ==============================================================================
# The transactions CSV has two columns both called "Account". Names and types are
# set explicitly so the receiver column is "Account.1" (same as pandas) and account
# numbers retain their leading zeros.
step("reading transactions...")
con.execute(f"""
    CREATE TABLE trans_raw AS
    SELECT
        strptime("Timestamp", '%Y/%m/%d %H:%M') AS "Timestamp",
        * EXCLUDE ("Timestamp")
    FROM read_csv('{TRANS_CSV}', header = true, columns = {{
        'Timestamp':          'VARCHAR',
        'From Bank':          'BIGINT',
        'Account':            'VARCHAR',
        'To Bank':            'BIGINT',
        'Account.1':          'VARCHAR',
        'Amount Received':    'DOUBLE',
        'Receiving Currency': 'VARCHAR',
        'Amount Paid':        'DOUBLE',
        'Payment Currency':   'VARCHAR',
        'Payment Format':     'VARCHAR',
        'Is Laundering':      'TINYINT'
    }})
""")
n_raw = con.execute("SELECT COUNT(*) FROM trans_raw").fetchone()[0]
step(f"transactions: {n_raw:,} rows")

# 9 exact duplicates: sub-cent Bitcoin rows, none laundering. Dropped before
# joining so the patterns join cannot match one transfer twice.
con.execute("""CREATE TABLE trans AS SELECT DISTINCT * FROM trans_raw""")
n_trans = con.execute("SELECT COUNT(*) FROM trans").fetchone()[0]
step(f"after removing duplicates: {n_trans:,} ({n_raw - n_trans} dropped)")
con.execute("DROP TABLE trans_raw")

step("reading accounts...")
con.execute(f"""
    CREATE TABLE accounts AS
    SELECT * FROM read_csv('{ACC_CSV}', header = true, columns = {{
        'Bank Name':      'VARCHAR',
        'Bank ID':        'BIGINT',
        'Account Number': 'VARCHAR',
        'Entity ID':      'VARCHAR',
        'Entity Name':    'VARCHAR'
    }})
""")
n_acc = con.execute("SELECT COUNT(*) FROM accounts").fetchone()[0]
# Two records for one bank-account pair would create two matches for every
# transfer involving that account. Check the key before joining either side.
dup_key = con.execute("""
    SELECT COUNT(*) FROM (
        SELECT "Bank ID", "Account Number" FROM accounts
        GROUP BY 1, 2 HAVING COUNT(*) > 1
    )
""").fetchone()[0]
step(f"accounts: {n_acc:,} rows, duplicate (Bank ID, Account Number) keys: {dup_key}")
assert dup_key == 0, "duplicate account keys would multiply transaction rows"

# ==============================================================================
# 2. Lookups from Python
# ==============================================================================
# Many accounts share a bank or entity name. Derive each attribute once per
# distinct name, then let DuckDB look up the result for every transfer.
step("country / entity type on distinct names (eda_utils)...")
banks = con.execute('SELECT DISTINCT "Bank Name" FROM accounts').df()
banks["Country"] = eda_utils.extract_bank_country(banks["Bank Name"]).values
ents = con.execute('SELECT DISTINCT "Entity Name" FROM accounts').df()
ents["Entity Type"] = eda_utils.extract_entity_type(ents["Entity Name"]).values
con.register("bank_country", banks)
con.register("entity_type", ents)
step(f"{len(banks):,} bank names, {len(ents):,} entity names mapped")

# The patterns file describes transfers within each scheme. Match them back
# to the transaction table by time, both bank-account pairs and the amount paid.
# Attempt ID identifies a particular scheme. Pattern Type describes its shape.
step("parsing patterns file (eda_utils)...")
pat = first_df(eda_utils.load_patterns(), must_have="Attempt ID")
pat = pat[
    [
        "Timestamp",
        "From Bank",
        "Account",
        "To Bank",
        "Account.1",
        "Amount Paid",
        "Attempt ID",
        "Pattern Type",
    ]
].copy()
pat["Timestamp"] = pd.to_datetime(pat["Timestamp"])
con.register("patterns_df", pat)
# Bank codes are zero-padded in the .txt ('021174') but not in the CSV ('21174').
# Casting both to BIGINT removes the padding.
con.execute("""
    CREATE TABLE patterns AS
    SELECT
        CAST("Timestamp" AS TIMESTAMP)  AS "Timestamp",
        CAST("From Bank" AS BIGINT)     AS "From Bank",
        CAST("Account"   AS VARCHAR)    AS "Account",
        CAST("To Bank"   AS BIGINT)     AS "To Bank",
        CAST("Account.1" AS VARCHAR)    AS "Account.1",
        CAST("Amount Paid" AS DOUBLE)   AS "Amount Paid",
        "Attempt ID",
        "Pattern Type"
    FROM patterns_df
""")
step(f"patterns: {len(pat):,} rows")

# ==============================================================================
# 3. The join
# ==============================================================================
# Look up both endpoints by bank and account number because numbers can repeat
# across banks. LEFT JOIN preserves transfers without a matching scheme.
# A missing Attempt ID means the patterns file has no match for that transfer.
# The original Is Laundering label still determines whether it is positive.
step("joining...")
con.execute("""
    CREATE TABLE joined AS
    SELECT
        t.*,

        sa."Bank Name"    AS "Bank Name_from",
        sa."Entity ID"    AS "Entity ID_from",
        sa."Entity Name"  AS "Entity Name_from",
        bf."Country"      AS "Country_from",
        ef."Entity Type"  AS "Entity Type_from",

        ra."Bank Name"    AS "Bank Name_to",
        ra."Entity ID"    AS "Entity ID_to",
        ra."Entity Name"  AS "Entity Name_to",
        bt."Country"      AS "Country_to",
        et."Entity Type"  AS "Entity Type_to",

        p."Attempt ID",
        p."Pattern Type",

        -- One entity can own several accounts. A transfer between two of
        -- them has same_entity = 1 but self_transfer = 0.
        CAST(
            t."From Bank" = t."To Bank" AND t."Account" = t."Account.1"
            AS TINYINT
        ) AS self_transfer,
        CAST(sa."Entity ID" = ra."Entity ID" AS TINYINT)           AS same_entity,
        CAST(sa."Bank Name" <> ra."Bank Name" AS TINYINT)          AS cross_bank,
        CAST(bf."Country" <> bt."Country" AS TINYINT)              AS cross_border

    FROM trans t
    LEFT JOIN accounts sa
           ON t."From Bank" = sa."Bank ID" AND t."Account"   = sa."Account Number"
    LEFT JOIN accounts ra
           ON t."To Bank"   = ra."Bank ID" AND t."Account.1" = ra."Account Number"
    LEFT JOIN bank_country bf ON sa."Bank Name"   = bf."Bank Name"
    LEFT JOIN bank_country bt ON ra."Bank Name"   = bt."Bank Name"
    LEFT JOIN entity_type  ef ON sa."Entity Name" = ef."Entity Name"
    LEFT JOIN entity_type  et ON ra."Entity Name" = et."Entity Name"
    LEFT JOIN patterns p
           ON  t."Timestamp"   = p."Timestamp"
           AND t."From Bank"   = p."From Bank"
           AND t."Account"     = p."Account"
           AND t."To Bank"     = p."To Bank"
           AND t."Account.1"   = p."Account.1"
           AND t."Amount Paid" = p."Amount Paid"
    ORDER BY t."Timestamp"
""")
step("join done")

# ==============================================================================
# 4. Checks
# ==============================================================================
def scalar(sql):
    """Return the single value produced by an aggregate query."""
    return con.execute(sql).fetchone()[0]


# Compare totals with the HI-Small reference counts. The assertion below
# stops the export if a lookup multiplied rows after deduplication.
rows = scalar("SELECT COUNT(*) FROM joined")
positives = scalar('SELECT SUM("Is Laundering") FROM joined')
pat_rows = scalar('SELECT COUNT("Attempt ID") FROM joined')
attempts = scalar('SELECT COUNT(DISTINCT "Attempt ID") FROM joined')
unm_from = scalar('SELECT COUNT(*) FROM joined WHERE "Bank Name_from" IS NULL')
unm_to = scalar('SELECT COUNT(*) FROM joined WHERE "Bank Name_to" IS NULL')
no_country = scalar('SELECT COUNT(*) FROM joined WHERE "Country_from" IS NULL OR "Country_to" IS NULL')
pat_not_lau = scalar(
    'SELECT COUNT(*) FROM joined WHERE "Attempt ID" IS NOT NULL AND "Is Laundering" = 0'
)
self_tr = scalar("SELECT SUM(self_transfer) FROM joined")

print("\n================ CHECKS ================")
print(f"source rows:          {n_raw:>10,}   expected {EXPECTED_SOURCE_ROWS:,}")
print(f"duplicates dropped:   {n_raw - n_trans:>10,}   expected {EXPECTED_DUPLICATES}")
print(f"rows after join:      {rows:>10,}   expected {n_trans:,} (must be unchanged)")
print(f"positives:            {positives:>10,}   expected {EXPECTED_POSITIVES:,}")
print(f"pattern rows matched: {pat_rows:>10,}   expected {EXPECTED_PATTERN_ROWS:,}")
print(f"attempts:             {attempts:>10,}   expected {EXPECTED_ATTEMPTS}")
print(f"unmatched senders:    {unm_from:>10,}   expected 0")
print(f"unmatched receivers:  {unm_to:>10,}   expected 0")
print(f"missing country:      {no_country:>10,}   expected 0")
print(f"pattern row not laundering: {pat_not_lau:>4,}   expected 0")
print(f"self-transfers:       {self_tr:>10,}   (EDA reference: 591,212)")

assert rows == n_trans, "row count changed during the join - a key is not unique"

print("\ncolumns:")
print([r[0] for r in con.execute("DESCRIBE joined").fetchall()])

# ==============================================================================
# 5. Save
# ==============================================================================
step(f"saving {PARQUET} ...")
con.execute(f"COPY joined TO '{PARQUET.as_posix()}' (FORMAT PARQUET)")
step(f"parquet done. {PARQUET.stat().st_size / 1e6:.0f} MB")

# Export the CSV used by verify_join.py alongside the pipeline Parquet file.
step(f"saving {CSV} ...")
con.execute(f"COPY joined TO '{CSV.as_posix()}' (HEADER, DELIMITER ',')")
step(f"csv done. {CSV.stat().st_size / 1e6:.0f} MB")
