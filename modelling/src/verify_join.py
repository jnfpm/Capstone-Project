"""Check that join_sql.py preserved the original HI-Small transfers and labels.

Run this after the join and before sampling. A table can have the expected
number of rows even if a transfer was linked to the wrong account. To check
those links, this script uses pandas to look up both parties again in the
original accounts file and compares the results with the DuckDB export.

Structure, label counts, scheme sizes and derived flags are checked across
the full CSV. The more expensive record lookups cover 20,000 randomly selected
rows plus every transfer labelled as laundering. Country extraction and
pattern parsing use the same helpers as join_sql.py.

Inputs
    The raw HI-Small files and modelling/data/processed/hi_small_joined.csv.
    The parity check also reads the Parquet export when available.

Output
    The terminal shows each result and a final summary. Any failed check
    sets the exit status to 1. The input files are read only.

Run from the repository root
    uv run --locked python modelling/src/verify_join.py
"""

import sys
import time
from pathlib import Path

import eda_utils
import numpy as np
import pandas as pd

# Paths to the raw data and joined files
ROOT = Path(__file__).resolve().parents[1]

RAW = eda_utils.DATA_DIR  # Kaggle download (kagglehub) if available, else data/raw/
PROC = ROOT / "data" / "processed"
CSV = PROC / "hi_small_joined.csv"
PARQUET = PROC / "hi_small_joined.parquet"

# Sampling settings for reproducible checks
SAMPLE_N = 20_000
SEED = 42

# Execution timer and validation results
t0 = time.time()
results = []


def step(msg):
    """Report progress for the current processing stage."""
    print(f"[{time.time() - t0:6.1f}s] {msg}")


def check(name, ok, detail=""):
    """Record one validation outcome and its diagnostic details."""
    results.append((name, bool(ok)))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if detail else ""))


def first_df(result, must_have):
    """Select a returned data frame, preferring one with the requested column."""
    if isinstance(result, pd.DataFrame):
        return result
    frames = [x for x in result if isinstance(x, pd.DataFrame)]
    return ([f for f in frames if must_have in f.columns] or frames)[0]


ID_COLS = ["Account", "Account.1", "Entity ID_from", "Entity ID_to"]

# ==============================================================================
# Load
# ==============================================================================
step("reading joined CSV...")
df = pd.read_csv(
    CSV,
    parse_dates=["Timestamp"],
    dtype={c: "string" for c in ID_COLS},
    low_memory=False,
)
step(f"CSV: {df.shape}")

# ==============================================================================
# 1. Structure and label counts
# ==============================================================================
print("\n1. STRUCTURE")
expected_cols = [
    "Timestamp",
    "From Bank",
    "Account",
    "To Bank",
    "Account.1",
    "Amount Received",
    "Receiving Currency",
    "Amount Paid",
    "Payment Currency",
    "Payment Format",
    "Is Laundering",
    "Bank Name_from",
    "Entity ID_from",
    "Entity Name_from",
    "Country_from",
    "Entity Type_from",
    "Bank Name_to",
    "Entity ID_to",
    "Entity Name_to",
    "Country_to",
    "Entity Type_to",
    "Attempt ID",
    "Pattern Type",
    "self_transfer",
    "same_entity",
    "cross_bank",
    "cross_border",
]
check("rows = 5,078,336", len(df) == 5_078_336, f"{len(df):,}")
check("27 expected columns", list(df.columns) == expected_cols)
check(
    "positives = 5,177", df["Is Laundering"].sum() == 5_177, f"{int(df['Is Laundering'].sum()):,}"
)
check("Timestamp parsed as date", pd.api.types.is_datetime64_any_dtype(df["Timestamp"]))
check("sorted by Timestamp", df["Timestamp"].is_monotonic_increasing)
check("no exact duplicate rows", not df.duplicated().any())

nulls = df.isna().sum()
# The simulator supplies scheme details for only a subset of positive transfers.
# Missing bank or account details, in contrast, indicate an incomplete lookup.
allowed_null = {"Attempt ID", "Pattern Type"}
bad_nulls = nulls[(nulls > 0) & ~nulls.index.isin(allowed_null)]
check(
    "nulls only in Attempt ID / Pattern Type",
    bad_nulls.empty,
    "" if bad_nulls.empty else bad_nulls.to_dict(),
)

# ==============================================================================
# 2. CSV and Parquet agreement
# ==============================================================================
print("\n2. CSV vs PARQUET")
# Both exports come from the same ordered table. Compare IDs and timestamps
# row by row, and check selected totals for the labels, schemes and amounts.
if PARQUET.exists():
    pq = pd.read_parquet(PARQUET)
    check("same row count", len(pq) == len(df))
    check("same positives", pq["Is Laundering"].sum() == df["Is Laundering"].sum())
    check("same Attempt ID count", pq["Attempt ID"].notna().sum() == df["Attempt ID"].notna().sum())
    check(
        "same amount total", np.isclose(pq["Amount Paid"].sum(), df["Amount Paid"].sum(), rtol=1e-9)
    )
    # Reading IDs as numbers can strip leading zeros from the CSV.
    same_ids = all(
        pq[c].astype("string").reset_index(drop=True).equals(df[c].reset_index(drop=True))
        for c in ID_COLS
    )
    check("account / entity IDs identical (no number conversion)", same_ids)
    check(
        "timestamps identical",
        pd.to_datetime(pq["Timestamp"])
        .reset_index(drop=True)
        .equals(df["Timestamp"].reset_index(drop=True)),
    )
    del pq
else:
    print("  (no parquet found - skipped)")

# ==============================================================================
# Raw files
# ==============================================================================
step("reading raw files for independent re-check...")
raw = pd.read_csv(
    RAW / "HI-Small_Trans.csv",
    dtype={"Account": "string", "Account.1": "string"},
)
raw["Timestamp"] = pd.to_datetime(raw["Timestamp"], format="%Y/%m/%d %H:%M")
acc = pd.read_csv(
    RAW / "HI-Small_accounts.csv", dtype={"Account Number": "string", "Entity ID": "string"}
)

# ==============================================================================
# 3. Transaction provenance
# ==============================================================================
print("\n3. ROWS ARE REAL")
raw_cols = list(raw.columns)
check("raw minus joined = 9 duplicates", len(raw) - len(df) == 9, f"{len(raw) - len(df)}")
check("positives unchanged vs raw", raw["Is Laundering"].sum() == df["Is Laundering"].sum())

rng = np.random.default_rng(SEED)
samp = df.iloc[rng.choice(len(df), size=min(SAMPLE_N, len(df)), replace=False)]
# Include all positives once, even if the random sample already contains some.
samp = pd.concat([samp, df[df["Is Laundering"] == 1]]).drop_duplicates()
# Use only the original transaction fields as the lookup key. A left-only
# match means the exported transfer could not be found in the raw data.
found = samp[raw_cols].merge(raw.drop_duplicates(), on=raw_cols, how="left", indicator=True)
missing = int((found["_merge"] == "left_only").sum())
check(
    f"{len(samp):,} sampled rows (incl. all positives) exist in raw file",
    missing == 0,
    f"{missing} not found",
)

# ==============================================================================
# 4. Account lookup accuracy
# ==============================================================================
print("\n4. ACCOUNT LOOKUP (re-joined with pandas)")
lookup = acc.rename(columns={"Bank ID": "_bank", "Account Number": "_acct"})
# Look up the sender and receiver separately. A correct sender match says
# nothing about whether the destination bank and account holder are correct.
for side, bank, acct in (("from", "From Bank", "Account"), ("to", "To Bank", "Account.1")):
    m = samp[[bank, acct, f"Bank Name_{side}", f"Entity ID_{side}", f"Entity Name_{side}"]].merge(
        lookup,
        left_on=[bank, acct],
        right_on=["_bank", "_acct"],
        how="left",
    )
    ok = (
        m["Bank Name"].eq(m[f"Bank Name_{side}"]).all()
        and m["Entity ID"].eq(m[f"Entity ID_{side}"]).all()
        and m["Entity Name"].eq(m[f"Entity Name_{side}"]).all()
    )
    check(f"{side}-side bank / entity match raw accounts file", ok, f"{len(m):,} rows compared")

banks = acc["Bank Name"].drop_duplicates()
country_map = pd.Series(eda_utils.extract_bank_country(banks).values, index=banks.values)
ok_c = (
    samp["Bank Name_from"].map(country_map).eq(samp["Country_from"]).all()
    and samp["Bank Name_to"].map(country_map).eq(samp["Country_to"]).all()
)
check("country matches eda_utils.extract_bank_country", ok_c)

# ==============================================================================
# 5. Scheme membership
# ==============================================================================
print("\n5. PATTERNS")
pat = first_df(eda_utils.load_patterns(), must_have="Attempt ID")
# Compare counts for each scheme. An overall total could hide a missing
# transfer in one scheme and an extra transfer in another.
pat_sizes = pat["Attempt ID"].value_counts().sort_index()
got_sizes = df["Attempt ID"].dropna().astype(int).value_counts().sort_index()
pat_sizes.index = pat_sizes.index.astype(int)
check("370 attempts", got_sizes.size == 370, f"{got_sizes.size}")
check(
    "every attempt has exactly its pattern-file row count",
    got_sizes.equals(pat_sizes),
    f"{int((got_sizes != pat_sizes.reindex(got_sizes.index)).sum())} attempts differ",
)
check(
    "every Attempt ID row is labelled laundering",
    (df.loc[df["Attempt ID"].notna(), "Is Laundering"] == 1).all(),
)
pt = df.dropna(subset=["Attempt ID"]).groupby("Attempt ID")["Pattern Type"].nunique()
check("one Pattern Type per attempt", (pt == 1).all())
check(
    "1,968 unexplained positives",
    ((df["Is Laundering"] == 1) & df["Attempt ID"].isna()).sum() == 1_968,
    f"{int(((df['Is Laundering'] == 1) & df['Attempt ID'].isna()).sum()):,}",
)

# ==============================================================================
# 6. Derived flags
# ==============================================================================
print("\n6. FLAGS (recomputed)")
# Account numbers can repeat across banks.
same_account = df["From Bank"].eq(df["To Bank"]) & df["Account"].eq(df["Account.1"])
check("self_transfer", df["self_transfer"].eq(same_account.astype(int)).all())
check(
    "same_entity",
    df["same_entity"].eq((df["Entity ID_from"] == df["Entity ID_to"]).astype(int)).all(),
)
check(
    "cross_bank (by name)",
    df["cross_bank"].eq((df["Bank Name_from"] != df["Bank Name_to"]).astype(int)).all(),
)
check(
    "cross_border",
    df["cross_border"].eq((df["Country_from"] != df["Country_to"]).astype(int)).all(),
)
check(
    "self-transfers = 591,212",
    df["self_transfer"].sum() == 591_212,
    f"{int(df['self_transfer'].sum()):,}",
)

# ==============================================================================
# 7. EDA consistency
# ==============================================================================
print("\n7. EDA NUMBERS REPRODUCE")
print("   Rates are percentages. The absolute tolerance is 0.0005 percentage points.")


def rate(mask):
    """Return the laundering percentage among rows selected by the mask."""
    return 100 * df.loc[mask, "Is Laundering"].mean()


# Each rate uses the transfers in that group as its denominator.
# The tolerance is in percentage points because rate() already multiplies by 100.
rows_7 = [
    ("same-entity laundering rate %", rate(df["same_entity"] == 1), 0.0053),
    ("cross-entity laundering rate %", rate(df["same_entity"] == 0), 0.1164),
    ("cross-bank laundering rate %", rate(df["cross_bank"] == 1), 0.1157),
    ("same-bank laundering rate %", rate(df["cross_bank"] == 0), 0.0154),
]
for name, got, exp in rows_7:
    check(f"{name}: {got:.4f} vs EDA {exp:.4f}", abs(got - exp) < 0.0005)

print(
    f"   cross-border rate: {rate(df['cross_border'] == 1):.4f}%  "
    f"same-country: {rate(df['cross_border'] == 0):.4f}%  "
    "(EDA reference rates: 0.2192% and 0.0562%. Informational only.)"
)

# ==============================================================================
# Summary
# ==============================================================================
n_fail = sum(1 for _, ok in results if not ok)
print("\n" + "=" * 50)
print(f"{len(results) - n_fail} / {len(results)} checks passed")
if n_fail:
    print("FAILED:")
    for name, ok in results:
        if not ok:
            print(f"  - {name}")
else:
    print("All executed join checks passed.")
step("done")
if n_fail:
    sys.exit(1)
