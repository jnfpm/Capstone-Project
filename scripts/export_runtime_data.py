"""Package preprocessed transactions and saved alerts for the app and agents.

The deployed app reads from modelling/runtime_data/ and has no access to the
preprocessing directory. Export one feature table and one metadata table for
each split, plus the test alerts from the main LightGBM model. The export
excludes ground-truth labels and scheme identifiers.

Run from the repository root after regenerating the preprocessing and model outputs.
    uv run python scripts/export_runtime_data.py
"""

import json

import pandas as pd

from clear import config

PREPROCESSED = config.ROOT / "modelling" / "data" / "processed" / "preprocessed"
SCORES = config.ROOT / "modelling" / "models" / "test_scores.parquet"
RUNTIME_DATA = config.ROOT / "modelling" / "runtime_data"

# These fields identify and describe transactions. The service uses the weights,
# original date splits and seed flags to determine eligibility and volume for
# the daily alert budget.
META_COLUMNS = [
    "row_id",
    "Timestamp",
    "acct_from",
    "acct_to",
    "Payment Format",
    "amount_usd",
    "weight",
    "own_date_split",
    "seed_from",
    "seed_to",
]


def main() -> None:
    # Read the feature list declared by preprocessing. Export those columns
    # with row_id so the service can join them to metadata and select the fitted
    # model's inputs.
    features = json.loads((PREPROCESSED / "artifacts.json").read_text(encoding="utf-8"))["features"]
    RUNTIME_DATA.mkdir(exist_ok=True)
    for split in ("train", "val", "test"):
        meta = pd.read_parquet(PREPROCESSED / f"{split}_meta.parquet", columns=META_COLUMNS)
        meta.to_parquet(RUNTIME_DATA / f"{split}_meta.parquet", index=False)
        table = pd.read_parquet(
            PREPROCESSED / f"{split}_features.parquet", columns=["row_id", *features]
        )
        table.to_parquet(RUNTIME_DATA / f"{split}_features.parquet", index=False)

    # Use the saved main-model alert flags to select test transactions for the
    # alert queue. Keep only the transaction ID, timestamp and score.
    scores = pd.read_parquet(
        SCORES, columns=["row_id", "Timestamp", "score_lgbm_all", "alert_lgbm_all"]
    )
    alerts = scores.loc[
        scores["alert_lgbm_all"].astype(bool), ["row_id", "Timestamp", "score_lgbm_all"]
    ]
    alerts.rename(columns={"score_lgbm_all": "score"}).to_parquet(
        RUNTIME_DATA / "alerts.parquet", index=False
    )

    for path in sorted(RUNTIME_DATA.glob("*.parquet")):
        print(f"{path.relative_to(config.ROOT)}: {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
