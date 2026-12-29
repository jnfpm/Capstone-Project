"""Export data for the app and agents to modelling/runtime_data/. The
deployed app has no data/ folder. Only the columns the app reads are copied, so no label
(Is Laundering, Attempt ID, Pattern Type, y) reaches the repository through these files.
Run again after the preprocessing or the model changes. From the project folder:
    uv run python scripts/export_runtime_data.py
"""

import json

import pandas as pd

from clear import config

PREPROCESSED = config.ROOT / "modelling" / "data" / "processed" / "preprocessed"
SCORES = config.ROOT / "modelling" / "models" / "test_scores.parquet"
RUNTIME_DATA = config.ROOT / "modelling" / "runtime_data"

# clear/service.py: the alert's fields, the day's weight, and who is eligible for the daily budget.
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
    # The feature list of the preprocessing, without the label; the model uses a subset of it.
    features = json.loads((PREPROCESSED / "artifacts.json").read_text(encoding="utf-8"))["features"]
    RUNTIME_DATA.mkdir(exist_ok=True)
    for split in ("train", "val", "test"):
        meta = pd.read_parquet(PREPROCESSED / f"{split}_meta.parquet", columns=META_COLUMNS)
        meta.to_parquet(RUNTIME_DATA / f"{split}_meta.parquet", index=False)
        table = pd.read_parquet(
            PREPROCESSED / f"{split}_features.parquet", columns=["row_id", *features]
        )
        table.to_parquet(RUNTIME_DATA / f"{split}_features.parquet", index=False)

    # list_alerts: the model's test alerts, with no ground truth.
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
