"""Prepare one alert's evidence and hand it to the agents.

build_alert_case scores the alert and collects its evidence, without calling a language model.
review_alert does the same and then starts the debate between the agents.
"""

import importlib
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import pandas as pd

from clear.case_context import ALERT_FIELDS, CaseContext, build_case_context
from clear.case_data import load_case_data, load_older_history
from clear.contracts import DefenseReply, MediatorResolution
from clear.llm import TextGenerator
from clear.orchestrator import DebateResult, review_case, run_mediated_debate
from clear.regulation_retriever import retrieve_regulations
from clear.store import Store

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# The trained model and the data it scores live in the same folder.
MODELLING_ROOT = PROJECT_ROOT / "modelling"
# The deployed app has no data/ folder, so it reads these copies, which are saved in git and don't
# include the laundering labels. scripts/export_runtime_data.py creates them.
DEFAULT_FEATURES_DIR = MODELLING_ROOT / "runtime_data"
DEFAULT_MODEL_PATH = MODELLING_ROOT / "models" / "txn_scorer.joblib"
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class AlertReview:
    """The result of a review: the model's score and reasons, the debate and the mediation."""

    alert_id: str
    score: float
    reasons: tuple[str, ...]
    debate: DebateResult
    defense_reply: DefenseReply | None = None
    mediation: MediatorResolution | None = None


def _get_modeling_module():
    """Load the scoring code that the saved model needs in order to open."""
    # The saved model remembers that its code was called "sample_modeling" and only opens if it
    # finds that same name, so we add its folder to the places Python looks in.
    source_dir = MODELLING_ROOT / "src"
    source_path = str(source_dir.resolve())
    if source_path not in sys.path:
        sys.path.insert(0, source_path)

    # Another module could have the same name, so we make sure we loaded ours.
    modeling = importlib.import_module("sample_modeling")
    expected_file = (source_dir / "sample_modeling.py").resolve()
    if Path(modeling.__file__).resolve() != expected_file:
        raise ImportError(
            "A different module named 'sample_modeling' is already imported; "
            f"expected {expected_file}."
        )
    return modeling


def _find_alert(
    row_id: int, features_dir: Path
) -> tuple[str, pd.Timestamp]:
    """Find which data split (train, val or test) has the alert, and when it happened."""
    # We don't know which split the alert is in, so we look in all three.
    matches = []
    for split in SPLITS:
        meta_path = features_dir / f"{split}_meta.parquet"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing split metadata: {meta_path}")
        rows = pd.read_parquet(
            meta_path,
            columns=["row_id", "Timestamp"],
            filters=[("row_id", "==", row_id)],
        )
        if not rows.empty:
            matches.append((split, pd.Timestamp(rows.iloc[0]["Timestamp"])))

    # A transaction should be in exactly one split. If it's in none, we don't know it; if it's in
    # two, something is wrong with the data.
    if not matches:
        raise KeyError(f"No prepared feature row found for row_id={row_id}.")
    if len(matches) > 1:
        raise ValueError(f"row_id={row_id} appears in multiple data splits.")
    return matches[0]


def _load_day(
    split: str,
    timestamp: pd.Timestamp,
    features_dir: Path,
    feature_names: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the transactions that compete with the alert that day: model features and metadata."""
    # A day goes from midnight to midnight.
    start = timestamp.normalize()
    end = start + pd.Timedelta(days=1)
    meta_path = features_dir / f"{split}_meta.parquet"
    feature_path = features_dir / f"{split}_features.parquet"

    # Load everything that happened that day. An empty day or a repeated transaction means the
    # data is wrong, so we stop.
    meta = pd.read_parquet(
        meta_path,
        filters=[("Timestamp", ">=", start), ("Timestamp", "<", end)],
    )
    if meta.empty:
        raise ValueError(f"No rows found for {start.date()} in the {split} split.")

    if meta["row_id"].duplicated().any():
        raise ValueError("Duplicate row_id in metadata rows.")

    # Not every transaction of the day competes to be an alert, so we keep only the ones that do,
    # using the same rule as when the model was evaluated (eval_mask in sample_modeling.py). These
    # columns only describe how the data was sampled and say nothing about whether a transaction
    # is suspicious.
    required = {"own_date_split", "seed_from", "seed_to", "weight"}
    missing = required - set(meta.columns)
    if missing:
        raise ValueError(f"Missing AML metadata columns: {sorted(missing)}")
    eligible = (meta["own_date_split"].astype(str) == split) & (
        (meta["seed_from"] == 1) | (meta["seed_to"] == 1)
    )
    meta = meta.loc[eligible]
    if meta.empty:
        raise ValueError("No eligible rows for the daily alert budget.")

    # Now we load what the model needs to know about each of those transactions.
    meta = meta.sort_values("row_id").reset_index(drop=True)
    row_ids = meta["row_id"].tolist()
    features = pd.read_parquet(
        feature_path,
        columns=["row_id", *feature_names],
        filters=[("row_id", "in", row_ids)],
    )

    # Every transaction must appear once in each file. If they didn't match, we could end up
    # giving one transaction the evidence of another.
    if features["row_id"].duplicated().any():
        raise ValueError("Duplicate row_id in feature rows.")
    if len(features) != len(meta) or set(features["row_id"]) != set(row_ids):
        raise ValueError("Feature rows and metadata rows do not match for this day.")

    # The two tables may come in different orders, so we line them up: row 5 has to be the same
    # transaction in both.
    features = features.set_index("row_id").loc[row_ids, list(feature_names)]
    return features.reset_index(drop=True), meta


@dataclass(frozen=True)
class AlertCase:
    """The case folder: everything we know about the alert before the agents see it."""

    alert_id: str
    timestamp: pd.Timestamp
    score: float
    reasons: tuple[str, ...]
    context: CaseContext


def build_alert_case(
    row_id: int,
    *,
    store: Store,
    features_dir: Path = DEFAULT_FEATURES_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
    related_transactions: Sequence[Mapping[str, object]] | None = None,
) -> AlertCase:
    """Score one alert and collect its evidence, without calling a language model.

    The whole day is scored, not only this transaction, because an alert is one of the most
    suspicious transactions of its day.

    store is where the transactions are kept (clear/store.py). The alert's history is read from
    it, unless the caller gives its own related_transactions.
    """
    # Python treats True and False as numbers, so we have to refuse them ourselves.
    if isinstance(row_id, bool) or not isinstance(row_id, int):
        raise TypeError("row_id must be an integer.")

    features_dir = Path(features_dir)
    model_path = Path(model_path)
    # First, find out where the alert is and when it happened.
    split, timestamp = _find_alert(row_id, features_dir)

    # The trained model tells us which features it was trained with.
    modeling = _get_modeling_module()
    bundle = modeling.load_bundle(model_path)
    feature_names = bundle.get("features") or getattr(bundle["model"], "features", None)
    if not feature_names:
        raise ValueError("The saved scorer does not list its input features.")

    # An alert is one of the most suspicious transactions of its day, so we can't score it alone:
    # we score the whole day and compare.
    X_day, meta_day = _load_day(split, timestamp, features_dir, feature_names)
    scored = modeling.score_transactions(bundle, X_day, meta_day, explain=False)

    # Now find our transaction in the results. If the model didn't flag it, there is nothing to
    # review.
    target_rows = meta_day.index[meta_day["row_id"] == row_id].tolist()
    if len(target_rows) != 1:
        raise ValueError(f"row_id={row_id} is not eligible for the daily alert budget.")
    target_index = target_rows[0]
    model_output = scored.iloc[target_index].to_dict()
    if not bool(model_output.get("alert", False)):
        raise ValueError(f"row_id={row_id} is not in the model's daily alert set.")

    # Explaining a score is slow, so we only ask the model for the reasons behind this one.
    explained = modeling.score_transactions(
        bundle,
        X_day.iloc[[target_index]],
        meta_day.iloc[[target_index]],
        explain=True,
    )
    if "reasons" in explained.columns:
        model_output["reasons"] = explained.iloc[0]["reasons"]

    # The agents only see the fields on this list. The laundering labels aren't on it, so they
    # never get to see the answer.
    alert_row = meta_day.iloc[target_index].to_dict()
    alert_row.update(X_day.iloc[target_index].to_dict())
    alert = {field: alert_row[field] for field in ALERT_FIELDS if field in alert_row}

    # The agents also need to know what these two accounts did recently. history_note tells them
    # how far we looked and what may be missing.
    history_note = "Related transaction history was supplied by the caller."
    older_history = None
    if related_transactions is None:
        try:
            case_data = load_case_data(row_id, alert, store)
            related_transactions = case_data.transactions
            # Older transfers are only loaded if an agent asks for them.
            older_history = partial(
                load_older_history, store, str(row_id), alert["acct_from"],
                alert["acct_to"], timestamp,
            )
            history_note = case_data.coverage_note
        except FileNotFoundError as error:
            # Without the history file we can still review the alert, but the agents have to know
            # about it: "we couldn't look" is not the same as "there were no transfers".
            related_transactions = ()
            history_note = (
                "Related transaction history was not retrieved because the source data is missing: "
                f"{error}"
            )

    # To find the laws that matter for this case, we search with its own words (payment formats,
    # currencies, countries and the model's reasons) plus a few general money-laundering terms.
    explanation = model_output.get("reasons", "")
    if isinstance(explanation, Sequence) and not isinstance(explanation, str):
        explanation = " ".join(str(reason) for reason in explanation)
    elif not isinstance(explanation, str):
        explanation = ""
    case_terms = [
        str(alert.get(field, ""))
        for field in ("Payment Format", "country_from", "country_to")
    ]
    for transaction in related_transactions:
        if isinstance(transaction, Mapping):
            case_terms.extend(
                str(transaction.get(field, ""))
                for field in ("Payment Format", "Payment Currency", "country_from", "country_to")
            )
    regulation_query = " ".join(
        [
            *case_terms,
            explanation,
            "suspicious transaction monitoring payment transfer payer payee risk factors",
        ]
    )
    # The date matters: a rule that came later shouldn't be applied to an older case.
    regulation_result = retrieve_regulations(
        regulation_query,
        case_date=timestamp.date(),
    )

    # Everything goes into one case folder: the alert, the transfers, the model's result and the
    # laws we found. We also add three notes about our own searches, so the agents know their
    # limits.
    context: CaseContext = build_case_context(
        alert_id=str(row_id),
        alert=alert,
        transactions=related_transactions,
        model_output=model_output,
        additional_evidence=[
            {
                "id": f"history-{row_id}-coverage",
                "source": "case_record",
                "reference": f"history lookup for alert {row_id}",
                "description": history_note,
            },
            {
                "id": f"regulation-search-{row_id}-coverage",
                "source": "case_record",
                "reference": f"regulation search for alert {row_id}",
                "description": regulation_result.coverage_note,
            },
            {
                "id": f"regulation-search-{row_id}-topics",
                "source": "case_record",
                "reference": f"topics used to retrieve regulations for alert {row_id}",
                "description": (
                    "Retrieved AML topics: "
                    + (", ".join(regulation_result.query_topics) or "no specific topic identified")
                ),
            },
        ] + [passage.as_evidence() for passage in regulation_result.passages],
    )

    # The folder also carries the search for older transfers, in case an agent needs it.
    context = replace(context, older_history=older_history)

    # The model's reasons can come as one text, a list or nothing, so we turn them into one
    # format.
    reasons = model_output.get("reasons")
    reason_list: tuple[str, ...]
    if isinstance(reasons, str):
        reason_list = (reasons,)
    elif isinstance(reasons, Sequence):
        reason_list = tuple(str(reason) for reason in reasons)
    else:
        reason_list = ()

    return AlertCase(
        alert_id=str(row_id),
        timestamp=timestamp,
        score=float(model_output["score"]),
        reasons=reason_list,
        context=context,
    )


def review_alert(
    row_id: int,
    *,
    store: Store,
    features_dir: Path = DEFAULT_FEATURES_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
    related_transactions: Sequence[Mapping[str, object]] | None = None,
    text_generator: TextGenerator | None = None,
    mediate: bool = True,
) -> AlertReview:
    """Prepare the alert's case, then let the agents review it. This makes paid model calls.

    1. Prosecution and Defense each write a report, without seeing the other's.
    2. Defense replies to Prosecution, and Prosecution answers back.
    3. Defense replies once more, only if some points are still open.
    4. The Mediator assesses the case, only if the debate finished without errors.

    With mediate=False, only step 1 happens. The other options are the same as in
    build_alert_case; text_generator replaces the real model in tests and demos.
    """
    # The agents need the case folder before they can start.
    case = build_alert_case(
        row_id,
        store=store,
        features_dir=features_dir,
        model_path=model_path,
        related_transactions=related_transactions,
    )
    context = case.context

    # Normally we run the full debate with the Mediator. Without mediation, we only get the two
    # separate reports.
    if mediate:
        mediated = run_mediated_debate(context, text_generator=text_generator)
        debate = mediated.debate
        defense_reply = debate.defense_reply
        mediation = mediated.mediation
    else:
        debate = review_case(context, text_generator=text_generator)
        defense_reply = None
        mediation = None

    # The analyst gets the model's result and the agents' work together.
    return AlertReview(
        alert_id=case.alert_id,
        score=case.score,
        reasons=case.reasons,
        debate=debate,
        defense_reply=defense_reply,
        mediation=mediation,
    )
