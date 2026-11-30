"""Application tools available to the CLEAR chat assistant."""

from __future__ import annotations

from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]
from anthropic import APIError as AnthropicAPIError
from google.genai.errors import APIError as GoogleAPIError

from agents.chat_agent import ChatTool, ToolExecutionError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCORES_PATH = PROJECT_ROOT / "aml" / "models" / "test_scores.parquet"


def _list_alerts(arguments: dict[str, object]) -> dict[str, object]:
    limit = arguments.get("limit", 5)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 20:
        raise ToolExecutionError("limit must be an integer between 1 and 20.")
    if not SCORES_PATH.is_file():
        raise ToolExecutionError(f"Saved test scores are missing: {SCORES_PATH}.")

    try:
        scores = pd.read_parquet(
            SCORES_PATH,
            columns=["row_id", "Timestamp", "score_lgbm_all", "alert_lgbm_all"],
        )
    except (OSError, ValueError) as error:
        raise ToolExecutionError(f"Could not read the saved test scores: {error}") from error

    alerts = scores.loc[scores["alert_lgbm_all"].astype(bool)].copy()
    alerts = alerts.sort_values(
        ["Timestamp", "score_lgbm_all"], ascending=[True, False]
    ).head(limit)
    return {
        "alerts": [
            {
                "row_id": int(row.row_id),
                "timestamp": row.Timestamp.isoformat(),
                "score": float(row.score_lgbm_all),
            }
            for row in alerts.itertuples(index=False)
        ]
    }


def _review_alert(arguments: dict[str, object]) -> dict[str, object]:
    row_id = arguments.get("row_id")
    if isinstance(row_id, bool) or not isinstance(row_id, int):
        raise ToolExecutionError("row_id must be an integer.")

    from agents.service import review_alert

    try:
        result = review_alert(row_id)
    except (
        AnthropicAPIError,
        FileNotFoundError,
        GoogleAPIError,
        ImportError,
        KeyError,
        RuntimeError,
        ValueError,
    ) as error:
        raise ToolExecutionError(str(error)) from error

    return {
        "alert_id": result.alert_id,
        "score": result.score,
        "model_reasons": list(result.reasons),
        "prosecution": [
            {"claim": finding.claim, "evidence_ids": finding.evidence_ids}
            for finding in result.debate.prosecution.findings
        ],
        "defense": [
            {"claim": finding.claim, "evidence_ids": finding.evidence_ids}
            for finding in result.debate.defense.findings
        ],
        "defense_reply": (
            [
                {
                    "prosecution_finding": reply.prosecution_finding,
                    "position": reply.position,
                    "claim": reply.claim,
                    "evidence_ids": reply.evidence_ids,
                }
                for reply in result.defense_reply.replies
            ]
            if result.defense_reply is not None
            else []
        ),
        "mediation": (
            [
                {
                    "prosecution_finding": finding.prosecution_finding,
                    "outcome": finding.outcome,
                    "assessment": finding.assessment,
                    "evidence_ids": finding.evidence_ids,
                    "open_questions": finding.open_questions,
                }
                for finding in result.mediation.findings
            ]
            if result.mediation is not None
            else []
        ),
    }


CHAT_TOOLS = (
    ChatTool(
        name="list_alerts",
        description="List eligible saved test alerts. This reads local data and makes no model calls.",
        parameters={
            "type": "object",
            "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 20}},
            "required": ["limit"],
            "additionalProperties": False,
        },
        execute=_list_alerts,
    ),
    ChatTool(
        name="review_alert",
        description=(
            "Run the full prosecution, defense, reply, and mediator review for one alert row_id. "
            "This can make up to six additional model calls."
        ),
        parameters={
            "type": "object",
            "properties": {"row_id": {"type": "integer"}},
            "required": ["row_id"],
            "additionalProperties": False,
        },
        execute=_review_alert,
    ),
)
