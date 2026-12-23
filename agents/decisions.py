"""The rules for the decisions analysts make about alerts; agents/store.py keeps them.

Decisions are appended, never edited or deleted: changing a decision adds a new one, and the
newest is the current decision. Earlier decisions therefore stay available as an audit trail.
Each decision names the analyst who made it, one of config.ANALYSTS.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Literal, get_args

from agents import config

if TYPE_CHECKING:  # only for the annotations: store.py imports this module
    from agents.store import Store

DecisionValue = Literal["escalate", "dismiss", "needs_more_info"]
DECISION_VALUES: tuple[str, ...] = get_args(DecisionValue)
MAX_NOTE_LENGTH = 2000
UNKNOWN_ANALYST = "Unknown analyst"  # shown for decisions saved before names were recorded


@dataclass(frozen=True)
class AnalystDecision:
    row_id: int
    decision: str
    note: str
    recorded_at: str  # ISO 8601 time in UTC.
    # Empty for decisions saved before names were recorded: they have no analyst field.
    analyst: str = ""

    @property
    def analyst_label(self) -> str:
        """The analyst's name, or UNKNOWN_ANALYST for an older decision without one."""
        return self.analyst or UNKNOWN_ANALYST


def latest_decision(row_id: int, store: Store) -> AnalystDecision | None:
    """Return the current decision for an alert, or None if there is none."""
    return store.latest_decision(row_id)


def record_decision(
    row_id: int, decision: str, note: str, store: Store, *, analyst: str
) -> AnalystDecision:
    """Check a decision, append it and return it. analyst is who made it."""
    if isinstance(row_id, bool) or not isinstance(row_id, int):
        raise ValueError("row_id must be an integer.")
    if decision not in DECISION_VALUES:
        raise ValueError(f"decision must be one of: {', '.join(DECISION_VALUES)}.")
    if not isinstance(note, str) or len(note) > MAX_NOTE_LENGTH:
        raise ValueError(f"note must be text of at most {MAX_NOTE_LENGTH} characters.")
    if analyst not in config.ANALYSTS:
        raise ValueError(f"analyst must be one of: {', '.join(config.ANALYSTS)}.")

    saved = AnalystDecision(
        row_id=row_id,
        decision=decision,
        note=note.strip(),
        recorded_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        analyst=analyst,
    )
    store.add_decision(saved)
    return saved
