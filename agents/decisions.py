"""Save and read the decisions analysts make about alerts.

Decisions are appended, never edited or deleted: changing a decision adds a new
row, and the newest row is the current decision. Earlier decisions therefore
stay available as an audit trail.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, get_args

from agents import config

DecisionValue = Literal["escalate", "dismiss", "needs_more_info"]
DECISION_VALUES: tuple[str, ...] = get_args(DecisionValue)
MAX_NOTE_LENGTH = 2000


@dataclass(frozen=True)
class AnalystDecision:
    row_id: int
    decision: str
    note: str
    recorded_at: str  # ISO 8601 time in UTC.


def _connect(path: Path) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute(
        "CREATE TABLE IF NOT EXISTS analyst_decisions ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "row_id INTEGER NOT NULL, "
        "decision TEXT NOT NULL, "
        "note TEXT NOT NULL, "
        "recorded_at TEXT NOT NULL)"
    )
    return connection


def latest_decision(
    row_id: int, *, path: Path | None = None
) -> AnalystDecision | None:
    """Return the current decision for an alert, or None if there is none."""
    with closing(_connect(path or config.DECISIONS_DB_PATH)) as connection, connection:
        row = connection.execute(
            "SELECT row_id, decision, note, recorded_at FROM analyst_decisions "
            "WHERE row_id = ? ORDER BY id DESC LIMIT 1",
            (row_id,),
        ).fetchone()
    return AnalystDecision(*row) if row else None


def record_decision(
    row_id: int, decision: str, note: str = "", *, path: Path | None = None
) -> AnalystDecision:
    """Append a decision for an alert and return it."""
    if isinstance(row_id, bool) or not isinstance(row_id, int):
        raise ValueError("row_id must be an integer.")
    if decision not in DECISION_VALUES:
        raise ValueError(f"decision must be one of: {', '.join(DECISION_VALUES)}.")
    if not isinstance(note, str) or len(note) > MAX_NOTE_LENGTH:
        raise ValueError(f"note must be text of at most {MAX_NOTE_LENGTH} characters.")

    saved = AnalystDecision(
        row_id=row_id,
        decision=decision,
        note=note.strip(),
        recorded_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    with closing(_connect(path or config.DECISIONS_DB_PATH)) as connection, connection:
        connection.execute(
            "INSERT INTO analyst_decisions (row_id, decision, note, recorded_at) "
            "VALUES (?, ?, ?, ?)",
            (saved.row_id, saved.decision, saved.note, saved.recorded_at),
        )
    return saved
