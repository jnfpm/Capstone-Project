"""Central configuration for the agent.

Set PROVIDER to ``google`` or ``anthropic`` in the project-root .env file.
MODEL uses the provider-specific default below and can be overridden there.
ANTHROPIC_MAX_TOKENS sets the Anthropic response budget (positive integer, default 8192).
Store provider credentials in .env; never commit that file.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Find .env in the project folder, even when Python starts in another folder.
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

PROVIDER = os.getenv("PROVIDER", "google").strip().lower()
if PROVIDER not in ("google", "anthropic"):
    raise ValueError(f"PROVIDER must be 'google' or 'anthropic', not {PROVIDER!r}.")

# Choose the key that belongs to this provider. Never print its value.
KEY_NAME = {
    "google": "GOOGLE_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}[PROVIDER]
API_KEY = os.getenv(KEY_NAME, "")

# These are fallback models. MODEL in .env can choose a different model.
# For example, setting MODEL to Opus takes priority over the Haiku fallback.
MODELS = {
    "google": "gemini-flash-lite-latest",
    "anthropic": "claude-haiku-5-5",
}
MODEL = os.getenv("MODEL", MODELS[PROVIDER]).strip()

# The assistant chat (aml/app/pages/assistant.py) has its own model, so it can be tuned
# without changing the prosecution, defense and mediator, which keep MODEL.
# CHAT_MODEL in .env overrides this fallback.
CHAT_MODELS = {
    "google": MODEL,
    "anthropic": "claude-sonnet-5-5",
}
CHAT_MODEL = os.getenv("CHAT_MODEL", CHAT_MODELS[PROVIDER]).strip()

# Only the two investigators reuse their growing conversation. Set
# PROMPT_CACHING=false in .env to compare runs without caching.
PROMPT_CACHING = os.getenv("PROMPT_CACHING", "true").strip().lower() in ("true", "1", "yes")

# Long evidence IDs also consume response tokens. The first live review was cut
# off at 1200; a later two-stage evaluation also hit 4096. Allow more room
# without hard-coding the budget in the API call or requesting longer reports.
# This is an upper limit, not a guarantee that every report will fit.
# A token is a small piece of text. This limit includes the written report
# and its evidence IDs. It allows a longer answer; it does not ask for one.
try:
    ANTHROPIC_MAX_TOKENS = int(os.getenv("ANTHROPIC_MAX_TOKENS", "8192"))
except ValueError as error:
    raise ValueError("ANTHROPIC_MAX_TOKENS must be a positive integer.") from error
if ANTHROPIC_MAX_TOKENS <= 0:
    raise ValueError("ANTHROPIC_MAX_TOKENS must be a positive integer.")

# Analyst decisions are saved in a local SQLite file. The default lives under
# data/, which is not committed. Set DECISIONS_DB_PATH to store it elsewhere.
DECISIONS_DB_PATH = Path(
    os.getenv("DECISIONS_DB_PATH", str(ROOT / "data" / "analyst_decisions.sqlite3"))
)

# The analysts who can sign in to the app, comma-separated. Each decision is saved with the
# analyst's name. Picking a name is an identity label for the audit trail, not authentication.
ANALYSTS = tuple(
    name.strip()
    for name in os.getenv("ANALYSTS", "Maiara,Joana,Mariana,Daniyal").split(",")
    if name.strip()
)
if not ANALYSTS:
    raise ValueError("ANALYSTS must list at least one analyst name.")

# Set: transactions and analyst decisions live in MongoDB Atlas (see agents/store.py).
# Empty: the local files under aml/data and DECISIONS_DB_PATH. Never print its value.
MONGODB_URI = os.getenv("MONGODB_URI", "")

# Tracing policy (see docs/TRACING.md). Langfuse reads its own keys from .env:
# LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_BASE_URL.
# Prompts and responses are recorded because the data is the synthetic IBM AML
# dataset. Set TRACE_CONTENT=false to keep them out of traces (for real data).
TRACE_CONTENT = os.getenv("TRACE_CONTENT", "true").strip().lower() not in ("false", "0", "no")

# Development only: DEMO_REVIEW=true adds a "Run demo review" button to the case page.
# It fills the review with made-up text (agents/demo_review.py) and makes no model calls.
DEMO_REVIEW = os.getenv("DEMO_REVIEW", "false").strip().lower() in ("true", "1", "yes")
