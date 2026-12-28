"""Exercise local authentication without using any deployed credentials."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import auth
import credentials


@pytest.fixture
def session(monkeypatch, tmp_path):
    monkeypatch.setattr(credentials, "ENV_FILE", tmp_path / ".env")
    state = {}
    monkeypatch.setattr(auth.st, "session_state", state)
    monkeypatch.setattr(auth.config, "ANALYSTS", ("Mariana", "Demo"))
    monkeypatch.setenv("DEMO_PASSWORD_HASH", credentials.password_hash("local test only"))
    return state


def test_sign_in_and_clear(session):
    assert auth.current_analyst() is None
    assert auth.sign_in(" Demo ", "local test only")
    assert auth.current_analyst() == "Demo"
    session.clear()
    assert auth.current_analyst() is None


@pytest.mark.parametrize("username", ["demo", "unknown", "demo.other", "mariana.martins"])
def test_invalid_credentials_do_not_start_a_session(session, monkeypatch, username):
    monkeypatch.delenv("MARIANA_PASSWORD_HASH", raising=False)
    assert not auth.sign_in(username, "wrong" if username == "demo" else "local test only")
    assert auth.current_analyst() is None


def test_bad_hash_is_rejected(session, monkeypatch):
    monkeypatch.setenv("DEMO_PASSWORD_HASH", "invalid")
    assert not auth.sign_in("demo", "local test only")


def test_disabled_account_cannot_log_in(session, monkeypatch):
    monkeypatch.setattr(auth.config, "ANALYSTS", ("Mariana",))
    assert not auth.sign_in("demo", "local test only")


def test_existing_decision_label(session, monkeypatch):
    monkeypatch.setenv("MARIANA_PASSWORD_HASH", credentials.password_hash("test"))
    assert auth.sign_in("mariana.martins", "test")
    assert auth.current_analyst() == "Mariana"


def test_local_reset_overrides_stale_environment(session):
    key = credentials.hash_key("demo")
    new_hash = credentials.password_hash("new test password")
    credentials.ENV_FILE.write_text(f"{key}={new_hash}\n", encoding="utf-8")
    assert not auth.sign_in("demo", "local test only")
    assert auth.sign_in("demo", "new test password")
