"""Exercise MongoDB sign-in without a network or real credentials."""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pymongo.errors import ConnectionFailure, OperationFailure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import auth
import credentials


@pytest.fixture(scope="module")
def digest():
    return credentials.password_hash("test only")


@pytest.fixture
def lookup(monkeypatch, digest):
    monkeypatch.setattr(auth.st, "session_state", {})
    monkeypatch.setattr(auth.config, "MONGODB_URI", "mongodb://example.invalid")
    client = MagicMock()
    monkeypatch.setattr(auth, "MongoClient", client)
    users = client.return_value.__enter__.return_value["clear"]["users"]
    users.find_one.return_value = {
        "name": "New Name",
        "analyst_label": "Original",
        "password_hash": digest,
        "is_active": True,
    }
    return users.find_one


def test_sign_in_keeps_only_public_identity_and_uses_stable_label(lookup):
    auth.st.session_state["signed_in_user"] = "demo"
    assert auth.current_analyst() is None
    auth.st.session_state.clear()
    assert auth.sign_in(" Sample ", "test only")
    assert lookup.call_args.args[0] == {"username": "sample"}
    assert auth.st.session_state == {
        "signed_in_account": {"username": "sample", "name": "New Name", "analyst_label": "Original"}
    }
    assert auth.current_analyst() == "Original"
    lookup.assert_called_once()
    auth.st.session_state.clear()
    assert auth.current_analyst() is None


@pytest.mark.parametrize(
    "changes",
    [
        {"is_active": False},
        {"is_active": "true"},
        {"password_hash": "bad"},
        {"password_hash": None},
        {"analyst_label": ""},
        {"name": None},
    ],
)
def test_disabled_or_malformed_account(lookup, changes):
    lookup.return_value.update(changes)
    assert not auth.sign_in("sample", "test only")
    assert auth.current_analyst() is None
    lookup.assert_called_once()


def test_no_local_fallback(lookup, digest, monkeypatch):
    monkeypatch.setenv("DEMO_PASSWORD_HASH", digest)
    lookup.return_value = None
    assert not auth.sign_in("demo", "test only")
    assert auth.current_analyst() is None


def test_wrong_password_is_not_retried(lookup):
    assert not auth.sign_in("sample", "wrong")
    lookup.assert_called_once()
    assert auth.current_analyst() is None


def test_missing_uri_blocks_sign_in(lookup, monkeypatch):
    monkeypatch.setattr(auth.config, "MONGODB_URI", "")
    with pytest.raises(auth.AuthenticationUnavailable):
        auth.sign_in("sample", "test only")
    auth.MongoClient.assert_not_called()


def test_one_transient_failure_recovers(lookup):
    lookup.side_effect = [ConnectionFailure(), lookup.return_value]
    assert auth.sign_in("sample", "test only")
    assert lookup.call_count == 2


@pytest.mark.parametrize(
    "error, attempts", [(ConnectionFailure(), 2), (OperationFailure("denied"), 1)]
)
def test_database_errors_do_not_start_a_session(lookup, error, attempts):
    lookup.side_effect = error
    with pytest.raises(auth.AuthenticationUnavailable):
        auth.sign_in("sample", "test only")
    assert lookup.call_count == attempts
    assert auth.current_analyst() is None
