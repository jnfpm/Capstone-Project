"""Offline checks for the MongoDB account administrator."""

from unittest.mock import MagicMock, Mock

import pytest

from scripts import manage_users as admin


def test_missing_uri_stops_before_connecting(monkeypatch, capsys):
    monkeypatch.setattr(admin.config, "MONGODB_URI", "")
    monkeypatch.setattr("sys.argv", ["manage_users", "activate", "sample"])
    client = Mock()
    monkeypatch.setattr(admin, "MongoClient", client)
    with pytest.raises(SystemExit):
        admin.main()
    client.assert_not_called()
    assert "Configure MONGODB_URI" in capsys.readouterr().err


def test_management_uses_app_connection(monkeypatch):
    uri = "mongodb://example.invalid"
    monkeypatch.setattr(admin.config, "MONGODB_URI", uri)
    monkeypatch.setattr("sys.argv", ["manage_users", "activate", "sample"])
    client = MagicMock()
    monkeypatch.setattr(admin, "MongoClient", client)
    admin.main()
    client.assert_called_once_with(uri, serverSelectionTimeoutMS=5000)
    users = client.return_value.__enter__.return_value["clear"]["users"]
    users.update_one.assert_called_once_with({"username": "sample"}, {"$set": {"is_active": True}})


def test_both_identifiers_are_unique():
    users = Mock()
    admin.ensure_indexes(users)
    users.create_index.assert_any_call("username", unique=True)
    users.create_index.assert_any_call("analyst_label", unique=True)


@pytest.mark.parametrize("username", ["", "New", "first last"])
def test_invalid_username(username):
    with pytest.raises(ValueError):
        admin.create_user(Mock(), username, "Test User", "Test", "sample123!")


@pytest.mark.parametrize("password", ["abc1!", "abcdefgh!", "12345678!", "abcdefgh1 "])
def test_password_requirements(password):
    with pytest.raises(ValueError):
        admin.checked_hash(password)


def test_create_does_not_store_plaintext_or_replace_accounts():
    users = Mock()
    admin.create_user(users, "test", "Test User", "Test", "sample123!")
    doc = users.insert_one.call_args.args[0]
    assert doc.pop("password_hash").startswith("scrypt-v1:")
    assert doc == {
        "username": "test",
        "name": "Test User",
        "analyst_label": "Test",
        "is_active": True,
    }
    users.update_one.assert_not_called()


@pytest.mark.parametrize("action", ["activate", "deactivate", "rename", "reset"])
def test_updates_preserve_identifiers(action):
    users = Mock()
    admin.update_user(users, "test", action, "sample123!")
    query, update = users.update_one.call_args.args
    assert query == {"username": "test"}
    fields = update["$set"]
    if action == "reset":
        assert fields["password_hash"].startswith("scrypt-v1:")
    elif action == "rename":
        assert fields == {"name": "sample123!"}
    else:
        assert fields == {"is_active": action == "activate"}


def test_missing_user():
    users = Mock()
    users.update_one.return_value.matched_count = 0
    with pytest.raises(ValueError, match="Unknown"):
        admin.update_user(users, "missing", "deactivate")
