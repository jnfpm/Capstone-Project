"""Local accounts for the CLEAR prototype. No model or database access."""

import hashlib
import hmac
import os
import secrets
from pathlib import Path

from dotenv import dotenv_values

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"

# Keep first names stable so existing decisions still belong to the same analysts.
ACCOUNTS = {
    "mariana.martins": "Mariana Martins",
    "joana.martins": "Joana Martins",
    "maiara.almada": "Maiara Almada",
    "daniyal.ahmad": "Daniyal Ahmad",
    "demo": "Demo",
}


def hash_key(username: str) -> str:
    return username.split(".")[0].upper() + "_PASSWORD_HASH"


def _derive(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(
        password.encode(), salt=salt, n=2**17, r=8, p=1, maxmem=256 * 1024**2, dklen=32
    )


def password_hash(password: str) -> str:
    salt = secrets.token_bytes(16)
    return f"scrypt-v1:{salt.hex()}:{_derive(password, salt).hex()}"


def verify(username: str, password: str) -> bool:
    """Missing or malformed credentials never grant access."""
    # Local password resets must take effect even if Streamlit inherited older hashes.
    # Hosted deployments without a local file use environment secrets instead.
    hashes = dotenv_values(ENV_FILE, interpolate=False) if ENV_FILE.is_file() else os.environ
    stored = (hashes.get(hash_key(username)) or "") if username in ACCOUNTS else ""
    try:
        version, salt_hex, digest_hex = stored.split(":")
        salt, expected = bytes.fromhex(salt_hex), bytes.fromhex(digest_hex)
        if version != "scrypt-v1" or len(salt) != 16 or len(expected) != 32:
            raise ValueError
    except ValueError:
        # Keep the same password verification cost for unknown users.
        _derive(password, bytes(16))
        return False
    return hmac.compare_digest(_derive(password, salt), expected) and bool(password)
