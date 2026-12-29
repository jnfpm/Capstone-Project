"""Password hashing and verification for CLEAR accounts."""

import hashlib
import hmac
import secrets


def _derive(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(
        password.encode(), salt=salt, n=2**17, r=8, p=1, maxmem=256 * 1024**2, dklen=32
    )


def password_hash(password: str) -> str:
    salt = secrets.token_bytes(16)
    return f"scrypt-v1:{salt.hex()}:{_derive(password, salt).hex()}"


def verify(stored: str | None, password: str) -> bool:
    """Missing or malformed credentials never grant access."""
    if not isinstance(stored, str):
        stored = ""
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
