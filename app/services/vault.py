"""Identity vault: PII + the original resume text, encrypted at rest with Fernet (AES-128-CBC + HMAC).

Nothing is lost by blinding: the full original lives here, keyed by candidate_id.
Only the reveal endpoint (logged) and the verification service read it.
"""
import json

from cryptography.fernet import Fernet

from app.config import get_vault_key


def _fernet() -> Fernet:
    return Fernet(get_vault_key())


def seal(payload: dict) -> bytes:
    return _fernet().encrypt(json.dumps(payload).encode())


def unseal(blob: bytes) -> dict:
    return json.loads(_fernet().decrypt(blob))
