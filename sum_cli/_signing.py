"""The signer's limit refusals, for the CLI commands that sign receipts.

sign_jose_envelope refuses a protected header or a JCS payload over the limits
the verifiers apply (a long kid makes the header too long), or a payload number
above 2^53 - 1 in magnitude, with a ValueError whose message holds
"; the limit is ". The CLI reports that as a usage error (exit 2), and checks
it before --gen-key writes a key.
"""

from __future__ import annotations

from typing import Any, Callable

_REFUSAL_MARK = "; the limit is "


def size_refusal(exc: BaseException) -> str | None:
    """The signer's limit refusal message, or None for any other error."""
    text = str(exc)
    return text if isinstance(exc, ValueError) and _REFUSAL_MARK in text else None


def dry_run_refusal(sign: Callable[..., Any], payload: dict, kid: str) -> str | None:
    """Sign payload under kid with a throwaway Ed25519 key and return the
    signer's limit refusal, or None. The refusal depends on the kid and the
    payload, not on the key, so a refused receipt leaves no key behind."""
    import base64

    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    def b64u(raw: bytes) -> str:
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")

    sk = Ed25519PrivateKey.generate()
    raw = serialization.Encoding.Raw
    jwk = {
        "kty": "OKP", "crv": "Ed25519",
        "d": b64u(sk.private_bytes(raw, serialization.PrivateFormat.Raw, serialization.NoEncryption())),
        "x": b64u(sk.public_key().public_bytes(raw, serialization.PublicFormat.Raw)),
    }
    try:
        sign(payload, private_jwk=jwk, kid=kid)
    except ValueError as exc:
        refusal = size_refusal(exc)
        if refusal is None:
            raise
        return refusal
    return None
