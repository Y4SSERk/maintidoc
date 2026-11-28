"""Unit tests for cryptographic HMAC approval token generation and content hashing."""

from __future__ import annotations

from uuid import uuid4

from maintidoc.security.approval import (
    compute_content_hash,
    compute_idempotency_hash,
    sign_approval_token,
)


def test_compute_content_hash_deterministic():
    h1 = compute_content_hash("SAN-LAB-2000", "Titre A", "Description 1")
    h2 = compute_content_hash("san-lab-2000", "Titre A", "Description 1")
    assert h1 == h2
    assert len(h1) == 64

    # Any change modifies hash
    h3 = compute_content_hash("SAN-LAB-2000", "Titre B", "Description 1")
    assert h1 != h3


def test_compute_idempotency_hash_deterministic():
    content_hash = "abc123def456"
    h1 = compute_idempotency_hash("SAN-LAB-2000", "Remplacement", content_hash)
    h2 = compute_idempotency_hash("san-lab-2000", "Remplacement", content_hash)
    assert h1 == h2
    assert len(h1) == 64


def test_sign_approval_token_and_tamper_detection():
    secret = "test_super_secret_key"
    appr_id = uuid4()
    content_hash = "1111222233334444555566667777888899990000aaaabbbbccccddddeeeeffff"
    expires_iso = "2026-11-26T12:00:00+00:00"

    token = sign_approval_token(secret, appr_id, content_hash, expires_iso)
    assert len(token) == 64  # SHA-256 hex digest

    # Tampered approval_id produces different token
    token_bad_id = sign_approval_token(secret, uuid4(), content_hash, expires_iso)
    assert token != token_bad_id

    # Tampered content hash produces different token
    token_bad_hash = sign_approval_token(secret, appr_id, "different_hash", expires_iso)
    assert token != token_bad_hash

    # Tampered expiration produces different token
    token_bad_exp = sign_approval_token(secret, appr_id, content_hash, "2026-11-26T12:05:00+00:00")
    assert token != token_bad_exp
