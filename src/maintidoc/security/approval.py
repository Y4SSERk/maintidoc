"""Cryptographic human-in-the-loop approval token manager and ticket idempotency."""

from __future__ import annotations

import hashlib
import hmac
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import create_engine, text

from maintidoc.config import Settings, get_settings

if TYPE_CHECKING:
    from sqlalchemy.engine import Engine


def compute_content_hash(equipment_id: str, title: str, description: str) -> str:
    """Compute deterministic SHA-256 hash of the proposed ticket content."""
    payload = f"{equipment_id.strip().upper()}|{title.strip()}|{description.strip()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_idempotency_hash(equipment_id: str, title: str, content_hash: str) -> str:
    """Compute deterministic idempotency hash to enforce unique ticket submission."""
    payload = f"{equipment_id.strip().upper()}|{title.strip()}|{content_hash}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sign_approval_token(
    secret_key: str,
    approval_id: UUID,
    content_hash: str,
    expires_at_iso: str,
) -> str:
    """Generate HMAC-SHA256 signature for approval token."""
    message = f"{approval_id}|{content_hash}|{expires_at_iso}"
    return hmac.new(
        secret_key.encode("utf-8"),
        message.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


class ApprovalManager:
    """Manages cryptographic approval requests, token verification, and single-use consumption."""

    def __init__(self, settings: Settings | None = None, engine: Engine | None = None) -> None:
        self.settings = settings or get_settings()
        self.engine = engine or create_engine(self.settings.postgres_dsn, pool_pre_ping=True)
        self.secret_key = self.settings.approval_secret_key

    def create_approval_request(
        self,
        user_id: UUID,
        equipment_id: str,
        action: str,
        title: str,
        description: str,
        ttl_seconds: int = 300,
    ) -> tuple[UUID, str]:
        """Create an approval request and generate a signed HMAC-SHA256 token.

        Returns:
            Tuple of (approval_id, hmac_token).
        """
        approval_id = uuid4()
        content_hash = compute_content_hash(equipment_id, title, description)
        expires_at = datetime.now(UTC) + timedelta(seconds=ttl_seconds)
        expires_at_iso = expires_at.isoformat()

        token = sign_approval_token(
            secret_key=self.secret_key,
            approval_id=approval_id,
            content_hash=content_hash,
            expires_at_iso=expires_at_iso,
        )

        stmt = text(
            """
            INSERT INTO approvals (id, user_id, equipment_id, action, content_hash, hmac_signature, expires_at, consumed)
            VALUES (:id, :user_id, :eq_id, :action, :content_hash, :hmac_sig, :expires_at, false)
            """
        )
        with self.engine.begin() as conn:
            conn.execute(
                stmt,
                {
                    "id": approval_id,
                    "user_id": user_id,
                    "eq_id": equipment_id.strip().upper(),
                    "action": action,
                    "content_hash": content_hash,
                    "hmac_sig": token,
                    "expires_at": expires_at,
                },
            )

        return approval_id, token

    def verify_and_consume_approval(
        self,
        approval_id: UUID,
        token: str,
        user_id: UUID,
        equipment_id: str,
        action: str,
        title: str,
        description: str,
    ) -> bool:
        """Verify the HMAC signature, expiration, and parameters, then atomically consume the token.

        Guarantees single-use consumption: once consumed, the token can never be reused.
        """
        expected_content_hash = compute_content_hash(equipment_id, title, description)

        with self.engine.begin() as conn:
            # Select and lock the approval record FOR UPDATE
            select_stmt = text(
                """
                SELECT id, user_id, equipment_id, action, content_hash, hmac_signature, expires_at, consumed
                FROM approvals
                WHERE id = :id
                FOR UPDATE
                """
            )
            row = conn.execute(select_stmt, {"id": approval_id}).mappings().first()
            if not row:
                return False

            # Check consumed status
            if row["consumed"]:
                return False

            # Check expiration
            expires_at: datetime = row["expires_at"]
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=UTC)
            now_utc = datetime.now(UTC)
            if now_utc > expires_at:
                return False

            # Check matching user, equipment, action, and content hash
            if (
                row["user_id"] != user_id
                or row["equipment_id"] != equipment_id.strip().upper()
                or row["action"] != action
                or row["content_hash"] != expected_content_hash
            ):
                return False

            # Cryptographic HMAC verification using constant-time comparison
            expected_token = sign_approval_token(
                secret_key=self.secret_key,
                approval_id=approval_id,
                content_hash=expected_content_hash,
                expires_at_iso=expires_at.isoformat(),
            )
            if not hmac.compare_digest(row["hmac_signature"], token) or not hmac.compare_digest(
                token, expected_token
            ):
                return False

            # Atomically mark as consumed
            update_stmt = text(
                """
                UPDATE approvals
                SET consumed = true, consumed_at = NOW()
                WHERE id = :id AND consumed = false
                """
            )
            res = conn.execute(update_stmt, {"id": approval_id})
            return res.rowcount == 1
