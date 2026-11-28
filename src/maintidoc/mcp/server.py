"""FastMCP maintenance tools server for MaintiDoc.

Exposes exactly 3 tools per AGENTS.md:
1. get_equipment_history
2. get_open_tickets
3. create_ticket (requires HMAC approval token and enforces database idempotency)
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from fastmcp import FastMCP
from sqlalchemy import create_engine, text

from maintidoc.config import Settings, get_settings
from maintidoc.security.approval import (
    ApprovalManager,
    compute_content_hash,
    compute_idempotency_hash,
)

if TYPE_CHECKING:
    from sqlalchemy.engine import Engine

mcp = FastMCP("MaintiDoc-MCP-Tools")


class MaintenanceMCPService:
    """Service backend providing queries and transactional operations for MCP tools."""

    def __init__(
        self,
        settings: Settings | None = None,
        engine: Engine | None = None,
        approval_manager: ApprovalManager | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.engine = engine or create_engine(self.settings.postgres_dsn, pool_pre_ping=True)
        self.approval_manager = approval_manager or ApprovalManager(
            settings=self.settings, engine=self.engine
        )

    def get_equipment_history(self, equipment_id: str) -> list[dict[str, Any]]:
        """Fetch past maintenance intervention records for a piece of equipment."""
        eq_id = equipment_id.strip().upper()
        stmt = text(
            """
            SELECT id, ticket_id, equipment_id, event_date, observation, status
            FROM intervention_history
            WHERE equipment_id = :eq_id
            ORDER BY event_date DESC
            """
        )
        with self.engine.connect() as conn:
            rows = conn.execute(stmt, {"eq_id": eq_id}).mappings().all()
            results: list[dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                # Add formatted citation provenance
                item["citation"] = f"[HIST: {item['ticket_id']}]"
                item["event_date"] = str(item["event_date"])
                item["id"] = str(item["id"])
                results.append(item)
            return results

    def get_open_tickets(self, equipment_id: str) -> list[dict[str, Any]]:
        """Fetch all currently open (non-closed) maintenance tickets for an asset."""
        eq_id = equipment_id.strip().upper()
        stmt = text(
            """
            SELECT id, equipment_id, created_by, title, description, status,
                   idempotency_hash, approval_id, created_at
            FROM tickets
            WHERE equipment_id = :eq_id
              AND status != 'closed'
            ORDER BY created_at DESC
            """
        )
        with self.engine.connect() as conn:
            rows = conn.execute(stmt, {"eq_id": eq_id}).mappings().all()
            results: list[dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                item["citation"] = f"[TICKET: {item['id']}]"
                item["id"] = str(item["id"])
                item["created_by"] = str(item["created_by"])
                item["approval_id"] = str(item["approval_id"]) if item.get("approval_id") else None
                item["created_at"] = (
                    item["created_at"].isoformat() if item.get("created_at") else None
                )
                results.append(item)
            return results

    def create_ticket(
        self,
        equipment_id: str,
        title: str,
        description: str,
        approval_token: str,
        approval_id: str,
        user_id: str,
    ) -> dict[str, Any]:
        """Create a maintenance ticket with verified HMAC approval and database idempotency."""
        eq_id = equipment_id.strip().upper()
        u_id = UUID(str(user_id))
        appr_id = UUID(str(approval_id))

        # 1. Compute content and idempotency hashes
        content_hash = compute_content_hash(eq_id, title, description)
        idemp_hash = compute_idempotency_hash(eq_id, title, content_hash)

        # 2. Check for existing ticket with identical idempotency hash
        check_stmt = text(
            """
            SELECT id, equipment_id, created_by, title, description, status, idempotency_hash, created_at
            FROM tickets
            WHERE idempotency_hash = :idemp_hash
            """
        )
        with self.engine.connect() as conn:
            existing = conn.execute(check_stmt, {"idemp_hash": idemp_hash}).mappings().first()
            if existing:
                res = dict(existing)
                res["id"] = str(res["id"])
                res["created_by"] = str(res["created_by"])
                res["created_at"] = res["created_at"].isoformat() if res.get("created_at") else None
                res["status_code"] = "already_exists"
                res["citation"] = f"[TICKET: {res['id']}]"
                return res

        # 3. Verify and consume the HMAC-SHA256 human approval token
        approval_valid = self.approval_manager.verify_and_consume_approval(
            approval_id=appr_id,
            token=approval_token,
            user_id=u_id,
            equipment_id=eq_id,
            action="create_ticket",
            title=title,
            description=description,
        )
        if not approval_valid:
            return {
                "status_code": "rejected",
                "error": "Invalid, expired, or already-consumed approval token for ticket creation.",
            }

        # 4. Insert new ticket and write audit log in an atomic transaction
        new_ticket_id = uuid4()
        insert_ticket_stmt = text(
            """
            INSERT INTO tickets (id, equipment_id, created_by, title, description, content_hash, status, idempotency_hash, approval_id)
            VALUES (:id, :eq_id, :user_id, :title, :description, :content_hash, 'created', :idemp_hash, :appr_id)
            """
        )
        insert_audit_stmt = text(
            """
            INSERT INTO audit_log (user_id, action, resource_type, resource_id, details)
            VALUES (:user_id, 'CREATE_TICKET', 'ticket', :ticket_id, :details)
            """
        )

        with self.engine.begin() as conn:
            conn.execute(
                insert_ticket_stmt,
                {
                    "id": new_ticket_id,
                    "eq_id": eq_id,
                    "user_id": u_id,
                    "title": title.strip(),
                    "description": description.strip(),
                    "content_hash": content_hash,
                    "idemp_hash": idemp_hash,
                    "appr_id": appr_id,
                },
            )
            conn.execute(
                insert_audit_stmt,
                {
                    "user_id": u_id,
                    "ticket_id": str(new_ticket_id),
                    "details": json.dumps(
                        {
                            "equipment_id": eq_id,
                            "title": title.strip(),
                            "idempotency_hash": idemp_hash,
                            "approval_id": str(appr_id),
                        }
                    ),
                },
            )

        return {
            "status_code": "created",
            "id": str(new_ticket_id),
            "equipment_id": eq_id,
            "created_by": str(u_id),
            "title": title.strip(),
            "description": description.strip(),
            "status": "created",
            "citation": f"[TICKET: {new_ticket_id}]",
            "idempotency_hash": idemp_hash,
        }


# Lazy-initialized service instance for FastMCP decorators.
# Deferred to avoid creating a database engine at module-import time,
# which would fail when the environment is not fully configured.
_mcp_service: MaintenanceMCPService | None = None


def _get_mcp_service() -> MaintenanceMCPService:
    """Return (and lazily create) the singleton MCP service."""
    global _mcp_service
    if _mcp_service is None:
        _mcp_service = MaintenanceMCPService()
    return _mcp_service


@mcp.tool()
def get_equipment_history(equipment_id: str) -> list[dict[str, Any]]:
    """Retrieve historical maintenance interventions for SAN equipment (e.g. SAN-LAB-2000)."""
    return _get_mcp_service().get_equipment_history(equipment_id)


@mcp.tool()
def get_open_tickets(equipment_id: str) -> list[dict[str, Any]]:
    """Retrieve all open maintenance tickets currently registered for SAN equipment."""
    return _get_mcp_service().get_open_tickets(equipment_id)


@mcp.tool()
def create_ticket(
    equipment_id: str,
    title: str,
    description: str,
    approval_token: str,
    approval_id: str,
    user_id: str,
) -> dict[str, Any]:
    """Create a new maintenance ticket after explicit human approval via signed HMAC token."""
    return _get_mcp_service().create_ticket(
        equipment_id=equipment_id,
        title=title,
        description=description,
        approval_token=approval_token,
        approval_id=approval_id,
        user_id=user_id,
    )
