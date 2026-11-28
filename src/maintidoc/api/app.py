"""MaintiDoc HTTP API (FastAPI): the single authenticated boundary for all clients.

Run:  uv run uvicorn maintidoc.api.app:app --host 0.0.0.0 --port 8000

Every endpoint except /health, /metrics and /auth/login requires `Authorization: Bearer <token>`.
User identity and access groups are resolved server-side from the session; clients cannot
choose them.
"""

from __future__ import annotations

import hashlib
import logging
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import PlainTextResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from sqlalchemy import text
from starlette.concurrency import run_in_threadpool

from maintidoc.config import Settings, get_settings
from maintidoc.mcp.server import MaintenanceMCPService
from maintidoc.observability import METRICS, configure_logging
from maintidoc.orchestration.graph import WorkflowOrchestrator
from maintidoc.security.approval import ApprovalManager
from maintidoc.security.auth import AuthError, AuthService, Principal, audit
from maintidoc.storage.minio import MinIOStorageAdapter
from maintidoc.storage.postgres import PostgresStorageAdapter
from maintidoc.storage.qdrant import QdrantStorageAdapter

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from starlette.responses import Response

logger = logging.getLogger("maintidoc.api")

MAX_IMAGES = 3
MAX_IMAGE_BYTES = 8 * 1024 * 1024
ALLOWED_IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp"}


@dataclass
class Services:
    settings: Settings
    auth: AuthService
    postgres: PostgresStorageAdapter
    qdrant: QdrantStorageAdapter
    minio: MinIOStorageAdapter
    approvals: ApprovalManager
    mcp: MaintenanceMCPService
    orchestrator: WorkflowOrchestrator


def build_services(settings: Settings | None = None) -> Services:
    """Wire every service once, sharing one PostgreSQL pool."""
    cfg = settings or get_settings()
    postgres = PostgresStorageAdapter(cfg)
    approvals = ApprovalManager(cfg, engine=postgres.engine)
    mcp_svc = MaintenanceMCPService(cfg, engine=postgres.engine, approval_manager=approvals)
    return Services(
        settings=cfg,
        auth=AuthService(cfg, engine=postgres.engine),
        postgres=postgres,
        qdrant=QdrantStorageAdapter(cfg),
        minio=MinIOStorageAdapter(cfg),
        approvals=approvals,
        mcp=mcp_svc,
        orchestrator=WorkflowOrchestrator(cfg, mcp_service=mcp_svc, approval_manager=approvals),
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    if not hasattr(app.state, "services"):
        app.state.services = build_services(settings)
    yield


app = FastAPI(title="MaintiDoc API", version="0.2.0", lifespan=lifespan)
_bearer = HTTPBearer(auto_error=False)


@app.middleware("http")
async def request_context(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["x-request-id"] = request_id
        return response
    finally:
        elapsed = time.perf_counter() - start
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        METRICS.observe_request(request.method, path, status, elapsed)
        logger.info(
            "request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": path,
                "status": status,
                "duration_ms": round(elapsed * 1000, 1),
            },
        )


# ------------------------------------------------------------------------------ dependencies


def services(request: Request) -> Services:
    svc: Services = request.app.state.services
    return svc


def principal(
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    svc: Annotated[Services, Depends(services)],
) -> Principal:
    if creds is None:
        raise HTTPException(401, "Missing bearer token", headers={"WWW-Authenticate": "Bearer"})
    try:
        return svc.auth.authenticate(creds.credentials)
    except AuthError as exc:
        raise HTTPException(401, str(exc), headers={"WWW-Authenticate": "Bearer"}) from exc


def require(p: Principal, equipment_id: str, permission: str) -> None:
    if not p.can(equipment_id, permission):
        raise HTTPException(403, f"Permission '{permission}' denied on {equipment_id}")


SvcDep = Annotated[Services, Depends(services)]
UserDep = Annotated[Principal, Depends(principal)]

# ------------------------------------------------------------------------------ schemas


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=200)


class LoginResponse(BaseModel):
    token: str
    username: str
    role: str
    access_groups: list[str]


class EvidenceOut(BaseModel):
    element_id: str
    document_id: str
    page_number: int
    element_type: str
    content_text: str
    score: float
    has_asset: bool


class QueryResponse(BaseModel):
    intent: str | None
    blocked: bool
    answer: str
    evidence: list[EvidenceOut]
    citations_valid: bool | None
    citation_status: str | None
    pending_approval: dict[str, Any] | None
    model_calls: int


class TicketProposal(BaseModel):
    equipment_id: str = Field(min_length=1, max_length=100)
    title: str = Field(min_length=3, max_length=500)
    description: str = Field(min_length=3, max_length=5000)


class TicketCreate(TicketProposal):
    approval_id: uuid.UUID
    approval_token: str = Field(min_length=20, max_length=200)


# ------------------------------------------------------------------------------ endpoints


@app.get("/health")
def health(svc: SvcDep) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    for name, probe in (
        ("postgres", lambda: svc.postgres.engine.connect().close()),
        ("qdrant", svc.qdrant.client.get_collections),
        ("minio", svc.minio.client.list_buckets),
    ):
        try:
            probe()
            checks[name] = True
        except Exception:
            checks[name] = False
    return {"status": "ok" if all(checks.values()) else "degraded", "checks": checks}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    return METRICS.render()


@app.post("/auth/login", response_model=LoginResponse)
def login(body: LoginRequest, svc: SvcDep) -> LoginResponse:
    try:
        token, p = svc.auth.login(body.username, body.password)
    except AuthError as exc:
        raise HTTPException(401, "Invalid credentials") from exc
    return LoginResponse(
        token=token, username=p.username, role=p.role, access_groups=p.access_groups
    )


@app.post("/auth/logout", status_code=204)
def logout(
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)], svc: SvcDep
) -> None:
    if creds is not None:
        svc.auth.logout(creds.credentials)


@app.get("/me")
def me(user: UserDep) -> dict[str, Any]:
    return {
        "user_id": str(user.user_id),
        "username": user.username,
        "role": user.role,
        "access_groups": user.access_groups,
        "equipment_permissions": user.equipment_permissions,
    }


@app.get("/documents")
def documents(user: UserDep, svc: SvcDep) -> list[dict[str, Any]]:
    docs = svc.postgres.list_documents()
    return [
        {
            "document_id": d["document_id"],
            "title": d["title"],
            "equipment_family": d["equipment_family"],
            "active_revision": d["revision"],
        }
        for d in docs
        if set(d["access_groups"] or []) & set(user.access_groups)
    ]


@app.post("/query", response_model=QueryResponse)
async def query(
    user: UserDep,
    svc: SvcDep,
    question: Annotated[str, Form(max_length=2000)] = "",
    equipment_id: Annotated[str, Form(max_length=100)] = "",
    document_ids: Annotated[list[str] | None, Form()] = None,
    images: Annotated[list[UploadFile] | None, File()] = None,
) -> QueryResponse:
    """Ask the assistant. Optional inspection photos (PNG/JPEG/WebP, <= 8 MB, max 3)."""
    image_bytes: list[bytes] = []
    for upload in (images or [])[: MAX_IMAGES + 1]:
        if upload.content_type not in ALLOWED_IMAGE_TYPES:
            raise HTTPException(415, f"Unsupported image type {upload.content_type}")
        data = await upload.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "Image too large")
        image_bytes.append(data)
    if len(image_bytes) > MAX_IMAGES:
        raise HTTPException(413, f"At most {MAX_IMAGES} images")
    if not question.strip() and not image_bytes:
        raise HTTPException(422, "Provide a question or at least one image")
    if equipment_id and not user.can(equipment_id, "read"):
        raise HTTPException(403, f"No access to equipment {equipment_id}")

    start = time.perf_counter()
    state = await run_in_threadpool(
        svc.orchestrator.run,
        query=question,
        user_id=user.user_id,
        access_groups=user.access_groups,
        equipment_id=equipment_id.strip().upper(),
        images=image_bytes,
        document_ids=document_ids or None,
    )
    elapsed = time.perf_counter() - start
    report = state.get("citation_report")
    tracker = state.get("budget_tracker")
    intent = state.get("intent")
    METRICS.observe_query(str(intent or "blocked"), elapsed, report.is_valid if report else None)

    with svc.postgres.engine.begin() as conn:
        # Minimal journaling: no free text, only a hash of the question for correlation.
        audit(
            conn,
            user.user_id,
            "QUERY",
            "assistant",
            None,
            {
                "intent": intent,
                "blocked": bool(state.get("is_blocked")),
                "question_sha256": hashlib.sha256(question.encode()).hexdigest()[:16],
                "images": len(image_bytes),
                "evidence": len(state.get("retrieved_evidence", [])),
                "duration_ms": round(elapsed * 1000),
            },
        )

    return QueryResponse(
        intent=intent,
        blocked=bool(state.get("is_blocked")),
        answer=state.get("final_response", ""),
        evidence=[
            EvidenceOut(
                element_id=e.element_id,
                document_id=e.document_id,
                page_number=e.page_number,
                element_type=e.element_type.value,
                content_text=e.content_text,
                score=e.score,
                has_asset=bool(e.minio_asset_key),
            )
            for e in state.get("retrieved_evidence", [])
        ],
        citations_valid=report.is_valid if report else None,
        citation_status=report.verification_status if report else None,
        pending_approval=state.get("pending_approval"),
        model_calls=tracker.current_calls if tracker else 0,
    )


@app.get("/assets/{document_id}/{element_id}")
def asset_url(document_id: str, element_id: str, user: UserDep, svc: SvcDep) -> dict[str, str]:
    """Short-lived presigned URL for a figure, only if the element is visible to the user."""
    scope = svc.postgres.get_active_revisions([document_id], user.access_groups)
    with svc.postgres.engine.connect() as conn:
        key = conn.execute(
            text(
                """
                SELECT minio_asset_key FROM elements
                WHERE revision_id = ANY(:revs) AND element_id = :eid
                  AND access_groups && CAST(:groups AS varchar[]) AND minio_asset_key IS NOT NULL
                """
            ),
            {"revs": list(scope), "eid": element_id, "groups": user.access_groups},
        ).scalar()
    if not key:
        raise HTTPException(404, "Asset not found")
    return {"url": svc.minio.get_presigned_url(key, expires_seconds=300)}


@app.get("/equipment/{equipment_id}/history")
def equipment_history(equipment_id: str, user: UserDep, svc: SvcDep) -> list[dict[str, Any]]:
    require(user, equipment_id, "read")
    return svc.mcp.get_equipment_history(equipment_id)


@app.get("/equipment/{equipment_id}/tickets")
def open_tickets(equipment_id: str, user: UserDep, svc: SvcDep) -> list[dict[str, Any]]:
    require(user, equipment_id, "read")
    return svc.mcp.get_open_tickets(equipment_id)


@app.post("/tickets/proposals")
def propose_ticket(body: TicketProposal, user: UserDep, svc: SvcDep) -> dict[str, Any]:
    """Step 1 of human-in-the-loop: issue a 5-minute single-use approval for this content."""
    require(user, body.equipment_id, "ticket_create")
    approval_id, token = svc.approvals.create_approval_request(
        user_id=user.user_id,
        equipment_id=body.equipment_id,
        action="create_ticket",
        title=body.title,
        description=body.description,
    )
    return {"approval_id": str(approval_id), "approval_token": token, "expires_in_seconds": 300}


@app.post("/tickets", status_code=201)
def create_ticket(body: TicketCreate, user: UserDep, svc: SvcDep) -> dict[str, Any]:
    """Step 2: the user explicitly confirms; the ticket is created atomically."""
    require(user, body.equipment_id, "ticket_create")
    result = svc.mcp.create_ticket(
        equipment_id=body.equipment_id,
        title=body.title,
        description=body.description,
        approval_token=body.approval_token,
        approval_id=body.approval_id,
        user_id=user.user_id,
    )
    if result["status_code"] == "rejected":
        raise HTTPException(403, result["error"])
    return result
