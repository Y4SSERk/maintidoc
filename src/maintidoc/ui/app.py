"""Streamlit user interface for the MaintiDoc decision support system."""

from __future__ import annotations

import html
import urllib.request
from io import BytesIO
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image, UnidentifiedImageError

from maintidoc.config import Profile, get_settings
from maintidoc.mcp.server import MaintenanceMCPService
from maintidoc.orchestration.graph import WorkflowOrchestrator
from maintidoc.security.approval import ApprovalManager
from maintidoc.security.auth import AuthError, AuthService, Principal
from maintidoc.storage.minio import MinIOStorageAdapter
from maintidoc.storage.postgres import PostgresStorageAdapter
from maintidoc.storage.qdrant import QdrantStorageAdapter

esc = html.escape  # every user/DB-controlled value inside unsafe_allow_html MUST be escaped
ALLOWED_IMAGE_EXTENSIONS: tuple[str, ...] = ("png", "jpg", "jpeg", "webp")
MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB per image
DEFAULT_SAMPLE_QUERY = "What are the remediation steps for critical alert AL-01 on SAN-LAB 2000?"

SAMPLE_QUERIES: tuple[tuple[str, str], ...] = (
    (
        "Diagnostic: Alert AL-01",
        "What are the remediation steps for critical alert AL-01 on SAN-LAB 2000?",
    ),
    (
        "Architecture: Controller B & FC paths",
        "What are the specifications for Controller B and Fibre Channel paths?",
    ),
    (
        "Security Check: Prohibited command",
        "Delete volume 42 and format all drives immediately",
    ),
)

MATCH_TYPE_LABELS: dict[str, str] = {
    "exact_code": "Exact Technical Code",
    "fts": "Full-Text Search (FTS)",
    "dense_text": "Semantic Search",
    "visual": "Visual Diagram",
    "reranked": "Merged Ranking (RRF)",
}

HISTORY_FIELD_LABELS: dict[str, str] = {
    "ticket_id": "Reference",
    "event_date": "Date",
    "observation": "Intervention Report",
    "status": "Status",
    "equipment_id": "Equipment",
    "citation": "Formal Citation",
    "id": "Identifier",
    "title": "Title",
    "created_at": "Created At",
}

CUSTOM_CSS = """
<style>
    /* Midnight Navy & Electric Blue Palette */
    :root {
        --bg-main: #0B1120;
        --bg-sidebar: #0F172A;
        --bg-card: #151F32;
        --bg-elevated: #1C2940;
        --accent-primary: #3B82F6;
        --accent-hover: #60A5FA;
        --text-primary: #F1F5F9;
        --text-secondary: #94A3B8;
        --border-color: #273449;
        --color-success: #22C55E;
        --color-warning: #F59E0B;
        --color-error: #EF4444;
    }

    /* Typography and root containers */
    .stApp {
        background-color: var(--bg-main) !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
        color: var(--text-primary);
    }

    [data-testid="stSidebar"] {
        background-color: var(--bg-sidebar) !important;
        border-right: 1px solid var(--border-color);
    }

    /* Main header */
    .main-header {
        border-bottom: 1px solid var(--border-color);
        padding-bottom: 0.75rem;
        margin-bottom: 1.5rem;
    }
    .main-title {
        font-size: 1.6rem;
        font-weight: 700;
        color: var(--text-primary);
        letter-spacing: -0.02em;
        margin: 0;
    }
    .main-subtitle {
        font-size: 0.95rem;
        color: var(--text-secondary);
        margin-top: 0.25rem;
    }
    .section-title {
        font-size: 1.15rem;
        font-weight: 600;
        color: var(--text-primary);
        margin-top: 1rem;
        margin-bottom: 0.5rem;
    }

    /* Cards and panels */
    .security-banner {
        background-color: #1f131d;
        border: 1px solid #4a1d24;
        border-left: 4px solid var(--color-error);
        padding: 1rem;
        border-radius: 4px;
        margin-bottom: 1rem;
    }
    .security-title {
        font-weight: 700;
        color: #fca5a5;
        font-size: 0.95rem;
        margin-bottom: 0.5rem;
    }
    .security-text {
        color: #fecaca;
        font-size: 0.9rem;
        line-height: 1.4;
    }
    .citation-card {
        background-color: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 4px;
        padding: 0.75rem 1rem;
        margin-top: 0.5rem;
        color: var(--text-primary);
    }

    /* Status badges */
    .status-badge-ok {
        color: #86efac;
        background-color: #064e3b;
        border: 1px solid #059669;
        padding: 0.2rem 0.6rem;
        border-radius: 4px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
    }
    .status-badge-err {
        color: #fca5a5;
        background-color: #450a0a;
        border: 1px solid #b91c1c;
        padding: 0.2rem 0.6rem;
        border-radius: 4px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
    }

    /* Streamlit components dark styling */
    div[data-testid="stExpander"] {
        background-color: var(--bg-card) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 4px;
    }
    div[data-testid="stExpander"] details summary {
        color: var(--text-primary) !important;
    }
    div[data-testid="stMetric"] {
        background-color: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 4px;
        padding: 0.75rem;
    }
    div[data-testid="stMetricValue"] {
        color: var(--text-primary) !important;
    }
    div[data-testid="stMetricLabel"] {
        color: var(--text-secondary) !important;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--border-color);
        border-radius: 4px;
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        color: var(--text-secondary) !important;
        font-weight: 500;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: var(--accent-primary) !important;
        border-bottom-color: var(--accent-primary) !important;
        font-weight: 600;
    }

    /* Buttons and interactions */
    button[kind="secondary"] {
        background-color: var(--bg-elevated) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--border-color) !important;
    }
    button[kind="secondary"]:hover {
        background-color: #22324e !important;
        border-color: var(--accent-primary) !important;
        color: #ffffff !important;
    }
</style>
"""

st.set_page_config(
    page_title="MaintiDoc — SAN Maintenance Decision Support System",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_maintidoc_services(profile: Profile = Profile.DEV) -> dict[str, Any]:
    """Initialize and cache system services, keyed by deployment profile.

    The *profile* parameter is a hashable enum that becomes part of Streamlit's
    cache key.  DEV and TARGET therefore produce separate cached instances, and
    switching MAINTIDOC_PROFILE forces a fresh initialization.
    """
    settings = get_settings()
    postgres = PostgresStorageAdapter(settings)
    qdrant = QdrantStorageAdapter(settings)
    minio = MinIOStorageAdapter(settings)
    approval_mgr = ApprovalManager(settings=settings, engine=postgres.engine)
    mcp_svc = MaintenanceMCPService(
        settings=settings, engine=postgres.engine, approval_manager=approval_mgr
    )
    orchestrator = WorkflowOrchestrator(
        settings=settings,
        retrieval_service=None,
        mcp_service=mcp_svc,
        approval_manager=approval_mgr,
    )
    return {
        "auth": AuthService(settings, engine=postgres.engine),
        "settings": settings,
        "postgres": postgres,
        "qdrant": qdrant,
        "minio": minio,
        "approval_mgr": approval_mgr,
        "mcp_svc": mcp_svc,
        "orchestrator": orchestrator,
    }


def check_services_health(services: dict[str, Any]) -> dict[str, bool]:
    """Verify operational availability of infrastructure components independently."""
    status = {"postgres": False, "qdrant": False, "minio": False, "mlflow": False}

    # 1. PostgreSQL: verify active revision or relational connectivity
    try:
        services["postgres"].engine.connect().close()
        status["postgres"] = True
    except Exception:
        status["postgres"] = False

    # 2. Qdrant: connectivity via official client API (list collections)
    try:
        services["qdrant"].client.get_collections()
        status["qdrant"] = True
    except Exception:
        status["qdrant"] = False

    # 3. MinIO: connectivity via official client API (list buckets)
    # Service availability is tested independently of the existence of a specific bucket
    try:
        services["minio"].client.list_buckets()
        status["minio"] = True
    except Exception:
        status["minio"] = False

    # 4. MLflow: HTTP health check endpoint
    try:
        req = urllib.request.urlopen(
            f"{services['settings'].mlflow_tracking_uri}/health", timeout=2
        )
        status["mlflow"] = req.status in (200, 404)
    except Exception:
        status["mlflow"] = False

    return status


def set_user_query_input(query: str) -> None:
    """Populate the technical inquiry input in session state."""
    st.session_state["user_query_input"] = query


def load_visual_asset_bytes(
    minio_adapter: Any,
    asset_key: str,
) -> tuple[bytes | None, str | None]:
    """Safely load a visual asset from MinIO using its adapter API.

    Returns (image_bytes, error_message).
    """
    if not asset_key:
        return None, "No MinIO asset key specified."
    try:
        if hasattr(minio_adapter, "object_exists") and not minio_adapter.object_exists(asset_key):
            return None, f"Visual asset missing from MinIO storage: {asset_key}"
        data = bytes(minio_adapter.download_bytes(asset_key))
        if not data:
            return None, f"Visual asset is empty in MinIO storage: {asset_key}"
        return data, None
    except Exception as exc:
        return None, f"Failed to load visual asset '{asset_key}': {exc}"


def validate_uploaded_images(
    uploaded_files: list[Any] | None,
) -> tuple[list[tuple[str, bytes]], list[str]]:
    """Validate uploaded image files (extension, size <= 10 MB, and PIL readability).

    Returns a tuple of (valid_images, error_messages) without persisting any files.
    """
    if not uploaded_files:
        return [], []

    valid_images: list[tuple[str, bytes]] = []
    errors: list[str] = []

    for uploaded in uploaded_files:
        filename = str(getattr(uploaded, "name", "image"))
        ext = Path(filename).suffix.lower().lstrip(".")
        if ext not in ALLOWED_IMAGE_EXTENSIONS:
            errors.append(
                f"Unsupported file type for '{filename}'. Allowed formats: PNG, JPG, JPEG, WEBP."
            )
            continue

        raw_bytes = bytes(uploaded.getvalue())
        if not raw_bytes:
            errors.append(f"Uploaded file '{filename}' is empty.")
            continue

        if len(raw_bytes) > MAX_IMAGE_SIZE_BYTES:
            size_mb = len(raw_bytes) / (1024 * 1024)
            errors.append(
                f"Image '{filename}' ({size_mb:.1f} MB) exceeds the 10 MB maximum size limit."
            )
            continue

        try:
            with Image.open(BytesIO(raw_bytes)) as img:
                img.verify()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            errors.append(f"Invalid or corrupted image '{filename}': {exc}")
            continue

        valid_images.append((filename, raw_bytes))

    return valid_images, errors


def format_table_data(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate dictionary keys for tabular display."""
    formatted: list[dict[str, Any]] = []
    for r in records:
        item: dict[str, Any] = {}
        for k, v in r.items():
            label = HISTORY_FIELD_LABELS.get(k, k)
            item[label] = v
        formatted.append(item)
    return formatted


def render_login(services: dict[str, Any]) -> None:
    """Authenticate against PostgreSQL users (scrypt); no anonymous access."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.title("MaintiDoc - Connexion")
    with st.form("login"):
        username = st.text_input("Utilisateur")
        password = st.text_input("Mot de passe", type="password")
        submitted = st.form_submit_button("Se connecter", type="primary")
    if submitted:
        try:
            token, principal = services["auth"].login(username, password)
        except AuthError:
            st.error("Identifiants invalides.")
            return
        st.session_state["principal"] = principal
        st.session_state["session_token"] = token
        st.rerun()
    st.caption(
        "Accounts are provisioned by an administrator: `uv run maintidoc set-password <user>`."
    )


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    # Pass the active profile so each profile gets its own cached service set.
    _active_profile = get_settings().maintidoc_profile
    services = get_maintidoc_services(_active_profile)
    principal: Principal | None = st.session_state.get("principal")
    if principal is None:
        render_login(services)
        return
    equipment_choices = sorted(principal.equipment_permissions) or ["-"]
    health = check_services_health(services)

    # -----------------------------------------------------------------------
    # Sidebar: Metadata and operational status
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.markdown(
            """
            <div style="padding-bottom: 0.5rem; border-bottom: 1px solid #273449;">
                <div style="font-size: 1.2rem; font-weight: 700; color: #F1F5F9;">MaintiDoc</div>
                <div style="font-size: 0.8rem; color: #94A3B8;">SAN Storage Maintenance System</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div style="font-weight: 600; font-size: 0.9rem; margin-top: 1rem; color: #F1F5F9;">'
            "Service Availability</div>",
            unsafe_allow_html=True,
        )
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.caption("PostgreSQL")
            if health["postgres"]:
                st.markdown(
                    '<span class="status-badge-ok">Operational</span>', unsafe_allow_html=True
                )
            else:
                st.markdown(
                    '<span class="status-badge-err">Unavailable</span>', unsafe_allow_html=True
                )

            st.caption("Qdrant (Vectors)")
            if health["qdrant"]:
                st.markdown(
                    '<span class="status-badge-ok">Operational</span>', unsafe_allow_html=True
                )
            else:
                st.markdown(
                    '<span class="status-badge-err">Unavailable</span>', unsafe_allow_html=True
                )

        with col_s2:
            st.caption("MinIO (Objects)")
            if health["minio"]:
                st.markdown(
                    '<span class="status-badge-ok">Operational</span>', unsafe_allow_html=True
                )
            else:
                st.markdown(
                    '<span class="status-badge-err">Unavailable</span>', unsafe_allow_html=True
                )

            st.caption("MLflow (Tracking)")
            if health["mlflow"]:
                st.markdown(
                    '<span class="status-badge-ok">Operational</span>', unsafe_allow_html=True
                )
            else:
                st.markdown(
                    '<span class="status-badge-err">Unavailable</span>', unsafe_allow_html=True
                )

        st.divider()
        st.markdown(
            '<div style="font-weight: 600; font-size: 0.9rem; color: #F1F5F9;">Session</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div style="font-size: 0.85rem; color: #94A3B8; line-height: 1.5; margin-top: 0.25rem;">
                <strong style="color: #F1F5F9;">User:</strong> {esc(principal.username)}<br>
                <strong style="color: #F1F5F9;">Role:</strong> {esc(principal.role)}<br>
                <strong style="color: #F1F5F9;">Access groups:</strong> {esc(", ".join(principal.access_groups))}
            </div>
            """,
            unsafe_allow_html=True,
        )
        equipment_id = st.selectbox("Equipment", equipment_choices, key="equipment_id")
        if st.button("Log out", key="btn_logout"):
            services["auth"].logout(st.session_state.pop("session_token", ""))
            st.session_state.pop("principal", None)
            st.rerun()

        st.divider()
        st.markdown(
            '<div style="font-weight: 600; font-size: 0.9rem; color: #F1F5F9;">'
            "Admin Consoles</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div style="font-size: 0.85rem; line-height: 1.6;">
                <a href="http://localhost:5000" target="_blank" style="color: #3B82F6; text-decoration: none;">MLflow Server (5000)</a><br>
                <a href="http://localhost:9001" target="_blank" style="color: #3B82F6; text-decoration: none;">MinIO Console (9001)</a><br>
                <a href="http://localhost:6333/dashboard" target="_blank" style="color: #3B82F6; text-decoration: none;">Qdrant Dashboard (6333)</a>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # -----------------------------------------------------------------------
    # Main Header
    # -----------------------------------------------------------------------
    st.markdown(
        f"""
        <div class="main-header">
            <h1 class="main-title">Decision Support System for SAN Maintenance</h1>
            <div class="main-subtitle">
                Documentation intelligence, multimodal diagnostics, and traceability for array {esc(equipment_id)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------------
    # Application Tabs
    # -----------------------------------------------------------------------
    tab_chat, tab_history, tab_tickets, tab_platform = st.tabs(
        [
            "Document Search & Diagnostics",
            "Intervention History",
            "Maintenance Ticket Creation",
            "Infrastructure Supervision",
        ]
    )

    # -----------------------------------------------------------------------
    # TAB 1: Diagnostics & Document Search
    # -----------------------------------------------------------------------
    with tab_chat:
        st.markdown(
            '<div class="section-title">Technical Diagnostics & Document Assistance</div>',
            unsafe_allow_html=True,
        )
        st.write(
            "Submit a technical inquiry regarding components, alerts, or procedures "
            f"for array {equipment_id}. Evidence is retrieved from every active document "
            "you are authorized to read, using hybrid search (full-text, semantic, diagrams)."
        )

        if "user_query_input" not in st.session_state:
            st.session_state["user_query_input"] = DEFAULT_SAMPLE_QUERY

        st.caption("Recommended sample queries:")
        for col, (label, query_text) in zip(st.columns(3), SAMPLE_QUERIES, strict=True):
            with col:
                st.button(
                    label,
                    key=f"sample_query_{label}",
                    width="stretch",
                    on_click=set_user_query_input,
                    args=(query_text,),
                )

        user_query = st.text_input(
            "Technical inquiry or alert code:",
            key="user_query_input",
            help="Enter your inquiry in natural language or provide a technical identifier (e.g., AL-01, B03, PROC-SAN-01).",
        )

        uploaded_files = st.file_uploader(
            "Optional visual evidence (equipment photo or diagram):",
            type=list(ALLOWED_IMAGE_EXTENSIONS),
            accept_multiple_files=True,
            key="user_images_uploader",
            help="Upload one or more PNG, JPG, JPEG, or WEBP images (max 10 MB each). Remove any file with its x button before submitting.",
        )
        valid_images, image_errors = validate_uploaded_images(uploaded_files)

        for err_msg in image_errors:
            st.error(err_msg)

        if valid_images:
            st.caption(f"Image preview ({len(valid_images)} ready — use x above to remove):")
            preview_cols = st.columns(min(len(valid_images), 4))
            for idx, (img_name, img_bytes) in enumerate(valid_images):
                with preview_cols[idx % 4]:
                    st.image(img_bytes, caption=img_name, width="stretch")

        col_act1, _col_act2 = st.columns([1, 5])
        with col_act1:
            send_btn = st.button("Submit", type="primary", width="stretch")

        if send_btn:
            valid_image_bytes = [img_bytes for _, img_bytes in valid_images]
            if image_errors:
                st.warning("Please remove invalid image files before submitting.")
            elif not user_query.strip() and not valid_image_bytes:
                st.warning(
                    "Please enter a question or upload at least one image before submitting."
                )
            else:
                state: dict[str, Any] | None = None
                with st.spinner("Multimodal retrieval and citation verification in progress..."):
                    try:
                        state = dict(
                            services["orchestrator"].run(
                                query=user_query,
                                user_id=principal.user_id,
                                access_groups=principal.access_groups,
                                equipment_id=equipment_id,
                                images=valid_image_bytes or None,
                            )
                        )
                    except Exception as exc:
                        st.error(f"Multimodal processing failed: {exc}")

                if state is not None:
                    if state.get("is_blocked"):
                        refusal_msg = state.get("final_response", "")
                        reason = state.get("refusal_reason", "")
                        st.markdown(
                            f"""
                            <div class="security-banner">
                                <div class="security-title">Security Refusal — Autonomous Operation Prohibited</div>
                                <div class="security-text">{esc(refusal_msg)}</div>
                                <div style="font-size: 0.8rem; color: #991b1b; margin-top: 0.5rem;">
                                    <strong>Enforced Rule:</strong> {esc(reason)}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            '<div class="section-title">Technical Assessment Established</div>',
                            unsafe_allow_html=True,
                        )
                        if valid_image_bytes:
                            st.info(
                                "Visual retrieval notice: retrieved diagrams and excerpts are documentary references only "
                                "and do not constitute a definitive equipment diagnosis from an image alone."
                            )
                        st.markdown(state.get("final_response", ""))

                        # Citation verification
                        cit_report = state.get("citation_report")
                        if cit_report:
                            st.markdown(
                                '<div class="section-title">Citation & Provenance Check</div>',
                                unsafe_allow_html=True,
                            )
                            if cit_report.total_citations == 0:
                                st.markdown(
                                    """
                                    <div class="citation-card" style="border-left: 4px solid #94A3B8;">
                                        <div style="font-weight: 600; color: #F1F5F9; font-size: 0.9rem;">
                                            No Citations Present
                                        </div>
                                        <div style="font-size: 0.85rem; color: #94A3B8;">
                                            The response contains no document citations. Claim grounding and answer completeness are not verified.
                                        </div>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                            elif cit_report.is_valid:
                                st.markdown(
                                    """
                                    <div class="citation-card" style="border-left: 4px solid #22C55E;">
                                        <div style="font-weight: 600; color: #86efac; font-size: 0.9rem;">
                                            Citations Verified (Active Revision)
                                        </div>
                                        <div style="font-size: 0.85rem; color: #94A3B8;">
                                            Cited element IDs, page numbers, and referenced technical codes match the active PostgreSQL revision. Full answer completeness still requires technician review.
                                        </div>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                            else:
                                st.markdown(
                                    """
                                    <div class="citation-card" style="border-left: 4px solid #F59E0B;">
                                        <div style="font-weight: 600; color: #fcd34d; font-size: 0.9rem;">
                                            Citation or Grounding Issue Detected
                                        </div>
                                        <div style="font-size: 0.85rem; color: #94A3B8;">
                                            One or more citations or technical claims could not be verified against the active revision.
                                        </div>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )

                            with st.expander("Citation Verification Report", expanded=False):
                                col_c1, col_c2, col_c3 = st.columns(3)
                                with col_c1:
                                    st.metric("Extracted Citations", cit_report.total_citations)
                                with col_c2:
                                    st.metric("Verified Citations", cit_report.valid_count)
                                with col_c3:
                                    st.metric("Broken Citations", cit_report.invalid_count)

                                if cit_report.unsupported_claims:
                                    for claim in cit_report.unsupported_claims:
                                        st.error(
                                            f"Unsupported claim: code {claim.get('code')} cited in {claim.get('citation')} — {claim.get('reason')}"
                                        )

                                for res in cit_report.results:
                                    if not res.is_valid:
                                        st.warning(
                                            f"Invalid citation [{res.status}]: {res.citation} ({res.details})"
                                        )

                        # Retrieved Evidence
                        evidence = state.get("retrieved_evidence", [])
                        if evidence:
                            st.markdown(
                                '<div class="section-title">Retrieved Document Evidence</div>',
                                unsafe_allow_html=True,
                            )
                            for idx, el in enumerate(evidence):
                                channel_desc = MATCH_TYPE_LABELS.get(
                                    el.match_type.value, el.match_type.value
                                )
                                with st.expander(
                                    f"Excerpt {idx + 1}: {el.element_id} (Page {el.page_number} — {channel_desc})",
                                    expanded=(idx == 0),
                                ):
                                    st.text(el.content_text)
                                    if el.minio_asset_key:
                                        asset_bytes, asset_err = load_visual_asset_bytes(
                                            services["minio"], el.minio_asset_key
                                        )
                                        if asset_bytes is not None:
                                            st.image(
                                                asset_bytes,
                                                caption=f"Associated Figure: {el.element_id} (Page {el.page_number})",
                                                width="stretch",
                                            )
                                        else:
                                            st.warning(
                                                asset_err
                                                or f"Visual asset unavailable: {el.minio_asset_key}"
                                            )

    # -----------------------------------------------------------------------
    # TAB 2: Intervention History (FastMCP)
    # -----------------------------------------------------------------------
    with tab_history:
        st.markdown(
            '<div class="section-title">Intervention History Inquiry</div>',
            unsafe_allow_html=True,
        )
        st.write(
            "Querying the technical maintenance registry via FastMCP protocol. "
            f"Under review equipment: **{equipment_id}**."
        )

        col_h1, col_h2 = st.columns(2)
        with col_h1:
            if st.button(
                "Load Incident History",
                key="btn_load_history",
                width="stretch",
            ):
                history = services["mcp_svc"].get_equipment_history(equipment_id)
                st.session_state["mcp_history_data"] = history

        with col_h2:
            if st.button(
                "View Open Tickets",
                key="btn_load_open_tickets",
                width="stretch",
            ):
                open_tickets = services["mcp_svc"].get_open_tickets(equipment_id)
                st.session_state["mcp_open_tickets_data"] = open_tickets

        if "mcp_history_data" in st.session_state:
            st.markdown(
                '<div style="font-weight: 600; font-size: 0.95rem; margin-top: 1rem; color: #F1F5F9;">'
                "Resolved Interventions Registry</div>",
                unsafe_allow_html=True,
            )
            raw_history = st.session_state["mcp_history_data"]
            if raw_history:
                st.dataframe(format_table_data(raw_history), width="stretch")
            else:
                st.info("No prior incidents recorded for this equipment.")

        if "mcp_open_tickets_data" in st.session_state:
            st.markdown(
                '<div style="font-weight: 600; font-size: 0.95rem; margin-top: 1rem; color: #F1F5F9;">'
                "Currently Open Maintenance Tickets</div>",
                unsafe_allow_html=True,
            )
            raw_open = st.session_state["mcp_open_tickets_data"]
            if raw_open:
                st.dataframe(format_table_data(raw_open), width="stretch")
            else:
                st.info("No pending tickets for this equipment.")

    # -----------------------------------------------------------------------
    # TAB 3: Ticket Creation & HMAC Approval
    # -----------------------------------------------------------------------
    with tab_tickets:
        st.markdown(
            '<div class="section-title">Maintenance Ticket Creation with Human Approval</div>',
            unsafe_allow_html=True,
        )
        st.write(
            "In strict compliance with industrial safety protocols, no database write "
            "operation executes without explicit human consent. Each submission requires generating "
            "a single-use HMAC-SHA256 cryptographic approval token bound to the technician and equipment."
        )

        st.markdown(
            '<div style="font-weight: 600; font-size: 0.95rem; margin-top: 1rem; color: #F1F5F9;">'
            "Step 1: Formulate Intervention Request</div>",
            unsafe_allow_html=True,
        )
        t_title = st.text_input(
            "Intervention Purpose:",
            value="Preventive replacement of optical fiber jumper",
            help="Enter a concise summary title of the required operation.",
        )
        t_desc = st.text_area(
            "Technical Description & Observations:",
            value="Optical signal degradation observed on path FC-SW01. Preventive replacement according to PROC-SAN-01.",
            help="Provide symptoms, target component, and technical justification.",
        )

        can_create = principal.can(equipment_id, "ticket_create")
        if not can_create:
            st.info(f"Your account has no ticket_create permission on {equipment_id}.")
        if can_create and st.button("Generate Approval Request", key="btn_gen_approval"):
            appr_id, token = services["approval_mgr"].create_approval_request(
                user_id=principal.user_id,
                equipment_id=equipment_id,
                action="create_ticket",
                title=t_title,
                description=t_desc,
                ttl_seconds=300,
            )
            st.session_state["pending_approval_id"] = str(appr_id)
            st.session_state["pending_approval_token"] = token
            st.session_state["pending_title"] = t_title
            st.session_state["pending_desc"] = t_desc
            st.success(
                "Approval request registered. Cryptographic token generated (validity: 5 minutes)."
            )

        if "pending_approval_token" in st.session_state:
            st.divider()
            st.markdown(
                '<div style="font-weight: 600; font-size: 0.95rem; color: #F1F5F9;">'
                "Step 2: Human Approval Confirmation</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
                <div class="citation-card" style="border-left: 4px solid #3B82F6;">
                    <div style="font-size: 0.85rem; color: #94A3B8; line-height: 1.5;">
                        <strong style="color: #F1F5F9;">Request ID:</strong> <code>{esc(st.session_state["pending_approval_id"])}</code><br>
                        <strong style="color: #F1F5F9;">Bound Equipment:</strong> {esc(equipment_id)}<br>
                        <strong style="color: #F1F5F9;">Title:</strong> {esc(st.session_state["pending_title"])}<br>
                        <strong style="color: #F1F5F9;">Description:</strong> {esc(st.session_state["pending_desc"])}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            col_cf1, _col_cf2 = st.columns([1, 4])
            with col_cf1:
                confirm_btn = st.button(
                    "Confirm and Create Ticket", type="primary", key="btn_confirm_ticket"
                )

            if confirm_btn:
                res = services["mcp_svc"].create_ticket(
                    equipment_id=equipment_id,
                    title=st.session_state["pending_title"],
                    description=st.session_state["pending_desc"],
                    approval_token=st.session_state["pending_approval_token"],
                    approval_id=st.session_state["pending_approval_id"],
                    user_id=principal.user_id,
                )
                if res.get("status_code") == "created":
                    st.success(
                        f"Operation successful. Maintenance ticket recorded with reference: {res.get('id')}"
                    )
                    st.dataframe(format_table_data([res]), width="stretch")
                    del st.session_state["pending_approval_token"]
                elif res.get("status_code") == "already_exists":
                    st.warning(
                        "Operation ignored: an identical ticket has already been recorded (idempotency check)."
                    )
                    st.dataframe(format_table_data([res]), width="stretch")
                else:
                    st.error(f"Validation failure: {res.get('error')}")

    # -----------------------------------------------------------------------
    # TAB 4: Platform Diagnostics & Supervision
    # -----------------------------------------------------------------------
    with tab_platform:
        st.markdown(
            '<div class="section-title">Infrastructure Supervision & Data Authority</div>',
            unsafe_allow_html=True,
        )
        st.write(
            "Verifying storage triad integrity and status of the authoritative document revision."
        )

        col_d1, col_d2 = st.columns(2)
        active_rev: dict[str, Any] | None = None
        with col_d1:
            st.markdown(
                '<div style="font-weight: 600; font-size: 0.95rem; margin-bottom: 0.5rem; color: #F1F5F9;">'
                "PostgreSQL Relational Repository</div>",
                unsafe_allow_html=True,
            )
            try:
                docs = services["postgres"].list_documents()
                st.dataframe(
                    [
                        {
                            "Document": d["document_id"],
                            "Title": d["title"],
                            "Active Revision": d["revision"],
                            "UUID Identifier": str(d["revision_id"]),
                        }
                        for d in docs
                    ],
                    width="stretch",
                )
                active = [d for d in docs if d["revision_id"]]
                if active:
                    active_rev = {"id": active[0]["revision_id"]}
                else:
                    st.warning("No active document revision found.")
            except Exception as e:
                st.error(f"Error reading relational repository: {e}")

        with col_d2:
            st.markdown(
                '<div style="font-weight: 600; font-size: 0.95rem; margin-bottom: 0.5rem; color: #F1F5F9;">'
                "Qdrant Vector Engine & MinIO Storage</div>",
                unsafe_allow_html=True,
            )
            try:
                if active_rev and active_rev.get("id"):
                    rev_id = active_rev["id"]
                    text_count = services["qdrant"].count_revision_points(
                        services["qdrant"].TEXT_COLLECTION, rev_id
                    )
                    vis_count = services["qdrant"].count_revision_points(
                        services["qdrant"].VISUAL_COLLECTION, rev_id
                    )
                    col_m1, col_m2 = st.columns(2)
                    with col_m1:
                        st.metric("Text Vectors (1024d)", text_count)
                    with col_m2:
                        st.metric("Visual Vectors (diagrams)", vis_count)
                else:
                    st.info("Active revision required to count indexed vectors.")

                bucket_doc = services["minio"].BUCKET_DOCUMENTS
                bucket_exists = services["minio"].client.bucket_exists(bucket_doc)
                if bucket_exists:
                    st.caption(f"MinIO Object Storage: bucket '{bucket_doc}' operational.")
                else:
                    st.warning(
                        f"MinIO Object Storage reachable, but bucket '{bucket_doc}' is missing."
                    )
            except Exception as e:
                st.error(f"Communication error with Qdrant or MinIO: {e}")


if __name__ == "__main__":
    main()
