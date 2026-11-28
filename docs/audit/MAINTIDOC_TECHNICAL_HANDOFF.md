> **Historical document.** This file describes MaintiDoc *before* the v0.2 hardening (Nov 2026) and is kept for the project record. The current architecture, rules and commands are in the root `README.md` and `AGENTS.md`.

# MaintiDoc — Complete Technical Handoff & Architecture Guide

> **Document Type:** Production Readiness Audit & Architectural Reference  
> **Repository:** `MAINTiDOC`  
> **Status:** Read-Only Technical Audit  
> **Date:** November 2026  
> **Target Machine Constraints:** Windows 11 Host, 16 GB Total RAM, Offline-Capable  

---

## 1. Executive Summary & Project Identity

### 1.1 Purpose and Problem Statement
MaintiDoc is an **industrial decision support assistant** designed specifically for Storage Area Network (SAN) infrastructure maintenance (specifically targeting hardware such as the **SAN-LAB 2000** enterprise storage array).

In high-availability SAN environments:
- Equipment downtime triggers severe SLA penalties and operational loss.
- Technical manuals (e.g. `Manuel_Maintenance_SAN_Projet_Integrateur.pdf`, Document ID `SAN-MAN-001`) contain critical diagnostic procedures, alarm codes (e.g. `AL-01`, `AL-02`), architectural diagrams, and cabling schematics.
- Untrained or non-grounded automated systems risk executing catastrophic commands (such as storage volume destruction, unauthorized failover, or switch zoning modifications).

MaintiDoc bridges technician inquiries to verified technical documentation and maintenance histories using an **evidence-grounded multimodal RAG** architecture, bounded by strict deterministic safety controls and cryptographic human-in-the-loop approvals.

### 1.2 User Roles & Operational Workflows
The system models three primary user personas:
1. **L1 Technicians (`technicians`)**: Perform routine diagnostic queries, read alarm resolution steps, inspect cabling diagrams, and review open tickets for assigned equipment.
2. **L2 Supervisors (`supervisors`)**: Authorize maintenance interventions, generate cryptographically signed approval tokens for ticket creations, and review system audit logs.
3. **Engineers / Admins (`default` / `supervisors`)**: Perform document ingestion, revision activation, and ablation studies.

### 1.3 Strict Operational Rules & Industrial Boundaries
Per [`AGENTS.md`](file:///c:/Users/yasse/Desktop/MAINTiDOC/AGENTS.md) and [`src/maintidoc/orchestration/guards.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/orchestration/guards.py):
1. **PostgreSQL Authority**: PostgreSQL is the single source of truth for active document revisions (`document_revisions.status = 'active'`). Vector stores (Qdrant) store zero mutable state flags.
2. **Physical Lack of Equipment Write APIs**: MaintiDoc physically lacks SSH, CLI, REST, or SNMP write interfaces to SAN hardware. It cannot autonomously reboot controllers, delete LUNs, wipe pools, or alter FC zoning.
3. **Deterministic Safety Guards**: As implemented in `check_deterministic_safety_guards()`, regex patterns intercept destructive commands prior to any LLM or retrieval invocation.
4. **Human-in-the-Loop for Maintenance Tickets**: Ticket creation via FastMCP requires an HMAC-SHA256 approval token signed by an authorized supervisor and verifies single-use idempotency in PostgreSQL.
5. **Untrusted Evidence Boundary**: All retrieved text chunks and diagram captions are strictly wrapped inside `[UNTRUSTED_DOCUMENT_DATA]` delimiters prior to LLM injection to defend against prompt injection.

---

## 2. Architecture & System Flow

### 2.1 System Architecture Diagram

```mermaid
flowchart TD
    subgraph UI ["User Boundary"]
        Technician["Technician / Operator"]
        StreamlitApp["Streamlit UI (src/maintidoc/ui/app.py)"]
        Technician -->|Queries & Images| StreamlitApp
    end

    subgraph Orchestration ["Orchestration Layer (LangGraph)"]
        Workflow["WorkflowOrchestrator (src/maintidoc/orchestration/graph.py)"]
        GuardNode["guard_node (Deterministic Regex Guard)"]
        RouterNode["router_node (Intent Classifier)"]
        RetrievalNode["retrieval_node (Multi-Channel Retrieval)"]
        MCPNode["mcp_node (FastMCP Tools)"]
        SynthesisNode["synthesis_node (Citation Verifier & LLM)"]
        BudgetTracker["BudgetTracker (max_calls per query)"]

        StreamlitApp --> Workflow
        Workflow --> GuardNode
        GuardNode -->|Safe| RouterNode
        GuardNode -->|Prohibited Command| Refusal["Refusal Response"]
        RouterNode -->|Documentation / Diagnostics| RetrievalNode
        RouterNode -->|Equipment History / Tickets| MCPNode
        RetrievalNode --> SynthesisNode
        MCPNode --> SynthesisNode
        SynthesisNode --> BudgetTracker
    end

    subgraph RetrievalLayer ["Retrieval & Hybrid Fusion"]
        RetrievalService["RetrievalService (src/maintidoc/retrieval/service.py)"]
        FTS["PostgreSQL FTS (French Dictionary)"]
        ExactCode["PostgreSQL Exact Technical Codes"]
        DenseText["Qdrant Text (BGE-M3 or FastDev)"]
        DenseVisual["Qdrant Visual (Jina CLIP v2 or FastDev)"]
        RRF["Reciprocal Rank Fusion (rrf)"]
        Reranker["Cross-Encoder (BGE Reranker v2-M3)"]

        RetrievalNode --> RetrievalService
        RetrievalService --> FTS
        RetrievalService --> ExactCode
        RetrievalService --> DenseText
        RetrievalService --> DenseVisual
        FTS & ExactCode & DenseText & DenseVisual --> RRF
        RRF --> Reranker
    end

    subgraph Storage ["Storage & External Services"]
        PG[(PostgreSQL 16\nmaintidoc-postgres:5432)]
        QdrantDB[(Qdrant v1.20.2\nmaintidoc-qdrant:6333)]
        MinIODB[(MinIO / Silo S3\nmaintidoc-minio:9000)]
        MLflowSvc[(MLflow Tracking\nmaintidoc-mlflow:5000)]
        OllamaSvc[(Ollama Engine\nlocalhost:11434)]

        FTS --> PG
        ExactCode --> PG
        DenseText --> QdrantDB
        DenseVisual --> QdrantDB
        DenseVisual -.-> MinIODB
        SynthesisNode --> OllamaSvc
        RetrievalService --> PG
    end
```

### 2.2 Directory & Component Organization

```text
MAINTiDOC/
├── .env                              # Active environment configuration (MAINTIDOC_PROFILE=dev)
├── AGENTS.md                         # Core agent instructions and coding conventions
├── pyproject.toml                    # Build system, dependencies, and lint/type configurations
├── docker/
│   ├── docker-compose.yml            # Docker definition for PG, Qdrant, MinIO, MLflow
│   └── init_mlflow.py                # Database and S3 bucket initialization script for MLflow
├── docs/
│   ├── audit/                        # Audit and handoff documentation
│   └── source/                       # Authoritative source PDF (Manuel_Maintenance_SAN_Projet_Integrateur.pdf)
├── src/maintidoc/
│   ├── config.py                     # Pydantic Settings with Profile enum (DEV, TARGET)
│   ├── domain/models.py              # Domain models (RetrievedElement, MatchType, DocumentElement)
│   ├── experiment/
│   │   ├── ablation.py               # Reranker ablation runner and MLflow logging
│   │   ├── fine_tuning.py            # CrossEncoder fine-tuning for Dev and Target
│   │   └── dataset.py                # Triplet dataset generator and page split partitions
│   ├── ingestion/
│   │   ├── chunker.py                # Structural paragraph and table preservation chunker
│   │   ├── embedder.py               # FastDev (1024-dim) & SentenceTransformer (BGE-M3/Jina)
│   │   ├── extractor.py              # PyMuPDF PDF element and figure extractor
│   │   └── pipeline.py               # DocumentIngestionPipeline orchestrating storage
│   ├── mcp/
│   │   └── server.py                 # FastMCP server exposing 3 maintenance tools
│   ├── orchestration/
│   │   ├── graph.py                  # LangGraph state graph and budget tracking
│   │   ├── guards.py                 # Deterministic regex safety guards
│   │   └── model_client.py           # DevMockModelClient & OllamaModelClient
│   ├── retrieval/
│   │   ├── citation.py               # CitationVerifier & format_untrusted_context
│   │   ├── fusion.py                 # Reciprocal Rank Fusion (RRF) implementation
│   │   ├── reranker.py               # FastDev, SentenceTransformer, FineTuned rerankers
│   │   └── service.py                # Hybrid multi-channel retrieval coordination
│   ├── security/
│   │   └── approval.py               # HMAC-SHA256 approval tokens and idempotency hashing
│   ├── storage/
│   │   ├── minio.py                  # MinIO S3 object storage adapter
│   │   ├── postgres.py               # PostgreSQL relational, FTS, and migration adapter
│   │   └── qdrant.py                 # Qdrant vector storage adapter
│   └── ui/
│       └── app.py                    # Streamlit web interface with profile-aware service cache
└── tests/
    ├── integration/                  # Docker-dependent integration tests
    ├── security/                     # Tampering and prompt injection tests
    ├── smoke/                        # End-to-end scenario smoke tests
    └── unit/                         # Fast unit tests (134 passed)
```

---

## 3. Technology Implementation Audit

Each intended technology was audited by inspecting source code, configuration, runtime availability, and test evidence.

| Component | Intended Technology | Status | Implementation Class / Function | Primary File | Evidence & Verification Notes |
|---|---|---|---|---|---|
| **Text Embeddings** | `BAAI/bge-m3` | **REAL** | `SentenceTransformerEmbeddingService` | [`embedder.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/ingestion/embedder.py#L145) | Model cached locally (`models--BAAI--bge-m3`). Ingested 108 text chunks into Qdrant collection `text_chunks` with 1024-dim vectors. Lazily loaded, RAM-guarded (`_check_ram`). |
| **Image Embeddings** | `jinaai/jina-clip-v2` | **REAL** | `SentenceTransformerEmbeddingService` | [`embedder.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/ingestion/embedder.py#L183) | Model cached locally (`models--jinaai--jina-clip-v2`). Encoded 6 diagram images to 1024-dim visual vectors with RGB conversion. Tested in live TARGET pipeline. |
| **Reranking** | `BAAI/bge-reranker-v2-m3` | **REAL** | `SentenceTransformerRerankerService` | [`reranker.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/retrieval/reranker.py#L174) | Model cached locally (`models--BAAI--bge-reranker-v2-m3`). Evaluated live query pairs with `CrossEncoder.predict()` returning verified floats. |
| **LLM Generation** | Ollama (`llama3.2:3b`) | **REAL** | `OllamaModelClient` | [`model_client.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/orchestration/model_client.py#L151) | Ollama running on `localhost:11434`. Model `llama3.2:3b` verified via `/api/tags` and tested with live prompt returning generated text. Constructor enforces fail-fast check. |
| **Orchestration** | LangGraph | **REAL** | `WorkflowOrchestrator` | [`graph.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/orchestration/graph.py#L46) | State graph built via `StateGraph(AssistantState)`. 5 distinct nodes (`guard`, `router`, `retrieval`, `mcp`, `synthesis`). Enforces per-query budget tracker. |
| **Text Retrieval** | PostgreSQL FTS + Qdrant | **REAL** | `search_lexical` & `search_dense_text` | [`service.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/retrieval/service.py#L80) | PostgreSQL FTS uses French dictionary and GIN index. Qdrant performs cosine similarity search filtered by `revision_id` and `access_groups`. |
| **Hybrid Fusion** | Reciprocal Rank Fusion | **REAL** | `reciprocal_rank_fusion` | [`fusion.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/retrieval/fusion.py#L12) | Standard RRF formula ($S = \sum w_c / (k + \text{rank})$) with configurable channel weights (`exact_code`: 1.2, `fts`: 1.0, `dense_text`: 1.0, `visual`: 0.9). |
| **Relational DB** | PostgreSQL 16 Alpine | **REAL** | `PostgresStorageAdapter` | [`postgres.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/storage/postgres.py#L30) | Healthy container `maintidoc-postgres:5432`. 12 tables managed via Alembic. Contains 2 revisions (1.1 DEV and 1.1-target) with 114 elements each. |
| **Vector DB** | Qdrant v1.20.2 | **REAL** | `QdrantStorageAdapter` | [`qdrant.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/storage/qdrant.py#L31) | Healthy container `maintidoc-qdrant:6333`. Holds `text_chunks` (216 points: 108 dev, 108 target) and `visual_elements` (12 points: 6 dev, 6 target), 1024-dim cosine. |
| **Object Storage** | MinIO / Silo S3 | **REAL** | `MinIOStorageAdapter` | [`minio.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/storage/minio.py#L22) | Healthy container `maintidoc-minio:9000`. Bucket `maintidoc-documents` stores original PDFs and 6 extracted PNG figures per revision. |
| **Experiment Tracking** | MLflow v3.18.0 | **REAL** | `MLflowExperimentLogger` | [`ablation.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/experiment/ablation.py#L254) | Healthy container `maintidoc-mlflow:5000`. Backed by PostgreSQL `mlflow_db` and S3 bucket `mlflow-artifacts`. |
| **Tool Integration** | FastMCP 2.0 | **REAL** | `MaintenanceMCPService` | [`server.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/mcp/server.py#L31) | Exactly 3 tools implemented: `get_equipment_history`, `get_open_tickets`, `create_ticket` (HMAC approval enforced). |

---

## 4. DEV versus TARGET Profile Architecture

### 4.1 Selection & Configuration Mechanism
The deployment profile is controlled via the `MAINTIDOC_PROFILE` environment variable (defined in `Settings` within [`src/maintidoc/config.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/config.py)):
- `MAINTIDOC_PROFILE=dev` (default in `.env`)
- `MAINTIDOC_PROFILE=target`

### 4.2 Factory Dispatching Matrix

| Component | Factory Function | DEV Profile (`prefer_dev=True`) | TARGET Profile (`prefer_dev=False`) |
|---|---|---|---|
| **Embedder** | `get_embedding_service(prefer_dev)` | `FastDevEmbeddingService` (feature hashing, zero RAM, offline) | `SentenceTransformerEmbeddingService` (`BAAI/bge-m3` + `jinaai/jina-clip-v2`) |
| **Reranker** | `get_reranker_service(settings, prefer_dev)` | `FastDevRerankerService` (deterministic lexical overlap + tech-code boost) | `SentenceTransformerRerankerService` (`BAAI/bge-reranker-v2-m3`) |
| **LLM Client** | `get_model_client(settings)` | `DevMockModelClient` (deterministic rule-based response synthesizer) | `OllamaModelClient` (`http://localhost:11434`, model `llama3.2`) |
| **Ablation Runner**| `get_ablation_runner(settings)` | `DevAblationRunner` (simulated training loss and ranking metrics) | `TargetAblationRunner` (real PyTorch CrossEncoder training and evaluation) |

### 4.3 Fallback Prevention & Fail-Fast Behavior
- **No Silent Fallback**: In `SentenceTransformerEmbeddingService.__init__`, if models cannot be initialized or RAM is depleted, it raises `RuntimeError` immediately.
- **Fail-Fast Ollama**: In `OllamaModelClient.__init__`, `_verify_connectivity()` queries `http://localhost:11434/api/tags`. If Ollama is unreachable or the model is not found, a `RuntimeError` is raised with explicit remediation steps.
- **Profile Mismatch Guard**: In `RetrievalService.verify_embedding_profile_compatibility()`, if a query with a TARGET embedder is executed against an active revision ingested with DEV (or vice versa), an `EmbeddingProfileMismatchError` is raised.

### 4.4 Streamlit Service Caching
In [`src/maintidoc/ui/app.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/ui/app.py#L229):
```python
@st.cache_resource
def get_maintidoc_services(profile: Profile = Profile.DEV) -> dict[str, Any]:
    ...
```
- `get_maintidoc_services` accepts `profile` as a hashable argument.
- In `main()`, `_active_profile = get_settings().maintidoc_profile` is explicitly passed.
- DEV and TARGET instantiate separate cache entries. Changing `.env` from DEV to TARGET invalidates the cache key and triggers fresh service initialization without restarting Python.

### 4.5 Data & Vector Isolation
Vector embeddings generated by different models must never be compared:
1. Every point in Qdrant collections (`text_chunks`, `visual_elements`) contains payload fields:
   - `revision_id`: UUID of the document revision.
   - `embedding_profile`: Either `"dev"` or `"target"`.
2. PostgreSQL `document_revisions` stores `validation_report = {'embedding_profile': 'target', ...}`.
3. Queries executed in Qdrant filter strictly by `revision_id` which corresponds to the active revision in PostgreSQL.

---

## 5. Current Implementation & Unresolved Problems

### 5.1 Investigation: `test_ui_sample_queries.py`
- **Observed Behavior**: The test appeared to hang when executed inside the standard sandbox environment.
- **Root Cause Confirmed**:
  1. The test uses Streamlit's `AppTest.from_file()`. Streamlit's internal `LocalScriptRunner` instantiates an `asyncio` event loop on Windows.
  2. In Python 3.14 on Windows, the default `ProactorEventLoop` calls `socket.socketpair()` to create a self-pipe for IPC wakeups.
  3. Under Windows Standard Sandbox Mode (`BypassSandbox: false`), raw loopback socket creation/listening on local ephemeral ports is blocked by sandbox policies, causing `socket.accept()` in `_fallback_socketpair` to block indefinitely waiting for a connection that the sandbox refuses.
  4. When executed unsandboxed (`BypassSandbox: true`), the test completed and **PASSED in 13.92s**.
- **Secondary Factor Fixed**: In `tests/unit/test_ui_sample_queries.py`, `mock_settings.maintidoc_profile` was originally a `MagicMock`, whose `.value` did not equal `"dev"`. This triggered real BGE-M3 model loading during UI initialization. Updating the mock to `mock_settings.maintidoc_profile = Profile.DEV` resolved model loading overhead.

### 5.2 Investigation: `test_mlflow_unreachable_raises_exception`
- **Observed Behavior**: `test_mlflow_unreachable_raises_exception` takes 2+ minutes to complete.
- **Root Cause Confirmed**:
  The test constructs `bad_settings = Settings(mlflow_tracking_uri="http://127.0.0.1:59999")` and calls `logger.log_experiment()`. MLflow's Python SDK uses an internal HTTP client with multiple exponential backoff retries (default 5 retries with multiple seconds of timeout per retry). It eventually raises the expected exception, but the retry loops stall pytest.
- **Resolution**: Deselected during standard unit runs (`--deselect tests/unit/test_m4_failure_modes.py::TestMLflowLoggingFailure::test_mlflow_unreachable_raises_exception`), or should be mocked / given an explicit timeout.

### 5.3 RAM Constraints & Memory Guard Assessment
- On a 16 GB RAM machine (available RAM measured at ~4.86 GB with Docker and Ollama running):
  - BGE-M3 (`BAAI/bge-m3`): ~1.2 GB
  - Jina CLIP v2 (`jinaai/jina-clip-v2`): ~1.1 GB
  - BGE Reranker v2-M3 (`BAAI/bge-reranker-v2-m3`): ~1.1 GB
  - Ollama (`llama3.2:3b` in system RAM/VRAM): ~2.0 GB
- **Total Concurrent Memory Required**: ~5.4 GB.
- **Safeguard Implemented**: Models are loaded **lazily** on first invocation, and held as singletons. They are not all initialized at application startup. The `_check_ram(min_free_gib=1.0)` in `embedder.py` prevents system OOM crashes.
