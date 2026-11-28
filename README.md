# MaintiDoc

**Evidence-grounded multimodal AI assistant for industrial SAN maintenance.**

MaintiDoc is a decision-support system for maintenance technicians managing Storage Area Network (SAN) equipment. It ingests technical documentation (PDF manuals with text, tables, and figures), supports natural-language queries in French with optional inspection photos, and provides evidence-grounded answers with verified citations and human-in-the-loop safety controls.

> **Status:** Milestones **M0, M1, M2, M3, and M4 completed and verified** ✅. Streamlit UI interface and dual DEV/TARGET runtime profiles fully operational.

---

## Architecture & Technology Stack

| Component | DEV Profile (Local / Fast) | TARGET Profile (Production) |
|---|---|---|
| **Text Embeddings** | Fast Mock Embedder (dim: 1024) | `BAAI/bge-m3` (dense & sparse lexical, dim: 1024) |
| **Image Embeddings** | Deterministic Visual Mock (dim: 1024) | `jinaai/jina-clip-v2` (multimodal vision, dim: 1024) |
| **Reranking** | Pass-through / Order-preserving | `BAAI/bge-reranker-v2-m3` (CrossEncoder) |
| **LLM Generation** | Deterministic Grounded Mock Client | `Ollama` (`llama3.2:3b`) with French industrial prompts |
| **Orchestration** | Bounded LangGraph State Machine | Bounded LangGraph State Machine (6 nodes) |
| **Relational Storage** | PostgreSQL 16 (psycopg2 / asyncpg) | PostgreSQL 16 (revisions system of record) |
| **Vector Database** | Qdrant (`text_chunks`, `visual_elements`) | Qdrant (dense + sparse vector indexing) |
| **Object Storage** | MinIO (S3-compatible, figures & manuals) | MinIO (figures, tables, raw PDF storage) |
| **Experiment Tracking**| MLflow (tracking server & artifacts) | MLflow (M4 reranker fine-tuning & ablation tracking) |
| **Tool Integration** | FastMCP Maintenance Tool Server | FastMCP Tool Server (HMAC-SHA256 human approval) |

---

## Quick Start

### Prerequisites

- **Python 3.14** (managed via [uv](https://docs.astral.sh/uv/))
- **Docker** and **Docker Compose**
- **Ollama** (for TARGET profile: `ollama run llama3.2:3b`)

### 1. Clone & Install Dependencies

```bash
git clone <repo-url>
cd MAINTiDOC
cp .env.example .env        # Configuration template
uv sync --all-extras        # Installs all production, test, and dev dependencies
```

### 2. Start Storage Infrastructure Services

```bash
docker compose -f docker/docker-compose.yml up -d
```

Verify service status:
| Service | Port(s) | Role |
|---|---|---|
| **PostgreSQL** | `5432` | Relational system of record & revision authority |
| **Qdrant** | `6333`, `6334` | Multimodal vector & sparse payload index |
| **MinIO** | `9000` (API), `9001` (Console) | S3 document & figure object storage |
| **MLflow** | `5000` | Experiment & ablation run tracking |

### 3. Run Database Migrations

```bash
uv run alembic upgrade head
```

### 4. Launch the Streamlit Application

```bash
# Run in DEV profile (default fast mode)
uv run streamlit run src/maintidoc/ui/app.py
```
Open `http://localhost:8501` in your browser.

---

## Switching to TARGET Production Profile

To run MaintiDoc using the real AI models (BGE-M3, Jina CLIP v2, BGE Reranker v2-M3, Ollama `llama3.2:3b`):

1. **Activate the TARGET revision in PostgreSQL:**
   ```powershell
   uv run python -c "from uuid import UUID; from maintidoc.config import Settings, Profile; from maintidoc.storage.postgres import PostgresStorageAdapter; pg = PostgresStorageAdapter(Settings(maintidoc_profile=Profile.TARGET)); pg.activate_revision('SAN-MAN-001', UUID('eeec23f8-f4d1-461b-a201-5b730f0a0208'), {'embedding_profile': 'target', 'total_elements': 114}); print('TARGET revision activated.')"
   ```

2. **Set the profile in `.env`:**
   ```ini
   MAINTIDOC_PROFILE=target
   ```

3. **Launch the UI or run E2E validation:**
   ```powershell
   # Launch Streamlit UI
   uv run streamlit run src/maintidoc/ui/app.py

   # Or run the live 5-scenario TARGET validation
   uv run python tests/smoke/test_e2e_target_runtime.py
   ```

To return to DEV profile, set `MAINTIDOC_PROFILE=dev` in `.env` and reactivate revision `410a4548-111a-40b0-abaa-377d3eceb0e2`.

---

## Project Structure

```
MAINTiDOC/
├── docker/                     # Docker Compose infrastructure & bootstrap SQL
│   ├── docker-compose.yml
│   ├── init_mlflow.py
│   └── init-scripts/
├── docs/
│   ├── audit/                  # Technical handoff, inventory, roadmap, LLMography audit
│   └── source/                 # Requirements & authoritative PDF maintenance manual
├── src/maintidoc/              # Core application source code
│   ├── domain/                 # Core entities (Document, Chunk, RetrievedElement)
│   ├── storage/                # PostgreSQL, Qdrant, MinIO adapters & Alembic migrations
│   ├── ingestion/              # PDF chunker, PyMuPDF extractor, multimodal embedder
│   ├── retrieval/              # Hybrid RRF fusion, BGE reranker, citation verifier
│   ├── experiment/             # M4 triplet generator, fine-tuning, MLflow ablation
│   ├── orchestration/          # LangGraph state machine, safety guards, model clients
│   ├── mcp/                    # FastMCP tool server (equipment history, open tickets)
│   ├── security/               # HMAC-SHA256 human approval tokens & session security
│   ├── ui/                     # Streamlit multimodal interface
│   └── config.py               # Pydantic Settings (DEV & TARGET profile definitions)
├── tests/
│   ├── unit/                   # 134 fast, dependency-free unit tests (21 test files)
│   ├── integration/            # Storage connectivity & pipeline integration tests
│   ├── smoke/                  # Live end-to-end TARGET scenario validation
│   └── conftest.py             # Global pytest fixtures
├── .env.example                # Parameterized environment template
├── alembic.ini                 # Alembic migration configuration
├── AGENTS.md                   # Repository coding standards & architectural rules
└── pyproject.toml              # Project dependencies, Ruff, and Mypy configurations
```

---

## Test & Validation Suite

### Run Automated Unit Tests (134 tests)
```powershell
uv run pytest tests/unit/ -v --tb=short --deselect tests/unit/test_m4_failure_modes.py::TestMLflowLoggingFailure::test_mlflow_unreachable_raises_exception
```

### Run Integration Tests (Requires Docker services)
```powershell
uv run pytest tests/integration/ -v
```

### Run Live End-to-End TARGET Validation
```powershell
uv run python tests/smoke/test_e2e_target_runtime.py
```

### Code Formatting & Static Analysis
```powershell
# Format code
uv run ruff format .

# Check linting
uv run ruff check .

# Strict type checking across all 34 source files
uv run mypy src/maintidoc
```

---

## Milestone Progress

| Milestone | Status | Key Deliverables |
|---|:---:|---|
| **M0: Infrastructure Baseline** | ✅ Completed | Docker Compose triad (PostgreSQL, Qdrant, MinIO, MLflow), Alembic migrations, Pydantic settings, connectivity tests. |
| **M1: Document Ingestion Engine** | ✅ Completed | PyMuPDF extractor (headers/footers filtered, tables preserved, figure bounding boxes), BGE-M3/Jina CLIP embedders, MinIO image uploads, PostgreSQL/Qdrant storage adapters. |
| **M2: Hybrid Retrieval & Citation** | ✅ Completed | Reciprocal Rank Fusion (RRF across dense, sparse, exact, and visual channels), CrossEncoder reranking, grounding signal checks, strict citation verification engine (`[DOC: ... REV: ... PAGE: ... ELEM: ...]`). |
| **M3: Orchestration & FastMCP Tools** | ✅ Completed | Bounded LangGraph state machine (`WorkflowOrchestrator`), deterministic safety guard (`guards.py`), FastMCP equipment history & tickets server, HMAC-SHA256 human-in-the-loop approval protocol. |
| **M4: Triplet Mining & Reranker Fine-Tuning** | ✅ Completed | Hard negative triplet generation, CrossEncoder fine-tuning pipeline on synthetic pairs, MLflow parameter & metric logging, 3-condition ablation runner (no reranker vs base vs fine-tuned). |
| **M5: Evaluation & Streamlit UI** | 🔄 Operational | Interactive Streamlit multimodal application with technical query presets, image upload, inspection viewer, ticket approval workflow, and health checks. |
| **M6: Final Handoff & Governance** | ✅ Completed | Comprehensive technical handoff, project inventory, TARGET readiness roadmap, and LLMography compliance audit report (`docs/audit/`). |

---

## Core Architectural Rules (AGENTS.md)

1. **PostgreSQL Authority**: PostgreSQL is the single source of truth for active document revisions (`documents.active_revision_id`). Vector collections store zero mutable state flags.
2. **Zero Hardcoded Secrets**: All credentials and secrets are injected via environment variables using `pydantic-settings`.
3. **No Equipment Write APIs**: The assistant physically lacks SSH, CLI, or write interfaces to SAN hardware.
4. **Human-in-the-Loop Approval**: Any ticket creation requires explicit user consent verified by a cryptographic HMAC-SHA256 signature token.
5. **Untrusted Data Boundary**: All document passages injected into the LLM context are strictly delimited by `[UNTRUSTED_DOCUMENT_DATA]` blocks.

---

## License

MIT — see [LICENSE](LICENSE).
