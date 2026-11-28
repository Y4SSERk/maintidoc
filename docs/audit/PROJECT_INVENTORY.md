> **Historical document.** This file describes MaintiDoc *before* the v0.2 hardening (Nov 2026) and is kept for the project record. The current architecture, rules and commands are in the root `README.md` and `AGENTS.md`.

# MaintiDoc — Complete Project Inventory & Technical Catalog

> **Document Type:** System Inventory & Component Dictionary  
> **Repository:** `MAINTiDOC`  
> **Date:** November 2026  

---

## 1. Source Code Inventory

### 1.1 Core Modules & Classes

| Module Path | Primary Classes / Protocols | Responsibility |
|---|---|---|
| [`src/maintidoc/config.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/config.py) | `Profile` (Enum), `Settings` (Pydantic BaseSettings), `get_settings()` | Configuration loading from `.env`, profile selection, DSN generation, budget limits. |
| [`src/maintidoc/domain/models.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/domain/models.py) | `DocumentElement`, `RetrievedElement`, `MatchType`, `EmbeddingProfileMismatchError` | Core domain models, Pydantic data schemas, retrieval element definitions. |
| [`src/maintidoc/orchestration/guards.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/orchestration/guards.py) | `GuardResult`, `check_deterministic_safety_guards()` | Deterministic regex safety guards intercepting destructive actions before LLM/RAG. |
| [`src/maintidoc/orchestration/graph.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/orchestration/graph.py) | `AssistantState`, `WorkflowOrchestrator` | LangGraph state graph (5 nodes: guard, router, retrieval, mcp, ticket_draft). |
| [`src/maintidoc/orchestration/model_client.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/orchestration/model_client.py) | `ModelClient` (Protocol), `BudgetTracker`, `DevMockModelClient`, `OllamaModelClient`, `get_model_client()` | LLM boundary, per-query budget tracker, mock generator for DEV, Ollama client for TARGET. |
| [`src/maintidoc/ingestion/extractor.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/ingestion/extractor.py) | `PDFExtractor`, `ExtractedElement` | PyMuPDF text, table, and raster image extraction with header/footer suppression. |
| [`src/maintidoc/ingestion/chunker.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/ingestion/chunker.py) | `StructuralChunker` | Chunking preserving structural units (tables, procedures) without arbitrary splitting. |
| [`src/maintidoc/ingestion/embedder.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/ingestion/embedder.py) | `EmbeddingService` (Protocol), `FastDevEmbeddingService`, `SentenceTransformerEmbeddingService`, `get_embedding_service()` | 1024-dim dense text and visual embedding generators (FastDev vs BGE-M3 + Jina CLIP v2). |
| [`src/maintidoc/ingestion/pipeline.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/ingestion/pipeline.py) | `DocumentIngestionPipeline`, `IngestionResult` | Coordinates extraction, chunking, embedding, and storage across PG, Qdrant, and MinIO. |
| [`src/maintidoc/retrieval/service.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/retrieval/service.py) | `RetrievalService` | Multi-channel retrieval (exact code, FTS, dense text, dense visual), fusion, and revalidation. |
| [`src/maintidoc/retrieval/fusion.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/retrieval/fusion.py) | `reciprocal_rank_fusion()` | Reciprocal Rank Fusion implementation across diverse scoring channels. |
| [`src/maintidoc/retrieval/reranker.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/retrieval/reranker.py) | `RerankerService` (Protocol), `NoOpRerankerService`, `FastDevRerankerService`, `SentenceTransformerRerankerService`, `FineTunedRerankerService`, `get_reranker_service()` | Cross-encoder rerankers (FastDev lexical vs BGE-Reranker-v2-m3 pretrained/fine-tuned). |
| [`src/maintidoc/retrieval/citation.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/retrieval/citation.py) | `CitationReport`, `CitationVerifier`, `format_untrusted_context()` | Strict citation verification against active PG elements; wraps context in untrusted tags. |
| [`src/maintidoc/mcp/server.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/mcp/server.py) | `MaintenanceMCPService`, `mcp` (FastMCP) | FastMCP server exposing `get_equipment_history`, `get_open_tickets`, `create_ticket`. |
| [`src/maintidoc/security/approval.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/security/approval.py) | `ApprovalManager`, `compute_content_hash()`, `compute_idempotency_hash()`, `sign_approval_token()` | Cryptographic HMAC-SHA256 human-in-the-loop approval token issuance and consumption. |
| [`src/maintidoc/storage/postgres.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/storage/postgres.py) | `PostgresStorageAdapter`, `extract_technical_identifiers()` | PostgreSQL storage adapter, Alembic migration executor, FTS queries, and element persistence. |
| [`src/maintidoc/storage/qdrant.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/storage/qdrant.py) | `QdrantStorageAdapter` | Qdrant vector adapter managing `text_chunks` and `visual_elements` collections. |
| [`src/maintidoc/storage/minio.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/storage/minio.py) | `MinIOStorageAdapter` | MinIO S3 object storage adapter for original PDFs and extracted PNG diagram assets. |
| [`src/maintidoc/experiment/dataset.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/experiment/dataset.py) | `Triplet`, `TripletDataset`, `TripletGenerator`, `page_to_split()` | Triplet evaluation dataset generator with deterministic page partitions. |
| [`src/maintidoc/experiment/fine_tuning.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/experiment/fine_tuning.py) | `FineTuner` (Protocol), `FineTuningResult`, `DevFineTuner`, `TargetFineTuner`, `get_fine_tuner()` | CrossEncoder fine-tuning for Dev (simulated) and Target (real SentenceTransformers). |
| [`src/maintidoc/experiment/ablation.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/experiment/ablation.py) | `AblationRunner` (Protocol), `AblationResult`, `AblationReport`, `DevAblationRunner`, `TargetAblationRunner`, `MLflowExperimentLogger`, `get_ablation_runner()` | Ablation study runner comparing baseline RRF, pretrained cross-encoder, and fine-tuned model. |
| [`src/maintidoc/ui/app.py`](file:///c:/Users/yasse/Desktop/MAINTiDOC/src/maintidoc/ui/app.py) | `get_maintidoc_services()`, `check_services_health()`, `main()` | Streamlit web application with Midnight Navy theme and profile-aware `@st.cache_resource`. |

---

## 2. PostgreSQL Relational Schema

Managed via Alembic (`alembic upgrade head`). Synchronous driver: `psycopg2-binary`; async driver: `asyncpg`.

| Table Name | Primary Key | Key Foreign Keys / Unique Constraints | Description | Current Row Count |
|---|---|---|---|---|
| `alembic_version` | `version_num` | — | Alembic schema migration tracker. | 1 |
| `users` | `id` (UUID) | `username` (UNIQUE) | Registered users (admin, technician). | 2 |
| `sessions` | `id` (UUID) | `user_id` -> `users.id` | Authentication session tokens. | 0 |
| `equipment` | `id` (VARCHAR) | — | Hardware inventory (e.g. `SAN-LAB-2000`). | 1 |
| `user_equipment_access` | `id` (UUID) | `user_id` -> `users.id`, `equipment_id` -> `equipment.id` | RBAC mapping users to equipment access. | 2 |
| `documents` | `id` (VARCHAR) | `active_revision_id` -> `document_revisions.id` | Logical documents (e.g. `SAN-MAN-001`). | 1 |
| `document_revisions` | `id` (UUID) | `document_id` -> `documents.id` | Document revisions (`1.1`, `1.1-target`). | 2 |
| `elements` | `id` (VARCHAR) | `revision_id` -> `document_revisions.id` | Chunks, tables, and figures with French FTS vectors. | 228 (114 dev + 114 target) |
| `intervention_history` | `id` (UUID) | `equipment_id` -> `equipment.id` | Seeded past intervention records for equipment. | 2 |
| `approvals` | `id` (UUID) | `user_id` -> `users.id` | Signed HMAC approval tokens for ticket actions. | 0 |
| `tickets` | `id` (UUID) | `equipment_id` -> `equipment.id`, `approval_id` -> `approvals.id` | Created maintenance tickets (idempotency enforced). | 0 |
| `audit_log` | `id` (UUID) | `user_id` -> `users.id` | Append-only security and operational audit trail. | 0 |

### Critical PostgreSQL Indexes:
- `idx_elements_fts`: GIN index on `to_tsvector('french', content_text)` for fast lexical queries.
- `idx_elements_revision_id`: B-tree index on `elements(revision_id)` for active revision filtering.
- `idx_elements_access_groups`: GIN index on `elements USING GIN(access_groups)` for RBAC filtering.
- `idx_tickets_idempotency`: UNIQUE B-tree on `tickets(idempotency_hash)`.

---

## 3. Qdrant Vector Collections

Connected via `qdrant-client` on `localhost:6333`.

| Collection Name | Vector Dimension | Distance Metric | Total Points | Payload Filters |
|---|---|---|---|---|
| `text_chunks` | 1024 | Cosine | 216 (108 dev, 108 target) | `revision_id` (UUID), `access_groups` (Keyword[]), `embedding_profile` (Keyword) |
| `visual_elements` | 1024 | Cosine | 12 (6 dev, 6 target) | `revision_id` (UUID), `access_groups` (Keyword[]), `embedding_profile` (Keyword) |

---

## 4. MinIO S3 Object Storage

Connected via `minio-py` on `localhost:9000`.

| Bucket Name | Purpose | Objects Stored | Example Object Keys |
|---|---|---|---|
| `maintidoc-documents` | PDF originals & extracted diagram assets | 14 | `originals/SAN-MAN-001/1.1/Manuel_Maintenance_SAN_Projet_Integrateur.pdf`<br>`figures/SAN-MAN-001/1.1-target/FIG-01.png` |
| `mlflow-artifacts` | Experiment checkpoints & metrics | 0 | Reserved for MLflow logging runs. |

---

## 5. Docker Services (`docker/docker-compose.yml`)

| Service Name | Container Name | Image | Host Port | Internal Port | Memory Limit | Health Check |
|---|---|---|---|---|---|---|
| `postgres` | `maintidoc-postgres` | `postgres:16-alpine` | `5432` | `5432` | `512M` | `pg_isready -U maintidoc` |
| `qdrant` | `maintidoc-qdrant` | `qdrant/qdrant:v1.20.2` | `6333`, `6334` | `6333`, `6334` | `512M` | TCP probe on port 6333 |
| `minio` | `maintidoc-minio` | `pgsty/silo:RELEASE.2026-11-12T00-00-00Z` | `9000`, `9001` | `9000`, `9001` | `256M` | `silo healthcheck ready` |
| `mlflow` | `maintidoc-mlflow` | `ghcr.io/mlflow/mlflow:v3.18.0-full` | `5000` | `5000` | `1G` | HTTP probe on `/health` |

---

## 6. Environment Variables Configuration

Managed in `.env` via Pydantic `Settings` (secrets omitted):

| Variable Name | Default Value | Description | Configured in Repo |
|---|---|---|---|
| `MAINTIDOC_PROFILE` | `dev` | Application profile (`dev` or `target`). | Yes (`dev`) |
| `POSTGRES_HOST` | `localhost` | PostgreSQL host. | Yes |
| `POSTGRES_PORT` | `5432` | PostgreSQL port. | Yes |
| `POSTGRES_USER` | `maintidoc` | PostgreSQL user. | Yes |
| `POSTGRES_PASSWORD` | *(redacted)* | PostgreSQL password. | Yes |
| `POSTGRES_DB` | `maintidoc` | PostgreSQL database name. | Yes |
| `QDRANT_HOST` | `localhost` | Qdrant host. | Yes |
| `QDRANT_PORT` | `6333` | Qdrant HTTP port. | Yes |
| `MINIO_ENDPOINT` | `localhost:9000` | MinIO endpoint. | Yes |
| `MINIO_ACCESS_KEY` | *(redacted)* | MinIO access key. | Yes |
| `MINIO_SECRET_KEY` | *(redacted)* | MinIO secret key. | Yes |
| `MINIO_SECURE` | `false` | MinIO TLS flag. | Yes |
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | MLflow tracking server URI. | Yes |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API base URL. | Yes |
| `OLLAMA_MODEL` | `llama3.2` | Ollama model identifier for TARGET. | Yes |
| `SECRET_KEY` | *(redacted)* | Application encryption secret. | Yes |
| `APPROVAL_SECRET_KEY` | *(redacted)* | HMAC-SHA256 token signing secret. | Yes |
| `INTERNAL_SERVICE_SECRET` | *(redacted)* | Internal microservice secret. | Yes |
| `MAX_MODEL_CALLS` | `None` (auto: 2 dev, 6 target) | Per-query budget limit. | Yes |
| `QUERY_TIMEOUT_SECONDS` | `None` (auto: 120 dev, 60 target) | Query timeout override. | Yes |
| `HF_HUB_OFFLINE` | `1` (suggested) | Forces HuggingFace offline mode. | Runtime |
