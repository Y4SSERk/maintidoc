# MaintiDoc

**Evidence-grounded multimodal AI assistant for industrial SAN maintenance.**

MaintiDoc is a decision-support system for maintenance technicians managing Storage Area Network (SAN) equipment. It ingests technical documentation (PDF manuals with text, tables, and figures), supports natural-language queries in French with optional inspection photos, and provides evidence-grounded answers with verified citations.

> **Status:** Milestone M0 — Infrastructure baseline established.

---

## Quick Start

### Prerequisites

- **Python 3.14** (via [uv](https://docs.astral.sh/uv/))
- **Docker** and **Docker Compose** (for PostgreSQL, Qdrant, MinIO, MLflow)

### 1. Clone and install

```bash
git clone <repo-url>
cd MAINTiDOC
cp .env.example .env        # Edit secrets for local dev
uv sync --all-extras        # Install all dependencies including dev tools
```

### 2. Start infrastructure services

```bash
docker compose -f docker/docker-compose.yml up -d
```

This starts:
| Service    | Port(s)     | Purpose                              |
|------------|-------------|--------------------------------------|
| PostgreSQL | 5432        | Relational system of record          |
| Qdrant     | 6333, 6334  | Vector search engine                 |
| MinIO      | 9000, 9001  | S3-compatible object storage         |
| MLflow     | 5000        | Experiment tracking                  |

### 3. Apply database migrations

```bash
uv run alembic upgrade head
```

### 4. Run integration tests

```bash
uv run pytest tests/integration/test_storage_connectivity.py -v
```

---

## Project Structure

```
MAINTiDOC/
├── docs/source/            # Specification documents (read-only references)
├── src/maintidoc/          # Application source code
│   ├── config.py           # Pydantic Settings (dev/target profiles)
│   ├── domain/             # Business entities
│   ├── storage/            # PostgreSQL, Qdrant, MinIO adapters
│   │   └── migrations/     # Alembic schema migrations
│   ├── ingestion/          # Document processing (M1)
│   ├── retrieval/          # Hybrid search & reranking (M2)
│   ├── generation/         # LLM & citation verification (M2-M3)
│   ├── workflow/           # LangGraph orchestration (M3)
│   ├── mcp/                # FastMCP server (M3)
│   ├── security/           # Sessions & HMAC tokens (M3)
│   ├── api/                # FastAPI boundary (M5)
│   └── ui/                 # Streamlit frontend (M5)
├── tests/                  # Test pyramid
├── docker/                 # Docker Compose infrastructure
├── alembic.ini             # Alembic configuration
├── pyproject.toml          # Dependencies & tool configs
└── .env.example            # Environment template
```

---

## Milestones

| Milestone | Description |
|-----------|-------------|
| **M0** ✅ | Infrastructure baseline: Docker Compose, Alembic schema, config, connectivity tests |
| **M1** | Storage triad adapters & document ingestion engine |
| **M2** | Hybrid multimodal retrieval & citation verification |
| **M3** | LangGraph orchestration & FastMCP tool server |
| **M4** | Reranker fine-tuning & triplet experimentation |
| **M5** | 150-scenario benchmark & Streamlit integration |
| **M6** | Final documentation & demonstration |

---

## License

MIT — see [LICENSE](LICENSE).
