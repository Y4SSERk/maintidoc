# MaintiDoc

**Evidence-grounded multimodal AI assistant for industrial SAN maintenance.**

MaintiDoc helps maintenance technicians troubleshoot Storage Area Network (SAN) equipment. It ingests
technical PDF manuals (text, tables, figures), answers French questions (optionally with an
inspection photo) with **verified citations**, consults maintenance history through MCP tools, and
prepares tickets that are only created after **explicit human approval**. It has no write access to
equipment, by construction.

---

## Architecture

```
 Streamlit UI ─┐                        ┌─► PostgreSQL  (authority: active revisions, elements,
 Telegram bot ─┼─► FastAPI (auth, RBAC, │               FTS, users/sessions, tickets, audit log)
 MCP clients ──┘    audit, metrics)     ├─► Qdrant      (dense text + visual vectors, no authority)
                         │              ├─► MinIO       (PDFs, figure images)
                LangGraph workflow ─────┤
   guard → router → retrieve ⇄ broaden  └─► Ollama      (LLM, TARGET profile)
          → generate ⇄ verify citations
          → mcp tools | ticket draft | clarify
```

| Component | DEV profile (laptop, CI) | TARGET profile |
|---|---|---|
| Text embeddings | Deterministic feature hashing (1024d) | `BAAI/bge-m3` (1024d, dense) |
| Image embeddings | Deterministic hash vectors | `jinaai/jina-clip-v2` |
| Reranking | Lexical/code-aware dev reranker | `BAAI/bge-reranker-v2-m3` (optionally fine-tuned) |
| Generation | Deterministic grounded mock | Ollama (`OLLAMA_MODEL`, e.g. `llama3.2:3b`, `qwen3.5:0.8b`) |

**Retrieval** (per query): the caller's readable active revisions are resolved **once** from
PostgreSQL. Then four channels run in parallel: French full-text (OR-ed stemmed terms, `ts_rank`),
dense vectors, exact technical codes (AL-01, B03…), and text/photo-to-figure search. Results are
merged with weighted RRF (k=60), revalidated against PostgreSQL in a single query (revision, content
hash, page, access groups), then reranked. When the evidence shares no code and too few query terms,
the system abstains.

**Workflow** (bounded by a model-call budget and a wall-clock deadline): deterministic safety guard →
intent router (documents / history / ticket / clarification) → retrieval with one relaxed retry →
generation → citation verification with at most one repair pass.

---

## Quick start

Prerequisites: Python 3.14 with [uv](https://docs.astral.sh/uv/), Docker, and optionally Ollama.

```bash
cp .env.example .env                      # then set real secrets (TARGET refuses defaults)
uv sync --extra dev --extra ui --extra experiment     # add --extra ml for TARGET models
docker compose --env-file .env -f docker/docker-compose.yml up -d
uv run alembic upgrade head
uv run maintidoc ingest docs/source/Manuel_Maintenance_SAN_Projet_Integrateur.pdf \
    --document-id SAN-MAN-001 --revision 1.1 \
    --title "Manuel de Maintenance SAN-LAB 2000" --equipment-family SAN-LAB-2000
uv run maintidoc set-password tech-01     # seeded accounts: tech-01, super-01
```

Run a client:

```bash
uv run uvicorn maintidoc.api.app:app --port 8000          # HTTP API  (docs: /docs)
uv run streamlit run src/maintidoc/ui/app.py              # web UI    (login required)
uv run maintidoc mcp                                      # MCP server (stdio)
uv run --extra bot python -m maintidoc.clients.telegram_bot   # Telegram client
```

Or run the API in Docker: `docker compose --env-file .env -f docker/docker-compose.yml --profile app up -d`.

### Dependency footprint

The core install (API, workflow, storage, PDF) has no torch, MLflow or Streamlit. Optional extras:
`ml` (TARGET models), `ui` (Streamlit), `experiment` (MLflow), `bot` (Telegram), `dev`.

---

## HTTP API

All endpoints except `/health`, `/metrics` and `/auth/login` require `Authorization: Bearer <token>`.
Identity, access groups and equipment permissions are resolved **server-side** from the session.

| Method | Path | Purpose |
|---|---|---|
| POST | `/auth/login`, `/auth/logout` | Open / close a session (scrypt passwords, hashed session tokens) |
| GET | `/me`, `/documents` | Current principal; documents visible to it |
| POST | `/query` | Ask (multipart: `question`, `equipment_id`, `document_ids`, up to 3 `images`) |
| GET | `/assets/{doc}/{element}` | 5-minute presigned figure URL (access-checked) |
| GET | `/equipment/{id}/history`, `/equipment/{id}/tickets` | MCP-backed reads (`read` permission) |
| POST | `/tickets/proposals` → `/tickets` | Human-in-the-loop ticket creation (`ticket_create` permission) |
| GET | `/health`, `/metrics` | Dependency health; Prometheus metrics |

**Ticket approval.** A proposal returns a random single-use token, valid for 5 minutes. The database
stores only `HMAC-SHA256(secret, approval_id | content_hash | token)`, so a database leak exposes no
usable token, and the token is bound to the exact equipment, title and description. Consuming the
approval, inserting the ticket and writing the audit record happen in **one transaction**.
Duplicates of an open ticket are idempotent; once a ticket is closed, the same issue can be reported
again.

---

## Evaluation

```bash
uv run maintidoc evaluate [--dataset file.json] [--mlflow]
```

The built-in dataset maps the manual's own reference questions (Q01–Q12, section 7) to the element
IDs they expect, plus prohibited-action and out-of-domain cases. It reports Recall@5, nDCG@5,
MRR@10, answer exactness (required keywords), citation validity, guard accuracy, abstention accuracy
and a list of failed cases. The reranker ablation (`experiment/ablation.py`) runs the **real**
retrieval pipeline for no-reranker / pretrained / fine-tuned conditions. Nothing is simulated: a
missing fine-tuned checkpoint is reported as skipped (DEV) or raises an error (TARGET).

---

## Tests & quality

```bash
uv run pytest tests/unit          # fast, no services
uv run pytest tests/integration   # needs the Docker services
uv run ruff check . && uv run ruff format --check src tests && uv run mypy src
```

The tests force the DEV profile regardless of `.env`; smoke tests opt into the configured runtime
with `MAINTIDOC_SMOKE_USE_ENV=1`. CI (`.github/workflows/ci.yml`) runs lint, type checks, migrations
and unit tests.

### Switching profiles

Each revision records the embedding profile it was ingested with. Queries refuse revisions from
another profile (vectors are not comparable). To use TARGET, set `MAINTIDOC_PROFILE=target` and
ingest under a TARGET revision label (for example `--revision 1.1-target`), which becomes the active
revision.

---

## Architectural rules

1. **PostgreSQL is the sole authority** for active revisions; Qdrant holds no mutable flags. An active
   revision can never be overwritten in place, and failed ingestions leave no orphan rows, vectors
   or assets.
2. **No hardcoded secrets.** TARGET refuses to start with placeholder or weak secrets.
3. **No equipment write APIs.** The safety guard refuses requests to act (failover, delete,
   reboot…) as defense in depth, and lets informational questions through.
4. **Human-in-the-loop** for tickets (see above).
5. **Retrieved content is untrusted.** It is wrapped in `[UNTRUSTED_DOCUMENT_DATA]` delimiters that
   the content itself cannot forge.

## License

MIT, see [LICENSE](LICENSE).
