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
 HTTP clients ─┼─► FastAPI (auth, RBAC, │               FTS, users/sessions, tickets, audit log)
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

**Workflow** (bounded by a model-call budget and a wall-clock deadline, default 120 s dev / 240 s
target): deterministic safety guard →
intent router (documents / history / ticket / clarification) → retrieval with one relaxed retry →
generation → citation verification with at most one repair pass.

**Citations.** Each retrieved element is given to the model as a numbered evidence block. The
model cites by number (`[1]`, `[2, 3]`), which small models follow reliably, and the code expands
every number into a full citation, `[DOC: SAN-MAN-001 REV: 1.1 PAGE: 5 ELEM: P05-TAB01-R01]`.
Each full citation is then checked against PostgreSQL: the element exists in the active revision,
the page matches, and the technical codes in the citing sentence appear in the element. A number
that matches no evidence counts as an invalid citation.

**Ingestion.** PyMuPDF extracts paragraphs, table rows (one element per row, headers kept) and
figures. Scanned pages, those without a usable text layer, are OCR'd with Tesseract (`fra+eng`,
`OCR_LANGUAGES`) into citable `Pxx-OCR-nn` blocks. Without Tesseract, such pages are kept as
flagged placeholders and listed in the ingestion report's warnings, so no text is ever invented.

---

## Quick start

Prerequisites: Python 3.14 with [uv](https://docs.astral.sh/uv/), Docker, and optionally Ollama.
OCR of scanned pages needs [Tesseract](https://github.com/tesseract-ocr/tesseract) with the `fra`
and `eng` language packs. The Docker image includes it. On Windows, install the UB-Mannheim build
and set `TESSDATA_PREFIX` to its `tessdata` folder.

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
uv run maintidoc purge                                    # retention policy (schedule nightly)
```

Or run the API in Docker: `docker compose --env-file .env -f docker/docker-compose.yml --profile app up -d`.
The `app` profile also starts `maintidoc-purge`, which applies the retention policy once a day
(`PURGE_INTERVAL_SECONDS`). Without Docker, schedule `uv run maintidoc purge` (cron or Windows
Task Scheduler).

**Network exposure.** Every Docker service is published on `127.0.0.1` only, and Qdrant requires
`QDRANT_API_KEY`. To let technicians reach the API from the LAN, put a TLS reverse proxy in front
and set `API_BIND_ADDRESS=0.0.0.0` plus `FORWARDED_ALLOW_IPS=<proxy IP>`, so the login lockout and
the audit log record the real client IP instead of the proxy's.

The API container runs the **dev** profile by default because the image has no ML packages. For a
TARGET container, build and start it with `API_EXTRAS="--extra ml" API_PROFILE=target`. If the
server's profile does not match the profile the active revisions were ingested with, queries get
**HTTP 503** and `/health` reports `index_profile: false` with the mismatched revisions. If port 5432 is already used on your machine, set
`POSTGRES_PORT` (for example 5433); compose and the app both read it.

### Dependency footprint

The core install (API, workflow, storage, PDF) has no torch, MLflow or Streamlit. Optional extras:
`ml` (TARGET models), `ui` (Streamlit), `experiment` (MLflow), `dev`.

### Resource profile (measured)

| | DEV | TARGET (CPU) |
|---|---|---|
| Retrieval | 4 DB round trips, ~20 ms p50 | same, plus encoders |
| Generation | instant (mock) | ~80 s per Ollama call (llama3.2:3b) |
| RAM | ~250 MB API process | ~7–9 GB (3 encoders + Ollama) |

Model loading and inference are serialized per process (one lock), so concurrent requests never
load weights twice. Waiting for the models never outlives a query's deadline, and at most
`MAX_CONCURRENT_QUERIES` (default 4) queries run per API process: extra ones get **HTTP 503 with
`Retry-After`**, so the API (and `/health`) stays responsive under load. To trade quality for RAM/latency, override `TEXT_EMBEDDING_MODEL`,
`VISUAL_EMBEDDING_MODEL`, `RERANKER_MODEL` or `OLLAMA_MODEL` and compare with `maintidoc evaluate`.

---

## HTTP API

All endpoints except `/health`, `/metrics` and `/auth/login` require `Authorization: Bearer <token>`.
Identity, access groups and equipment permissions are resolved **server-side** from the session.
After 5 failed logins in 15 minutes from the same client IP, that IP is locked out of the account
temporarily, so nobody can lock a colleague out from another machine (`LOGIN_MAX_FAILURES`,
`LOGIN_LOCKOUT_MINUTES`); unknown usernames cost the same time as wrong passwords.

| Method | Path | Purpose |
|---|---|---|
| POST | `/auth/login`, `/auth/logout` | Open / close a session (scrypt passwords, hashed session tokens) |
| GET | `/me`, `/documents` | Current principal; documents visible to it |
| POST | `/query` | Ask (multipart: `question`, `equipment_id`, `document_ids`, up to 3 `images`) |
| GET | `/assets/{doc}/{element}` | 5-minute presigned figure URL (access-checked) |
| GET | `/equipment/{id}/history`, `/equipment/{id}/tickets` | MCP-backed reads (`read` permission) |
| POST | `/tickets/proposals` → `/tickets` | Human-in-the-loop ticket creation (`ticket_create` permission) |
| GET | `/health` | Dependency health, including index/profile consistency |
| GET | `/metrics` | Prometheus metrics: `Authorization: Bearer $METRICS_TOKEN`, or loopback only |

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

**Reranker adaptation** (TARGET profile):

```bash
uv run maintidoc finetune-reranker --document-id SAN-MAN-001 [--epochs 2] [--trainable-layers 4] [--mlflow]
```

This command builds query/positive/negative triplets from the active revision, split by page
blocks so test pages are never seen in training. It fine-tunes the cross-encoder and runs the
three-way ablation on the held-out test split. The checkpoint is **promoted** to
`FINETUNED_RERANKER_PATH`, which the API then loads instead of the pretrained model, only if it
improves nDCG@5 by at least 0.01 (the answer is generated from the top 5) and does not lower MRR@10
by more than 0.01, **and** it does not lower nDCG@5 on the human-written reference questions
(`--reference-dataset`, built-in SAN set by default). Otherwise it is discarded: the synthetic
triplets alone can reward a model for learning their query templates. The comparison is always written
to `models/reranker-finetuned.report.json`. `--trainable-layers` trains only the top encoder
layers, so the run fits a CPU-only laptop. Use `0` to train every layer on a GPU.

---

## Tests & quality

```bash
uv run pytest tests/unit          # fast, no services
uv run pytest tests/integration   # needs the Docker services
uv run ruff check . && uv run ruff format --check src tests && uv run mypy src
```

The tests force the DEV profile regardless of `.env`; smoke tests opt into the configured runtime
with `MAINTIDOC_SMOKE_USE_ENV=1`.

**Tests never touch your data.** Integration tests run against throwaway stores: a
`maintidoc_test` database (recreated and migrated at session start), `test_`-prefixed Qdrant
collections and a `maintidoc-test` bucket. All three are deleted when the session ends, and the
MLflow experiments the tests create (`_test_*`) are permanently purged (`mlflow gc` in the MLflow
container). Set `MAINTIDOC_KEEP_TEST_DATA=1` to keep the test stores for debugging. CI (`.github/workflows/ci.yml`) runs lint, type checks and unit tests, then the integration
tests against PostgreSQL, Qdrant and MinIO (MLflow-dependent tests are marked `mlflow` and skipped
there).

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
