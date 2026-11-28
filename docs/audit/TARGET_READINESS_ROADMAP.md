> **Historical document.** This file describes MaintiDoc *before* the v0.2 hardening (Nov 2026) and is kept for the project record. The current architecture, rules and commands are in the root `README.md` and `AGENTS.md`.

# MaintiDoc — TARGET Profile Readiness Roadmap & Safe Migration Plan

> **Document Type:** Production Readiness Roadmap & Migration Manual  
> **Repository:** `MAINTiDOC`  
> **Status:** Implementation Verified — Migration Ready  
> **Date:** November 2026  

---

## 1. Readiness Status Assessment

| Area | Status | Readiness Level | Verified Capabilities |
|---|---|---|---|
| **Text Embedding (`BAAI/bge-m3`)** | **READY** | 100% | 1024-dim encoding, lazy loading, L2 norm validation, zero silent fallback. |
| **Image Embedding (`jinaai/jina-clip-v2`)** | **READY** | 100% | Multimodal visual vectorization, context-managed PIL RGB conversion. |
| **Reranking (`BAAI/bge-reranker-v2-m3`)** | **READY** | 100% | CrossEncoder scoring, fine-tuning checkpoint support with fallback. |
| **LLM Generation (`Ollama llama3.2:3b`)** | **READY** | 100% | Fail-fast connectivity verification, model availability check, chat generation. |
| **Data Ingestion (TARGET Revision)** | **READY** | 100% | Revision `eeec23f8-f4d1-461b-a201-5b730f0a0208` indexed (114 elements, 114 vectors). |
| **DEV Profile Preservation** | **READY** | 100% | Revision `410a4548-111a-40b0-abaa-377d3eceb0e2` currently active and intact. |
| **Orchestration & Budget** | **READY** | 100% | LangGraph 5-node graph, per-query budget tracker, citation verifier. |
| **Streamlit Cache Isolation** | **READY** | 100% | Hashable profile-aware resource cache prevents stale orchestrator sharing. |

**Current Assessment:**  
The TARGET profile implementation is **technically complete and functional**. Real models have been verified in inference, indexing, and retrieval. The DEV profile is currently active in PostgreSQL and `.env` per project rules.

---

## 2. Safe DEV-to-TARGET Migration Procedure

The migration from DEV to TARGET does **not** require re-ingesting or re-extracting the authoritative PDF, because a dedicated TARGET revision has already been successfully ingested and validated in both PostgreSQL and Qdrant without overwriting DEV data.

### Step-by-Step Transition Procedure

```mermaid
sequenceDiagram
    autonumber
    participant Op as Administrator
    participant Env as .env Configuration
    participant PG as PostgreSQL 16
    participant Qdrant as Qdrant Vector DB
    participant Streamlit as Streamlit Web UI

    Note over Op,Streamlit: Phase 1 — Verify Service Health
    Op->>PG: Check active revision (currently 410a4548... DEV)
    Op->>Qdrant: Check points count (text=216, visual=12)

    Note over Op,Streamlit: Phase 2 — Activate TARGET Revision in PostgreSQL
    Op->>PG: UPDATE document_revisions SET status = 'active' WHERE id = 'eeec23f8...'
    PG-->>Op: Active revision is now TARGET (1.1-target)

    Note over Op,Streamlit: Phase 3 — Switch Application Environment Profile
    Op->>Env: Update MAINTIDOC_PROFILE=target
    Op->>Streamlit: Restart Streamlit or refresh browser
    Streamlit->>Streamlit: get_maintidoc_services(Profile.TARGET) caches fresh TARGET instances

    Note over Op,Streamlit: Phase 4 — Execute Validation Queries
    Op->>Streamlit: Run sample technical queries (AL-01, Controller B)
    Streamlit-->>Op: Grounded answers generated with BGE-M3 + Reranker + Ollama
```

### Detailed Command Sequence

#### Step 1: Verify Current Storage State
Run the read-only inspection script:
```powershell
uv run python scratch/inspect_db_qdrant.py
```
Confirm:
- PostgreSQL contains revision `eeec23f8-f4d1-461b-a201-5b730f0a0208` (TARGET).
- Qdrant contains 108 text points and 6 visual points with `embedding_profile = 'target'`.

#### Step 2: Activate the TARGET Revision in PostgreSQL
Execute revision activation using the PostgreSQL adapter:
```powershell
uv run python -c "
from uuid import UUID
from maintidoc.config import Settings, Profile
from maintidoc.storage.postgres import PostgresStorageAdapter

cfg = Settings(maintidoc_profile=Profile.TARGET)
pg = PostgresStorageAdapter(cfg)
target_rev_id = UUID('eeec23f8-f4d1-461b-a201-5b730f0a0208')
pg.activate_revision(
    document_id='SAN-MAN-001',
    revision_id=target_rev_id,
    validation_report={'embedding_profile': 'target', 'total_elements': 114}
)
print('Active revision now:', pg.get_active_revision('SAN-MAN-001'))
"
```

#### Step 3: Update `.env` Profile
Change the active profile in `.env`:
```ini
MAINTIDOC_PROFILE=target
```

#### Step 4: Launch and Verify UI
Start the Streamlit interface:
```powershell
uv run streamlit run src/maintidoc/ui/app.py
```
- Verify the sidebar badge indicates **TARGET Profile (Production)**.
- Verify infrastructure health indicators (PostgreSQL, Qdrant, MinIO, MLflow) are green.
- Execute diagnostic query: `"Quelles sont les étapes de remplacement du contrôleur B ?"`
- Confirm response contains formal citations (e.g. `[SAN-MAN-001-P07-TAB01-R04]`).

---

## 3. Rollback Plan (Zero-Downtime Reversion to DEV)

If any operational issue arises under the TARGET profile (e.g. host RAM exhaustion during heavy traffic), the system can be restored to DEV in under 10 seconds:

```powershell
# 1. Restore DEV revision in PostgreSQL
uv run python -c "
from uuid import UUID
from maintidoc.config import Settings, Profile
from maintidoc.storage.postgres import PostgresStorageAdapter

cfg = Settings(maintidoc_profile=Profile.DEV)
pg = PostgresStorageAdapter(cfg)
dev_rev_id = UUID('410a4548-111a-40b0-abaa-377d3eceb0e2')
pg.activate_revision(
    document_id='SAN-MAN-001',
    revision_id=dev_rev_id,
    validation_report={'embedding_profile': 'dev'}
)
print('Restored active revision to:', pg.get_active_revision('SAN-MAN-001'))
"

# 2. Revert .env
# Edit .env: MAINTIDOC_PROFILE=dev
```

Because both DEV and TARGET vectors exist concurrently in Qdrant, switching active revisions in PostgreSQL is completely non-destructive.

---

## 4. Resource & Memory Budget for 16 GB RAM Host

### 4.1 Memory Allocation Plan

| Component | Process | Resident Memory | Peak Memory | Optimization / Control |
|---|---|---|---|---|
| **Windows OS & Services** | System | ~4.5 GB | ~5.0 GB | Baseline host memory consumption. |
| **Docker Containers** | Docker Engine | ~1.5 GB | ~2.0 GB | Limits set in `docker-compose.yml` (PG: 512M, Qdrant: 512M, MinIO: 256M, MLflow: 1G). |
| **Ollama Service** | `ollama serve` | ~2.0 GB | ~2.5 GB | Model `llama3.2:3b` (Q4_K_M quantization). |
| **BGE-M3 Embedder** | Python / PyTorch | ~1.2 GB | ~1.4 GB | Lazy loaded on first text embedding request. |
| **Jina CLIP v2** | Python / PyTorch | ~1.1 GB | ~1.3 GB | Lazy loaded on first image embedding request. |
| **BGE Reranker v2-M3** | Python / PyTorch | ~1.1 GB | ~1.3 GB | Lazy loaded on first reranking request. |
| **Streamlit UI** | Python | ~0.3 GB | ~0.5 GB | Single-process web UI. |
| **Total Resident** | | **~11.7 GB** | **~14.0 GB** | **Safe within 15.82 GB Physical RAM.** |

### 4.2 Critical Rules for 16 GB Operation
1. **Never load models eagerly at module import time**: All `SentenceTransformer` and `CrossEncoder` instances must remain lazy properties or be loaded inside methods.
2. **Reuse Model Singletons**: Maintain model instances within `SentenceTransformerEmbeddingService` across queries; never instantiate `SentenceTransformer("BAAI/bge-m3")` on every request.
3. **RAM Guard Threshold**: Keep `_check_ram(min_free_gib=1.0)` in place to fail gracefully if the host has less than 1.0 GiB available.
4. **Offline Mode**: Set `HF_HUB_OFFLINE=1` when running without external internet access to prevent HuggingFace hub connection retries.
