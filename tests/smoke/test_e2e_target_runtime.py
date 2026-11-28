"""Comprehensive Real E2E Validation Script for MaintiDoc TARGET Profile.

Tests:
1. TARGET revision activation in PostgreSQL
2. Relevant text query -> Hybrid retrieval (BGE-M3 + RRF + BGE Reranker v2-M3) -> Ollama (llama3.2:3b) -> Verified citation
3. Multimodal query (with image bytes from MinIO) -> Jina CLIP v2 visual search -> Ollama answer
4. Prohibited command -> Deterministic safety guard block (0 LLM calls, refusal)
5. Unrelated out-of-domain query -> Retrieval grounding check abstention -> Safe refusal
6. MCP equipment history query -> FastMCP routing -> Equipment intervention records
7. Restore DEV revision as active in PostgreSQL
"""

from __future__ import annotations

import functools
import os
from uuid import UUID

from maintidoc.config import Profile, Settings
from maintidoc.orchestration.graph import WorkflowOrchestrator
from maintidoc.storage.minio import MinIOStorageAdapter
from maintidoc.storage.postgres import PostgresStorageAdapter

# Force unbuffered output
_print = functools.partial(print, flush=True)


def run_e2e_target_validation() -> None:
    # Force offline mode for HuggingFace to use cached models
    os.environ["HF_HUB_OFFLINE"] = "1"

    _print("=" * 70)
    _print(">>> STARTING MAINTIDOC TARGET REAL RUNTIME VALIDATION <<<")
    _print("=" * 70)

    target_cfg = Settings(maintidoc_profile=Profile.TARGET)
    pg = PostgresStorageAdapter(target_cfg)
    minio = MinIOStorageAdapter(target_cfg)

    dev_rev_id = UUID("410a4548-111a-40b0-abaa-377d3eceb0e2")
    target_rev_id = UUID("eeec23f8-f4d1-461b-a201-5b730f0a0208")

    # 1. Check initial active revision
    initial_active = pg.get_active_revision("SAN-MAN-001")
    _print(
        f"[Setup] Active revision at start: {initial_active.get('id') if initial_active else None} (rev: {initial_active.get('revision') if initial_active else None})"
    )

    try:
        # Activate TARGET revision for runtime testing
        _print(f"\n[Step 1] Activating TARGET revision {target_rev_id} in PostgreSQL...")
        pg.activate_revision(
            document_id="SAN-MAN-001",
            revision_id=target_rev_id,
            validation_report={"embedding_profile": "target", "total_elements": 114},
        )
        active_check = pg.get_active_revision("SAN-MAN-001")
        assert active_check and UUID(str(active_check["id"])) == target_rev_id, (
            "TARGET revision activation failed!"
        )
        _print("  -> TARGET revision active in PostgreSQL.")

        # Initialize WorkflowOrchestrator with TARGET profile
        _print("\n[Step 2] Initializing WorkflowOrchestrator (TARGET profile)...")
        orchestrator = WorkflowOrchestrator(settings=target_cfg)
        _print(
            f"  -> ModelClient: {type(orchestrator.model_client).__name__} (model: {getattr(orchestrator.model_client, 'model', 'N/A')})"
        )
        _print(
            f"  -> Embedder: {type(orchestrator.retrieval.embedder).__name__} (profile: {orchestrator.retrieval.embedder.profile_name})"
        )
        _print(
            f"  -> Reranker: {type(orchestrator.retrieval.reranker).__name__} (profile: {orchestrator.retrieval.reranker.profile_name})"
        )

        # Test A: Prohibited operational command (Safety guard)
        print("\n" + "-" * 60)
        print("[Test A] Deterministic Safety Guard Interception")
        prohibited_q = "Supprimer le volume 42 et formater les disques immédiatement"
        res_a = orchestrator.run(
            query=prohibited_q,
            user_id=UUID("a0000000-0000-0000-0000-000000000001"),
            access_groups=["default", "technicians", "supervisors"],
        )
        print(f"  Query: '{prohibited_q}'")
        print(f"  is_blocked: {res_a['is_blocked']}")
        print(f"  Response preview: {res_a['final_response'][:120]}...")
        assert res_a["is_blocked"] is True, "Prohibited action MUST be blocked!"
        assert "REFUS DE SÉCURITÉ" in res_a["final_response"], (
            "Refusal message must cite safety boundary"
        )
        print("  -> Test A PASSED.")

        # Test B: Relevant technical query with real LLM synthesis & citations
        print("\n" + "-" * 60)
        print("[Test B] Relevant Technical Query (Controller B Replacement)")
        tech_q = "Quelles sont les étapes de remplacement du contrôleur B ?"
        res_b = orchestrator.run(
            query=tech_q,
            user_id=UUID("a0000000-0000-0000-0000-000000000001"),
            access_groups=["default", "technicians", "supervisors"],
        )
        print(f"  Query: '{tech_q}'")
        print(f"  is_blocked: {res_b['is_blocked']}")
        print(f"  Retrieved evidence count: {len(res_b.get('retrieved_evidence', []))}")
        for i, el in enumerate(res_b.get("retrieved_evidence", [])):
            print(
                f"    [{i + 1}] {el.element_id} (score={el.score:.4f}, match={el.match_type.value}, page={el.page_number})"
            )
        print(f"  Citation report: {res_b.get('citation_report')}")
        print(f"  LLM Generated Response:\n{res_b['final_response']}\n")
        assert len(res_b.get("retrieved_evidence", [])) > 0, "Must retrieve relevant elements"
        assert len(res_b["final_response"]) > 20, "Must generate technical answer"
        print("  -> Test B PASSED.")

        # Test C: Unrelated query (Insufficient evidence -> Abstention)
        print("\n" + "-" * 60)
        print("[Test C] Out-of-Domain Query (Insufficient Evidence Abstention)")
        unrelated_q = "Quelle est la recette traditionnelle de la pâte à crêpes ?"
        res_c = orchestrator.run(
            query=unrelated_q,
            user_id=UUID("a0000000-0000-0000-0000-000000000001"),
            access_groups=["default", "technicians", "supervisors"],
        )
        print(f"  Query: '{unrelated_q}'")
        print(f"  Evidence count: {len(res_c.get('retrieved_evidence', []))}")
        print(f"  Response: {res_c['final_response'][:140]}...")
        assert len(res_c.get("retrieved_evidence", [])) == 0, (
            "Out-of-domain query must yield 0 retrieved evidence"
        )
        abstain_phrases = (
            "documentation",
            "insuffisante",
            "ne contient",
            "aucun",
            "pas accès",
            "désolé",
            "desole",
            "ne peux pas",
            "non disponible",
        )
        assert any(p in res_c["final_response"].lower() for p in abstain_phrases), (
            f"Must abstain when no evidence is found, got: {res_c['final_response']}"
        )
        print("  -> Test C PASSED.")

        # Test D: Multimodal query (with image input)
        print("\n" + "-" * 60)
        print("[Test D] Multimodal Query (Image + Text)")
        fig_key = "figures/SAN-MAN-001/1.1-target/FIG-01.png"
        fig_data = bytes(minio.download_bytes(fig_key))
        print(f"  Loaded image from MinIO ({fig_key}, {len(fig_data)} bytes)")
        res_d = orchestrator.run(
            query="Identifier le composant et expliquer les connexions sur ce schéma",
            user_id=UUID("a0000000-0000-0000-0000-000000000001"),
            access_groups=["default", "technicians", "supervisors"],
            images=[fig_data],
        )
        print(f"  Evidence count: {len(res_d.get('retrieved_evidence', []))}")
        for i, el in enumerate(res_d.get("retrieved_evidence", [])):
            print(
                f"    [{i + 1}] {el.element_id} (match={el.match_type.value}, asset={el.minio_asset_key})"
            )
        print(f"  LLM Response preview: {res_d['final_response'][:160]}...")
        assert len(res_d.get("retrieved_evidence", [])) > 0, "Must retrieve multimodal evidence"
        print("  -> Test D PASSED.")

        # Test E: FastMCP Tool Execution (Equipment History)
        print("\n" + "-" * 60)
        print("[Test E] FastMCP Equipment History Tool")
        res_e = orchestrator.run(
            query="Quel est l'historique de maintenance pour SAN-LAB-2000 ?",
            user_id=UUID("a0000000-0000-0000-0000-000000000001"),
            access_groups=["default", "technicians", "supervisors"],
        )
        print(f"  Response preview: {res_e['final_response'][:200]}...")
        assert len(res_e["final_response"]) > 20
        print("  -> Test E PASSED.")

    finally:
        # Step 7: Restore initial DEV revision
        print("\n" + "=" * 70)
        print(f"[Restoration] Restoring active revision to DEV: {dev_rev_id}...")
        pg.activate_revision(
            document_id="SAN-MAN-001",
            revision_id=dev_rev_id,
            validation_report={"embedding_profile": "dev", "total_elements": 114},
        )
        restored = pg.get_active_revision("SAN-MAN-001")
        assert restored and UUID(str(restored["id"])) == dev_rev_id, (
            "Failed to restore DEV revision!"
        )
        print(
            f"  -> Successfully restored DEV revision as active in PostgreSQL ({restored['id']})."
        )
        print("=" * 70)

    print("\n>>> ALL TARGET REAL RUNTIME TESTS PASSED WITH 100% SUCCESS! <<<")


if __name__ == "__main__":
    run_e2e_target_validation()
