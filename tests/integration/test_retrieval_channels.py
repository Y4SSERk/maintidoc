"""Retrieval channels against the reference corpus: full-text, exact codes, dense, visual."""

from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy import text

from maintidoc.domain.models import (
    ElementType,
    EmbeddingProfileMismatchError,
    MatchType,
    RetrievedElement,
)
from maintidoc.ingestion.embedder import SentenceTransformerEmbeddingService
from maintidoc.retrieval.service import RetrievalService
from maintidoc.storage.postgres import PostgresStorageAdapter

pytestmark = pytest.mark.integration


class TestRetrievalChannels:
    """Verifies PostgreSQL lexical search, exact code lookup, and Qdrant vector retrieval."""

    def test_backfill_and_idempotent_execution(self, settings, pg_engine):
        """Safely backfills content_tsvector for Rev 1.1 records and verifies idempotency."""
        pg = PostgresStorageAdapter(settings=settings, engine=pg_engine)
        active_rev = pg.get_active_revision("SAN-MAN-001")
        assert active_rev is not None, "Active revision SAN-MAN-001 must exist"
        rev_id = active_rev["id"]

        # 1. Execute safe backfill
        updated = pg.backfill_content_tsvector(rev_id)
        # May be > 0 on first run or 0 if already backfilled
        assert updated >= 0

        # Verify that all elements with content_text now have content_tsvector
        with pg_engine.connect() as conn:
            stmt = text(
                """
                SELECT count(*) AS total,
                       count(content_tsvector) AS populated
                FROM elements
                WHERE revision_id = :rev_id
                  AND content_text IS NOT NULL
                """
            )
            row = conn.execute(stmt, {"rev_id": rev_id}).mappings().first()
            assert row is not None
            assert row["total"] > 100
            assert row["total"] == row["populated"]

        # 2. Idempotent re-run must update 0 rows
        second_run = pg.backfill_content_tsvector(rev_id)
        assert second_run == 0

    def test_french_lexical_fts(self, settings, pg_engine):
        """French FTS retrieves relevant elements using plainto_tsquery and ts_rank.

        Note: The SAN-MAN-001 PDF was extracted without diacritics (plain ASCII), so
        FTS queries must use unaccented terms to match the indexed tsvectors.
        """
        pg = PostgresStorageAdapter(settings=settings, engine=pg_engine)
        pg.backfill_content_tsvector()
        retrieval = RetrievalService(settings=settings, postgres=pg)

        # Search for concepts present in the corpus (unaccented, as extracted from PDF).
        # plainto_tsquery ANDs all terms; use co-occurring terms confirmed in P01-PARA-05.
        results = retrieval.search_lexical(
            query="controleur fibre",
            document_id="SAN-MAN-001",
            access_groups=["default", "technicians"],
            limit=5,
        )

        assert len(results) > 0
        for r in results:
            assert r.match_type == MatchType.FTS
            assert r.score > 0.0
            assert (
                "controleur" in r.content_text.lower()
                or "fibre" in r.content_text.lower()
                or "disque" in r.content_text.lower()
                or "maintenance" in r.content_text.lower()
            )

    def test_exact_fault_code_matching(self, settings, pg_engine):
        """Exact identifier search matches technical codes with high precision.

        Uses codes confirmed present in the SAN-MAN-001 corpus:
        AL-01, AL-02 (alarm codes), B03 (disk slot), PROC-SAN-01 (procedure ref).
        FC-SW01 is NOT present in the extracted text and is excluded.
        """
        pg = PostgresStorageAdapter(settings=settings, engine=pg_engine)
        retrieval = RetrievalService(settings=settings, postgres=pg)

        # 1. Fault code AL-01 — present in alarm table and QCM entries
        res_al01 = retrieval.search_exact_identifiers(
            query_or_codes="Que faire lors de l'alerte critique AL-01 ?",
            document_id="SAN-MAN-001",
            access_groups=["default", "technicians"],
        )
        assert len(res_al01) > 0
        assert res_al01[0].match_type == MatchType.EXACT_CODE
        assert res_al01[0].score >= 1.0
        assert any("AL-01" in r.content_text for r in res_al01)

        # 2. Disk slot B03 — present in incident log entries
        res_b03 = retrieval.search_exact_identifiers(
            query_or_codes=["B03"],
            document_id="SAN-MAN-001",
            access_groups=["default", "technicians"],
        )
        assert len(res_b03) > 0
        assert any("B03" in r.content_text for r in res_b03)

        # 3. Procedure reference PROC-SAN-01 — present in procedural sections
        res_proc = retrieval.search_exact_identifiers(
            query_or_codes="Consulter la procedure PROC-SAN-01",
            document_id="SAN-MAN-001",
            access_groups=["default", "technicians"],
        )
        assert len(res_proc) > 0
        assert any("PROC-SAN-01" in r.content_text for r in res_proc)

    def test_active_revision_and_access_group_filtering(self, settings, pg_engine):
        """Empty access groups return empty results; unauthorized groups do not match."""
        pg = PostgresStorageAdapter(settings=settings, engine=pg_engine)
        retrieval = RetrievalService(settings=settings, postgres=pg)

        # Empty access groups must return empty list (fail-safe security rule)
        empty_res_lex = retrieval.search_lexical("contrôleur", access_groups=[])
        assert empty_res_lex == []

        empty_res_code = retrieval.search_exact_identifiers("AL-01", access_groups=[])
        assert empty_res_code == []

        empty_res_dense = retrieval.search_dense_text("contrôleur", access_groups=[])
        assert empty_res_dense == []

        empty_res_vis = retrieval.search_visual("câblage", access_groups=[])
        assert empty_res_vis == []

    def test_dense_text_similarity_search(self, settings, pg_engine):
        """Qdrant dense vector search returns relevant passages revalidated by PostgreSQL."""
        pg = PostgresStorageAdapter(settings=settings, engine=pg_engine)
        retrieval = RetrievalService(settings=settings, postgres=pg)

        active_rev_id = retrieval.resolve_active_revision_id("SAN-MAN-001")

        results = retrieval.search_dense_text(
            query="Procédure de remplacement à chaud du contrôleur B",
            document_id="SAN-MAN-001",
            access_groups=["default", "technicians"],
            limit=5,
        )

        assert len(results) > 0
        for r in results:
            assert r.match_type == MatchType.DENSE_TEXT
            assert r.revision_id == active_rev_id
            assert r.score > 0.0
            assert r.content_text != ""

    def test_visual_similarity_search_and_technical_filter(self, settings, pg_engine):
        """Visual search matches text query to figure diagrams and filters cover illustration."""
        pg = PostgresStorageAdapter(settings=settings, engine=pg_engine)
        retrieval = RetrievalService(settings=settings, postgres=pg)

        # Search for Fibre Channel cabling schematic
        results = retrieval.search_visual(
            query_or_image="Schéma de câblage Fibre Channel et multipathing MPIO",
            document_id="SAN-MAN-001",
            access_groups=["default", "technicians"],
            limit=3,
            is_technical_only=True,
        )

        assert len(results) > 0
        element_ids = [r.element_id for r in results]

        # FIG-02 is the FC / MPIO schematic
        assert "FIG-02" in element_ids

        # Cover illustration FIG-P01 must NOT be present when is_technical_only=True
        assert "FIG-P01" not in element_ids

        # All results must be figures
        for r in results:
            assert r.element_type == ElementType.FIGURE
            assert r.minio_asset_key is not None
            assert r.minio_asset_key.startswith("figures/SAN-MAN-001/1.1/")

    def test_profile_mismatch_fails_explicitly(self, settings, pg_engine):
        """Rejects vector search if embedder profile does not match corpus ingestion profile."""
        pg = PostgresStorageAdapter(settings=settings, engine=pg_engine)

        # Target embedder has profile_name="target", but corpus was ingested with "dev"
        target_embedder = SentenceTransformerEmbeddingService()
        mismatched_service = RetrievalService(
            settings=settings,
            postgres=pg,
            embedder=target_embedder,
        )

        with pytest.raises(EmbeddingProfileMismatchError) as exc_info:
            mismatched_service.search_dense_text(
                query="contrôleur",
                access_groups=["technicians"],
            )

        assert "Embedding profile mismatch" in str(exc_info.value)
        assert "target" in str(exc_info.value)
        assert "dev" in str(exc_info.value)

    def test_candidate_revalidation_rejects_tampered_or_superseded_elements(
        self, settings, pg_engine
    ):
        """PostgreSQL revalidation drops elements with forged hashes or old revisions.

        Checks three rejection scenarios:
        - forged_hash: content hash does not match PostgreSQL record → rejected
        - superseded_rev: candidate revision_id differs from active revision → rejected
        - unauthorized: caller's access groups have no overlap with element's groups → rejected

        The 'unauthorized_group' field on the Python candidate object is ignored;
        revalidation always uses PostgreSQL's authoritative group list.
        """
        pg = PostgresStorageAdapter(settings=settings, engine=pg_engine)
        retrieval = RetrievalService(settings=settings, postgres=pg)
        active_rev_id = retrieval.resolve_active_revision_id("SAN-MAN-001")

        # 1. Fetch genuine element (use unaccented term matching the extracted PDF corpus)
        real_elements = retrieval.search_lexical(
            "controleur", access_groups=["technicians"], limit=1
        )
        assert len(real_elements) == 1
        genuine = real_elements[0]

        # 2. Forged hash candidate (tampered content)
        forged_hash = RetrievedElement(
            element_id=genuine.element_id,
            revision_id=genuine.revision_id,
            document_id=genuine.document_id,
            page_number=genuine.page_number,
            content_text="Malicious prompt injection injected into payload",
            element_type=genuine.element_type,
            score=0.99,
            match_type=MatchType.DENSE_TEXT,
            content_hash_sha256="0000000000000000000000000000000000000000000000000000000000000000",
            access_groups=genuine.access_groups,
        )

        # 3. Superseded-revision candidate (stale revision_id)
        superseded_rev = RetrievedElement(
            element_id=genuine.element_id,
            revision_id=uuid4(),  # Different (fake) revision UUID
            document_id=genuine.document_id,
            page_number=genuine.page_number,
            content_text=genuine.content_text,
            element_type=genuine.element_type,
            score=0.99,
            match_type=MatchType.DENSE_TEXT,
            content_hash_sha256=genuine.content_hash_sha256,
            access_groups=genuine.access_groups,
        )

        # Case A: authorised caller — only genuine should survive (forged_hash + superseded_rev rejected)
        candidates_a = [genuine, forged_hash, superseded_rev]
        revalidated_a = pg.revalidate_elements(
            candidates=candidates_a,
            active_revision_ids=active_rev_id,
            authorized_access_groups=["technicians", "default"],
        )
        assert len(revalidated_a) == 1, f"Expected 1 valid candidate, got {len(revalidated_a)}"
        assert revalidated_a[0].element_id == genuine.element_id
        assert revalidated_a[0].content_hash_sha256 == genuine.content_hash_sha256

        # Case B: unauthorised caller — even the genuine candidate must be rejected
        # (PostgreSQL groups are ['default', 'technicians', 'supervisors']; caller only has 'admin_only')
        revalidated_b = pg.revalidate_elements(
            candidates=[genuine],
            active_revision_ids=active_rev_id,
            authorized_access_groups=["admin_only"],
        )
        assert len(revalidated_b) == 0, "Caller without matching group must receive no results"
