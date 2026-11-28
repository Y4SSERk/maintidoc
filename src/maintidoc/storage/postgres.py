"""PostgreSQL document registry and two-phase revision lifecycle manager."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import ARRAY, String, bindparam, create_engine, text

from maintidoc.config import Settings, get_settings
from maintidoc.domain.models import ElementType, MatchType, RetrievedElement

if TYPE_CHECKING:
    from sqlalchemy.engine import Engine

# Matches technical codes like AL-01, FC-SW01, INC-104, CTRL-A, PROC-SAN-01, B03, FIG-04, P05-TAB01-R02, etc.
TECH_IDENTIFIER_PATTERN = re.compile(
    r"\b(?:[A-Z0-9]{1,6}(?:-[A-Z0-9]+)+|[A-Z]\d{2,3})\b",
    re.IGNORECASE,
)

EXCLUDED_TECH_IDENTIFIERS = frozenset({"SAN-LAB", "SAN-MAN"})


def extract_technical_identifiers(query: str) -> list[str]:
    """Extract candidate technical identifiers (codes, slots, switches, procedures) from query text."""
    matches = TECH_IDENTIFIER_PATTERN.findall(query)
    seen: set[str] = set()
    result: list[str] = []
    for m in matches:
        upper_m = m.upper()
        if upper_m not in seen and upper_m not in EXCLUDED_TECH_IDENTIFIERS:
            seen.add(upper_m)
            result.append(upper_m)
    return result


class PostgresStorageAdapter:
    """Manages documents, revisions, and elements metadata in PostgreSQL as the sole authority."""

    def __init__(self, settings: Settings | None = None, engine: Engine | None = None) -> None:
        self.settings = settings or get_settings()
        self.engine = engine or create_engine(self.settings.postgres_dsn, pool_pre_ping=True)

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        """Fetch document record by document_id."""
        stmt = text(
            """
            SELECT document_id, title, document_type, equipment_family,
                   access_groups, active_revision_id, created_at, updated_at
            FROM documents
            WHERE document_id = :doc_id
            """
        )
        with self.engine.connect() as conn:
            row = conn.execute(stmt, {"doc_id": document_id}).mappings().first()
            return dict(row) if row else None

    def get_active_revision(self, document_id: str) -> dict[str, Any] | None:
        """Fetch the current active revision for a document."""
        stmt = text(
            """
            SELECT dr.id, dr.document_id, dr.revision, dr.status,
                   dr.file_hash_sha256, dr.minio_pdf_key, dr.validation_report,
                   dr.ingested_at, dr.activated_at
            FROM document_revisions dr
            JOIN documents d ON d.active_revision_id = dr.id
            WHERE d.document_id = :doc_id
            """
        )
        with self.engine.connect() as conn:
            row = conn.execute(stmt, {"doc_id": document_id}).mappings().first()
            return dict(row) if row else None

    def get_active_revision_by_hash(
        self, document_id: str, file_hash: str
    ) -> dict[str, Any] | None:
        """Check if the currently active revision matches the given file hash."""
        stmt = text(
            """
            SELECT dr.id, dr.document_id, dr.revision, dr.status,
                   dr.file_hash_sha256, dr.minio_pdf_key
            FROM document_revisions dr
            JOIN documents d ON d.active_revision_id = dr.id
            WHERE d.document_id = :doc_id AND dr.file_hash_sha256 = :file_hash
            """
        )
        with self.engine.connect() as conn:
            row = (
                conn.execute(stmt, {"doc_id": document_id, "file_hash": file_hash})
                .mappings()
                .first()
            )
            return dict(row) if row else None

    def register_document(
        self,
        document_id: str,
        title: str,
        document_type: str = "manual",
        equipment_family: str = "SAN-LAB-2000",
        access_groups: list[str] | None = None,
    ) -> None:
        """Upsert a document entry into the documents table."""
        groups = access_groups or ["default", "technicians", "supervisors"]
        stmt = text(
            """
            INSERT INTO documents (document_id, title, document_type, equipment_family, access_groups)
            VALUES (:doc_id, :title, :doc_type, :family, :access_groups)
            ON CONFLICT (document_id) DO UPDATE SET
                title = EXCLUDED.title,
                document_type = EXCLUDED.document_type,
                equipment_family = EXCLUDED.equipment_family,
                access_groups = EXCLUDED.access_groups,
                updated_at = NOW()
            """
        )
        with self.engine.begin() as conn:
            conn.execute(
                stmt,
                {
                    "doc_id": document_id,
                    "title": title,
                    "doc_type": document_type,
                    "family": equipment_family,
                    "access_groups": groups,
                },
            )

    def create_revision(
        self,
        document_id: str,
        revision: str,
        file_hash_sha256: str,
        minio_pdf_key: str | None = None,
    ) -> UUID:
        """Create a new document revision in 'draft' status."""
        stmt = text(
            """
            INSERT INTO document_revisions (document_id, revision, status, file_hash_sha256, minio_pdf_key)
            VALUES (:doc_id, :revision, 'draft', :file_hash, :pdf_key)
            ON CONFLICT (document_id, revision) DO UPDATE SET
                status = 'draft',
                file_hash_sha256 = EXCLUDED.file_hash_sha256,
                minio_pdf_key = EXCLUDED.minio_pdf_key,
                validation_report = NULL,
                activated_at = NULL,
                ingested_at = NOW()
            RETURNING id
            """
        )
        with self.engine.begin() as conn:
            result = conn.execute(
                stmt,
                {
                    "doc_id": document_id,
                    "revision": revision,
                    "file_hash": file_hash_sha256,
                    "pdf_key": minio_pdf_key,
                },
            )
            rev_id: Any = result.scalar_one()
            return UUID(str(rev_id))

    def insert_elements(self, elements_data: list[dict[str, Any]]) -> int:
        """Insert element records associated with a revision."""
        if not elements_data:
            return 0

        stmt = text(
            """
            INSERT INTO elements (
                revision_id, element_id, element_type, page_number,
                content_text, structured_data, content_hash_sha256,
                minio_asset_key, qdrant_point_id, access_groups, equipment_type,
                content_tsvector
            )
            VALUES (
                :revision_id, :element_id, :element_type, :page_number,
                :content_text, :structured_data, :content_hash_sha256,
                :minio_asset_key, :qdrant_point_id, :access_groups, :equipment_type,
                to_tsvector('french', coalesce(:content_text, ''))
            )
            """
        )

        # Ensure json serialization for dict fields
        formatted_rows: list[dict[str, Any]] = []
        for e in elements_data:
            row = dict(e)
            if isinstance(row.get("structured_data"), dict):
                row["structured_data"] = json.dumps(row["structured_data"])
            formatted_rows.append(row)

        with self.engine.begin() as conn:
            conn.execute(stmt, formatted_rows)

        return len(formatted_rows)

    def activate_revision(
        self,
        document_id: str,
        revision_id: UUID,
        validation_report: dict[str, Any],
    ) -> None:
        """Atomically activate the new revision and supersede the previous active revision."""
        with self.engine.begin() as conn:
            # 1. Supersede current active revision
            conn.execute(
                text(
                    """
                    UPDATE document_revisions
                    SET status = 'superseded'
                    WHERE document_id = :doc_id
                      AND status = 'active'
                      AND id != :new_rev_id
                    """
                ),
                {"doc_id": document_id, "new_rev_id": revision_id},
            )

            # 2. Activate the new revision
            conn.execute(
                text(
                    """
                    UPDATE document_revisions
                    SET status = 'active',
                        activated_at = NOW(),
                        validation_report = :report
                    WHERE id = :new_rev_id
                    """
                ),
                {"new_rev_id": revision_id, "report": json.dumps(validation_report)},
            )

            # 3. Update documents.active_revision_id (Sole Authority)
            conn.execute(
                text(
                    """
                    UPDATE documents
                    SET active_revision_id = :new_rev_id,
                        updated_at = NOW()
                    WHERE document_id = :doc_id
                    """
                ),
                {"doc_id": document_id, "new_rev_id": revision_id},
            )

    def mark_revision_failed(self, revision_id: UUID, report: dict[str, Any]) -> None:
        """Mark a revision as failed if integrity validation or upsert failed."""
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    """
                    UPDATE document_revisions
                    SET status = 'failed',
                        validation_report = :report
                    WHERE id = :rev_id
                    """
                ),
                {"rev_id": revision_id, "report": json.dumps(report)},
            )

    def count_elements_by_revision(self, revision_id: UUID) -> int:
        """Return total element count for a revision."""
        stmt = text("SELECT COUNT(*) FROM elements WHERE revision_id = :rev_id")
        with self.engine.connect() as conn:
            return conn.execute(stmt, {"rev_id": revision_id}).scalar_one()

    def get_elements_by_revision(self, revision_id: UUID) -> list[dict[str, Any]]:
        """Fetch all elements for a specific revision."""
        stmt = text(
            """
            SELECT id, revision_id, element_id, element_type, page_number,
                   content_text, structured_data, content_hash_sha256,
                   minio_asset_key, qdrant_point_id, access_groups, equipment_type
            FROM elements
            WHERE revision_id = :rev_id
            ORDER BY page_number, element_id
            """
        )
        with self.engine.connect() as conn:
            rows = conn.execute(stmt, {"rev_id": revision_id}).mappings().all()
            return [dict(r) for r in rows]

    def backfill_content_tsvector(self, revision_id: UUID | None = None) -> int:
        """Safely and idempotently populate content_tsvector for elements where it is NULL.

        If revision_id is provided, only elements for that revision are updated.
        Returns the number of rows updated.
        """
        if revision_id:
            stmt = text(
                """
                UPDATE elements
                SET content_tsvector = to_tsvector('french', coalesce(content_text, ''))
                WHERE content_tsvector IS NULL
                  AND content_text IS NOT NULL
                  AND revision_id = :rev_id
                """
            )
            params: dict[str, Any] = {"rev_id": revision_id}
        else:
            stmt = text(
                """
                UPDATE elements
                SET content_tsvector = to_tsvector('french', coalesce(content_text, ''))
                WHERE content_tsvector IS NULL
                  AND content_text IS NOT NULL
                """
            )
            params = {}

        with self.engine.begin() as conn:
            result = conn.execute(stmt, params)
            return int(result.rowcount)

    def search_lexical(
        self,
        query: str,
        revision_id: UUID,
        access_groups: list[str],
        limit: int = 10,
    ) -> list[RetrievedElement]:
        """Execute French full-text search using plainto_tsquery('french', ...) and ts_rank."""
        if not access_groups or not query.strip():
            return []

        stmt = text(
            """
            SELECT e.id, e.revision_id, e.element_id, e.element_type, e.page_number,
                   e.content_text, e.structured_data, e.content_hash_sha256,
                   e.minio_asset_key, e.access_groups, e.equipment_type,
                   d.document_id,
                   ts_rank(e.content_tsvector, plainto_tsquery('french', :query)) AS rank_score
            FROM elements e
            JOIN document_revisions dr ON dr.id = e.revision_id
            JOIN documents d ON d.document_id = dr.document_id
             WHERE e.revision_id = :rev_id
              AND e.access_groups && :access_groups
              AND e.content_tsvector @@ plainto_tsquery('french', :query)
            ORDER BY rank_score DESC, e.page_number, e.element_id
            LIMIT :limit
            """
        ).bindparams(bindparam("access_groups", type_=ARRAY(String)))
        with self.engine.connect() as conn:
            rows = (
                conn.execute(
                    stmt,
                    {
                        "query": query,
                        "rev_id": revision_id,
                        "access_groups": access_groups,
                        "limit": limit,
                    },
                )
                .mappings()
                .all()
            )

            results: list[RetrievedElement] = []
            for r in rows:
                structured = r["structured_data"]
                if isinstance(structured, str):
                    structured = json.loads(structured)
                elif structured is None:
                    structured = {}

                results.append(
                    RetrievedElement(
                        element_id=r["element_id"],
                        revision_id=r["revision_id"],
                        document_id=r["document_id"],
                        page_number=r["page_number"],
                        content_text=r["content_text"] or "",
                        element_type=ElementType(r["element_type"]),
                        score=float(r["rank_score"]),
                        match_type=MatchType.FTS,
                        content_hash_sha256=r["content_hash_sha256"],
                        minio_asset_key=r["minio_asset_key"],
                        access_groups=list(r["access_groups"] or []),
                        equipment_type=r["equipment_type"],
                        structured_data=structured,
                    )
                )
            return results

    def search_exact_identifiers(
        self,
        identifiers: list[str],
        revision_id: UUID,
        access_groups: list[str],
        limit: int = 10,
    ) -> list[RetrievedElement]:
        """Retrieve elements with exact matches on technical codes and identifiers."""
        if not access_groups or not identifiers:
            return []

        codes = [c.strip().upper() for c in identifiers if c.strip()]
        if not codes:
            return []

        # Build regex alternation for word-boundary matching in content_text or structured_data.
        # Use POSIX [[:<:]] / [[:>:]] anchors — compatible with hyphenated codes like AL-01, B03.
        # Codes contain only [A-Z0-9-] and do not require re.escape.
        regex_pattern = "[[:<:]](" + "|".join(codes) + ")[[:>:]]"

        stmt = text(
            """
            SELECT e.id, e.revision_id, e.element_id, e.element_type, e.page_number,
                   e.content_text, e.structured_data, e.content_hash_sha256,
                   e.minio_asset_key, e.access_groups, e.equipment_type,
                   d.document_id,
                   CASE
                       WHEN UPPER(e.element_id) = ANY(:codes) THEN 2.0
                       WHEN e.content_text ~* :regex_pattern THEN 1.5
                       ELSE 1.0
                   END AS match_score
            FROM elements e
            JOIN document_revisions dr ON dr.id = e.revision_id
            JOIN documents d ON d.document_id = dr.document_id
            WHERE e.revision_id = :rev_id
              AND e.access_groups && :access_groups
              AND (
                  UPPER(e.element_id) = ANY(:codes)
                  OR e.content_text ~* :regex_pattern
                  OR e.structured_data::text ~* :regex_pattern
              )
            ORDER BY match_score DESC, e.page_number, e.element_id
            LIMIT :limit
            """
        ).bindparams(bindparam("access_groups", type_=ARRAY(String)))
        with self.engine.connect() as conn:
            rows = (
                conn.execute(
                    stmt,
                    {
                        "codes": codes,
                        "regex_pattern": regex_pattern,
                        "rev_id": revision_id,
                        "access_groups": access_groups,
                        "limit": limit,
                    },
                )
                .mappings()
                .all()
            )

            results: list[RetrievedElement] = []
            for r in rows:
                structured = r["structured_data"]
                if isinstance(structured, str):
                    structured = json.loads(structured)
                elif structured is None:
                    structured = {}

                results.append(
                    RetrievedElement(
                        element_id=r["element_id"],
                        revision_id=r["revision_id"],
                        document_id=r["document_id"],
                        page_number=r["page_number"],
                        content_text=r["content_text"] or "",
                        element_type=ElementType(r["element_type"]),
                        score=float(r["match_score"]),
                        match_type=MatchType.EXACT_CODE,
                        content_hash_sha256=r["content_hash_sha256"],
                        minio_asset_key=r["minio_asset_key"],
                        access_groups=list(r["access_groups"] or []),
                        equipment_type=r["equipment_type"],
                        structured_data=structured,
                    )
                )
            return results

    def revalidate_elements(
        self,
        candidates: list[RetrievedElement],
        active_revision_id: UUID,
        authorized_access_groups: list[str] | None = None,
    ) -> list[RetrievedElement]:
        """Revalidate candidates against PostgreSQL to confirm active revision and integrity.

        Discards any candidate that:
        1. Does not belong to active_revision_id in PostgreSQL.
        2. Has a mismatched content_hash_sha256 or page_number.
        3. Exceeds authorized_access_groups if specified.
        """
        if not candidates:
            return []

        element_ids = [c.element_id for c in candidates]
        stmt = text(
            """
            SELECT e.element_id, e.revision_id, e.page_number,
                   e.content_hash_sha256, e.access_groups
            FROM elements e
            WHERE e.revision_id = :active_rev_id
              AND e.element_id = ANY(:element_ids)
            """
        )
        with self.engine.connect() as conn:
            rows = (
                conn.execute(
                    stmt,
                    {"active_rev_id": active_revision_id, "element_ids": element_ids},
                )
                .mappings()
                .all()
            )

        pg_lookup = {r["element_id"]: dict(r) for r in rows}

        revalidated: list[RetrievedElement] = []
        for cand in candidates:
            pg_el = pg_lookup.get(cand.element_id)
            if not pg_el:
                # Element not found in active revision → reject (may belong to superseded revision)
                continue

            # Candidate's claimed revision_id must match the authoritative active revision
            if cand.revision_id != active_revision_id:
                continue

            # Content integrity: hash and page number must match PostgreSQL
            if pg_el["content_hash_sha256"] != cand.content_hash_sha256:
                continue

            if pg_el["page_number"] != cand.page_number:
                continue

            # Access authorisation: PostgreSQL's groups are authoritative, not the candidate's
            if authorized_access_groups is not None:
                el_groups = set(pg_el["access_groups"] or [])
                if not el_groups.intersection(authorized_access_groups):
                    continue

            revalidated.append(cand)

        return revalidated
