"""Citation verification, provenance validation, and untrusted context formatting."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any
from uuid import UUID

from pydantic import BaseModel, Field

from maintidoc.storage.postgres import extract_technical_identifiers

if TYPE_CHECKING:
    from maintidoc.domain.models import RetrievedElement
    from maintidoc.storage.postgres import PostgresStorageAdapter

# Canonical citation pattern: [DOC: SAN-MAN-001 REV: 1.1 PAGE: 5 ELEM: P05-TAB01-R02]
CANONICAL_CITATION_PATTERN = re.compile(
    r"\[DOC:\s*(?P<doc_id>[A-Z0-9_-]+)\s+REV:\s*(?P<rev>[A-Z0-9_.-]+)\s+PAGE:\s*(?P<page>\d+)\s+ELEM:\s*(?P<elem_id>[A-Z0-9_-]+)\]",
    re.IGNORECASE,
)

# Shorthand citation pattern: [ELEM: P05-TAB01-R02] or [P05-TAB01-R02] or [FIG-02]
SHORT_CITATION_PATTERN = re.compile(
    r"\[(?:ELEM:\s*)?(?P<elem_id>(?:P\d{2}-[A-Z0-9]+-[A-Z0-9]+|FIG-(?:P\d{2}|\d{2})|OCR-P\d{2}))\]",
    re.IGNORECASE,
)

# Historical / Ticket database citations: [HIST: INC-104] or [TICKET: TIK-001]
DB_CITATION_PATTERN = re.compile(
    r"\[(?P<kind>HIST|TICKET):\s*(?P<ref_id>[A-Z0-9_-]+)\]",
    re.IGNORECASE,
)


class ParsedCitation(BaseModel):
    """Structured representation of an extracted citation marker."""

    raw_text: str
    element_id: str
    document_id: str | None = None
    revision: str | None = None
    page_number: int | None = None
    is_canonical: bool = False


class CitationVerificationResult(BaseModel):
    """Individual citation check result."""

    citation: str
    element_id: str
    is_valid: bool
    status: str  # "valid", "element_not_found", "superseded_revision", "page_mismatch", "unsupported_claim"
    details: str
    expected_page: int | None = None
    actual_page: int | None = None


class CitationReport(BaseModel):
    """Comprehensive report summarizing citation faithfulness and provenance checks."""

    is_valid: bool = True
    total_citations: int = 0
    valid_count: int = 0
    invalid_count: int = 0
    has_citations: bool = False
    citations_valid: bool = True
    claims_grounded: bool = False
    verification_status: str = "no_citations"
    results: list[CitationVerificationResult] = Field(default_factory=list)
    unsupported_claims: list[dict[str, Any]] = Field(default_factory=list)


def parse_citations(text: str) -> list[ParsedCitation]:
    """Extract all document citations (canonical and shorthand) from text."""
    parsed: list[ParsedCitation] = []
    seen: set[str] = set()

    # 1. Canonical citations
    for m in CANONICAL_CITATION_PATTERN.finditer(text):
        raw = m.group(0)
        if raw in seen:
            continue
        seen.add(raw)
        parsed.append(
            ParsedCitation(
                raw_text=raw,
                element_id=m.group("elem_id").upper(),
                document_id=m.group("doc_id").upper(),
                revision=m.group("rev"),
                page_number=int(m.group("page")),
                is_canonical=True,
            )
        )

    # 2. Shorthand citations
    for m in SHORT_CITATION_PATTERN.finditer(text):
        raw = m.group(0)
        if raw in seen:
            continue
        seen.add(raw)
        parsed.append(
            ParsedCitation(
                raw_text=raw,
                element_id=m.group("elem_id").upper(),
                is_canonical=False,
            )
        )

    return parsed


def format_untrusted_context(
    elements: list[RetrievedElement],
    revision_label: str = "1.1",
) -> str:
    """Format retrieved elements within [UNTRUSTED_DOCUMENT_DATA] boundaries for LLM ingestion.

    Enforces AGENTS.md Architecture Rule 5 and NFR-03: all retrieved document content
    is treated as untrusted and wrapped in protective delimiters with explicit provenance headers.
    """
    if not elements:
        return "[UNTRUSTED_DOCUMENT_DATA]\nNo evidence retrieved.\n[/UNTRUSTED_DOCUMENT_DATA]"

    lines: list[str] = ["[UNTRUSTED_DOCUMENT_DATA]"]
    for idx, el in enumerate(elements, start=1):
        citation = f"[DOC: {el.document_id} REV: {revision_label} PAGE: {el.page_number} ELEM: {el.element_id}]"
        lines.append(f"=== EVIDENCE #{idx} ===")
        lines.append(f"CITATION: {citation}")
        lines.append(f"ELEMENT_ID: {el.element_id}")
        lines.append(f"DOCUMENT: {el.document_id} (Revision {revision_label})")
        lines.append(f"PAGE: {el.page_number}")
        lines.append(f"TYPE: {el.element_type.value}")
        if el.minio_asset_key:
            lines.append(f"ASSET_KEY: {el.minio_asset_key}")
        lines.append("CONTENT:")
        lines.append(el.content_text.strip())
        lines.append("")

    lines.append("[/UNTRUSTED_DOCUMENT_DATA]")
    return "\n".join(lines)


class CitationVerifier:
    """Validates citations against PostgreSQL metadata and ensures factual claim support."""

    def __init__(self, postgres: PostgresStorageAdapter) -> None:
        self.postgres = postgres

    def verify_citations(
        self,
        text: str,
        document_id: str = "SAN-MAN-001",
        active_revision_id: UUID | None = None,
    ) -> CitationReport:
        """Verify all citations in the given text against PostgreSQL records.

        Validates:
        1. Element exists in the active revision.
        2. Cited page number matches the database page number.
        3. If specific technical codes (e.g. AL-01, B03) are in the citing sentence,
           checks if the cited element contains those codes.
        """
        citations = parse_citations(text)
        if not citations:
            return CitationReport(
                is_valid=True,
                total_citations=0,
                has_citations=False,
                citations_valid=True,
                claims_grounded=False,
                verification_status="no_citations",
            )

        # Resolve active revision if not supplied
        if active_revision_id is None:
            active_rev = self.postgres.get_active_revision(document_id)
            if not active_rev or not active_rev.get("id"):
                return CitationReport(
                    is_valid=False,
                    total_citations=len(citations),
                    invalid_count=len(citations),
                    results=[
                        CitationVerificationResult(
                            citation=c.raw_text,
                            element_id=c.element_id,
                            is_valid=False,
                            status="active_revision_not_found",
                            details=f"No active revision found for document {document_id}",
                        )
                        for c in citations
                    ],
                )
            active_revision_id = UUID(str(active_rev["id"]))

        # Batch lookup all cited elements from active revision
        element_ids = [c.element_id for c in citations]
        db_elements = self._fetch_elements_by_ids(element_ids, active_revision_id)
        db_lookup = {el["element_id"].upper(): el for el in db_elements}

        results: list[CitationVerificationResult] = []
        valid_count = 0
        invalid_count = 0

        for cit in citations:
            db_el = db_lookup.get(cit.element_id)

            # 1. Element not in active revision
            if not db_el:
                results.append(
                    CitationVerificationResult(
                        citation=cit.raw_text,
                        element_id=cit.element_id,
                        is_valid=False,
                        status="element_not_found",
                        details=f"Element {cit.element_id} does not exist in active revision {active_revision_id}",
                    )
                )
                invalid_count += 1
                continue

            actual_page = int(db_el["page_number"])

            # 2. Page number mismatch
            if cit.page_number is not None and cit.page_number != actual_page:
                results.append(
                    CitationVerificationResult(
                        citation=cit.raw_text,
                        element_id=cit.element_id,
                        is_valid=False,
                        status="page_mismatch",
                        details=f"Cited page {cit.page_number} does not match database page {actual_page}",
                        expected_page=actual_page,
                        actual_page=cit.page_number,
                    )
                )
                invalid_count += 1
                continue

            # 3. Successful verification
            results.append(
                CitationVerificationResult(
                    citation=cit.raw_text,
                    element_id=cit.element_id,
                    is_valid=True,
                    status="valid",
                    details=f"Verified in active revision on page {actual_page}",
                    expected_page=actual_page,
                    actual_page=actual_page,
                )
            )
            valid_count += 1

        # 4. Check claim support for technical codes mentioned in citing sentences
        unsupported = self._check_claim_support(text, citations, db_lookup)
        citations_valid = invalid_count == 0
        claims_grounded = citations_valid and len(unsupported) == 0
        if not citations_valid:
            status = "invalid_citations"
        elif unsupported:
            status = "ungrounded_claims"
        else:
            status = "citations_verified"

        return CitationReport(
            is_valid=claims_grounded,
            total_citations=len(citations),
            valid_count=valid_count,
            invalid_count=invalid_count,
            has_citations=True,
            citations_valid=citations_valid,
            claims_grounded=claims_grounded,
            verification_status=status,
            results=results,
            unsupported_claims=unsupported,
        )

    def _fetch_elements_by_ids(
        self,
        element_ids: list[str],
        active_revision_id: UUID,
    ) -> list[dict[str, Any]]:
        """Fetch elements from PostgreSQL by element_ids within active revision."""
        from sqlalchemy import text

        stmt = text(
            """
            SELECT element_id, page_number, content_text, structured_data
            FROM elements
            WHERE revision_id = :active_rev_id
              AND UPPER(element_id) = ANY(:element_ids)
            """
        )
        upper_ids = [eid.upper() for eid in element_ids]
        with self.postgres.engine.connect() as conn:
            rows = (
                conn.execute(
                    stmt,
                    {"active_rev_id": active_revision_id, "element_ids": upper_ids},
                )
                .mappings()
                .all()
            )
            return [dict(r) for r in rows]

    def _check_claim_support(
        self,
        text: str,
        citations: list[ParsedCitation],
        db_lookup: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Check whether technical codes mentioned near citations are present in the cited element."""
        unsupported: list[dict[str, Any]] = []

        # Split text into independent lines/bullets and sentences so neighboring bullets
        # are never merged into a single claim-support check.
        sentences = [part.strip() for part in re.split(r"\n+|(?<=[.!?])\s+", text) if part.strip()]
        for s in sentences:
            # Find citations within this sentence first
            s_cits = parse_citations(s)
            if not s_cits:
                continue

            # Strip citation tags before extracting technical identifiers claimed in prose,
            # preventing citation metadata like document code 'SAN-MAN-001' from being treated as equipment codes.
            prose_without_citations = re.sub(r"\[.*?\]", " ", s)
            s_codes = extract_technical_identifiers(prose_without_citations)
            if not s_codes:
                continue

            for cit in s_cits:
                db_el = db_lookup.get(cit.element_id)
                if not db_el:
                    continue

                content = (db_el.get("content_text") or "").upper()
                structured = str(db_el.get("structured_data") or "").upper()
                combined_element_text = f"{content} {structured}"

                for code in s_codes:
                    # Ignore the element_id or document_id if matched
                    if code == cit.element_id or (cit.document_id and code == cit.document_id):
                        continue
                    if code not in combined_element_text:
                        unsupported.append(
                            {
                                "sentence": s.strip(),
                                "code": code,
                                "citation": cit.raw_text,
                                "element_id": cit.element_id,
                                "reason": f"Code '{code}' claimed in sentence is absent from cited element {cit.element_id}",
                            }
                        )

        return unsupported
