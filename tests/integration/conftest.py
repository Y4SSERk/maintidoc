"""Integration-test isolation: run against a DEV-profile active revision, then restore state.

Integration tests force the DEV profile (tests/conftest.py), whose query embedder refuses
revisions ingested with the TARGET profile. This session fixture makes sure the DEV revision of
SAN-MAN-001 is active before any test runs (ingesting it if needed), and re-activates whatever
revision was active before the session, so a developer's TARGET setup is left untouched.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

import pytest
from sqlalchemy import text

if TYPE_CHECKING:
    from collections.abc import Iterator

    from maintidoc.config import Settings

PDF = Path("docs/source/Manuel_Maintenance_SAN_Projet_Integrateur.pdf")
DOC_ID = "SAN-MAN-001"
DEV_REVISION = "1.1"


@pytest.fixture(scope="session", autouse=True)
def dev_revision_active(settings: Settings) -> Iterator[None]:
    from maintidoc.ingestion.pipeline import DocumentIngestionPipeline
    from maintidoc.storage.postgres import PostgresStorageAdapter

    pg = PostgresStorageAdapter(settings)
    before = pg.get_active_revision(DOC_ID)

    with pg.engine.connect() as conn:
        dev_rev = (
            conn.execute(
                text(
                    "SELECT id, validation_report FROM document_revisions "
                    "WHERE document_id = :d AND revision = :r "
                    "AND status IN ('active', 'superseded') "
                    "AND COALESCE(validation_report->>'embedding_profile', 'dev') = 'dev'"
                ),
                {"d": DOC_ID, "r": DEV_REVISION},
            )
            .mappings()
            .first()
        )
    if dev_rev is not None:
        pg.activate_revision(DOC_ID, UUID(str(dev_rev["id"])), dev_rev["validation_report"] or {})
    else:
        DocumentIngestionPipeline(settings=settings).ingest(
            PDF,
            document_id=DOC_ID,
            revision=DEV_REVISION,
            title="Manuel de Maintenance SAN-LAB 2000",
            equipment_family="SAN-LAB-2000",
        )

    yield

    if before is not None:
        current = pg.get_active_revision(DOC_ID)
        if current is None or current["id"] != before["id"]:
            pg.activate_revision(DOC_ID, UUID(str(before["id"])), before["validation_report"] or {})
