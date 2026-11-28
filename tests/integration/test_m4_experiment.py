"""Integration tests for M4 - triplet generation from real corpus and MLflow logging."""

from __future__ import annotations

import os
import uuid
from typing import Any

import pytest

from maintidoc.experiment.ablation import AblationRunner, MLflowExperimentLogger
from maintidoc.experiment.triplet_generator import (
    SAN_MAN_001_SPLITS,
    TripletGenerator,
    _page_to_split,
)

pytestmark = pytest.mark.integration


def _fetch_san_elements(pg_engine: Any) -> list[dict[str, Any]]:
    """Fetch active SAN-MAN-001 elements with at least 20 chars from PostgreSQL."""
    from sqlalchemy import text as sa_text

    with pg_engine.connect() as conn:
        rev_row = conn.execute(
            sa_text(
                """
                SELECT dr.id
                FROM document_revisions dr
                JOIN documents d ON d.active_revision_id = dr.id
                WHERE d.document_id = 'SAN-MAN-001'
                """
            )
        ).first()
        assert rev_row is not None, "SAN-MAN-001 must have an active revision"
        active_rev_id = rev_row[0]

        rows = (
            conn.execute(
                sa_text(
                    """
                    SELECT element_id, element_type, page_number, content_text
                    FROM elements
                    WHERE revision_id = :rev_id
                      AND content_text IS NOT NULL
                      AND LENGTH(content_text) >= 20
                    ORDER BY page_number, element_id
                    """
                ),
                {"rev_id": active_rev_id},
            )
            .mappings()
            .all()
        )
    return [dict(r) for r in rows]


class TestM4TripletFromCorpus:
    """Generate triplets from the actual SAN-MAN-001 corpus in PostgreSQL."""

    def test_generate_triplets_from_real_elements(self, settings, pg_engine):
        """Fetch real elements from PostgreSQL and generate section-partitioned triplets."""
        elements = _fetch_san_elements(pg_engine)
        assert len(elements) >= 50, f"Expected at least 50 elements, got {len(elements)}"

        # Generate triplets
        gen = TripletGenerator(seed=42, split_definitions=SAN_MAN_001_SPLITS)
        dataset = gen.generate(elements, triplets_per_element=3)

        # Verify non-trivial output
        assert dataset.total > 0
        assert len(dataset.train) > 0
        assert len(dataset.test) > 0

        # Verify no cross-split leakage
        id_to_page = {e["element_id"]: e["page_number"] for e in elements}
        for split_name, triplets in [
            ("train", dataset.train),
            ("val", dataset.val),
            ("test", dataset.test),
        ]:
            for t in triplets:
                pos_split = _page_to_split(id_to_page.get(t.positive_element_id, 1))
                neg_split = _page_to_split(id_to_page.get(t.negative_element_id, 1))
                assert pos_split == split_name
                assert neg_split == split_name

    def test_full_m4_pipeline_dev_profile(self, settings, pg_engine, tmp_path):
        """Execute the complete M4 pipeline: triplets -> fine-tuning -> ablation."""
        elements = _fetch_san_elements(pg_engine)

        # Generate triplets
        dataset = TripletGenerator(seed=42, split_definitions=SAN_MAN_001_SPLITS).generate(
            elements, triplets_per_element=3
        )
        assert dataset.total > 0

        # Real-pipeline ablation (dev: no fine-tuned checkpoint -> condition skipped, reported)
        runner = AblationRunner(settings=settings, checkpoint_path=str(tmp_path / "none"))
        report = runner.run(dataset)
        assert {r.condition for r in report.results} == {"no_reranker", "pretrained_reranker"}
        assert "finetuned_reranker" in report.metadata["conditions_skipped"]
        for r in report.results:
            assert 0.0 <= r.mrr_at_10 <= 1.0
            assert r.num_queries == len(dataset.test)

    @pytest.mark.mlflow
    def test_mlflow_experiment_logging(self, settings, pg_engine, tmp_path):
        """Log a complete M4 experiment to MLflow and verify the run exists."""
        import mlflow

        elements = _fetch_san_elements(pg_engine)
        dataset = TripletGenerator(seed=42, split_definitions=SAN_MAN_001_SPLITS).generate(
            elements, triplets_per_element=2
        )
        report = AblationRunner(settings=settings, checkpoint_path=str(tmp_path / "none")).run(
            dataset
        )

        # Log to MLflow
        logger = MLflowExperimentLogger(settings=settings)
        exp_name = f"_test_m4_{uuid.uuid4().hex[:8]}"

        minio_url = f"http://{settings.minio_endpoint}"
        os.environ["AWS_ACCESS_KEY_ID"] = settings.minio_access_key
        os.environ["AWS_SECRET_ACCESS_KEY"] = settings.minio_secret_key
        os.environ["MLFLOW_S3_ENDPOINT_URL"] = minio_url
        os.environ["AWS_ENDPOINT_URL"] = minio_url
        os.environ["AWS_ENDPOINT_URL_S3"] = minio_url
        os.environ["AWS_DEFAULT_REGION"] = "us-east-1"

        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

        try:
            run_id = logger.log_experiment(
                dataset=dataset,
                fine_tuning_result=None,
                ablation_report=report,
                experiment_name=exp_name,
            )

            run = mlflow.get_run(run_id)
            assert run is not None
            assert run.data.params["dataset_total_triplets"] == str(dataset.total)
            assert "ablation_best_condition" in run.data.params
        finally:
            experiment = mlflow.get_experiment_by_name(exp_name)
            if experiment:
                mlflow.delete_experiment(experiment.experiment_id)
