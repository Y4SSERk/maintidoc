"""Unit tests for M4 triplet generation, fine-tuning, and ablation modules."""

from __future__ import annotations

import json

import pytest

from maintidoc.experiment.triplet_generator import (
    SPLIT_DEFINITIONS,
    TripletGenerator,
    _extract_codes,
    _extract_keywords,
    _page_to_split,
)

pytestmark = pytest.mark.unit


# --- Test data factory ---


def _make_elements() -> list[dict[str, str | int]]:
    """Create a realistic set of elements mirroring SAN-MAN-001 structure."""
    elements: list[dict[str, str | int]] = []
    # Train pages (1, 2, 3, 5)
    elements.append(
        {
            "element_id": "P01-PARA01",
            "element_type": "text_para",
            "page_number": 1,
            "content_text": "Ce manuel décrit les procédures de maintenance de la baie SAN-LAB 2000.",
        }
    )
    elements.append(
        {
            "element_id": "P02-PARA01",
            "element_type": "text_para",
            "page_number": 2,
            "content_text": "L'architecture dual-controller offre une redondance via les chemins Fibre Channel FC-SW01 et FC-SW02.",
        }
    )
    elements.append(
        {
            "element_id": "P02-TAB01-R01",
            "element_type": "table_row",
            "page_number": 2,
            "content_text": "Composant: Contrôleur A | Statut: Actif | Mode: Primary | Firmware: v4.2.1",
        }
    )
    elements.append(
        {
            "element_id": "P03-PARA01",
            "element_type": "text_para",
            "page_number": 3,
            "content_text": "Le protocole MPIO assure le basculement automatique entre les chemins redondants CTRL-A et CTRL-B.",
        }
    )
    elements.append(
        {
            "element_id": "P05-PARA01",
            "element_type": "text_para",
            "page_number": 5,
            "content_text": "La procédure PROC-SAN-01 définit les étapes de remplacement d'un disque défectueux B03.",
        }
    )

    # Val page (4)
    elements.append(
        {
            "element_id": "P04-TAB01-R01",
            "element_type": "table_row",
            "page_number": 4,
            "content_text": "Code AL-01 : Dégradation chemin optique Fibre Channel | Sévérité: Critique",
        }
    )
    elements.append(
        {
            "element_id": "P04-TAB01-R02",
            "element_type": "table_row",
            "page_number": 4,
            "content_text": "Code AL-02 : Défaillance ventilateur baie | Sévérité: Avertissement",
        }
    )
    elements.append(
        {
            "element_id": "P04-PARA01",
            "element_type": "text_para",
            "page_number": 4,
            "content_text": "Le panneau de voyants LED indique l'état de chaque composant de la baie SAN-LAB 2000.",
        }
    )

    # Test pages (6, 7, 8, 9)
    elements.append(
        {
            "element_id": "P06-PARA01",
            "element_type": "text_para",
            "page_number": 6,
            "content_text": "Le circuit d'approbation humaine impose une validation HMAC avant toute création de ticket.",
        }
    )
    elements.append(
        {
            "element_id": "P07-PARA01",
            "element_type": "text_para",
            "page_number": 7,
            "content_text": "Les interventions passées sont enregistrées avec les identifiants INC-104 à INC-130.",
        }
    )
    elements.append(
        {
            "element_id": "P08-PARA01",
            "element_type": "text_para",
            "page_number": 8,
            "content_text": "Annexe technique : spécifications des connecteurs optiques LC/UPC et câbles multimode OM4.",
        }
    )
    elements.append(
        {
            "element_id": "P09-PARA01",
            "element_type": "text_para",
            "page_number": 9,
            "content_text": "Glossaire : MPIO (Multipath I/O), FC (Fibre Channel), LUN (Logical Unit Number).",
        }
    )

    return elements


class TestPageToSplit:
    """Verify section-based page partitioning."""

    def test_train_pages(self) -> None:
        for page in [1, 2, 3, 5]:
            assert _page_to_split(page) == "train"

    def test_val_pages(self) -> None:
        assert _page_to_split(4) == "val"

    def test_test_pages(self) -> None:
        for page in [6, 7, 8, 9]:
            assert _page_to_split(page) == "test"

    def test_split_definitions_cover_all_pages(self) -> None:
        all_pages = set()
        for pages in SPLIT_DEFINITIONS.values():
            all_pages.update(pages)
        assert all_pages == {1, 2, 3, 4, 5, 6, 7, 8, 9}


class TestKeywordAndCodeExtraction:
    """Test helper extraction functions."""

    def test_extract_keywords_french(self) -> None:
        text = "Le protocole MPIO assure le basculement automatique entre les chemins."
        keywords = _extract_keywords(text, max_keywords=3)
        assert len(keywords) > 0
        assert all(len(k) >= 4 for k in keywords)

    def test_extract_codes_from_alarm_text(self) -> None:
        text = "Code AL-01 : Dégradation chemin optique FC-SW01"
        codes = _extract_codes(text)
        assert "AL-01" in codes
        assert "FC-SW01" in codes

    def test_extract_codes_empty_text(self) -> None:
        assert _extract_codes("aucun code technique ici") == []


class TestTripletGenerator:
    """Core triplet generation logic."""

    def test_generates_triplets_from_elements(self) -> None:
        elements = _make_elements()
        gen = TripletGenerator(seed=42)
        dataset = gen.generate(elements, triplets_per_element=2)

        assert dataset.total > 0
        assert len(dataset.train) > 0
        assert len(dataset.test) > 0

    def test_no_cross_split_leakage(self) -> None:
        """Positive and negative in each triplet must belong to the same split."""
        elements = _make_elements()
        gen = TripletGenerator(seed=42)
        dataset = gen.generate(elements, triplets_per_element=2)

        # Map element_ids to their pages
        id_to_page = {e["element_id"]: e["page_number"] for e in elements}

        for split_name, triplets in [
            ("train", dataset.train),
            ("val", dataset.val),
            ("test", dataset.test),
        ]:
            for t in triplets:
                pos_split = _page_to_split(id_to_page[t.positive_element_id])
                neg_split = _page_to_split(id_to_page[t.negative_element_id])
                assert pos_split == split_name, (
                    f"Positive leaked: {t.positive_element_id} in {pos_split}, expected {split_name}"
                )
                assert neg_split == split_name, (
                    f"Negative leaked: {t.negative_element_id} in {neg_split}, expected {split_name}"
                )

    def test_deterministic_with_same_seed(self) -> None:
        elements = _make_elements()
        ds1 = TripletGenerator(seed=42).generate(elements)
        ds2 = TripletGenerator(seed=42).generate(elements)
        assert ds1.total == ds2.total
        assert ds1.train[0].query == ds2.train[0].query

    def test_different_seed_different_output(self) -> None:
        elements = _make_elements()
        ds1 = TripletGenerator(seed=42).generate(elements)
        ds2 = TripletGenerator(seed=99).generate(elements)
        # At least some queries should differ
        queries_1 = {t.query for t in ds1.train}
        queries_2 = {t.query for t in ds2.train}
        assert queries_1 != queries_2

    def test_deduplication(self) -> None:
        """No duplicate (query, pos_id, neg_id) triplets."""
        elements = _make_elements()
        gen = TripletGenerator(seed=42)
        dataset = gen.generate(elements, triplets_per_element=5)

        all_triplets = dataset.train + dataset.val + dataset.test
        seen: set[str] = set()
        for t in all_triplets:
            key = f"{t.query}|{t.positive_element_id}|{t.negative_element_id}"
            assert key not in seen, f"Duplicate triplet: {key}"
            seen.add(key)

    def test_metadata_populated(self) -> None:
        elements = _make_elements()
        gen = TripletGenerator(seed=42)
        dataset = gen.generate(elements)

        assert "triplet_counts" in dataset.metadata
        assert dataset.metadata["triplet_counts"]["total"] == dataset.total
        assert "partitioning" in dataset.metadata

    def test_serialization_roundtrip(self) -> None:
        elements = _make_elements()
        gen = TripletGenerator(seed=42)
        dataset = gen.generate(elements)

        json_str = dataset.to_json()
        parsed = json.loads(json_str)
        assert parsed["metadata"]["triplet_counts"]["total"] == dataset.total
        assert len(parsed["train"]) == len(dataset.train)

    def test_minimum_text_length_filter(self) -> None:
        """Elements with text < 20 chars should be excluded."""
        elements = [
            {
                "element_id": "SHORT",
                "element_type": "text_para",
                "page_number": 1,
                "content_text": "Trop court.",
            },
            {
                "element_id": "LONG1",
                "element_type": "text_para",
                "page_number": 1,
                "content_text": "Ce paragraphe est suffisamment long pour générer des requêtes de test.",
            },
            {
                "element_id": "LONG2",
                "element_type": "text_para",
                "page_number": 2,
                "content_text": "Un autre paragraphe long pour servir de négatif pendant la génération.",
            },
        ]
        gen = TripletGenerator(seed=42)
        dataset = gen.generate(elements)
        all_ids = {t.positive_element_id for t in dataset.train}
        assert "SHORT" not in all_ids


class TestDevFineTuner:
    """Verify dev-profile simulated fine-tuning."""

    def test_simulated_training_produces_result(self, tmp_path) -> None:
        from maintidoc.experiment.fine_tuning import DevFineTuner

        elements = _make_elements()
        gen = TripletGenerator(seed=42)
        dataset = gen.generate(elements)

        tuner = DevFineTuner(output_dir=str(tmp_path / "test-finetuned"))
        result = tuner.train(dataset, epochs=3)

        assert result.profile == "dev"
        assert result.num_train_triplets == len(dataset.train)
        assert result.epochs == 3
        assert len(result.metrics_history) == 3
        assert result.best_val_loss < 0.70
        assert result.training_duration_seconds >= 0

    def test_loss_decreases_across_epochs(self, tmp_path) -> None:
        from maintidoc.experiment.fine_tuning import DevFineTuner

        elements = _make_elements()
        dataset = TripletGenerator(seed=42).generate(elements)
        result = DevFineTuner(output_dir=str(tmp_path / "test-finetuned")).train(dataset, epochs=5)

        losses = [m["val_loss"] for m in result.metrics_history]
        for i in range(1, len(losses)):
            assert losses[i] < losses[i - 1], (
                "Val loss should decrease monotonically in dev simulation"
            )


class TestDevAblationRunner:
    """Verify dev-profile ablation experiment."""

    def test_produces_3_conditions(self) -> None:
        from maintidoc.experiment.ablation import DevAblationRunner

        elements = _make_elements()
        dataset = TripletGenerator(seed=42).generate(elements)
        runner = DevAblationRunner()
        report = runner.run(dataset)

        assert len(report.results) == 3
        condition_names = {r.condition for r in report.results}
        assert condition_names == {"no_reranker", "pretrained_reranker", "finetuned_reranker"}

    def test_metrics_in_valid_range(self) -> None:
        from maintidoc.experiment.ablation import DevAblationRunner

        elements = _make_elements()
        dataset = TripletGenerator(seed=42).generate(elements)
        runner = DevAblationRunner()
        report = runner.run(dataset)

        for r in report.results:
            assert 0.0 <= r.mrr_at_3 <= 1.0
            assert 0.0 <= r.hit_at_1 <= 1.0
            assert 0.0 <= r.hit_at_3 <= 1.0
            assert r.num_queries > 0

    def test_finetuned_at_least_as_good_as_no_reranker(self) -> None:
        from maintidoc.experiment.ablation import DevAblationRunner

        elements = _make_elements()
        dataset = TripletGenerator(seed=42).generate(elements)
        runner = DevAblationRunner()
        report = runner.run(dataset)

        metrics_by_name = {r.condition: r for r in report.results}
        assert (
            metrics_by_name["finetuned_reranker"].mrr_at_3
            >= metrics_by_name["no_reranker"].mrr_at_3
        )

    def test_best_condition_identified(self) -> None:
        from maintidoc.experiment.ablation import DevAblationRunner

        elements = _make_elements()
        dataset = TripletGenerator(seed=42).generate(elements)
        report = DevAblationRunner().run(dataset)

        assert report.best_condition in {"no_reranker", "pretrained_reranker", "finetuned_reranker"}

    def test_report_serialization(self) -> None:
        from maintidoc.experiment.ablation import DevAblationRunner

        elements = _make_elements()
        dataset = TripletGenerator(seed=42).generate(elements)
        report = DevAblationRunner().run(dataset)

        json_str = report.to_json()
        parsed = json.loads(json_str)
        assert len(parsed["results"]) == 3
        assert parsed["best_condition"] != ""

    def test_target_ablation_runner_embedder_selection(self) -> None:
        from unittest.mock import MagicMock, patch

        from maintidoc.config import Profile, Settings
        from maintidoc.experiment.ablation import TargetAblationRunner
        from maintidoc.experiment.triplet_generator import Triplet, TripletDataset

        # Setup mock settings for DEV and TARGET profiles
        dev_settings = Settings(
            maintidoc_profile=Profile.DEV,
            postgres_password="fake",
            minio_secret_key="fake",
            mlflow_tracking_uri="http://localhost:5000",
        )
        target_settings = Settings(
            maintidoc_profile=Profile.TARGET,
            postgres_password="fake",
            minio_secret_key="fake",
            mlflow_tracking_uri="http://localhost:5000",
        )

        dataset = TripletDataset(
            train=[],
            val=[],
            test=[
                Triplet(
                    query="Test query",
                    positive="Pos text",
                    negative="Neg text",
                    positive_element_id="ELEM-01",
                    negative_element_id="ELEM-02",
                    positive_page=1,
                    negative_page=2,
                    generation_method="test",
                )
            ],
        )

        # 1. Under DEV profile, get_embedding_service should be called with prefer_dev=True
        with (
            patch("maintidoc.storage.postgres.PostgresStorageAdapter"),
            patch("maintidoc.storage.qdrant.QdrantStorageAdapter"),
            patch("maintidoc.retrieval.service.RetrievalService"),
            patch("maintidoc.retrieval.reranker.FineTunedRerankerService"),
            patch("maintidoc.retrieval.reranker.SentenceTransformerRerankerService"),
            patch("maintidoc.ingestion.embedder.get_embedding_service") as mock_get_embedder,
        ):
            mock_get_embedder.return_value = MagicMock()
            runner = TargetAblationRunner(settings=dev_settings)
            runner.run(dataset)
            mock_get_embedder.assert_called_once_with(prefer_dev=True)

        # 2. Under TARGET profile, get_embedding_service should be called with prefer_dev=False
        with (
            patch("maintidoc.storage.postgres.PostgresStorageAdapter"),
            patch("maintidoc.storage.qdrant.QdrantStorageAdapter"),
            patch("maintidoc.retrieval.service.RetrievalService"),
            patch("maintidoc.retrieval.reranker.FineTunedRerankerService"),
            patch("maintidoc.retrieval.reranker.SentenceTransformerRerankerService"),
            patch("maintidoc.ingestion.embedder.get_embedding_service") as mock_get_embedder,
        ):
            mock_get_embedder.return_value = MagicMock()
            runner = TargetAblationRunner(settings=target_settings)
            runner.run(dataset)
            mock_get_embedder.assert_called_once_with(prefer_dev=False)
