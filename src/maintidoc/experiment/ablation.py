"""3-way retrieval ablation experiment: no reranker vs pretrained vs fine-tuned.

Evaluates retrieval quality on the held-out test split triplets, measuring
MRR@3, Hit@1, and Hit@3, and logs all results to MLflow.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from maintidoc.config import Settings, get_settings
from maintidoc.storage.postgres import extract_technical_identifiers

if TYPE_CHECKING:
    from maintidoc.domain.models import RetrievedElement
    from maintidoc.experiment.triplet_generator import Triplet, TripletDataset

logger = logging.getLogger(__name__)


@dataclass
class AblationCondition:
    """Configuration for a single ablation condition."""

    name: str
    description: str
    reranker_enabled: bool
    reranker_profile: str | None = None  # "pretrained", "finetuned", None


@dataclass
class AblationResult:
    """Evaluation metrics for a single ablation condition."""

    condition: str
    description: str
    mrr_at_3: float
    hit_at_1: float
    hit_at_3: float
    num_queries: int
    evaluation_duration_seconds: float
    # Extended metrics for target-profile evaluation
    recall_at_5: float = 0.0
    ndcg_at_5: float = 0.0
    mrr_at_10: float = 0.0
    per_query_details: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition": self.condition,
            "description": self.description,
            "mrr_at_3": self.mrr_at_3,
            "hit_at_1": self.hit_at_1,
            "hit_at_3": self.hit_at_3,
            "recall_at_5": self.recall_at_5,
            "ndcg_at_5": self.ndcg_at_5,
            "mrr_at_10": self.mrr_at_10,
            "num_queries": self.num_queries,
            "evaluation_duration_seconds": self.evaluation_duration_seconds,
        }


@dataclass
class AblationReport:
    """Complete report of the 3-way ablation experiment."""

    results: list[AblationResult] = field(default_factory=list)
    best_condition: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "results": [r.to_dict() for r in self.results],
            "best_condition": self.best_condition,
            "metadata": self.metadata,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


# The 3 standard ablation conditions
ABLATION_CONDITIONS: list[AblationCondition] = [
    AblationCondition(
        name="no_reranker",
        description="Baseline: RRF fusion only, no cross-encoder reranking",
        reranker_enabled=False,
        reranker_profile=None,
    ),
    AblationCondition(
        name="pretrained_reranker",
        description="Pretrained BGE-Reranker-v2-m3 (no domain fine-tuning)",
        reranker_enabled=True,
        reranker_profile="pretrained",
    ),
    AblationCondition(
        name="finetuned_reranker",
        description="BGE-Reranker-v2-m3 fine-tuned on SAN-MAN-001 domain triplets",
        reranker_enabled=True,
        reranker_profile="finetuned",
    ),
]


class DevAblationRunner:
    """CPU-only ablation evaluation using deterministic scoring.

    Simulates retrieval and reranking outcomes based on lexical overlap
    scoring to validate the full pipeline without requiring model inference.
    """

    profile_name: str = "dev"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def run(self, dataset: TripletDataset) -> AblationReport:
        """Execute the 3-way ablation on test-split triplets."""
        test_triplets = dataset.test
        if not test_triplets:
            return AblationReport(metadata={"error": "No test triplets available for evaluation."})

        results: list[AblationResult] = []

        for condition in ABLATION_CONDITIONS:
            start_time = time.monotonic()
            per_query: list[dict[str, Any]] = []

            hits_at_1 = 0
            hits_at_3 = 0
            rr_sum = 0.0

            for triplet in test_triplets:
                rank = self._simulate_retrieval(triplet, condition)
                is_hit_1 = rank == 1
                is_hit_3 = rank <= 3
                rr = 1.0 / rank if rank <= 3 else 0.0

                if is_hit_1:
                    hits_at_1 += 1
                if is_hit_3:
                    hits_at_3 += 1
                rr_sum += rr

                per_query.append(
                    {
                        "query": triplet.query[:80],
                        "positive_id": triplet.positive_element_id,
                        "rank": rank,
                        "hit_at_1": is_hit_1,
                        "hit_at_3": is_hit_3,
                        "rr": round(rr, 4),
                    }
                )

            n = len(test_triplets)
            duration = time.monotonic() - start_time

            results.append(
                AblationResult(
                    condition=condition.name,
                    description=condition.description,
                    mrr_at_3=round(rr_sum / n, 4) if n > 0 else 0.0,
                    hit_at_1=round(hits_at_1 / n, 4) if n > 0 else 0.0,
                    hit_at_3=round(hits_at_3 / n, 4) if n > 0 else 0.0,
                    num_queries=n,
                    evaluation_duration_seconds=round(duration, 4),
                    per_query_details=per_query,
                )
            )

        # Determine best condition by MRR@3
        best = max(results, key=lambda r: r.mrr_at_3)

        return AblationReport(
            results=results,
            best_condition=best.condition,
            metadata={
                "profile": "dev",
                "num_test_triplets": len(test_triplets),
                "conditions_evaluated": len(results),
            },
        )

    def _simulate_retrieval(self, triplet: Triplet, condition: AblationCondition) -> int:
        """Simulate the retrieval rank of the positive passage.

        Returns rank position (1 = first). Simulates quality improvements
        from reranking to demonstrate meaningful ablation differences.
        """
        query_tokens = set(re.findall(r"\w+", triplet.query.lower()))
        pos_tokens = set(re.findall(r"\w+", triplet.positive.lower()))
        neg_tokens = set(re.findall(r"\w+", triplet.negative.lower()))

        # Base overlap scores
        pos_overlap = len(query_tokens & pos_tokens) / max(len(query_tokens), 1)
        neg_overlap = len(query_tokens & neg_tokens) / max(len(query_tokens), 1)

        # Apply reranker simulation bonus
        if condition.reranker_enabled:
            # Pretrained: moderate improvement via length-normalized scoring
            pos_len_norm = len(triplet.positive) / max(
                len(triplet.positive) + len(triplet.negative), 1
            )
            if condition.reranker_profile == "finetuned":
                # Fine-tuned: additional domain code matching bonus
                query_codes = extract_technical_identifiers(triplet.query)
                pos_upper = triplet.positive.upper()
                pos_code_bonus = 0.15 if any(c in pos_upper for c in query_codes) else 0.0
                pos_overlap += 0.10 + pos_code_bonus + pos_len_norm * 0.05
            else:
                pos_overlap += 0.05 + pos_len_norm * 0.03

        if pos_overlap >= neg_overlap:
            return 1
        return 2


# ---------------------------------------------------------------------------
# Target-profile ablation runner (uses the real retrieval pipeline)
# ---------------------------------------------------------------------------


class TargetAblationRunner:
    """Three-way ablation using the actual RetrievalService pipeline.

    Runs queries drawn from the held-out test split through the production
    retrieval stack (Qdrant + PostgreSQL + RRF + cross-encoder reranking) for
    each of the three ablation conditions and computes Recall@5, nDCG@5,
    MRR@10 (plus legacy MRR@3, Hit@1, Hit@3 for backward compat).

    The finetuned condition requires the caller to pass ``checkpoint_path``
    pointing to a directory produced by TargetFineTuner.  If the path is
    absent or empty the condition falls back to the pretrained model and a
    warning is logged.
    """

    profile_name: str = "target"

    def __init__(
        self,
        settings: Settings | None = None,
        checkpoint_path: str = "models/reranker-finetuned",
        document_id: str = "SAN-MAN-001",
        access_groups: list[str] | None = None,
        limit_per_channel: int = 10,
        top_k_retrieve: int = 10,
    ) -> None:
        self.settings = settings or get_settings()
        self.checkpoint_path = checkpoint_path
        self.document_id = document_id
        # Grant full access for evaluation; can be overridden
        self.access_groups = access_groups or ["san_technician", "san_admin"]
        self.limit_per_channel = limit_per_channel
        self.top_k_retrieve = top_k_retrieve

    def run(self, dataset: TripletDataset) -> AblationReport:
        """Execute the 3-way ablation on the test split using the real retrieval pipeline."""
        from maintidoc.ingestion.embedder import get_embedding_service
        from maintidoc.retrieval.reranker import (
            FineTunedRerankerService,
            NoOpRerankerService,
            RerankerService,
            SentenceTransformerRerankerService,
        )
        from maintidoc.retrieval.service import RetrievalService
        from maintidoc.storage.postgres import PostgresStorageAdapter
        from maintidoc.storage.qdrant import QdrantStorageAdapter

        test_triplets = dataset.test
        if not test_triplets:
            return AblationReport(metadata={"error": "No test triplets available."})

        pg = PostgresStorageAdapter(self.settings)
        qdrant = QdrantStorageAdapter(self.settings)
        embedder = get_embedding_service(
            prefer_dev=(self.settings.maintidoc_profile.value == "dev")
        )

        # Build reranker for each condition:
        # 1. no_reranker: NoOpRerankerService (pure RRF fusion baseline, preserving retrieval order)
        # 2. pretrained_reranker: SentenceTransformerRerankerService (base pretrained model)
        # 3. finetuned_reranker: FineTunedRerankerService in strict mode (raises if checkpoint missing)
        rerankers: dict[str, RerankerService] = {
            "no_reranker": NoOpRerankerService(),
            "pretrained_reranker": SentenceTransformerRerankerService(),
            "finetuned_reranker": FineTunedRerankerService(
                checkpoint_path=self.checkpoint_path,
                strict=True,
            ),
        }

        results: list[AblationResult] = []

        for condition in ABLATION_CONDITIONS:
            reranker = rerankers[condition.name]
            # For no_reranker condition, we still need a reranker object for the service;
            # FastDevRerankerService is a lightweight lexical scorer (no model download).
            svc = RetrievalService(
                settings=self.settings,
                postgres=pg,
                qdrant=qdrant,
                embedder=embedder,
                reranker=reranker,
            )

            start_time = time.monotonic()
            rr_sum_3 = 0.0
            rr_sum_10 = 0.0
            hits_at_1 = 0
            hits_at_3 = 0
            recall_hits_5 = 0
            dcg_at_5_sum = 0.0
            per_query: list[dict[str, Any]] = []

            for triplet in test_triplets:
                retrieved: list[RetrievedElement]
                try:
                    retrieved = svc.search_hybrid(
                        query=triplet.query,
                        document_id=self.document_id,
                        access_groups=self.access_groups,
                        limit_per_channel=self.limit_per_channel,
                        top_k_rerank=self.top_k_retrieve,
                    )
                except Exception as exc:
                    logger.warning("TargetAblationRunner: query failed: %s", exc)
                    retrieved = []

                retrieved_ids = [str(el.element_id) for el in retrieved]
                pos_id = triplet.positive_element_id

                # Find rank of positive (1-based; 0 if not found)
                rank = next(
                    (i + 1 for i, eid in enumerate(retrieved_ids) if eid == pos_id),
                    0,
                )

                is_hit_1 = rank == 1
                is_hit_3 = 0 < rank <= 3
                is_hit_5 = 0 < rank <= 5

                rr3 = (1.0 / rank) if 0 < rank <= 3 else 0.0
                rr10 = (1.0 / rank) if 0 < rank <= 10 else 0.0

                # DCG contribution at position rank (up to cut-off 5)
                dcg5 = (1.0 / math.log2(rank + 1)) if 0 < rank <= 5 else 0.0

                if is_hit_1:
                    hits_at_1 += 1
                if is_hit_3:
                    hits_at_3 += 1
                if is_hit_5:
                    recall_hits_5 += 1
                rr_sum_3 += rr3
                rr_sum_10 += rr10
                dcg_at_5_sum += dcg5

                per_query.append(
                    {
                        "query": triplet.query[:80],
                        "positive_id": pos_id,
                        "rank": rank,
                        "hit_at_1": is_hit_1,
                        "hit_at_3": is_hit_3,
                        "hit_at_5": is_hit_5,
                        "rr3": round(rr3, 4),
                        "rr10": round(rr10, 4),
                        "dcg5": round(dcg5, 4),
                    }
                )

            n = len(test_triplets)
            duration = time.monotonic() - start_time

            # nDCG@5: ideal DCG for a single positive = 1.0 (perfect rank = 1)
            # So IDCG@5 = 1 for each query and nDCG = DCG.
            ndcg5 = round(dcg_at_5_sum / n, 4) if n > 0 else 0.0

            results.append(
                AblationResult(
                    condition=condition.name,
                    description=condition.description,
                    mrr_at_3=round(rr_sum_3 / n, 4) if n > 0 else 0.0,
                    hit_at_1=round(hits_at_1 / n, 4) if n > 0 else 0.0,
                    hit_at_3=round(hits_at_3 / n, 4) if n > 0 else 0.0,
                    recall_at_5=round(recall_hits_5 / n, 4) if n > 0 else 0.0,
                    ndcg_at_5=ndcg5,
                    mrr_at_10=round(rr_sum_10 / n, 4) if n > 0 else 0.0,
                    num_queries=n,
                    evaluation_duration_seconds=round(duration, 2),
                    per_query_details=per_query,
                )
            )

        best = max(results, key=lambda r: r.mrr_at_10)

        return AblationReport(
            results=results,
            best_condition=best.condition,
            metadata={
                "profile": "target",
                "num_test_triplets": len(test_triplets),
                "conditions_evaluated": len(results),
                "checkpoint_path": self.checkpoint_path,
                "document_id": self.document_id,
            },
        )


class MLflowExperimentLogger:
    """Logs triplet generation, fine-tuning, and ablation results to MLflow."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def log_experiment(
        self,
        dataset: TripletDataset,
        fine_tuning_result: dict[str, Any] | None,
        ablation_report: AblationReport,
        experiment_name: str = "maintidoc-m4-reranker-ablation",
    ) -> str:
        """Log a complete M4 experiment run to MLflow.

        Returns the MLflow run ID.
        """
        import mlflow

        # Set S3 endpoint for artifact storage
        s3_url = f"http://{self.settings.minio_endpoint}"
        os.environ.setdefault("AWS_ACCESS_KEY_ID", self.settings.minio_access_key)
        os.environ.setdefault("AWS_SECRET_ACCESS_KEY", self.settings.minio_secret_key)
        os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL", s3_url)
        os.environ.setdefault("AWS_ENDPOINT_URL", s3_url)
        os.environ.setdefault("AWS_ENDPOINT_URL_S3", s3_url)
        os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")

        previous_uri = mlflow.get_tracking_uri()
        mlflow.set_tracking_uri(self.settings.mlflow_tracking_uri)

        try:
            # Create or get experiment
            experiment = mlflow.get_experiment_by_name(experiment_name)
            if experiment is None:
                experiment_id = mlflow.create_experiment(experiment_name)
            else:
                experiment_id = experiment.experiment_id

            with mlflow.start_run(
                experiment_id=experiment_id,
                run_name="m4-reranker-ablation",
            ) as run:
                run_id = str(run.info.run_id)

                # 1. Log dataset parameters
                partitioning = dataset.metadata.get("partitioning", {})
                mlflow.log_params(
                    {
                        "dataset_total_triplets": dataset.total,
                        "dataset_train_count": len(dataset.train),
                        "dataset_val_count": len(dataset.val),
                        "dataset_test_count": len(dataset.test),
                        "partitioning_method": "section_based",
                        "train_pages": str(sorted(partitioning.get("train_pages", []))),
                        "val_pages": str(sorted(partitioning.get("val_pages", []))),
                        "test_pages": str(sorted(partitioning.get("test_pages", []))),
                    }
                )

            # 2. Log fine-tuning metrics if available
            if fine_tuning_result:
                mlflow.log_params(
                    {
                        "ft_model": fine_tuning_result.get("model_name", "unknown"),
                        "ft_epochs": fine_tuning_result.get("epochs", 0),
                        "ft_learning_rate": fine_tuning_result.get("learning_rate", 0),
                        "ft_profile": fine_tuning_result.get("profile", "unknown"),
                    }
                )
                mlflow.log_metrics(
                    {
                        "ft_best_val_loss": fine_tuning_result.get("best_val_loss", 0),
                        "ft_final_train_loss": fine_tuning_result.get("final_train_loss", 0),
                        "ft_duration_seconds": fine_tuning_result.get(
                            "training_duration_seconds", 0
                        ),
                    }
                )

                # Log per-epoch metrics (keys vary by profile: dev has train_loss/val_loss,
                # target has val_score from CERerankingEvaluator callback)
                for m in fine_tuning_result.get("metrics_history", []):
                    epoch = int(m.get("epoch", 0))
                    step_metrics: dict[str, float] = {}
                    for key in (
                        "train_loss",
                        "val_loss",
                        "accuracy",
                        "val_score",
                        "best_val_score_so_far",
                    ):
                        if key in m:
                            step_metrics[f"ft_{key}"] = float(m[key])
                    if step_metrics:
                        mlflow.log_metrics(step_metrics, step=epoch)

            # 3. Log ablation results (all metrics including extended ones)
            for result in ablation_report.results:
                prefix = f"ablation_{result.condition}"
                mlflow.log_metrics(
                    {
                        f"{prefix}_mrr_at_3": result.mrr_at_3,
                        f"{prefix}_hit_at_1": result.hit_at_1,
                        f"{prefix}_hit_at_3": result.hit_at_3,
                        f"{prefix}_recall_at_5": result.recall_at_5,
                        f"{prefix}_ndcg_at_5": result.ndcg_at_5,
                        f"{prefix}_mrr_at_10": result.mrr_at_10,
                        f"{prefix}_num_queries": result.num_queries,
                    }
                )

            mlflow.log_param("ablation_best_condition", ablation_report.best_condition)

            # 4. Log dataset and report as artifacts
            with tempfile.TemporaryDirectory() as tmpdir:
                dataset_path = f"{tmpdir}/triplet_dataset.json"
                with open(dataset_path, "w", encoding="utf-8") as f:
                    f.write(dataset.to_json())
                mlflow.log_artifact(dataset_path, artifact_path="m4_data")

                report_path = f"{tmpdir}/ablation_report.json"
                with open(report_path, "w", encoding="utf-8") as f:
                    f.write(ablation_report.to_json())
                mlflow.log_artifact(report_path, artifact_path="m4_data")

            return run_id
        finally:
            if previous_uri:
                mlflow.set_tracking_uri(previous_uri)


def get_ablation_runner(
    settings: Settings | None = None,
    checkpoint_path: str = "models/reranker-finetuned",
) -> DevAblationRunner | TargetAblationRunner:
    """Factory creating the ablation runner based on profile.

    Dev profile: returns DevAblationRunner (lexical simulation, no model required).
    Target profile: returns TargetAblationRunner (real retrieval pipeline with Recall@5,
    nDCG@5, MRR@10 on the actual held-out test set).
    """
    from maintidoc.config import Profile

    cfg = settings or get_settings()
    if cfg.maintidoc_profile == Profile.DEV:
        return DevAblationRunner(settings=cfg)
    return TargetAblationRunner(settings=cfg, checkpoint_path=checkpoint_path)
