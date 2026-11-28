"""Cross-encoder fine-tuning pipeline on domain-specific triplets.

Supports both dev-profile (CPU-only simulated training) and target-profile
(actual SentenceTransformers CrossEncoder training).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from maintidoc.config import Profile, Settings, get_settings

if TYPE_CHECKING:
    from torch.utils.data import Dataset

    from maintidoc.experiment.triplet_generator import TripletDataset

logger = logging.getLogger(__name__)


@dataclass
class FineTuningResult:
    """Result of a cross-encoder fine-tuning run."""

    model_name: str
    profile: str
    num_train_triplets: int
    num_val_triplets: int
    epochs: int
    learning_rate: float
    best_val_loss: float
    final_train_loss: float
    training_duration_seconds: float
    output_path: str | None = None
    metrics_history: list[dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "profile": self.profile,
            "num_train_triplets": self.num_train_triplets,
            "num_val_triplets": self.num_val_triplets,
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "best_val_loss": self.best_val_loss,
            "final_train_loss": self.final_train_loss,
            "training_duration_seconds": self.training_duration_seconds,
            "output_path": self.output_path,
            "metrics_history": self.metrics_history,
        }


class DevFineTuner:
    """CPU-only simulated fine-tuning for local development and testing.

    Does not perform actual gradient updates. Simulates a training loop
    with deterministic decreasing loss values to validate the full pipeline
    (triplet loading, epoch iteration, metric logging, model saving).
    """

    profile_name: str = "dev"

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        output_dir: str = "models/reranker-finetuned",
    ) -> None:
        self.model_name = model_name
        self.output_dir = output_dir

    def train(
        self,
        dataset: TripletDataset,
        epochs: int = 3,
        learning_rate: float = 2e-5,
        batch_size: int = 16,
    ) -> FineTuningResult:
        """Simulate a fine-tuning run with deterministic metrics."""
        start_time = time.monotonic()

        n_train = len(dataset.train)
        n_val = len(dataset.val)

        # Simulate decreasing loss per epoch
        metrics_history: list[dict[str, float]] = []
        base_train_loss = 0.65
        base_val_loss = 0.70

        for epoch in range(1, epochs + 1):
            decay = 0.85**epoch
            train_loss = round(base_train_loss * decay, 4)
            val_loss = round(base_val_loss * decay, 4)
            accuracy = round(1.0 - val_loss, 4)

            metrics_history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "accuracy": accuracy,
                }
            )

        best_val = min(m["val_loss"] for m in metrics_history)
        final_train = metrics_history[-1]["train_loss"]

        # Save simulated model metadata
        output_path = Path(self.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        meta_path = output_path / "training_metadata.json"
        meta_path.write_text(
            json.dumps(
                {
                    "base_model": self.model_name,
                    "profile": "dev",
                    "simulated": True,
                    "epochs": epochs,
                    "triplets": n_train,
                    "best_val_loss": best_val,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        duration = time.monotonic() - start_time

        return FineTuningResult(
            model_name=self.model_name,
            profile="dev",
            num_train_triplets=n_train,
            num_val_triplets=n_val,
            epochs=epochs,
            learning_rate=learning_rate,
            best_val_loss=best_val,
            final_train_loss=final_train,
            training_duration_seconds=round(duration, 2),
            output_path=str(output_path),
            metrics_history=metrics_history,
        )


class TargetFineTuner:
    """GPU/CPU cross-encoder fine-tuning using SentenceTransformers.

    Requires `sentence-transformers` and a compatible PyTorch backend.
    Uses pairwise binary cross-entropy (BinaryCrossEntropyLoss via SentenceTransformers
    CrossEncoder.fit) with per-epoch validation via CERerankingEvaluator.
    """

    profile_name: str = "target"

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        output_dir: str = "models/reranker-finetuned",
        seed: int = 42,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.output_dir = output_dir
        self.seed = seed
        # Auto-detect device: use CUDA if available, else CPU
        self.device = device or _detect_device()

    def train(
        self,
        dataset: TripletDataset,
        epochs: int = 3,
        learning_rate: float = 2e-5,
        batch_size: int = 16,
    ) -> FineTuningResult:
        """Execute actual cross-encoder fine-tuning with per-epoch metric tracking.

        Training uses binary cross-entropy on (query, passage) pairs labelled 1
        (positive) or 0 (negative).  After each epoch the CERerankingEvaluator
        scores the validation set; the best checkpoint is saved automatically by
        SentenceTransformers to ``output_path``.

        Returns a FineTuningResult with populated metrics_history and best_val_loss.
        """
        import torch
        from sentence_transformers import CrossEncoder, InputExample
        from sentence_transformers.cross_encoder.evaluation import (
            CERerankingEvaluator,
        )
        from torch.utils.data import DataLoader

        # Reproducibility
        torch.manual_seed(self.seed)

        logger.info(
            "TargetFineTuner: model=%s device=%s epochs=%d lr=%g batch=%d",
            self.model_name,
            self.device,
            epochs,
            learning_rate,
            batch_size,
        )

        start_time = time.monotonic()

        # --- Training pairs ---
        train_samples: list[InputExample] = []
        for t in dataset.train:
            train_samples.append(InputExample(texts=[t.query, t.positive], label=1.0))
            train_samples.append(InputExample(texts=[t.query, t.negative], label=0.0))

        train_dataloader: DataLoader[Any] = DataLoader(
            cast("Dataset[Any]", train_samples),
            shuffle=True,
            batch_size=batch_size,
        )

        # --- Validation evaluator ---
        val_samples: list[dict[str, Any]] = [
            {
                "query": t.query,
                "positive": [t.positive],
                "negative": [t.negative],
            }
            for t in dataset.val
        ]
        evaluator = CERerankingEvaluator(val_samples, at_k=3, name="val") if val_samples else None

        # --- Per-epoch metric collection via callback ---
        metrics_history: list[dict[str, float]] = []
        best_val_score: float = -1.0

        def _epoch_callback(score: float, epoch: int, _steps: int) -> None:
            nonlocal best_val_score
            best_val_score = max(best_val_score, score)
            metrics_history.append(
                {
                    "epoch": epoch,
                    "val_score": round(float(score), 4),
                    "best_val_score_so_far": round(best_val_score, 4),
                }
            )
            logger.info("Epoch %d — val_score=%.4f (best=%.4f)", epoch, score, best_val_score)

        # --- Initialise model ---
        model = CrossEncoder(self.model_name, num_labels=1, device=self.device)

        output_path = Path(self.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # --- Train ---
        # CrossEncoder.fit callback: Callable[[float, int, int], None] = (score, epoch, steps)
        # The parameter is typed as non-optional, so we cast None explicitly when
        # there is no evaluator to satisfy Mypy without using Any on the whole call.
        from typing import cast as _cast

        fit_callback: Any = _cast("Any", _epoch_callback if evaluator else None)
        model.fit(
            train_dataloader=train_dataloader,
            evaluator=cast("Any", evaluator),
            epochs=epochs,
            warmup_steps=max(1, int(len(train_dataloader) * 0.1)),
            output_path=str(output_path),
            optimizer_params={"lr": learning_rate},
            callback=fit_callback,
            show_progress_bar=False,
        )

        duration = time.monotonic() - start_time

        # Save reproducibility metadata alongside the model checkpoint
        meta_path = output_path / "training_metadata.json"
        meta: dict[str, Any] = {
            "base_model": self.model_name,
            "profile": "target",
            "simulated": False,
            "seed": self.seed,
            "device": self.device,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "num_train_pairs": len(train_samples),
            "num_val_triplets": len(dataset.val),
            "best_val_score": round(best_val_score, 4),
            "training_duration_seconds": round(duration, 2),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        logger.info("Checkpoint saved to %s (best_val_score=%.4f)", output_path, best_val_score)

        # CERerankingEvaluator returns a *higher-is-better* MRR@k score;
        # expose as best_val_loss = 1 - best_val_score for consistent naming.
        best_val_loss = round(1.0 - best_val_score, 4) if best_val_score >= 0 else 0.0

        return FineTuningResult(
            model_name=self.model_name,
            profile="target",
            num_train_triplets=len(dataset.train),
            num_val_triplets=len(dataset.val),
            epochs=epochs,
            learning_rate=learning_rate,
            best_val_loss=best_val_loss,
            final_train_loss=0.0,  # CrossEncoder.fit does not expose per-step train loss
            training_duration_seconds=round(duration, 2),
            output_path=str(output_path),
            metrics_history=metrics_history,
        )


def _detect_device() -> str:
    """Return 'cuda' if a CUDA GPU is available, else 'cpu'."""
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def get_fine_tuner(
    settings: Settings | None = None,
    output_dir: str = "models/reranker-finetuned",
    seed: int = 42,
    device: str | None = None,
) -> DevFineTuner | TargetFineTuner:
    """Factory creating the appropriate fine-tuner based on profile."""
    cfg = settings or get_settings()
    if cfg.maintidoc_profile == Profile.DEV:
        return DevFineTuner(output_dir=output_dir)
    return TargetFineTuner(output_dir=output_dir, seed=seed, device=device)
