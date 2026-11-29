"""Process-wide serialization of ML model loading and inference, bounded by query deadlines.

API requests run in worker threads. Lazily loading torch models from several threads at once
can load the same weights twice (gigabytes of RAM) or crash in native code, and concurrent CPU
inference is not faster than sequential inference. Every model load and forward pass therefore
goes through one re-entrant lock.

Waiting for that lock must never outlive the caller's deadline: otherwise, under load, queued
requests pile up in the worker pool until the whole API (even /health) stops responding. The
workflow publishes its deadline in a context variable; `model_slot()` waits at most until then
and raises `ModelBusyError` instead. Callers without a deadline (ingestion, CLI) wait normally.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

MODEL_LOCK = threading.RLock()

# Monotonic deadline (time.monotonic()) of the request running in this context, if any.
QUERY_DEADLINE: ContextVar[float | None] = ContextVar("maintidoc_query_deadline", default=None)


class ModelBusyError(TimeoutError):
    """The models stayed busy until the request's deadline; the caller should answer 503."""


@contextmanager
def model_slot() -> Iterator[None]:
    """Hold the model lock, waiting no longer than the current request's deadline."""
    deadline = QUERY_DEADLINE.get()
    if deadline is None:
        acquired = MODEL_LOCK.acquire()
    else:
        acquired = MODEL_LOCK.acquire(timeout=max(0.0, deadline - time.monotonic()))
    if not acquired:
        raise ModelBusyError("Models busy until the request deadline")
    try:
        yield
    finally:
        MODEL_LOCK.release()
