"""Process-wide serialization of ML model loading and inference.

API requests run in worker threads. Lazily loading torch models from several threads at once
can load the same weights twice (gigabytes of RAM) or crash in native code, and concurrent CPU
inference is not faster than sequential inference. Every model load and forward pass therefore
goes through this single re-entrant lock.
"""

from __future__ import annotations

import threading

MODEL_LOCK = threading.RLock()
