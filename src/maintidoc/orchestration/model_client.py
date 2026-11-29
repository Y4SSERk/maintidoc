"""LLM ModelClient abstraction, dev mock generator, and query budget tracker."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any, Protocol

from maintidoc.config import Settings, get_settings
from maintidoc.storage.postgres import extract_technical_identifiers
from maintidoc.text_utils import content_terms, strip_accents

# Reasoning models (e.g. Qwen3) may emit hidden reasoning; it must never reach the user.
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class ModelClient(Protocol):
    """Protocol for LLM generation clients across dev and production targets."""

    def generate(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        timeout: float | None = None,
    ) -> str:
        """Generate a completion; `timeout` bounds the call to the query's remaining budget."""
        ...


class BudgetTracker:
    """Tracks and enforces model call budgets and query timeout constraints."""

    def __init__(self, max_calls: int = 2) -> None:
        self.max_calls = max_calls
        self.current_calls = 0

    def increment(self) -> None:
        """Record a model call, raising RuntimeError if budget is exhausted."""
        if self.current_calls >= self.max_calls:
            raise RuntimeError(
                f"Query budget exhausted: maximum model calls ({self.max_calls}) reached."
            )
        self.current_calls += 1

    @property
    def remaining(self) -> int:
        """Number of remaining model calls allowed."""
        return max(0, self.max_calls - self.current_calls)


_INSUFFICIENT = (
    "Insufficient evidence in the retrieved documentation to provide a specific "
    "technical procedure or diagnosis.\n\n"
    "- **Recommended action:** Refine the query with an exact alert or component code "
    "(e.g., `AL-01`, `B03`, `PROC-SAN-01`) or consult the physical maintenance manual."
)
_EVIDENCE_BLOCK = re.compile(
    r"CITE_AS:\s*(\[\d+\])(?:.*?TYPE:\s*([^\n]+))?.*?CONTENT:\s*(.*?)"
    r"(?=\n=== EVIDENCE|\n\[/UNTRUSTED_DOCUMENT_DATA\]|\Z)",
    re.DOTALL,
)


class DevMockModelClient:
    """Deterministic offline stand-in for the LLM (dev profile and tests).

    Quotes the evidence blocks most related to the question (codes first, then shared terms)
    citing them by evidence number (as the real model is asked to), and abstains when no block relates to the question.
    """

    def generate(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        timeout: float | None = None,
    ) -> str:
        question = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        context = f"{system_prompt or ''}\n{question}"
        blocks = _EVIDENCE_BLOCK.findall(context)
        codes = extract_technical_identifiers(question)
        terms = content_terms(question)

        def relevance(block: tuple[str, str, str]) -> tuple[int, int]:
            text = strip_accents(f"{block[0]} {block[2]}".lower())
            return (sum(c.lower() in text for c in codes), sum(t in text for t in terms))

        ranked = sorted(blocks, key=relevance, reverse=True)
        visual = "image" in context.lower()
        if not ranked or (not visual and relevance(ranked[0]) == (0, 0)):
            return _INSUFFICIENT

        lines = ["**Retrieved Technical Findings:**"]
        for cit, el_type, content in ranked[:3]:
            snippet = " ".join(content.split())
            snippet = snippet if len(snippet) <= 280 else f"{snippet[:277]}..."
            lines.append(f"- **[{el_type.strip() or 'evidence'}]** {snippet} {cit}")
        if visual:
            lines.append(
                "\n*Note: Visual matches are documentary references only and do not establish "
                "a definitive equipment diagnosis without physical inspection.*"
            )
        return "\n".join(lines)


class OllamaModelClient:
    """TARGET profile client connecting to a local Ollama runtime.

    Verifies connectivity and model availability eagerly at construction time so
    failures surface before the first user query rather than mid-pipeline.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2",
        connect_timeout: int = 10,
        generate_timeout: int = 300,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.connect_timeout = connect_timeout
        self.generate_timeout = generate_timeout
        # Fail fast: verify Ollama is reachable and the requested model is available.
        self._verify_connectivity()

    def _verify_connectivity(self) -> None:
        """Raise RuntimeError if Ollama is unreachable or the model is not available."""
        tags_url = f"{self.base_url}/api/tags"
        try:
            req = urllib.request.Request(tags_url, method="GET")
            with urllib.request.urlopen(req, timeout=self.connect_timeout) as resp:
                body: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.base_url}: {exc}. "
                "Ensure Ollama is running (`ollama serve`) and OLLAMA_BASE_URL is correct."
            ) from exc
        except Exception as exc:
            raise RuntimeError(f"Unexpected error contacting Ollama at {tags_url}: {exc}") from exc
        # /api/tags returns {"models": [{"name": "llama3.2:latest", ...}, ...]}
        available: list[str] = [
            m.get("name", "") for m in body.get("models", []) if isinstance(m, dict)
        ]

        # Ollama appends ":latest" if no tag is specified; normalise for comparison.
        def _normalise(name: str) -> str:
            return name.split(":")[0].lower()

        exact_match = next((a for a in available if a == self.model), None)
        if exact_match:
            self.model = exact_match
        else:
            tag_match = next(
                (
                    a
                    for a in available
                    if a.startswith(f"{self.model}:") or _normalise(a) == _normalise(self.model)
                ),
                None,
            )
            if tag_match:
                self.model = tag_match
            else:
                names_str = ", ".join(available) if available else "(none)"
                raise RuntimeError(
                    f"Ollama model '{self.model}' is not available at {self.base_url}. "
                    f"Available models: {names_str}. "
                    f"Pull it first: `ollama pull {self.model}`"
                )

    def generate(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        timeout: float | None = None,
    ) -> str:
        """Call Ollama /api/chat (non-streaming), bounded by the remaining query budget."""
        url = f"{self.base_url}/api/chat"
        formatted_messages: list[dict[str, str]] = []
        if system_prompt:
            formatted_messages.append({"role": "system", "content": system_prompt})
        formatted_messages.extend(messages)

        payload = {
            "model": self.model,
            "messages": formatted_messages,
            "stream": False,
            "think": False,
            "options": {
                "num_predict": 384,
                "temperature": 0.2,
            },
        }

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            effective = min(self.generate_timeout, timeout) if timeout else self.generate_timeout
            with urllib.request.urlopen(req, timeout=max(1.0, effective)) as resp:
                result: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
                msg = result.get("message", {})
                return _THINK_BLOCK.sub("", str(msg.get("content", ""))).strip()
        except Exception as e:
            raise RuntimeError(f"Ollama generation failed at {url}: {e}") from e


def get_model_client(settings: Settings | None = None) -> ModelClient:
    """Factory returning DevMockModelClient in dev/CI or OllamaModelClient for TARGET.

    For TARGET profile, OllamaModelClient verifies connectivity and model availability
    at construction time — missing model or unreachable server raises RuntimeError
    immediately rather than silently falling back to a mock.
    """
    cfg = settings or get_settings()
    if cfg.maintidoc_profile.value == "dev":
        return DevMockModelClient()
    return OllamaModelClient(base_url=cfg.ollama_base_url, model=cfg.ollama_model)
