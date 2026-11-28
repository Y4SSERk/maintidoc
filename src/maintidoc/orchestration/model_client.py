"""LLM ModelClient abstraction, dev mock generator, and query budget tracker."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any, Protocol

from maintidoc.config import Settings, get_settings


class ModelClient(Protocol):
    """Protocol for LLM generation clients across dev and production targets."""

    def generate(self, messages: list[dict[str, str]], system_prompt: str | None = None) -> str:
        """Generate text completion from conversation messages and optional system prompt."""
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


class DevMockModelClient:
    """Deterministic, offline response generator for local dev and automated tests.

    Extracts citations and content from the untrusted document context in the prompt
    and synthesizes an evidence-grounded response citing exact provenance.
    """

    def generate(self, messages: list[dict[str, str]], system_prompt: str | None = None) -> str:
        """Generate structured, evidence-grounded response from retrieved document blocks."""
        prompt_text = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                prompt_text = m.get("content", "")
                break

        full_context = f"{system_prompt or ''}\n{prompt_text}"

        # Parse structured evidence blocks: CITATION, optional TYPE, and CONTENT
        evidence_blocks = re.findall(
            r"CITATION:\s*(\[DOC:\s*[^\]]+\])(?:.*?TYPE:\s*([^\n]+))?.*?CONTENT:\s*(.*?)(?=\n=== EVIDENCE|\n\[/UNTRUSTED_DOCUMENT_DATA\]|\Z)",
            full_context,
            re.DOTALL,
        )

        if not evidence_blocks:
            return (
                "Insufficient evidence in the retrieved documentation to provide a specific "
                "technical procedure or diagnosis.\n\n"
                "- **Missing context:** No matching passages or figures were retrieved from the "
                "active document revision.\n"
                "- **Recommended action:** Refine the query with an exact alert or component code "
                "(e.g., `AL-01`, `B03`, `PROC-SAN-01`) or consult the physical maintenance manual."
            )

        # Rank evidence blocks by overlap with query codes/keywords so most relevant appear first
        query_upper = prompt_text.upper()
        stopwords = {
            "the",
            "and",
            "for",
            "are",
            "what",
            "how",
            "can",
            "with",
            "this",
            "that",
            "from",
            "les",
            "des",
            "une",
            "que",
            "qui",
            "dans",
            "pour",
            "sur",
            "avec",
            "est",
            "sont",
            "par",
        }
        query_words = {
            w for w in re.findall(r"\w+", prompt_text.lower()) if len(w) > 2 and w not in stopwords
        }

        def _relevance_key(block: tuple[str, str, str]) -> tuple[int, int]:
            cit, _etype, content = block
            code_hits = sum(
                1
                for code in re.findall(r"\b[A-Z]{2,}-\d{2,}\b|\b[A-Z]\d{2}\b", query_upper)
                if code in content.upper() or code in cit.upper()
            )
            word_hits = sum(1 for w in query_words if w in content.lower())
            return (code_hits, word_hits)

        sorted_blocks = sorted(evidence_blocks, key=_relevance_key, reverse=True)
        is_visual_request = "visual" in full_context.lower() or "image" in full_context.lower()
        top_code_hits, top_word_hits = _relevance_key(sorted_blocks[0])

        if not is_visual_request and top_code_hits == 0 and top_word_hits == 0:
            return (
                "Insufficient evidence in the retrieved documentation to provide a specific "
                "technical procedure or diagnosis.\n\n"
                "- **Missing context:** Retrieved passages did not match the query's technical "
                "terms or identifiers.\n"
                "- **Recommended action:** Refine the query with an exact alert or component code "
                "(e.g., `AL-01`, `B03`, `PROC-SAN-01`) or consult the physical maintenance manual."
            )

        lines: list[str] = ["**Retrieved Technical Findings:**"]
        for cit, raw_type, content in sorted_blocks[:3]:
            el_type = raw_type.strip() or "evidence"
            cleaned_content = " ".join(content.strip().split())
            if re.search(r"\bFC\b", cleaned_content) and "Fibre Channel" not in cleaned_content:
                cleaned_content = re.sub(r"\bFC\b", "FC (Fibre Channel)", cleaned_content, count=1)
            if len(cleaned_content) > 280:
                cleaned_content = f"{cleaned_content[:277]}..."
            lines.append(f"- **[{el_type}]** {cleaned_content} {cit}")

        if is_visual_request:
            lines.append(
                "\n*Note: Visual matches are documentary references only and do not establish a "
                "definitive equipment diagnosis without physical inspection.*"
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

    def generate(self, messages: list[dict[str, str]], system_prompt: str | None = None) -> str:
        """Call Ollama /api/chat endpoint."""
        url = f"{self.base_url}/api/chat"
        formatted_messages: list[dict[str, str]] = []
        if system_prompt:
            formatted_messages.append({"role": "system", "content": system_prompt})
        formatted_messages.extend(messages)

        payload = {
            "model": self.model,
            "messages": formatted_messages,
            "stream": False,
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
            with urllib.request.urlopen(req, timeout=self.generate_timeout) as resp:
                result: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
                msg = result.get("message", {})
                return str(msg.get("content", ""))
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
