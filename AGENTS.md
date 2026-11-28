# AGENTS.md — MaintiDoc Coding Conventions

This file documents conventions for AI coding assistants working on this repository.

## Language & Stack

- **Python 3.14** — target runtime.
- **uv** — package manager. Use `uv run` to execute scripts within the virtual environment.
- **SQLAlchemy 2.x** — async and sync engines. All SQL uses parameterized queries.
- **Alembic** — database migrations. Never modify the database schema outside of migrations.
- **FastAPI** — HTTP boundary. Pydantic models for request/response schemas.
- **LangGraph** — workflow orchestration. Bounded state graphs with explicit node definitions.
- **FastMCP** — MCP tool server. 3 tools only: `get_equipment_history`, `get_open_tickets`, `create_ticket`.

## Code Style

- **Formatter/Linter**: Ruff (configured in `pyproject.toml`). Run `uv run ruff check . --fix` and `uv run ruff format .`.
- **Type Checking**: Mypy strict mode. All public functions must have type annotations.
- **Line Length**: 100 characters.
- **Imports**: Sorted by isort (via Ruff). Use `from __future__ import annotations` in all modules.

## Architecture Rules

1. **PostgreSQL is the sole authority** for active document revisions (`documents.active_revision_id`). Qdrant stores no mutable flags.
2. **No hardcoded secrets.** All secrets come from environment variables via `pydantic-settings`.
3. **No equipment write APIs.** The system physically lacks SSH, CLI, or write interfaces to SAN equipment.
4. **Human-in-the-loop for tickets.** Ticket creation requires an HMAC-SHA256 approval token with explicit user consent.
5. **All retrieved content is untrusted.** Wrap in `[UNTRUSTED_DOCUMENT_DATA]` delimiters before LLM context injection.

## Testing

- `tests/unit/` — fast, no external dependencies (< 5s).
- `tests/integration/` — requires Docker services running (< 30s).
- `tests/security/` — injection, tampering, auth bypass tests (< 15s).
- `tests/smoke/` — end-to-end scenario validation.
- Run all: `uv run pytest`
- Run integration only: `uv run pytest tests/integration/ -v`

## Database Migrations

- All schema changes go through Alembic: `uv run alembic revision --autogenerate -m "description"`
- Apply: `uv run alembic upgrade head`
- Never use raw DDL outside of migration files.

## Commit Messages

Use conventional commits: `feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `chore:`.
