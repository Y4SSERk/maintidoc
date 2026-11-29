"""Streamlit UI flows: login, history, open tickets, two-step ticket approval, logout."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from streamlit.testing.v1 import AppTest

from maintidoc.config import Profile
from maintidoc.security.auth import AuthError, Principal

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.unit

APP_PATH = Path(__file__).resolve().parents[2] / "src" / "maintidoc" / "ui" / "app.py"


def _principal(perms: list[str]) -> Principal:
    return Principal(
        user_id=uuid4(),
        username="tech-01",
        role="technician",
        access_groups=["default", "technicians"],
        equipment_permissions={"SAN-LAB-2000": perms},
    )


@contextmanager
def _app(auth: MagicMock | None = None) -> Iterator[tuple[AppTest, dict[str, MagicMock]]]:
    settings = MagicMock(maintidoc_profile=Profile.DEV, mlflow_tracking_uri="http://127.0.0.1:1")
    mocks = {
        "auth": auth or MagicMock(),
        "mcp": MagicMock(),
        "approvals": MagicMock(),
        "postgres": MagicMock(),
        "qdrant": MagicMock(TEXT_COLLECTION="t", VISUAL_COLLECTION="v"),
        "minio": MagicMock(BUCKET_DOCUMENTS="b"),
    }
    mocks["postgres"].list_documents.return_value = []
    services = MagicMock(
        auth=mocks["auth"],
        mcp=mocks["mcp"],
        approvals=mocks["approvals"],
        postgres=mocks["postgres"],
        qdrant=mocks["qdrant"],
        minio=mocks["minio"],
        settings=settings,
    )
    with ExitStack() as stack:
        stack.enter_context(patch("maintidoc.config.get_settings", return_value=settings))
        stack.enter_context(patch("maintidoc.application.build_services", return_value=services))
        stack.enter_context(patch("urllib.request.urlopen", side_effect=OSError("down")))
        yield AppTest.from_file(str(APP_PATH), default_timeout=30), mocks


def test_login_success_and_failure() -> None:
    auth = MagicMock()
    auth.login.side_effect = [AuthError("bad"), ("tok", _principal(["read"]))]
    with _app(auth) as (at, _):
        at.run()
        assert "Connexion" in at.title[0].value
        at.text_input[0].set_value("tech-01")
        at.text_input[1].set_value("wrong-password")
        at.button[0].click().run()
        assert any("Identifiants invalides" in e.value for e in at.error)

        at.text_input[1].set_value("right-password")
        at.button[0].click().run()
        assert at.session_state["principal"].username == "tech-01"
        assert not at.exception


def test_history_and_open_tickets_tabs() -> None:
    with _app() as (at, mocks):
        mocks["mcp"].get_equipment_history.return_value = [
            {"ticket_id": "INC-104", "event_date": "2026-09-18", "citation": "[HIST: INC-104]"}
        ]
        mocks["mcp"].get_open_tickets.return_value = []
        at.session_state["principal"] = _principal(["read"])
        at.run()
        at.button(key="btn_load_history").click().run()
        at.button(key="btn_load_open_tickets").click().run()
        mocks["mcp"].get_equipment_history.assert_called_with("SAN-LAB-2000")
        mocks["mcp"].get_open_tickets.assert_called_with("SAN-LAB-2000")
        assert at.session_state["mcp_history_data"][0]["ticket_id"] == "INC-104"
        assert any("No pending tickets" in i.value for i in at.info)
        assert not at.exception


def test_ticket_creation_hidden_without_permission() -> None:
    with _app() as (at, _):
        at.session_state["principal"] = _principal(["read"])
        at.run()
        assert not [b for b in at.button if b.key == "btn_gen_approval"]
        assert any("no ticket_create permission" in i.value for i in at.info)


def test_ticket_requires_two_explicit_steps() -> None:
    """Step 1 issues an approval; nothing is created until step 2 confirms with it."""
    with _app() as (at, mocks):
        approval_id = uuid4()
        mocks["approvals"].create_approval_request.return_value = (approval_id, "tok-123")
        mocks["mcp"].create_ticket.return_value = {"status_code": "created", "id": "T-1"}
        principal = _principal(["read", "ticket_create"])
        at.session_state["principal"] = principal
        at.run()
        at.button(key="btn_gen_approval").click().run()
        assert at.session_state["pending_approval_token"] == "tok-123"
        mocks["mcp"].create_ticket.assert_not_called()  # nothing created before confirmation

        at.button(key="btn_confirm_ticket").click().run()
        kwargs: dict[str, Any] = mocks["mcp"].create_ticket.call_args.kwargs
        assert kwargs["approval_token"] == "tok-123"
        assert kwargs["approval_id"] == str(approval_id)
        assert kwargs["user_id"] == principal.user_id
        assert any("T-1" in s.value for s in at.success)
        assert not at.exception


def test_logout_returns_to_login() -> None:
    with _app() as (at, mocks):
        at.session_state["principal"] = _principal(["read"])
        at.session_state["session_token"] = "tok"
        at.run()
        at.button(key="btn_logout").click().run()
        mocks["auth"].logout.assert_called_once_with("tok")
        assert "Connexion" in at.title[0].value
