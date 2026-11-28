"""Minimal Telegram client for MaintiDoc (long polling, no webhook, no extra framework).

The bot is a thin client of the authenticated HTTP API: it never touches the databases.
Each Telegram chat must be explicitly allow-listed and is mapped to ONE MaintiDoc account,
so access groups and permissions stay those of that account.

Environment:
    TELEGRAM_BOT_TOKEN        bot token from @BotFather
    MAINTIDOC_API_URL         e.g. http://localhost:8000
    MAINTIDOC_BOT_USERNAME    MaintiDoc account used by the bot
    MAINTIDOC_BOT_PASSWORD    its password
    TELEGRAM_ALLOWED_CHATS    comma-separated chat IDs allowed to query
    MAINTIDOC_EQUIPMENT_ID    default equipment (optional)

Run:  uv run --extra bot python -m maintidoc.clients.telegram_bot
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

import httpx

logger = logging.getLogger("maintidoc.telegram")
TELEGRAM_MAX_MESSAGE = 4000


class MaintiDocApi:
    def __init__(self, base_url: str, username: str, password: str) -> None:
        self.http = httpx.Client(base_url=base_url.rstrip("/"), timeout=180)
        self._credentials = (username, password)
        self._token = ""

    def _login(self) -> None:
        user, pwd = self._credentials
        r = self.http.post("/auth/login", json={"username": user, "password": pwd})
        r.raise_for_status()
        self._token = r.json()["token"]

    def ask(self, question: str, equipment_id: str, image: bytes | None) -> dict[str, Any]:
        for attempt in range(2):
            if not self._token:
                self._login()
            files = {"images": ("photo.jpg", image, "image/jpeg")} if image else None
            r = self.http.post(
                "/query",
                data={"question": question, "equipment_id": equipment_id},
                files=files,
                headers={"Authorization": f"Bearer {self._token}"},
            )
            if r.status_code == 401 and attempt == 0:
                self._token = ""  # session expired: log in again once
                continue
            r.raise_for_status()
            result: dict[str, Any] = r.json()
            return result
        raise RuntimeError("unreachable")


def format_answer(result: dict[str, Any]) -> str:
    lines = [result.get("answer", "").strip() or "(aucune réponse)"]
    if result.get("citations_valid") is False:
        lines.append("\n⚠️ Citations non vérifiées : contrôlez les sources.")
    sources = [
        f"{e['document_id']} p.{e['page_number']} {e['element_id']}"
        for e in result.get("evidence", [])[:3]
    ]
    if sources:
        lines.append("\nSources : " + " · ".join(sources))
    return "\n".join(lines)[:TELEGRAM_MAX_MESSAGE]


def run() -> None:
    logging.basicConfig(level=logging.INFO)
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    allowed = {int(c) for c in os.environ.get("TELEGRAM_ALLOWED_CHATS", "").split(",") if c.strip()}
    equipment_id = os.environ.get("MAINTIDOC_EQUIPMENT_ID", "")
    api = MaintiDocApi(
        os.environ.get("MAINTIDOC_API_URL", "http://localhost:8000"),
        os.environ["MAINTIDOC_BOT_USERNAME"],
        os.environ["MAINTIDOC_BOT_PASSWORD"],
    )
    tg = httpx.Client(base_url=f"https://api.telegram.org/bot{token}", timeout=60)
    offset = 0
    logger.info("MaintiDoc Telegram bot started (%d allowed chats)", len(allowed))

    while True:
        try:
            updates = tg.get("/getUpdates", params={"timeout": 50, "offset": offset}).json()
        except httpx.HTTPError:
            logger.warning("Telegram polling failed; retrying", exc_info=True)
            time.sleep(5)
            continue
        for upd in updates.get("result", []):
            offset = upd["update_id"] + 1
            msg = upd.get("message") or {}
            chat_id = msg.get("chat", {}).get("id")
            if chat_id is None:
                continue
            if chat_id not in allowed:
                tg.post("/sendMessage", json={"chat_id": chat_id, "text": "Accès non autorisé."})
                continue
            question = msg.get("text") or msg.get("caption") or ""
            image: bytes | None = None
            if msg.get("photo"):
                file_id = msg["photo"][-1]["file_id"]
                path = tg.get("/getFile", params={"file_id": file_id}).json()["result"]["file_path"]
                image = httpx.get(
                    f"https://api.telegram.org/file/bot{token}/{path}", timeout=60
                ).content
            if not question and not image:
                continue
            try:
                reply = format_answer(api.ask(question, equipment_id, image))
            except httpx.HTTPError:
                logger.exception("MaintiDoc API call failed")
                reply = "Service MaintiDoc indisponible, réessayez plus tard."
            tg.post("/sendMessage", json={"chat_id": chat_id, "text": reply})


if __name__ == "__main__":
    run()
