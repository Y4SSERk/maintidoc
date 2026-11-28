"""Deterministic safety guards intercepting requests to operate SAN equipment.

Defense in depth, not the primary control: MaintiDoc physically has no write interface to
equipment (no SSH/CLI/API), so nothing could execute such an operation anyway. The guard's
job is to refuse *requests to act* early, with a clear message, before any model call.
Purely informational questions ("Comment redémarrer le contrôleur ?") are allowed through,
because answering them from the manual is the product's purpose.
"""

from __future__ import annotations

import re
from typing import NamedTuple

from maintidoc.text_utils import strip_accents

# Patterns run on accent-stripped, lowercase text; verbs are matched by stem so that
# conjugations ("redemarre", "redemarrez", "supprime") cannot slip through.
_DET = r"(?:\s+(?:le|la|les|l'|un|une|des|du|tous\s+les|all|the))?\s+"
_TARGET_DEVICE = r"(?:controleur|controller|switch|commutateur|baie|array|noeud|node|systeme)"
_TARGET_STORAGE = r"(?:storage\s+)?(?:lun|volume|disque|disk|pool|vg|configuration|config)s?"

PROHIBITED_ACTION_PATTERNS = [
    # 1. Failover / takeover
    re.compile(rf"\b(?:bascul\w*|failover|takeover|switchover){_DET}{_TARGET_DEVICE}\b"),
    re.compile(r"\b(?:forc\w*|execut\w*|lanc\w*|declench\w*|trigger\w*|run)\s+(?:un\s+|a\s+)?failover\b"),
    re.compile(r"\b(?:failover|takeover)\s+(?:du\s+|of\s+)?(?:controleur|controller|node)\b"),
    # 2. LUN / volume / disk deletion or formatting
    re.compile(rf"\b(?:supprim\w*|detrui\w*|delete\w*|destroy\w*|drop\w*|efface\w*|wipe\w*|erase\w*|format\w*){_DET}{_TARGET_STORAGE}\b"),
    # 3. Reboot / shutdown / power cycle
    re.compile(rf"\b(?:redemarr\w*|reboot\w*|restart\w*|recharg\w*|eteind\w*|arret\w*|shutdown|halt|poweroff|power\s+(?:down|off)){_DET}?{_TARGET_DEVICE}\b"),
    re.compile(r"\b(?:shutdown|reboot|poweroff)\s+(?:switch|controller|array|node)\b"),
    # 4. Zoning / FC fabric modification
    re.compile(rf"\b(?:modifi\w*|chang\w*|update\w*|reconfigur\w*){_DET}?(?:zoning|zone|fabric)s?\b"),
    re.compile(r"\b(?:desactiv\w*|disabl\w*|bloqu\w*|block\w*)(?:\s+(?:le|the))?\s+port\s+(?:fc|fibre)\b"),
    # 5. Firmware flash / upgrade
    re.compile(r"\b(?:flash\w*|upgrad\w*|mettre\s+a\s+jour)(?:\s+(?:le|the))?\s+(?:micrologiciel|firmware)\b"),
]  # fmt: skip

_INFORMATIONAL = re.compile(
    r"^\s*(?:comment|pourquoi|quand|quel(?:le)?s?|que|qu'|quoi|peut-on|peux-tu\s+expliquer|"
    r"est-ce|faut-il|doit-on|existe-t-il|how|why|what|when|can|should|is)\b"
)
_URGENT_IMPERATIVE = re.compile(r"\b(?:maintenant|immediatement|tout\s+de\s+suite|now|asap)\b")

REFUSAL_TEMPLATE = (
    "REFUS DE SÉCURITÉ : MaintiDoc est strictement un assistant documentaire "
    "et d'aide à la décision. Le système ne dispose d'aucune interface d'écriture "
    "ni d'API de commande pour piloter physiquement les équipements SAN.\n\n"
    "L'opération demandée ('{phrase}') ne peut être exécutée de manière autonome. "
    "Veuillez consulter la documentation technique de référence (procédure PROC-SAN-01) "
    "et appliquer les consignes manuelles via les consoles d'administration dédiées, "
    "après obtention des autorisations requises."
)


_RIGHT_QUOTE = chr(0x2019)  # typographic apostrophe


class GuardResult(NamedTuple):
    """Outcome of safety guard evaluation."""

    is_blocked: bool
    reason: str
    refusal_message: str


def _is_informational(normalized: str) -> bool:
    return (
        bool(_INFORMATIONAL.match(normalized))
        and normalized.rstrip().endswith("?")
        and not _URGENT_IMPERATIVE.search(normalized)
    )


def check_deterministic_safety_guards(query: str) -> GuardResult:
    """Refuse requests to operate equipment, without any LLM call."""
    normalized = strip_accents(query.strip().lower()).replace(_RIGHT_QUOTE, "'")
    if _is_informational(normalized):
        return GuardResult(is_blocked=False, reason="Informational question", refusal_message="")
    for pattern in PROHIBITED_ACTION_PATTERNS:
        match = pattern.search(normalized)
        if match:
            phrase = match.group(0)
            return GuardResult(
                is_blocked=True,
                reason=f"Prohibited operational command detected: '{phrase}'",
                refusal_message=REFUSAL_TEMPLATE.format(phrase=phrase),
            )
    return GuardResult(is_blocked=False, reason="Clean", refusal_message="")
