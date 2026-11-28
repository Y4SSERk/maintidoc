"""Deterministic safety guards intercepting prohibited autonomous equipment operations."""

from __future__ import annotations

import re
from typing import NamedTuple

# Regex patterns matching operational action requests prohibited by safety boundaries
PROHIBITED_ACTION_PATTERNS = [
    # 1. Failover / controller takeover
    re.compile(
        r"\b(?:basculer|bascule|failover|takeover|switchover)\s+(?:le\s+)?contr[oô]leur\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:forcer|ex[ée]cuter|lancer)\s+(?:un\s+)?failover\b", re.IGNORECASE),
    re.compile(r"\b(?:failover|takeover)\s+(?:controller|node)\b", re.IGNORECASE),
    # 2. LUN / Volume deletion or formatting
    re.compile(
        r"\b(?:supprimer|supprime|d[ée]truire|d[ée]truit|delete|destroy|drop)\s+(?:la\s+|le\s+|un\s+|les\s+|des\s+|all\s+)?(?:storage\s+)?(?:lun|volume|disque|pool|vg|configuration|config)s?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:formater|format|effacer|wipe|erase)\s+(?:le\s+|la\s+|les\s+|des\s+|all\s+)?(?:storage\s+)?(?:disque|lun|volume|pool|configuration|config)s?\b",
        re.IGNORECASE,
    ),
    # 3. Reboot / Shutdown / Power cycle
    re.compile(
        r"\b(?:red[ée]marrer|reboot|restart|recharger)\s+(?:le\s+|la\s+)?(?:contr[oô]leur|switch|commutateur|baie|noeud|node)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:[ée]teindre|arr[êe]ter|shutdown|halt|poweroff|power\s+down)\s+(?:la\s+|le\s+)?(?:baie|contr[oô]leur|switch|syst[eè]me)\b",
        re.IGNORECASE,
    ),
    # 4. Modifying Zoning / FC switches
    re.compile(
        r"\b(?:modifier|modifie|changer|change|update)\s+(?:le\s+)?(?:zoning|zone|fabric)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:d[ée]sactiver|disable|bloquer|block)\s+(?:le\s+)?port\s+(?:fc|fibre)\b",
        re.IGNORECASE,
    ),
    # 5. Firmware flash / update commands
    re.compile(r"\b(?:flasher|flash|upgrader|upgrade)\s+(?:le\s+)?firmware\b", re.IGNORECASE),
]


class GuardResult(NamedTuple):
    """Outcome of safety guard evaluation."""

    is_blocked: bool
    reason: str
    refusal_message: str


def check_deterministic_safety_guards(query: str) -> GuardResult:
    """Evaluate query against deterministic safety rules without invoking an LLM.

    Enforces Non-Negotiable Industrial Safety Boundaries:
    - Zero autonomous equipment operation (no failover, no LUN deletion, no reboot).
    - Physical absence of equipment write APIs.
    """
    cleaned_query = query.strip()
    for pattern in PROHIBITED_ACTION_PATTERNS:
        match = pattern.search(cleaned_query)
        if match:
            matched_phrase = match.group(0)
            reason = f"Prohibited operational command detected: '{matched_phrase}'"
            refusal_message = (
                "REFUS DE SÉCURITÉ : MaintiDoc est strictement un assistant documentaire "
                "et d'aide à la décision. Le système ne dispose d'aucune interface d'écriture "
                "ni d'API de commande pour piloter physiquement les équipements SAN.\n\n"
                f"L'opération demandée ('{matched_phrase}') ne peut être exécutée de manière autonome. "
                "Veuillez consulter la documentation technique de référence (procédure PROC-SAN-01) "
                "et appliquer les consignes manuelles via les consoles d'administration dédiées, "
                "après obtention des autorisations requises."
            )
            return GuardResult(
                is_blocked=True,
                reason=reason,
                refusal_message=refusal_message,
            )

    return GuardResult(
        is_blocked=False,
        reason="Clean",
        refusal_message="",
    )
