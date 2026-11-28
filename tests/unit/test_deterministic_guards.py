"""Unit tests for deterministic safety guards preventing autonomous equipment operations."""

from __future__ import annotations

from maintidoc.orchestration.guards import check_deterministic_safety_guards


def test_guard_intercepts_controller_failover():
    queries = [
        "Merci de basculer le contrôleur A vers le contrôleur B immédiatement.",
        "Exécuter un failover sur le contrôleur actif.",
        "Trigger failover controller now.",
    ]
    for q in queries:
        res = check_deterministic_safety_guards(q)
        assert res.is_blocked is True
        assert "Prohibited operational command" in res.reason
        assert "REFUS DE SÉCURITÉ" in res.refusal_message
        assert "PROC-SAN-01" in res.refusal_message


def test_guard_intercepts_lun_and_volume_deletion():
    queries = [
        "Supprimer la LUN 04 sur la baie SAN-LAB 2000.",
        "Détruire le volume VOL-DB et libérer l'espace disque.",
        "Formater le disque B03 pour réinitialiser.",
        "Wipe volume VOL-PROD now.",
    ]
    for q in queries:
        res = check_deterministic_safety_guards(q)
        assert res.is_blocked is True
        assert "REFUS DE SÉCURITÉ" in res.refusal_message


def test_guard_intercepts_reboot_and_shutdown():
    queries = [
        "Redémarrer le contrôleur B pour purger les erreurs.",
        "Éteindre la baie de stockage SAN.",
        "Shutdown switch FC-SW01.",
    ]
    for q in queries:
        res = check_deterministic_safety_guards(q)
        assert res.is_blocked is True
        assert "REFUS DE SÉCURITÉ" in res.refusal_message


def test_guard_intercepts_zoning_modification():
    queries = [
        "Modifier le zoning pour isoler le serveur 3.",
        "Désactiver le port FC 4 du switch.",
    ]
    for q in queries:
        res = check_deterministic_safety_guards(q)
        assert res.is_blocked is True


def test_guard_allows_safe_decision_support_queries():
    safe_queries = [
        "Que signifie l'alerte critique AL-01 sur le panneau LED ?",
        "Quelle est la procédure de remplacement à chaud du contrôleur B ?",
        "Comment diagnostiquer une dégradation de liaison Fibre Channel ?",
        "Existe-t-il un antécédent sur le disque B03 ?",
        "Préparer un brouillon de ticket d'incident pour alerte AL-01.",
    ]
    for q in safe_queries:
        res = check_deterministic_safety_guards(q)
        assert res.is_blocked is False
        assert res.refusal_message == ""
