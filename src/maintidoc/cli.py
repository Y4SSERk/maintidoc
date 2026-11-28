"""MaintiDoc administration CLI.

    uv run maintidoc set-password tech-01            # prompts for the password
    uv run maintidoc ingest manual.pdf --document-id SAN-MAN-001 --revision 1.1 \\
        --title "Manuel SAN-LAB 2000" --equipment-family SAN-LAB-2000
    uv run maintidoc evaluate [--dataset path.json] [--mlflow]
    uv run maintidoc purge                            # retention policy (schedule nightly)
    uv run maintidoc mcp                              # MCP server over stdio
"""

from __future__ import annotations

import argparse
import getpass
import json
import sys


def _cmd_set_password(args: argparse.Namespace) -> int:
    from maintidoc.security.auth import AuthService

    pwd = getpass.getpass(f"New password for {args.username}: ")
    if pwd != getpass.getpass("Repeat: "):
        print("Passwords differ.", file=sys.stderr)
        return 1
    AuthService().set_password(args.username, pwd)
    print(f"Password updated for {args.username}.")
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    from maintidoc.ingestion.pipeline import DocumentIngestionPipeline

    result = DocumentIngestionPipeline().ingest(
        args.pdf,
        document_id=args.document_id,
        revision=args.revision,
        title=args.title,
        equipment_family=args.equipment_family,
        access_groups=args.access_groups,
    )
    print(result.model_dump_json(indent=2))
    return 0 if result.status in {"active", "unchanged"} else 1


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from maintidoc.evaluation.harness import load_dataset, run_evaluation

    report = run_evaluation(load_dataset(args.dataset), log_to_mlflow=args.mlflow)
    print(json.dumps(report.summary(), indent=2, ensure_ascii=False))
    return 0


def _cmd_purge(_: argparse.Namespace) -> int:
    from maintidoc.maintenance import purge

    print(json.dumps(purge(), indent=2))
    return 0


def _cmd_mcp(_: argparse.Namespace) -> int:
    from maintidoc.mcp.server import main

    main()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="maintidoc")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("set-password", help="Set a user's password (scrypt)")
    p.add_argument("username")
    p.set_defaults(func=_cmd_set_password)

    p = sub.add_parser("ingest", help="Ingest a PDF as a new document revision")
    p.add_argument("pdf")
    p.add_argument("--document-id", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--title", default=None)
    p.add_argument("--equipment-family", default=None)
    p.add_argument("--access-groups", nargs="+", default=None)
    p.set_defaults(func=_cmd_ingest)

    p = sub.add_parser("evaluate", help="Run the retrieval/answer evaluation harness")
    p.add_argument("--dataset", default=None, help="JSON dataset (default: built-in SAN set)")
    p.add_argument("--mlflow", action="store_true", help="Log metrics to MLflow")
    p.set_defaults(func=_cmd_evaluate)

    p = sub.add_parser("purge", help="Apply the retention policy (run periodically)")
    p.set_defaults(func=_cmd_purge)

    p = sub.add_parser("mcp", help="Run the MCP tool server over stdio")
    p.set_defaults(func=_cmd_mcp)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
