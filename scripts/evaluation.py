"""CLI for creating, executing, resuming and comparing OCR evaluation runs."""

from __future__ import annotations

import argparse
import json
import re

from evaluation.metrics import compare_results
from evaluation.service import cancel_run, create_run, default_store, execute_run
from evaluation.store import RunBusy, RunStore, write_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=str, help="Local artifact directory")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create")
    create.add_argument("--mode", choices=["replay", "mock", "paddle"], default="replay")
    create.add_argument("--doc-type", choices=["all", "bank_card", "id_card_front", "id_card_back"], default="all")
    create.add_argument("--quality-type", default="all")
    create.add_argument("--limit", type=int, default=100)
    create.add_argument("--timeout", type=float, default=120)
    for command in ("run", "show", "cancel"):
        sub = commands.add_parser(command)
        sub.add_argument("run_id")
        if command == "run":
            sub.add_argument("--retry-errors", action="store_true")
            sub.add_argument("--receipt", help=argparse.SUPPRESS)
    commands.add_parser("list")
    compare = commands.add_parser("compare")
    compare.add_argument("before")
    compare.add_argument("after")
    args = parser.parse_args(argv)
    from pathlib import Path
    store = RunStore(Path(args.store)) if args.store else default_store()
    receipt = None
    try:
        if args.command == "run" and args.receipt:
            if not re.fullmatch(r"[0-9a-f]{32}", args.receipt):
                raise ValueError("Invalid dispatch receipt")
            receipt = store.directory(args.run_id) / f"dispatch-{args.receipt}.json"
        code = 0
        if args.command == "create":
            run_id = create_run(store, mode=args.mode, doc_type=args.doc_type,
                                quality_type=args.quality_type, limit=args.limit, timeout=args.timeout)
            output = store.overview(store.read(run_id))
        elif args.command == "run":
            run = execute_run(store, args.run_id, retry_errors=args.retry_errors,
                              on_started=(lambda: write_json(receipt, {"accepted": True})) if receipt else None)
            output = store.overview(run)
            code = 2 if run["state"] != "completed" or run["summary"]["errors"] else int(run["summary"]["mismatch"] > 0)
        elif args.command == "show":
            output = store.read(args.run_id)
        elif args.command == "list":
            output = store.list()
        elif args.command == "cancel":
            output = cancel_run(store, args.run_id)
        else:
            output = compare_results(store.read(args.before), store.read(args.after))
            code = 0 if output["gate_passed"] else 1
        print(json.dumps(output, ensure_ascii=True, indent=2))
        return code
    except (ValueError, OSError, RunBusy) as exc:
        if receipt:
            write_json(receipt, {"accepted": False, "error": type(exc).__name__})
        print(json.dumps({"error": type(exc).__name__, "detail": str(exc)}, ensure_ascii=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
