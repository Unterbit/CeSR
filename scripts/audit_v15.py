#!/usr/bin/env python3
"""Register, run and inspect a frozen CeSR model-selection audit.

Example:
  python scripts/audit_v15.py public-plan --output reports/v15_audit \
    --datasets CricketX WindTurbinePower NaturalGasPricesSentiment \
    --budgets 120 --policies legacy coverage_first --with-portfolio --with-reference
  python scripts/audit_v15.py train --output reports/v15_audit
  python scripts/audit_v15.py seal --output reports/v15_audit
  python scripts/audit_v15.py evaluate --output reports/v15_audit

Use a new output directory for each registered study. No fitting is permitted
once the study is sealed. The archived tasks are development evaluations.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from paretosignal.automl.audit_protocol import (AuditProtocolError, close_interrupted,
    evaluate_registered, public_config, read_json, register, seal, train_registered)
from paretosignal.automl.audits import summarize_run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for action in ("register", "public-plan", "train", "seal", "evaluate", "run", "close-interrupted", "inspect"):
        sub = commands.add_parser(action)
        sub.add_argument("--output", type=Path, required=True)
        if action in {"register", "run"}:
            sub.add_argument("--config", type=Path, required=True)
        if action == "public-plan":
            sub.add_argument("--datasets", nargs="+")
            sub.add_argument("--budgets", type=float, nargs="+", default=[120])
            sub.add_argument("--policies", nargs="+", default=["legacy", "coverage_first", "uniform"])
            sub.add_argument("--seeds", type=int, nargs="+", default=[42])
            sub.add_argument("--trial-timeout", type=float)
            sub.add_argument("--portfolio-budget", type=float, default=600)
            sub.add_argument("--with-portfolio", action="store_true")
            sub.add_argument("--with-reference", action="store_true")
        if action == "train":
            sub.add_argument("--run-id", action="append")
        if action == "close-interrupted":
            sub.add_argument("--run-id", required=True)
        if action == "inspect":
            sub.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args(argv)
    def progress(event):
        print(json.dumps({k:event.get(k) for k in ("run_id", "stage", "message", "elapsed_s")}), flush=True)
    try:
        if args.command == "register":
            result = register(read_json(args.config), args.output, repo=REPO)
        elif args.command == "public-plan":
            config = public_config(REPO, datasets=args.datasets, budgets=args.budgets, policies=args.policies,
                seeds=args.seeds, include_portfolio=args.with_portfolio, include_reference=args.with_reference,
                portfolio_budget=args.portfolio_budget, trial_timeout_s=args.trial_timeout)
            result = register(config, args.output, repo=REPO)
        elif args.command == "train":
            result = train_registered(args.output, run_ids=args.run_id, progress_callback=progress)
        elif args.command == "seal":
            result = seal(args.output)
        elif args.command == "evaluate":
            result = evaluate_registered(args.output)
        elif args.command == "run":
            register(read_json(args.config), args.output, repo=REPO)
            train_registered(args.output, progress_callback=progress)
            seal(args.output); result = evaluate_registered(args.output)
        elif args.command == "close-interrupted":
            result = close_interrupted(args.output, args.run_id)
        else:
            result = summarize_run(read_json(args.bundle / "report.json"), read_json(args.bundle / "search_trace.json"), read_json(args.bundle / "routing.json"))
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        if isinstance(result, dict) and "plan_sha256" in result:
            print(json.dumps({k: result[k] for k in ("format", "plan_sha256", "seal_sha256", "registered_runs", "completed_outcomes", "variants") if k in result}, indent=2))
        elif isinstance(result, list):
            print(json.dumps([{"run_id": r.get("run_id"), "status": r.get("status"), "model_delivery_status": r.get("model_delivery_status"), "reference_completed": r.get("reference_completed"), "reference_status": r.get("reference_status"), "wall_s": r.get("wall_s")} for r in result], indent=2))
        else:
            print(json.dumps(result, indent=2))
    except (AuditProtocolError, ValueError, OSError) as exc:
        parser.exit(2, f"Audit stopped: {exc}\n")


if __name__ == "__main__":
    main()
