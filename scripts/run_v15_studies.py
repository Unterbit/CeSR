#!/usr/bin/env python3
"""Run registered studies with a bounded worker pool; seal all before any evaluation.

Register: python scripts/run_v15_studies.py register
Train:    python scripts/run_v15_studies.py train --workers 2
Evaluate: python scripts/run_v15_studies.py evaluate

The evaluation command seals every study before evaluating any of them. The
driver never selects a deployed model using the diagnostic candidate TEST scores.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout, redirect_stderr
import json
import multiprocessing as mp
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from paretosignal.automl.audit_protocol import register, read_json, train_registered, seal, evaluate_registered, write_json, file_hash

STUDIES = ("primary", "diagnostics", "wind_budget")


def train_one(args):
    output, run_id = args
    logs = Path(output) / "orchestration_logs"
    logs.mkdir(exist_ok=True)
    with (logs / (run_id + ".log")).open("w", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
        receipt = train_registered(output, run_ids=[run_id])[0]
    return {"study": Path(output).name, "run_id": run_id, "status": receipt["status"],
            "wall_s": receipt.get("wall_s"), "selection_score": receipt.get("selection_score"),
            "reference_completed": receipt.get("reference_completed")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["register", "train", "evaluate"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    base = ROOT / "reports/v15_validation"
    outputs = [base / name for name in STUDIES]
    if args.phase == "register":
        for name, output in zip(STUDIES, outputs):
            config = read_json(base / "configs" / (name + ".json"))
            plan = register(config, output, repo=ROOT)
            print(json.dumps({"study": name, "jobs": len(plan["jobs"]), "plan_sha256": plan["plan_sha256"]}), flush=True)
        write_json(base / "orchestration_protocol.json", {"studies": list(STUDIES), "max_concurrent_runs": 2,
            "driver_sha256": file_hash(__file__), "test_rule": "Every study must seal before any study evaluates.",
            "order_seed": 2411})
    elif args.phase == "train":
        if not 1 <= args.workers <= 2:
            parser.error("The registered orchestration ceiling is two concurrent jobs.")
        jobs = []
        for output in outputs:
            plan = read_json(output / "protocol.json")
            if args.workers > plan["max_concurrent_runs"]:
                parser.error("Worker count exceeds a registered study ceiling.")
            jobs.extend((str(output), job["run_id"]) for job in plan["jobs"])
        random.Random(2411).shuffle(jobs)
        start = time.monotonic()
        results = []
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
            futures = {pool.submit(train_one, job): job for job in jobs}
            for future in as_completed(futures):
                row = future.result()
                results.append(row)
                write_json(base / "orchestration_progress.json", {"completed": results, "total": len(jobs),
                           "wall_s": time.monotonic()-start, "test_opened": False})
                print(json.dumps(row), flush=True)
        print(json.dumps({"training_wall_s": time.monotonic()-start, "completed": len(results), "test_opened": False}), flush=True)
    else:
        seals = {output.name: seal(output) for output in outputs}
        write_json(base / "all_studies_sealed.json", {"studies": list(seals),
            "seal_hashes": {output.name: file_hash(output / "seal.json") for output in outputs},
            "test_evaluation_begins_after_this_record": True})
        for output in outputs:
            result = evaluate_registered(output)
            print(json.dumps({"study": output.name, "summary": str(output / "summary.json")}), flush=True)


if __name__ == "__main__":
    main()
