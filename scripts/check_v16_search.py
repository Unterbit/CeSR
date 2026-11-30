#!/usr/bin/env python3
"""Frozen held-out checks on two public sklearn tabular datasets.

All eight registered fits finish before any held-out scoring. This is a bounded
single-split development comparison, not published-score reproduction or clinical
validation. The driver refuses source, environment, protocol, or evidence drift.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
DRIVER = Path(__file__).resolve()
VARIANTS = [("v15_30s", "baseline", None, 30, 10, 40),
            ("v16_quick_30s", "current", "quick", 30, 10, 40),
            ("v16_standard_60s", "current", "standard", 60, 20, 80),
            ("v16_deep_120s", "current", "deep", 120, 40, 160)]
BREADTH = {"quick": {"shortlist_size": 16, "anchor_count": 4, "finalists": 3},
           "standard": {"shortlist_size": 32, "anchor_count": 8, "finalists": 5},
           "deep": {"shortlist_size": 64, "anchor_count": 12, "finalists": 8}}
ENV_PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "optuna", "joblib", "psutil",
                "threadpoolctl", "lightgbm", "xgboost", "catboost", "aeon", "sktime", "torch",
                "tensorflow", "tensorflow-cpu", "numba", "pysr", "PyWavelets", "sympy")


class IntegrityError(RuntimeError):
    """Evidence or execution identity differs from the registered study."""


def require(condition, message):
    if not condition:
        raise IntegrityError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def timestamp(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        require(parsed.utcoffset() is not None, "Evidence timestamp has no timezone.")
        return parsed
    except (ValueError, TypeError, AttributeError) as exc:
        raise IntegrityError("Invalid evidence timestamp.") from exc


def sha(path):
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError as exc:
        raise IntegrityError(f"Required evidence file is unavailable: {path}") from exc


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def reject_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def read(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
        require(isinstance(value, dict), f"Expected an evidence object: {path}")
        return value
    except (OSError, ValueError, TypeError) as exc:
        raise IntegrityError(f"Cannot read valid evidence: {path}") from exc


def source_identity(root):
    files = [p for p in (root / "paretosignal").rglob("*.py") if "studio" not in p.relative_to(root / "paretosignal").parts]
    files = sorted(files) + [root / "pyproject.toml"]
    return {p.relative_to(root).as_posix(): sha(p) for p in files}


def environment_identity():
    packages = {}
    for name in ENV_PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": sys.version, "executable": sys.executable, "platform": platform.platform(), "packages": packages}


def verify_sources(plan):
    require(plan.get("driver_sha256") == sha(DRIVER), "Registered study driver changed.")
    require(plan.get("environment") == environment_identity(), "Registered Python or package environment changed.")
    for name, source in plan["sources"].items():
        require(source_identity(Path(source["root"])) == source["files"], f"Registered {name} source changed.")


def validate_plan(output, plan):
    require(plan.get("format") == "cesr-v16-tabular-check-2", "Unsupported study protocol.")
    require(len(plan.get("jobs", [])) == 8 and len(plan.get("datasets", [])) == 2, "The registered denominator must be eight fits on two datasets.")
    cases = {case["id"]: case for case in plan["datasets"]}
    require(set(cases) == {"wisconsin", "diabetes"}, "Unexpected or duplicate registered datasets.")
    designs = {name + "__" + label: {"id": name + "__" + label, "dataset": name, "variant": label,
               "source": source, "depth": depth, "budget_s": budget, "trial_timeout_s": timeout,
               "max_trials": trials, "breadth": BREADTH[depth] if depth else None}
               for name in cases for label, source, depth, budget, timeout, trials in VARIANTS}
    expected = set(designs)
    actual = [job["id"] for job in plan["jobs"]]
    require(len(set(actual)) == 8 and set(actual) == expected, "Registered job identities do not match the declared design.")
    for job in plan["jobs"]:
        require(job == designs[job["id"]], "Registered job differs from its named budget/depth/source design.")
        require(job["source"] in plan["sources"], "Unknown registered source.")
        require(job.get("breadth") == (BREADTH[job["depth"]] if job["depth"] else None), "Registered depth breadth differs from the declared design.")
    run_root = output / "runs"
    if run_root.exists():
        require(all(p.name in expected for p in run_root.iterdir() if p.is_dir()), "Unregistered run directories exist in this study.")


def prepare(output, baseline):
    import numpy as np
    import pandas as pd
    from sklearn.datasets import load_breast_cancer, load_diabetes
    from sklearn.model_selection import train_test_split
    require(not output.exists() or not any(output.iterdir()), "A new study needs an empty output folder; stale evidence cannot be adopted into a new protocol.")
    cases = []
    for name, task, metric, bunch, url in [
        ("wisconsin", "classification", "accuracy", load_breast_cancer(),
         "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html"),
        ("diabetes", "regression", "rmse", load_diabetes(scaled=False),
         "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html")]:
        indices = np.arange(len(bunch.target))
        train, test = train_test_split(indices, test_size=.25, random_state=20261130,
                                      stratify=bunch.target if task == "classification" else None)
        frame = pd.DataFrame(bunch.data, columns=[f"x{i}" for i in range(bunch.data.shape[1])])
        frame["target"] = bunch.target
        folder = output / "data" / name
        folder.mkdir(parents=True, exist_ok=True)
        for label, selected in (("train", train), ("test", test)):
            frame.iloc[selected].to_csv(folder / f"{label}.csv", index=False)
        (folder / "description.txt").write_text(str(bunch.DESCR), encoding="utf-8")
        cases.append({"id": name, "task": task, "metric": metric, "source_url": url,
                      "n_train": len(train), "n_test": len(test), "n_features": bunch.data.shape[1],
                      "train_sha256": sha(folder / "train.csv"), "test_sha256": sha(folder / "test.csv")})
    jobs = [{"id": case["id"] + "__" + label, "dataset": case["id"], "variant": label,
             "source": source, "depth": depth, "budget_s": budget, "trial_timeout_s": timeout,
             "max_trials": trials, "breadth": BREADTH[depth] if depth else None}
            for case in cases for label, source, depth, budget, timeout, trials in VARIANTS]
    plan = {"format": "cesr-v16-tabular-check-2", "registered_at": now(), "seed": 42, "split_seed": 20261130,
            "folds": 3, "jobs": jobs, "datasets": cases, "driver_sha256": sha(DRIVER),
            "sources": {"baseline": {"root": str(baseline), "files": source_identity(baseline)},
                        "current": {"root": str(ROOT), "files": source_identity(ROOT)}},
            "environment": environment_identity(),
            "scope": ["Two public tabular datasets; one train/test split and one fit seed.",
                      "TRAIN only for all routing, feature fitting, tuning and model selection.",
                      "Raw diabetes features: preprocessing fitted within training folds, not global dataset scaling.",
                      "All eight fits sealed before any held-out scoring. No winner replacement using TEST.",
                      "Strict accuracy mode, no symbolic or optional signal backends; one thread per worker, at most two concurrent fits.",
                      "Shortened budgets of 30/60/120 seconds exercise depth profiles; they do not benchmark default 120/600/1800-second UI presets.",
                      "Current-version shortlist/anchor/finalist breadth: quick 16/4/3, standard 32/8/5, deep 64/12/8; baseline retains v0.15 defaults.",
                      "Baseline is the actual v0.15 source. This is not reproduction of any published score.",
                      "Different budgets/depths and implementation changes preclude attribution to one isolated change.",
                      "Ordinary development comparison; no universal superiority or clinical-use claim.",
                      "Ordinary training, process and prediction failures remain in the eight-run denominator. Integrity mismatches halt the study."]}
    validate_plan(output, plan)
    write(output / "protocol.json", plan)
    return plan


def job_settings(plan, job):
    options = {"time_budget_s": job["budget_s"], "trial_timeout_s": job["trial_timeout_s"],
               "max_trials": job["max_trials"], "folds": plan["folds"], "seed": plan["seed"],
               "selection_tolerance": 0, "symbolic": "off", "signal_backends": False,
               "memory_limit_mb": 2048, "threads_per_trial": 1, "history_path": None}
    if job["depth"]:
        options.update(search_depth=job["depth"], selection_mode="accuracy", **job["breadth"])
    return options


def fit_base(output, plan, job):
    return {"job": job, "started_at": now(), "status": "failed", "test_used": False,
            "protocol_sha256": sha(output / "protocol.json"), "driver_sha256": plan["driver_sha256"],
            "source_digest": identity(plan["sources"][job["source"]]["files"]),
            "environment_digest": identity(plan["environment"]), "settings": job_settings(plan, job)}


def fit_one(output, job_id):
    plan = read(output / "protocol.json")
    validate_plan(output, plan)
    verify_sources(plan)
    require(not (output / "seal.json").exists() and not list((output / "runs").glob("*/evaluation.json")), "Training cannot continue after a seal or evaluation exists.")
    job = next(j for j in plan["jobs"] if j["id"] == job_id)
    case = next(c for c in plan["datasets"] if c["id"] == job["dataset"])
    source = Path(plan["sources"][job["source"]]["root"])
    folder = output / "runs" / job_id
    folder.mkdir(parents=True, exist_ok=True)
    require(not (folder / "fit.json").exists(), "A frozen fit already exists for this registered job.")
    train_path = output / "data" / job["dataset"] / "train.csv"
    require(sha(train_path) == case["train_sha256"], "Registered TRAIN changed.")
    receipt = fit_base(output, plan, job)
    start = time.monotonic()
    try:
        sys.path.insert(0, str(source))
        import pandas as pd
        from paretosignal.automl.contracts import SearchSettings, TaskSpec
        from paretosignal.automl.engine import AutoML
        training = pd.read_csv(train_path)
        task = TaskSpec(goal="Predict target from the supplied attributes.", task=case["task"],
                        target="target", input_kind="tabular", split="iid", metric=case["metric"])
        engine = AutoML(task, SearchSettings(**job_settings(plan, job)))
        engine.fit(training.drop(columns="target"), training["target"].to_numpy())
        bundle = engine.save(folder / "bundle")
        receipt.update(status="complete", settings=engine.settings.to_dict(),
                       selected=engine.report_["selected_pipeline"], cv_score=engine.report_["validation_score"],
                       search=engine.report_["search"], selection=engine.report_.get("selection"),
                       model_bytes=engine.report_.get("model_bytes"), latency_ms=engine.report_.get("latency_ms_per_row"),
                       bundle_sha256={p.relative_to(bundle).as_posix(): sha(p) for p in sorted(bundle.rglob("*"))
                                      if p.is_file() and "__pycache__" not in p.parts})
    except IntegrityError:
        raise
    except Exception as exc:
        receipt.update(error=str(exc), traceback=traceback.format_exc())
    verify_sources(plan)
    require(sha(train_path) == case["train_sha256"], "Registered TRAIN changed during fitting.")
    receipt.update(finished_at=now(), wall_s=time.monotonic()-start)
    write(folder / "fit.json", receipt)
    print(json.dumps({"job": job_id, "status": receipt["status"], "wall_s": receipt["wall_s"]}), flush=True)


def validate_fit(output, plan, job, *, expected_sha=None, artifacts=False):
    folder = output / "runs" / job["id"]
    path = folder / "fit.json"
    if expected_sha:
        require(sha(path) == expected_sha, "Frozen fit receipt changed: " + job["id"])
    fit = read(path)
    require(fit.get("job") == job and fit.get("test_used") is False, "Fit does not match its registered TRAIN-only job.")
    require(fit.get("status") in {"complete", "failed"}, "Fit lacks a terminal outcome.")
    require(fit.get("protocol_sha256") == sha(output / "protocol.json"), "Fit protocol identity changed.")
    require(fit.get("driver_sha256") == plan["driver_sha256"], "Fit driver identity changed.")
    require(fit.get("source_digest") == identity(plan["sources"][job["source"]]["files"]), "Fit source identity changed.")
    require(fit.get("environment_digest") == identity(plan["environment"]), "Fit environment identity changed.")
    require(timestamp(fit["finished_at"]) >= timestamp(fit["started_at"]), "Fit timestamps are inconsistent.")
    require(isinstance(fit.get("wall_s"), (int, float)) and math.isfinite(fit["wall_s"]) and fit["wall_s"] >= 0, "Fit wall time is invalid.")
    if fit["status"] == "complete":
        require(isinstance(fit.get("cv_score"), (int, float)) and math.isfinite(fit["cv_score"]), "Completed fit has no finite selection score.")
        require(isinstance(fit.get("selected"), dict) and bool(fit.get("bundle_sha256")), "Completed fit has no selected artifact identity.")
        if artifacts:
            for name, expected in fit["bundle_sha256"].items():
                relative = Path(name)
                require(not relative.is_absolute() and ".." not in relative.parts and "\\" not in name and ":" not in name, "Unsafe frozen artifact path.")
                require(sha(folder / "bundle" / relative) == expected, "Frozen model artifact changed: " + name)
    else:
        require(bool(fit.get("error")), "Failed fit has no recorded failure.")
    return fit


def validate_seal(output, plan):
    validate_plan(output, plan)
    verify_sources(plan)
    seal = read(output / "seal.json")
    require(seal.get("protocol_sha256") == sha(output / "protocol.json"), "Protocol changed after freezing.")
    ids = {job["id"] for job in plan["jobs"]}
    require(seal.get("registered_fits") == 8 and set(seal.get("fit_receipts", {})) == ids, "Seal does not contain every registered fit exactly once.")
    require(seal.get("test_scored_before_seal") is False, "Invalid test boundary in seal.")
    fits = {}
    for job in plan["jobs"]:
        fit = validate_fit(output, plan, job, expected_sha=seal["fit_receipts"][job["id"]], artifacts=True)
        require(timestamp(fit["finished_at"]) <= timestamp(seal["sealed_at"]), "A fit finished after the evaluation barrier.")
        fits[job["id"]] = fit
    return seal, fits


def evaluation_base(output, plan, job, fit):
    case = next(c for c in plan["datasets"] if c["id"] == job["dataset"])
    return {"job": job, "status": "training_failed" if fit["status"] != "complete" else "evaluation_failed",
            "metric": case["metric"], "test_score": None, "selected": fit.get("selected"),
            "cv_score": fit.get("cv_score"), "search": fit.get("search"), "training_wall_s": fit["wall_s"],
            "started_at": now(), "model_refitted": False, "winner_changed": False,
            "protocol_sha256": sha(output / "protocol.json"), "seal_sha256": sha(output / "seal.json"),
            "fit_sha256": sha(output / "runs" / job["id"] / "fit.json"), "test_sha256": case["test_sha256"]}


def evaluate_one(output, job_id):
    plan = read(output / "protocol.json")
    seal, fits = validate_seal(output, plan)  # Entire barrier is checked before reading any TEST rows.
    job = next(j for j in plan["jobs"] if j["id"] == job_id)
    case = next(c for c in plan["datasets"] if c["id"] == job["dataset"])
    folder = output / "runs" / job_id
    require(not (folder / "evaluation.json").exists(), "A terminal evaluation already exists; use run to validate and resume.")
    fit = fits[job_id]
    result = evaluation_base(output, plan, job, fit)
    if fit["status"] == "complete":
        test_path = output / "data" / job["dataset"] / "test.csv"
        require(sha(test_path) == case["test_sha256"], "Registered TEST changed.")
        try:
            sys.path.insert(0, plan["sources"][job["source"]]["root"])
            import numpy as np
            import pandas as pd
            from paretosignal.automl.artifacts import load_bundle
            from sklearn.metrics import accuracy_score, mean_squared_error
            test = pd.read_csv(test_path)
            model = load_bundle(folder / "bundle")
            prediction = model.predict(test.drop(columns="target"))
            score = accuracy_score(test["target"], prediction) if case["metric"] == "accuracy" else np.sqrt(mean_squared_error(test["target"], prediction))
            if not math.isfinite(float(score)):
                raise ValueError("The model produced a non-finite evaluation score.")
            partial = folder / "predictions.csv.partial"
            pd.DataFrame({"actual": test["target"], "prediction": prediction}).to_csv(partial, index=False)
            partial.replace(folder / "predictions.csv")
            result.update(status="complete", test_score=float(score), predictions_sha256=sha(folder / "predictions.csv"))
        except IntegrityError:
            raise
        except Exception as exc:
            result.update(status="evaluation_failed", test_score=None, error=str(exc), traceback=traceback.format_exc())
        require(sha(test_path) == case["test_sha256"], "Registered TEST changed during evaluation.")
    else:
        result["error"] = fit["error"]
    validate_seal(output, plan)
    result["evaluated_at"] = now()
    write(folder / "evaluation.json", result)


def validate_evaluation(output, plan, seal, job, fit):
    row = read(output / "runs" / job["id"] / "evaluation.json")
    expected = evaluation_base(output, plan, job, fit)
    for field in ("job", "metric", "selected", "cv_score", "search", "training_wall_s", "model_refitted", "winner_changed",
                  "protocol_sha256", "seal_sha256", "fit_sha256", "test_sha256"):
        require(row.get(field) == expected[field], f"Evaluation identity mismatch ({field}): {job['id']}")
    require(timestamp(row["started_at"]) >= timestamp(seal["sealed_at"]) and timestamp(row["evaluated_at"]) >= timestamp(row["started_at"]), "Evaluation crossed the freeze boundary.")
    require(row.get("status") in {"complete", "training_failed", "evaluation_failed"}, "Evaluation has no terminal outcome.")
    if row["status"] == "complete":
        require(fit["status"] == "complete" and isinstance(row.get("test_score"), (int, float)) and math.isfinite(row["test_score"]), "Completed evaluation has no finite frozen-model score.")
        require(0 <= row["test_score"] <= 1 if row["metric"] == "accuracy" else row["test_score"] >= 0, "Evaluation score is outside its metric's range.")
        require(sha(output / "runs" / job["id"] / "predictions.csv") == row.get("predictions_sha256"), "Recorded predictions changed.")
    else:
        require(row.get("test_score") is None and bool(row.get("error")), "Failed evaluation must retain its error and a null score.")
        require((row["status"] == "training_failed") == (fit["status"] == "failed"), "Training and evaluation failure statuses disagree.")
    return row


def run_child(command, output, plan, job, environment):
    folder = output / "runs" / job["id"]
    folder.mkdir(parents=True, exist_ok=True)
    started_at, start = now(), time.monotonic()
    error, returncode, timed_out = None, None, False
    env = dict(environment, PYTHONPATH=plan["sources"][job["source"]]["root"])
    timeout = job["budget_s"] + 180 if command == "fit" else 180
    try:
        with (folder / f"{command}.log").open("w") as log:
            process = subprocess.Popen([sys.executable, str(DRIVER), command, "--output", str(output), "--job", job["id"]],
                                       env=env, cwd=plan["sources"][job["source"]]["root"], stdout=log, stderr=log)
            try:
                returncode = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                import psutil
                try:
                    for child in reversed(psutil.Process(process.pid).children(recursive=True)):
                        try:
                            child.kill()
                        except psutil.Error:
                            pass
                except psutil.Error:
                    pass
                process.kill()
                returncode = process.wait()
                error = f"The {command} process exceeded its {timeout}-second outer safety limit."
    except OSError as exc:
        error = f"Could not start or record the {command} process: {exc}"
    verify_sources(plan)
    if returncode == 3:
        raise IntegrityError(f"{command} found an integrity mismatch for {job['id']}; see its log.")
    process_record = {"command": command, "started_at": started_at, "finished_at": now(),
                      "wall_s": time.monotonic()-start, "returncode": returncode, "timed_out": timed_out, "error": error}
    write(folder / f"process_{command}.json", process_record)
    destination = folder / ("fit.json" if command == "fit" else "evaluation.json")
    if not destination.exists():
        message = error or f"The {command} process exited with code {returncode} before recording a terminal outcome; see {command}.log."
        if command == "fit":
            row = fit_base(output, plan, job)
            row.update(started_at=started_at, finished_at=now(), wall_s=process_record["wall_s"], error=message)
        else:
            seal, fits = validate_seal(output, plan)
            row = evaluation_base(output, plan, job, fits[job["id"]])
            row.update(started_at=started_at, evaluated_at=now(), error=message)
        write(destination, row)
    if command == "fit":
        outcome = validate_fit(output, plan, job)
    else:
        seal, fits = validate_seal(output, plan)
        outcome = validate_evaluation(output, plan, seal, job, fits[job["id"]])
    print(command, job["id"], outcome["status"], flush=True)


def summary_record(output, plan, seal, fits, rows):
    require(len(rows) == len(plan["jobs"]) == 8 and {row["job"]["id"] for row in rows} == {job["id"] for job in plan["jobs"]}, "Summary must retain every registered outcome exactly once.")
    return {"completed_at": now(), "registered_runs": len(plan["jobs"]),
            "successful_fits": sum(f["status"] == "complete" for f in fits.values()),
            "successful_evaluations": sum(r["status"] == "complete" for r in rows),
            "failed_evaluations": sum(r["status"] != "complete" for r in rows), "scope": plan["scope"],
            "protocol_sha256": sha(output / "protocol.json"), "seal_sha256": sha(output / "seal.json"),
            "evaluation_sha256": {j["id"]: sha(output / "runs" / j["id"] / "evaluation.json") for j in plan["jobs"]}, "rows": rows}


def orchestrate(output, baseline):
    plan = read(output / "protocol.json") if (output / "protocol.json").exists() else prepare(output, baseline)
    validate_plan(output, plan)
    verify_sources(plan)
    environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    if not (output / "seal.json").exists():
        require(not list((output / "runs").glob("*/evaluation.json")), "Pre-seal evaluation files exist; this study cannot be resumed as untouched.")
        for job in plan["jobs"]:
            if (output / "runs" / job["id"] / "fit.json").exists():
                validate_fit(output, plan, job, artifacts=True)
        pending = [j for j in plan["jobs"] if not (output / "runs" / j["id"] / "fit.json").exists()]
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda job: run_child("fit", output, plan, job, environment), pending))
        verify_sources(plan)
        for job in plan["jobs"]:
            validate_fit(output, plan, job, artifacts=True)
        require(not list((output / "runs").glob("*/evaluation.json")), "Evaluation appeared before the barrier was sealed.")
        write(output / "seal.json", {"sealed_at": now(), "protocol_sha256": sha(output / "protocol.json"),
              "fit_receipts": {j["id"]: sha(output / "runs" / j["id"] / "fit.json") for j in plan["jobs"]},
              "registered_fits": len(plan["jobs"]), "test_scored_before_seal": False})
    seal, fits = validate_seal(output, plan)
    for job in plan["jobs"]:
        if (output / "runs" / job["id"] / "evaluation.json").exists():
            validate_evaluation(output, plan, seal, job, fits[job["id"]])
        else:
            run_child("evaluate", output, plan, job, environment)
    seal, fits = validate_seal(output, plan)
    rows = [validate_evaluation(output, plan, seal, job, fits[job["id"]]) for job in plan["jobs"]]
    write(output / "summary.json", summary_record(output, plan, seal, fits, rows))
    for row in rows:
        print(row["job"]["id"], row["status"], row["test_score"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "fit", "evaluate"])
    parser.add_argument("--output", type=Path, default=ROOT / "reports/v16_validation/search_check")
    parser.add_argument("--baseline", type=Path, default=ROOT.parent / "baseline_v15")
    parser.add_argument("--job")
    args = parser.parse_args()
    args.output = args.output.resolve()
    try:
        if args.command == "run":
            orchestrate(args.output, args.baseline.resolve())
        elif args.command == "fit":
            fit_one(args.output, args.job)
        else:
            evaluate_one(args.output, args.job)
    except IntegrityError as exc:
        parser.exit(3, f"Integrity check failed: {exc}\n")
