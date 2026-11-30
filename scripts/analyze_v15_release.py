#!/usr/bin/env python3
"""Summarize already-frozen v0.15 results. Never train, select, or open TEST arrays.

Run only after scripts/run_v15_studies.py evaluate has finished all three studies.
The JSON is the single input to the release PDF and its human-readable summary.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "reports/v15_validation"
STUDIES = ("primary", "diagnostics", "wind_budget")
DATASET_ORDER = ("ECGFiveDays", "SwedishLeaf", "CricketX", "SonyAIBORobotSurface2", "Meat", "WindTurbinePower", "NaturalGasPricesSentiment")
INPUTS = {}
ROUNDOFF = 1e-12
MINIMIZE = {"rmse", "mae", "log_loss"}
MAXIMIZE = {"accuracy", "balanced_accuracy", "f1_macro", "roc_auc", "average_precision", "r2", "recall", "precision", "f2"}
TERMINAL_EVALUATIONS = {"complete", "training_failed", "reference_not_completed", "evaluation_failed"}


def read(path):
    path = Path(path)
    raw = path.read_bytes()
    INPUTS[path.relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def higher_is_better(metric):
    require(metric in MINIMIZE | MAXIMIZE, f"Unknown metric direction: {metric}")
    return metric in MAXIMIZE


def reference_met(value, reference, metric):
    if reference is None:
        return None
    return finite(value) and finite(reference) and improvement(value, reference, metric) >= -ROUNDOFF


def unique_index(rows, key, label):
    require(isinstance(rows, list), f"{label} must be a list.")
    result = {row[key]: row for row in rows}
    require(len(result) == len(rows), f"{label} contains duplicate {key} values.")
    return result


def within(folder, relative):
    path = (folder / relative).resolve()
    require(path.is_relative_to(folder.resolve()), "A report path escapes its run directory.")
    return path


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def family(model):
    model = model or {}
    name = {"baseline": "Baseline", "minirocket": "MiniROCKET", "multirocket": "MultiROCKET",
            "hydra": "Hydra", "mr_hydra": "MultiRocket-Hydra", "freshprince": "FreshPRINCE",
            "tsf": "Time Series Forest", "inceptiontime": "InceptionTime", "resnet": "ResNet",
            "ensemble": "Ensemble", "ridge": "Ridge", "logistic": "Logistic regression",
            "rotation_forest": "Rotation Forest", "kernel_ridge": "Kernel ridge",
            "rbf_svm": "RBF SVM", "rbf_svr": "RBF SVR"}.get(model.get("family"), model.get("family", "Unavailable").replace("_", " "))
    view = model.get("representation")
    return name + (f" ({view})" if view else "")


def improvement(new, old, metric):
    if not finite(new) or not finite(old):
        return None
    return new - old if higher_is_better(metric) else old - new


def score(value, metric):
    if value is None:
        return "Not completed"
    return f"{value * 100:.2f}%" if metric == "accuracy" else f"{value:.6g}"


def suite(name, filename, scope, deselected=None, required_tests=()):
    path = BASE / filename
    if not path.exists():
        raise FileNotFoundError(f"Required final validation receipt is missing: {path}")
    raw = path.read_bytes()
    INPUTS[path.relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
    root = ET.fromstring(raw)
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    counts = {k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")}
    passed = counts["tests"] - counts["failures"] - counts["errors"] - counts["skipped"]
    cases = list(root.iter("testcase"))
    successful = {case.get("name") for case in cases if not any(case.find(tag) is not None for tag in ("failure", "error", "skipped"))}
    require(suites and passed > 0 and len(cases) == counts["tests"], f"{filename} has no usable or internally consistent test result.")
    require(counts["failures"] == 0 and counts["errors"] == 0, f"{filename} has failed tests; release verification has not passed.")
    require(set(required_tests) <= successful, f"{filename} lacks a required passing test: {sorted(set(required_tests) - successful)}")
    return {"name": name, "passed": passed,
            "failed": counts["failures"] + counts["errors"], "skipped": counts["skipped"], "deselected": deselected,
            "wall_s": sum(float(s.get("time", 0)) for s in suites), "scope": scope,
            "receipt": path.relative_to(ROOT).as_posix(), "required_tests_passed": list(required_tests)}


def validation_receipts():
    suites = [
        suite("Full regression suite", "full_tests.xml", "Broad regression run before the last affected-file fixes; overlapping suites must not be added.", 11),
        suite("Search policy and core engine", "search_policy_tests.xml", "Final search-policy, resource, eligibility and adapter-contract gate."),
        suite("Six optional backend execution checks", "reference_adapter_tests.xml", "Generated 24 x 32 data; two folds plus full refit and export/reload prediction parity. Reduced training settings, not accuracy evidence."),
        suite("Final audit protocol checks", "final_audit_tests.xml", "Freeze/seal, failed-reference accounting, integrity, uncertainty, and error analysis."),
        suite("Final Studio API checks", "final_studio_tests.xml", "Actual train/export/predict/evaluate/cancel plus interpretation and malformed-input boundaries.",
              required_tests=("test_real_train_export_prediction_evaluation_and_persistence", "test_cancellation_and_single_active_job"))]
    require(suites[2]["passed"] == 6 and suites[2]["skipped"] == 0,
            "The six-adapter execution claim requires six actual passing, unskipped checks.")
    dom = read(BASE / "dom_validation.json")
    require(dom.get("kind") == "dom_workflow_validation" and dom.get("errors") == []
            and isinstance(dom.get("passed"), list) and dom.get("checks", 0) > 0
            and dom["checks"] == len(dom["passed"]), "DOM validation is missing successful checks or contains errors.")
    require(dom.get("uses_recorded_real_api_receipts") is True, "DOM receipt is not linked to the recorded API workflow.")
    launchers = read(BASE / "launcher_validation.json")
    harness = launchers.get("stub_harness", {})
    require(launchers.get("status") == "passed_with_platform_limits" and harness.get("passed", 0) > 0
            and harness["passed"] == len(harness.get("check_outcomes", []))
            and all(c.get("status") == "passed" for c in harness["check_outcomes"]), "Launcher validation did not pass.")
    require(all(launchers.get("additional_checks", {}).get(key, {}).get("status") == "passed"
                for key in ("bash_syntax", "cli_help", "local_documentation_links", "windows_batch_crlf")),
            "A required launcher/documentation check is missing or failed.")
    folder = BASE / "product_workflow"
    inspection, run, predictions, evaluation = (read(folder / name) for name in
        ("inspect.json", "run.json", "predictions_response.json", "evaluation_response.json"))
    require(inspection.get("ready") is True and inspection.get("dataset", {}).get("generated_sample") is True,
            "The recorded API workflow does not identify a reviewed generated example.")
    require(run.get("status") == "complete" and run.get("result", {}).get("score_kind") == "selection_cv",
            "The recorded API training did not complete with a labelled selection-CV result.")
    run_id = run["run_id"]
    prefix = f"/api/runs/{run_id}/"
    require(predictions.get("total_rows", 0) > 0 and "prediction" in predictions.get("columns", [])
            and predictions.get("download_url", "").startswith(prefix), "The recorded API prediction is missing or belongs to another run.")
    require(run["result"].get("downloads", {}).get("model", "").startswith(prefix), "The API model export belongs to another run.")
    overlap = evaluation.get("training_input_overlap")
    require(evaluation.get("model_refitted") is False and finite(evaluation.get("score"))
            and evaluation.get("download_url", "").startswith(prefix), "The recorded API evaluation is incomplete or not frozen.")
    require(overlap == inspection["dataset"].get("rows") and overlap > 0
            and any("match training" in text for text in evaluation.get("warnings", [])),
            "The generated workflow's known training overlap is not reported correctly.")
    return {"suites": suites,
        "api_workflow": {"status": "passed", "receipt": "reports/v15_validation/product_workflow/run.json",
            "receipts": [str((folder / name).relative_to(ROOT)) for name in
                ("inspect.json", "run.json", "predictions_response.json", "evaluation_response.json")],
            "training_input_overlap": overlap,
            "scope": f"Generated homes data. Training-data evaluation correctly warns of {overlap} matching input rows; this is not independent accuracy evidence. Export and cancellation are also covered by the required passing Studio API tests."},
        "dom": dom, "launchers": launchers,
        "specialist_adapters": {"passed": suites[2]["passed"], "skipped": suites[2]["skipped"], "receipt": suites[2]["receipt"],
            "scope": "FreshPRINCE and TSF regression; Hydra, MultiRocket-Hydra, ResNet and InceptionTime classification. Forests use 8 trees, deep models 1 epoch, InceptionTime 1 member, Hydra 4 kernels and 8 groups."},
        "browser_layout_verified": False, "native_windows_verified": False,
        "notes": ["Static layout was inspected and DOM flows checked; a live browser could not be launched in this environment.",
                  "Windows scripts were reviewed but not executed on Windows.", "PySR/Julia was not installed or rerun in this v0.15 runtime; previous support remains optional."]}


def collect_studies():
    all_seals = read(BASE / "all_studies_sealed.json")
    require(len(all_seals.get("studies", [])) == len(STUDIES)
            and set(all_seals["studies"]) == set(STUDIES)
            and set(all_seals.get("seal_hashes", {})) == set(STUDIES)
            and all_seals.get("test_evaluation_begins_after_this_record") is True,
            "All three registered studies must seal before reporting.")
    expected_datasets = {"primary": set(DATASET_ORDER),
        "diagnostics": {"CricketX", "WindTurbinePower", "NaturalGasPricesSentiment"},
        "wind_budget": {"WindTurbinePower"}}
    expected_variants = {
        "primary": {"coverage_first_120s": ("blind_search", "coverage_first", 120, 60, 40)},
        "diagnostics": {"legacy_120s": ("blind_search", "legacy", 120, 60, 40),
            "coverage_first_120s": ("blind_search", "coverage_first", 120, 60, 40),
            "portfolio_360s": ("fixed_portfolio", "fixed_portfolio", 360, 350, 30),
            "reference_architecture_360s": ("reference_reproduction", "fixed_portfolio", 360, 350, 30)},
        "wind_budget": {"coverage_first_120s": ("blind_search", "coverage_first", 120, 180, 200),
            "coverage_first_600s": ("blind_search", "coverage_first", 600, 180, 200)}}
    collected, sealed_times, evaluation_times = [], [], []
    shared_identity, shared_data = None, {}
    for ident in STUDIES:
        folder = BASE / ident
        plan, seal, summary = (read(folder / name) for name in ("protocol.json", "seal.json", "summary.json"))
        marker = read(folder / "evaluation_started.json")
        require(plan.get("plan_sha256") == digest({k: v for k, v in plan.items() if k != "plan_sha256"}),
                f"{ident}: registered protocol identity changed.")
        require(seal.get("seal_sha256") == digest({k: v for k, v in seal.items() if k != "seal_sha256"})
                and seal.get("plan_sha256") == plan["plan_sha256"]
                and seal.get("all_training_finished_before_test") is True,
                f"{ident}: training seal is invalid or belongs to another plan.")
        require(INPUTS[(folder / "seal.json").relative_to(ROOT).as_posix()] == all_seals["seal_hashes"][ident],
                f"{ident}: seal differs from the global pre-evaluation record.")
        require(marker.get("seal_sha256") == seal["seal_sha256"] and marker.get("plan_sha256") == plan["plan_sha256"],
                f"{ident}: evaluation marker belongs to another frozen study.")
        sealed_times.append(datetime.fromisoformat(seal["sealed_at"].replace("Z", "+00:00")))
        evaluation_times.append(datetime.fromisoformat(marker["started_at"].replace("Z", "+00:00")))
        identity = (digest(plan["source_files"]), digest(plan["environment"]))
        if shared_identity is None:
            shared_identity = identity
        require(identity == shared_identity, "Release studies use different frozen backend sources or environments.")
        by_name = unique_index(plan["datasets"], "name", f"{ident} datasets")
        variants = unique_index(plan["variants"], "name", f"{ident} variants")
        jobs = unique_index(plan["jobs"], "run_id", f"{ident} registered jobs")
        sealed = unique_index(seal["runs"], "run_id", f"{ident} sealed runs")
        summary_rows = unique_index(summary["runs"], "run_id", f"{ident} summary outcomes")
        summary_variants = unique_index(summary["variants"], "variant", f"{ident} summary variants")
        require(set(by_name) == expected_datasets[ident] and set(variants) == set(expected_variants[ident])
                and plan.get("seeds") == [42] and plan.get("max_concurrent_runs") == 2,
                f"{ident}: the registered design differs from the release claims.")
        combinations = {(j["dataset"], j["variant"], j["settings"]["seed"]) for j in jobs.values()}
        expected = {(d, v, 42) for d in by_name for v in variants}
        require(combinations == expected and len(jobs) == len(expected), f"{ident}: missing or duplicate declared fits.")
        require(set(sealed) == set(jobs) == set(summary_rows) and set(summary_variants) == set(variants)
                and summary.get("plan_sha256") == plan["plan_sha256"]
                and summary.get("registered_runs") == summary.get("completed_outcomes") == len(jobs),
                f"{ident}: summary or seal does not cover the exact declared job IDs.")
        for dataset in by_name.values():
            data_identity = {key: dataset.get(key) for key in
                ("task", "metric", "input_kind", "split", "group_column", "time_column", "gap", "features", "reference")}
            data_identity.update(train_sha256=dataset["train"]["sha256"], test_sha256=dataset["test"]["sha256"])
            require(dataset["metric"] in {"accuracy", "rmse"}
                    and dataset.get("evidence_class") == "development_re_evaluation"
                    and dataset.get("evaluation_unit") == "unspecified"
                    and dataset.get("input_kind") == "signal_window" and dataset.get("split") == "iid",
                    "The registered dataset boundary differs from the release narrative.")
            if dataset["name"] in shared_data:
                require(shared_data[dataset["name"]] == data_identity, "A repeated dataset has different provenance or evaluation definitions across studies.")
            shared_data[dataset["name"]] = data_identity
        rows, outcomes = [], []
        for job in jobs.values():
            settings = job["settings"]
            expected_role, policy, budget, timeout, cap = expected_variants[ident][job["variant"]]
            require((job["role"], settings["search_policy"], settings["time_budget_s"], settings["trial_timeout_s"], settings["max_trials"])
                    == (expected_role, policy, budget, timeout, cap), f"{job['run_id']}: settings disagree with the declared release comparison.")
            require(settings["folds"] == 3 and settings["selection_tolerance"] == 0
                    and settings["threads_per_trial"] == 1 and settings["memory_limit_mb"] == 3072
                    and settings.get("retain_candidates") is True and settings.get("history_path") is None,
                    f"{job['run_id']}: evaluation/training limits differ from the reported design.")
            run = folder / "runs" / job["run_id"]
            receipt_path = run / "training_receipt.json"
            receipt, result = read(receipt_path), read(run / "evaluation.json")
            require(INPUTS[receipt_path.relative_to(ROOT).as_posix()] == sealed[job["run_id"]]["receipt_sha256"]
                    and receipt.get("artifact_hashes", {}) == sealed[job["run_id"]].get("artifact_hashes", {}),
                    f"{job['run_id']}: sealed training receipt changed.")
            require(receipt.get("status") in {"complete", "failed"} and receipt.get("test_opened") is False
                    and receipt.get("status") == sealed[job["run_id"]]["status"]
                    and receipt.get("plan_sha256") == plan["plan_sha256"] and receipt.get("settings") == settings,
                    f"{job['run_id']}: training receipt violates the frozen boundary.")
            require(all(receipt.get(key) == job[key] and result.get(key) == job[key]
                        for key in ("run_id", "dataset", "variant", "role")), "A result or receipt is joined to the wrong registered job.")
            d = by_name[job["dataset"]]
            require(result.get("plan_sha256") == plan["plan_sha256"] and result.get("seal_sha256") == seal["seal_sha256"]
                    and result.get("selection_changed") is False and result.get("model_refitted") is False
                    and result.get("seed") == settings["seed"] and result.get("metric") == d["metric"]
                    and result.get("status") in TERMINAL_EVALUATIONS, "An evaluation is not an identified terminal outcome of this frozen study.")
            require(all(result.get(key) == value for key, value in summary_rows[job["run_id"]].items()),
                    f"{job['run_id']}: study summary and per-run evaluation disagree.")
            require((result["status"] == "complete" and finite(result.get("score")))
                    or (result["status"] != "complete" and result.get("score") is None), "Evaluation status and finite-score evidence disagree.")
            require(result.get("model_delivery_status") == receipt.get("model_delivery_status", receipt["status"])
                    and result.get("delivered_pipeline") == receipt.get("selected_pipeline")
                    and result.get("reference_completed") == receipt.get("reference_completed"),
                    "Delivered-model or reference-completion identity changed after training.")
            require((receipt["status"] == "failed") == (result["status"] == "training_failed"),
                    "Training failure was hidden or misclassified during evaluation.")
            is_reference = job["role"] == "reference_reproduction"
            if receipt["status"] == "complete" and is_reference and not receipt.get("reference_completed"):
                require(result["status"] == "reference_not_completed", "A baseline fallback was counted as reference completion.")
            if result["status"] == "complete":
                pipeline = result.get("evaluated_pipeline")
                expected_pipeline = receipt.get("selected_pipeline")
                expected_cv = receipt.get("selection_score")
                if is_reference:
                    candidate = receipt.get("reference_candidate") or {}
                    expected_pipeline = {k: candidate.get(k) for k in ("trial", "pipeline_id", "name", "family", "representation", "params", "seed")}
                    expected_cv = candidate.get("score")
                    require(receipt.get("reference_completed") is True
                            and candidate.get("pipeline_id") in set(settings.get("candidate_ids") or []),
                            "A reference score has no completed, TRAIN-frozen requested recipe.")
                require(pipeline and pipeline == expected_pipeline and result.get("selection_score") == expected_cv
                        and result.get("score_source") == ("frozen_requested_reference_candidate" if is_reference else "frozen_delivered_model"),
                        "The evaluated pipeline or score source disagrees with the frozen TRAIN-only choice.")
            else:
                pipeline = None
            comparison = result.get("comparison") or {}
            target = d.get("reference", {}).get("score")
            require(comparison.get("metric") == d["metric"] and comparison.get("reference_score") == target
                    and comparison.get("score") == result.get("score")
                    and comparison.get("reference_met") is reference_met(result.get("score"), target, d["metric"]),
                    "Reference comparison is inconsistent with the registered metric direction or numerical roundoff rule.")
            audit = receipt.get("audit", {})
            report = {}
            if receipt["status"] == "complete":
                report_path = within(run, receipt["bundle"]) / "report.json"
                report = read(report_path)
                require(INPUTS[report_path.relative_to(ROOT).as_posix()] == receipt["artifact_hashes"].get(report_path.relative_to(run).as_posix()),
                        "A source report differs from the sealed training artifact.")
            requested = set(settings.get("candidate_ids") or []) if is_reference else set()
            reference_failures = [item for item in audit.get("failures", {}).get("items", []) if item.get("pipeline_id") in requested]
            row = {"study": ident, "run_id": job["run_id"], "dataset": job["dataset"], "variant": job["variant"],
                "role": job["role"], "seed": settings["seed"], "task": d["task"], "metric": d["metric"],
                "status": result["status"], "score": result.get("score"), "selection_cv": result.get("selection_score"),
                "reference_score": target, "reference_method": "; ".join(d.get("reference", {}).get("methods", [])),
                "reference_met": comparison.get("reference_met"), "selected_model": family(pipeline) if pipeline else "No completed evaluated model",
                "selected_pipeline": pipeline, "delivered_pipeline": result.get("delivered_pipeline"),
                "model_delivery_status": result.get("model_delivery_status"),
                "score_source": result.get("score_source"), "reference_completed": result.get("reference_completed"),
                "reference_status": result.get("reference_status"), "reference_failure_trials": reference_failures,
                "reference_recipe": result.get("reference_recipe"), "elapsed_s": result.get("training_wall_s"),
                "settings": settings, "n_train": receipt.get("n_train"), "n_test": result.get("n_test"),
                "error": result.get("error") or receipt.get("error"), "training_status": receipt["status"],
                "train_sha256": d["train"]["sha256"], "test_sha256": d["test"]["sha256"],
                "reference_source": d.get("reference", {}).get("source"), "search": report.get("search", {}),
                "timeout_seconds": sum(i.get("elapsed_s") or 0 for i in audit.get("failures", {}).get("items", []) if i.get("status") == "timeout"),
                "audit": audit, "selector_regret": result.get("selector_regret", {}),
                "feasible_selector_regret": result.get("feasible_selector_regret", {}), "error_analysis": result.get("errors", {}),
                "overlap": result.get("overlap", {}), "source_id": f"{ident}/{job['run_id']}",
                "source_path": (run / "evaluation.json").relative_to(ROOT).as_posix()}
            completed_candidates = [c for c in result.get("candidates", []) if c.get("status") == "complete" and finite(c.get("score"))]
            row["retained_scored_configurations"] = sum(str(c.get("candidate_id", "")).startswith("trial-") for c in completed_candidates)
            row["retrospective_candidate_reference_met"] = any(reference_met(c["score"], target, d["metric"]) is True for c in completed_candidates)
            row["feasible_retrospective_candidate_reference_met"] = any(reference_met(c["score"], target, d["metric"]) is True
                for c in completed_candidates if c.get("feasible", True))
            row["candidate_evaluation_failures"] = [c for c in result.get("candidates", []) if c.get("status") != "complete"]
            rows.append(row); outcomes.append(result)
        for name, variant in variants.items():
            observed = [r for r in outcomes if r["variant"] == name]
            entry = summary_variants[name]
            expected_counts = {"registered_runs": len(by_name), "evaluated_runs": len(observed),
                "successful_models": sum(r["status"] == "complete" for r in observed),
                "delivered_models": sum(r.get("model_delivery_status") == "complete" for r in observed),
                "reference_denominator": sum(bool(d.get("reference")) for d in by_name.values()),
                "reference_reached": sum(r.get("comparison", {}).get("reference_met") is True for r in observed)}
            require(all(entry.get(key) == value for key, value in expected_counts.items())
                    and entry.get("role") == variant.get("role", "blind_search")
                    and entry.get("all_registered_outcomes_present") is True,
                    f"{ident}/{name}: summary counts exclude or duplicate registered outcomes.")
            expected_completed_references = (sum(r.get("reference_completed") is True for r in observed)
                if variant.get("role") == "reference_reproduction" else None)
            require(entry.get("reference_completed_runs") == expected_completed_references,
                    "A reference completion count includes a fallback or omits a completed requested recipe.")
            denominator = expected_counts["reference_denominator"]
            expected_rate = expected_counts["reference_reached"] / denominator if denominator else None
            require(entry.get("strict_match_or_beat_rate") == expected_rate, "A summary reference rate uses the wrong denominator.")
        rows.sort(key=lambda r: (DATASET_ORDER.index(r["dataset"]),
            {"legacy":0,"coverage_first":1,"fixed_portfolio":2}.get(r["settings"]["search_policy"],3),
            r["settings"]["time_budget_s"], r["variant"]))
        settings = plan["jobs"][0]["settings"]
        collected.append({"id": ident, "label": plan["name"], "budget_s": settings["time_budget_s"] if len(plan["variants"]) == 1 else None,
            "policy": settings["search_policy"] if len(plan["variants"]) == 1 else "multiple", "plan_sha256": plan["plan_sha256"],
            "source_hash": identity[0], "environment_hash": identity[1], "environment": plan["environment"],
            "summary": {"reference_met_count": sum(r["reference_met"] is True for r in rows), "total_tasks": len(rows),
                        "total_tasks_unit": "registered runs, including repeated datasets and reference-informed variants",
                        "aggregate_is_blind_search_rate": False,
                        "distinct_datasets": len(plan["datasets"]), "registered_runs": len(plan["jobs"]),
                        "successful_evaluations": sum(r["status"] == "complete" for r in rows),
                        "unsuccessful_evaluations": sum(r["status"] != "complete" for r in rows)},
            "variants": summary["variants"], "diagnoses": summary["diagnoses"], "paired_comparisons": summary["paired_comparisons"], "rows": rows})
    require(sum(len(s["rows"]) for s in collected) == 21, "The release requires all 21 declared outcomes, including failures.")
    require(max(sealed_times) <= min(evaluation_times), "A study began evaluation before all three training seals existed.")
    return collected


def build():
    INPUTS.clear()
    analyzer_path = Path(__file__).resolve()
    INPUTS[analyzer_path.relative_to(ROOT).as_posix()] = hashlib.sha256(analyzer_path.read_bytes()).hexdigest()
    validation = validation_receipts()
    studies = collect_studies()
    historical_summary = read(ROOT / "reports/v14_validation/public_summary.json")
    historical_plan = read(ROOT / "reports/v14_validation/public_protocol.json")
    published = unique_index(read(ROOT / "reports/v13_fresh/sources/published_comparators.json")["datasets"], "name", "Published comparators")
    historical = unique_index(historical_summary["comparisons"], "dataset", "Historical comparisons")
    historical_data = unique_index(historical_plan["datasets"], "name", "Historical dataset provenance")
    require(historical_summary.get("plan_sha256") == historical_plan.get("plan_sha256"),
            "Historical scores do not belong to the supplied v0.14 protocol.")
    primary = studies[0]
    rows = []
    for row in primary["rows"]:
        old = historical[row["dataset"]]
        previous = historical_data[row["dataset"]]
        publication = published[row["dataset"]]
        require(old["task"] == previous["task"] == publication["task"] == row["task"]
                and old["metric"] == previous["primary_metric"] == publication["metric"] == row["metric"],
                "A historical/publication comparison uses a different task or metric.")
        require(previous["train"]["sha256"] == row["train_sha256"] and previous["test"]["sha256"] == row["test_sha256"],
                "A historical comparison uses different TRAIN or TEST provenance.")
        require(old["published_value"] == previous["published_value"] == publication["published_value"] == row["reference_score"]
                and set(previous["published_models"]) == set(publication["published_models"])
                and row["reference_method"] == "; ".join(publication["published_models"])
                and row["reference_source"] == "doi:" + publication["paper_doi"],
                "Published reference identity differs across the protocol and source tables.")
        require(not finite(old.get("v14_value")) or old.get("evaluation_status") == "complete",
                "A failed historical evaluation has been assigned a comparison score.")
        rows.append({**row, "higher_is_better": higher_is_better(row["metric"]), "v15_score": row["score"],
            "v14_score": old["v14_value"], "v13_score": old["v13_value"],
            "historical_data_identity_verified": True,
            "improvement_vs_v14": improvement(row["score"], old["v14_value"], row["metric"]),
            "improvement_vs_reference": improvement(row["score"], row["reference_score"], row["metric"])})
    total = len(rows)
    reached = sum(r["reference_met"] is True for r in rows)
    historical_reached = sum(reference_met(r["v14_score"], r["reference_score"], r["metric"]) is True for r in rows)
    require(historical_summary.get("task_denominator") == total
            and historical_summary.get("matches_or_exceeds_published_point") == historical_reached,
            "The historical summary denominator or reference count is inconsistent with its per-task scores.")
    improved = sum(r["improvement_vs_v14"] is not None and r["improvement_vs_v14"] > ROUNDOFF for r in rows)
    regressed = sum(r["improvement_vs_v14"] is not None and r["improvement_vs_v14"] < -ROUNDOFF for r in rows)
    tied = sum(r["improvement_vs_v14"] is not None and abs(r["improvement_vs_v14"]) <= ROUNDOFF for r in rows)
    unavailable = [r["dataset"] for r in rows if r["improvement_vs_v14"] is None]
    require(improved + tied + regressed + len(unavailable) == total, "Historical comparisons lost a declared task.")
    cv_measured = [r for r in rows if r["audit"].get("selection", {}).get("selected_is_cv_best") is not None]
    cv_best = sum(r["audit"].get("selection", {}).get("selected_is_cv_best") is True for r in cv_measured)
    regret_measured = [r for r in rows if finite(r["selector_regret"].get("value"))]
    regret_tasks = [r["dataset"] for r in regret_measured if r["selector_regret"]["value"] > ROUNDOFF]
    missed_available = [r["dataset"] for r in rows if r["feasible_retrospective_candidate_reference_met"] and r["reference_met"] is not True]
    full_cv = [r["audit"]["coverage"]["full_cv_unique"] for r in rows if "full_cv_unique" in r["audit"].get("coverage", {})]
    references = [r for s in studies for r in s["rows"] if r["role"] == "reference_reproduction"]
    failed_references = [r for r in references if r["status"] != "complete"]
    timeout_refs = [r for r in failed_references if any(item.get("status") == "timeout" for item in r["reference_failure_trials"])]
    other_refs = [r for r in failed_references if not r["reference_failure_trials"]
                  or any(item.get("status") != "timeout" for item in r["reference_failure_trials"])
                  or r["status"] in {"training_failed", "evaluation_failed"}]
    coverage_text = (f"Among {len(full_cv)} runs with recorded coverage, {min(full_cv)} to {max(full_cv)} distinct full-CV pipelines completed, despite a catalog of 399 templates."
                     if full_cv else "No primary run has recorded full-CV coverage.")
    findings = [f"The fixed two-minute primary runs matched or exceeded {reached} of {total} published point targets. Single-seed development results do not establish consistent reference parity.",
        f"Against the prior v0.14 development results, {improved} tasks improved, {tied} tied, {regressed} regressed and {len(unavailable)} could not be compared because a finite completed score was unavailable. All {total} tasks remain in the declared denominator. Search, candidate recipes and per-trial ceilings changed, so this is not a policy-only causal comparison.",
        f"In {cv_best} of {len(cv_measured)} primary runs with measurable selection evidence ({total} declared), the selected model was the strongest eligible completed TRAIN-CV choice. " + coverage_text,
        f"The frozen retained-candidate audit found a better TEST candidate in {len(regret_tasks)} of {len(regret_measured)} measurable primary runs ({total} declared). That is retrospective selector regret within the scored pool, not an alternative deployable winner."]
    if missed_available:
        findings.append("Reference-level predictions existed among completed eligible primary candidates but were not selected on TRAIN-CV for: " + ", ".join(missed_available) + ".")
    elif reached < total:
        findings.append("For primary tasks missing the target, no successfully scored retained eligible candidate demonstrated reference parity. Unfinished or failed evaluations remain unknown; that finite pool does not establish that the entire catalog lacks capacity.")
    if timeout_refs:
        details = [f"{r['dataset']} (configured ceiling {r['settings']['trial_timeout_s']:g} s)" for r in timeout_refs]
        findings.append("Requested-reference trials have recorded timeouts for " + ", ".join(details)
            + ". Actual allocation is also bounded by the remaining shared budget. This does not show what their completed accuracy would have been; baseline delivery is excluded from reference reproduction scores.")
    if other_refs:
        details = [f"{r['dataset']} ({r['status']}; trial statuses: {', '.join(sorted({str(item.get('status')) for item in r['reference_failure_trials']})) or 'not available'})" for r in other_refs]
        findings.append("Other or unclassified reference failures remain recorded for " + "; ".join(details)
            + ". Their errors are retained in the per-run records, and no timeout cause is inferred.")
    candidate_failures = sum(len(r["candidate_evaluation_failures"]) for r in rows)
    if candidate_failures:
        findings.append(f"{candidate_failures} retained-candidate evaluations failed in the primary study. Their scores are unknown and the retrospective candidate pool is incomplete.")
    out = {"meta": {"version": "0.15.0", "generated_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_complete": True, "all_studies_sealed": True,
        "evaluation_label": "Development re-evaluation on previously exposed public datasets", "seed": 42,
        "source_hash": primary["source_hash"], "environment_hash": primary["environment_hash"], "catalog_templates": 399},
        "summary": {"headline": f"New Studio and auditable search; {reached}/7 primary reference targets reached", "findings": findings,
            "primary_reference_met": reached, "primary_total": total, "v14_reference_met": historical_reached,
            "improved_vs_v14": improved, "tied_vs_v14": tied, "regressed_vs_v14": regressed,
            "unavailable_vs_v14": len(unavailable), "unavailable_vs_v14_tasks": unavailable,
            "primary_cv_selection_measurable": len(cv_measured), "primary_selector_regret_measurable": len(regret_measured),
            "primary_candidate_evaluation_failures": candidate_failures,
            "reference_failures": [{k: r[k] for k in ("dataset", "status", "reference_status", "error", "reference_failure_trials")} for r in failed_references],
            "primary_selected_is_cv_best": cv_best, "primary_selector_regret_tasks": regret_tasks,
            "primary_missed_completed_reference_candidates": missed_available},
        "protocol": {"notes": [
            "21 prespecified fits across three studies. Seven distinct datasets, one seed (42), three TRAIN-only validation folds, strict selection_tolerance=0. All three studies sealed before any v0.15 TEST evaluation.",
            "Primary: coverage_first, 120-second shared budget, 60-second candidate ceiling, 40-trial cap, retained full-CV candidates. The Studio's default Thorough preset is 600 seconds; primary results do not benchmark that default.",
            "Diagnostics: CricketX, WindTurbinePower and NaturalGasPricesSentiment, each with legacy and coverage_first at 120 seconds, a fixed portfolio at 360 seconds and a requested reference architecture at 360 seconds.",
            "Both 360-second diagnostic variants have a 350-second configured candidate ceiling. The fixed portfolio is bounded and may not finish every declared recipe.",
            "Wind budget: 120 versus 600 seconds, 180-second configured candidate ceiling and 200-trial cap. Internal policy allowances depend on the shared budget, so actual per-candidate time changes with it.",
            "Two concurrent jobs maximum, one worker thread per fit and 3,072 MiB sampled process-tree memory ceiling. Startup, JIT compilation and warm caches affect timings; no GPU used.",
            "The diagnostics' repeated coverage_first runs reuse the same dataset, seed and settings. They are not new independent benchmark observations.",
            "The v0.15 legacy variant preserves the older allocation policy within the new implementation; it is not a binary reproduction of v0.14.",
            "Published targets are archived best-method scores on original split 0 (40 classifiers or 21 regressors), not matched-compute competitors. Only scalar scores are available.",
            "Each target is the best archived published result for that task. That retrospective best-method comparison has an advantage over a selector restricted to TRAIN-CV; the target is still reported strictly, without a tolerance band.",
            "No IID row assumption was asserted for the public archives, so the report does not manufacture confidence intervals from possibly dependent rows. One seed cannot establish consistency across training randomness or new tasks."],
            "freeze_notes": ["TRAIN and TEST provenance hashes, fitting source files, environment, settings and selected artifacts are recorded.",
                "Every declared fit must reach a terminal recorded state before a study seals; failed runs remain in denominators.",
                "Post-seal candidate TEST scores diagnose selection and coverage only. The delivered TRAIN-CV winner never changes."],
            "reference_recipe_status": "Matching current adapter defaults. Original publication recipes and training details were not fully reconstructed; exact published reproduction is not established."},
        "primary": {"study_id": "primary", "budget_s": 120, "policy": "coverage_first", "rows": rows}, "studies": studies,
        "validation": validation,
        "evidence": [
            {"path": "reports/v15_validation/release_analysis.json", "purpose": "Consolidated measured results and limitations."},
            {"path": "reports/v15_validation/{primary,diagnostics,wind_budget}/protocol.json", "purpose": "Registered datasets, model search settings, source and environment hashes."},
            {"path": "reports/v15_validation/all_studies_sealed.json", "purpose": "Records all three seals before any TEST evaluation."},
            {"path": "reports/v15_validation/*/runs/*/{training_receipt,evaluation}.json", "purpose": "Per-run fit status, coverage, failures, frozen TEST scores and error analysis."},
            {"path": "reports/v15_validation/*/runs/*/bundle/candidates", "purpose": "Retained completed models and OOF predictions; supplied in the separate audit evidence archive."},
            {"path": "reports/v15_validation/*/runs/*/*predictions.csv", "purpose": "Selected and retained-candidate frozen TEST predictions."},
            {"path": "reports/v15_validation/*.xml", "purpose": "Machine-readable actual test run receipts."},
            {"path": "docs/AUDIT_GUIDE_V15.md", "purpose": "Audit commands, metrics and interpretation boundaries."},
            {"path": "docs/AUDIT_EVIDENCE_LAYOUT_V15.md", "purpose": "Evidence overlay and how to re-register paths on another computer."}],
        "sources": [
            {"id": "classification", "title": "Archived time-series classification bake-off comparison", "doi": "10.1007/s10618-024-01022-1", "url": "https://doi.org/10.1007/s10618-024-01022-1", "note": "Original-split column 0. The versioned comparator table and source hashes are included."},
            {"id": "regression", "title": "Archived time-series extrinsic regression comparison", "doi": "10.1007/s10618-024-01027-w", "url": "https://doi.org/10.1007/s10618-024-01027-w", "note": "Original-split RMSE. Different target units must not be averaged."},
            {"id": "comparators", "title": "Versioned publication score extraction", "url": "", "note": "reports/v13_fresh/sources/published_comparators.json and its hashed original source CSV files."},
            {"id": "v14", "title": "Previous CeSR v0.14 frozen development evaluation", "url": "", "note": "reports/v14_validation/public_summary.json. Two-minute global budget but different candidate ceilings and implementation."}],
        "launch": {"commands": ["Windows: START_CESR_WINDOWS.bat", "Upgrade existing install: UPGRADE_CESR_WINDOWS.bat", "macOS/Linux: bash setup_unix.sh core", "macOS/Linux: bash launch_unix.sh", "Direct launch: python app.py"],
            "notes": ["The interface runs at http://127.0.0.1:8765; keep the terminal open. No frontend build or cloud account is required.",
                "Install optional signal/reference/Hydra/deep/symbolic backends only when wanted. The default setup does not fetch PyTorch, TensorFlow or Julia.",
                "Upload labelled data, describe the prediction, review the interpretation and validation split, then train. Use new unlabelled data for prediction; independent labelled data are evaluated separately.",
                "Downloaded bundles include preprocessing, fitted model, training plan, dependencies and prediction script. Image ZIP support is a small-pixel baseline, not a modern pretrained vision system.",
                "The request interpreter is local and rule-based. Review its visible assumptions; it does not claim unrestricted natural-language understanding."]}}
    return out


def markdown(data):
    lines = ["# CeSR v0.15 - release validation", "", data["summary"]["headline"], "", "## What the measurements show", ""]
    lines += ["- " + x for x in data["summary"]["findings"]]
    lines += ["", "## Primary results", "", "Accuracy is higher-is-better; RMSE is lower-is-better. All seven tasks are development re-evaluations, not fresh blind tasks.", "",
        "| Dataset | Metric | v0.14 | v0.15, 120 s | Published point | Match/beat | Selected model |",
        "|---|---|---:|---:|---:|---|---|"]
    for r in data["primary"]["rows"]:
        lines.append(f"| {r['dataset']} | {r['metric']} | {score(r['v14_score'],r['metric'])} | {score(r['v15_score'],r['metric'])} | {score(r['reference_score'],r['metric'])} | {'Yes' if r['reference_met'] else 'No'} | {r['selected_model']} |")
    lines += ["", "## Diagnostic runs", "", "Requested reference runs evaluate only a frozen requested architecture that completed. Baselines are never counted as a successful reference reproduction.", "",
        "| Study | Dataset | Variant | TEST score | Status | Training seconds |", "|---|---|---|---:|---|---:|"]
    for s in data["studies"][1:]:
        for r in s["rows"]:
            elapsed = '-' if r['elapsed_s'] is None else f"{r['elapsed_s']:.1f}"
            lines.append(f"| {s['id']} | {r['dataset']} | {r['variant']} | {score(r['score'],r['metric'])} | {r['status']} | {elapsed} |")
    failed = [r for s in data["studies"] for r in s["rows"] if r["status"] != "complete"]
    if failed:
        lines += ["", "### Unsuccessful declared evaluations", "", "These outcomes remain in their registered denominators. Model delivery and reference completion are separate.", "",
                  "| Study | Dataset | Variant | Evaluation status | Model delivery | Recorded error |", "|---|---|---|---|---|---|"]
        for r in failed:
            error = str(r.get("error") or "See frozen per-run receipt").replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {r['study']} | {r['dataset']} | {r['variant']} | {r['status']} | {r.get('model_delivery_status')} | {error} |")
    lines += ["", "## Primary search coverage and selection", "", "| Dataset | Full-CV pipelines | Timeouts | CV-best selected | Best retained TEST score | Selector regret |", "|---|---:|---:|---|---:|---:|"]
    for r in data["primary"]["rows"]:
        a=r["audit"]; reg=r["selector_regret"]
        gap = "-" if reg.get("value") is None else f"{reg['value']:.6g}"
        lines.append(f"| {r['dataset']} | {a.get('coverage',{}).get('full_cv_unique','Unknown')} | {a.get('failures',{}).get('timeouts','Unknown')} | {a.get('selection',{}).get('selected_is_cv_best','Unknown')} | {score(reg.get('best_audit_score'),r['metric'])} | {gap} |")
    lines += ["", "Retained TEST-best scores are diagnostic and have a retrospective selection advantage; they were never used to replace deployed winners.", "", "## Error analysis", ""]
    for r in data["primary"]["rows"]:
        e=r["error_analysis"]
        if not e:
            lines.append(f"- {r['dataset']}: no completed frozen evaluation.")
        elif r["task"]=="classification":
            worst=sorted([c for c in e.get("per_class",[]) if c.get("recall") is not None], key=lambda c:c['recall'])[:2]
            detail="; ".join(f"class {c['label']} recall {100*c['recall']:.2f}% ({c['correct']}/{c['support']})" for c in worst)
            lines.append(f"- {r['dataset']}: {e['errors']} errors among {e['n_rows']} examples. {detail}.")
        else:
            lines.append(f"- {r['dataset']}: RMSE {e['rmse']:.6g}, MAE {e['mae']:.6g}, signed bias {e['bias']:.6g}. Worst 10% of examples account for {100*e['worst_decile_squared_error_share']:.2f}% of squared error. {e.get('targets_outside_training_range',{}).get('count','Unknown')} targets lie outside the training target range; that check alone does not establish an extrapolation mechanism.")
    lines += ["", "## Protocol and limitations", ""] + ["- "+x for x in data["protocol"]["notes"]]
    lines += ["- "+data["protocol"]["reference_recipe_status"], "", "## Functional verification", "", "Counts from overlapping suites must not be added.", "", "| Suite | Passed | Failed | Skipped | Scope |", "|---|---:|---:|---:|---|"]
    for s in data["validation"]["suites"]:
        lines.append(f"| {s['name']} | {s['passed']} | {s['failed']} | {s['skipped']} | {s['scope']} |")
    lines += ["", f"DOM workflow checks: {data['validation']['dom']['checks']} passed. Actual API train/export/predict/evaluate/cancel checks passed. No live-browser or native-Windows visual/execution claim is made.", "", "## Sources", ""]
    for s in data["sources"]:
        lines.append(f"- {s['title']}: {s['url'] or s['note']}" + (". "+s['note'] if s['url'] else ""))
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    data = build()
    rendered = markdown(data)
    write(BASE / "release_analysis.json", data)
    (ROOT / "VALIDATION_CESR_V0_15.md").write_text(rendered, encoding="utf-8")
    with (BASE / "primary_scores.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["dataset", "metric", "status", "training_status", "v15_score", "v14_score", "reference_score", "reference_met", "selected_model", "selection_cv", "improvement_vs_v14", "improvement_vs_reference", "error", "source_path"]
        writer=csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore"); writer.writeheader(); writer.writerows(data["primary"]["rows"])
    write(BASE / "release_analysis_inputs.sha256.json", INPUTS)
    print(json.dumps(data["summary"], indent=2))
