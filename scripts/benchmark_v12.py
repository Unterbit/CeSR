"""Predeclared, train-only selection and post-selection model audit for CeSR.

Four stages deliberately separate protocol registration, training, independent
scoring and aggregation. Test-oracle models are diagnostic and never deployed.
Run from the project root; see --help. Dataset sources are in each source.json.
"""
from __future__ import annotations

import os
# Bounded workers are launched by this script; do not oversubscribe BLAS/Numba.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import concurrent.futures
import contextlib
import hashlib
import importlib
import inspect
import json
import math
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
    confusion_matrix, classification_report, log_loss, roc_auc_score,
    brier_score_loss)
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

DATASETS = ["ItalyPowerDemand", "Earthquakes", "Coffee", "Trace", "Ham", "Herring", "Beef", "Wine"]
SEEDS = [42, 137, 271]
DEFAULT_DATA = ROOT / "benchmark_data" / "v12"
DEFAULT_OUT = ROOT / "reports" / "v12_benchmark"
METRICS = {
    "accuracy": accuracy_score,
    "balanced_accuracy": balanced_accuracy_score,
    "f1_macro": lambda a, b: f1_score(a, b, average="macro", zero_division=0),
}


def clean(value):
    if isinstance(value, dict): return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value): return None
    if isinstance(value, Path): return str(value)
    return value


def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + "\n", encoding="utf8")


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def utc(): return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
def module(version): return importlib.import_module("paretosignal.blind_search" + ("_v11" if version == "v11" else ""))
def source_path(version): return ROOT / "paretosignal" / ("blind_search_v11.py" if version == "v11" else "blind_search.py")


def get_candidates(version, seed):
    m = module(version)
    extra = {"task": "classification"} if "task" in inspect.signature(m.candidates).parameters else {}
    return m.candidates("signal_window", seed=seed, include_rocket=True, **extra)


def read_ts(path):
    # The original reader is sufficient for the equal-length univariate suite.
    return module("v11").read_data(path)[:2]


def candidate_inventory(version, seed):
    return [{"name": name, "estimator": repr(est)} for name, est in get_candidates(version, seed)]


def register(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    target = out / "protocol.json"
    if target.exists(): raise FileExistsError("Protocol exists; do not overwrite a registered benchmark")
    data = Path(args.data)
    records = []
    for dataset in DATASETS:
        d = data / dataset
        source = json.loads((d / "source.json").read_text())
        X, y = read_ts(d / f"{dataset}_TRAIN.ts")
        records.append({"dataset": dataset, "role": source["role"], "train_rows": len(y),
            "features": X.shape[1], "train_classes": dict(zip(*np.unique(y, return_counts=True))),
            "train_sha256": sha(d / f"{dataset}_TRAIN.ts"),
            "test_sha256": sha(d / f"{dataset}_TEST.ts"), "source": source})
    protocol = {
        "registered_utc": utc(), "datasets": records, "seeds": SEEDS, "primary_seed": 42,
        "seed_policy": "Seed42 is the primary published comparison; seeds137/271 quantify stability, never select the best test seed.",
        "folds": 5, "repeats": 2, "versions": ["v11", "v12"],
        "primary_selection_metric": "accuracy",
        "secondary_selection_metrics": ["balanced_accuracy", "f1_macro"],
        "secondary_policy": "v12 mean repeat-pooled OOF metric; v11 mean fold metric. Then fold standard deviation and stable candidate name; no test input.",
        "independent_test_policy": "Official archive train/test partitions. All model and policy choices fixed before test evaluation; test oracle for audit only.",
        "scope": "Bounded candidate audit; fresh means unused in recorded local development, not private or globally unseen.",
        "bootstrap_replicates": 5000, "bootstrap_seed": 1701,
        "code_sha256": {v: sha(source_path(v)) for v in ["v11", "v12"]},
        "supporting_code_sha256": {str(p.relative_to(ROOT)):sha(p) for p in [ROOT/"paretosignal"/"blind_models.py",ROOT/"paretosignal"/"features.py"]},
        "candidate_inventories": {v: candidate_inventory(v, 42) for v in ["v11", "v12"]},
        "data_directory": str(data.resolve()),
    }
    dump(target, protocol)
    print(json.dumps({"registered": str(target), "sha256": sha(target), "datasets": DATASETS, "seeds": SEEDS}))


def verify_protocol(out, version=None):
    path = Path(out) / "protocol.json"
    p = json.loads(path.read_text())
    for v in ([version] if version else p["versions"]):
        if sha(source_path(v)) != p["code_sha256"][v]:
            raise ValueError(f"{v} source changed after protocol registration")
    for relative, expected in p.get("supporting_code_sha256", {}).items():
        if sha(ROOT/relative) != expected: raise ValueError(f"Supporting model code changed: {relative}")
    return p


def cv_metrics(rows, version="v12"):
    records = []
    if rows.empty: return records
    rows = rows.copy()
    rows["truth"] = rows["truth"].astype(str); rows["prediction"] = rows["prediction"].astype(str)
    for candidate, g in rows.groupby("candidate", sort=False):
        entry = {"candidate": candidate}
        for metric, scorer in METRICS.items():
            values = [float(scorer(h["truth"], h["prediction"])) for _, h in g.groupby(["repeat", "fold"])]
            repeat_values = [float(scorer(h["truth"], h["prediction"])) for _, h in g.groupby("repeat")]
            entry["mean_" + metric] = float(np.mean(repeat_values if version == "v12" else values))
            entry["repeat_" + metric] = repeat_values
            entry["std_" + metric] = float(np.std(values))
            entry["folds_" + metric] = values
        records.append(entry)
    return records


def train_one(payload):
    out, data, dataset, seed, version = payload
    dest = Path(out) / dataset / f"seed_{seed}" / version
    if (dest / "train_complete.json").exists(): return {"status": "already_complete", "dataset": dataset, "seed": seed, "version": version}
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "train.log").open("w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log), threadpool_limits(limits=1):
        try:
            protocol = verify_protocol(out, version)
            registered = next(r for r in protocol["datasets"] if r["dataset"] == dataset)
            if sha(Path(data)/dataset/f"{dataset}_TRAIN.ts") != registered["train_sha256"]: raise ValueError("Training data differ from registered protocol")
            X, y = read_ts(Path(data) / dataset / f"{dataset}_TRAIN.ts")
            models = get_candidates(version, seed)
            m = module(version); extra = {}
            if "task" in inspect.signature(m.fit_search).parameters: extra["task"] = "classification"
            start = time.perf_counter()
            estimator, report, rows = m.fit_search(X, y, kind="signal_window", metric="accuracy", folds=protocol["folds"], repeats=protocol["repeats"], seed=seed, include_rocket=True, **extra)
            elapsed = time.perf_counter() - start
            rows.to_csv(dest / "cv_predictions.csv.gz", index=False, compression="gzip")
            summaries = cv_metrics(rows, version)
            rank_names = {r["candidate"] for r in report["ranking"]}
            summaries = [r for r in summaries if r["candidate"] in rank_names]
            selected = {"accuracy": report["selected"]}
            for metric in ["balanced_accuracy", "f1_macro"]:
                selected[metric] = sorted(summaries, key=lambda r: (-r["mean_" + metric], r["std_" + metric], r["candidate"]))[0]["candidate"]
            report["benchmark_cv_metrics"] = summaries
            report["benchmark_selected_policies"] = selected
            report["benchmark_train_wall_seconds"] = elapsed
            report["benchmark_source_sha256"] = protocol["code_sha256"][version]
            report["benchmark_protocol_sha256"] = sha(Path(out) / "protocol.json")
            report["benchmark_trained_utc"] = utc()
            report["benchmark_candidate_inventory"] = candidate_inventory(version, seed)
            dump(dest / "search.json", report)
            pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("folds_")} for r in summaries]).to_csv(dest / "cv_metrics.csv", index=False)
            # A compact frozen chosen model is retained; audit refits are deterministic.
            joblib.dump({"estimator": estimator, "selected": report["selected"], "source_sha256": protocol["code_sha256"][version], "train_sha256": sha(Path(data) / dataset / f"{dataset}_TRAIN.ts"), "feature_names": [f"sample_{i}" for i in range(X.shape[1])], "training_groups": None, "training_row_sha256": module("v12").row_fingerprints(X), "train_rows": int(len(y)), "task": "classification", "metric": "accuracy", "split": "stratified", "version": "0.11.0" if version=="v11" else "0.12.0"}, dest / "model.joblib", compress=3)
            done = {"dataset": dataset, "seed": seed, "version": version, "completed_utc": utc(), "selected": selected, "wall_seconds": elapsed, "candidate_successes": len(report["ranking"]), "candidate_failures": report.get("failed_candidates", [])}
            dump(dest / "train_complete.json", done)
            return done
        except Exception as exc:
            err = {"dataset": dataset, "seed": seed, "version": version, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
            dump(dest / "train_failure.json", err)
            return err


def wilson(correct, n):
    z = 1.959963984540054; p = correct / n; den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z / den * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [float(centre - half), float(centre + half)]


def metrics(y, prediction, estimator=None, X=None):
    y = np.asarray(y).astype(str); prediction = np.asarray(prediction).astype(str)
    labels = np.unique(np.concatenate([y, prediction]))
    result = {k: float(f(y, prediction)) for k, f in METRICS.items()}
    result.update({"n": len(y), "correct": int(np.sum(y == prediction)), "accuracy_wilson_95": wilson(int(np.sum(y == prediction)), len(y)),
        "labels": labels.tolist(), "confusion_matrix": confusion_matrix(y, prediction, labels=labels).tolist(),
        "classification_report": classification_report(y, prediction, labels=labels, output_dict=True, zero_division=0),
        "unpredicted_classes": [str(c) for c in np.unique(y) if not np.any(prediction == c)]})
    probability = None
    if estimator is not None:
        try:
            classes = np.asarray(estimator.classes_).astype(str)
            if hasattr(estimator, "predict_proba"):
                probability = np.asarray(estimator.predict_proba(X), dtype=float)
                if probability.shape == (len(y), len(classes)) and len(np.unique(classes)) == len(classes) and np.isfinite(probability).all() and np.all((probability>=0)&(probability<=1)) and np.allclose(probability.sum(axis=1), 1):
                    result["log_loss"] = float(log_loss(y, probability, labels=classes))
                    if len(classes) == 2:
                        binary = (y == classes[1]).astype(int)
                        result["roc_auc"] = float(roc_auc_score(binary, probability[:, 1]))
                        result["brier_score"] = float(brier_score_loss(binary, probability[:, 1]))
                    else:
                        result["roc_auc_ovr_macro"] = float(roc_auc_score(y, probability, labels=classes, multi_class="ovr", average="macro"))
                else: probability = None
            elif hasattr(estimator, "decision_function") and len(classes) == 2:
                decision = np.asarray(estimator.decision_function(X))
                if decision.ndim == 1:
                    result["roc_auc"] = float(roc_auc_score((y == classes[1]).astype(int), decision))
                    result["probability_note"] = "AUC uses decision scores; log loss and Brier are unavailable without calibrated probabilities."
        except Exception as exc:
            probability = None
            result["probability_metrics_unavailable"] = f"{type(exc).__name__}: {exc}"
    return result, probability


def paired(y, a, b, seed=1701, replicates=5000):
    arrays=[np.asarray(v) for v in (y,a,b)]
    if any(v.ndim!=1 or len(v)==0 or pd.isna(v).any() for v in arrays) or len({len(v) for v in arrays})!=1: raise ValueError("Paired comparison requires aligned nonempty one-dimensional arrays without missing values")
    y,a,b=[v.astype(str) for v in arrays]
    delta = (a == y).astype(float) - (b == y).astype(float)
    rng = np.random.default_rng(seed)
    # A bounded batch avoids a replicate x huge-test matrix.
    boot = np.concatenate([delta[rng.integers(0, len(y), size=(min(250, replicates-i), len(y)))].mean(axis=1) for i in range(0, replicates, 250)])
    wins = int(np.sum((a == y) & (b != y))); losses = int(np.sum((a != y) & (b == y)))
    class_deltas=[delta[y==c] for c in np.unique(y)]
    ba_boot=np.zeros(replicates)
    for d in class_deltas:
        ba_boot += np.concatenate([d[rng.integers(0,len(d),size=(min(250,replicates-i),len(d)))].mean(axis=1) for i in range(0,replicates,250)])/len(class_deltas)
    return {"accuracy_difference": float(delta.mean()), "paired_bootstrap_95": np.quantile(boot, [.025, .975]).tolist(),
        "balanced_accuracy_difference":float(np.mean([d.mean() for d in class_deltas])), "stratified_balanced_accuracy_bootstrap_95":np.quantile(ba_boot,[.025,.975]).tolist(),
        "a_correct_b_wrong": wins, "a_wrong_b_correct": losses,
        "mcnemar_exact_p_two_sided": float(binomtest(wins, wins + losses, p=.5).pvalue) if wins + losses else 1.,
        "method": "Paired row bootstrap, conditional on these fitted models and this official test; does not model training-set uncertainty or clustered dependence. Unadjusted exploratory p-value."}


def evaluate_one(payload):
    out, data, dataset, seed, version = payload
    dest = Path(out) / dataset / f"seed_{seed}" / version
    if (dest / "evaluation.json").exists(): return {"status": "already_complete", "dataset": dataset, "seed": seed, "version": version}
    with (dest / "evaluate.log").open("w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log), threadpool_limits(limits=1):
        try:
            protocol = verify_protocol(out, version)
            report = json.loads((dest / "search.json").read_text())
            registered = next(r for r in protocol["datasets"] if r["dataset"] == dataset)
            if sha(Path(data)/dataset/f"{dataset}_TRAIN.ts") != registered["train_sha256"]: raise ValueError("Training data differ from registered protocol")
            if report["benchmark_protocol_sha256"] != sha(Path(out) / "protocol.json"): raise ValueError("Protocol mismatch")
            X, y = read_ts(Path(data) / dataset / f"{dataset}_TRAIN.ts")
            frozen = joblib.load(dest / "model.joblib")
            if frozen["selected"] != report["selected"] or frozen["source_sha256"] != protocol["code_sha256"][version]: raise ValueError("Frozen artifact selection/source metadata mismatch")
            if frozen["train_sha256"] != sha(Path(data) / dataset / f"{dataset}_TRAIN.ts"): raise ValueError("Training data changed")
            eligible = {r["candidate"] for r in report["ranking"]}
            fitted = {}; failures = []; timings = {}
            # Crucially, test labels and features are not read until every audit
            # estimator has been refitted to the same full training partition.
            for name, estimator in get_candidates(version, seed):
                if name not in eligible: continue
                start = time.perf_counter()
                try:
                    fitted[name] = frozen["estimator"] if name == report["selected"] else clone(estimator).fit(X, y)
                    timings[name] = None if name == report["selected"] else time.perf_counter() - start
                except Exception as exc:
                    failures.append({"candidate": name, "phase": "full_training_refit", "error": f"{type(exc).__name__}: {exc}"})
            # Published archive ED comparator: one neighbour on the distributed
            # feature values; no fitting or tuning decisions depend on test.
            ed = KNeighborsClassifier(n_neighbors=1, metric="euclidean").fit(X, y)
            scaler = StandardScaler().fit(X)
            novelty = NearestNeighbors(n_neighbors=1).fit(scaler.transform(X))
            Xt, yt = read_ts(Path(data) / dataset / f"{dataset}_TEST.ts")
            rec = next(r for r in protocol["datasets"] if r["dataset"] == dataset)
            if sha(Path(data) / dataset / f"{dataset}_TEST.ts") != rec["test_sha256"]: raise ValueError("Test file changed")
            predictions = pd.DataFrame({"row": np.arange(len(yt)), "truth": yt})
            scores = []; probability_frames = []
            for name, estimator in fitted.items():
                start = time.perf_counter()
                try:
                    prediction = estimator.predict(Xt)
                    score, probabilities = metrics(yt, prediction, estimator, Xt)
                    score.update({"candidate": name, "refit_wall_seconds": timings[name], "reused_frozen_selected_model": name == report["selected"], "predict_and_metrics_wall_seconds": time.perf_counter() - start})
                    scores.append(score); predictions[name] = prediction
                    if probabilities is not None:
                        pf = pd.DataFrame(probabilities, columns=[str(c) for c in estimator.classes_]); pf.insert(0,"candidate",name);pf.insert(1,"row",np.arange(len(yt)))
                        probability_frames.append(pf)
                except Exception as exc:
                    failures.append({"candidate": name, "phase": "test_prediction", "error": f"{type(exc).__name__}: {exc}"})
            ed_prediction = ed.predict(Xt); ed_metrics, _ = metrics(yt, ed_prediction)
            predictions["reference_1nn_euclidean"] = ed_prediction
            majority = np.unique(y, return_counts=True); majority_class = majority[0][np.argmax(majority[1])]
            predictions["training_majority"] = majority_class
            majority_metrics, _ = metrics(yt, np.full(len(yt), majority_class))
            if not scores:
                failed_result={"dataset":dataset,"seed":seed,"version":version,"status":"failed_no_audit_candidates","failed_candidates_search":report.get("failed_candidates",[]),"failed_candidates_audit":failures,"frozen_policy_candidates":report["benchmark_selected_policies"],"note":"No test-based model fallback was performed."}
                dump(dest/"evaluation_failure.json",failed_result)
                return failed_result
            all_scores = {r["candidate"]: r for r in scores}
            selected_policies = report["benchmark_selected_policies"]
            policies = {}
            for metric, name in selected_policies.items():
                if name not in all_scores:
                    policies[metric] = {"candidate": name, "error": "Frozen policy candidate failed refit or evaluation; no test-based fallback"}; continue
                oracle = max(scores, key=lambda r: r[metric])
                policies[metric] = {"candidate": name, "metrics": all_scores[name], "test_oracle_candidate": oracle["candidate"], "test_oracle_score": oracle[metric],
                    "selection_regret": max(0., oracle[metric] - all_scores[name][metric]),
                    "tied_test_best": bool(np.isclose(oracle[metric], all_scores[name][metric],atol=1e-12,rtol=0)),
                    "within_one_percentage_point": bool(oracle[metric] - all_scores[name][metric] <= .010000000001),
                    "test_rank_min": 1 + sum(r[metric] > all_scores[name][metric] + 1e-12 for r in scores),
                    "versus_refit_1nn_ed": paired(yt, predictions[name], ed_prediction, replicates=protocol["bootstrap_replicates"])}
            accuracy_name = selected_policies["accuracy"]
            distance = novelty.kneighbors(scaler.transform(Xt), return_distance=True)[0][:,0]
            predictions["nearest_training_standardized_distance"] = distance
            candidates_available = [r["candidate"] for r in scores]
            errors = np.column_stack([predictions[n].astype(str).to_numpy() != np.asarray(yt).astype(str) for n in candidates_available])
            predictions["candidate_error_fraction"] = errors.mean(axis=1)
            selected_available = accuracy_name in predictions
            predictions["selected_correct"] = (predictions[accuracy_name].astype(str) == predictions["truth"].astype(str)) if selected_available else pd.Series([pd.NA]*len(yt),dtype="boolean")
            predictions.to_csv(dest / "test_predictions.csv.gz", index=False, compression="gzip")
            if probability_frames: pd.concat(probability_frames).to_csv(dest / "test_probabilities.csv.gz", index=False, compression="gzip")
            cv = {r["candidate"]: r for r in report["benchmark_cv_metrics"]}
            flat = []
            for r in scores:
                flat.append({"candidate": r["candidate"], **{k:r[k] for k in METRICS},
                    **{"cv_" + k: cv[r["candidate"]]["mean_" + k] for k in METRICS},
                    "refit_seconds": r["refit_wall_seconds"], "predict_and_metrics_seconds": r["predict_and_metrics_wall_seconds"], "selected_accuracy": r["candidate"] == accuracy_name})
            pd.DataFrame(flat).to_csv(dest / "candidate_test_metrics.csv", index=False)
            correlations = {}
            for metric in METRICS:
                a = [cv[r["candidate"]]["mean_" + metric] for r in scores]; b = [r[metric] for r in scores]
                correlations[metric] = float(spearmanr(a,b).statistic) if np.std(a)>0 and np.std(b)>0 else None
            correctness = predictions["selected_correct"].fillna(False).to_numpy(dtype=bool)
            error_slices = {"nearest_training_distance_correct_mean": float(np.mean(distance[correctness])) if correctness.any() else None,
                "nearest_training_distance_error_mean": float(np.mean(distance[~correctness])) if selected_available and (~correctness).any() else None,
                "errors_shared_by_every_candidate": int(np.all(errors, axis=1).sum()),
                "rows_any_candidate_correct": int(np.any(~errors, axis=1).sum()),
                "note": "Exploratory diagnostic on held-out errors; never used to revise the selected model."}
            result = {"dataset": dataset, "role": rec["role"], "seed": seed, "version": version, "evaluated_utc": utc(),
                "train_rows": len(y), "test_rows": len(yt), "features": X.shape[1],
                "primary_metric": "accuracy", "policies": policies, "candidate_metrics": scores,
                "failed_candidates_search": report.get("failed_candidates", []), "failed_candidates_audit": failures,
                "audit_scope": "Empirical best among prespecified successfully searched and refitted candidates; test oracle is optimistic and diagnostic, never a new model selection.",
                "reference_1nn_euclidean": ed_metrics, "training_majority": majority_metrics,
                "cv_test_rank_spearman": correlations, "error_slices": error_slices,
                "train_wall_seconds": report["benchmark_train_wall_seconds"], "candidate_refit_seconds": sum(v for v in timings.values() if v is not None),
                "selected_final_refit_seconds": report.get("final_refit_seconds"),
                "protocol_sha256": sha(Path(out)/"protocol.json"), "code_sha256": protocol["code_sha256"][version],
                "train_sha256": rec["train_sha256"], "test_sha256": rec["test_sha256"]}
            dump(dest / "evaluation.json", result)
            return {"dataset": dataset, "seed": seed, "version": version, "accuracy": policies["accuracy"].get("metrics", {}).get("accuracy"), "selection_regret": policies["accuracy"].get("selection_regret")}
        except Exception as exc:
            err = {"dataset": dataset, "seed": seed, "version": version, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
            dump(dest / "evaluation_failure.json", err)
            return err


def claimed_evaluate_one(job):
    out,data,dataset,seed,version=job
    dest=Path(out)/dataset/f'seed_{seed}'/version
    lock=dest/'.evaluate.lock';started=time.monotonic()
    while True:
        if (dest/'evaluation.json').exists():return {'dataset':dataset,'seed':seed,'version':version,'status':'already_evaluated'}
        try:
            fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);break
        except FileExistsError:
            if (dest/'evaluation_failure.json').exists():return {'dataset':dataset,'seed':seed,'version':version,'status':'other_evaluation_failed'}
            if time.monotonic()-started>1200:raise TimeoutError(f'Another evaluation still holds the claim: {dataset}/{seed}/{version}')
            time.sleep(1)
    try:
        with os.fdopen(fd,'w') as f:json.dump({'dataset':dataset,'seed':seed,'version':version,'started_utc':utc()},f)
        return evaluate_one(job)
    finally:lock.unlink(missing_ok=True)


def aggregate(args):
    out = Path(args.out); protocol = verify_protocol(out)
    published_path=out/"published_sources.json"
    published={r["name"]:r for r in json.loads(published_path.read_text()).get("datasets",[])} if published_path.exists() else {}
    rows = []; candidates = []; paired_comparisons = []
    for dataset in DATASETS:
        for seed in SEEDS:
            paired_versions = {}
            for version in ["v11", "v12"]:
                dest = out / dataset / f"seed_{seed}" / version
                if not (dest / "evaluation.json").exists(): continue
                ev = json.loads((dest / "evaluation.json").read_text()); paired_versions[version] = ev
                for policy, selected in ev["policies"].items():
                    if "metrics" not in selected: continue
                    row = {"dataset": dataset, "role": ev["role"], "seed": seed, "version": version, "policy": policy,
                        "selected": selected["candidate"], **{k:selected["metrics"][k] for k in METRICS},
                        "test_oracle": selected["test_oracle_candidate"], "oracle_score": selected["test_oracle_score"], "selection_regret": selected["selection_regret"],
                        "tied_test_best": selected["tied_test_best"], "within_one_percentage_point": selected["within_one_percentage_point"],
                        "test_rank": selected["test_rank_min"], "train_wall_seconds": ev["train_wall_seconds"],
                        "train_rows": ev["train_rows"], "test_rows": ev["test_rows"], "features": ev["features"],
                        "search_failures": len(ev["failed_candidates_search"]), "audit_failures": len(ev["failed_candidates_audit"]),
                        "one_nn_ed_accuracy": ev["reference_1nn_euclidean"]["accuracy"], "majority_accuracy": ev["training_majority"]["accuracy"]}
                    train_counts=list(next(r for r in protocol["datasets"] if r["dataset"]==dataset)["train_classes"].values())
                    auto_metric="balanced_accuracy" if version=="v12" and max(train_counts)/min(train_counts)>=1.5 else "accuracy"
                    row["default_auto_metric"]=auto_metric;row["is_default_auto_policy"]=policy==auto_metric
                    pub=published.get(dataset,{})
                    for field in ["published_primary_accuracy","strong_reference_accuracy","sensors2026_best_accuracy","ucr_ed_accuracy"]:
                        if field in pub:
                            row[field]=pub[field];row["difference_vs_"+field]=row["accuracy"]-pub[field]
                    if "published_primary_accuracy" in pub:
                        reference=pub["published_primary_accuracy"];row["published_primary_models"]="; ".join(pub.get("published_primary_models",[]))
                        if policy=="accuracy":
                            row["published_shortfall"]=max(0.,reference-row["accuracy"])
                            row["bounded_pool_shortfall"]=max(0.,reference-row["oracle_score"])
                            row["selection_part_of_shortfall"]=min(row["published_shortfall"],row["selection_regret"])
                            row["audit_outcome"]=("meets_published_point" if row["accuracy"]>=reference-1e-12 else "candidate_available_but_not_selected" if row["oracle_score"]>=reference-1e-12 else "bounded_pool_below_published_point")
                    rows.append(row)
                c = pd.read_csv(dest / "candidate_test_metrics.csv"); c.insert(0,"dataset",dataset); c.insert(1,"seed",seed);c.insert(2,"version",version); candidates.append(c)
            if len(paired_versions) == 2:
                p11 = pd.read_csv(out/dataset/f"seed_{seed}"/"v11"/"test_predictions.csv.gz",dtype={"truth":str})
                p12 = pd.read_csv(out/dataset/f"seed_{seed}"/"v12"/"test_predictions.csv.gz",dtype={"truth":str})
                if p11.row.duplicated().any() or p12.row.duplicated().any(): raise ValueError("Duplicate held-out row IDs")
                p11=p11.sort_values("row").reset_index(drop=True);p12=p12.sort_values("row").reset_index(drop=True)
                if not np.array_equal(p11.row.to_numpy(),p12.row.to_numpy()) or not np.array_equal(p11.truth.to_numpy(),p12.truth.to_numpy()): raise ValueError("Paired comparison requires identical row IDs and labels")
                for policy in METRICS:
                    if any("metrics" not in paired_versions[v]["policies"][policy] for v in ["v11","v12"]): continue
                    a = paired_versions["v12"]["policies"][policy]["candidate"]
                    b = paired_versions["v11"]["policies"][policy]["candidate"]
                    result = paired(p12.truth, p12[a], p11[b], replicates=protocol["bootstrap_replicates"])
                    paired_comparisons.append({"dataset":dataset,"seed":seed,"policy":policy,"v12_candidate":a,"v11_candidate":b,**result})
    frame = pd.DataFrame(rows)
    if not frame.empty:
        grouped=frame.groupby(["dataset","seed","policy"])["oracle_score"]
        frame["combined_pool_oracle_score"]=grouped.transform("max")
        frame["both_versions_audited"]=frame.groupby(["dataset","seed","policy"])["version"].transform("nunique")==2
        frame["combined_pool_regret"]=[max(0.,r["combined_pool_oracle_score"]-r[r["policy"]]) if r["both_versions_audited"] else np.nan for r in frame.to_dict("records")]
    frame.to_csv(out / "summary.csv", index=False)
    if not frame.empty:
        frame[frame["is_default_auto_policy"]].to_csv(out/"default_auto_summary.csv",index=False)
        frame[(frame.policy=="accuracy")&(frame.seed==protocol["primary_seed"])].to_csv(out/"primary_seed42_summary.csv",index=False)
    if candidates: pd.concat(candidates).to_csv(out / "all_candidate_metrics.csv", index=False)
    dump(out/"paired_version_comparisons.json", paired_comparisons)
    stability = []
    if not frame.empty:
        for (dataset,version,policy), group in frame.groupby(["dataset","version","policy"]):
            stability.append({"dataset":dataset,"version":version,"policy":policy,"seeds_completed":len(group),
                "selected_counts":group.selected.value_counts().to_dict(),"mean_accuracy":group.accuracy.mean(),
                "min_accuracy":group.accuracy.min(),"max_accuracy":group.accuracy.max(),
                "mean_balanced_accuracy":group.balanced_accuracy.mean(),"mean_selection_regret":group.selection_regret.mean(),
                "exact_best_count":int(group.tied_test_best.sum()),"within_one_percentage_point_count":int(group.within_one_percentage_point.sum())})
    dump(out / "selection_stability.json", stability)
    print(frame.to_string(index=False))


def run_jobs(args, action):
    protocol = verify_protocol(args.out)
    datasets = args.datasets or DATASETS; seeds = args.seeds or SEEDS
    versions = ["v11", "v12"] if args.version == "both" else [args.version]
    unknown = set(datasets)-set(DATASETS)
    if unknown: raise ValueError(f"Datasets not in registered protocol: {unknown}")
    if not set(seeds).issubset(SEEDS): raise ValueError("Seeds not in registered protocol")
    jobs = [(args.out,args.data,d,s,v) for d in datasets for s in seeds for v in versions]
    if action == "evaluate":
        if not (Path(args.out)/"TEST_EVALUATION_AUTHORIZED.json").exists():
            raise RuntimeError("Test gate closed; root must authorize evaluation after final candidate freeze")
        # All primary decisions for every dataset/seed/version must be frozen,
        # unless a narrower explicit job batch is used and recorded.
        missing=[str(Path(args.out)/d/f"seed_{s}"/v) for _,_,d,s,v in jobs if not (Path(args.out)/d/f"seed_{s}"/v/"train_complete.json").exists()]
        if missing: raise RuntimeError("Training incomplete: " + str(missing))
    function = train_one if action == "train" else claimed_evaluate_one
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(function,p): p for p in jobs}
        for f in concurrent.futures.as_completed(futures):
            try: print(json.dumps(clean(f.result())),flush=True)
            except Exception as exc: print(json.dumps({"job":futures[f],"error":repr(exc)}),flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["register", "train", "evaluate", "summarize"])
    parser.add_argument("--data", default=str(DEFAULT_DATA));parser.add_argument("--out",default=str(DEFAULT_OUT))
    parser.add_argument("--datasets",nargs="+");parser.add_argument("--seeds",nargs="+",type=int)
    parser.add_argument("--version",choices=["both","v11","v12"],default="both")
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args(argv)
    if args.action=="register": register(args)
    elif args.action=="summarize": aggregate(args)
    else: run_jobs(args,args.action)

if __name__ == "__main__": main()
