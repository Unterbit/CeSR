"""Independent, read-only verification of the complete frozen v13 fresh study.

The global authorization gate is checked before any fresh outcomes or official
TEST labels are opened. This script never fits an estimator. Its calculations
do not call the benchmark's metric, bootstrap, or multiple-testing helpers.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
DEFAULT_SUITE = ROOT / "reports/v13_fresh"
DEFAULT_OUT = ROOT / "reports/v13_analysis"
METHOD_SOURCES = {
    "paired_percentile_bootstrap": "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html",
    "exact_binomial_test": "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html",
    "holm_step_down": "https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html",
}
LIMITATIONS = [
    "All resampling intervals condition on these fitted models and the observed test rows; they do not cover training-set, model-selection, seed, site or subject uncertainty.",
    "Row bootstrap and the exact McNemar reference distribution assume independent test units. The original public split does not establish independence of subjects, sites or time periods.",
    "The ten classification comparisons form one prespecified Holm family. Marginal bootstrap intervals and secondary metrics are descriptive, and are not simultaneous confidence intervals.",
    "The strongest archived publication point is an exact-split descriptive target. Published per-row predictions and training repetitions are unavailable here, so no paired significance, equivalence or global-best claim is made against that point.",
    "One seed and seven selected public tasks do not establish universal selector superiority. No fresh test oracle or additional candidate fits were computed.",
    "Percentile bootstrap intervals can be degenerate with no observed discordance and can disagree with exact McNemar inference when discordance is sparse; formal classification decisions use the prespecified exact test and joint Holm correction.",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def close(actual, expected, context, atol=1e-10):
    require(np.allclose(actual, expected, rtol=1e-10, atol=atol, equal_nan=False),
            f"Independent reconstruction mismatch: {context}")


def aligned(*arrays):
    values = [np.asarray(a) for a in arrays]
    require(all(a.ndim == 1 and len(a) for a in values), "Expected nonempty one-dimensional paired arrays")
    require(len({len(a) for a in values}) == 1, "Paired array lengths differ")
    require(not any(pd.isna(a).any() for a in values), "Paired arrays contain missing values")
    return values


def official_targets(path, task):
    """Parse only labels, independently of the production TS reader."""
    labels, in_data = [], False
    with Path(path).open(encoding="utf-8-sig") as stream:
        for raw in stream:
            line = raw.strip()
            if not in_data:
                in_data = line.lower() == "@data"
                continue
            if not line or line.startswith("#"):
                continue
            _, delimiter, target = line.rpartition(":")
            require(bool(delimiter and target.strip()), "Missing official TS target")
            labels.append(target.strip())
    require(in_data and bool(labels), "Official TS file has no labelled data")
    result = np.asarray(labels, dtype=str if task == "classification" else float)
    if task == "regression":
        require(np.isfinite(result).all(), "Nonfinite official regression target")
    return result


def verify_rows(frame, truth, task):
    require({"row", "truth", "prediction"}.issubset(frame.columns), "Missing prediction columns")
    require(len(frame) == len(truth), "Prediction count differs from official source")
    require(np.array_equal(frame["row"].to_numpy(), np.arange(len(truth))), "Rows are duplicated, shuffled, missing or not zero based")
    observed = frame["truth"].to_numpy(dtype=str if task == "classification" else float)
    require(np.array_equal(observed, truth), "Saved truth differs from official TEST label order")
    prediction = frame["prediction"].to_numpy(dtype=str if task == "classification" else float)
    if task == "regression":
        require(np.isfinite(prediction).all(), "Nonfinite regression prediction")
        close(frame["residual"], prediction - truth, "saved residual sign")
        close(frame["absolute_error"], abs(prediction - truth), "saved absolute errors")
    else:
        correct = frame["correct"].astype(str).str.lower().to_numpy()
        require(np.array_equal(correct, np.where(prediction == truth, "true", "false")), "Saved correctness flags differ")
    return prediction


def classification_metrics(truth, prediction):
    truth, prediction = (a.astype(str) for a in aligned(truth, prediction))
    labels = np.unique(np.concatenate((truth, prediction)))
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    lookup = {label: i for i, label in enumerate(labels)}
    for actual, predicted in zip(truth, prediction):
        matrix[lookup[actual], lookup[predicted]] += 1
    support, predicted_support = matrix.sum(axis=1), matrix.sum(axis=0)
    tp = np.diag(matrix)
    recalls = np.divide(tp, support, out=np.zeros(len(labels), float), where=support != 0)
    f1 = np.divide(2 * tp, support + predicted_support, out=np.zeros(len(labels), float), where=(support + predicted_support) != 0)
    return {
        "accuracy": float(tp.sum() / len(truth)),
        "balanced_accuracy": float(recalls[support > 0].mean()),
        "f1_macro": float(f1.mean()),
        "n": len(truth), "correct": int(tp.sum()),
        "labels": labels.tolist(), "confusion_matrix": matrix.tolist(),
    }


def regression_metrics(truth, prediction):
    truth, prediction = (a.astype(float) for a in aligned(truth, prediction))
    require(np.isfinite(truth).all() and np.isfinite(prediction).all(), "Nonfinite regression arrays")
    error = prediction - truth
    squared = error ** 2
    target_ss = float(np.square(truth - truth.mean()).sum())
    r2 = 1 - float(squared.sum()) / target_ss if target_ss else float(not np.any(error))
    tail_count = max(1, math.ceil(0.1 * len(truth)))
    return {
        "rmse": float(np.sqrt(squared.mean())), "mae": float(abs(error).mean()),
        "r2": r2, "mean_signed_error": float(error.mean()),
        "median_absolute_error": float(np.median(abs(error))),
        "p90_absolute_error": float(np.quantile(abs(error), 0.9)),
        "max_absolute_error": float(abs(error).max()), "n": len(truth),
        "top_10pct_rows_count": tail_count,
        "top_10pct_rows_share_squared_error": float(np.sort(squared)[-tail_count:].sum() / squared.sum()) if squared.sum() else 0.0,
    }


def holm_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float)
    require(p.ndim == 1 and np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all(), "Invalid p-value family")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(len(p), dtype=float)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def exact_mcnemar(wins, losses):
    require(isinstance(wins, (int, np.integer)) and isinstance(losses, (int, np.integer)) and wins >= 0 and losses >= 0, "Invalid discordance counts")
    return float(min(1.0, 2 * binom.cdf(min(wins, losses), wins + losses, 0.5))) if wins + losses else 1.0


def _bootstrap_means(values, rng, replicates):
    values = np.asarray(values)
    output = np.empty(replicates)
    for start in range(0, replicates, 250):
        end = min(replicates, start + 250)
        rows = rng.integers(len(values), size=(end - start, len(values)))
        output[start:end] = values[rows].mean(axis=1)
    return output


def classification_pair(truth, new, old, replicates=5000, seed=1701):
    truth, new, old = (a.astype(str) for a in aligned(truth, new, old))
    new_correct, old_correct = new == truth, old == truth
    delta = new_correct.astype(float) - old_correct.astype(float)
    rng = np.random.default_rng(seed)
    boot = _bootstrap_means(delta, rng, replicates)
    per_class = [delta[truth == c] for c in np.unique(truth)]
    stratified = np.zeros(replicates)
    for d in per_class:
        stratified += _bootstrap_means(d, rng, replicates) / len(per_class)
    wins = int(np.sum(new_correct & ~old_correct))
    losses = int(np.sum(~new_correct & old_correct))
    return {
        "accuracy_difference": float(delta.mean()),
        "paired_bootstrap_95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "balanced_accuracy_difference": float(np.mean([d.mean() for d in per_class])),
        "stratified_balanced_accuracy_bootstrap_95": np.quantile(stratified, [0.025, 0.975]).tolist(),
        "a_correct_b_wrong": wins, "a_wrong_b_correct": losses,
        "both_correct": int(np.sum(new_correct & old_correct)),
        "both_wrong": int(np.sum(~new_correct & ~old_correct)),
        "discordant_rows": wins + losses,
        "mcnemar_exact_p_two_sided": exact_mcnemar(wins, losses),
    }


def regression_pair(truth, new, old, replicates=5000, seed=1701):
    truth, new, old = (a.astype(float) for a in aligned(truth, new, old))
    require(all(np.isfinite(a).all() for a in [truth, new, old]), "Nonfinite regression pair")
    a, b = new - truth, old - truth
    rng = np.random.default_rng(seed)
    samples = {key: np.empty(replicates) for key in ["new_rmse", "old_rmse", "new_mae", "old_mae", "new_bias", "old_bias"]}
    for start in range(0, replicates, 250):
        end = min(replicates, start + 250)
        rows = rng.integers(len(truth), size=(end - start, len(truth)))
        for name, error in [("new", a), ("old", b)]:
            selected = error[rows]
            samples[name + "_rmse"][start:end] = np.sqrt(np.mean(selected ** 2, axis=1))
            samples[name + "_mae"][start:end] = np.mean(abs(selected), axis=1)
            samples[name + "_bias"][start:end] = np.mean(selected, axis=1)
    na, nb = regression_metrics(truth, new), regression_metrics(truth, old)
    result = {
        "rmse_difference": na["rmse"] - nb["rmse"],
        "paired_bootstrap_95": np.quantile(samples["new_rmse"] - samples["old_rmse"], [0.025, 0.975]).tolist(),
        "mae_difference": na["mae"] - nb["mae"],
        "mae_difference_bootstrap_95": np.quantile(samples["new_mae"] - samples["old_mae"], [0.025, 0.975]).tolist(),
        "relative_rmse_reduction": 1 - na["rmse"] / nb["rmse"] if nb["rmse"] else None,
        "relative_rmse_reduction_bootstrap_95": None,
        "new_metrics": na, "baseline_metrics": nb,
        "smaller_absolute_error_rows": int((abs(a) < abs(b)).sum()),
        "larger_absolute_error_rows": int((abs(a) > abs(b)).sum()),
        "equal_absolute_error_rows": int((abs(a) == abs(b)).sum()),
        "inference_role": "Descriptive marginal intervals; no confirmatory regression hypothesis tests.",
    }
    if np.all(samples["old_rmse"] > 0):
        result["relative_rmse_reduction_bootstrap_95"] = np.quantile(1 - samples["new_rmse"] / samples["old_rmse"], [0.025, 0.975]).tolist()
    for key, values in samples.items():
        result[key + "_bootstrap_95"] = np.quantile(values, [0.025, 0.975]).tolist()
    return result


def verify_publication_sources(plan, suite):
    """Reconstruct the entire publication universe from the raw CSV manifests."""
    source_root = ROOT / "reports/v12_analysis/sources"
    document = load(suite / "sources/published_comparators.json")
    require(document["v13_engine_snapshot_sha256"] == sha(suite / "frozen_engines/v13.json"), "Comparator snapshot identifies another engine")
    recorded = {r["name"]: r for r in document["datasets"]}
    require(set(recorded) == {r["name"] for r in plan["datasets"]}, "Publication dataset universe differs")
    manifests = {
        "classification": [r for r in load(source_root / "published_bakeoff2024_manifest.json") if r["metric"] == "accuracy"],
        "regression": load(source_root / "published_tser2024_manifest.json"),
    }
    verified = {}
    for data in plan["datasets"]:
        name, task = data["name"], data["task"]
        reference = recorded[name]
        require(reference["train_sha256"] == data["train"]["sha256"] and reference["test_sha256"] == data["test"]["sha256"], "Publication data bytes differ from registered files")
        require(reference["exact_publication_archive_doi"] == data["train"]["archive_doi"] == data["test"]["archive_doi"], "Publication archive identity differs")
        recorded_tables = {r["relative_path"]: r for r in reference["source_tables"]}
        chosen, visited = {}, set()
        for entry in manifests[task]:
            path = source_root / entry["relative_path"]
            relative = str(path.relative_to(ROOT))
            require(sha(path) == entry["sha256"], "Raw publication table hash mismatch: " + relative)
            with path.open(newline="") as handle:
                reader = csv.reader(handle)
                header = next(reader)
                column = header.index("0")
                values = [float(row[column]) for row in reader if row and row[0] == name]
            require(len(values) <= 1, "Official first-split publication row duplicated")
            # Some archived figure tables cover subsets of the archive. A row
            # absent from a table contributes no result; all 40/21 distinct
            # applicable methods and the exact sealed source universe are
            # still required below.
            if not values:
                continue
            value = values[0]
            require(math.isfinite(value), "Nonfinite publication comparator")
            require(relative in recorded_tables, "A publication source table was omitted")
            bound = recorded_tables[relative]
            require(bound["sha256"] == entry["sha256"] and bound["model"] == entry["model"] and bound["score_column"] == "0", "Sealed publication source identity differs")
            close(bound["value"], value, "publication source value", atol=0)
            priority_match = re.search(r"figure_([678])", entry["relative_path"])
            priority = int(priority_match.group(1)) if priority_match else 0
            model = entry["model"]
            if model not in chosen or priority > chosen[model][0]:
                chosen[model] = (priority, value)
            visited.add(relative)
        require(visited == set(recorded_tables), "Sealed publication source universe differs from full manifests")
        methods = {model: item[1] for model, item in chosen.items()}
        expected_count = 40 if task == "classification" else 21
        require(len(methods) == expected_count == reference["published_method_count"], "Published method-family count differs")
        require(set(methods) == set(reference["published_methods"]), "Published method list differs")
        for method, value in methods.items():
            close(reference["published_methods"][method], value, "publication method " + method)
        best = (max if task == "classification" else min)(methods.values())
        winners = sorted(model for model, value in methods.items() if value == best)
        close(reference["published_value"], best, "strongest archived reference")
        require(winners == reference["published_models"], "Strongest published model identities differ")
        verified[name] = {"value": best, "models": winners, "method_count": expected_count,
                          "raw_table_count": len(visited), "metric": "accuracy" if task == "classification" else "rmse",
                          "archive_doi": reference["exact_publication_archive_doi"], "paper_doi": reference["paper_doi"]}
    return verified


def make_figures(out, plan, jobs, published, class_pairs, reg_pairs, predictions):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 200, "font.family": "DejaVu Sans"})
    colors = {"v11": "#7b8490", "v12": "#d08a35", "v13": "#147c86", "published": "#20262e"}
    class_names = [r["name"] for r in plan["datasets"] if r["task"] == "classification"]
    regression_names = [r["name"] for r in plan["datasets"] if r["task"] == "regression"]
    artifacts = []

    def save(figure, name):
        figure.savefig(out / (name + ".png"), bbox_inches="tight", facecolor="white")
        figure.savefig(out / (name + ".svg"), bbox_inches="tight", facecolor="white")
        artifacts.extend([name + ".png", name + ".svg"])
        plt.close(figure)

    fig, ax = plt.subplots(figsize=(10.5, 5.7))
    positions = np.arange(len(class_names))[::-1]
    all_values = []
    for version, offset in [("v11", 0.25), ("v12", 0.08), ("v13", -0.09), ("published", -0.26)]:
        values = [100 * (published[n]["value"] if version == "published" else jobs[(n, version)]["metrics"]["accuracy"]) for n in class_names]
        all_values.extend(values)
        label = "Best archived paper point" if version == "published" else version
        ax.scatter(values, positions + offset, label=label, color=colors[version], marker="D" if version == "published" else "o", s=40, zorder=3)
        for value, ypos in zip(values, positions + offset):
            ax.annotate(f"{value:.2f}", (value, ypos), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=colors[version])
    ax.set_yticks(positions, class_names)
    ax.set_xlim(max(0, 5 * math.floor((min(all_values) - 4) / 5)), 104)
    ax.set_xlabel("Official TEST accuracy (%) — higher is better")
    ax.set_title("Fresh classification: frozen selections and publication targets", loc="left", pad=45, fontweight="bold")
    ax.legend(ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.01))
    ax.grid(axis="x", alpha=0.2)
    fig.text(0.02, 0.015, "Same archive TRAIN/TEST bytes. Published markers are descriptive point targets; no paired inference against published methods.", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "v13_accuracy_comparison")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.1), sharey=True)
    extents = [100 * endpoint for r in class_pairs for endpoint in r["paired_bootstrap_95"]]
    bound_lo, bound_hi = min(-1.0, min(extents) - 2), max(1.0, max(extents) + 2)
    for ax, baseline in zip(axes, ["v11", "v12"]):
        for y, name in zip(positions, class_names):
            row = next(r for r in class_pairs if r["dataset"] == name and r["baseline"] == baseline)
            value = 100 * row["accuracy_difference"]
            lo, hi = 100 * np.asarray(row["paired_bootstrap_95"])
            color = "#147c86" if value >= 0 else "#bd4f45"
            ax.plot([lo, hi], [y, y], color=color, lw=2)
            ax.scatter([value], [y], color=color, s=45, zorder=3)
            if row["mcnemar_holm_p"] <= 0.05:
                ax.annotate("*", (value, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=15)
        ax.axvline(0, color="#666666", lw=1, linestyle="--")
        ax.set_xlim(bound_lo, bound_hi)
        ax.set_title("v13 versus " + baseline, loc="left", fontweight="bold")
        ax.set_xlabel("Accuracy difference (percentage points)")
        ax.set_yticks(positions, class_names)
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle("Paired accuracy differences on the same test cases", x=0.02, ha="left", fontweight="bold")
    fig.text(0.02, 0.025, "Bars: marginal 95% paired-row percentile intervals. * Exact McNemar p ≤ .05 after one joint Holm correction across all 10 tests.", fontsize=8)
    fig.tight_layout(rect=(0, 0.065, 1, 0.95))
    save(fig, "v13_paired_classification")

    fig, axes = plt.subplots(1, 2, figsize=(10.3, 4.8))
    for ax, name in zip(axes, regression_names):
        pair = next(r for r in reg_pairs if r["dataset"] == name)
        values = [pair["baseline_metrics"]["rmse"], pair["new_metrics"]["rmse"], published[name]["value"]]
        ax.bar([0, 1, 2], values, color=[colors["v12"], colors["v13"], colors["published"]], width=0.64)
        for index, key in [(0, "old_rmse_bootstrap_95"), (1, "new_rmse_bootstrap_95")]:
            lo, hi = pair[key]
            ax.plot([index, index], [lo, hi], color="black", lw=1.1)
            ax.plot([index - 0.08, index + 0.08], [lo, lo], color="black", lw=1.1)
            ax.plot([index - 0.08, index + 0.08], [hi, hi], color="black", lw=1.1)
        ymax = max(values + pair["old_rmse_bootstrap_95"] + pair["new_rmse_bootstrap_95"])
        for index, value in enumerate(values):
            ax.text(index, max(value, pair["old_rmse_bootstrap_95"][1] if index == 0 else pair["new_rmse_bootstrap_95"][1] if index == 1 else value) + ymax * .025, f"{value:.4g}", ha="center", fontsize=9)
        ax.set_ylim(0, ymax * 1.18)
        ax.set_xticks([0, 1, 2], ["v12", "v13", "Published best"])
        ax.set_title(name, loc="left", fontsize=10, fontweight="bold")
        ax.set_ylabel("Official TEST RMSE — lower is better")
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle("Fresh regression: error in each task's own target units", x=.02, ha="left", fontweight="bold")
    fig.text(.02, .02, "Whiskers: descriptive 95% row-bootstrap intervals for fixed fitted models. Published point uncertainty is unavailable. Panel scales differ.", fontsize=8)
    fig.tight_layout(rect=(0, .065, 1, .95))
    save(fig, "v13_regression_comparison")

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.2))
    for row, name in enumerate(regression_names):
        truth = predictions[(name, "v13")][0]
        all_pred = np.concatenate([predictions[(name, v)][1] for v in ["v12", "v13"]])
        lo, hi = min(truth.min(), all_pred.min()), max(truth.max(), all_pred.max())
        axes[row, 0].plot([lo, hi], [lo, hi], "--", color="#777777", lw=1)
        axes[row, 1].axhline(0, linestyle="--", color="#777777", lw=1)
        for version in ["v12", "v13"]:
            prediction = predictions[(name, version)][1]
            axes[row, 0].scatter(truth, prediction, s=16, alpha=.65, color=colors[version], label=version)
            axes[row, 1].scatter(truth, prediction - truth, s=16, alpha=.65, color=colors[version], label=version)
        axes[row, 0].set_ylabel("Predicted target")
        axes[row, 1].set_ylabel("Prediction − truth")
        for ax in axes[row]:
            ax.set_xlabel("Official TEST target")
            ax.set_title(name, loc="left", fontsize=10, fontweight="bold")
            ax.grid(alpha=.15)
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Regression errors: calibration and residual patterns", x=.02, ha="left", fontweight="bold")
    fig.text(.02, .015, "Descriptive diagnostics of the frozen selections; these outcomes were not used to adapt models, policy, data or metric.", fontsize=8)
    fig.tight_layout(rect=(0, .04, 1, .96))
    save(fig, "v13_regression_residuals")
    return artifacts


def run(suite, out):
    # This is intentionally the first study I/O. Do not move outcome reads above it.
    from benchmark_v13 import validate_test_gate
    sealed = validate_test_gate(suite)
    plan, protocol = load(suite / "study_plan.json"), load(suite / "analysis_protocol.json")
    expected_jobs = [(r, v) for r in plan["datasets"] for v in plan[r["task"] + "_versions"]]
    require(len(expected_jobs) == 19 and len(plan["datasets"]) == 7, "Registered fresh suite changed")
    require(plan["seed"] == 42, "Unexpected study seed")
    required = [suite / r["name"] / "seed_42" / v / filename for r, v in expected_jobs for filename in ["evaluation.json", "test_predictions.csv.gz"]]
    required += [suite / "paired_comparisons.json", suite / "summary.csv"]
    require(all(p.exists() for p in required), "All 19 evaluations and full-family summaries must finish before verification")
    expected_family = {(n, v) for n in protocol["classification_holm_family"]["datasets"] for v in ["v11", "v12"]}
    require(len(expected_family) == protocol["classification_holm_family_size"] == 10, "Prespecified classification family changed")
    require(protocol["bootstrap"]["replicates"] == 5000 and protocol["bootstrap"]["rng_seed"] == 1701, "Bootstrap protocol changed")
    published = verify_publication_sources(plan, suite)
    jobs, predictions, verification, source_targets = {}, {}, [], {}
    sealed_choices = {(r["dataset"], r["version"]): r for r in sealed["selections"]}
    for data, version in expected_jobs:
        name, task = data["name"], data["task"]
        dest = suite / name / "seed_42" / version
        evaluation = load(dest / "evaluation.json")
        require(evaluation["dataset"] == name and evaluation["version"] == version and evaluation["task"] == task, "Evaluation identity differs")
        for split in ["train", "test"]:
            require(sha(ROOT / data[split]["path"]) == data[split]["sha256"] == evaluation[split + "_sha256"], "Official input bytes differ")
        require(evaluation["model_sha256"] == sealed_choices[(name, version)]["model_sha256"], "Evaluated model differs from globally sealed choice")
        require(evaluation["selected"] == sealed_choices[(name, version)]["selected"] and evaluation["selected_policy"] == sealed_choices[(name, version)]["selected_policy"], "Evaluated selection differs from sealed choice")
        require(evaluation["study_plan_sha256"] == sha(suite / "study_plan.json") and evaluation["engine_snapshot_sha256"] == sha(suite / "frozen_engines" / (version + ".json")), "Evaluated source identity differs")
        if name not in source_targets:
            source_targets[name] = official_targets(ROOT / data["test"]["path"], task)
        truth = source_targets[name]
        require(len(truth) == data["n_test"] == evaluation["test_rows"], "Official test row count differs")
        frame = pd.read_csv(dest / "test_predictions.csv.gz", dtype={"truth": str, "prediction": str} if task == "classification" else None,
                            float_precision="round_trip", keep_default_na=False)
        prediction = verify_rows(frame, truth, task)
        metrics = classification_metrics(truth, prediction) if task == "classification" else regression_metrics(truth, prediction)
        discrepancies = []
        for key, value in metrics.items():
            if key not in evaluation["metrics"]:
                continue
            if key == "labels":
                require(value == evaluation["metrics"][key], "Class label order differs")
            else:
                close(value, evaluation["metrics"][key], name + "/" + version + "/" + key)
                discrepancies.append(float(np.max(abs(np.asarray(value) - np.asarray(evaluation["metrics"][key])))))
        jobs[(name, version)] = {"metrics": metrics, "selected": evaluation["selected"], "selected_policy": evaluation["selected_policy"],
                                 "final_members": evaluation["final_members"], "train_wall_seconds": evaluation["train_wall_seconds"]}
        predictions[(name, version)] = (truth, prediction)
        verification.append({"dataset": name, "version": version, "rows": len(truth), "official_truth_order_exact": True,
                             "max_metric_discrepancy": max(discrepancies), "prediction_sha256": sha(dest / "test_predictions.csv.gz"),
                             "evaluation_sha256": sha(dest / "evaluation.json"), "official_test_sha256": data["test"]["sha256"]})
    class_pairs, reg_pairs, primary = [], [], []
    for data in plan["datasets"]:
        name, task = data["name"], data["task"]
        truth, new = predictions[(name, "v13")]
        metric = published[name]["metric"]
        actual, reference = jobs[(name, "v13")]["metrics"][metric], published[name]["value"]
        primary.append({"dataset": name, "task": task, "metric": metric, "selected": jobs[(name, "v13")]["selected"],
                        "v13_value": actual, "published_value": reference, "published_models": published[name]["models"],
                        "difference_vs_published": actual - reference,
                        "meets_published_point": bool(actual >= reference - 1e-12) if task == "classification" else bool(actual <= reference + 1e-12),
                        "n_train": data["n_train"], "n_test": data["n_test"]})
        for baseline in [v for v in plan[task + "_versions"] if v != "v13"]:
            old = predictions[(name, baseline)][1]
            comparison = {"dataset": name, "task": task, "new_version": "v13", "baseline": baseline,
                          **(classification_pair(truth, new, old) if task == "classification" else regression_pair(truth, new, old))}
            (class_pairs if task == "classification" else reg_pairs).append(comparison)
    require({(r["dataset"], r["baseline"]) for r in class_pairs} == expected_family, "Incomplete or altered joint Holm family")
    adjusted = holm_adjust([r["mcnemar_exact_p_two_sided"] for r in class_pairs])
    for row, pvalue in zip(class_pairs, adjusted):
        row["mcnemar_holm_p"] = float(pvalue)
        row["holm_family_size"] = 10
        row["holm_reject_005"] = bool(pvalue <= .05)
        row["formal_direction"] = ("higher_accuracy" if row["accuracy_difference"] > 0 else "lower_accuracy") if pvalue <= .05 else "not_rejected"
    harness_pairs = {(r["dataset"], r["baseline"]): r for r in load(suite / "paired_comparisons.json")}
    require(set(harness_pairs) == {(r["dataset"], r["baseline"]) for r in class_pairs + reg_pairs}, "Harness pairing universe differs")
    for row in class_pairs + reg_pairs:
        harness = harness_pairs[(row["dataset"], row["baseline"])]
        fields = ["accuracy_difference", "paired_bootstrap_95", "balanced_accuracy_difference", "stratified_balanced_accuracy_bootstrap_95", "a_correct_b_wrong", "a_wrong_b_correct", "mcnemar_exact_p_two_sided", "mcnemar_holm_p", "holm_family_size"] if row["task"] == "classification" else ["rmse_difference", "paired_bootstrap_95"]
        for key in fields:
            close(row[key], harness[key], "paired inference " + row["dataset"] + "/" + row["baseline"] + "/" + key)
    harness_summary = pd.read_csv(suite / "summary.csv", float_precision="round_trip", keep_default_na=False)
    require(len(harness_summary) == 19 and not harness_summary[["dataset", "version"]].duplicated().any(), "Harness summary universe differs")
    for _, row in harness_summary.iterrows():
        name, version = row["dataset"], row["version"]
        require((name, version) in jobs, "Unregistered summary job")
        for key in ["accuracy", "balanced_accuracy", "f1_macro"] if row["task"] == "classification" else ["rmse", "mae", "r2"]:
            close(float(row[key]), jobs[(name, version)]["metrics"][key], "summary metric " + key)
        close(float(row["published_value"]), published[name]["value"], "summary publication point")
    # Write only after every source, row and inference check succeeds.
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{**{k: v for k, v in r.items() if not isinstance(v, list)},
                   "accuracy_ci_low": r["paired_bootstrap_95"][0], "accuracy_ci_high": r["paired_bootstrap_95"][1],
                   "balanced_accuracy_ci_low": r["stratified_balanced_accuracy_bootstrap_95"][0],
                   "balanced_accuracy_ci_high": r["stratified_balanced_accuracy_bootstrap_95"][1]} for r in class_pairs]).to_csv(out / "paired_classification_inference.csv", index=False)
    pd.DataFrame([{**{k: v for k, v in r.items() if not isinstance(v, (dict, list))},
                   **{k + suffix: v[i] for k, v in r.items() if isinstance(v, list) for i, suffix in enumerate(["_low", "_high"])}} for r in reg_pairs]).to_csv(out / "regression_uncertainty.csv", index=False)
    pd.DataFrame([{**r, "published_models": "; ".join(r["published_models"])} for r in primary]).to_csv(out / "independent_publication_comparison.csv", index=False)
    figures = make_figures(out, plan, jobs, published, class_pairs, reg_pairs, predictions)
    aggregate = {}
    for version in plan["classification_versions"]:
        values = [r["metrics"]["accuracy"] for (name, v), r in jobs.items() if v == version and "accuracy" in r["metrics"]]
        aggregate[version] = {"unweighted_mean_accuracy": float(np.mean(values)), "dataset_count": len(values)}
    comparisons = {}
    for baseline in ["v11", "v12"]:
        rows = [r for r in class_pairs if r["baseline"] == baseline]
        comparisons[baseline] = {
            "point_wins": sum(r["accuracy_difference"] > 1e-12 for r in rows),
            "point_ties": sum(abs(r["accuracy_difference"]) <= 1e-12 for r in rows),
            "point_losses": sum(r["accuracy_difference"] < -1e-12 for r in rows),
            "holm_significant_higher": [r["dataset"] for r in rows if r["formal_direction"] == "higher_accuracy"],
            "holm_significant_lower": [r["dataset"] for r in rows if r["formal_direction"] == "lower_accuracy"],
        }
    summary = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "Independent reconstruction passed for the complete frozen study",
        "verified_jobs": len(jobs), "unique_datasets": len(plan["datasets"]), "seed": 42,
        "no_models_fit": True, "official_test_truth_checked_independently": True,
        "primary_published_targets_met": sum(r["meets_published_point"] for r in primary),
        "primary_published_target_count": len(primary),
        "primary_by_task": {task: {"met": sum(r["meets_published_point"] for r in primary if r["task"] == task), "total": sum(r["task"] == task for r in primary)} for task in ["classification", "regression"]},
        "classification_unweighted_dataset_means": aggregate,
        "classification_comparison_counts": comparisons,
        "classification_holm_family_size": 10, "classification_pairs": class_pairs,
        "regression_pairs": reg_pairs, "publication_comparison": primary,
        "publication_universe_verified": published,
        "inference_limits": LIMITATIONS, "method_sources": METHOD_SOURCES,
        "study_plan_sha256": sha(suite / "study_plan.json"),
        "selection_manifest_sha256": sha(suite / "sealed_selections.json"),
        "analysis_protocol_sha256": sha(suite / "analysis_protocol.json"),
        "published_comparators_sha256": sha(suite / "sources/published_comparators.json"),
        "verification_script_sha256": sha(Path(__file__)),
        "figures": figures,
    }
    dump(out / "stats_summary.json", summary)
    dump(out / "independent_statistical_verification.json", {
        "created_utc": summary["created_utc"], "all_checks_passed": True,
        "authorization_gate_revalidated": True, "full_holm_family_and_sources_sealed": True,
        "official_labels_independently_parsed": True, "raw_publication_tables_independently_reconstructed": True,
        "paired_results_and_joint_holm_reproduced": True,
        "jobs": verification, "verifier_sha256": sha(Path(__file__)),
    })
    print(json.dumps({"verified_jobs": len(jobs), "primary_targets_met": summary["primary_published_targets_met"],
                      "holm_family": 10, "output": str(out), "figures": len(figures)}))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    run(args.suite, args.out)


if __name__ == "__main__":
    main()
