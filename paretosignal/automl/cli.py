"""Command-line interface for the task-aware CeSR product."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .contracts import SearchSettings, TaskSpec


METRICS = (
    "auto", "accuracy", "balanced_accuracy", "f1_macro", "roc_auc",
    "average_precision", "log_loss", "recall", "precision", "f2", "rmse", "mae", "r2",
)


def _json_default(value: Any):
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "to_dict"):
        return value.to_dict()
    raise TypeError(f"Cannot encode {type(value).__name__}")


def json_text(value: Any) -> str:
    from .artifacts import json_safe
    return json.dumps(json_safe(value), indent=2, default=_json_default, allow_nan=False)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="CeSR — describe your prediction task, train a model, and use it."
    )
    sub = p.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="Build a trained model from labelled data.")
    _data_arguments(train)
    train.add_argument("--goal", required=True, help="Describe what you have and want to predict.")
    train.add_argument("--out", type=Path, required=True, help="A new, empty result folder.")
    train.add_argument("--budget", type=float, default=120.0, help="Total search budget in seconds.")
    train.add_argument("--max-trials", type=int, default=40)
    train.add_argument("--shortlist", type=int, default=24)
    train.add_argument("--finalists", type=int, default=4)
    train.add_argument("--folds", type=int, default=3)
    train.add_argument("--trial-timeout", type=float, default=30.0)
    train.add_argument("--memory-mb", type=int, default=2048)
    train.add_argument("--threads", type=int, default=1)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--exploration", type=float, default=0.20)
    train.add_argument("--tolerance", type=float, default=0.005)
    train.add_argument("--symbolic", choices=["auto", "on", "off"], default="auto")
    train.add_argument("--no-ensemble", action="store_true")
    train.add_argument("--no-signal-backends", action="store_true")
    train.add_argument("--experimental-models", action="store_true", help="Enable experimental model families for this search.")
    train.add_argument("--routing", choices=["adaptive", "uniform"], default="adaptive")
    train.add_argument("--search-policy", choices=["coverage_first", "legacy", "adaptive_multifidelity"], default="coverage_first",
                       help="Search allocation policy; adaptive_multifidelity is experimental and opt-in.")
    train.add_argument("--confirmation-mode", choices=["off", "common_cv"], default="off",
                       help="Experimental common-fold finalist confirmation; see the M6 confirmation documentation.")
    train.add_argument("--confirmation-repeats", type=int, default=1, help="Number of common-fold repeats, 1–3.")
    train.add_argument("--confirmation-ensemble", action="store_true", help="Experimentally confirm a frozen ensemble with nested training-only folds.")
    train.add_argument("--history", help="Optional local search-history file.")
    train.add_argument("--experience-mode", choices=["off", "read", "read_write"], default="off")
    train.add_argument("--experience-path", help="Local private SQLite experience database.")
    train.add_argument("--resume-mode", choices=["off", "warm_start"], default="off", help="Warm start re-evaluates prior recipes; it does not reuse scores or model artifacts.")
    train.add_argument("--retain-checkpoints", action="store_true", help="Opt in to private fitted-model and OOF checkpoint retention for compatible incumbent fallback.")
    train.add_argument("--meta-routing", choices=["heuristic", "neighbors"], default="heuristic")
    train.add_argument("--lineage-id", help="Dataset family identifier for transfer exclusion. Derived metadata may be sensitive.")
    train.add_argument("--pilot-store", help="Explicit local experimental intelligence store; requires --pilot-keys.")
    train.add_argument("--pilot-keys", help="Local pinned Ed25519 public-key JSON; never downloaded with a policy.")
    train.add_argument("--llm-model", help="Optional already-installed model on local Ollama.")
    train.add_argument("--llm-endpoint", default="http://127.0.0.1:11434")
    train.add_argument("--quiet", action="store_true")

    inspect = sub.add_parser("inspect", help="Understand the task and data before training.")
    _data_arguments(inspect)
    inspect.add_argument("--goal", default="")

    catalog = sub.add_parser("catalog", help="List registered modelling pipelines.")
    catalog.add_argument("--task", choices=["classification", "regression"])
    catalog.add_argument("--input-kind", choices=["tabular", "signal_window"])
    catalog.add_argument("--available-only", action="store_true")
    catalog.add_argument("--json", action="store_true", dest="as_json")

    predict = sub.add_parser("predict", help="Use a saved, trusted model on new data.")
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--data", type=Path, required=True)
    predict.add_argument("--out", type=Path, required=True)
    predict.add_argument("--probabilities", action="store_true")

    score = sub.add_parser("score", help="Evaluate a frozen model on separately labelled data.")
    score.add_argument("--model", type=Path, required=True)
    score.add_argument("--data", type=Path, required=True)
    score.add_argument("--target", help="Label column for CSV/TSV data.")
    score.add_argument("--out", type=Path)
    return p


def _data_arguments(p):
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--target")
    p.add_argument("--features", help="Comma-separated input columns; omitted = safe automatic selection.")
    p.add_argument("--task", choices=["auto", "classification", "regression"], default="auto")
    p.add_argument("--input-kind", choices=["auto", "tabular", "signal_window"], default="auto")
    p.add_argument("--groups", help="Column identifying independent people, machines, or recordings.")
    p.add_argument("--time", help="Column defining chronological ordering.")
    p.add_argument("--split", choices=["auto", "iid", "group", "time"], default="auto")
    p.add_argument("--metric", choices=METRICS, default="auto")
    p.add_argument("--positive-label")
    p.add_argument("--gap", type=int, default=0, help="Rows kept apart at chronological boundaries.")
    p.add_argument("--max-latency-ms", type=float)
    p.add_argument("--max-model-mb", type=float)


def prepare_task(args):
    """Resolve a task before allowing a fitting operation."""
    import pandas as pd
    from .data import load_dataset
    from .intake import infer_task

    path = Path(args.data)
    preview = None
    if path.suffix.lower() in {".csv", ".tsv"}:
        preview = pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else ",")
    overrides = {}
    for name, value in (
        ("target", args.target), ("task", args.task), ("input_kind", args.input_kind),
        ("group_column", args.groups), ("time_column", args.time),
        ("split", args.split), ("metric", args.metric),
        ("positive_label", args.positive_label),
        ("max_latency_ms", args.max_latency_ms), ("max_model_mb", args.max_model_mb),
    ):
        if value is not None and value != "auto":
            overrides[name] = value
    overrides["gap"] = args.gap
    if args.features:
        overrides["features"] = [s.strip() for s in args.features.split(",") if s.strip()]
    if path.suffix.lower() == ".ts":
        overrides["input_kind"] = "signal_window"
    if getattr(args, "llm_model", None):
        overrides["llm_model"] = args.llm_model
        overrides["llm_endpoint"] = args.llm_endpoint
    spec = infer_task(args.goal, preview, **overrides)
    dataset = load_dataset(
        path, target=spec.target, input_kind=spec.input_kind,
        group_column=spec.group_column, time_column=spec.time_column,
        features=spec.features,
    )
    if path.suffix.lower() == '.zip' and args.task == 'regression':
        raise ValueError('Class-folder image ZIPs support classification only. For a numeric image target, extract numeric image features and a target column into CSV.')
    if preview is None:
        label_frame = pd.DataFrame({dataset.target or "target": dataset.y})
        label_overrides = dict(overrides, target=dataset.target or "target")
        if getattr(dataset, "task_hint", None) and args.task == "auto":
            label_overrides["task"] = dataset.task_hint
        spec = infer_task(args.goal, label_frame, **label_overrides)
        spec.input_kind = dataset.input_kind
    if spec.questions:
        raise ValueError("Please resolve the task first: " + " ".join(spec.questions))
    spec.features = list(dataset.feature_names)
    spec.target = dataset.target or spec.target
    return spec, dataset


def _bundle_field(bundle, name, default=None):
    if hasattr(bundle, name):
        return getattr(bundle, name)
    report = getattr(bundle, "report", {}) or {}
    return report.get(name, default)


def read_prediction_input(path_or_file, bundle):
    """Build target-free inputs in the exact saved column order."""
    import numpy as np
    import pandas as pd
    from .data import load_dataset

    name = str(getattr(path_or_file, "name", path_or_file))
    suffix = Path(name).suffix.lower()
    task = _bundle_field(bundle, "task", {})
    if hasattr(task, "to_dict"):
        task = task.to_dict()
    kind = task.get("input_kind", "tabular") if isinstance(task, dict) else "tabular"
    features = _bundle_field(bundle, "feature_names", None)
    if features is None and isinstance(task, dict):
        features = task.get("features")
    if suffix in {'.zip', '.png', '.jpg', '.jpeg'}:
        from .image_data import FEATURES, read_images
        if list(features or []) != FEATURES:
            raise ValueError('This model was not trained on the supported RGB image input. Provide the input columns used for training.')
        if hasattr(path_or_file, 'read'):
            path_or_file.seek(0)
            content = path_or_file.read()
            path_or_file.seek(0)
        else:
            content = Path(path_or_file).read_bytes()
        X, _, names = read_images(content, suffix, labelled=False)
        if suffix != '.zip':
            names = [Path(name).name]
        return X, pd.DataFrame({'image_file': names})
    if suffix == ".ts":
        if hasattr(path_or_file, "read"):
            path_or_file.seek(0)
            content = path_or_file.read()
            path_or_file.seek(0)
        else:
            content = Path(path_or_file).read_bytes()
        text = content.decode("utf-8-sig") if isinstance(content, bytes) else content
        header, rows, in_data = {}, [], False
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.casefold() == "@data":
                in_data = True
                continue
            if not in_data and line.startswith("@"):
                key, _, value = line[1:].partition(" ")
                header[key.casefold()] = value.strip().casefold()
            elif in_data:
                rows.append(line)
        label_flag = header.get("classlabel", header.get("targetlabel", ""))
        if label_flag == "false":
            if header.get("timestamps", "false") != "false" or header.get("univariate", "true") != "true":
                raise ValueError("Prediction TS files must contain fixed-length univariate windows without timestamp tuples.")
            if not rows or any(":" in row or "(" in row for row in rows):
                raise ValueError("The unlabelled TS file must contain one numeric signal per row.")
            values = [[np.nan if item.strip() == "?" else float(item) for item in row.split(",")] for row in rows]
            if len({len(row) for row in values}) != 1:
                raise ValueError("Prediction signals must all have the same length.")
            X = np.asarray(values, dtype=float)
            if np.isinf(X).any():
                raise ValueError("Prediction signals cannot contain infinity.")
            return X, None
        dataset = load_dataset(path_or_file, input_kind="signal_window")
        return dataset.X, None
    if suffix == ".npz":
        with np.load(path_or_file, allow_pickle=False) as raw:
            if "X" not in raw:
                raise ValueError("The NPZ file must contain an X array.")
            values = np.asarray(raw["X"])
        if kind == "tabular":
            if features is None:
                raise ValueError("The saved model does not provide an input schema.")
            values = pd.DataFrame(values, columns=features)
        return values, None
    if suffix not in {'.csv', '.tsv', '.txt'}:
        from .data import unsupported_format
        raise ValueError(unsupported_format(suffix))
    frame = pd.read_csv(path_or_file, sep="\t" if suffix == ".tsv" else ",")
    if not features:
        raise ValueError("The saved model does not provide an input schema.")
    missing = [c for c in features if c not in frame.columns]
    if missing:
        raise ValueError("New data is missing required columns: " + ", ".join(map(str, missing)))
    X = frame.loc[:, features].copy()
    if kind == "signal_window":
        X = X.to_numpy(dtype=float)
    return X, frame


def score_predictions(y, prediction, task):
    """Descriptive metrics for an already frozen model; never changes its fit."""
    import numpy as np
    from sklearn.metrics import (
        accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
        mean_absolute_error, mean_squared_error, r2_score, recall_score,
    )
    values = task.to_dict() if hasattr(task, "to_dict") else dict(task)
    if values.get("task") == "classification":
        labels = np.unique(np.concatenate([np.asarray(y), np.asarray(prediction)]))
        return {
            "n_rows": int(len(y)),
            "accuracy": float(accuracy_score(y, prediction)),
            "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
            "f1_macro": float(f1_score(y, prediction, zero_division=0, average="macro")),
            "labels": labels.tolist(),
            "recall_per_class": recall_score(y, prediction, labels=labels, average=None, zero_division=0).tolist(),
            "confusion_matrix": confusion_matrix(y, prediction, labels=labels).tolist(),
        }
    return {
        "n_rows": int(len(y)),
        "rmse": float(np.sqrt(mean_squared_error(y, prediction))),
        "mae": float(mean_absolute_error(y, prediction)),
        "r2": float(r2_score(y, prediction)) if len(y) > 1 else None,
    }


def _train(args):
    from .engine import AutoML
    spec, dataset = prepare_task(args)
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("The output folder is not empty. Choose a new folder so earlier results are preserved.")
    settings = SearchSettings(
        time_budget_s=args.budget, max_trials=args.max_trials, shortlist_size=args.shortlist,
        finalists=args.finalists, folds=args.folds, seed=args.seed,
        trial_timeout_s=args.trial_timeout, memory_limit_mb=args.memory_mb,
        threads_per_trial=args.threads, exploration_fraction=args.exploration,
        selection_tolerance=args.tolerance, ensemble=not args.no_ensemble,
        symbolic=args.symbolic, signal_backends=not args.no_signal_backends, experimental_models=args.experimental_models,
        history_path=args.history, routing=args.routing, search_policy=args.search_policy,
        confirmation_mode=args.confirmation_mode, confirmation_repeats=args.confirmation_repeats, confirmation_ensemble=args.confirmation_ensemble, experience_mode=args.experience_mode,
        experience_path=args.experience_path, resume_mode=args.resume_mode, retain_checkpoints=args.retain_checkpoints, meta_routing=args.meta_routing, lineage_id=args.lineage_id,
    )
    settings.validate()
    args.out.mkdir(parents=True, exist_ok=True)

    def progress(event):
        if not args.quiet:
            message = event.get("message", event.get("stage", "")) if isinstance(event, dict) else str(event)
            if message:
                print(message, file=sys.stderr, flush=True)

    if bool(args.pilot_store) != bool(args.pilot_keys):
        raise ValueError("Supply both --pilot-store and --pilot-keys, or neither.")
    pilot_snapshot = None
    pilot_fallback = None
    if args.pilot_store:
        try:
            from paretosignal.cortex.activation import PackageStore
            from paretosignal.cortex.trust import load_trusted_keys
            store = PackageStore(args.pilot_store, load_trusted_keys(args.pilot_keys))
            try: pilot_snapshot = store.active()
            finally: store.close()
            if pilot_snapshot is None: pilot_fallback = "No valid active pilot package; heuristic routing was used."
        except (OSError, ValueError, ImportError) as exc:
            pilot_fallback = "Pilot package unavailable; heuristic routing was used (" + type(exc).__name__ + ")."
    engine = AutoML(spec, settings, policy_snapshot=pilot_snapshot).fit(
        dataset.X, dataset.y, groups=dataset.groups, times=dataset.times,
        feature_names=dataset.feature_names, output_dir=args.out / "search",
        progress_callback=progress,
    )
    if pilot_fallback:
        engine.report_["global_intelligence"] = {"enabled":False,"reason":"unavailable_or_invalid"}
        engine.report_["warnings"].append(pilot_fallback)
    saved = engine.save(args.out / "model")
    result = {"model": str(saved), "task": engine.task.to_dict(), "report": engine.report_}
    (args.out / "training_result.json").write_text(json_text(result), encoding="utf-8")
    print(json_text(result))
    return 0


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "train":
            return _train(args)
        if args.command == "inspect":
            from .data import profile_data
            spec, dataset = prepare_task(args)
            profile = profile_data(dataset.X, dataset.y, spec.task, spec.input_kind)
            print(json_text({"task": spec.to_dict(), "profile": profile,
                             "excluded_columns": dataset.excluded_columns, "warnings": dataset.warnings}))
            return 0
        if args.command == "catalog":
            from .registry import availability, list_pipelines
            rows = []
            for spec in list_pipelines(args.task, args.input_kind):
                available, reason = availability(spec)
                if args.available_only and not available:
                    continue
                rows.append(dict(spec.to_dict(), available=available, availability_reason=reason))
            if args.as_json:
                print(json_text({"count": len(rows), "pipelines": rows}))
            else:
                print(f"{len(rows)} registered pipelines")
                for row in rows:
                    status = "ready" if row["available"] else row["availability_reason"]
                    print(f'{row["id"]:48} {row["name"]:44} {status}')
            return 0
        from .artifacts import load_bundle
        import pandas as pd
        bundle = load_bundle(args.model)
        X, frame = read_prediction_input(args.data, bundle)
        prediction = bundle.predict(X)
        if args.command == "predict":
            output = pd.DataFrame({"prediction": prediction})
            if frame is not None and 'image_file' in frame:
                output.insert(0, 'image_file', frame['image_file'].to_numpy())
            if args.probabilities:
                probabilities = bundle.predict_proba(X)
                classes = _bundle_field(bundle, "classes_", None)
                if classes is None:
                    classes = _bundle_field(bundle, "classes", range(probabilities.shape[1]))
                for column, label in enumerate(classes):
                    output[f"probability_{label}"] = probabilities[:, column]
            args.out.parent.mkdir(parents=True, exist_ok=True)
            output.to_csv(args.out, index=False)
            print(json_text({"predictions": str(args.out), "rows": len(output)}))
            return 0
        task = _bundle_field(bundle, "task", {})
        if frame is not None:
            target = args.target or (task.target if hasattr(task, "target") else task.get("target"))
            if not target or target not in frame:
                raise ValueError("Specify --target with the label column in the evaluation file.")
            y = frame[target].to_numpy()
        else:
            from .data import load_dataset
            y = load_dataset(args.data, target=args.target, input_kind="signal_window").y
        metrics = bundle.evaluate(X, y)
        result = {"evaluation": metrics, "note": "Frozen-model results on the supplied file. It must have been kept out of training and model development."}
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json_text(result), encoding="utf-8")
        print(json_text(result))
        return 0
    except (ValueError, FileNotFoundError, ImportError, OSError) as exc:
        print(f"CeSR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
