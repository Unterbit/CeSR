"""User-facing data inspection and immutable, reviewable training plans."""
from __future__ import annotations

import csv
from dataclasses import fields
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import time
import uuid
import zipfile

import numpy as np
import pandas as pd

from paretosignal.automl.artifacts import json_safe
from paretosignal.automl.contracts import SearchSettings
from paretosignal.automl.data import Dataset, load_dataset, profile_data
from paretosignal.automl.intake import infer_task
from paretosignal.automl.metrics import resolve_metric
from paretosignal.automl.validation import make_splits

MAX_UPLOAD = 32 * 1024 * 1024
MAX_ROWS = 50000
MAX_CELLS = 10000000
PRESETS = {
    "quick": {"time_budget_s": 120.0, "trial_timeout_s": 60.0, "max_trials": 40, "search_depth": "quick",
              "shortlist_size": 16, "anchor_count": 4, "finalists": 3},
    "thorough": {"time_budget_s": 600.0, "trial_timeout_s": 180.0, "max_trials": 160, "search_depth": "standard",
                 "shortlist_size": 32, "anchor_count": 8, "finalists": 5},
    "extended": {"time_budget_s": 1800.0, "trial_timeout_s": 300.0, "max_trials": 400, "search_depth": "deep",
                 "shortlist_size": 64, "anchor_count": 12, "finalists": 8},
}
METRIC_LABELS = {"accuracy": "Correct predictions", "balanced_accuracy": "Balanced accuracy",
    "f1_macro": "F1 across classes", "roc_auc": "ROC AUC", "average_precision": "Average precision",
    "log_loss": "Probability error", "recall": "Positive cases detected", "precision": "Positive prediction precision",
    "f2": "F2 score", "rmse": "Prediction error (RMSE)", "mae": "Typical error (MAE)", "r2": "Variance explained (R²)"}
SPLIT_LABELS = {"iid": "Separate examples across folds", "group": "Keep people or groups separate", "time": "Train on earlier observations"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class InspectionFailure(RuntimeError):
    """An internal data-inspection failure, never a missing user answer."""


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        tmp.write_text(json.dumps(json_safe(value), ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
        # Windows readers can briefly prevent replacing an open destination.
        # Preserve atomic replacement and only retry transient sharing failures.
        for attempt in range(21):
            try:
                tmp.replace(path)
                break
            except PermissionError as exc:
                if os.name != 'nt' or getattr(exc, 'winerror', None) not in (5, 32, 33) or attempt == 20:
                    raise
                time.sleep(0.05)
    finally:
        tmp.unlink(missing_ok=True)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_table(path):
    suffix = Path(path).suffix.lower()
    sep = "\t" if suffix == ".tsv" else ","
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, delimiter=sep)
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError("This file is empty. Include column names and labelled examples.")
        if not header or any(not c.strip() for c in header) or len(header) != len(set(header)):
            raise ValueError("Every column needs a unique, nonempty name.")
        if len(header) > 5001:
            raise ValueError("Use at most 5,000 input columns and one answer column.")
        records = 0
        try:
            for row in reader:
                if not row:
                    continue
                records += 1
                if len(row) != len(header):
                    raise ValueError(f"Data row {records} has {len(row)} fields; the header has {len(header)}. Correct the CSV/TSV columns before training.")
                if records > MAX_ROWS:
                    raise ValueError("Use at most 50,000 rows in this local workspace.")
        except csv.Error as exc:
            raise ValueError("The CSV/TSV quoting or column structure is invalid.") from exc
    try:
        frame = pd.read_csv(path, sep=sep, encoding="utf-8-sig", nrows=MAX_ROWS + 1)
    except (ValueError, pd.errors.ParserError, UnicodeError) as exc:
        raise ValueError("We could not read this table. Use a UTF-8 CSV/TSV with one header row and the same columns in every row.") from exc
    if len(frame) > MAX_ROWS or frame.size > MAX_CELLS:
        raise ValueError("This local workspace accepts up to 50,000 rows and 10 million cells per upload.")
    if frame.empty:
        raise ValueError("Include some examples beneath the column names.")
    return frame


def image_vector(source):
    from PIL import Image, ImageOps
    with Image.open(source) as image:
        if image.width * image.height > 20000000:
            raise ValueError("Use images of at most 20 megapixels.")
        im = ImageOps.exif_transpose(image).convert("RGB").resize((24, 24), Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.float32).reshape(-1) / 255.0


def read_images(path, labelled=True):
    rows, labels, names = [], [], []
    try:
        with zipfile.ZipFile(path) as z:
            members = [m for m in z.infolist() if not m.is_dir() and PurePosixPath(m.filename).suffix.lower() in IMAGE_EXTS
                       and not any(p.startswith((".", "__MACOSX")) for p in PurePosixPath(m.filename).parts)]
            if not members or len(members) > 2000 or len(z.infolist()) > 3000:
                raise ValueError("Use a ZIP containing 1–2,000 images, with one folder per category for training.")
            if sum(m.file_size for m in members) > 160 * 1024**2:
                raise ValueError("The images must total at most 160 MB before compression.")
            seen = set()
            for member in members:
                name = PurePosixPath(member.filename)
                if name.is_absolute() or ".." in name.parts or member.filename in seen or (labelled and len(name.parts) < 2):
                    raise ValueError("Use unique image paths and one folder per category for training.")
                seen.add(member.filename)
                try:
                    rows.append(image_vector(io.BytesIO(z.read(member))))
                except (OSError, ValueError) as exc:
                    raise ValueError(f"Could not read image {name.name}: {exc}") from exc
                labels.append(name.parent.name)
                names.append(member.filename)
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:
        raise ValueError("Use a readable, password-free ZIP of labelled images.") from exc
    frame = pd.DataFrame(np.stack(rows), columns=[f"pixel_{i}" for i in range(len(rows[0]))])
    return frame, np.asarray(labels), names


def source_frame(path):
    suffix = Path(path).suffix.lower()
    if suffix in {".csv", ".tsv"}:
        return read_table(path), {}, None
    if suffix == ".zip":
        X, y, names = read_images(path)
        frame = X.copy()
        frame["target"] = y
        return frame, {"target": "target", "task": "classification", "input_kind": "tabular"}, {"mode": "images", "names": names}
    if suffix == ".npz":
        with zipfile.ZipFile(path) as z:
            if sum(i.file_size for i in z.infolist()) > 160 * 1024**2 or len(z.infolist()) > 12:
                raise ValueError("This NPZ expands beyond the local workspace limit.")
    if suffix not in {".ts", ".npz"}:
        raise ValueError("Choose CSV, TSV, labelled .ts, NPZ, or a labelled image ZIP.")
    data = load_dataset(path)
    if len(data.y) > MAX_ROWS or data.X.size > MAX_CELLS:
        raise ValueError("Use at most 50,000 examples and 10 million input values.")
    frame = pd.DataFrame(data.X, columns=data.feature_names)
    frame["target"] = data.y
    defaults = {"target": "target", **({"task": data.task_hint} if data.task_hint else {})}
    if suffix == ".ts" or data.input_kind == "signal_window":
        defaults["input_kind"] = data.input_kind
    if data.groups is not None:
        frame["group_id"] = data.groups
        defaults["group_column"] = "group_id"
    if data.times is not None:
        frame["timestamp"] = data.times.astype(str)
        defaults["time_column"] = "timestamp"
    return frame, defaults, data


def settings_from_options(options):
    preset = options.get("preset", "thorough")
    if preset not in PRESETS:
        raise ValueError("Choose Quick, Thorough, or Extended search.")
    policy = options.get('search_policy', 'coverage_first')
    confirmation = options.get('confirmation_mode', 'off')
    repeats = options.get('confirmation_repeats', 1)
    if not isinstance(policy,str) or policy not in {'coverage_first','adaptive_multifidelity'}:
        raise ValueError('Choose standard or experimental multi-fidelity search.')
    if not isinstance(confirmation,str) or confirmation not in {'off','common_cv'}:
        raise ValueError('Choose Off or experimental common-fold confirmation.')
    if isinstance(repeats,bool) or not isinstance(repeats,int) or not 1 <= repeats <= 3:
        raise ValueError('Choose one to three confirmation repeats.')
    values = dict(PRESETS[preset], folds=3, selection_tolerance=0.0, symbolic="auto", history_path=None,
                  selection_mode="accuracy")
    allowed = {"time_budget_s", "trial_timeout_s", "max_trials", "folds", "seed", "memory_limit_mb", "threads_per_trial", "symbolic",
               "search_depth", "selection_mode", "objective_weights", "accuracy_guardrail", "search_policy", "confirmation_mode", "confirmation_repeats", "confirmation_ensemble", "ensemble"}
    for name in allowed:
        if options.get(name) not in (None, ""):
            values[name] = options[name]
    if 'ensemble' in values and type(values['ensemble']) is not bool:
        raise ValueError('Ensemble choice must be true or false.')
    if values.get('confirmation_mode') == 'common_cv':
        # Ensemble confirmation is explicit; existing plans retain single-model confirmation.
        if 'ensemble' in values and values['ensemble'] != values.get('confirmation_ensemble',False):
            raise ValueError('Confirmation ensemble choice conflicts with the ordinary-search ensemble setting.')
        values['ensemble'] = values.get('confirmation_ensemble', False)
    settings = SearchSettings(**values)
    settings.validate()
    if settings.time_budget_s > 14400 or settings.max_trials > 2000 or settings.folds > 10:
        raise ValueError("Use up to four hours, 2,000 trials, and ten folds per local run.")
    if settings.memory_limit_mb > 32768 or settings.threads_per_trial > 8:
        raise ValueError("Use up to 32 GB of worker memory and eight worker threads.")
    return preset, settings


def priority_policy(settings, metric):
    """Explain the same explicit preference settings that training receives."""
    from paretosignal.automl.metrics import MINIMIZE
    from paretosignal.automl.selection import normalized_weights
    mode = settings.selection_mode
    value = settings.accuracy_guardrail
    if metric in MINIMIZE:
        allowance = f"at most {value * 100:g}% more {METRIC_LABELS.get(metric, metric).lower()} than the best completed validation result"
        unit = "relative_percent"
    elif metric == "r2":
        allowance = f"an R² drop of at most {value:g} from the best completed validation result"
        unit = "r2_points"
    else:
        allowance = f"a drop of at most {value * 100:g} percentage points from the best completed validation result"
        unit = "percentage_points"
    weights = normalized_weights(settings.objective_weights)
    if mode == "accuracy":
        summary = "Choose the best eligible completed validation score. Simpler models break exact ties; explicit prediction-speed and model-size limits still apply."
    else:
        summary = (f"Choose using your priorities: {weights['accuracy']:.0%} predictive performance, "
                   f"{weights['latency']:.0%} prediction speed, and {weights['size']:.0%} compactness. "
                   f"Allow {allowance}.")
    return {"mode": mode, "summary": summary, "weights_requested": dict(settings.objective_weights),
            "weights_normalized": weights, "accuracy_guardrail": value, "guardrail_unit": unit,
            "guardrail_description": allowance, "guardrail_active": mode == "preferences",
            "size_measure": "Saved estimator size, a compactness proxy; not mathematical complexity or interpretability.",
            "latency_measure": "Measured prediction time on the training computer; deployment hardware can differ.",
            "training_time": "The search budget is separate from prediction-speed importance."}


def prepare_data(path, spec, original=None):
    frame, defaults, metadata = original or source_frame(path)
    if isinstance(metadata, Dataset):
        data = load_dataset(path, target=spec.target, input_kind=spec.input_kind,
                            features=spec.features)
        data.excluded_columns = ["target"] + (["group_id"] if data.groups is not None else []) + (["timestamp"] if data.times is not None else [])
        return data
    if spec.task == "classification" and spec.target in frame and Path(path).suffix.lower() in {".csv", ".tsv"}:
        labels = pd.read_csv(path, sep="\t" if Path(path).suffix.lower() == ".tsv" else ",",
                             encoding="utf-8-sig", usecols=[spec.target], dtype=str, keep_default_na=False)[spec.target]
        frame = frame.copy()
        frame[spec.target] = labels.mask(labels.str.strip().eq(""), np.nan)
    data = load_dataset(frame, target=spec.target, input_kind=spec.input_kind,
                        group_column=spec.group_column, time_column=spec.time_column, features=spec.features)
    if spec.task == "classification":
        if len(pd.unique(data.y)) < 2:
            raise ValueError("Classification needs at least two different answer categories.")
        numeric_y = pd.to_numeric(pd.Series(data.y), errors="coerce")
        if numeric_y.notna().all() and numeric_y.nunique() == len(pd.unique(data.y)):
            predictors = pd.DataFrame(data.X, columns=data.feature_names)
            copies = [c for c in predictors if pd.api.types.is_numeric_dtype(predictors[c])
                      and np.array_equal(predictors[c].to_numpy(), numeric_y.to_numpy())]
            if copies:
                raise ValueError("An input exactly duplicates the answer values. Remove it before training: " + ", ".join(copies))
    return data


def inspect_plan(path, filename, goal, options):
    from paretosignal.automl.registry import list_pipelines, availability, compatible
    from paretosignal.automl.scheduling import depth_policy
    frame, format_defaults, metadata = source_frame(path)
    preset, settings = settings_from_options(options)
    keys = {"target", "task", "input_kind", "split", "group_column", "time_column", "metric", "positive_label",
            "gap", "prefer_equation", "sampling_rate", "max_latency_ms", "max_model_mb", "features"}
    explicit = {k: v for k, v in options.items() if k in keys and v not in (None, "", "auto")}
    overrides = dict(format_defaults, **explicit)
    found = []
    # Match natural column names such as 'sale price' to sale_price without changing the request.
    if not overrides.get("target"):
        for col in frame.columns:
            phrase = re.escape(str(col)).replace("_", r"[ _-]+").replace(r"\-", r"[ _-]+")
            if re.search(r"\b(?:predict|estimate|classify|target(?:\s+column)?\s*(?:is|=|:)?)\s+(?:the\s+)?[\"'`]?" + phrase + r"\b", goal, re.I):
                found.append(str(col))
        if len(found) == 1:
            overrides["target"] = found[0]
    spec = infer_task(goal, frame, **overrides)
    if spec.task != "regression" and spec.target in frame and Path(path).suffix.lower() in {".csv", ".tsv"}:
        # Category names such as '01', '1', and 'NA' must retain their identities.
        labels = pd.read_csv(path, sep="\t" if Path(path).suffix.lower() == ".tsv" else ",",
                             encoding="utf-8-sig", usecols=[spec.target], dtype=str, keep_default_na=False)[spec.target]
        frame[spec.target] = labels.mask(labels.str.strip().eq(""), np.nan)
        spec = infer_task(goal, frame, **overrides)
    questions = list(spec.questions)
    warnings = list(spec.warnings)
    if isinstance(metadata, Dataset):
        if spec.target != "target":
            questions.append("This file embeds its answer labels. Keep target as the outcome, or export a CSV to choose a different answer column.")
        for field, required in (("group_column", "group_id" if metadata.groups is not None else None),
                                ("time_column", "timestamp" if metadata.times is not None else None)):
            if getattr(spec, field) != required:
                questions.append(f"This file's {field.replace('_', ' ')} is supplied by its metadata: {required or 'none'}. Use a CSV to assign a different column role.")
    if len(found) > 1 and "target" not in explicit:
        questions.append("Your description names several possible outcomes. Select the single answer column to predict.")
    unsupported = re.search(r"\b(unsupervised|clustering|object detection|bounding boxes|pixel segmentation|survival analysis)\b", goal, re.I)
    if unsupported:
        questions.append(f"This workflow predicts one labelled category or number per example. {unsupported.group(0).capitalize()} needs a different workflow; clarify a supported prediction goal.")
    if not goal.strip():
        questions.insert(0, "Describe what you want to predict and where the model will be used.")
    data = None
    profile = {}
    folds_report = None
    if spec.target in frame and spec.task != "auto":
        try:
            data = prepare_data(path, spec, (frame, format_defaults, metadata))
            try:
                profile = profile_data(data.X, data.y, spec.task, spec.input_kind)
            except Exception as exc:
                # Loading already validated labels, alignment and supported
                # shapes. A profiling bug must not masquerade as a question.
                raise InspectionFailure("The internal data check could not finish.") from exc
            spec.metric = resolve_metric(spec.task, spec.metric, data.y)
            y, groups, times = data.y, data.groups, data.times
            if times is not None:
                order = np.argsort(times, kind="stable")
                y, times = y[order], times[order]
                groups = None if groups is None else groups[order]
            _, folds_report = make_splits(y, spec.task, folds=settings.folds, seed=settings.seed,
                split=spec.split, groups=groups, times=times, gap=spec.gap)
            warnings.extend(data.warnings + folds_report.get("warnings", []))
            if spec.positive_label is not None and str(spec.positive_label) not in {str(v) for v in data.y}:
                questions.append("Choose a positive label that actually appears in the answer column.")
        except (ValueError, TypeError) as exc:
            questions.append(str(exc))
    if len(frame) < 100:
        warnings.append("There are fewer than 100 labelled examples. Close model rankings may be unstable; more representative labels can be more valuable than more tuning.")
    if isinstance(metadata, dict) and metadata.get("mode") == "images":
        warnings.append("Image search currently compares baseline models on resized RGB pixels. It does not use a pretrained vision network.")
    duplicates = int(frame.duplicated().sum())
    if duplicates:
        warnings.append(f"Found {duplicates} repeated rows. Copies split across folds can overstate performance; use a group column when they belong to the same source.")
    features = data.feature_names if data else []
    excluded = data.excluded_columns if data else []
    if features:
        constant = [c for c in features if c in frame and frame[c].nunique(dropna=False) <= 1]
        if constant:
            warnings.append(f"{len(constant)} input column(s) are constant and cannot distinguish examples.")
    all_specs = list_pipelines(task=spec.task if spec.task != "auto" else None,
                              input_kind=spec.input_kind if spec.input_kind != "auto" else None)
    available, unavailable = [], []
    for candidate in all_specs:
        ok, reason = availability(candidate)
        if ok and data is not None:
            ok, reason = compatible(candidate, profile, spec)
        symbolic = candidate.family in {"pysr", "equation_network", "sparse_equation"}
        if ok and symbolic and settings.symbolic == "off":
            ok, reason = False, "Equation search is disabled for this run."
        elif ok and symbolic and settings.symbolic == "auto" and not spec.prefer_equation:
            if candidate.family in {"pysr", "equation_network"} or len(features) > 12:
                ok, reason = False, "Automatic equation search is reserved for a suitable equation request or a small feature table."
        if ok and (spec.metric == "log_loss" or spec.metric == "roc_auc" and (profile.get("n_classes") or 0) > 2) and not candidate.supports_proba:
            ok, reason = False, "This objective needs native probabilities."
        (available if ok else unavailable).append(candidate if ok else {"name": candidate.name, "id": candidate.id, "reason": reason})
    task_label = "a category" if spec.task == "classification" else "a number" if spec.task == "regression" else "an outcome"
    boundary = {"group": f"test on separate {spec.group_column or 'groups'}", "time": "validate on later observations",
                "iid": "validate on held-out examples"}.get(spec.split, "choose an appropriate validation split")
    summary = (f"Predict {spec.target or 'your chosen outcome'} as {task_label} from {len(features) or 'the selected'} inputs, "
               f"and {boundary}. Optimize {METRIC_LABELS.get(spec.metric, 'the prediction objective').lower()}.")
    evidence = []
    for field in ("target", "task", "input_kind", "metric", "split", "group_column", "time_column"):
        value = getattr(spec, field)
        if value is None:
            continue
        source = "Your setting" if field in explicit else "File metadata" if field in format_defaults else "Goal and data checks"
        explanation = {"target": "This column supplies the known answers and is excluded from predictors.",
            "task": "Category predictions and numerical predictions use different objectives.",
            "input_kind": "Signal windows treat ordered columns as samples; tables treat columns as distinct attributes.",
            "metric": "This is the objective used to compare complete validation results.",
            "split": "This boundary determines which examples can be used to validate each fit.",
            "group_column": "Related examples stay on the same side of each validation split.",
            "time_column": "Dates are ordered before validation; future labels never train an earlier fold."}[field]
        evidence.append({"field": field, "value": value, "source": source, "explanation": explanation})
    distribution = []
    target_summary = None
    if spec.target in frame:
        if spec.task == "classification":
            distribution = [{"label": str(k), "count": int(v)} for k, v in frame[spec.target].value_counts().head(30).items()]
        elif spec.task == "regression":
            vals = pd.to_numeric(frame[spec.target], errors="coerce")
            target_summary = {"min": vals.min(), "max": vals.max(), "mean": vals.mean()}
    # Preview has a bounded number of columns even for long waveform records.
    preview_cols = list(frame.columns[:8])
    if spec.target in frame and spec.target not in preview_cols:
        preview_cols.append(spec.target)
    columns = [{"name": str(c), "type": str(frame[c].dtype), "missing": int(frame[c].isna().sum()),
                "unique": int(frame[c].nunique())} for c in frame.columns]
    spec.questions = list(dict.fromkeys(questions))
    warnings = list(dict.fromkeys(warnings))
    interpretation = dict(spec.to_dict(), summary=summary, features=features, evidence=evidence, warnings=warnings)
    priorities = priority_policy(settings, spec.metric)
    strategy = depth_policy(settings)
    steps = [
        {"title": "Establish a baseline", "description": "Measure a simple predictor using the same validation splits."},
        {"title": "Compare strong starting methods", "description": "Give diverse model families and representations full validation opportunities."},
        {"title": "Challenge and tune", "description": "Try alternatives and adjust promising models within your shared search budget."},
        {"title": "Verify and package", "description": "Refit the selected pipeline, check saved predictions, and export its search audit."}]
    search_explanation = 'Standard search compares and tunes eligible candidates.'
    confirmation_explanation = 'Finalist confirmation is off; selection uses discovery CV.'
    if settings.search_policy == 'adaptive_multifidelity':
        strategy['anchor_target'] = min(strategy['anchor_target'],2,max(1,(settings.max_trials-3)//2))
        strategy['stage_order'] = ['baseline','protected full CV','one-fold screening','full-CV promotion','verified delivery']
        strategy['fidelity'] = 'A one-fold screen cannot be selected; promoted recipes require full CV and a verified refit.'
        strategy['limitation'] = 'Experimental allocation; trial limits and timing may prevent planned stages from finishing.'
        search_explanation = 'Experimental search screens candidates on one training fold, then fully evaluates selected candidates. Screening can miss a strong model.'
        steps = [steps[0],steps[1],
                 {'title':'Screen and promote','description':'Compare candidates on one common training fold, then fully validate selected recipes.'},steps[3]]
    if settings.confirmation_mode == 'common_cv':
        confirmation_explanation = (f'Experimental confirmation requests up to {settings.confirmation_repeats} common-fold repeat(s) for frozen finalists. '
            'It uses training data, reserves budget, and falls back to discovery CV if incomplete. No local experience is used.')
        if settings.confirmation_ensemble:
            confirmation_explanation += ' A frozen ensemble may be compared using nested training-only folds; it requires accuracy-first selection and extra fits. If it wins, its full-training refit must pass verification and resource limits.'
        else:
            confirmation_explanation += ' No ensemble is used.'
        if spec.split == 'time':
            confirmation_explanation += ' Confirmation uses distinct rolling time blocks and retains the declared gap; invalid blocks are skipped or fall back.'
        elif spec.split == 'group' and spec.task == 'regression':
            confirmation_explanation += ' Confirmation rearranges whole groups without mixing them across each fold; invalid partitions are skipped or fall back.'
        steps.insert(-1,{'title':'Confirm finalists','description':'Use common training folds; if any finalist is incomplete, fall back to discovery CV.'})
    payload = {"ready": not questions and data is not None and bool(available),
        "dataset": {"name": filename, "rows": len(frame), "columns": columns,
            "preview": {"columns": preview_cols, "rows": frame[preview_cols].head(6).where(pd.notna(frame[preview_cols].head(6)), None).values.tolist()},
            "input_kind": "images" if isinstance(metadata, dict) else spec.input_kind,
            "missing_cells": int(frame.isna().sum().sum()), "duplicate_rows": duplicates,
            "features": features, "excluded_columns": excluded, "target_distribution": distribution,
            "target_summary": target_summary, "generated_sample": filename.startswith("cesr_example_")},
        "interpretation": interpretation, "profile": profile,
        "plan": {"preset": preset, "budget_s": settings.time_budget_s, "max_trials": settings.max_trials,
            "trial_timeout_s": settings.trial_timeout_s, "folds": folds_report["folds"] if folds_report else settings.folds,
            "candidate_count": len(all_specs), "available_count": len(available),
            "families": sorted({s.family for s in available}), "unavailable": unavailable,
            "metric_label": METRIC_LABELS.get(spec.metric, "Choose the prediction objective"),
            "validation_label": SPLIT_LABELS.get(spec.split, "Choose a validation boundary"),
            "quality_policy": priorities["summary"], "priorities": priorities, "search_depth": settings.search_depth,
            "search_strategy": strategy, "search_explanation":search_explanation,
            "confirmation_explanation":confirmation_explanation,
            "settings": settings.to_dict(), "steps": steps},
        "warnings": warnings, "questions": spec.questions,
        "_task": spec.to_dict(), "_settings": settings.to_dict(), "_options": options,
        "_source_sha256": sha256(path)}
    return json_safe(payload)
