"""Translate user goals into an explicit, inspectable task specification.

The default parser is deliberately local and deterministic. An optional local
language model can suggest the same constrained fields; explicit user choices
always win and schema checks still apply. Neither parser determines a winning
model or declares a requested performance threshold achieved.
"""
from __future__ import annotations

from dataclasses import fields
import re
from typing import Any

import numpy as np
import pandas as pd

from .contracts import TaskSpec
from .data import GROUP_ALIASES, TARGET_ALIASES, TIME_ALIASES


TASKS = {"auto", "classification", "regression"}
INPUT_KINDS = {"auto", "tabular", "signal_window"}
SPLITS = {"auto", "iid", "group", "time"}
METRICS = {"auto", "accuracy", "balanced_accuracy", "f1_macro", "roc_auc",
           "average_precision", "log_loss", "recall", "precision", "f2", "rmse", "mae", "r2"}


def _affirmative(text, pattern):
    """Recognize nearby simple negation instead of routing on isolated keywords."""
    for match in re.finditer(pattern, text, flags=re.I):
        previous = text[max(0, match.start() - 55):match.start()]
        clause = re.split(r"[,.;!?]|\bbut\b|\bhowever\b", previous)[-1]
        words = re.findall(r"\b[\w']+\b", clause)[-6:]
        if any(w in {"not", "no", "never", "without", "don't", "dont", "isn't", "isnt"} for w in words):
            continue
        return True
    return False


def _column_mentioned_as(text, columns, role):
    found = []
    verbs = {"target": r"(?:predict|estimate|classify|target(?:\s+column)?\s*(?:is|=|:)?|output(?:\s+column)?\s*(?:is|=|:)?)",
             "group": r"(?:group(?:\s+by)?|subject(?:\s+column)?\s*(?:is|=|:)|independent\s+unit\s*(?:is|=|:))",
             "time": r"(?:time(?:stamp)?(?:\s+column)?\s*(?:is|=|:)|sort\s+by|ordered\s+by)"}
    for column in columns:
        name = re.escape(str(column))
        if _affirmative(text, verbs[role] + r"\s*[`\"']?" + name + r"(?=[`\"'\s,.;!?]|$)"):
            found.append(str(column))
    return found[0] if len(found) == 1 else None


def _resolve_column(value, columns):
    matches = [str(c) for c in columns if str(c).casefold() == str(value).casefold()]
    return matches[0] if len(matches) == 1 else value


def _informal_target(text, columns):
    """Match a single named outcome in a request, stopping before input phrases."""
    match = re.search(r"\b(?:predict|forecast|estimate|guess|tell\s+me|figure\s+out|find\s+out)\b([^.;!?]{0,100})", text, re.I)
    if not match or not _affirmative(text, re.escape(match.group(0))):
        return None
    phrase = re.split(r"\b(?:from|using|based\s+on|with|given)\b", match.group(1), maxsplit=1, flags=re.I)[0]
    if re.search(r"\b(?:not|never|without|don't|dont)\b", phrase, re.I):
        return None
    phrase = re.sub(r"[^a-z0-9]+", " ", phrase.casefold()).strip()
    candidates = []
    for column in columns:
        words = re.sub(r"[^a-z0-9]+", " ", str(column).casefold()).strip()
        if len(words) >= 3 and re.search(r"(?<!\w)" + re.escape(words) + r"(?!\w)", phrase):
            candidates.append(str(column))
    return candidates[0] if len(candidates) == 1 else None


def infer_task(goal: str, data: pd.DataFrame | None = None, **overrides) -> TaskSpec:
    """Interpret a goal while preserving all explicit non-auto user selections.

    Optional ``llm_model``/``llm_endpoint`` invoke an installed local Ollama model
    using column names/types only. No numerical rows or labels leave the process.
    Unresolved information is returned in ``questions`` rather than fabricated.
    """
    if not isinstance(goal, str):
        raise TypeError("Describe your task in text.")
    text = goal.strip()
    lowered = text.casefold()
    if data is not None:
        data = data.copy(deep=False)
        data.columns = [str(c) for c in data.columns]
    llm_model = overrides.pop("llm_model", None)
    llm_endpoint = overrides.pop("llm_endpoint", "http://127.0.0.1:11434")
    llm_timeout = overrides.pop("llm_timeout", 20.0)
    allowed_fields = {f.name for f in fields(TaskSpec)}
    unknown = set(overrides) - allowed_fields
    if unknown:
        raise TypeError("Unknown task options: " + ", ".join(sorted(unknown)))
    explicit = {k: v for k, v in overrides.items() if v is not None and v != "auto"}
    spec = TaskSpec(goal=text)
    columns = [] if data is None else [str(c) for c in data.columns]
    if len(columns) != len(set(columns)):
        raise ValueError("Column names must be unique.")
    inferred = {}
    if llm_model:
        from .llm import parse_with_local_llm
        try:
            inferred = parse_with_local_llm(text, data, model=llm_model,
                                           endpoint=llm_endpoint, timeout=float(llm_timeout))
            spec.parser = "local_llm+validated_rules"
            spec.assumptions.append("A local language model suggested task fields; explicit controls and data checks take precedence.")
        except (ValueError, RuntimeError) as exc:
            spec.warnings.append("Local language interpretation was unavailable; used the built-in parser. " + str(exc))
            spec.parser = "rules_fallback"
    # Treat LLM fields as a soft proposal, never as executable instructions.
    for key, value in inferred.items():
        if key in allowed_fields and key not in {"goal", "parser", "warnings", "questions", "assumptions"}:
            setattr(spec, key, value)
    if not spec.target:
        spec.target = _column_mentioned_as(text, columns, "target")
    if not spec.target:
        spec.target = _informal_target(text, columns)
        if spec.target:
            spec.assumptions.append(f"Proposed {spec.target!r} because its name appears in the requested outcome; please confirm.")
    if not spec.target:
        aliases = [c for c in columns if c.casefold() in TARGET_ALIASES]
        if len(aliases) == 1:
            spec.target = aliases[0]
            spec.assumptions.append(f"Using {spec.target!r} as the target because it is the only conventional label column.")
    if not spec.target and _affirmative(lowered, r"\bseizures?\b"):
        # This proposes a label only when one clearly named seizure column exists.
        # Similar-looking timing and score columns must be confirmed by the user.
        candidates = [c for c in columns if re.fullmatch(r"(?:is_)?seizure(?:s|_label|_class|_status|_outcome|_event)?", c.casefold())]
        if len(candidates) == 1:
            spec.target = candidates[0]
            spec.assumptions.append(f"The seizure-related column {spec.target!r} is a proposed outcome; confirm what it labels.")
        elif len(candidates) > 1:
            spec.questions.append("Which seizure column is the outcome you want to predict?")
    for key, value in explicit.items():
        setattr(spec, key, value)
    for key in ("target", "group_column", "time_column"):
        value = getattr(spec, key)
        if value is not None and columns:
            setattr(spec, key, _resolve_column(value, columns))
    if data is not None:
        if spec.target is None:
            spec.questions.append("Which column do you want to predict?")
        elif spec.target not in columns:
            spec.questions.append(f"Target column {spec.target!r} was not found; choose a column in this file.")
    elif spec.target is None:
        spec.assumptions.append("The labelled input format or target control must supply the target.")

    is_classification = _affirmative(lowered, r"\b(classif(?:y|ication|ier)|categor(?:y|ies|ical)|class\s+label|detect\s+(?:a\s+|the\s+)?(?:fault|disease|event|failure)|recogniz(?:e|ing)\s+.*class)\b")
    is_regression = _affirmative(lowered, r"\b(regression|continuous\s+(?:value|target|output)|predict\s+(?:a\s+)?number|estimate\s+(?:a\s+)?(?:value|amount)|numerical\s+target)\b")
    if spec.task == "auto":
        if is_classification and not is_regression:
            spec.task = "classification"
        elif is_regression and not is_classification:
            spec.task = "regression"
        elif is_classification and is_regression:
            spec.questions.append("Should the output be a category or a numerical value?")
        if spec.task == "auto" and data is not None and spec.target in columns:
            target = data[spec.target]
            nonmissing = target.dropna()
            n_unique = nonmissing.nunique()
            if not pd.api.types.is_numeric_dtype(nonmissing) or pd.api.types.is_bool_dtype(nonmissing):
                spec.task = "classification"
                spec.assumptions.append("A categorical/text target is interpreted as classification.")
            elif n_unique >= 2:
                numeric = nonmissing.to_numpy(dtype=float)
                integer = np.isfinite(numeric).all() and np.equal(numeric, np.floor(numeric)).all()
                small_label_set = n_unique <= min(20, max(2, int(np.sqrt(max(len(nonmissing), 1)))))
                if integer and small_label_set:
                    spec.task = "classification"
                    spec.assumptions.append("The small set of integer target values is treated as category labels; choose numerical prediction if these are measured quantities.")
                else:
                    spec.task = "regression"
                    spec.assumptions.append("The numerical target is interpreted as a continuous prediction.")
            else:
                spec.questions.append("The target has fewer than two distinct values; supply examples with varying outcomes.")
    if spec.task == "auto" and data is not None and not spec.questions:
        spec.questions.append("Should the model predict a category or a numerical value?")

    if "input_kind" not in explicit:
        signal_words = _affirmative(lowered, r"\b(waveforms?|signal\s+windows?|time[- ]series\s+windows?|vibration\s+(?:recordings?|windows?|signals?)|ecg|eeg|emg|ordered\s+(?:time\s+)?samples)\b")
        sample_columns = [c for c in columns if re.fullmatch(r"(?:sample|signal|s|timepoint)[_ ]?\d+", c, re.I)]
        if signal_words or len(sample_columns) >= 4:
            spec.input_kind = "signal_window"
            spec.assumptions.append("Each row is treated as one fixed-length signal window, with samples ordered across predictor columns.")
        elif spec.input_kind == "auto":
            spec.input_kind = "tabular"
    wants_future = _affirmative(lowered, r"\b(forecast(?:ing)?|future|ahead|tomorrow|next\s+(?:(?:\d+|one|two|three|four|five|six|twelve)\s+)?(?:hours?|days?|weeks?|months?|minutes?|values?|readings?)|before\s+it\s+happens|before\s+(?:a\s+|the\s+)?(?:failure|event|fault)\s+(?:occurs?|happens?))\b")
    wants_new_group = _affirmative(lowered, r"\b(unseen|new|different)\s+(?:patients?|subjects?|people|machines?|devices?|recordings?|sites?)\b")
    if not spec.group_column and "group_column" not in explicit:
        spec.group_column = _column_mentioned_as(text, columns, "group")
        if not spec.group_column and data is not None:
            group_candidates = [c for c in columns if c.casefold() in GROUP_ALIASES and c != spec.target
                                and (data[c].duplicated().any() or wants_new_group)]
            if len(group_candidates) == 1:
                spec.group_column = group_candidates[0]
                spec.assumptions.append(f"Using {spec.group_column!r} to keep repeated entities out of both sides of a validation split.")
            elif len(group_candidates) > 1:
                spec.questions.append("Which identifier represents independent entities for validation? " + ", ".join(group_candidates))
    if not spec.time_column and (wants_future or spec.split == "time"):
        spec.time_column = _column_mentioned_as(text, columns, "time")
        times = [c for c in columns if c.casefold() in TIME_ALIASES and c != spec.target]
        if spec.time_column is None and len(times) == 1:
            spec.time_column = times[0]
    if spec.split == "auto":
        spec.split = "time" if wants_future or spec.time_column else "group" if spec.group_column else "iid"
    if wants_new_group and not spec.group_column:
        spec.questions.append("Which column identifies the people, machines, or other entities that must be kept separate?")
    if spec.split == "time" and spec.group_column:
        spec.questions.append("Combined future-time and unseen-group validation is not supported in this release; choose the deployment boundary explicitly.")
    if spec.split == "iid" and spec.group_column:
        spec.questions.append("A group identifier was provided; choose group validation to keep repeated entities separate.")
    if spec.split == "group" and not spec.group_column:
        spec.questions.append("Choose the group identifier column for group-isolated validation.")
    if spec.split == "time" and not spec.time_column:
        spec.assumptions.append("Chronological validation will use the current row order because no time column was supplied.")
    if wants_future:
        spec.warnings.append("Forecasting requires a target already aligned to the desired future outcome and features available at prediction time. This release does not automatically generate horizons or lag tables.")
    if _affirmative(lowered, r"\bseizures?\b"):
        spec.warnings.append("Check whether the label marks a seizure already occurring or a future seizure, and the prediction horizon. CeSR does not create future seizure labels automatically; keep patient recordings separate when evaluating new patients.")
    if spec.metric == "auto":
        rare = _affirmative(lowered, r"\b(rare|minority|imbalanc\w*|recall|sensitivity|false\s+negatives?|miss(?:ed|ing)?\s+(?:a\s+|the\s+)?(?:faults?|events?|failures?|cases?))\b")
        if spec.task == "classification":
            if _affirmative(lowered, r"\b(?:log[- ]loss|cross[- ]entropy)\b"):
                spec.metric = "log_loss"
            elif _affirmative(lowered, r"\bf2\b"):
                spec.metric = "f2"
            elif _affirmative(lowered, r"\b(?:maximize|optimise|optimize|prioritize|prioritise|use)\s+(?:positive[- ]class\s+)?(?:recall|sensitivity)\b"):
                spec.metric = "recall"
            elif _affirmative(lowered, r"\b(?:maximize|optimise|optimize|prioritize|prioritise|use)\s+precision\b"):
                spec.metric = "precision"
            elif _affirmative(lowered, r"\b(?:pr[- ]auc|average\s+precision)\b"):
                spec.metric = "average_precision"
            elif _affirmative(lowered, r"\b(?:roc[- ]auc|auc)\b"):
                spec.metric = "roc_auc"
            elif _affirmative(lowered, r"\bf1\b"):
                spec.metric = "f1_macro"
            elif _affirmative(lowered, r"\baccuracy\b") and not rare:
                spec.metric = "accuracy"
            else:
                imbalance = False
                if data is not None and spec.target in columns:
                    counts = data[spec.target].value_counts()
                    imbalance = len(counts) > 1 and counts.max() / counts.min() >= 1.5
                spec.metric = "balanced_accuracy" if rare or imbalance else "accuracy"
                if rare:
                    spec.assumptions.append("Balanced accuracy gives each class equal importance. It does not guarantee a requested recall or false-alarm threshold.")
        elif spec.task == "regression":
            spec.metric = "mae" if _affirmative(lowered, r"\b(?:mae|mean\s+absolute|absolute\s+error)\b") else "r2" if re.search(r"\br\s*\^?2\b|r-squared", lowered) else "rmse"
    if "prefer_equation" not in explicit:
        spec.prefer_equation = _affirmative(lowered, r"\b(equation|formula|symbolic|physical\s+law|mathematical\s+relationship)\b")
    if "max_latency_ms" not in explicit and spec.max_latency_ms is None:
        latency = re.search(r"(?:predict(?:ion|ing)?|inference|latency|respond|response)[^.;\n]{0,45}?(?:under|below|within|at most|less than|<=|maximum(?: of)?)\s*(\d+(?:\.\d+)?)\s*(ms|milliseconds?|seconds?|s)\b", lowered)
        if latency and _affirmative(lowered, re.escape(latency.group(0))):
            value = float(latency.group(1)) * (1000 if latency.group(2) in {"s", "second", "seconds"} else 1)
            spec.max_latency_ms = value
            spec.assumptions.append(f"Prediction-time requirement recorded as at most {value:g} ms per example; actual measured feasibility will be reported.")
    if "max_model_mb" not in explicit and spec.max_model_mb is None:
        size = re.search(r"(?:saved\s+model|model\s+size|model)[^.;\n]{0,35}?(?:under|below|at most|less than|<=|maximum(?: of)?)\s*(\d+(?:\.\d+)?)\s*(mb|mib|kb|kib)\b", lowered)
        if size and _affirmative(lowered, re.escape(size.group(0))):
            factors = {"mb": 1_000_000 / 1024 ** 2, "mib": 1.0, "kb": 1_000 / 1024 ** 2, "kib": 1 / 1024}
            value = float(size.group(1)) * factors[size.group(2)]
            spec.max_model_mb = value
            spec.assumptions.append(f"Saved-model size requirement recorded as {value:g} MiB; actual measured feasibility will be reported.")
    if spec.prefer_equation and spec.task == "classification":
        spec.warnings.append("Equation search is currently a regression branch; the classification search will return a predictive pipeline.")
    if re.search(r"\b(?:at least|minimum|over|above|guarantee)\s*\d+(?:\.\d+)?\s*%", lowered):
        spec.warnings.append("Requested performance percentages are goals, not guarantees; actual validation determines the reported result.")
    for key, value in explicit.items():
        if key not in {"assumptions", "warnings", "questions"}:
            setattr(spec, key, value)
    if spec.metric in {"recall", "precision", "f2", "average_precision"} and spec.positive_label is None:
        spec.questions.append("Which label is the positive event for the selected objective?")
    validate_task_spec(spec)
    spec.questions = list(dict.fromkeys(spec.questions))
    spec.assumptions = list(dict.fromkeys(spec.assumptions))
    spec.warnings = list(dict.fromkeys(spec.warnings))
    return spec


def validate_task_spec(spec: TaskSpec) -> None:
    for key, allowed in (("task", TASKS), ("input_kind", INPUT_KINDS), ("split", SPLITS), ("metric", METRICS)):
        if getattr(spec, key) not in allowed:
            raise ValueError(f"Unsupported {key}: {getattr(spec, key)!r}.")
    if isinstance(spec.gap, bool) or int(spec.gap) != spec.gap or spec.gap < 0:
        raise ValueError("The chronological gap must be a nonnegative integer.")
    if spec.sampling_rate is not None and (not np.isfinite(spec.sampling_rate) or spec.sampling_rate <= 0):
        raise ValueError("Sampling rate must be positive and finite.")
    for name in ("max_latency_ms", "max_model_mb"):
        value = getattr(spec, name)
        if value is not None and (not np.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be positive and finite.")
    classification_metrics = {"accuracy", "balanced_accuracy", "f1_macro", "roc_auc", "average_precision", "log_loss", "recall", "precision", "f2"}
    if spec.task == "regression" and spec.metric in classification_metrics:
        raise ValueError("The selected metric applies to categories, not continuous values.")
    if spec.task == "classification" and spec.metric in {"rmse", "mae", "r2"}:
        raise ValueError("The selected metric applies to numerical predictions, not categories.")
