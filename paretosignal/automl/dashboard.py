"""A task-first interface for training and using CeSR models."""
from __future__ import annotations

import hashlib
import io
import json
import os
from copy import deepcopy
import tempfile
import zipfile
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .cli import METRICS, json_text, read_prediction_input, score_predictions
from .contracts import SearchSettings


SOURCES = [
    "Upload my data",
    "Try a machine-fault example",
    "Try a physical-equation example",
    "Try a mixed-table example",
]
PRESETS = {
    "Quick": (60, 16, 12),
    "Balanced": (180, 48, 24),
    "Thorough": (600, 150, 48),
}
METRIC_NAMES = {
    "auto": "Choose from my goal",
    "accuracy": "Overall correct predictions",
    "balanced_accuracy": "Give every class equal importance",
    "f1_macro": "Balance precision and recall across classes",
    "roc_auc": "Rank positive cases above negative cases",
    "average_precision": "Rank uncommon positive cases",
    "log_loss": "Improve class-probability estimates",
    "recall": "Find more positive cases",
    "precision": "Make positive predictions more reliable",
    "f2": "Balance precision and recall, favoring recall",
    "rmse": "Penalize large numerical errors",
    "mae": "Typical absolute numerical error",
    "r2": "Explained variation",
}
CSS = """
<style>
.stApp { background: var(--background-color, #f5f8fc); color: var(--text-color, #14243b); }
.block-container { max-width: 1240px; padding-top: 2rem; padding-bottom: 3rem; }
header[data-testid="stHeader"] { background: var(--background-color, #f5f8fc); }
h1,h2,h3 { font-family: Inter, ui-sans-serif, system-ui, sans-serif; letter-spacing: -.035em; }
h1 { font-weight: 750 !important; }
.cesr-brand { display:flex; align-items:center; gap:10px; margin-bottom:24px; }
.cesr-mark { width:34px; height:34px; border-radius:10px; background:#123e60;
  display:grid; place-items:center; color:#65e1d1; font-weight:800; font-size:23px; }
.cesr-wordmark { font-weight:800; font-size:22px; letter-spacing:-.05em; }
.cesr-version { color:#60748e; font-size:12px; margin-left:7px; }
.cesr-hero { background:#112b46; border-radius:18px; padding:30px 34px 28px;
  margin-bottom:26px; box-shadow:0 8px 26px rgba(22,53,84,.08); color:#fff; }
.cesr-eyebrow { color:#86e0d8; font-size:12px; letter-spacing:.14em; font-weight:700; text-transform:uppercase; }
.cesr-hero h1 { color:#fff; margin:7px 0 10px; font-size:37px; line-height:1.15; }
.cesr-hero p { color:#d7e5f2; max-width:720px; margin:0; font-size:16px; line-height:1.6; }
.cesr-flow { display:flex; flex-wrap:wrap; gap:19px; margin-top:23px; color:#bdd1e5; font-size:13px; }
.cesr-flow strong { color:#8ae4d9; margin-right:5px; }
[data-testid="stVerticalBlockBorderWrapper"] > div { background:var(--secondary-background-color, #fff); border-radius:14px; }
[data-testid="stMetric"] { background:var(--secondary-background-color, #fff); border:1px solid #dce6f0; padding:15px 18px; border-radius:12px; }
[data-testid="stMetricLabel"] { color:var(--text-color, #63748b); opacity:.8; }
[data-testid="stMetricValue"] { color:var(--text-color, #123e60); font-size:28px; }
.stButton > button[kind="primary"] { background:#116b79; border-color:#116b79; font-weight:650; min-height:46px; }
.stButton > button[kind="primary"]:hover { background:#0c5763; border-color:#0c5763; }
[data-testid="stTabs"] button[role="tab"] { font-size:15px; padding-left:16px; padding-right:16px; }
[data-testid="stTabs"] button[aria-selected="true"] { font-weight:700; }
.cesr-small { color:#63748b; font-size:13px; line-height:1.6; }
.cesr-summary { background:#eef7f8; border:1px solid #d1e9e9; border-radius:12px; padding:17px; margin:12px 0; }
@media (max-width:640px) {
 .block-container { padding-top:1rem; }
 .cesr-hero { padding:23px; }
 .cesr-hero h1 { font-size:30px; }
}
</style>
"""


def demo_dataset(source):
    """Small deterministic examples, explicitly separate from benchmark evidence."""
    rng = np.random.default_rng(2026)
    if source == SOURCES[1]:
        n, length = 180, 64
        labels = np.tile(np.array(["normal", "bearing fault", "imbalance"]), n // 3)
        groups = np.repeat(np.arange(15), n // 15)
        t = np.linspace(0, 1, length, endpoint=False)
        values = []
        for i, label in enumerate(labels):
            phase = rng.uniform(-.3, .3)
            base = np.sin(2 * np.pi * 4 * t + phase)
            if label == "bearing fault":
                base = base + .65 * np.sin(2 * np.pi * 14 * t)
            elif label == "imbalance":
                base = 1.9 * base + .3 * np.sin(2 * np.pi * 2 * t)
            values.append(base + rng.normal(0, .17, length) + groups[i] * .006)
        df = pd.DataFrame(values, columns=[f"sample_{i:03d}" for i in range(length)])
        df["machine_id"] = groups
        df["fault"] = labels
        return df, {
            "target": "fault", "input_kind": "signal_window", "group_column": "machine_id",
            "goal": "Identify the type of machine fault from each completed vibration recording. I want the model to work on new machines.",
        }
    if source == SOURCES[2]:
        n = 240
        df = pd.DataFrame({
            "speed": rng.uniform(.2, 5, n),
            "load": rng.uniform(0, 8, n),
            "temperature": rng.uniform(15, 35, n),
        })
        df["power"] = .65 * df.speed ** 2 + 3 * df.load - .15 * df.temperature + 20 + rng.normal(0, .15, n)
        return df, {
            "target": "power", "input_kind": "tabular",
            "goal": "Predict power from speed, load and temperature. I would prefer a simple equation that I can understand.",
        }
    n = 300
    df = pd.DataFrame({
        "temperature": rng.normal(32, 8, n),
        "pressure": rng.uniform(1, 6, n),
        "hours_since_service": rng.uniform(0, 300, n),
        "machine_type": rng.choice(["pump", "compressor", "fan"], n),
        "shift": rng.choice(["day", "night"], n),
    })
    df["downtime_minutes"] = (
        .4 * np.maximum(df.temperature - 25, 0) + .05 * df.hours_since_service
        + df.machine_type.map({"pump": 4., "compressor": 10., "fan": 1.})
        + 2 * (df["shift"] == "night") + rng.normal(0, 1.5, n)
    )
    df.loc[rng.choice(n, 12, replace=False), "pressure"] = np.nan
    return df, {
        "target": "downtime_minutes", "input_kind": "tabular",
        "goal": "Predict downtime in minutes from these measurements and categories. I want small typical prediction errors.",
    }


def training_signature(data_bytes, spec, settings):
    payload = json_text({"task": spec.to_dict(), "settings": settings.to_dict()}).encode()
    return hashlib.sha256(data_bytes + b"\0" + payload).hexdigest()


def invalidate_result(state, signature):
    """A changed task or training input must never display an older model as current."""
    existing = state.get("cesr_result")
    if existing and existing.get("signature") != signature:
        state.pop("cesr_result", None)
        state.pop("cesr_predictions", None)
        state.pop("cesr_test_metrics", None)
        return True
    return False


def _interpret_cached(state, goal, frame, overrides, data_fingerprint):
    """A local language parser is called only when its task inputs change."""
    from .intake import infer_task
    schema = None if frame is None else [(str(c), str(frame[c].dtype)) for c in frame]
    key = hashlib.sha256(json_text({
        "goal": goal, "schema": schema, "overrides": overrides, "data": data_fingerprint,
    }).encode()).hexdigest()
    cache = state.setdefault("cesr_intake_cache", {})
    if key not in cache:
        cache[key] = infer_task(goal, frame, **overrides)
        while len(cache) > 16:
            cache.pop(next(iter(cache)))
    return deepcopy(cache[key])


def bundle_bytes(path):
    path = Path(path)
    if path.is_file() and path.suffix.lower() == ".zip":
        return path.read_bytes()
    if not path.is_dir():
        raise ValueError("The model export did not produce a bundle folder.")
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for item in sorted(path.rglob("*")):
            if not item.is_file() or item.is_symlink():
                continue
            relative = item.relative_to(path)
            if any(part.startswith(".") for part in relative.parts):
                continue
            if item.suffix in {".tmp", ".lock"} or "__pycache__" in relative.parts:
                continue
            archive.write(item, Path("CeSR_model") / relative)
    return output.getvalue()


def _metric_value(value, metric):
    if value is None:
        return "—"
    try:
        number = float(value)
    except (ValueError, TypeError):
        return str(value)
    if not np.isfinite(number):
        return "—"
    if metric in {"accuracy", "balanced_accuracy", "f1_macro", "roc_auc", "average_precision", "recall", "precision", "f2"}:
        return f"{number:.1%}"
    return f"{number:,.4g}"


def _state_reset_for_data(st, fingerprint, defaults):
    if st.session_state.get("cesr_data_fingerprint") == fingerprint:
        return
    st.session_state["cesr_data_fingerprint"] = fingerprint
    for name in ("target", "input_kind", "task", "groups", "time", "features",
                 "metric", "split", "positive", "prediction_upload", "test_upload"):
        st.session_state.pop("cesr_" + name, None)
    if defaults.get("goal"):
        st.session_state["cesr_goal"] = defaults["goal"]


def _optional_capabilities(st):
    from .registry import availability, list_pipelines
    specs = list_pipelines()
    readiness = [availability(spec) for spec in specs]
    st.caption(f"{sum(bool(item[0]) for item in readiness)} pipeline templates are ready in this installation; "
               f"{len(specs)} are registered across supported task types.")
    unavailable = {}
    for spec, (ready, reason) in zip(specs, readiness):
        if not ready:
            unavailable.setdefault(spec.optional_dependency or spec.backend, reason)
    if unavailable:
        st.write("Optional capabilities")
        for backend, reason in unavailable.items():
            st.caption(f"{backend}: {reason}")
    st.caption("A template combines a representation and a learner. CeSR only searches methods compatible with your data and budget.")


def _result_summary(st, result):
    engine = result["engine"]
    report = engine.report_
    selected = getattr(engine, "selected_name_", None) or report.get("selected_pipeline", "Trained model")
    if isinstance(selected, dict):
        selected = selected.get("name", selected.get("id", "Trained model"))
    metric = report.get("metric", result["task"].metric)
    validation = report.get("validation_score")
    search = report.get("search", {})
    elapsed = search.get("elapsed_s", report.get("elapsed_s"))
    completed = search.get("n_completed", report.get("n_completed"))
    if report.get("status") == "baseline_only":
        st.warning("Training finished, but the selected model is the simple baseline. "
                   "This run did not establish a stronger predictor.")
    else:
        st.success("Your model is trained and ready to use.")
    st.subheader(str(selected))
    a, b, c = st.columns(3)
    a.metric("Selection validation", _metric_value(validation, metric))
    b.metric("Completed trials", str(completed) if completed is not None else "—")
    c.metric("Training time", f"{float(elapsed):.1f} s" if elapsed is not None else "—")
    st.caption(f"Objective: {METRIC_NAMES.get(metric, metric)}. Selection validation helps choose the model; "
               "it is not an untouched test score.")
    evaluation = report.get("evaluation")
    if evaluation:
        st.write("Separate evaluation")
        metrics = evaluation.get("metrics", evaluation)
        if isinstance(metrics, dict):
            shown = {k: v for k, v in metrics.items() if isinstance(v, (float, int)) and k not in {"n_rows"}}
            if shown:
                st.dataframe(pd.DataFrame([shown]), hide_index=True, use_container_width=True)
        st.caption("Frozen-model results on the supplied evaluation file. This file must have been kept out of training and model development.")
    if report.get("equation"):
        st.write("Selected equation")
        st.code(str(report["equation"]), language=None)
    d, e = st.columns(2)
    d.download_button(
        "Download trained model", result["bundle"], file_name="CeSR_trained_model.zip",
        mime="application/zip", use_container_width=True, key="cesr_model_download",
    )
    e.download_button(
        "Download training report", json_text(report), file_name="CeSR_training_report.json",
        mime="application/json", use_container_width=True, key="cesr_report_download",
    )
    st.info("Open **Use your model** above to make predictions from a new file.")
    with st.expander("Compare the methods CeSR tried"):
        rows = getattr(engine, "leaderboard_", None)
        if rows:
            frame = pd.DataFrame(rows)
            preferred = ["name", "pipeline", "pipeline_id", "stage", "score", "validation_score", "elapsed_s", "status", "state"]
            columns = [name for name in preferred if name in frame]
            st.dataframe(frame[columns] if columns else frame, hide_index=True, use_container_width=True)
        else:
            st.caption("The detailed search trace is included in the training report.")
    with st.expander("Model details and limitations"):
        for warning in report.get("warnings", []):
            st.warning(str(warning))
        st.json(report)


def _render_builder(st, base):
    from .data import load_dataset

    source = st.selectbox("Start with", SOURCES, key="cesr_source")
    defaults = {}
    frame = None
    uploaded = None
    raw = b""
    file_name = "data.csv"
    if source != SOURCES[0]:
        frame, defaults = demo_dataset(source)
        raw = frame.to_csv(index=False).encode()
        file_name = "CeSR_example.csv"
        _state_reset_for_data(st, hashlib.sha256(raw).hexdigest(), defaults)
        st.caption("This is a generated example for trying the workflow, not a public benchmark result.")
    st.text_area(
        "What do you have, and what should your model do?",
        placeholder="For example: I have labelled vibration recordings. Predict the fault type on new machines, and give every fault type equal importance.",
        height=106, key="cesr_goal",
    )
    goal = st.session_state.get("cesr_goal", "")
    if source == SOURCES[0]:
        uploaded = st.file_uploader(
            "Add your labelled data",
            help="CSV/TSV: one example per row. TS: fixed-length labelled signals. NPZ: numeric X and y arrays. Image ZIP: class-name folders containing PNG/JPEG images; basic classification only.",
            key="cesr_training_upload",
        )
        if uploaded is None:
            if st.session_state.get("cesr_result"):
                st.session_state.pop("cesr_result")
            st.info("Add a labelled dataset, or choose an example above to try the complete workflow.")
            return
        raw, file_name = uploaded.getvalue(), uploaded.name
        _state_reset_for_data(st, hashlib.sha256(raw).hexdigest(), {})
        suffix = Path(file_name).suffix.lower()
        try:
            if suffix in {".csv", ".tsv"}:
                frame = pd.read_csv(io.BytesIO(raw), sep="\t" if suffix == ".tsv" else ",")
        except Exception as exc:
            st.error(f"This file could not be read: {exc}")
            return
    suffix = Path(file_name).suffix.lower()
    initial_overrides = dict(defaults)
    initial_overrides.pop("goal", None)
    if suffix == ".ts":
        initial_overrides["input_kind"] = "signal_window"
    if suffix == ".zip":
        initial_overrides.update(input_kind="tabular", task="classification")
        st.caption("Image ZIP: put each PNG or JPEG directly inside its class folder. This is a 32×32 pixel classification baseline, not a general image model.")
    try:
        initial = _interpret_cached(st.session_state, goal, frame, initial_overrides, hashlib.sha256(raw).hexdigest())
    except Exception as exc:
        st.error(f"Please check the task description: {exc}")
        return
    st.divider()
    main, side = st.columns([1.45, 1], gap="large")
    with main:
        st.subheader("Check what CeSR will learn")
        if frame is not None:
            options = ["Choose a column…"] + list(frame.columns)
            target_default = initial.target if initial.target in frame else defaults.get("target")
            target_index = options.index(target_default) if target_default in options else 0
            target = st.selectbox("What should the model predict?", options, index=target_index, key="cesr_target")
            target = None if target == options[0] else target
        else:
            target = initial.target
            st.caption("The target labels are read from the uploaded data format.")
        kinds = ["A table of features", "One signal per row"]
        input_kind_label = st.selectbox(
            "How are the inputs arranged?", kinds,
            index=int(initial.input_kind == "signal_window"), key="cesr_input_kind",
            help="A signal row contains ordered samples. A feature table can mix numeric measurements and categories.",
        )
        input_kind = "signal_window" if input_kind_label == kinds[1] else "tabular"
        task_labels = ["Infer from my goal and labels", "Predict a category", "Predict a number"]
        task_label = st.selectbox("What kind of output do you need?", task_labels, key="cesr_task")
        task_choice = {"Predict a category": "classification", "Predict a number": "regression"}.get(task_label)
        mode = st.radio("How much time should CeSR spend?", list(PRESETS), index=1, horizontal=True, key="cesr_mode")
        if st.session_state.get("cesr_last_mode") != mode:
            st.session_state["cesr_budget"], st.session_state["cesr_trials"], _ = PRESETS[mode]
            st.session_state["cesr_last_mode"] = mode
        st.caption("Quick: about 1 minute · Balanced: about 3 minutes · Thorough: about 10 minutes")
        columns = list(frame.columns) if frame is not None else []
        roles = ["None"] + [c for c in columns if c != target]
        with st.expander("Adjust data roles and advanced settings"):
            group_default = initial.group_column
            group = st.selectbox(
                "Keep examples from the same person, machine or recording together", roles,
                index=roles.index(group_default) if group_default in roles else 0, key="cesr_groups",
            )
            group = None if group == "None" else group
            time_default = initial.time_column
            time_col = st.selectbox(
                "Time-order column", roles,
                index=roles.index(time_default) if time_default in roles else 0, key="cesr_time",
                help="Use this when future observations must be evaluated after earlier observations.",
            )
            time_col = None if time_col == "None" else time_col
            split_options = ["Choose automatically", "Independent examples", "Separate groups", "Past to future"]
            split_label = st.selectbox("How should new examples be represented?", split_options, key="cesr_split")
            split = dict(zip(split_options, ["auto", "iid", "group", "time"]))[split_label]
            current_task = task_choice or initial.task
            metric_options = [m for m in METRICS if m == "auto" or
                              (m in {"rmse", "mae", "r2"}) == (current_task == "regression")]
            metric = st.selectbox("What should a better model optimize?", metric_options,
                                  format_func=lambda x: METRIC_NAMES[x], key="cesr_metric")
            gap = st.number_input("Rows to keep apart at time boundaries", min_value=0, value=0, step=1)
            if frame is not None:
                available = [c for c in columns if c not in {target, group, time_col}]
                default_features = [c for c in available if not str(c).lower().endswith("_id")
                                    and str(c).lower() not in {"id", "ground_truth_target", "noiseless_target", "truth_noiseless"}]
                chosen_features = st.multiselect("Input columns", available, default=default_features, key="cesr_features")
            else:
                chosen_features = None
            a, b = st.columns(2)
            budget = a.number_input("Training budget (seconds)", min_value=10, max_value=86400, key="cesr_budget", step=10)
            trials = b.number_input("Maximum trials", min_value=2, max_value=10000, key="cesr_trials", step=2)
            c, d = st.columns(2)
            folds = c.number_input("Validation folds", min_value=2, max_value=10, value=3, step=1)
            seed = d.number_input("Reproducibility seed", min_value=0, value=42, step=1)
            e, f = st.columns(2)
            trial_timeout = e.number_input(
                "Maximum time per trial (seconds)", min_value=5, max_value=86400,
                value=min(60, max(10, int(budget) // 3)), step=5,
                help="Each trial also remains within the shared training budget.",
            )
            worker_memory = f.number_input(
                "Worker memory limit (MB)", min_value=128, max_value=131072,
                value=2048, step=256,
                help="Optional Julia-backed search may need at least 4096 MB and a longer trial allowance after one-time setup.",
            )
            symbolic_label = st.selectbox("Equation search", ["Use when relevant", "Include equation search", "Skip equation search"])
            symbolic = dict(zip(["Use when relevant", "Include equation search", "Skip equation search"], ["auto", "on", "off"]))[symbolic_label]
            ensemble = st.checkbox("Allow combinations of complementary models", value=True)
            remember_searches = st.checkbox("Use previous local searches to prioritize models", value=True)
            st.caption("Search experience stays on this computer. It stores data characteristics and validation results, not raw examples. "
                       "Generated examples use a separate history.")
            positive = st.text_input("Positive event label (if the objective needs one)", key="cesr_positive")
            st.caption("Training uses local compute. The standard task interpreter does not need a language-model download or an API key.")
            use_llm = st.checkbox("Use an already-installed local Ollama model to interpret my description", value=False)
            llm_model = st.text_input("Local Ollama model name", placeholder="An installed model name", disabled=not use_llm)
            st.caption("Available model capabilities")
            try:
                _optional_capabilities(st)
            except ImportError:
                st.caption("The method catalogue is available after the core installation.")
        overrides = dict(
            target=target, input_kind=input_kind, group_column=group, time_column=time_col,
            split=split, gap=int(gap), features=chosen_features,
        )
        if task_choice:
            overrides["task"] = task_choice
        if metric != "auto":
            overrides["metric"] = metric
        if positive.strip():
            overrides["positive_label"] = positive.strip()
        if use_llm and llm_model.strip():
            overrides.update(llm_model=llm_model.strip(), llm_endpoint="http://127.0.0.1:11434")
        try:
            spec = _interpret_cached(st.session_state, goal, frame, overrides, hashlib.sha256(raw).hexdigest())
            stream = io.BytesIO(raw)
            stream.name = file_name
            dataset = load_dataset(
                stream, target=spec.target, input_kind=spec.input_kind,
                group_column=spec.group_column, time_column=spec.time_column,
                features=spec.features,
            )
            if suffix == '.zip' and task_choice == 'regression':
                raise ValueError('Class-folder image ZIPs support classification only. For a numeric image target, extract numeric image features and a target column into CSV.')
            if frame is None:
                label_frame = pd.DataFrame({dataset.target or "target": dataset.y})
                label_overrides = dict(overrides, target=dataset.target or "target")
                if not task_choice and getattr(dataset, "task_hint", None):
                    label_overrides["task"] = dataset.task_hint
                spec = _interpret_cached(st.session_state, goal, label_frame, label_overrides, hashlib.sha256(raw).hexdigest())
                spec.input_kind = dataset.input_kind
            spec.features = list(dataset.feature_names)
            spec.target = dataset.target or spec.target
            settings = SearchSettings(
                time_budget_s=float(budget), max_trials=int(trials), shortlist_size=PRESETS[mode][2],
                folds=int(folds), seed=int(seed), trial_timeout_s=float(trial_timeout),
                memory_limit_mb=int(worker_memory),
                ensemble=ensemble, symbolic=symbolic,
                history_path=str(Path(os.environ.get("CESR_HISTORY_DIR", str(base / "outputs" / "search_experience")))
                                 / ("datasets.jsonl" if source == SOURCES[0] else "examples.jsonl")) if remember_searches else None,
            )
            settings.validate()
        except Exception as exc:
            st.warning(str(exc))
            with side:
                st.subheader("Your training plan")
                st.caption("Choose the prediction column and input layout to finish the plan.")
            st.button("Train my model", type="primary", use_container_width=True, disabled=True)
            return
        signature = training_signature(raw, spec, settings)
        if invalidate_result(st.session_state, signature):
            st.info("The training data or task changed. Train again to create a model for this setup.")
        for question in spec.questions:
            st.warning(question)
        for warning in list(dict.fromkeys(spec.warnings + dataset.warnings)):
            st.caption(str(warning))
        start = st.button("Train my model", type="primary", use_container_width=True,
                          disabled=bool(spec.questions), key="cesr_train_button")
    with side:
        with st.container(border=True):
            st.subheader("Your training plan")
            st.write("**Predict**", spec.target or "the supplied target")
            st.write("**Output**", "A category" if spec.task == "classification" else "A number")
            st.write("**Examples**", f"{len(dataset.y):,}")
            st.write("**Inputs**", f"{len(dataset.feature_names):,}")
            st.write("**Validation**", {"group": "New groups", "time": "Later observations", "iid": "Independent examples",
                                      "auto": "Selected from the data roles"}.get(spec.split, spec.split))
            st.write("**Goal**", METRIC_NAMES.get(spec.metric, spec.metric))
            st.write("**Time budget**", f"{float(budget) / 60:g} minutes")
            if spec.max_latency_ms is not None:
                st.write("**Prediction-time limit**", f"{spec.max_latency_ms:g} ms per example")
            if spec.max_model_mb is not None:
                st.write("**Model-size limit**", f"{spec.max_model_mb:g} MiB")
            if spec.max_latency_ms is not None or spec.max_model_mb is not None:
                st.caption("Feasibility is measured on this computer during training.")
            if spec.prefer_equation:
                st.caption("An understandable equation is one of the search priorities.")
        with st.expander("Preview the data"):
            if frame is not None:
                st.dataframe(frame.head(8), hide_index=True, use_container_width=True)
            else:
                st.dataframe(pd.DataFrame(np.asarray(dataset.X)[:8]), hide_index=True, use_container_width=True)
        with st.expander("How your description was interpreted"):
            for assumption in spec.assumptions:
                st.write("• " + str(assumption))
            st.caption("Interpreter: " + spec.parser)
    if start:
        from .engine import AutoML
        run_dir = Path(tempfile.mkdtemp(prefix="cesr_run_"))
        progress_bar = st.progress(0., text="Preparing your modelling task")
        status_box = st.empty()

        def progress(event):
            if isinstance(event, dict):
                message = str(event.get("message", event.get("stage", "Training")))
                fraction = event.get("progress", event.get("fraction"))
                if fraction is not None:
                    progress_bar.progress(min(1., max(0., float(fraction))), text=message)
                status_box.caption(message)
            else:
                status_box.caption(str(event))

        try:
            with st.spinner("CeSR is training, comparing and refining candidate models…"):
                engine = AutoML(spec, settings).fit(
                    dataset.X, dataset.y, groups=dataset.groups, times=dataset.times,
                    feature_names=dataset.feature_names, output_dir=run_dir / "search",
                    progress_callback=progress,
                )
                saved = engine.save(run_dir / "model")
                model_zip = bundle_bytes(saved)
            st.session_state["cesr_result"] = {
                "signature": signature, "engine": engine, "task": engine.task, "bundle": model_zip,
                "run_dir": str(run_dir), "features": list(dataset.feature_names),
                "input_kind": dataset.input_kind,
            }
            progress_bar.progress(1., text="Your model is ready")
            status_box.empty()
        except Exception as exc:
            progress_bar.empty()
            status_box.empty()
            st.error(f"Training could not finish: {exc}")
            st.caption("Your input file was not changed. Review the task and budget, then try again.")
    if st.session_state.get("cesr_result"):
        st.divider()
        _result_summary(st, st.session_state["cesr_result"])


def _render_predictions(st):
    result = st.session_state.get("cesr_result")
    if result is None:
        st.info("Train a model in **Build a model** first. Your trained model will then be available here.")
        return
    st.subheader("Make predictions")
    st.write("Upload new examples with the same input columns. Labels are not required.")
    schema = SimpleNamespace(task=result["task"], feature_names=result["features"])
    empty = pd.DataFrame(columns=result["features"]).to_csv(index=False)
    st.download_button("Download an input template", empty, file_name="CeSR_prediction_template.csv", mime="text/csv")
    uploaded = st.file_uploader("New examples", key="cesr_prediction_upload", help="Use the same input format as training. Image models accept a PNG/JPEG or a ZIP of images.")
    include_probabilities = st.checkbox("Include class probabilities when the selected model provides them", value=False)
    if st.button("Make predictions", type="primary", disabled=uploaded is None):
        try:
            uploaded.seek(0)
            X, input_frame = read_prediction_input(uploaded, schema)
            engine = result["engine"]
            pred = engine.predict(X)
            output = pd.DataFrame({"row": np.arange(1, len(pred) + 1), "prediction": pred})
            if input_frame is not None and 'image_file' in input_frame:
                output.insert(1, 'image_file', input_frame['image_file'].to_numpy())
            if include_probabilities:
                try:
                    probabilities = engine.predict_proba(X)
                    classes = getattr(engine, "classes_", range(probabilities.shape[1]))
                    for i, label in enumerate(classes):
                        output[f"probability_{label}"] = probabilities[:, i]
                except (AttributeError, NotImplementedError, ValueError):
                    st.warning("This selected model does not provide class probabilities. Predictions are still available.")
            st.session_state["cesr_predictions"] = {
                "file_hash": hashlib.sha256(uploaded.getvalue()).hexdigest(), "frame": output,
            }
        except Exception as exc:
            st.error(f"Please check the new data: {exc}")
    saved = st.session_state.get("cesr_predictions")
    if saved and uploaded is not None and saved["file_hash"] == hashlib.sha256(uploaded.getvalue()).hexdigest():
        st.dataframe(saved["frame"], hide_index=True, use_container_width=True)
        st.download_button("Download predictions", saved["frame"].to_csv(index=False),
                           file_name="CeSR_predictions.csv", mime="text/csv")
    st.divider()
    with st.expander("Evaluate with separate labelled data"):
        st.write("Use data that was not used to choose or train this model. Evaluation leaves the trained model unchanged.")
        test_file = st.file_uploader("Separate evaluation file", type=["csv", "tsv", "ts"], key="cesr_test_upload")
        test_target = st.text_input("Label column in the evaluation file", value=result["task"].target or "target")
        if st.button("Evaluate this model", disabled=test_file is None):
            try:
                test_file.seek(0)
                X, frame = read_prediction_input(test_file, schema)
                if frame is not None:
                    if test_target not in frame:
                        raise ValueError(f"Label column {test_target!r} was not found.")
                    y = frame[test_target].to_numpy()
                else:
                    from .data import load_dataset
                    test_file.seek(0)
                    y = load_dataset(test_file, input_kind="signal_window").y
                evaluation = result["engine"].evaluate(X, y)
                metrics = evaluation.get("metrics", evaluation)
                st.session_state["cesr_test_metrics"] = {
                    "file_hash": hashlib.sha256(test_file.getvalue()).hexdigest(), "target": test_target, "metrics": metrics,
                }
            except Exception as exc:
                st.error(f"Evaluation could not finish: {exc}")
        scored = st.session_state.get("cesr_test_metrics")
        if (scored and test_file is not None
                and scored["file_hash"] == hashlib.sha256(test_file.getvalue()).hexdigest()
                and scored.get("target") == test_target):
            metrics = scored["metrics"]
            numbers = {k: v for k, v in metrics.items() if isinstance(v, (float, int))}
            st.dataframe(pd.DataFrame([numbers]), hide_index=True, use_container_width=True)
            if "confusion_matrix" in metrics:
                st.write("Actual labels by predicted labels")
                labels = metrics.get("labels")
                if labels is None:
                    classes = getattr(result["engine"], "classes_", None)
                    if classes is not None and len(classes) == len(metrics["confusion_matrix"]):
                        labels = list(classes)
                    else:
                        labels = list(range(len(metrics["confusion_matrix"])))
                st.dataframe(pd.DataFrame(metrics["confusion_matrix"], index=labels, columns=labels),
                             use_container_width=True)
            st.download_button("Download evaluation", json_text(metrics), file_name="CeSR_evaluation.json", mime="application/json")


def render(base=None):
    import streamlit as st
    st.set_page_config(page_title="CeSR · Your data. Your model.", page_icon="◈", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="cesr-brand"><div class="cesr-mark">∿</div>'
        '<span class="cesr-wordmark">CeSR</span><span class="cesr-version">MODEL STUDIO · 0.14</span></div>'
        '<div class="cesr-hero"><div class="cesr-eyebrow">From a question to a trained model</div>'
        '<h1>Your data. Your model.</h1>'
        '<p>Describe what you want to predict. CeSR explores suitable methods, tunes promising ones, '
        'and gives you a trained model you can use.</p>'
        '<div class="cesr-flow"><span><strong>01</strong> Describe your task</span>'
        '<span><strong>02</strong> Add labelled data</span><span><strong>03</strong> Train</span>'
        '<span><strong>04</strong> Make predictions</span></div></div>',
        unsafe_allow_html=True,
    )
    build, use, about = st.tabs(["Build a model", "Use your model", "How it works"])
    with build:
        _render_builder(st, Path(base) if base else Path.cwd())
    with use:
        _render_predictions(st)
    with about:
        st.subheader("A search shaped by your task")
        st.write("CeSR combines your description with the structure of your data. It prioritizes compatible "
                 "pipelines, gives promising approaches more training effort, and compares the finalists.")
        a, b, c = st.columns(3)
        with a:
            st.markdown("#### Understand")
            st.write("The prediction target, input layout, relevant error measure, and separation between independent examples.")
        with b:
            st.markdown("#### Explore")
            st.write("Complementary representations and model families, with parameter tuning inside the training data.")
        with c:
            st.markdown("#### Deliver")
            st.write("A fitted pipeline, its input schema, an evaluation record, and a way to predict on new examples.")
        st.divider()
        st.write("**Supported here:** labelled feature tables, including categories and missing inputs, and fixed-length "
                 "labelled signal windows. A prepared future target can use chronological validation; this interface "
                 "does not invent a forecasting target or horizon.")
        st.write("**Reading scores:** selection validation is used to choose the model. Evaluate the frozen model "
                 "using a separate labelled file kept out of training and model development.")
        st.write("**Equations:** suitable regression tasks can include equation search. Optional backends appear only when available.")
        st.write("**Search experience:** when enabled, the router can use validation results from earlier local tasks. "
                 "A new installation starts without a pretrained routing history and uses its data-based priorities.")
        with st.expander("Installed capabilities"):
            _optional_capabilities(st)
        with st.expander("Earlier research workspaces"):
            st.write("The earlier blind selector, comparison tools, and scientific workbench remain in the project.")
            st.code("python -m streamlit run legacy_app.py", language="bash")
            st.caption("Historical benchmark reports are preserved. They are not results for this new search engine.")
