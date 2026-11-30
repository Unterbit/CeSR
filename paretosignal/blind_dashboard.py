"""Streamlit surface for the same train/freeze/evaluate CLI used in benchmarks."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from io import BytesIO, StringIO
from pathlib import Path
import hashlib
import json
import uuid
import zipfile

import pandas as pd
import streamlit as st
from threadpoolctl import threadpool_limits

from .blind_cli import main as blind_cli


def _stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding="utf8")


def _run(arguments, log_path):
    output = StringIO()
    try:
        with redirect_stdout(output), redirect_stderr(output), threadpool_limits(limits=1):
            result = blind_cli(arguments)
        if result != 0:
            raise RuntimeError(f"CeSR command returned {result}")
    finally:
        Path(log_path).write_text(output.getvalue(), encoding="utf8")


def _preview(upload):
    return pd.read_csv(BytesIO(upload.getvalue()), nrows=6)


def _default_target(columns, preferred=None):
    for name in (preferred, "target", "label", "class", "y"):
        if name in columns:
            return columns.index(name)
    return len(columns) - 1


def _zip_run(folder):
    data = BytesIO()
    with zipfile.ZipFile(data, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(Path(folder).rglob("*")):
            if path.is_file() and not path.is_symlink():
                archive.write(path, path.relative_to(folder))
    return data.getvalue()


def _show_training(run):
    report = _json(run / "train" / "search.json")
    config = _json(run / "dashboard.json")
    st.subheader("Frozen model")
    st.success(f"Selected {report['selected']} and fitted it to all {report['training_rows']:,} training examples.")
    st.caption(f"Training file: {config['uploaded_name']} · Task: {report['task']} · "
               f"Selection metric: {report['metric']} · {report['folds_actual']} folds × {report['repeats']} repeat(s) · Seed {report['seed']}")
    for warning in report.get("warnings", []):
        st.warning(warning)
    ranking = pd.DataFrame(report["ranking"])
    ranking.insert(0, "selected", ranking.candidate == report.get("selected_policy",report["selected"]))
    columns = [c for c in ("selected", "candidate", "metric_value", "fold_std", "folds_completed", "wall_seconds") if c in ranking]
    st.dataframe(ranking[columns], use_container_width=True, hide_index=True)
    if 'final_policy_state' in report:
        st.markdown('**Selected model families and training-only weights**')
        st.dataframe(pd.DataFrame(report['final_policy_state']['members']),use_container_width=True,hide_index=True)
    st.caption("Cross-validation scores choose the model. They are optimistic selection scores; use the separate test evaluation below to measure held-out performance.")
    failures = report.get("failed_candidates", [])
    with st.expander(f"Candidate failures ({len(failures)}) and full search details"):
        if failures:
            st.dataframe(pd.DataFrame(failures), use_container_width=True, hide_index=True)
        else:
            st.write("All requested candidates completed cross-validation and the chosen model was fitted successfully.")
        st.json(report)
    return config, report


def _show_evaluation(evaluation):
    report = _json(evaluation / "evaluation.json")
    context_file = evaluation / "dashboard_evaluation.json"
    context = _json(context_file) if context_file.exists() else {}
    st.subheader("Frozen-model test results")
    st.caption(f"Test file: {context.get('uploaded_name', 'saved test file')} · {report['n']:,} labeled examples")
    names = ("accuracy", "balanced_accuracy", "f1_macro") if "accuracy" in report else ("rmse", "mae", "r2")
    columns = st.columns(len(names))
    for column, name in zip(columns, names):
        value = report.get(name)
        display = "Unavailable" if value is None else (f"{value:.2%}" if name in ("accuracy", "balanced_accuracy", "f1_macro") else f"{value:.6g}")
        column.metric(name.replace("_", " ").upper() if name in ("rmse", "mae", "r2") else name.replace("_", " ").title(), display)
    for warning in report.get("warnings", []):
        st.warning(warning)
    if "confusion_matrix" in report:
        labels = report["labels"]
        matrix = pd.DataFrame(report["confusion_matrix"],
                              index=["Actual " + str(label) for label in labels],
                              columns=["Predicted " + str(label) for label in labels])
        st.markdown("**Confusion matrix**")
        st.dataframe(matrix, use_container_width=True)
    prediction_path = evaluation / "predictions.csv"
    st.download_button("Download test predictions", prediction_path.read_bytes(),
                       file_name="cesr_test_predictions.csv", mime="text/csv", key="blind_prediction_download")
    with st.expander("Per-class results, uncertainty, and evaluation details"):
        st.json(report)


def render(base):
    base = Path(base)
    st.subheader("Blind model selection")
    st.caption("Research selector · CeSR v0.13 · Nested validation for individual-model and ensemble selection.")
    st.info("Experimental v0.13: the frozen public study met 2 of 7 strongest published point targets. WindTurbinePower regression improved substantially; average classification accuracy did not improve. Use the separate test evaluation to measure your dataset's result. Full evidence is in reports/v13_analysis.")
    st.write("Upload labeled training data to compare candidate models by cross-validation. CeSR then freezes the chosen model and evaluates a separate labeled test file.")
    st.markdown("### 1. Select and freeze a model")
    training = st.file_uploader("Labeled TRAIN file", type=["csv", "ts"], key="blind_train_upload",
                                help="CSV: numeric predictors and a labeled target column. TS: fixed-length univariate signal windows with encoded labels.")
    if training is not None:
        signature = hashlib.sha256(training.getvalue()).hexdigest()
        if st.session_state.get("blind_training_signature") != signature:
            st.session_state["blind_training_signature"] = signature
            st.session_state.pop("blind_active_run", None)
            st.session_state.pop("blind_active_evaluation", None)
    else:
        signature = None

    left, middle, right = st.columns(3)
    with left:
        kind = st.selectbox("Input kind", ["signal_window", "tabular"],
                            format_func=lambda value: "Ordered signal windows" if value == "signal_window" else "Numeric tabular predictors", key="blind_kind")
    with middle:
        task = st.selectbox("Task", ["auto", "classification", "regression"], key="blind_task",
                            help="Auto infers the task from labels. Set it explicitly for ambiguous integer-valued targets.")
    with right:
        metric = st.selectbox("Selection metric", ["auto", "accuracy", "balanced_accuracy", "f1_macro", "rmse", "mae", "r2"],
                              key="blind_metric", help="Auto uses balanced accuracy for imbalanced classification, accuracy for other classification, and RMSE for regression.")

    target, group, training_valid = None, None, training is not None
    if training is not None and Path(training.name).suffix.lower() == ".csv":
        try:
            preview = _preview(training)
            fields = list(preview.columns)
            if len(fields) < 2:
                raise ValueError("Provide a target column and at least one numeric predictor.")
            a, b = st.columns(2)
            with a:
                target = st.selectbox("Training target column", fields, index=_default_target(fields), key="blind_target_" + signature[:12])
            with b:
                group = st.selectbox("Group / subject column", ["(none)"] + [c for c in fields if c != target],
                                     key="blind_group_" + signature[:12],
                                     help="Keep examples from the same patient, subject, or recording together during validation.")
                group = None if group == "(none)" else group
            with st.expander("Training data preview"):
                st.dataframe(preview, use_container_width=True, hide_index=True)
        except Exception as exc:
            training_valid = False
            st.error(f"Training CSV could not be read: {exc}")
    elif training is not None:
        st.caption("TS files provide their labels directly. Each row must contain one equal-length, univariate signal.")

    with st.expander("Validation and search settings", expanded=False):
        engine=st.selectbox('Selection engine',['nested','v12'],key='blind_engine',
                            format_func=lambda value:'Nested family selection (v0.13)' if value=='nested' else 'Flat candidate search (v0.12)')
        split = st.selectbox("Validation split", ["auto", "stratified", "kfold", "group", "chronological"], key="blind_split",
                             help="Auto respects a supplied group column. Chronological validation uses the current row order and requires one repeat.")
        a, b, c = st.columns(3)
        with a:
            folds = st.number_input("Cross-validation folds", min_value=2, max_value=10, value=5, step=1, key="blind_folds")
        with b:
            repeats = st.number_input("Cross-validation repeats", min_value=1, max_value=5, value=1, step=1, key="blind_repeats")
        with c:
            seed = st.number_input("Random seed", min_value=0, max_value=2147483647, value=42, step=1, key="blind_seed")
        gap = st.number_input("Chronological gap (rows)", min_value=0, value=0, step=1, disabled=split != "chronological", key="blind_gap")
        inner_folds=st.number_input('Inner validation folds',min_value=2,max_value=5,value=3,step=1,disabled=engine!='nested',key='blind_inner_folds')
        rocket = st.checkbox("Include MiniROCKET and MultiROCKET candidates", value=True, key="blind_rocket")
        st.caption("The search has a fixed candidate roster. Runtime depends on the dataset; the first ROCKET run can include compilation.")

    if training is None:
        st.info("Upload a TRAIN file to start. The TEST uploader appears after a model has been selected and frozen.")
    if st.button("Train and freeze model", type="primary", disabled=not training_valid, key="blind_train_button"):
        run = base / "reports" / "blind_dashboard" / ("run_" + _stamp())
        inputs = run / "inputs"; inputs.mkdir(parents=True, exist_ok=False)
        train_path = inputs / ("training" + Path(training.name).suffix.lower())
        train_path.write_bytes(training.getvalue())
        arguments = ["train", "--data", str(train_path), "--kind", kind, "--task", task,
                     '--engine',engine,'--inner-folds',str(int(inner_folds)),
                     "--metric", metric, "--split", split, "--gap", str(int(gap) if split == "chronological" else 0),
                     "--folds", str(int(folds)), "--repeats", str(int(repeats)), "--seed", str(int(seed)),
                     "--out", str(run / "train")]
        if target:
            arguments += ["--target", target]
        if group:
            arguments += ["--groups", group]
        if not rocket:
            arguments += ["--without-minirocket"]
        try:
            with st.spinner("Comparing training-fold candidates and fitting the selected model…"):
                _run(arguments, run / "train.log")
            _write_json(run / "dashboard.json", {"uploaded_name": training.name, "training_sha256": signature,
                        "target": target, "groups": group, "kind": kind, "arguments": arguments,
                        "created_utc": datetime.now(timezone.utc).isoformat()})
            st.session_state["blind_active_run"] = str(run)
            st.session_state.pop("blind_active_evaluation", None)
        except Exception as exc:
            st.error(f"Training failed: {type(exc).__name__}: {exc}")
            with st.expander("Training log"):
                st.code((run / "train.log").read_text(encoding="utf8"), language="text")

    active = st.session_state.get("blind_active_run")
    if not active:
        return
    run = Path(active)
    if not (run / "train" / "model.joblib").exists():
        st.error("The saved model for this session could not be found. Start a new training run.")
        return
    config, _ = _show_training(run)
    st.markdown("### 2. Evaluate the frozen model")
    test = st.file_uploader("Labeled TEST file", type=["csv", "ts"], key="blind_test_" + run.name)
    test_target, test_group, test_valid = None, None, test is not None
    if test is not None and Path(test.name).suffix.lower() == ".csv":
        try:
            columns = list(_preview(test).columns)
            test_target = st.selectbox("Test target column", columns, index=_default_target(columns, config.get("target")), key="blind_test_target_" + run.name)
            test_group = config.get("groups")
            if test_group and test_group not in columns:
                raise ValueError(f"The training group column '{test_group}' is required in the test CSV.")
            st.caption("Predictor columns and their order are taken from the saved training schema.")
        except Exception as exc:
            test_valid = False
            st.error(f"Test CSV could not be read: {exc}")
    elif test is not None and config.get("groups"):
        test_valid = False
        st.error("This model used a group column. Supply a test CSV with the same group column to verify independent groups.")
    allow_overlap = st.checkbox("Allow exact repeated feature rows in a documented official train/test split", value=False,
                                key="blind_allow_overlap_" + run.name,
                                help="The default rejects exact feature rows found in training. An explicit exception is recorded in the evaluation report.")
    if st.button("Evaluate frozen model", type="primary", disabled=not test_valid, key="blind_evaluate_button_" + run.name):
        tag = "evaluation_" + _stamp()
        test_input = run / "inputs" / (tag + Path(test.name).suffix.lower())
        test_input.write_bytes(test.getvalue())
        destination = run / "evaluations" / tag
        arguments = ["evaluate", "--model", str(run / "train" / "model.joblib"), "--data", str(test_input), "--out", str(destination)]
        if test_target:
            arguments += ["--target", test_target]
        if test_group:
            arguments += ["--groups", test_group]
        if allow_overlap:
            arguments += ["--allow-row-overlap"]
        try:
            with st.spinner("Scoring the saved model on the labeled test data…"):
                _run(arguments, run / (tag + ".log"))
            _write_json(destination / "dashboard_evaluation.json", {"uploaded_name": test.name, "arguments": arguments})
            st.session_state["blind_active_evaluation"] = str(destination)
        except Exception as exc:
            st.error(f"Evaluation failed: {type(exc).__name__}: {exc}")
    evaluation = st.session_state.get("blind_active_evaluation")
    if evaluation and (Path(evaluation) / "evaluation.json").exists():
        _show_evaluation(Path(evaluation))
    st.download_button("Download complete run (ZIP)", _zip_run(run), file_name="CeSR_blind_model_selection.zip",
                       mime="application/zip", key="blind_complete_download")
    st.caption("The complete run includes the frozen model, settings, cross-validation predictions, uploaded data, logs, and any completed test evaluations.")
