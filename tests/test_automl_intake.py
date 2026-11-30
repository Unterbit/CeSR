import io
import json

import numpy as np
import pandas as pd
import pytest

from paretosignal.automl.data import load_dataset, profile_data, dataset_fingerprint, normalize_times
from paretosignal.automl.intake import infer_task
from paretosignal.automl.llm import parse_with_local_llm


def examples(n=30):
    return pd.DataFrame({"feature": np.arange(n, dtype=float) / 3,
                         "target": np.tile([0, 1, 0], n // 3)})


def test_preserves_explicit_task_metric_and_input_meaning():
    data = examples()
    spec = infer_task("Predict a numerical value from a table", data,
                      target="target", task="regression", input_kind="tabular", metric="mae")
    assert (spec.task, spec.metric, spec.input_kind) == ("regression", "mae", "tabular")
    assert not spec.questions


def test_classification_rare_event_goal_is_not_a_guarantee():
    spec = infer_task("Classify a rare event, at least 99% sensitivity", examples())
    assert spec.task == "classification"
    assert spec.metric == "balanced_accuracy"
    assert any("not guarantees" in warning for warning in spec.warnings)
    assert any("does not guarantee" in assumption for assumption in spec.assumptions)


def test_negated_equation_and_task_are_not_positive_keywords():
    spec = infer_task("This is not classification, I want regression. I do not need an equation.", examples())
    assert spec.task == "regression"
    assert not spec.prefer_equation


def test_explicit_equation_overrides_description():
    spec = infer_task("I do not need an equation", examples(), task="regression", prefer_equation=True)
    assert spec.prefer_equation


def test_named_target_and_case_matching():
    data = examples().rename(columns={"target": "Energy"})
    spec = infer_task("Predict Energy using the measurements", data, task="regression")
    assert spec.target == "Energy"
    assert not spec.questions


def test_ambiguous_target_requires_a_choice():
    data = examples().rename(columns={"feature": "label"})
    spec = infer_task("Find a useful model", data)
    assert spec.target is None
    assert any("Which column" in question for question in spec.questions)


def test_repeated_entity_gets_group_boundary():
    data = examples()
    data["patient_id"] = np.repeat(np.arange(10), 3)
    spec = infer_task("Classify outcomes for new patients", data)
    assert (spec.group_column, spec.split) == ("patient_id", "group")
    dataset = load_dataset(data, target=spec.target, group_column=spec.group_column)
    assert dataset.feature_names == ["feature"]
    assert np.array_equal(dataset.groups, data.patient_id)


def test_loader_requires_repeated_identifier_boundary():
    data = examples()
    data["machine_id"] = np.repeat(np.arange(10), 3)
    with pytest.raises(ValueError, match="group column"):
        load_dataset(data, target="target")


def test_grouped_future_request_is_explicitly_unresolved():
    data = examples()
    data["patient_id"] = np.repeat(np.arange(10), 3)
    data["timestamp"] = pd.date_range("2020-01-01", periods=30)
    spec = infer_task("Forecast future outcomes in new patients", data)
    assert spec.split == "time"
    assert any("Combined" in question for question in spec.questions)
    assert any("does not automatically generate" in warning for warning in spec.warnings)


@pytest.mark.parametrize("goal", ["Predict demand for the next 24 hours", "Estimate tomorrow's demand", "Predict the next reading"])
def test_plain_horizon_language_uses_time_validation(goal):
    data = examples()
    data["timestamp"] = pd.date_range("2020-01-01", periods=30)
    spec = infer_task(goal, data, task="regression")
    assert spec.split == "time"
    assert spec.time_column == "timestamp"
    assert any("already aligned" in warning for warning in spec.warnings)


def test_tabular_width_alone_never_makes_a_signal():
    rng = np.random.default_rng(12)
    frame = pd.DataFrame(rng.normal(size=(60, 100)))
    frame["target"] = rng.normal(size=60)
    spec = infer_task("Predict target", frame)
    assert spec.input_kind == "tabular"


def test_signal_columns_are_ordered_and_roles_removed():
    frame = pd.DataFrame({f"sample_{i}": np.arange(30) + i for i in range(4)})
    frame["label"] = np.tile(["a", "b", "a"], 10)
    frame["row_id"] = np.arange(30)
    spec = infer_task("Classify the waveform", frame)
    dataset = load_dataset(frame, target=spec.target, input_kind=spec.input_kind)
    assert dataset.input_kind == "signal_window"
    assert dataset.X.shape == (30, 4)
    assert "row_id" in dataset.excluded_columns


def test_target_copy_cannot_enter_predictors():
    frame = examples()
    frame["hidden_copy"] = frame.target.astype(float)
    with pytest.raises(ValueError, match="duplicates the target"):
        load_dataset(frame)


def test_metadata_cannot_be_forced_into_predictors():
    frame = examples()
    frame["ground_truth_target"] = np.arange(30) * .07
    with pytest.raises(ValueError, match="cannot be predictors"):
        load_dataset(frame, features=["feature", "ground_truth_target"])


def test_categorical_and_missing_values_preserved_for_fold_preprocessing():
    frame = examples()
    frame["type"] = np.tile(["one", "two", None], 10)
    frame.loc[0, "feature"] = np.nan
    dataset = load_dataset(frame)
    assert dataset.X.isna().sum().sum() == 11
    profile = profile_data(dataset.X, dataset.y, "classification", "tabular")
    assert profile["n_categorical"] == 1
    assert profile["categorical_feature_names"] == ["type"]
    json.dumps(profile, allow_nan=False)


def test_filelike_csv_and_tsv():
    csv = io.BytesIO(examples().to_csv(index=False).encode())
    assert load_dataset(csv).X.shape == (30, 1)
    tsv = io.BytesIO(examples().to_csv(index=False, sep="\t").encode())
    tsv.name = "data.tsv"
    assert load_dataset(tsv).X.shape == (30, 1)


def test_duplicate_headers_rejected():
    data = io.BytesIO(b"x,x,target\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n")
    with pytest.raises(ValueError, match="unique"):
        load_dataset(data)


def test_ts_metadata_and_missing_samples():
    stream = io.BytesIO(b"@problemName example\n@timestamps false\n@univariate true\n@classLabel true a b\n@data\n1,2,?:a\n2,3,4:b\n3,4,5:a\n4,5,6:b\n")
    stream.name = "sample.ts"
    dataset = load_dataset(stream)
    assert dataset.X.shape == (4, 3)
    assert dataset.task_hint == "classification"
    assert np.isnan(dataset.X[0, 2])
    profile = profile_data(dataset.X, dataset.y, dataset.task_hint, dataset.input_kind)
    assert profile["sequence_length"] == 3
    json.dumps(profile, allow_nan=False)


def test_ts_rejects_unequal_windows():
    stream = io.BytesIO(b"@classLabel true a b\n@data\n1,2:a\n2,3,4:b\n3,4:a\n4,5:b\n")
    stream.name = "sample.ts"
    with pytest.raises(ValueError, match="same length"):
        load_dataset(stream)


def test_npz_has_no_pickle_or_target_copy(tmp_path):
    rng = np.random.default_rng(2)
    file = tmp_path / "data.npz"
    np.savez(file, X=rng.normal(size=(30, 4)), y=np.tile([0, 1, 0], 10), groups=np.repeat(np.arange(10), 3))
    dataset = load_dataset(file)
    assert dataset.X.shape == (30, 4)
    assert len(dataset.groups) == 30
    np.savez(file, X=np.column_stack([np.tile([0, 1, 0], 10), rng.normal(size=30)]), y=np.tile([0, 1, 0], 10))
    with pytest.raises(ValueError, match="duplicates the target"):
        load_dataset(file)


def test_fingerprint_recognizes_reordered_training_task():
    frame = examples()
    a = dataset_fingerprint(frame[["feature"]], frame.target)
    shuffled = frame.sample(frac=1, random_state=4)
    b = dataset_fingerprint(shuffled[["feature"]], shuffled.target)
    assert a == b
    assert a == dataset_fingerprint(frame[["feature"]].to_numpy(), frame.target.to_numpy())


def test_time_normalization_orders_dates_not_strings():
    raw = np.asarray(["1/10/2020", "1/2/2020", "12/31/2019"])
    times = normalize_times(raw)
    assert np.argsort(times).tolist() == [2, 1, 0]
    assert times.dtype.kind == "M"
    assert normalize_times(["2", "10", "1"]).tolist() == [2.0, 10.0, 1.0]
    precise = np.array([10**18 + 1, 10**18], dtype="int64")
    assert np.argsort(normalize_times(precise)).tolist() == [1, 0]
    assert normalize_times(precise)[0] != normalize_times(precise)[1]
    with pytest.raises(ValueError, match="valid calendar"):
        normalize_times(["tomorrow maybe", "not-a-date"])
    with pytest.raises(ValueError, match="mix numeric"):
        normalize_times(["4", "2020-01-01"])
    with pytest.raises(ValueError, match="finite"):
        normalize_times([1, float("inf")])


def test_time_loader_normalizes_timezone_instants():
    frame = examples()
    frame["timestamp"] = ["2020-01-01T05:00:00Z", "2020-01-01T00:00:00-05:00", "2020-01-01T06:00:00Z"] * 10
    data = load_dataset(frame, time_column="timestamp")
    assert data.times[0] == data.times[1]
    assert data.times[2] > data.times[1]


def test_plain_language_resource_requirements_are_constraints_not_achievements():
    spec = infer_task("Predict the target with inference under 2 milliseconds and model size below 512 KiB.", examples())
    assert spec.max_latency_ms == 2
    assert spec.max_model_mb == .5
    assert any("measured feasibility" in value for value in spec.assumptions)


def test_directional_objective_requires_the_positive_event():
    spec = infer_task("Maximize recall", examples())
    assert spec.metric == "recall"
    assert any("positive event" in question for question in spec.questions)
    explicit = infer_task("Maximize recall", examples(), positive_label=0)
    assert explicit.positive_label == 0
    assert not explicit.questions


def test_explicit_probability_objective_is_supported():
    spec = infer_task("Classify these examples", examples(), metric="log_loss")
    assert spec.metric == "log_loss"


def test_local_llm_never_accepts_remote_origin():
    with pytest.raises(ValueError, match="loopback"):
        parse_with_local_llm("classify", examples(), model="small", endpoint="https://example.com")


def test_local_llm_schema_only_and_explicit_controls_win(monkeypatch):
    captured = {}
    answer = {"task": "classification", "target": "target", "input_kind": "tabular"}
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self, size): return json.dumps({"message": {"content": json.dumps(answer)}}).encode()
    class Opener:
        def open(self, request, timeout):
            captured["payload"] = json.loads(request.data)
            return Response()
    monkeypatch.setattr("urllib.request.build_opener", lambda *args: Opener())
    frame = examples()
    frame.loc[0, "feature"] = 192837465.1234
    spec = infer_task("Predict a numerical target", frame, llm_model="installed-local-model", task="regression")
    assert spec.task == "regression"
    assert spec.parser == "local_llm+validated_rules"
    assert "192837465" not in json.dumps(captured["payload"])
    answer["python_code"] = "unsafe"
    with pytest.raises(ValueError, match="unsupported fields"):
        parse_with_local_llm("predict", frame, model="installed-local-model")


def test_grouped_intake_trains_exports_and_preserves_schema(tmp_path):
    """Exercise actual workers, grouped CV, mixed data, history and bundle load."""
    from paretosignal.automl.engine import AutoML
    from paretosignal.automl.contracts import SearchSettings
    from paretosignal.automl.artifacts import load_bundle
    from paretosignal.automl.routing import HistoryStore
    rng = np.random.default_rng(31)
    state = np.tile([-1., 0., 1.], 30)
    frame = pd.DataFrame({"amplitude": state + rng.normal(0, .12, 90),
                          "material": np.tile(["steel", "alloy", None], 30),
                          "machine_id": np.repeat(np.arange(30), 3),
                          "target": np.where(state > .5, "fault", "normal")})
    frame.loc[4, "amplitude"] = np.nan
    spec = infer_task("Classify faults for new machines; missed faults matter most", frame, positive_label="fault")
    data = load_dataset(frame, target=spec.target, group_column=spec.group_column)
    history = tmp_path / "history.jsonl"
    settings = SearchSettings(time_budget_s=20, max_trials=7, shortlist_size=2,
                              finalists=1, folds=3, ensemble=False, symbolic="off",
                              signal_backends=False, history_path=str(history))
    model = AutoML(spec, settings).fit(data.X, data.y, groups=data.groups,
                                     feature_names=data.feature_names)
    assert model.report_["validation"]["strategy"] == "group"
    for fold in model.report_["validation"]["membership"]:
        assert not set(data.groups[fold["train"]]).intersection(data.groups[fold["validation"]])
    assert "machine_id" not in model.feature_names_
    assert model.report_["test_data_used_for_selection"] is False
    assert model.report_["search"]["optuna_trials"] >= 1
    predictions = model.predict(data.X)
    destination = model.save(tmp_path / "trained.zip")
    restored = load_bundle(destination)
    pd.testing.assert_series_equal(pd.Series(restored.predict(data.X)), pd.Series(predictions))
    reversed_columns = data.X.loc[:, list(reversed(data.feature_names))]
    assert np.array_equal(restored.predict(reversed_columns), predictions)
    with pytest.raises(ValueError, match="Missing required input"):
        restored.predict(data.X.drop(columns=[data.feature_names[0]]))
    assert HistoryStore(history).query(model.profile_, model.task) == []
    assert len(HistoryStore(history).records()) == 1


def test_chronological_intake_rejects_invalid_time_before_training():
    frame = examples()
    frame["timestamp"] = ["2020-01-01"] * 29 + ["not a date"]
    spec = infer_task("Forecast a future numerical target", frame, task="regression")
    assert spec.split == "time"
    with pytest.raises(ValueError, match="valid calendar"):
        load_dataset(frame, time_column=spec.time_column)
