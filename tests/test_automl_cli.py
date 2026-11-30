"""Product-level CLI checks: schema safety, actual training, and frozen prediction."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from paretosignal.automl.cli import main, parser, prepare_task, read_prediction_input, score_predictions
from paretosignal.automl.contracts import TaskSpec


def test_prediction_input_uses_saved_order_and_ignores_labels(tmp_path):
    path = tmp_path / "new.csv"
    pd.DataFrame({"second": [3, 4], "label": [0, 1], "first": [1, 2], "patient_id": ["a", "b"]}).to_csv(path, index=False)
    bundle = SimpleNamespace(task=TaskSpec(task="classification"), feature_names=["first", "second"])
    X, frame = read_prediction_input(path, bundle)
    assert list(X) == ["first", "second"]
    assert X.to_numpy().tolist() == [[1, 3], [2, 4]]
    assert "label" in frame
    bundle.feature_names = ["first", "missing"]
    with pytest.raises(ValueError, match="missing required columns"):
        read_prediction_input(path, bundle)


def test_prepare_task_preserves_mixed_inputs_and_group_boundaries(tmp_path):
    data = pd.DataFrame({
        "subject_id": np.repeat(np.arange(12), 4),
        "measurement": np.arange(48, dtype=float),
        "material": np.tile(["steel", "alloy"], 24),
        "outcome": np.tile(["normal", "fault"], 24),
    })
    path = tmp_path / "data.csv"
    data.to_csv(path, index=False)
    args = parser().parse_args([
        "inspect", "--data", str(path), "--goal", "Classify the outcome for new subjects.",
        "--target", "outcome", "--groups", "subject_id",
    ])
    spec, dataset = prepare_task(args)
    assert spec.task == "classification"
    assert spec.group_column == "subject_id"
    assert set(dataset.feature_names) == {"measurement", "material"}
    np.testing.assert_array_equal(dataset.groups, data.subject_id)


def test_signal_prediction_does_not_require_labels(tmp_path):
    path = tmp_path / "new.ts"
    path.write_text("@problemName future_windows\n@timestamps false\n@univariate true\n@classLabel false\n@data\n1,2,3,4\n2,3,4,5\n")
    bundle = SimpleNamespace(task=TaskSpec(task="classification", input_kind="signal_window"),
                             feature_names=["sample_0", "sample_1", "sample_2", "sample_3"])
    X, labels = read_prediction_input(path, bundle)
    np.testing.assert_array_equal(X, [[1, 2, 3, 4], [2, 3, 4, 5]])
    assert labels is None
    path.write_text("@timestamps false\n@univariate false\n@classLabel false\n@data\n1,2:3,4\n")
    with pytest.raises(ValueError, match="univariate"):
        read_prediction_input(path, bundle)


def test_catalog_is_executable_metadata_not_invented_model_count(capsys):
    import json
    assert main(["catalog", "--json"]) == 0
    value = json.loads(capsys.readouterr().out)
    assert value["count"] >= 200
    assert value["count"] == len({r["id"] for r in value["pipelines"]})
    assert all(isinstance(row["available"], bool) for row in value["pipelines"])


def test_rare_event_evaluation_reveals_zero_recall():
    values = score_predictions([0] * 9 + [1], [0] * 10, TaskSpec(task="classification"))
    assert values["accuracy"] == .9
    assert values["balanced_accuracy"] == .5
    assert values["recall_per_class"] == [1., 0.]


def test_actual_cli_train_export_predict_and_score(tmp_path, capsys):
    rng = np.random.default_rng(19)
    x = rng.normal(size=(100, 3))
    frame = pd.DataFrame(x, columns=["a", "b", "c"])
    frame["label"] = np.where(x[:, 0] + .2 * x[:, 1] > 0, "yes", "no")
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    frame.iloc[:80].to_csv(train, index=False)
    frame.iloc[80:].to_csv(test, index=False)
    out = tmp_path / "run"
    assert main([
        "train", "--data", str(train), "--target", "label", "--task", "classification",
        "--goal", "Predict the labelled category from independent feature rows.",
        "--out", str(out), "--budget", "35", "--max-trials", "4", "--shortlist", "4",
        "--finalists", "2", "--folds", "2", "--symbolic", "off",
        "--no-signal-backends", "--no-ensemble", "--quiet",
    ]) == 0
    capsys.readouterr()
    predictions = tmp_path / "predictions.csv"
    assert main(["predict", "--model", str(out / "model"), "--data", str(test), "--out", str(predictions)]) == 0
    predicted = pd.read_csv(predictions)
    assert len(predicted) == 20 and set(predicted.prediction) <= {"yes", "no"}
    assert main(["score", "--model", str(out / "model"), "--data", str(test), "--target", "label"]) == 0
    assert (out / "model" / "model.joblib").is_file()
    assert (out / "training_result.json").is_file()
    before = (out / "model" / "model.joblib").read_bytes()
    assert main(["score", "--model", str(out / "model"), "--data", str(test), "--target", "label"]) == 0
    assert before == (out / "model" / "model.joblib").read_bytes()

