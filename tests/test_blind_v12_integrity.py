"""Behavioral checks for the blind selector's scientific data boundary.

These cover failures which can silently invalidate a claimed selected model;
they do not attempt to assert that one family wins every dataset.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from paretosignal.blind_search import fit_search, read_data, _splits


class RecordFitRows(TransformerMixin, BaseEstimator):
    """Record row identity at each fold-local preprocessing fit."""
    fits = []

    def fit(self, X, y=None):
        type(self).fits.append(set(np.asarray(X)[:, 0].astype(int)))
        return self

    def transform(self, X):
        return np.asarray(X)


class FailSecondFold(ClassifierMixin, BaseEstimator):
    fits = 0

    def fit(self, X, y):
        type(self).fits += 1
        if type(self).fits == 2:
            raise RuntimeError("intentional partial-CV failure")
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.repeat(self.classes_[0], len(X))


class RecordTrainAndPredict(ClassifierMixin, BaseEstimator):
    observations = []

    def fit(self, X, y):
        self.ids_ = np.asarray(X)[:, 0].astype(int)
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        type(self).observations.append((self.ids_.copy(), np.asarray(X)[:, 0].astype(int)))
        return np.repeat(self.classes_[0], len(X))


def binary_data(n=60):
    X = np.column_stack((np.arange(n, dtype=float), np.sin(np.arange(n))))
    return X, np.tile([0, 1], n // 2)


def test_duplicate_candidate_names_cannot_refit_a_different_model():
    X, y = binary_data()
    with pytest.raises(ValueError, match="[Uu]nique|[Dd]uplicate"):
        fit_search(X, y, kind="tabular", folds=3, repeats=1,
                   models=[("same", DummyClassifier(strategy="most_frequent")),
                           ("same", DummyClassifier(strategy="stratified", random_state=1))])


def test_target_named_class_id_is_not_mistaken_for_a_predictor_id(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"measurement": np.arange(30), "class_id": np.tile([0, 1], 15)}).to_csv(path, index=False)
    X, y, groups, names = read_data(path, "class_id")
    assert names == ["measurement"]
    assert X.shape == (30, 1) and groups is None
    np.testing.assert_array_equal(y, np.tile([0, 1], 15))


def test_multidimensional_target_rejected_before_cv():
    X, y = binary_data()
    with pytest.raises(ValueError, match="[Tt]arget|[Tt]raining|1[Dd]|one.dimension|align"):
        fit_search(X, y[:, None], kind="tabular", folds=3, repeats=1,
                   models=[("dummy", DummyClassifier())])


def test_preprocessing_is_fit_on_exactly_each_training_fold():
    X, y = binary_data()
    RecordFitRows.fits = []
    expected_splits, _ = _splits(X, y, None, 3, 2, 41)
    pipe = Pipeline([("record", RecordFitRows()), ("model", DummyClassifier())])
    fit_search(X, y, kind="tabular", folds=3, repeats=2, seed=41, models=[("tracked", pipe)])
    expected = [set(X[tr, 0].astype(int)) for _, _, tr, _ in expected_splits]
    assert RecordFitRows.fits[:-1] == expected
    assert RecordFitRows.fits[-1] == set(range(len(y)))
    for fitted, (_, _, _, valid) in zip(RecordFitRows.fits, expected_splits):
        assert fitted.isdisjoint(set(X[valid, 0].astype(int)))


def test_candidate_with_partial_cv_failure_has_no_ranking_or_orphan_predictions():
    X, y = binary_data()
    FailSecondFold.fits = 0
    _, report, rows = fit_search(X, y, kind="tabular", folds=3, repeats=1,
                                models=[("partial", FailSecondFold()), ("complete", DummyClassifier())])
    assert report["selected"] == "complete"
    assert all(r["candidate"] != "partial" for r in report["ranking"])
    assert any(r["candidate"] == "partial" for r in report["failed_candidates"])
    assert set(rows["candidate"]) == {"complete"}
    assert len(rows) == len(y)


def test_default_metric_does_not_reward_majority_only_collapse():
    X = np.arange(100, dtype=float)[:, None]
    y = np.r_[np.zeros(80, dtype=int), np.ones(20, dtype=int)]
    _, report, _ = fit_search(X, y, kind="tabular", metric="auto", folds=4, repeats=1,
                              models=[("majority", DummyClassifier(strategy="most_frequent"))])
    assert report["metric"] == "balanced_accuracy"
    assert report["ranking"][0]["mean_score"] == pytest.approx(0.5)


def test_explicit_accuracy_remains_available_for_matching_published_protocol():
    X = np.arange(100, dtype=float)[:, None]
    y = np.r_[np.zeros(80, dtype=int), np.ones(20, dtype=int)]
    _, report, _ = fit_search(X, y, kind="tabular", metric="accuracy", folds=4, repeats=1,
                              models=[("majority", DummyClassifier(strategy="most_frequent"))])
    assert report["metric"] == "accuracy"
    assert report["ranking"][0]["mean_score"] == pytest.approx(0.8)


def test_regression_selects_using_training_only_and_refits():
    rng = np.random.default_rng(19)
    X = rng.normal(size=(80, 3))
    y = 1.37 + 2.53 * X[:, 0] - 1.72 * X[:, 1]
    model, report, rows = fit_search(X, y, task="regression", kind="tabular", metric="auto",
                                     folds=4, repeats=1,
                                     models=[("mean", DummyRegressor()), ("ridge", Ridge(alpha=1e-6))])
    assert report["task"] == "regression" and report["selected"] == "ridge"
    assert len(rows[rows["candidate"] == "ridge"]) == len(y)
    np.testing.assert_allclose(model.predict(X), y, atol=1e-6)


def test_auto_task_recognizes_a_continuous_target():
    X = np.arange(40, dtype=float)[:, None]
    y = 0.31 + 1.73 * X[:, 0]
    _, report, _ = fit_search(X, y, task="auto", kind="tabular", metric="auto", folds=4, repeats=1,
                              models=[("mean", DummyRegressor())])
    assert report["task"] == "regression"


def test_chronological_validation_obeys_forward_order_and_gap():
    X, y = binary_data(80)
    RecordTrainAndPredict.observations = []
    _, report, _ = fit_search(X, y, kind="tabular", task="classification", split="chronological",
                              gap=3, folds=4, repeats=1, models=[("tracked", RecordTrainAndPredict())])
    observed = RecordTrainAndPredict.observations
    assert len(observed) >= 4
    for train_ids, validation_ids in observed[:4]:
        assert max(train_ids) + 3 < min(validation_ids)
        assert set(train_ids).isdisjoint(validation_ids)


def test_chronology_does_not_treat_identical_repeats_as_independent_validation():
    X, y = binary_data(80)
    with pytest.raises(ValueError, match="[Rr]epeat|[Cc]hronolog"):
        fit_search(X, y, kind="tabular", split="chronological", folds=4, repeats=2,
                   models=[("dummy", DummyClassifier())])


def test_cli_detects_reordered_cross_format_training_rows(tmp_path, monkeypatch):
    """The same observations cannot become a holdout by changing CSV/TS format."""
    from paretosignal import blind_cli

    def small_search(*args, **kwargs):
        return fit_search(*args, **kwargs, models=[("dummy", DummyClassifier())], stability_draws=0)

    monkeypatch.setattr(blind_cli, "fit_search_v12", small_search)
    X = np.column_stack((np.arange(30, dtype=float), 3 * np.arange(30, dtype=float) + 2))
    labels = np.tile(["event", "normal"], 15)
    train = tmp_path / "train.ts"
    train.write_text("@problemName overlap_test\n@timestamps false\n@univariate true\n"
                     "@classLabel true event normal\n@data\n" +
                     "\n".join(f"{a:g},{b:g}:{label}" for (a, b), label in zip(X, labels)), encoding="utf8")
    trained = tmp_path / "trained"
    blind_cli.main(["train", "--engine", "v12", "--data", str(train), "--kind", "signal_window", "--task", "classification",
                    "--folds", "2", "--repeats", "1", "--out", str(trained)])
    test = tmp_path / "reordered.csv"
    frame = pd.DataFrame({"sample_0": X[:, 0], "sample_1": X[:, 1], "label": labels})
    frame.iloc[::-1][["label", "sample_1", "sample_0"]].to_csv(test, index=False, float_format="%.12e")
    args = ["evaluate", "--model", str(trained / "model.joblib"), "--data", str(test),
            "--target", "label", "--out", str(tmp_path / "evaluated")]
    with pytest.raises(ValueError, match="30 test feature rows exactly match"):
        blind_cli.main(args)
    assert not (tmp_path / "evaluated").exists()
    assert blind_cli.main(args + ["--allow-row-overlap"]) == 0
    import json
    report = json.loads((tmp_path / "evaluated" / "evaluation.json").read_text())
    assert report["test_feature_rows_matching_training"] == 30
    assert any("overlap was explicitly allowed" in warning for warning in report["warnings"])


class RowRuleClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, divisor=1):
        self.divisor = divisor

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        index = np.asarray(X)[:, 0].astype(int) // self.divisor % len(self.classes_)
        return self.classes_[index]


def test_cached_fixed_vote_matches_member_rows_and_refitted_vote(monkeypatch):
    """OOF votes must join the same repeat/fold/row and preserve numeric ties."""
    from paretosignal import blind_search
    from paretosignal.blind_models import FixedVotingClassifier

    X = np.column_stack((np.arange(60, dtype=float), np.zeros(60)))
    y = np.tile([2, 10, 20], 20)
    members = [(name, RowRuleClassifier(i + 1)) for i, name in
               enumerate(blind_search.SIGNAL_ENSEMBLES["vote_views"])]
    inventory = members + [("vote_views", FixedVotingClassifier(members))]
    monkeypatch.setattr(blind_search, "candidates", lambda *args, **kwargs: inventory)
    _, _, rows = blind_search.fit_search(X, y, kind="signal_window", task="classification",
                                         folds=3, repeats=2, seed=17, stability_draws=0)
    key = ["repeat", "fold", "row"]
    selected_rows = rows[rows.candidate == "vote_views"].set_index(key)
    assert selected_rows.index.is_unique and len(selected_rows) == 120
    aligned = [rows[rows.candidate == name].set_index(key).loc[selected_rows.index, "prediction"].to_numpy()
               for name, _ in members]
    votes = np.asarray(aligned).astype(int)
    expected = np.array([max([2, 10, 20], key=lambda label: (np.sum(column == label), -label))
                         for column in votes.T])
    np.testing.assert_array_equal(selected_rows.prediction.astype(int).to_numpy(), expected)
    final = FixedVotingClassifier(members).fit(X, y)
    np.testing.assert_array_equal(final.predict(X[selected_rows.index.get_level_values("row")]), expected)
