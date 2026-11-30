"""Preference semantics, measured tradeoffs, and search-policy contracts."""
import copy

import numpy as np
import pytest

from paretosignal.automl import AutoML, SearchSettings, TaskSpec
from paretosignal.automl.audits import summarize_run
from paretosignal.automl.registry import get_pipeline
from paretosignal.automl.scheduling import choose_tuning_candidate, depth_policy, discovery_parameters
from paretosignal.automl.selection import candidate_preferences, guardrail_definition


def candidate(identifier, score, latency, size, *, metric="accuracy", trial=0):
    return {"row": {"trial": trial, "pipeline_id": identifier, "name": identifier,
                    "score": score, "loss": score if metric in {"rmse", "mae", "log_loss"} else -score,
                    "latency_ms_per_row": latency, "model_bytes": size, "complexity": 2,
                    "status": "complete", "stage": "anchor", "feasible": True, "fold_scores": [score, score]},
            "result": {"oof_mask": np.ones(20, dtype=bool)}}


def pool():
    return [candidate("accurate", .92, 10, 10000, trial=0),
            candidate("fast", .91, 1, 1000, trial=1),
            candidate("outside", .89, .1, 100, trial=2),
            candidate("dominated", .905, 2, 2000, trial=3)]


def test_actual_weighted_choice_changes_but_guardrail_and_strict_mode_hold():
    rows = pool()
    task = TaskSpec(task="classification", metric="accuracy")
    settings = SearchSettings(selection_mode="preferences", objective_weights={"accuracy": 20, "latency": 60, "size": 20})
    engine = AutoML(task, settings)
    chosen, allowance = engine._choose(rows, np.tile([0, 1], 10), task)
    assert chosen is rows[1] and allowance == .02
    assert engine.selection_details_["selected_within_guardrail"]
    assert not engine.selection_details_["selected_is_cv_best"]
    assert rows[2]["row"]["preference_eligible"] is False
    assert rows[3]["row"]["pareto_optimal"] is False
    assert rows[0]["row"]["pareto_optimal"] is True
    assert rows[1]["row"]["pareto_optimal"] is True
    engine.settings.selection_mode = "accuracy"
    chosen, allowance = engine._choose(rows, np.tile([0, 1], 10), task)
    assert chosen is rows[0] and allowance == 0
    assert engine.selection_details_["weights_active"] is False


@pytest.mark.parametrize("metric", ["accuracy", "balanced_accuracy", "f1_macro", "roc_auc", "average_precision", "recall", "precision", "f2"])
def test_bounded_scores_use_percentage_points(metric):
    value = guardrail_definition(metric, .8, .02)
    assert value["kind"] == "absolute_score_drop"
    assert value["display_unit"] == "percentage_points"
    assert value["score_limit"] == pytest.approx(.78)


@pytest.mark.parametrize("metric", ["rmse", "mae", "log_loss"])
def test_losses_use_relative_increase_and_zero_does_not_gain_epsilon_slack(metric):
    value = guardrail_definition(metric, 10, .02)
    assert value["absolute_loss_allowance"] == pytest.approx(.2)
    assert value["score_limit"] == pytest.approx(10.2)
    rows = [candidate("perfect", 0, 2, 1000, metric=metric),
            candidate("not-perfect", 1e-30, .01, 10, metric=metric, trial=1)]
    details = candidate_preferences(rows, metric=metric, weights={"accuracy": 0, "latency": 100, "size": 0}, guardrail=1)
    assert details["ranked_indices"] == [0]


def test_r2_guardrail_remains_absolute_when_best_score_is_negative():
    definition = guardrail_definition("r2", -10, .02)
    assert definition["score_limit"] == pytest.approx(-10.02)
    assert definition["display_unit"] == "r2_points"
    rows = [candidate("best", -10, 10, 10000, metric="r2"),
            candidate("fast", -10.01, 1, 1000, metric="r2", trial=1),
            candidate("bad", -10.1, .01, 10, metric="r2", trial=2)]
    result = candidate_preferences(rows, metric="r2", weights={"accuracy": 0, "latency": 100, "size": 0}, guardrail=.02)
    assert result["ranked_indices"][0] == 1
    assert result["candidates"][2]["within_accuracy_guardrail"] is False


def test_missing_measurements_are_not_fabricated_as_fast_or_small():
    rows = [candidate("missing", .92, None, None), candidate("measured", .92, 2, 500, trial=1)]
    result = candidate_preferences(rows, metric="accuracy", weights={"accuracy": 20, "latency": 60, "size": 20}, guardrail=.02)
    assert result["ranked_indices"] == [1]
    assert result["candidates"][0]["pareto_optimal"] is None
    assert result["candidates"][0]["preference_score"] is None


def test_audit_recomputes_weighted_winner_instead_of_trusting_badge():
    rows = pool()
    settings = SearchSettings(selection_mode="preferences", objective_weights={"accuracy": 20, "latency": 60, "size": 20})
    engine = AutoML(settings=settings)
    chosen, _ = engine._choose(rows, np.tile([0, 1], 10), TaskSpec(task="classification", metric="accuracy"))
    report = {"metric": "accuracy", "validation_score": chosen["row"]["score"],
              "selected_pipeline": chosen["row"], "settings": settings.to_dict(),
              "selection": engine.selection_details_, "profile": {"n_rows": 200}}
    audit = summarize_run(report, [item["row"] for item in rows])
    assert audit["selection"]["selection_policy_satisfied"] is True
    assert audit["selection"]["selected_is_cv_best"] is False
    assert "preference_tradeoff" in {row["code"] for row in audit["findings"]}
    # Metric direction is reconstructed from recorded scores, not an auxiliary
    # cached loss or a claimed preference score supplied by the frontend.
    altered_cache = copy.deepcopy([item["row"] for item in rows])
    altered_cache[1]["loss"] = 100
    assert summarize_run(report, altered_cache)["selection"]["selection_policy_satisfied"] is True
    tampered = copy.deepcopy(report)
    tampered.update(selected_pipeline=rows[2]["row"], validation_score=rows[2]["row"]["score"])
    audit = summarize_run(tampered, [item["row"] for item in rows])
    assert audit["selection"]["selection_policy_satisfied"] is False
    assert "selection_policy_violation" in {row["code"] for row in audit["findings"]}


@pytest.mark.parametrize("kwargs", [
    {"selection_mode": "made-up"}, {"search_depth": "exhaustive"},
    {"objective_weights": {"accuracy": 0, "latency": 0, "size": 0}},
    {"objective_weights": {"accuracy": 50, "latency": 50}},
    {"objective_weights": {"accuracy": float("nan"), "latency": 1, "size": 1}},
    {"objective_weights": {"accuracy": True, "latency": 1, "size": 1}},
    {"accuracy_guardrail": -.01}, {"accuracy_guardrail": float("inf")},
])
def test_malformed_priority_settings_fail_early(kwargs):
    with pytest.raises(ValueError):
        SearchSettings(**kwargs).validate()


def test_depth_changes_real_allocation_and_reference_portfolios_keep_exact_recipes():
    quick = SearchSettings(search_depth="quick", anchor_count=12)
    deep = SearchSettings(search_depth="deep", anchor_count=12)
    assert depth_policy(quick)["anchor_target"] == 4
    assert depth_policy(deep)["anchor_target"] == 12
    assert depth_policy(deep)["breadth_target"] > depth_policy(quick)["breadth_target"]
    spec = get_pipeline("classification.signal_window.raw.inceptiontime")
    recipe = {"n_epochs": 1500, "n_classifiers": 5}
    assert discovery_parameters(spec, recipe, quick)["n_epochs"] == 25
    assert discovery_parameters(spec, recipe, deep)["n_epochs"] == 300
    fixed = SearchSettings(search_policy="fixed_portfolio", candidate_ids=[spec.id])
    assert discovery_parameters(spec, recipe, fixed) == recipe


def test_measured_preferences_promote_tuning_without_removing_accuracy_challenger():
    items = []
    for family, score in [("random_forest", .95), ("logistic", .94), ("linear_svm", .93)]:
        spec = get_pipeline("classification.tabular.raw." + family)
        item = candidate(spec.id, score, 1, 100)
        item["spec"] = spec
        item["row"]["family"] = family
        items.append(item)
    fast = items[1]["spec"].id
    assert choose_tuning_candidate(items, {}, limit=2, preferred_ids=[fast]).id == fast
    assert choose_tuning_candidate(items, {fast: 3}, limit=2, preferred_ids=[fast]).family == "random_forest"


def test_real_preference_search_persists_the_policy_and_reloads_the_selected_model(tmp_path):
    import json
    import joblib
    import pandas as pd
    from sklearn.datasets import make_classification
    from paretosignal.automl import load_bundle
    X, y = make_classification(n_samples=96, n_features=5, n_informative=4,
        n_redundant=0, class_sep=1.5, random_state=13)
    X = pd.DataFrame(X, columns=[f"measurement_{index}" for index in range(5)])
    ids = ["classification.tabular.raw." + family for family in ("logistic", "decision_tree", "extra_trees")]
    settings = SearchSettings(time_budget_s=30, max_trials=4, trial_timeout_s=12, folds=3,
        search_policy="fixed_portfolio", candidate_ids=ids, retain_candidates=True, ensemble=False,
        selection_mode="preferences", objective_weights={"accuracy": 20, "latency": 20, "size": 60},
        accuracy_guardrail=.10, symbolic="off", signal_backends=False)
    folder = tmp_path / "preference_model"
    engine = AutoML(TaskSpec(task="classification", input_kind="tabular", metric="accuracy"), settings).fit(X, y, output_dir=folder)
    audit = summarize_run(engine.report_, engine.leaderboard_)
    assert audit["selection"]["selection_policy_satisfied"] is True
    saved = json.loads((folder / "report.json").read_text())
    assert saved["selection"]["mode"] == "preferences"
    assert saved["settings"]["objective_weights"] == settings.objective_weights
    assert saved["selection"]["selected_within_guardrail"] is True
    model = load_bundle(folder)
    np.testing.assert_array_equal(model.predict(X), engine.predict(X))
    manifest = json.loads((folder / "candidates/manifest.json").read_text())
    retained = next(row for row in manifest["models"] if row["trial"] == saved["selected_pipeline"]["trial"])
    np.testing.assert_array_equal(joblib.load(folder / retained["model_path"]).predict(X), model.predict(X))
