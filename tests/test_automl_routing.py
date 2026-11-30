import json

import numpy as np
import pandas as pd
import pytest

from paretosignal.automl.contracts import PipelineSpec, TaskSpec
from paretosignal.automl.data import profile_data
from paretosignal.automl.routing import HistoryStore, rank_pipelines, evaluate_history_router


def profile(seed=1):
    rng = np.random.default_rng(seed)
    return profile_data(pd.DataFrame(rng.normal(size=(60, 3))), np.tile([0, 1, 0], 20), "classification", "tabular")


def task(**kwargs):
    return TaskSpec(task="classification", metric="balanced_accuracy", input_kind="tabular", split="iid", **kwargs)


def candidates():
    return [PipelineSpec("raw_logistic", "Logistic", "classification", "tabular", "raw", "logistic"),
            PipelineSpec("raw_trees", "Trees", "classification", "tabular", "raw", "extra_trees")]


def outcomes():
    return [{"id": "raw_logistic", "family": "logistic", "representation": "raw", "loss": .05},
            {"id": "raw_trees", "family": "extra_trees", "representation": "raw", "loss": .35}]


def test_cold_start_transparently_has_no_learned_history():
    ranking = rank_pipelines(candidates(), profile(), task())
    assert {row["source"] for row in ranking} == {"heuristic_cold_start"}
    assert all(row["history_datasets"] == 0 for row in ranking)
    assert {row["id"] for row in ranking} == {s.id for s in candidates()}


def test_same_dataset_is_excluded_from_history(tmp_path):
    path = tmp_path / "history.jsonl"
    store = HistoryStore(path)
    p = profile()
    store.record_run(p, task(), outcomes())
    assert store.query(p, task()) == []
    ranking = rank_pipelines(candidates(), p, task(), history_path=path)
    assert all(row["history_datasets"] == 0 for row in ranking)


def test_history_learns_priorities_from_other_tasks(tmp_path):
    path = tmp_path / "history.jsonl"
    store = HistoryStore(path)
    for seed in range(2, 6):
        store.record_run(profile(seed), task(), outcomes())
    ranking = rank_pipelines(candidates(), profile(1), task(), history_path=path)
    assert ranking[0]["id"] == "raw_logistic"
    assert ranking[0]["history_datasets"] == 4
    assert ranking[0]["source"] == "other_dataset_pipeline_history"


def test_related_source_and_metric_must_be_excluded(tmp_path):
    store = HistoryStore(tmp_path / "history.jsonl")
    store.record_run(profile(2), task(), outcomes(), source_group="same-study")
    store.record_run(profile(3), TaskSpec(task="classification", input_kind="tabular", metric="accuracy", split="iid"), outcomes())
    query = dict(profile(1), source_group="same-study")
    assert store.query(query, task()) == []


def test_reruns_are_not_independent_history_tasks(tmp_path):
    store = HistoryStore(tmp_path / "history.jsonl")
    for _ in range(3):
        store.record_run(profile(2), task(), outcomes())
    assert len(store.query(profile(1), task())) == 1


@pytest.mark.parametrize("extra", [{"test_accuracy": .99}, {"stage": "screening"}, {"evidence": "test"}])
def test_test_and_screening_outcomes_rejected(tmp_path, extra):
    store = HistoryStore(tmp_path / "history.jsonl")
    results = outcomes()
    results[0].update(extra)
    with pytest.raises(ValueError):
        store.record_run(profile(), task(), results)
    assert not store.path.exists()


def test_history_file_rejects_test_records_even_if_manually_inserted(tmp_path):
    path = tmp_path / "history.jsonl"
    store = HistoryStore(path)
    row = store.record_run(profile(2), task(), outcomes())
    row["evidence"] = "test"
    path.write_text(json.dumps(row) + "\n")
    assert not store.query(profile(1), task())
    assert store.warnings


def test_leave_dataset_out_diagnostic_excludes_itself(tmp_path):
    path = tmp_path / "history.jsonl"
    store = HistoryStore(path)
    store.record_run(profile(1), task(), outcomes())
    one = evaluate_history_router(path, top_k=1)
    assert one["datasets"][0]["history_datasets"] == 0
    store.record_run(profile(2), task(), outcomes())
    two = evaluate_history_router(path, top_k=1)
    assert all(item["history_datasets"] == 1 for item in two["datasets"])
    assert "retrospective" in two["scope"]
    assert two["retention_rate"] == 1.0


def test_routing_keeps_every_compatible_candidate_and_stable_reserve_keys():
    specs = candidates() + [PipelineSpec("reg", "Ridge", "regression", "tabular", "raw", "ridge")]
    a = rank_pipelines(specs, profile(), task(), seed=11)
    b = rank_pipelines(specs, profile(), task(), seed=11)
    assert len(a) == 2
    assert a == b
    c = rank_pipelines(specs, profile(), task(), seed=12)
    assert a[0]["score"] == c[0]["score"]
    assert a[0]["exploration_key"] != c[0]["exploration_key"]
