"""Synthetic-only checks of the independent fresh-study analysis."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_v13_statistics import (classification_metrics, classification_pair,
                                  exact_mcnemar, holm_adjust, official_targets,
                                  regression_metrics, regression_pair, verify_rows)


def test_exact_mcnemar_uses_only_discordant_rows_and_matches_binomial():
    assert exact_mcnemar(0, 0) == 1
    for wins, losses in [(3, 0), (10, 2), (13, 13), (0, 12), (1, 64)]:
        assert exact_mcnemar(wins, losses) == pytest.approx(binomtest(wins, wins + losses, p=.5).pvalue)


def test_holm_preserves_input_order_and_one_full_family():
    p = np.array([.03, .001, .02, .9, .01])
    assert np.allclose(holm_adjust(p), [.06, .005, .06, .9, .04])
    adjusted = holm_adjust(np.r_[p, np.ones(5)])
    assert np.all(adjusted[:5] >= holm_adjust(p))
    with pytest.raises(ValueError):
        holm_adjust([-.1, .1])


def test_classification_counts_and_pair_direction():
    y = np.array(["a", "a", "a", "b", "b", "b"])
    a = np.array(["a", "a", "b", "b", "b", "b"])
    b = np.array(["a", "b", "b", "a", "b", "b"])
    result = classification_metrics(y, a)
    assert result["accuracy"] == pytest.approx(5 / 6)
    assert result["balanced_accuracy"] == pytest.approx(5 / 6)
    pair = classification_pair(y, a, b, replicates=500)
    assert pair["a_correct_b_wrong"] == 2 and pair["a_wrong_b_correct"] == 0
    assert pair["accuracy_difference"] == pytest.approx(1 / 3)
    assert pair["mcnemar_exact_p_two_sided"] == .5
    reverse = classification_pair(y, b, a, replicates=500)
    assert reverse["paired_bootstrap_95"] == pytest.approx([-pair["paired_bootstrap_95"][1], -pair["paired_bootstrap_95"][0]])
    assert reverse["mcnemar_exact_p_two_sided"] == pair["mcnemar_exact_p_two_sided"]


def test_bootstrap_reproduces_registered_harness_on_synthetic_data():
    from benchmark_v12 import paired
    from benchmark_regression_v12 import paired_rmse
    y = np.array(["a"] * 5 + ["b"] * 5)
    a = np.array(["a", "a", "a", "b", "b", "a", "b", "b", "b", "b"])
    b = y[::-1]
    actual, expected = classification_pair(y, a, b), paired(y, a, b)
    for key in ["accuracy_difference", "paired_bootstrap_95", "balanced_accuracy_difference", "stratified_balanced_accuracy_bootstrap_95", "mcnemar_exact_p_two_sided"]:
        assert actual[key] == pytest.approx(expected[key])
    y = np.linspace(0, 1, 12)
    a, b = y + np.linspace(-.4, .2, 12), y + .7
    actual, expected = regression_pair(y, a, b), paired_rmse(y, a, b)
    for key in ["rmse_difference", "paired_bootstrap_95"]:
        assert actual[key] == pytest.approx(expected[key])


def test_regression_bias_rmse_tail_and_interval_orientation():
    y = np.arange(12, dtype=float)
    a, b = y + .5, y + 2
    metrics = regression_metrics(y, a)
    assert metrics["rmse"] == .5 and metrics["mae"] == .5 and metrics["mean_signed_error"] == .5
    assert metrics["top_10pct_rows_count"] == 2
    pair = regression_pair(y, a, b, replicates=500)
    assert pair["rmse_difference"] == -1.5
    assert pair["paired_bootstrap_95"] == [-1.5, -1.5]
    assert pair["relative_rmse_reduction"] == .75
    assert pair["relative_rmse_reduction_bootstrap_95"] == [.75, .75]
    assert regression_pair(y, a, y, replicates=100)["relative_rmse_reduction"] is None


def test_official_target_parser_and_strict_row_alignment(tmp_path):
    path = tmp_path / "synthetic.ts"
    path.write_text("@problemName fixture\n@classLabel true 01 02\n@data\n1,2,3:01\n# ignored\n4,5,6:02\n")
    truth = official_targets(path, "classification")
    assert truth.tolist() == ["01", "02"]
    frame = pd.DataFrame({"row": [0, 1], "truth": truth, "prediction": ["01", "01"], "correct": [True, False]})
    assert verify_rows(frame, truth, "classification").tolist() == ["01", "01"]
    with pytest.raises(ValueError, match="Rows are"):
        verify_rows(frame.iloc[::-1], truth, "classification")
    frame.loc[0, "truth"] = "02"
    with pytest.raises(ValueError, match="official TEST"):
        verify_rows(frame, truth, "classification")


def test_missing_or_nonfinite_pair_data_rejected():
    with pytest.raises(ValueError):
        classification_pair(["a", "b"], ["a"], ["b", "b"])
    with pytest.raises(ValueError):
        regression_pair([0, 1], [0, np.inf], [0, 1])


def test_analysis_cannot_open_outcomes_without_gate(tmp_path):
    from verify_v13_statistics import run
    with pytest.raises(RuntimeError, match="Fresh test gate closed"):
        run(tmp_path, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_publication_expansion_rows_skip_absent_legacy_tables_without_dropping_methods(tmp_path, monkeypatch):
    import verify_v13_statistics as verifier
    monkeypatch.setattr(verifier, "ROOT", tmp_path)
    source = tmp_path / "reports/v12_analysis/sources"
    source.mkdir(parents=True)
    suite = tmp_path / "synthetic_suite"
    (suite / "frozen_engines").mkdir(parents=True)
    (suite / "sources").mkdir()
    snapshot = suite / "frozen_engines/v13.json"
    snapshot.write_text('{"synthetic":true}\n')
    manifest, tables, chosen = [], [], {}
    for figure, models in [(6, range(13)), (7, range(13)), (8, range(8, 21))]:
        for model_id in models:
            model = f"m{model_id}"
            relative = f"published_tser2024/figure_{figure}/{model}.csv"
            path = source / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            value = float((100 if figure == 8 else 200) - model_id)
            path.write_text(f"dataset,0\n{'LegacyFixture' if figure == 6 else 'ExpansionFixture'},{value}\n")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            manifest.append({"relative_path": relative, "metric": "rmse", "model": model, "sha256": digest})
            if figure != 6:
                tables.append({"relative_path": str(path.relative_to(tmp_path)), "model": model,
                               "value": value, "sha256": digest, "score_column": "0"})
                chosen[model] = value
    (source / "published_bakeoff2024_manifest.json").write_text("[]\n")
    (source / "published_tser2024_manifest.json").write_text(json.dumps(manifest))
    plan = {"datasets": [{"name": "ExpansionFixture", "task": "regression",
                          "train": {"sha256": "synthetic_train", "archive_doi": "synthetic_archive"},
                          "test": {"sha256": "synthetic_test", "archive_doi": "synthetic_archive"}}]}
    reference = {"name": "ExpansionFixture", "task": "regression", "train_sha256": "synthetic_train",
                 "test_sha256": "synthetic_test", "exact_publication_archive_doi": "synthetic_archive",
                 "published_methods": chosen, "published_method_count": 21,
                 "published_value": 80., "published_models": ["m20"], "source_tables": tables,
                 "paper_doi": "synthetic_paper"}
    document = {"v13_engine_snapshot_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(), "datasets": [reference]}
    (suite / "sources/published_comparators.json").write_text(json.dumps(document))
    result = verifier.verify_publication_sources(plan, suite)["ExpansionFixture"]
    assert result["raw_table_count"] == 26 and result["method_count"] == 21
    assert result["value"] == 80 and result["models"] == ["m20"]
    # Missing a real method must still fail, unlike a genuinely absent legacy row.
    reference["published_methods"].pop("m20")
    (suite / "sources/published_comparators.json").write_text(json.dumps(document))
    with pytest.raises(ValueError, match="method list differs"):
        verifier.verify_publication_sources(plan, suite)
