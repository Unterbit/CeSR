"""Meaningful audit invariants: selection boundaries, metrics, and provenance."""
from pathlib import Path
import copy
import json

import numpy as np
import pytest

from paretosignal.automl.audits import (candidate_signature, compare_reference, published_reference_regret,
    error_analysis, paired_score_interval, selector_regret, summarize_run)
from paretosignal.automl import audit_protocol as protocol


def test_screening_and_infeasible_candidates_do_not_define_cv_best():
    report = {"metric":"accuracy", "validation_score":.8,
              "selected_pipeline":{"pipeline_id":"full"}, "settings":{"max_trials":4, "time_budget_s":120, "ensemble":True},
              "search":{"elapsed_s":45}, "catalogue":{"shortlist":["screen", "full", "expensive", "untried"]}}
    trace = [{"pipeline_id":"screen","stage":"screen","status":"complete","score":1.0},
             {"pipeline_id":"full","stage":"anchor","status":"complete","score":.8,"feasible":True},
             {"pipeline_id":"expensive","stage":"validate","status":"complete","score":.99,"feasible":False}]
    audit = summarize_run(report, trace)
    assert audit["coverage"]["full_cv_unique"] == 2
    assert audit["coverage"]["eligible_configurations"] == 1
    assert audit["selection"]["best_completed_score"] == .8
    assert audit["selection"]["selected_is_cv_best"] is True
    assert audit["coverage"]["shortlist_never_attempted"] == ["untried"]
    assert audit["budget"]["stopping_reason"] == "trial_limit"
    assert audit["budget"]["unused_s"] == 75
    assert any(f["code"] == "unused_budget" for f in audit["findings"])
    assert audit["selection"]["test_selector_regret"] is None


def test_explicit_stopping_reason_overrides_timing_guess():
    report = {"search":{"budget_s":120,"elapsed_s":110,"stop_reason":"trial_limit"}, "settings":{"max_trials":2}}
    audit = summarize_run(report, [])
    assert audit["budget"]["stopping_reason"] == "trial_limit"
    assert audit["budget"]["stopping_reason_inferred"] is False


def test_strict_reference_comparison_keeps_direction_and_failure():
    assert compare_reference(.99, 1.0, "accuracy")["reference_met"] is False
    assert compare_reference(.9, .9, "accuracy")["reference_met"] is True
    assert compare_reference(40, 44, "rmse")["reference_met"] is True
    assert compare_reference(45, 44, "rmse")["reference_met"] is False
    assert compare_reference(None, 44, "rmse")["reference_met"] is False
    assert compare_reference(.9, None, "accuracy")["reference_met"] is None


def test_published_reference_regret_boundaries_and_directions():
    compare = lambda s, r, m: published_reference_regret(s, r, m, comparability="verified_comparable")
    boundary = compare(.92511, .9738, "accuracy")
    assert boundary["relative_regret"] == pytest.approx(.05)
    assert boundary["within_five_percent"] is True
    assert compare(.92510, .9738, "accuracy")["within_five_percent"] is False
    assert compare(.8741, .9738, "accuracy")["relative_regret"] == pytest.approx((.9738-.8741)/.9738)
    assert compare(10.5, 10, "rmse")["within_five_percent"] is True
    assert compare(10.501, 10, "rmse")["within_five_percent"] is False
    assert compare(9, 10, "rmse")["relative_regret"] < 0
    assert compare(0, 0, "rmse")["within_five_percent"] is True
    assert compare(.001, 0, "rmse")["within_five_percent"] is False
    assert compare(.1, 0, "accuracy")["within_five_percent"] is None
    assert compare(-.4, -.2, "r2")["loss_gap"] == pytest.approx(.2)
    assert compare(-.4, -.2, "r2")["within_five_percent"] is None
    assert compare(float('nan'), .9, "accuracy")["status"] == "unavailable"
    assert compare(1., 5e-324, "mae")["relative_regret"] is None
    assert published_reference_regret(.9, .95, "accuracy")["within_five_percent"] is None
    with pytest.raises(ValueError): compare(1.1, .95, "accuracy")
    with pytest.raises(ValueError): compare(-1, 1, "mae")


def test_reference_comparability_must_be_declared_with_provenance(small_plan):
    repo, config, output = small_plan
    config['datasets'][0]['reference']['comparability'] = 'verified_comparable'
    with pytest.raises(ValueError, match='provenance'):
        protocol.register(config, output, repo=repo)
    ref = config['datasets'][0]['reference']
    ref.update(provenance='fixed test reference', comparability_explanation='same declared split and metric')
    plan = protocol.register(config, output, repo=repo)
    assert plan['datasets'][0]['reference']['comparability'] == 'verified_comparable'


def test_error_analysis_exposes_confusions_and_sse_tail():
    a = error_analysis(["a", "a", "b", "b"], ["b", "a", "a", "b"], "classification", class_names=["a", "b"])
    assert a["errors"] == 2 and a["correct"] == 2
    assert a["confusion_matrix"] == [[1,1],[1,1]]
    assert a["per_class"][0]["recall"] == .5
    assert a["accuracy_interval"] is None
    b = error_analysis([0., 1., 2.], [0., 1., 5.], "regression", train_target_range=[0,1])
    assert b["rmse"] == pytest.approx(np.sqrt(3))
    assert b["bias"] == 1
    assert b["worst_decile_squared_error_share"] == 1
    assert b["targets_outside_training_range"]["count"] == 1
    assert b["largest_errors"][0]["row"] == 2


def test_uncertainty_requires_declared_units_and_never_invents_pairing():
    assert not paired_score_interval([0,1], [0,1], [1,1], "classification")["available"]
    result = paired_score_interval([0,1]*15, [0,1]*15, [1,1]*15, "classification", repeats=100, evaluation_unit="iid_rows")
    assert result["available"] and result["improvement_a_over_b"] == .5
    assert 0 <= result["low"] <= .5 <= result["high"] <= 1
    interval = error_analysis([0,1]*15, [0,1]*15, "classification", evaluation_unit="iid_rows")["accuracy_interval"]
    assert 0 < interval["low"] < interval["high"] <= 1


def test_regret_is_diagnostic_and_does_not_mutate_candidate_selection():
    rows = [{"candidate_id":"selected", "score":.8,"status":"complete"},
            {"candidate_id":"another", "score":.9,"status":"complete"},
            {"candidate_id":"failed", "score":1.,"status":"evaluation_failed"}]
    original = copy.deepcopy(rows)
    result = selector_regret(.8, rows, "accuracy")
    assert result["value"] == pytest.approx(.1)
    assert result["best_audit_candidate"] == "another"
    assert result["use"] == "diagnostic_only" and rows == original
    assert candidate_signature({"pipeline_id":"a", "params":{"b":2,"a":1},"seed":42}) == candidate_signature({"pipeline_id":"a", "params":{"a":1,"b":2},"seed":42})


@pytest.fixture
def small_plan(tmp_path, monkeypatch):
    # Isolate source identity tests from concurrent work on unrelated source files.
    repo = tmp_path / "repo"; repo.mkdir()
    source = repo / "fixture.py"; source.write_text("immutable training fixture\n")
    monkeypatch.setattr(protocol, "source_snapshot", lambda root: {"fixture.py": protocol.file_hash(Path(root)/"fixture.py")})
    train = repo / "train.npz"; test = repo / "test.npz"
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 3)); y = 2*X[:,0]-3*X[:,1]+rng.normal(scale=.1,size=80)
    np.savez(train, X=X[:60], y=y[:60]); np.savez(test, X=X[60:], y=y[60:])
    config = {"name":"Generated workflow check", "datasets":[{"name":"fixture", "task":"regression", "metric":"rmse",
        "input_kind":"tabular", "evidence_class":"generated_workflow_check", "evaluation_unit":"iid_rows",
        "train":{"path":str(train),"sha256":protocol.file_hash(train)},
        "test":{"path":str(test),"sha256":protocol.file_hash(test)}, "reference":{"score":.5,"metric":"rmse"}}],
        "variants":[{"name":"ridge", "role":"fixed_portfolio", "settings":{"search_policy":"fixed_portfolio",
             "candidate_ids":["regression.tabular.raw.ridge"], "candidate_parameters":{"regression.tabular.raw.ridge":{"alpha":.01}},
             "time_budget_s":30., "trial_timeout_s":20., "max_trials":3, "folds":2, "ensemble":False,
             "symbolic":"off", "signal_backends":False, "selection_tolerance":0.}}], "seeds":[42]}
    return repo, config, tmp_path / "study"


def test_register_never_opens_test_and_seal_requires_all_fits(small_plan, monkeypatch):
    repo, config, output = small_plan
    test = Path(config["datasets"][0]["test"]["path"])
    original = Path.open
    def guard(self, *args, **kwargs):
        if self.resolve() == test.resolve():
            raise AssertionError("TEST opened before sealing")
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Path, "open", guard)
    plan = protocol.register(config, output, repo=repo)
    assert len(plan["jobs"]) == 1
    with pytest.raises(protocol.AuditProtocolError, match="Every registered"):
        protocol.seal(output)
    with pytest.raises(protocol.AuditProtocolError, match="requires a seal"):
        protocol.evaluate_registered(output)


def test_forge_study_commands_preserve_sealed_test_boundary(small_plan,monkeypatch,capsys):
    from forge.cli import main
    repo,config,output=small_plan
    config_path=repo/'study.json';config_path.write_text(json.dumps(config))
    original_register=protocol.register
    monkeypatch.setattr(protocol,'register',lambda config,out,repo:original_register(config,out,repo=small_plan[0]))
    test=Path(config['datasets'][0]['test']['path']);original_open=Path.open
    def guard(self,*args,**kwargs):
        if self.resolve()==test.resolve():raise AssertionError('TEST opened before seal')
        return original_open(self,*args,**kwargs)
    with monkeypatch.context() as context:
        context.setattr(Path,'open',guard)
        assert main(['study-register','--config',str(config_path),'--out',str(output)])==0
        assert json.loads(capsys.readouterr().out)['registered_runs']==1
        assert main(['study-evaluate','--out',str(output)])==2
        assert 'seal' in json.loads(capsys.readouterr().out)['error']
        assert main(['study-train','--out',str(output)])==0
        assert json.loads(capsys.readouterr().out)['runs'][0]['status']=='complete'
        assert main(['study-seal','--out',str(output)])==0
        assert json.loads(capsys.readouterr().out)['test_opened'] is False
    assert main(['study-evaluate','--out',str(output)])==0
    result=json.loads(capsys.readouterr().out)
    assert result['completed_outcomes']==1 and result['test_boundary']=='evaluation_after_verified_seal'
    assert main(['study-train','--out',str(output)])==2
    assert 'closed' in json.loads(capsys.readouterr().out)['error']


def test_protocol_mutation_and_source_changes_are_rejected(small_plan):
    repo, config, output = small_plan
    protocol.register(config, output, repo=repo)
    path=output/"protocol.json"; p=protocol.read_json(path); p["jobs"][0]["settings"]["seed"]=3
    protocol.write_json(path,p)
    with pytest.raises(protocol.AuditProtocolError, match="identity changed"):
        protocol.train_registered(output)
    output2=output.parent/"another"; protocol.register(config,output2,repo=repo)
    (repo/"fixture.py").write_text("changed source")
    with pytest.raises(protocol.AuditProtocolError, match="source changed"):
        protocol.train_registered(output2)


def test_failed_training_stays_in_reference_denominator(small_plan):
    repo, config, output = small_plan
    plan=protocol.register(config,output,repo=repo); job=plan["jobs"][0]
    folder=output/"runs"/job["run_id"]
    protocol.write_json(folder/"training_started.json",{"test_opened":False})
    protocol.close_interrupted(output,job["run_id"])
    protocol.seal(output)
    summary=protocol.evaluate_registered(output)
    assert summary["variants"][0]["reference_reached"] == 0
    assert summary["variants"][0]["reference_denominator"] == 1
    assert summary["variants"][0]["strict_match_or_beat_rate"] == 0
    assert summary["runs"][0]["status"] == "training_failed"
    with pytest.raises(protocol.AuditProtocolError, match="Training is closed"):
        protocol.train_registered(output)


def test_sealed_receipt_tampering_blocks_evaluation(small_plan):
    repo, config, output = small_plan
    plan=protocol.register(config,output,repo=repo); job=plan["jobs"][0]
    folder=output/"runs"/job["run_id"]
    protocol.write_json(folder/"training_started.json",{})
    protocol.close_interrupted(output,job["run_id"]); protocol.seal(output)
    receipt=protocol.read_json(folder/"training_receipt.json"); receipt["error"]="edited after seal"
    protocol.write_json(folder/"training_receipt.json",receipt)
    with pytest.raises(protocol.AuditProtocolError, match="receipt changed"):
        protocol.evaluate_registered(output)


@pytest.mark.slow
def test_real_fixed_portfolio_freeze_predict_and_retained_candidate_audit(small_plan):
    repo, config, output = small_plan
    protocol.register(config,output,repo=repo)
    receipts=protocol.train_registered(output)
    assert receipts[0]["status"] == "complete", receipts[0].get("error")
    assert receipts[0]["candidate_count"] >= 2
    protocol.seal(output)
    summary=protocol.evaluate_registered(output)
    assert summary["runs"][0]["status"] == "complete", summary["runs"][0].get("error")
    assert summary["variants"][0]["reference_reached"] == 1
    result=protocol.read_json(output/"runs"/receipts[0]["run_id"]/"evaluation.json")
    assert result["model_refitted"] is False and result["selection_changed"] is False
    assert result["published_reference_regret"]["status"] == "measured"
    assert result["published_reference_regret"]["within_five_percent"] is None
    assert summary["runs"][0]["published_reference_regret"] == result["published_reference_regret"]
    assert result["selector_regret"]["value"] >= -1e-12
    assert result["selector_regret"]["evaluated_candidates"] >= 3
    assert (output/"SUMMARY.md").is_file()
    # Re-reading a frozen completed evaluation is idempotent, never a refit.
    assert protocol.evaluate_registered(output)["runs"] == summary["runs"]


def test_full_cv_count_rejects_partial_fidelity_and_unverified_exports():
    report={"metric":"accuracy", "validation":{"folds":3}, "catalogue":{},"settings":{},"search":{}}
    rows=[{"pipeline_id":"partial","stage":"validate","status":"complete","score":.9,"fold_count":1},
          {"pipeline_id":"reduced","stage":"validate","status":"complete","score":.95,"fold_count":3,"resource":.3},
          {"pipeline_id":"export_failed","stage":"validate","status":"complete","score":.98,"fold_count":3,"export_verified":False},
          {"pipeline_id":"ok","stage":"validate","status":"complete","score":.8,"fold_count":3,"export_verified":True}]
    audit=summarize_run(report,rows)
    assert audit["coverage"]["full_cv_unique"] == 1
    assert audit["selection"]["best_completed_score"] == .8


def test_fold_boundary_audit_finds_group_and_chronological_leakage():
    from paretosignal.automl.audits import audit_split_membership
    validation={"strategy":"group", "membership":[{"fold":0,"train":[0,1],"validation":[2,3]}]}
    a=audit_split_membership(validation,n_rows=4,groups=["patient1","patient2","patient1","patient3"])
    assert a["status"] == "failed" and "group" in a["issues"][0]
    validation["strategy"]="time"
    b=audit_split_membership(validation,n_rows=4,times=[0,3,2,4])
    assert b["status"] == "failed" and "prediction times" in b["issues"][0]


def test_overlap_check_distinguishes_same_input_from_same_labelled_row():
    from paretosignal.automl.audits import overlap_diagnostic
    result=overlap_diagnostic([[1,2],[3,4]],["a","b"],[[1.,2.],[3.,4.],[5.,6.]],["a","c","d"])
    assert result["matching_predictor_rows"] == 2
    assert result["matching_labelled_rows"] == 1
    assert result["matching_evaluation_indices"] == [0]


def test_paired_reload_preserves_distinct_categorical_labels(tmp_path):
    output=tmp_path/"study"
    for run, predictions in [("a",["01","1"]),("b",["1","01"])]:
        folder=output/"runs"/run; folder.mkdir(parents=True)
        (folder/"selected_predictions.csv").write_text("row,actual,prediction\n0,01,"+predictions[0]+"\n1,1,"+predictions[1]+"\n")
    plan={"name":"label fixture", "plan_sha256":"fixture", "datasets":[{"name":"d", "task":"classification", "metric":"accuracy", "reference":{"score":1.0},
        "evidence_class":"generated_workflow_check", "evaluation_unit":"iid_rows"}], "seeds":[42],
        "variants":[{"name":"a","role":"blind_search"},{"name":"b","role":"blind_search"}], "jobs":[{"variant":"a"},{"variant":"b"}]}
    outcomes=[{"run_id":name,"variant":name,"role":"blind_search","dataset":"d","seed":42,"status":"complete","metric":"accuracy","score":score}
              for name,score in [("a",1.),("b",0.)]]
    summary=protocol.summarize_study(plan,outcomes,output)
    assert summary["paired_comparisons"][0]["interval"]["improvement_a_over_b"] == 1.0


def test_source_freeze_excludes_studio_but_covers_training_sources(tmp_path):
    repo=tmp_path/"repo"
    for path in [repo/"paretosignal/automl/engine.py",repo/"paretosignal/studio/server.py",repo/"paretosignal/studio/nested/jobs.py"]:
        path.parent.mkdir(parents=True,exist_ok=True); path.write_text("x = 1\n")
    before=protocol.source_snapshot(repo)
    assert set(before) == {"paretosignal/automl/engine.py"}
    (repo/"paretosignal/studio/server.py").write_text("x = 2\n")
    assert protocol.source_snapshot(repo) == before
    (repo/"paretosignal/automl/engine.py").write_text("x = 3\n")
    assert protocol.source_snapshot(repo) != before


def test_environment_records_training_backend_dependencies():
    snapshot=protocol.environment_snapshot()
    assert {"torch", "tensorflow-cpu", "PyWavelets", "llvmlite", "threadpoolctl"} <= set(snapshot["packages"])


def _reference_config(config):
    config=copy.deepcopy(config)
    config["variants"][0]["role"]="reference_reproduction"
    config["datasets"][0]["reference"]["recipes"]=[{"pipeline_id":"regression.tabular.raw.ridge", "params":{"alpha":.01},
        "source":"generated fixture", "fidelity":"reference_architecture_defaults"}]
    return config


@pytest.mark.slow
def test_baseline_delivery_cannot_pass_reference_reproduction(small_plan, monkeypatch):
    from paretosignal.automl import registry
    repo, config, output=small_plan
    config=_reference_config(config)
    config["datasets"][0]["reference"]["score"]=100.0  # Baseline would pass if it were wrongly scored.
    original=registry.availability
    monkeypatch.setattr(registry,"availability", lambda spec: (False,"fixture reference dependency unavailable") if spec.family=="ridge" else original(spec))
    protocol.register(config,output,repo=repo)
    receipt=protocol.train_registered(output)[0]
    assert receipt["status"] == "complete", receipt.get("error")
    assert receipt["model_delivery_status"] == "complete"
    assert receipt["reference_completed"] is False
    assert receipt["reference_candidate"] is None
    protocol.seal(output)
    test=Path(config["datasets"][0]["test"]["path"])
    original_open=Path.open
    def guard(self,*args,**kwargs):
        if self.resolve() == test.resolve():
            raise AssertionError("A missing reference should not need TEST predictions")
        return original_open(self,*args,**kwargs)
    monkeypatch.setattr(Path,"open",guard)
    summary=protocol.evaluate_registered(output)
    result=summary["runs"][0]
    assert result["status"] == "reference_not_completed"
    assert result["score"] is None and result["comparison"]["reference_met"] is False
    assert result["model_delivery_status"] == "complete" and result["reference_completed"] is False
    assert summary["variants"][0]["reference_reached"] == 0
    assert summary["variants"][0]["reference_denominator"] == 1
    assert summary["variants"][0]["delivered_models"] == 1
    assert summary["variants"][0]["successful_models"] == 0


@pytest.mark.slow
def test_reference_score_uses_frozen_reference_when_baseline_was_delivered(small_plan, monkeypatch):
    from paretosignal.automl.engine import AutoML
    repo, config, output=small_plan
    config=_reference_config(config)
    def choose_baseline(self,candidates,y,task):
        return next(c for c in candidates if c["row"].get("family")=="baseline"),0.0
    monkeypatch.setattr(AutoML,"_choose",choose_baseline)
    protocol.register(config,output,repo=repo)
    receipt=protocol.train_registered(output)[0]
    assert receipt["status"] == "complete", receipt.get("error")
    assert receipt["selected_pipeline"]["family"] == "baseline"
    assert receipt["reference_completed"] is True
    assert receipt["reference_candidate"]["pipeline_id"] == "regression.tabular.raw.ridge"
    protocol.seal(output)
    summary=protocol.evaluate_registered(output)
    result=summary["runs"][0]
    assert result["status"] == "complete", result.get("error")
    assert result["score"] < .5 and result["comparison"]["reference_met"] is True
    assert result["delivered_pipeline"]["family"] == "baseline"
    assert result["evaluated_pipeline"]["family"] == "ridge"
    assert result["score_source"] == "frozen_requested_reference_candidate"


def test_registered_audit_rejects_unfrozen_experience(small_plan):
    repo, config, output = small_plan
    config['variants'][0]={'name':'blind', 'role':'blind_search', 'settings':{
        'experience_mode':'read_write','experience_path':str(repo/'experience.sqlite3'),
        'time_budget_s':10,'max_trials':3,'folds':2}}
    with pytest.raises(ValueError, match='experience off'):
        protocol.register(config, output, repo=repo)
    assert not (output/'protocol.json').exists()


def test_registered_snapshot_freeze_and_evaluation_isolation(small_plan, monkeypatch):
    from paretosignal.automl.experience import ExperienceStore
    import sqlite3
    repo, config, output = small_plan
    database=repo/'experience.sqlite3'; store=ExperienceStore(database);store.close()
    config['experience_snapshot']={'path':str(database)}
    config['datasets'][0]['lineage_id']='held-out-lineage'
    config['variants'][0]={'name':'neighbor','role':'blind_search','settings':{
        'experience_mode':'read','meta_routing':'neighbors','time_budget_s':15.,'trial_timeout_s':5.,
        'max_trials':4,'shortlist_size':3,'finalists':1,'folds':2,'ensemble':False,'symbolic':'off','signal_backends':False}}
    plan=protocol.register(config,output,repo=repo)
    snapshot=output/plan['experience_snapshot']['path']; before=protocol.file_hash(snapshot)
    assert plan['jobs'][0]['settings']['excluded_lineages']==['held-out-lineage']
    with sqlite3.connect(database) as conn:conn.execute('CREATE TABLE changed_live_source (n INTEGER)')
    assert protocol._load_plan(output)['experience_snapshot']['sha256']==before
    test=Path(config['datasets'][0]['test']['path'])
    original=Path.open
    def guard(self,*args,**kwargs):
        if self.resolve()==test.resolve():raise AssertionError('TEST opened during training')
        return original(self,*args,**kwargs)
    with monkeypatch.context() as context:
        context.setattr(Path,'open',guard)
        receipts=protocol.train_registered(output)
    assert receipts[0]['status']=='complete',receipts[0]
    protocol.seal(output)
    protocol.evaluate_registered(output)
    assert protocol.file_hash(snapshot)==before
    with snapshot.open('ab') as stream:stream.write(b'tampered')
    with pytest.raises(protocol.AuditProtocolError,match='snapshot changed'):
        protocol.verify_seal(output)


def test_registered_read_only_confirmation_seals_only_delivered_model(small_plan, monkeypatch):
    from paretosignal.automl.experience import ExperienceStore
    repo,config,output=small_plan
    database=repo/'experience.sqlite3';store=ExperienceStore(database);store.close()
    config['experience_snapshot']={'path':str(database)}
    config['datasets'][0]['lineage_id']='held-out-lineage'
    config['variants'][0]={'name':'confirmation','role':'blind_search','settings':{
        'experience_mode':'read','meta_routing':'neighbors','search_policy':'adaptive_multifidelity',
        'confirmation_mode':'common_cv','confirmation_repeats':1,'time_budget_s':35.,'trial_timeout_s':10.,
        'max_trials':8,'shortlist_size':4,'finalists':2,'folds':2,'ensemble':False,
        'symbolic':'off','signal_backends':False,'selection_tolerance':0.}}
    test=Path(config['datasets'][0]['test']['path'])
    original=Path.open
    def guard(self,*args,**kwargs):
        if self.resolve()==test.resolve():raise AssertionError('TEST opened before sealing')
        return original(self,*args,**kwargs)
    with monkeypatch.context() as context:
        context.setattr(Path,'open',guard)
        plan=protocol.register(config,output,repo=repo)
        assert plan['jobs'][0]['settings']['retain_candidates'] is False
        snapshot=output/plan['experience_snapshot']['path'];before=protocol.file_hash(snapshot)
        receipt=protocol.train_registered(output)[0]
        assert receipt['status']=='complete',receipt
        assert receipt['candidate_count']==0
        assert receipt['audit']['selection']['confirmation_audit']['status']=='verified'
        protocol.seal(output)
    summary=protocol.evaluate_registered(output)
    assert summary['runs'][0]['status']=='complete',summary['runs'][0]
    result=protocol.read_json(output/'runs'/receipt['run_id']/'evaluation.json')
    assert result['score_source']=='frozen_delivered_model'
    assert result['model_refitted'] is False and result['selection_changed'] is False
    assert result['selector_regret']['status']=='not_measurable'
    assert result['selector_regret']['pool']=='not_retained'
    assert result['feasible_selector_regret']['value'] is None
    assert protocol.file_hash(snapshot)==before


def test_registered_confirmation_requires_verified_evidence():
    report={'confirmation':{'status':'complete'},'validation_score_kind':'confirmation_cv'}
    for audit in ({}, {'selection':{'confirmation_audit':{'status':'failed'}}}):
        with pytest.raises(protocol.AuditProtocolError,match='confirmation failed'):
            protocol._require_verified_confirmation(report,audit)
    protocol._require_verified_confirmation(report,{'selection':{'confirmation_audit':{'status':'verified'}}})
    # A documented fallback remains an intention-to-evaluate outcome.
    protocol._require_verified_confirmation({'confirmation':{'status':'fallback'},
                                             'validation_score_kind':'selection_cv'}, {})
