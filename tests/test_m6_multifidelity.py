"""Opt-in screening must not change the full-evidence selection contract."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from paretosignal.automl import AutoML, SearchSettings, TaskSpec, load_bundle
from paretosignal.automl.cli import parser
from paretosignal.automl.scheduling import multifidelity_promotions


def test_promotion_uses_only_completed_comparable_probes_and_keeps_diversity():
    specs = [SimpleNamespace(id=str(i), family=family) for i, family in enumerate(['a', 'a', 'b', 'c', 'd'])]
    probes = [({'status':'complete', 'fold_count':1, 'loss':loss}, spec)
              for loss, spec in zip([.1, .2, .3, .4, .5], specs)]
    probes[3][0]['status'] = 'timeout'
    probes[4][0]['fold_count'] = 2
    promoted = multifidelity_promotions(probes, limit=2, seed=42)
    assert [spec.id for spec in promoted] == ['0', '2']
    assert multifidelity_promotions(probes, limit=2, seed=42) == promoted
    assert multifidelity_promotions(probes, limit=1, seed=42) == [specs[0]]
    assert not multifidelity_promotions(probes, limit=0, seed=42)


def test_timeout_rescue_keeps_leader_and_requires_more_time_and_new_family():
    a,b,c,d=[SimpleNamespace(id=str(i),family=f) for i,f in enumerate(('a','b','c','d'))]
    probes=[({'status':'complete','fold_count':1,'loss':.1},a),
            ({'status':'complete','fold_count':1,'loss':.2},b),
            ({'status':'timeout','elapsed_s':2.},c),
            ({'status':'memory_limit','elapsed_s':2.},d)]
    assert [x.id for x in multifidelity_promotions(probes,limit=2,seed=42,rescue_time_limit=5.)]==['0','2']
    assert [x.id for x in multifidelity_promotions(probes,limit=2,seed=42,rescue_time_limit=2.)]==['0','1']
    assert [x.id for x in multifidelity_promotions(probes,limit=2,seed=42,rescue_time_limit=5.,protected_families=['c'])]==['0','1']
    assert [x.id for x in multifidelity_promotions(probes,limit=1,seed=42,rescue_time_limit=5.)]==['0']
    probes[2][0]['elapsed_s']=0.
    assert [x.id for x in multifidelity_promotions(probes,limit=2,seed=42,rescue_time_limit=5.)]==['0','1']


def test_timed_out_screen_is_remeasured_at_full_fidelity(monkeypatch):
    from paretosignal.automl.resources import BoundedWorker
    original=BoundedWorker.run
    target='classification.tabular.raw.gaussian_nb'
    def timeout_screen(self,request,**kwargs):
        if request.get('op')=='evaluate' and not request.get('refit') and request['spec']['id']==target:
            return {'status':'timeout','error':'Injected short screen timeout','elapsed_s':.5}
        return original(self,request,**kwargs)
    monkeypatch.setattr(BoundedWorker,'run',timeout_screen)
    X,y=make_classification(n_samples=120,n_features=5,n_informative=4,n_redundant=0,random_state=31)
    ids=[f'classification.tabular.raw.{name}' for name in ('logistic','decision_tree','gaussian_nb','lda','qda')]
    cfg=SearchSettings(search_policy='adaptive_multifidelity',time_budget_s=30,trial_timeout_s=8,max_trials=10,
        shortlist_size=5,finalists=2,folds=3,candidate_ids=ids,symbolic='off',signal_backends=False,ensemble=False)
    model=AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),cfg).fit(X,y)
    trace=model.report_['search']['adaptive_multifidelity']
    assert target in trace['timeout_rescue_planned'] and target in trace['timeout_rescue_attempted']
    rows=[row for row in model.leaderboard_ if row['pipeline_id']==target]
    assert any(row['stage']=='screen' and row['status']=='timeout' for row in rows)
    assert any(row['stage']=='validate' and row['status']=='complete' and row['fold_count']==3 and row['export_verified'] for row in rows)
    selected=next(row for row in model.leaderboard_ if row['trial']==model.report_['selected_pipeline']['trial'])
    assert selected['stage']!='screen' and selected['export_verified']


def test_cli_requires_explicit_opt_in():
    args = ['train', '--data', 'input.csv', '--goal', 'classify', '--out', 'result']
    assert parser().parse_args(args).search_policy == 'coverage_first'
    assert parser().parse_args(args + ['--search-policy', 'adaptive_multifidelity']).search_policy == 'adaptive_multifidelity'


def test_failed_screens_fall_back_to_full_cv(monkeypatch):
    from paretosignal.automl.resources import BoundedWorker
    original = BoundedWorker.run
    def fail_screen(self, request, **kwargs):
        if request.get('op') == 'evaluate' and not request.get('refit'):
            return {'status':'timeout', 'error':'synthetic screening timeout', 'elapsed_s':0.0}
        return original(self, request, **kwargs)
    monkeypatch.setattr(BoundedWorker, 'run', fail_screen)
    X, y = make_classification(n_samples=90, n_features=5, n_informative=4, n_redundant=0, random_state=12)
    ids = [f'classification.tabular.raw.{name}' for name in ('logistic','decision_tree','gaussian_nb','lda','qda')]
    settings = SearchSettings(search_policy='adaptive_multifidelity',time_budget_s=25,trial_timeout_s=8,
        max_trials=8,shortlist_size=5,folds=2,candidate_ids=ids,symbolic='off',signal_backends=False,ensemble=False)
    model = AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),settings).fit(X,y)
    assert model.report_['search']['adaptive_multifidelity']['fallback'] == 'direct_full_cv_without_completed_screen'
    assert any(row.get('stage') == 'validate' and row.get('status') == 'complete' for row in model.leaderboard_)
    assert all(row.get('status') != 'complete' for row in model.leaderboard_ if row.get('stage') == 'screen')


@pytest.mark.parametrize('split', ['iid', 'group', 'time'])
def test_real_multifidelity_never_selects_a_probe_and_respects_splits(tmp_path, split):
    X, y = make_classification(n_samples=120, n_features=5, n_informative=4, n_redundant=0, random_state=31)
    X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(5)])
    groups = np.repeat(np.arange(24), 5) if split == 'group' else None
    times = np.arange(len(y)) if split == 'time' else None
    ids = [f'classification.tabular.raw.{name}' for name in ('logistic','decision_tree','gaussian_nb','lda','qda')]
    settings = SearchSettings(search_policy='adaptive_multifidelity', time_budget_s=30, trial_timeout_s=10,
        max_trials=8, shortlist_size=5, finalists=3, folds=3, candidate_ids=ids, symbolic='off',
        signal_backends=False, ensemble=False, seed=42)
    if split == 'iid':
        settings.experience_mode = 'read_write'
        settings.experience_path = str(tmp_path / 'experience.sqlite3')
    task = TaskSpec(task='classification', input_kind='tabular', metric='accuracy', split=split, gap=1 if times is not None else 0)
    model = AutoML(task, settings).fit(X, y, groups=groups, times=times)
    screened = [row for row in model.leaderboard_ if row.get('stage') == 'screen' and row.get('status') == 'complete']
    assert screened and all(row['fold_count'] == 1 and row['resource'] == 1 and not row['feasible'] for row in screened)
    selected = next(row for row in model.leaderboard_ if row['trial'] == model.report_['selected_pipeline']['trial'])
    assert selected['stage'] != 'screen' and selected['fold_count'] == 3 and selected['export_verified']
    assert len(model.leaderboard_) <= settings.max_trials
    assert model.report_['search']['adaptive_multifidelity']['confirmation'] == 'off'
    timing = model.report_['timing']
    assert timing['input_validation_split_and_profile_s'] >= 0 and timing['routing_s'] >= 0
    assert timing['worker_phase_elapsed_s']['fit'] > 0
    if split == 'iid':
        import sqlite3
        with sqlite3.connect(settings.experience_path) as db:
            probes = db.execute("SELECT evidence_kind,n_folds_expected,n_folds_completed,export_verified FROM trials WHERE stage='screen' AND status='complete'").fetchall()
        assert probes and all(row == ('screening_cv', 1, 1, 0) for row in probes)
    for fold in model.report_['validation']['membership']:
        train, valid = fold['train'], fold['validation']
        assert not set(train) & set(valid)
        if groups is not None:
            assert set(groups[train]).isdisjoint(set(groups[valid]))
        if times is not None:
            assert max(train) + task.gap < min(valid)
    path = model.save(tmp_path / 'bundle')
    np.testing.assert_array_equal(model.predict(X), load_bundle(path).predict(X))
