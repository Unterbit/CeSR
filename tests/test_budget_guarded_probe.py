import json
import pytest
from forge.benchmark import build_config
from paretosignal.automl.contracts import TaskSpec
from paretosignal.cortex.probe_research import GuardedProbeResearchPolicy, ProfiledProbeResearchPolicy


def test_forge_scales_default_cap_but_respects_explicit_caps():
    manifest = {'format': 1, 'datasets': [{'name': 'example'}]}
    assert build_config(manifest, 'snapshot', budget=75)['variants'][0]['settings']['max_trials'] == 300
    assert build_config(manifest, 'snapshot', budget=75, max_trials=7)['variants'][0]['settings']['max_trials'] == 7
    assert build_config(manifest, 'snapshot', budget=3600)['variants'][0]['settings']['max_trials'] == 1000
    with pytest.raises(ValueError):
        build_config(manifest, 'snapshot', budget=float('nan'))


def test_guard_accepts_consistent_sources_and_rejects_weak_or_excluded(monkeypatch):
    p = 'regression.tabular.raw.'
    def recommendation(self, task, candidates, probes, **kwargs):
        return {p+'xgboost': {'priority_delta': .1, 'support': 20}}, {'tree_beats_linear': True}
    monkeypatch.setattr(ProfiledProbeResearchPolicy, 'recommend_after_probes', recommendation)
    entries = []
    for i in range(10):
        entries.append({'lineage': str(i), 'task':'regression', 'input_kind':'tabular', 'metric':'rmse',
          'split':'iid', 'folds':3, 'pipelines':[{'pipeline_id':p+'ridge','rank':20},
          {'pipeline_id':p+'extra_trees','rank':80},{'pipeline_id':p+'xgboost','rank':80}]})
    policy = GuardedProbeResearchPolicy.__new__(GuardedProbeResearchPolicy)
    policy._bytes = json.dumps({'entries': entries}).encode()
    task = TaskSpec(task='regression',input_kind='tabular',metric='rmse',split='iid')
    prior, info = policy.recommend_after_probes(task, [p+'xgboost'], [], folds=3)
    assert p+'xgboost' in prior and info['guard_decisions'][0]['accepted']
    prior, info = policy.recommend_after_probes(task, [p+'xgboost'], [], folds=3, excluded_lineages=['0','1','2'])
    assert not prior and info['reason'] == 'insufficient_source_consistency'
    for row in entries[:4]: row['pipelines'][-1]['rank'] = 10
    policy._bytes = json.dumps({'entries': entries}).encode()
    prior, info = policy.recommend_after_probes(task, [p+'xgboost'], [], folds=3)
    assert not prior and info['guard_decisions'][0]['source_count'] == 10


def test_guarded_arm_is_opt_in_and_matched():
    cfg=build_config({'format':1,'datasets':[{'name':'example'}]},'history',
        research_cortex_package='package', research_cortex_keys='keys',guarded_probe_research_cortex=True)
    arms={v['name']:v for v in cfg['variants']}
    assert arms['guarded_probe_cortex']['cortex_mode']=='guarded_probe_research'
    assert arms['guarded_probe_cortex']['settings']==arms['cold']['settings']
