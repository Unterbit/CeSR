import json

from paretosignal.automl.contracts import TaskSpec
from paretosignal.cortex.learned_research import ValidatedResearchPolicy
from forge.benchmark import build_config
import pytest


TASK=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
PROFILE={'n_rows':2**12,'n_features':8,'missing_fraction':0.,'class_imbalance':1.}


def policy(rows):
    obj=ValidatedResearchPolicy.__new__(ValidatedResearchPolicy)
    obj._bytes=json.dumps({'entries':[{'lineage':f'source{i}','task':'classification','input_kind':'tabular',
        'metric':'accuracy','split':'iid','folds':3,
        'profile':{'rows_log2_bin':size,'features_log2_bin':3,'missing_bin':0,'imbalance_bin':10},
        'pipelines':[{'pipeline_id':'p','rank':rank}]} for i,(size,rank) in enumerate(rows)]}).encode()
    return obj


def test_abstains_without_enough_lineages_or_predictive_signal():
    assert not policy([(5,90),(8,90),(11,90),(14,90)]).recommend(PROFILE,TASK,['p'],folds=3)
    assert not policy([(3,50),(6,50),(9,50),(12,50),(15,50),(18,50)]).recommend(PROFILE,TASK,['p'],folds=3)


def test_uses_only_independently_predictive_nearby_evidence():
    rows=[(i,4*i) for i in (2,6,10,14,18,22)]
    learned=policy(rows).recommend(PROFILE,TASK,['p'],folds=3)
    assert learned['p']['support']==6
    assert learned['p']['loo_mse'] < .9*learned['p']['loo_baseline_mse']
    far={**PROFILE,'n_rows':2**29}
    assert not policy(rows).recommend(far,TASK,['p'],folds=3)
    assert not policy(rows).recommend(PROFILE,TASK,['p'],folds=3,excluded_lineages=['source0','source1'])


def test_forge_validated_arm_is_explicit_and_matched():
    manifest={'format':1,'datasets':[{'name':'example'}]}
    with pytest.raises(ValueError,match='local research'):
        build_config(manifest,'prior.sqlite3',validated_research_cortex=True)
    config=build_config(manifest,'prior.sqlite3',research_cortex_package='policy.json',
                        research_cortex_keys='keys.json',validated_research_cortex=True)
    arms={v['name']:v for v in config['variants']}
    assert arms['validated_cortex']['cortex_mode']=='validated_research'
    assert arms['validated_cortex']['settings']==arms['cold']['settings']


def test_dashboard_exposes_source_validated_comparison(tmp_path):
    from fastapi.testclient import TestClient
    from forge.dashboard import create_app
    with TestClient(create_app(tmp_path/'forge',8768),base_url='http://127.0.0.1:8768') as client:
        page=client.get('/').text
        assert 'studyValidated' in page and 'validated_research_cortex' in page
