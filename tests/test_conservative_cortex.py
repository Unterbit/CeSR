import json
from paretosignal.automl.contracts import TaskSpec
from paretosignal.cortex.learned_research import ConservativeResearchPolicy


def policy(ranks):
    obj=ConservativeResearchPolicy.__new__(ConservativeResearchPolicy)
    obj._bytes=json.dumps({'entries':[{'lineage':f'source{i}','task':'classification','input_kind':'tabular',
        'metric':'balanced_accuracy','split':'group','folds':3,
        'profile':{'rows_log2_bin':7,'features_log2_bin':3,'missing_bin':0,'imbalance_bin':2},
        'pipelines':[{'pipeline_id':'p','rank':rank}]} for i,rank in enumerate(ranks)]}).encode()
    return obj


def test_conservative_cortex_abstains_on_weak_or_conflicting_sources():
    task=TaskSpec(task='classification',input_kind='tabular',metric='balanced_accuracy',split='group')
    profile={'n_rows':128,'n_features':8,'missing_fraction':0.,'class_imbalance':1.}
    assert not policy([90,90,90]).recommend(profile,task,['p'],folds=3)
    assert not policy([90,90,10,10]).recommend(profile,task,['p'],folds=3)
    result=policy([90,90,90,90]).recommend(profile,task,['p'],folds=3)
    assert result['p']['support']==4 and result['p']['priority_delta']>0
    assert not policy([90,90,90,90]).recommend(profile,task,['p'],folds=3,excluded_lineages=['source0'])
