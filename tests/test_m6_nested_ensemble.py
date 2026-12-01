"""Training-only nested ensemble worker prototype; not a search policy."""
import copy

import joblib
import numpy as np
import pytest
from sklearn.datasets import make_classification

from paretosignal.automl.nested_ensemble import audit_nested_evidence, audit_refit_evidence, confirm_frozen_ensemble
from paretosignal.automl.registry import list_pipelines
from paretosignal.automl.resources import BoundedWorker


class Events:
    def __init__(self):
        self.items = []

    def send(self, value):
        self.items.append(value)


def recipes(task):
    families = ('logistic', 'decision_tree') if task == 'classification' else ('ridge', 'huber')
    by_id = {item.id:item for item in list_pipelines()}
    return [{'spec':by_id[f'{task}.tabular.raw.{family}'].to_dict(), 'params':{}, 'seed':42}
            for family in families]


def iid_fixture():
    X,y = make_classification(n_samples=120,n_features=5,n_informative=4,n_redundant=0,random_state=21)
    train,valid = np.arange(80),np.arange(80,120)
    return {'X':X,'y':y,'task':'classification','metric':'accuracy','n_classes':2,
            'positive_index':1,'split':'iid','splits':[(train,valid)]}


def request(task, **changes):
    result={'op':'confirm_frozen_ensemble','members':recipes(task),'inner_folds':3,'seed':42,'gap':0}
    result.update(changes)
    return result


def test_outer_labels_cannot_change_inner_weights_or_inner_scores():
    data=iid_fixture();events=Events()
    original=confirm_frozen_ensemble(request('classification'),data,events)
    altered=copy.deepcopy(data);altered['y'][altered['splits'][0][1]] ^= 1
    changed=confirm_frozen_ensemble(request('classification'),altered,Events())
    a,b=original['folds'][0],changed['folds'][0]
    assert a['weights']==b['weights'] and a['inner_fold_scores']==b['inner_fold_scores']
    assert a['inner_member_fits']==6 and a['outer_member_refits']==2 and a['inner_oof_rows']==80
    assert a['score'] != b['score']
    assert original['weight_selection']=='inner_oof_only'
    assert not ({'predictions','labels','y'} & set(a))
    outer_train,outer_valid=set(a['outer_train']),set(a['outer_validation'])
    for fold in a['inner_membership']:
        assert set(fold['train']).isdisjoint(fold['validation'])
        assert set(fold['train']) | set(fold['validation']) <= outer_train
        assert outer_valid.isdisjoint(fold['train']) and outer_valid.isdisjoint(fold['validation'])
    assert any(event['event']=='inner_fit' for event in events.items)


def test_each_inner_profile_uses_only_its_inner_training_rows(monkeypatch):
    from paretosignal.automl import data as data_module
    data=iid_fixture();original=data_module.profile_data;calls=[]
    positions={tuple(row):i for i,row in enumerate(data['X'])}
    def capture(X,y,task,input_kind):
        calls.append({positions[tuple(row)] for row in np.asarray(X)})
        return original(X,y,task,input_kind)
    monkeypatch.setattr(data_module,'profile_data',capture)
    fold=confirm_frozen_ensemble(request('classification'),data,Events())['folds'][0]
    assert calls[0]==set(fold['outer_train'])
    assert calls[1:]==[set(inner['train']) for inner in fold['inner_membership']]
    assert all(set(inner['validation']).isdisjoint(profile)
               for inner,profile in zip(fold['inner_membership'],calls[1:]))


def test_audit_recomputes_membership_weights_and_score_aggregation():
    data=iid_fixture();configuration=request('classification')
    result=confirm_frozen_ensemble(configuration,data,Events())
    assert audit_nested_evidence(result,configuration,data)['status']=='verified'
    altered=copy.deepcopy(result);altered['folds'][0]['inner_membership'][0]['train'].append(100)
    assert audit_nested_evidence(altered,configuration,data)['status']=='failed'
    altered=copy.deepcopy(result);altered['folds'][0]['weight_evidence'][0]['fold_scores']=[2.,2.,2.]
    assert audit_nested_evidence(altered,configuration,data)['status']=='failed'
    altered=copy.deepcopy(result);altered['score'] += .1
    assert audit_nested_evidence(altered,configuration,data)['status']=='failed'
    altered=copy.deepcopy(result);altered['folds'][0]['inner_member_fits'] += 1
    assert audit_nested_evidence(altered,configuration,data)['status']=='failed'
    altered=copy.deepcopy(configuration);altered['members'][0]['seed']+=1
    assert audit_nested_evidence(result,altered,data)['status']=='failed'


@pytest.mark.parametrize('split',['group','time'])
def test_nested_regression_preserves_outer_and_inner_boundaries(split):
    rng=np.random.default_rng(9);X=rng.normal(size=(120,4));y=X[:,0]*2+rng.normal(size=120)*.1
    groups=np.repeat(np.arange(30),4) if split=='group' else None
    times=np.arange(120) if split=='time' else None
    train=np.arange(78 if split=='time' else 80);valid=np.arange(80,120)
    data={'X':X,'y':y,'task':'regression','metric':'rmse','split':split,'groups':groups,'times':times,
          'splits':[(train,valid)]}
    result=confirm_frozen_ensemble(request('regression',gap=1 if split=='time' else 0),data,Events())
    fold=result['folds'][0]
    assert np.isfinite(fold['score']) and sum(fold['weights'])==pytest.approx(1)
    assert audit_nested_evidence(result,request('regression',gap=1 if split=='time' else 0),data)['status']=='verified'
    for inner in fold['inner_membership']:
        if split=='group':
            assert set(groups[inner['train']]).isdisjoint(groups[inner['validation']])
        else:
            assert max(inner['train'])+1 < min(inner['validation'])
            assert max(times[inner['train']]) < min(times[inner['validation']])


def test_invalid_outer_boundaries_are_rejected():
    data=iid_fixture();data['splits']=[(np.arange(80),np.arange(79,120))]
    with pytest.raises(ValueError,match='overlap'):
        confirm_frozen_ensemble(request('classification'),data,Events())
    data=iid_fixture();data['split']='group';data['groups']=np.repeat(np.arange(30),4)
    data['splits']=[(np.arange(78),np.arange(78,120))]
    with pytest.raises(ValueError,match='groups overlap'):
        confirm_frozen_ensemble(request('classification'),data,Events())
    data=iid_fixture();train,valid=data['splits'][0];data['splits'].append((train,valid))
    with pytest.raises(ValueError,match='multiple folds'):
        confirm_frozen_ensemble(request('classification'),data,Events())


def test_multiclass_probability_blend_uses_aligned_classes():
    X,y=make_classification(n_samples=150,n_features=6,n_informative=5,n_redundant=0,
                            n_classes=3,n_clusters_per_class=1,random_state=8)
    data={'X':X,'y':y,'task':'classification','metric':'log_loss','n_classes':3,
          'split':'iid','splits':[(np.arange(110),np.arange(110,150))]}
    result=confirm_frozen_ensemble(request('classification'),data,Events())
    assert result['status']=='complete' and np.isfinite(result['score'])
    assert len(result['folds'][0]['weights'])==2


def test_bounded_worker_runs_real_nested_confirmation_and_reports_failures(tmp_path):
    path=tmp_path/'data.joblib';joblib.dump(iid_fixture(),path)
    with BoundedWorker(path,memory_limit_mb=2048,threads=1) as worker:
        result=worker.run(request('classification'),timeout_s=25)
        assert result['status']=='complete',result
        assert result['weight_selection']=='inner_oof_only' and len(result['folds'])==1
        failure=worker.run(request('classification',inner_folds=1),timeout_s=10)
        assert failure['status']=='failed' and 'Inner folds' in failure['error']
        assert worker.run(request('classification'),timeout_s=0)['status']=='timeout'
        worker.close()
        assert worker.run(request('classification'),timeout_s=.01)['status']=='timeout'
        assert worker.process is None


@pytest.mark.parametrize('task',['classification','regression'])
def test_bounded_worker_refits_training_only_blend_and_verifies_export(tmp_path,task):
    if task=='classification':
        data=iid_fixture()
    else:
        rng=np.random.default_rng(11);X=rng.normal(size=(120,4));y=X[:,0]*2+rng.normal(size=120)*.1
        data={'X':X,'y':y,'task':'regression','metric':'rmse','split':'group',
              'groups':np.repeat(np.arange(30),4)}
    path=tmp_path/'data.joblib';joblib.dump(data,path)
    destination=tmp_path/'ensemble.joblib'
    configuration=request(task,op='refit_frozen_ensemble',model_path=str(destination))
    with BoundedWorker(path,memory_limit_mb=2048,threads=1) as worker:
        result=worker.run(configuration,timeout_s=25)
    assert result['status']=='complete',result
    assert result['export_verified'] is True and result['weight_selection']=='training_oof_only'
    assert result['inner_member_fits']==6 and result['full_member_refits']==2
    assert 'not confirmation' in result['note'] and destination.exists()
    assert audit_refit_evidence(result,configuration,data)['status']=='verified'
    altered=copy.deepcopy(result);altered['inner_membership'][0]['train'].append(999)
    assert audit_refit_evidence(altered,configuration,data)['status']=='failed'
    altered=copy.deepcopy(result);altered['full_member_refits']+=1
    assert audit_refit_evidence(altered,configuration,data)['status']=='failed'
    altered=copy.deepcopy(configuration);altered['members'][0]['params']['changed']=True
    assert audit_refit_evidence(result,altered,data)['status']=='failed'
    model=joblib.load(destination)
    assert len(model.predict(data['X']))==len(data['y'])
    if task=='classification':
        probabilities=model.predict_proba(data['X'])
        assert probabilities.shape==(len(data['y']),2)
        np.testing.assert_allclose(probabilities.sum(axis=1),1)
    else:
        groups=data['groups']
        for fold in result['inner_membership']:
            assert set(groups[fold['train']]).isdisjoint(groups[fold['validation']])


def test_chronological_refit_preserves_gap_and_failure_has_no_export(tmp_path):
    rng=np.random.default_rng(17);X=rng.normal(size=(120,4));y=X[:,0]+rng.normal(size=120)*.1
    data={'X':X,'y':y,'task':'regression','metric':'rmse','split':'time','times':np.arange(120)}
    path=tmp_path/'time.joblib';joblib.dump(data,path)
    destination=tmp_path/'time-ensemble.joblib'
    configuration=request('regression',op='refit_frozen_ensemble',model_path=str(destination),gap=2)
    with BoundedWorker(path,memory_limit_mb=2048,threads=1) as worker:
        invalid=worker.run({**configuration,'inner_folds':1},timeout_s=10)
        assert invalid['status']=='failed' and not destination.exists()
        result=worker.run(configuration,timeout_s=25)
    assert result['status']=='complete' and result['export_verified'],result
    assert audit_refit_evidence(result,configuration,data)['status']=='verified'
    assert result['inner_oof_rows'] < len(y)
    for fold in result['inner_membership']:
        assert max(fold['train'])+2 < min(fold['validation'])
