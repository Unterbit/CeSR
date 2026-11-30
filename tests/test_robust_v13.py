"""Boundary tests for honest nested procedure evaluation, not benchmark scores."""
import io
import joblib
import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from paretosignal.robust_search import fit_search, _fit_state, _evidence, POLICIES


def small_classification():
    rng=np.random.default_rng(312)
    X=rng.normal(size=(60,5));y=np.where(X[:,0]+0.3*X[:,1]>0,'positive','negative')
    return X,y


def cheap_models():
    return [('raw_logistic',make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000))),
            ('raw_logistic_c10',make_pipeline(StandardScaler(),LogisticRegression(C=10,max_iter=1000))),
            ('dummy',DummyClassifier(strategy='most_frequent'))]


def assert_nested_isolation(report, groups=None):
    for fold,state in zip(report['split_manifest'],report['outer_policy_states']):
        train=set(fold['train']);held=set(fold['validation'])
        assert train.isdisjoint(held)
        assert set(state['training_global_rows'])<=train
        for inner in fold['inner']:
            assert set(inner['train'])<=train
            assert set(inner['validation'])<=train
            assert set(inner['train']).isdisjoint(inner['validation'])
            assert held.isdisjoint(inner['train']) and held.isdisjoint(inner['validation'])
            if groups is not None:
                assert set(groups[inner['train']]).isdisjoint(groups[inner['validation']])
        if groups is not None: assert set(groups[fold['train']]).isdisjoint(groups[fold['validation']])


def test_nested_policy_labels_are_confined_to_outer_training_and_pickle_roundtrip():
    X,y=small_classification()
    model,report,rows=fit_search(X,y,models=cheap_models(),task='classification',metric='accuracy',
        folds=3,inner_folds=3,repeats=1)
    assert_nested_isolation(report)
    assert set(rows.loc[rows.level=='procedure_outer','candidate'])==set(POLICIES)
    for name,part in rows.groupby('candidate'):
        assert sorted(part.row)==list(range(len(y)))
    assert report['candidate_fit_calls']>=len(cheap_models())*3*4
    before=model.predict(X)
    file=io.BytesIO();joblib.dump(model,file);file.seek(0)
    assert np.array_equal(before,joblib.load(file).predict(X))
    if hasattr(model,'predict_proba'):
        p=model.predict_proba(X);assert np.allclose(p.sum(axis=1),1)


def test_nested_groups_are_disjoint_at_both_levels():
    rng=np.random.default_rng(95)
    groups=np.repeat(np.arange(15),4);X=rng.normal(size=(60,3));y=np.tile([0,1,0,1],15)
    _,report,_=fit_search(X,y,models=cheap_models(),task='classification',metric='accuracy',
        groups=groups,folds=3,inner_folds=3)
    assert_nested_isolation(report,groups)


def test_nested_chronology_preserves_gap_at_both_levels():
    rng=np.random.default_rng(5);X=rng.normal(size=(80,3));y=2*X[:,0]+rng.normal(size=80)*0.1
    _,report,_=fit_search(X,y,models=[('ridge',Ridge()),('dummy',DummyRegressor())],
        task='regression',metric='rmse',folds=3,inner_folds=2,split='chronological',gap=2)
    assert_nested_isolation(report)
    for f in report['split_manifest']:
        assert max(f['train'])+2<min(f['validation'])
        for inner in f['inner']: assert max(inner['train'])+2<min(inner['validation'])


def test_family_variants_do_not_receive_duplicate_ensemble_votes():
    y=np.arange(20,dtype=float)
    pred={'a1':y+0.1,'a2':y+0.2,'b':y-0.1,'dummy':np.full(20,y.mean())}
    state=_fit_state(y,pred,{},list(pred),None,'regression','rmse',
        {'a1':'same','a2':'same','b':'other','dummy':'baseline'})
    assert set(state['members'])=={'a1','b'}
    assert np.isclose(state['prior'].sum(),1) and np.isclose(state['learned'].sum(),1)
    assert (state['learned']>=0).all()
    assert abs(state['learned'][0]-0.5)<0.02


class FailsClassifier(ClassifierMixin,BaseEstimator):
    def fit(self,X,y):raise ValueError('deliberate candidate failure')


def test_failed_candidate_cannot_contribute_partial_scores_or_final_weight():
    X,y=small_classification()
    _,report,rows=fit_search(X,y,models=cheap_models()+[('bad',FailsClassifier())],
        task='classification',metric='accuracy',folds=3,inner_folds=2)
    assert 'bad' not in set(rows.candidate)
    assert 'bad' not in report['final_members']
    assert len(report['failed_candidates'])==1
    assert report['candidate_count_completed']==3


class ReverseMargins:
    classes_=np.array(['positive','negative'])
    def decision_function(self,X):return np.asarray(X)[:,0]


def test_binary_margin_evidence_respects_estimator_class_order():
    a,kind=_evidence(ReverseMargins(),np.array([[2],[3]]),np.array(['negative','positive']))
    assert np.array_equal(a,np.array([[2,-2],[3,-3]]))
    assert kind=='decision_margin'


def test_reserved_policy_names_are_rejected():
    X,y=small_classification()
    with pytest.raises(ValueError,match='unique'):
        fit_search(X,y,models=[('family_weighted',DummyClassifier())],task='classification')


def test_nested_cli_freezes_metadata_and_evaluates_without_rewriting_model(tmp_path,monkeypatch):
    import json,hashlib,pandas as pd
    from paretosignal import robust_search,blind_cli
    monkeypatch.setattr(robust_search,'candidates',lambda *args,**kwargs:cheap_models())
    X,y=small_classification()
    train=tmp_path/'train.csv';test=tmp_path/'test.csv'
    names=[f'x{i}' for i in range(X.shape[1])]
    pd.DataFrame(X[:40],columns=names).assign(label=y[:40]).to_csv(train,index=False)
    pd.DataFrame(X[40:],columns=names).assign(label=y[40:]).to_csv(test,index=False)
    destination=tmp_path/'frozen'
    assert blind_cli.main(['train','--data',str(train),'--target','label','--kind','tabular',
        '--task','classification','--metric','accuracy','--folds','3','--inner-folds','2',
        '--out',str(destination)])==0
    report=json.loads((destination/'search.json').read_text())
    assert report['engine']=='nested_family' and report['selected_policy'] in POLICIES
    model=destination/'model.joblib';before=hashlib.sha256(model.read_bytes()).hexdigest()
    assert blind_cli.main(['evaluate','--model',str(model),'--data',str(test),'--target','label',
        '--out',str(tmp_path/'evaluated')])==0
    assert hashlib.sha256(model.read_bytes()).hexdigest()==before
