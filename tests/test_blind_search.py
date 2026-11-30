import json
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator,ClassifierMixin
from sklearn.dummy import DummyClassifier
from paretosignal.blind_search import fit_search,_splits,read_data
from paretosignal.blind_cli import main

class AlwaysBroken(ClassifierMixin,BaseEstimator):
    def fit(self,X,y):raise RuntimeError('intentional')
    def predict(self,X):raise AssertionError

def test_cv_complete_failure_and_refit():
    X=np.arange(120,dtype=float).reshape(30,4);y=np.tile([0,1],15)
    model,report,rows=fit_search(X,y,kind='tabular',folds=3,repeats=2,models=[('bad',AlwaysBroken()),('dummy',DummyClassifier(strategy='most_frequent'))])
    assert report['selected']=='dummy' and report['failed_candidates'][0]['candidate']=='bad'
    assert len(rows)==60 and report['ranking'][0]['folds_completed']==6
    assert len(model.predict(X))==30

def test_group_folds_are_disjoint_and_rare_classes_rejected():
    X=np.zeros((24,2));y=np.tile([0,0,1,1],6);g=np.repeat(np.arange(12),2)
    folds,_=_splits(X,y,g,3,2,42)
    assert all(not(set(g[tr])&set(g[va])) for _,_,tr,va in folds)
    with pytest.raises(ValueError,match='at least two'):_splits(X,np.array([0]*23+[1]),None,3,1,42)

def test_csv_leakage_guard_and_schema(tmp_path):
    file=tmp_path/'x.csv';pd.DataFrame({'patient_id':[1,1,2,2],'signal':[1,2,3,4],'target':[0,0,1,1]}).to_csv(file,index=False)
    with pytest.raises(ValueError,match='identifier'):read_data(file,'target')
    X,y,g,names=read_data(file,'target','patient_id');assert names==['signal'] and len(g)==4
    with pytest.raises(ValueError):read_data(file,'target','patient_id',['target'])

def test_train_evaluate_refuses_identical_file(tmp_path):
    f=tmp_path/'train.csv';pd.DataFrame({'x':list(range(30)),'label':np.tile([0,1],15)}).to_csv(f,index=False)
    assert main(['train','--engine','v12','--data',str(f),'--target','label','--kind','tabular','--folds','2','--repeats','1','--out',str(tmp_path/'trained')])==0
    with pytest.raises(ValueError,match='identical'):main(['evaluate','--model',str(tmp_path/'trained/model.joblib'),'--data',str(f),'--target','label','--out',str(tmp_path/'evaluation')])

def test_evaluation_warns_when_a_class_is_never_predicted():
    from paretosignal.blind_search import evaluate
    X=np.array([[0.],[1.],[2.],[3.]])
    model=DummyClassifier(strategy='constant',constant=0).fit(X,[0,0,1,1])
    report,_=evaluate(model,X,np.array([0,0,1,1]))
    assert report['balanced_accuracy']==.5
    assert report['warnings']==['No predictions for observed class 1']
