import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from joblib import load
from paretosignal.optimization import training_cv_splits
from paretosignal.workbench import Workbench, WorkbenchSettings
from paretosignal.recordings import prepare_manifest, load_recording
from paretosignal.features import FeatureView
from paretosignal.goal_cli import parse_goal, main as goal_main


def test_group_and_time_cross_validation_never_leaks():
    g=np.repeat(np.arange(18),4);X=np.zeros((len(g),2));y=np.repeat(np.arange(18)%2,4)
    for train,val in training_cv_splits(X,y,'classification',7,groups=g,folds=3):
        assert set(g[train]).isdisjoint(g[val])
        assert set(y[train])==set(y[val])=={0,1}
    for train,val in training_cv_splits(X,y,'regression',7,groups=g,chronological=True,folds=3):
        assert set(g[train]).isdisjoint(g[val]) and max(train)<min(val)
    for train,val in training_cv_splits(X,y,'regression',7,chronological=True,embargo_rows=3,folds=3):
        assert min(val)-max(train)>3


def test_goal_constraints_and_positive_label_required(tmp_path):
    parsed=parse_goal('classifier with 95% sensitivity and 90% specificity')
    assert parsed['min_sensitivity']==.95 and parsed['min_specificity']==.9
    with pytest.raises(ValueError,match='positive-label'):
        goal_main(['--goal','classifier with 95% sensitivity','--data','missing.csv','--target','y',
                   '--features','x','--input-kind','tabular','--out',str(tmp_path)])


def test_sensitivity_objective_report_and_model(tmp_path):
    rng=np.random.default_rng(4); groups=np.repeat(np.arange(30),4); y=np.repeat(np.arange(30)%2,4)
    X=np.column_stack([y+rng.normal(0,.1,len(y)),rng.normal(size=len(y))])
    s=WorkbenchSettings(task='classification',backend_names=('adaptive','sklearn'),views=('raw',),
        classification_metric='sensitivity',positive_label='1',min_sensitivity=.8,min_specificity=.8,
        adaptive_trials=4,adaptive_seconds=40,adaptive_top_k=2,inner_folds=3,profile_repeats=3)
    e=Workbench(s).fit(X,y,groups=groups,feature_columns=['signal','noise'])
    assert e.summary()['metric'].startswith('1 - sensitivity')
    assert e.test_metrics_['sensitivity']>=.8 and e.test_metrics_['specificity']>=.8
    assert all(r.get('fold_count')==3 for r in e.adaptive_trials_ if r['state']=='COMPLETE')
    assert 'multiple rows per group' in e.test_intervals_['status']
    ids=e.split_indices_;assert set(groups[ids['train']]).isdisjoint(groups[ids['test']])
    e.save(tmp_path); assert np.array_equal(load(tmp_path/'selected_model.joblib').predict(X[ids['test']]),e.test_predictions_)
    assert json.loads((tmp_path/'summary.json').read_text())['test_requirement_results']['sensitivity']['point_estimate_passed']


def test_recording_windows_preserve_patient_group_and_validate_fs(tmp_path):
    t=np.arange(400)/100
    for i in range(6):pd.DataFrame({'time':t,'II':np.sin(2*np.pi*(1+i%2)*t)}).to_csv(tmp_path/f'r{i}.csv',index=False)
    manifest=pd.DataFrame({'file':[f'r{i}.csv' for i in range(6)],'group':[f'p{i//2}' for i in range(6)],'target':[i%2 for i in range(6)]})
    manifest.to_csv(tmp_path/'manifest.csv',index=False)
    path,meta=prepare_manifest(tmp_path/'manifest.csv',tmp_path/'out',channel='II',fs=100,time_column='time',window_seconds=1,overlap=.5)
    result=pd.read_csv(path);assert len(result)==42 and meta['n_groups']==3
    assert result.groupby('group').size().eq(14).all()
    assert len([c for c in result if c.startswith('s_')])==100
    with pytest.raises(ValueError,match='uniformly spaced'):
        prepare_manifest(tmp_path/'manifest.csv',tmp_path/'bad',channel='II',fs=50,time_column='time')


def test_real_wfdb_sample_and_welch_features():
    pytest.importorskip('wfdb')
    path=Path('extras/biosignal_analyzer/ptbxl_sample.hea')
    x,fs,units=load_recording(path,channel='II')
    assert len(x)==1000 and fs==100 and units=='mV'
    f=FeatureView('welch').fit(x[:200].reshape(1,-1)).transform(x[:200].reshape(1,-1))
    assert f.shape==(1,7) and np.isfinite(f).all()


def test_threshold_search_respects_requirements_and_is_portable(tmp_path):
    from paretosignal.threshold import choose_threshold,ThresholdClassifier
    from sklearn.linear_model import LogisticRegression
    labels=np.array([0,0,0,1,1,1]);scores=np.array([.1,.3,.45,.4,.6,.8])
    score=lambda y,p:(float(1-np.mean(y==p)),0.)
    info=choose_threshold(labels,scores,1,'probability',score,{'sensitivity':1.,'specificity':2/3})
    assert info['oof_metrics']['sensitivity']==1 and info['oof_metrics']['specificity']>=2/3
    rng=np.random.default_rng(72);X=rng.normal(size=(150,2));y=(X[:,0]+.3*X[:,1]>0).astype(int)
    e=Workbench(WorkbenchSettings(task='classification',backend_names=('adaptive',),views=('raw',),
        classification_metric='sensitivity',positive_label='1',min_sensitivity=.8,min_specificity=.8,
        adaptive_trials=2,adaptive_seconds=25,profile_repeats=3,inner_folds=3,strict_backends=True)).fit(X,y)
    assert all(r['threshold'] for r in e.adaptive_trials_ if r['state']=='COMPLETE')
    e.save(tmp_path);m=load(tmp_path/'selected_model.joblib')
    assert np.array_equal(m.predict(e.X_test_),e.test_predictions_)


def test_goal_infers_numeric_features_and_detects_exact_label_copy(tmp_path):
    rng=np.random.default_rng(31);X=rng.normal(size=(100,2));y=(X[:,0]>0).astype(int)
    source=tmp_path/'data.csv';pd.DataFrame({'patient_id':np.arange(100),'x':X[:,0],'z':X[:,1],'target':y}).to_csv(source,index=False)
    out=tmp_path/'run'
    assert goal_main(['--goal','90% accurate classifier','--data',str(source),'--target','target','--input-kind','tabular',
                      '--backends','sklearn','--out',str(out)])==0
    plan=json.loads((out/'interpreted_goal.json').read_text())
    assert plan['schema']['features']=='x,z'
    assert json.loads((out/'seed_42'/'summary.json').read_text())['metric'].startswith('1 - accuracy')
    d=pd.read_csv(source);d['copy']=d.target;d.to_csv(source,index=False)
    with pytest.raises(ValueError,match='duplicates target'):
        goal_main(['--goal','90% accurate classifier','--data',str(source),'--target','target','--input-kind','tabular','--out',str(out)])


def test_new_run_does_not_overwrite_prior_output(tmp_path):
    from paretosignal.output_paths import fresh_run_directory
    old=tmp_path/'results';old.mkdir();(old/'summary.json').write_text('old')
    next_path=fresh_run_directory(old)
    assert next_path==tmp_path/'results_2' and (old/'summary.json').read_text()=='old'
