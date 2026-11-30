import json
import numpy as np
import pandas as pd
import pytest
from paretosignal.comparison import run_one,run_suite,_data,summarize
from paretosignal.advanced_benchmarks import generate_advanced

def test_deadline_has_no_score(tmp_path):
    data=generate_advanced(tmp_path/'data',n=90)
    row=run_one(data[0],tmp_path/'data',tmp_path/'run','sklearn_only',42,.05)
    assert row['status']=='TIMEOUT'
    assert 'test_error' not in row
    assert row['actual_total_wall_s']<2
    assert (tmp_path/'run'/data[0]['name']/'sklearn_only'/'seed_42'/'result.json').exists()

def test_manifest_leakage_rejected(tmp_path):
    data=generate_advanced(tmp_path,n=90)
    for bad in ('target','ground_truth_target','trajectory_id'):
        item=dict(data[0],features=['x',bad])
        with pytest.raises(ValueError,match='cannot be a feature'):_data(item,tmp_path)

def test_resume_and_changed_config(tmp_path):
    generate_advanced(tmp_path/'data',n=90)
    kwargs=dict(dataset_names=['lorenz_dx'],arms=['sklearn_only'],seeds=[12],budget=15,save_full=False)
    first=run_suite(tmp_path/'data',tmp_path/'out',**kwargs)
    second=run_suite(tmp_path/'data',tmp_path/'out',**kwargs)
    assert first.actual_total_wall_s.tolist()==second.actual_total_wall_s.tolist()
    kwargs['budget']=16
    with pytest.raises(ValueError,match='changed'):run_suite(tmp_path/'data',tmp_path/'out',**kwargs)

def test_partial_arms_excluded_from_summary():
    df=pd.DataFrame([dict(dataset='a',arm='paretosignal_full',seed=1,status='COMPLETED_WITH_SKIPS',test_error=0.)])
    assert summarize(df)[0].empty

@pytest.mark.slow
@pytest.mark.requires_flaml
def test_real_flaml(tmp_path):
    from paretosignal.workbench import Workbench,WorkbenchSettings
    from joblib import load
    rng=np.random.default_rng(8);X=rng.normal(size=(100,2));y=X[:,0]**2+X[:,1]
    e=Workbench(WorkbenchSettings(backend_names=('flaml',),strict_backends=True,flaml_seconds=2)).fit(X,y)
    e.save(tmp_path)
    np.testing.assert_allclose(load(tmp_path/'selected_model.joblib').predict(X[:5]),e.selected_.estimator.predict(X[:5]))

@pytest.mark.slow
@pytest.mark.requires_pysr
@pytest.mark.parametrize('policy',['external','native'])
def test_real_pysr(tmp_path,policy):
    from paretosignal.workbench import Workbench,WorkbenchSettings
    from joblib import load
    rng=np.random.default_rng(8);X=rng.normal(size=(100,2));y=X[:,0]**2+X[:,1]
    e=Workbench(WorkbenchSettings(backend_names=('pysr',),strict_backends=True,pysr_iterations=3,
        pysr_timeout_seconds=3,pysr_selection=policy)).fit(X,y)
    e.save(tmp_path)
    np.testing.assert_allclose(load(tmp_path/'selected_model.joblib').predict(X[:5]),e.selected_.estimator.predict(X[:5]))
    if policy=='native':assert len(e.candidates)==1

def test_test_predictions_once():
    from paretosignal.engine import SearchEngine,Settings
    class CountModel:
        calls=0
        def predict(self,X):self.calls+=1;return np.zeros(len(X))
    from paretosignal.engine import Candidate
    model=CountModel()
    class Engine(SearchEngine):
        def _sklearn(self,*args):
            self.candidates=[Candidate('count','sklearn','raw',model,0,0,1,1,1,0)]
    e=Engine(Settings(backend_names=('sklearn',))).fit(np.ones((50,1)),np.zeros(50))
    assert model.calls==1

def test_cleanup_kills_descendants(tmp_path):
    import os,subprocess,sys,time
    if os.name!='posix':pytest.skip('POSIX process group integration test')
    import psutil
    from paretosignal.runner import cleanup_process_tree
    pidfile=tmp_path/'child.pid'
    code="import subprocess,sys,time; from pathlib import Path; p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']);Path(sys.argv[1]).write_text(str(p.pid));time.sleep(60)"
    proc=subprocess.Popen([sys.executable,'-c',code,str(pidfile)],start_new_session=True)
    try:
        deadline=time.monotonic()+3
        while not pidfile.exists() and time.monotonic()<deadline:time.sleep(.02)
        assert pidfile.exists()
        child=psutil.Process(int(pidfile.read_text()))
        cleanup_process_tree(proc)
        deadline=time.monotonic()+2
        while child.is_running() and child.status()!=psutil.STATUS_ZOMBIE and time.monotonic()<deadline:time.sleep(.02)
        assert not child.is_running() or child.status()==psutil.STATUS_ZOMBIE
    finally:cleanup_process_tree(proc)
