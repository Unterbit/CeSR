"""Bounded optional-dependency smoke checks; reports exact captured failures."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--seconds',type=int,default=300);p.add_argument('--out',default='validation/dependency_checks.json');args=p.parse_args()
    checks={
      'flaml':"from flaml import AutoML; import numpy as np; x=np.arange(80.).reshape(-1,1); m=AutoML(); m.fit(X_train=x,y_train=x[:,0]**2,task='regression',time_budget=2,n_jobs=1,estimator_list=['rf'],verbose=0,mlflow_logging=False); print(m.predict(x[:2]))",
      'pysr':"from pysr import PySRRegressor; import numpy as np; x=np.arange(40.).reshape(-1,1)/40; m=PySRRegressor(niterations=2,timeout_in_seconds=3,parallelism='serial',deterministic=True,random_state=42,progress=False,verbosity=0); m.fit(x,x[:,0]**2); print(m.sympy())",
      'streamlit':'import streamlit; print(streamlit.__version__)',
      'wavelet':'import pywt; print(pywt.wavedec([1.,2.,3.,4.],"db1"))',
      'dtw':"from tslearn.neighbors import KNeighborsTimeSeriesClassifier; import numpy as np; x=np.arange(24.).reshape(6,4); m=KNeighborsTimeSeriesClassifier(n_neighbors=1,metric='dtw');m.fit(x,[0,0,0,1,1,1]);print(m.predict(x[:1]))"}
    results={};env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',JULIA_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from paretosignal.runner import cleanup_process_tree
    for name,code in checks.items():
        start=time.perf_counter();proc=subprocess.Popen([sys.executable,'-u','-c',code],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env,start_new_session=(os.name=='posix'))
        try:
            output,_=proc.communicate(timeout=args.seconds);status='PASSED' if proc.returncode==0 else 'FAILED'
        except subprocess.TimeoutExpired:
            cleanup_process_tree(proc);output,_=proc.communicate();status='TIMEOUT'
        finally:cleanup_process_tree(proc)
        results[name]=dict(status=status,wall_seconds=time.perf_counter()-start,output=output.decode(errors='replace'))
        print(name,status,flush=True)
        target=Path(args.out);target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(results,indent=2))
    if any(v['status']!='PASSED' for v in results.values()):raise SystemExit(1)
if __name__=='__main__':main()
