"""Post-selection first-call vs warmed latency; no hardware cache flush claimed."""
from pathlib import Path
import argparse,json,os,subprocess,sys,time

def child(folder):
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    import numpy as np,pandas as pd
    from joblib import load
    model=load(folder/'selected_model.joblib') # Only locally generated trusted models.
    cols=json.loads((folder/'feature_columns.json').read_text())
    row=pd.read_csv(folder/'verification_inputs.csv')[cols].to_numpy(dtype=float)[:1]
    start=time.perf_counter_ns();model.predict(row);first=(time.perf_counter_ns()-start)/1e6
    values=[]
    for _ in range(101):
        start=time.perf_counter_ns();model.predict(row);values.append((time.perf_counter_ns()-start)/1e6)
    print(json.dumps(dict(first_call_ms=first,warm_p50_ms=float(np.median(values)),warm_p95_ms=float(np.percentile(values,95)),warm_std_ms=float(np.std(values,ddof=1)))))

def main():
    p=argparse.ArgumentParser();p.add_argument('--child');p.add_argument('--runs',default='comparison_reports/matched_60s');p.add_argument('--out',default='validation/first_call_warm_latency.csv');a=p.parse_args()
    if a.child:return child(Path(a.child))
    import pandas as pd
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',JULIA_NUM_THREADS='1')
    env['PYTHONPATH']=str(Path(__file__).resolve().parents[1])+os.pathsep+env.get('PYTHONPATH','')
    rows=[]
    for record in Path(a.runs).glob('*/*/seed_*/result.json'):
        result=json.loads(record.read_text())
        if result['status']!='COMPLETED':continue
        for repeat in range(3):
            completed=subprocess.run([sys.executable,__file__,'--child',str(record.parent.resolve())],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=30,check=True)
            row=json.loads(completed.stdout);row.update(dataset=result['dataset'],arm=result['arm'],seed=result['seed'],profile_repeat=repeat)
            rows.append(row)
    pd.DataFrame(rows).to_csv(a.out,index=False)
    print('Measured',len(rows),'fresh-process profiles; outside the search budget, no reselection.')
if __name__=='__main__':main()
