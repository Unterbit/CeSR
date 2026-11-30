"""Optional importers for *published* benchmark libraries.

Dependencies are opt-in because published datasets may require network downloads.
Feynman via SymbolicRegressionToolkit provides real published equation definitions;
dysts provides model-simulated chaotic trajectories; PMLB provides published
benchmark rows but DOES NOT necessarily provide a known exact governing equation.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd

def import_feynman(name='I.16.6',n=600,seed=42,noise=.02):
    try:from SRToolkit.dataset import Feynman
    except ImportError as exc:raise RuntimeError('Run: pip install symbolic-regression-toolkit') from exc
    benchmark=Feynman()
    if hasattr(benchmark,'create_dataset'):
        sampled=benchmark.create_dataset(name,n_samples=n,seed=seed)
        X,y=sampled.X,sampled.y
    else:
        X,y=benchmark.resample(name,n=n,seed=seed)
    X=np.asarray(X,dtype=float);y=np.asarray(y,dtype=float).ravel()
    if X.ndim!=2 or y.shape!=(len(X),):raise RuntimeError('Feynman resample returned invalid shapes')
    rng=np.random.default_rng(seed+1009)
    df=pd.DataFrame(X,columns=[f'x{i}' for i in range(X.shape[1])])
    df['target']=y+rng.normal(0,max(np.std(y),1e-12)*noise,len(y))
    df['ground_truth_target']=y
    metadata=benchmark.datasets.get(name,{})
    return df,dict(task='regression',features=[f'x{i}' for i in range(X.shape[1])],
       truth='ground_truth_target',groups=None,views=['raw'],recommended_split='random',
       kind='published Feynman-equation benchmark resampled via SRToolkit',
       equation=str(metadata.get('expression',metadata.get('original_equation','See Feynman metadata for equation'))),
       source='https://pmc.ncbi.nlm.nih.gov/articles/PMC7159912/',
       notes='Paper-derived equation with new sampled X and optional target noise.')

def import_dysts(name='Lorenz',n=1200,seed=42,noise=.02,component=0):
    try:import dysts.flows as flows
    except ImportError as exc:raise RuntimeError('Run: pip install dysts') from exc
    cls=getattr(flows,name,None)
    if cls is None:raise ValueError(f'No dysts.flows class named {name}')
    # Many dysts flows are deterministic given fixed initial conditions; phase
    # trajectories are NOT repeated independent subject recordings.
    model=cls()
    solution=np.asarray(model.make_trajectory(n+1),dtype=float)
    if solution.ndim!=2 or solution.shape[0]<n+1 or component>=solution.shape[1]:
        raise RuntimeError('Unexpected dysts trajectory dimensionality')
    solution=solution[:n+1]
    if not np.isfinite(solution).all():raise ValueError('Nonfinite dysts trajectory')
    rng=np.random.default_rng(seed)
    x=solution[:-1];y=solution[1:,component]
    cols=[f'state_{j}' for j in range(x.shape[1])]
    df=pd.DataFrame(x,columns=cols)
    df['target']=y+rng.normal(0,max(np.std(y),1e-12)*noise,len(y))
    df['ground_truth_target']=y
    return df,dict(task='regression',features=cols,truth='ground_truth_target',
          groups=None,views=['raw'],recommended_split='chronological',
          kind='published dysts system simulated locally',equation=None,
          source='https://github.com/GilpinLab/dysts',
          notes='ONE-STEP prediction, not continuous-time derivative discovery. Ground truth is the exact simulator transition.')

def import_pmlb(name='feynman_II_3_24',task='regression',max_rows=20000,seed=42):
    try:from pmlb import fetch_data
    except ImportError as exc:raise RuntimeError('Run: pip install pmlb') from exc
    data=fetch_data(name)
    if 'target' not in data:raise ValueError('No target column in PMLB frame')
    if len(data)>max_rows:data=data.sample(max_rows,random_state=seed)
    feats=[c for c in data.columns if c!='target']
    if not all(pd.api.types.is_numeric_dtype(data[c]) for c in feats):
        raise ValueError('PMLB importer currently supports numeric feature columns only')
    # Target is observed dataset label, not necessarily exact noiseless function.
    return data.reset_index(drop=True),dict(task=task,features=feats,truth=None,groups=None,
         views=['raw'],recommended_split='random',kind='published dataset (PMLB)',
         equation=None,source='https://epistasislab.github.io/pmlb/',
         notes='Ground-truth generating formula NOT automatically supplied; consult PMLB metadata.')

def import_dysts_precomputed(name='Lorenz',n=1200,seed=42,noise=.02,component=0,data_path=None):
    import dysts.flows as flows
    model=getattr(flows,name)()
    if data_path is None:raise ValueError('Supply --trajectory-file from the official dysts_data repository')
    solution=np.asarray(model.load_trajectory(str(data_path),name),dtype=float)
    if solution.ndim!=2 or len(solution)<n+1:
        raise ValueError('Precomputed trajectory shorter than requested or unexpected dimensions')
    solution=solution[:n+1]
    if not 0<=component<solution.shape[1]:raise ValueError('Invalid state component')
    cols=[f'state_{j}' for j in range(solution.shape[1])]
    df=pd.DataFrame(solution[:-1],columns=cols);y=solution[1:,component]
    df['target']=y+np.random.default_rng(seed).normal(0,max(np.std(y),1e-12)*noise,len(y))
    df['ground_truth_target']=y
    return df,dict(task='regression',features=cols,truth='ground_truth_target',groups=None,
        views=['raw'],recommended_split='chronological',embargo_rows=10,
        kind='precomputed dysts simulator trajectory',equation=None,
        source='https://github.com/GilpinLab/dysts_data',
        notes='One-step forecasting; stored simulator output is not an analytic governing equation. Requires dysts_data.')

def main(argv=None):
    p=argparse.ArgumentParser(description='Import published symbolic/chaotic benchmarks')
    p.add_argument('--source',choices=['feynman','dysts','dysts_precomputed','pmlb'],required=True)
    p.add_argument('--name',required=True)
    p.add_argument('--out',default='published_benchmarks')
    p.add_argument('--n',type=int,default=600)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--noise',type=float,default=.02)
    p.add_argument('--trajectory-file',help='Official dysts_data JSON.GZ file for precomputed trajectories')
    p.add_argument('--component',type=int,default=0)
    p.add_argument('--task',choices=['regression','classification'],default='regression')
    args=p.parse_args(argv)
    if args.source=='feynman':data,desc=import_feynman(args.name,args.n,args.seed,args.noise)
    elif args.source=='dysts_precomputed':data,desc=import_dysts_precomputed(args.name,args.n,args.seed,args.noise,args.component,args.trajectory_file)
    elif args.source=='dysts':data,desc=import_dysts(args.name,args.n,args.seed,args.noise,args.component)
    else:data,desc=import_pmlb(args.name,args.task,args.n,args.seed)
    dest=Path(args.out);dest.mkdir(parents=True,exist_ok=True)
    safe=''.join(c if c.isalnum() or c in '-_' else '_' for c in args.name)
    name=f'{args.source}_{safe}'
    filename=f'{name}.csv'
    data.to_csv(dest/filename,index=False)
    entry=dict(name=name,file=filename,target='target',n_rows=len(data),seed=args.seed,**desc)
    manifest_path=dest/'advanced_manifest.json'
    old=json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    old=[d for d in old if d.get('name')!=name]
    old.append(entry)
    manifest_path.write_text(json.dumps(old,indent=2),encoding='utf-8')
    print('Imported:',name,'rows=',len(data),'path=',(dest/filename).resolve())
    print('Source:',desc['source'])
if __name__=='__main__':main()
