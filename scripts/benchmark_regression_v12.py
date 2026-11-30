"""Frozen official-split time-series regression benchmark for CeSR v0.12.

Register before training. Open the test gate only after the implementation and
all training-only model choices have been frozen. The test oracle is audit-only.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[_name]='1'
import argparse
import concurrent.futures
import contextlib
import json
from pathlib import Path
import sys
import time
import traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from threadpoolctl import threadpool_limits
from benchmark_v12 import clean,dump,sha,utc,read_ts
from paretosignal.blind_search import candidates,fit_search,row_fingerprints
DATASETS=['FloodModeling1','FloodModeling2','Covid3Month']
SEEDS=[42,137,271]
DATA=ROOT/'benchmark_data'/'v12_regression'
OUT=ROOT/'reports'/'v12_regression'
SOURCES=['paretosignal/blind_search.py','paretosignal/blind_models.py','paretosignal/features.py']


def read(path):
    X,y=read_ts(path)
    return X,y.astype(float)


def score(y,p):
    e=np.asarray(p)-np.asarray(y)
    return {'rmse':float(np.sqrt(mean_squared_error(y,p))),'mae':float(mean_absolute_error(y,p)),
        'r2':float(r2_score(y,p)),'mean_signed_error':float(e.mean()),
        'median_absolute_error':float(np.median(np.abs(e))),'p90_absolute_error':float(np.quantile(np.abs(e),.9)),
        'max_absolute_error':float(np.max(np.abs(e))),'n':len(y)}


def check(out):
    p=json.loads((Path(out)/'protocol.json').read_text())
    for f,h in p['code_sha256'].items():
        if sha(ROOT/f)!=h:raise ValueError(f'Implementation changed after regression registration: {f}')
    return p


def register(a):
    dest=Path(a.out)/'protocol.json'
    if dest.exists():raise FileExistsError('Do not overwrite a predeclared protocol')
    records=[]
    for n in DATASETS:
        d=Path(a.data)/n;X,y=read(d/f'{n}_TRAIN.ts')
        source=json.loads((d/'source.json').read_text()) if (d/'source.json').exists() else {}
        records.append({'dataset':n,'role':'fresh_public_regression_benchmark','train_rows':len(y),'features':X.shape[1],
            'train_target_min':float(y.min()),'train_target_max':float(y.max()),
            'train_sha256':sha(d/f'{n}_TRAIN.ts'),'test_sha256':sha(d/f'{n}_TEST.ts'),'source':source})
    p={'registered_utc':utc(),'datasets':records,'seeds':SEEDS,'primary_seed':42,'seed_policy':'Seed42 primary; seeds137/271 are stability checks, never choose the best test seed.','folds':5,'repeats':2,'task':'regression','kind':'signal_window','metric':'rmse',
        'primary_policy':'Lowest mean repeat-pooled OOF RMSE, then fold-score SD and stable candidate name; all data-dependent transforms fitted inside training folds.',
        'test_policy':'Official fixed TRAIN/TEST. Full-training refits precede test loading. Test-best candidate reported only as an optimistic diagnostic, never deployed.',
        'reference_policy':'Compare exact official-split published RMSE and same-training-data refits of fixed raw Ridge(alpha=1), MiniROCKET and mean predictors.',
        'bootstrap_replicates':5000,'bootstrap_seed':1701,'code_sha256':{f:sha(ROOT/f) for f in SOURCES},
        'candidate_inventory':[{'name':n,'estimator':repr(e)} for n,e in candidates('signal_window',42,True,task='regression')],
        'scope':'Fresh locally, public globally; no guarantee of strongest possible model. Official row partitions do not establish temporal or geographic independence.'}
    dump(dest,p);print(json.dumps({'registered':str(dest),'sha256':sha(dest),'datasets':DATASETS,'seeds':SEEDS}),flush=True)


def train_one(job):
    out,data,n,seed=job;d=Path(out)/n/f'seed_{seed}';d.mkdir(parents=True,exist_ok=True)
    if (d/'train_complete.json').exists():return {'dataset':n,'seed':seed,'status':'already_trained'}
    with (d/'train.log').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log),threadpool_limits(limits=1):
        try:
            p=check(out);registered=next(r for r in p['datasets'] if r['dataset']==n)
            if sha(Path(data)/n/f'{n}_TRAIN.ts')!=registered['train_sha256']:raise ValueError('Training data differ from registered protocol')
            X,y=read(Path(data)/n/f'{n}_TRAIN.ts');start=time.perf_counter()
            estimator,report,rows=fit_search(X,y,task='regression',kind='signal_window',metric='rmse',folds=5,repeats=2,seed=seed)
            report['benchmark_train_wall_seconds']=time.perf_counter()-start
            report['benchmark_protocol_sha256']=sha(Path(out)/'protocol.json')
            report['benchmark_trained_utc']=utc()
            dump(d/'search.json',report);rows.to_csv(d/'cv_predictions.csv.gz',index=False,compression='gzip')
            joblib.dump({'estimator':estimator,'selected':report['selected'],'source_sha256':p['code_sha256'],'train_sha256':sha(Path(data)/n/f'{n}_TRAIN.ts'),'feature_names':[f'sample_{i}' for i in range(X.shape[1])],'training_groups':None,'training_row_sha256':row_fingerprints(X),'train_rows':int(len(y)),'task':'regression','metric':'rmse','split':'kfold','version':'0.12.0'},d/'model.joblib',compress=3)
            done={'dataset':n,'seed':seed,'selected':report['selected'],'train_wall_seconds':report['benchmark_train_wall_seconds'],
                'candidate_successes':len(report['ranking']),'candidate_failures':report['failed_candidates'],'completed_utc':utc()}
            dump(d/'train_complete.json',done);return done
        except Exception as exc:
            err={'dataset':n,'seed':seed,'error':f'{type(exc).__name__}: {exc}','traceback':traceback.format_exc()};dump(d/'train_failure.json',err);return err


def claimed_train_one(job):
    out,data,n,seed=job
    dest=Path(out)/n/f'seed_{seed}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'train_complete.json').exists():return {'dataset':n,'seed':seed,'status':'already_trained'}
    lock=dest/'.train.lock'
    try:
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:
        return {'dataset':n,'seed':seed,'status':'claimed_by_another_worker'}
    try:
        with os.fdopen(fd,'w') as f:json.dump({'dataset':n,'seed':seed,'started_utc':utc()},f)
        return train_one(job)
    finally:
        lock.unlink(missing_ok=True)


def paired_rmse(y,a,b,replicates=5000):
    sa=(np.asarray(a)-y)**2;sb=(np.asarray(b)-y)**2;rng=np.random.default_rng(1701);values=[]
    for i in range(0,replicates,250):
        ix=rng.integers(0,len(y),size=(min(250,replicates-i),len(y)))
        values.extend(np.sqrt(sa[ix].mean(axis=1))-np.sqrt(sb[ix].mean(axis=1)))
    return {'rmse_difference':float(np.sqrt(sa.mean())-np.sqrt(sb.mean())),
        'paired_bootstrap_95':np.quantile(values,[.025,.975]).tolist(),
        'direction':'negative favours CeSR selected model',
        'note':'Paired row bootstrap conditional on fitted models/test rows; ignores training and possible group/temporal uncertainty.'}


def evaluate_one(job):
    out,data,n,seed=job;d=Path(out)/n/f'seed_{seed}'
    if (d/'evaluation.json').exists():return {'dataset':n,'seed':seed,'status':'already_evaluated'}
    with (d/'evaluate.log').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log),threadpool_limits(limits=1):
        try:
            p=check(out);report=json.loads((d/'search.json').read_text())
            if report['benchmark_protocol_sha256']!=sha(Path(out)/'protocol.json'):raise ValueError('Protocol mismatch')
            frozen=joblib.load(d/'model.joblib');registered=next(r for r in p['datasets'] if r['dataset']==n)
            if sha(Path(data)/n/f'{n}_TRAIN.ts')!=registered['train_sha256']:raise ValueError('Training data differ from registered protocol')
            if frozen['selected']!=report['selected'] or frozen['source_sha256']!=p['code_sha256']:raise ValueError('Frozen artifact metadata mismatch')
            X,y=read(Path(data)/n/f'{n}_TRAIN.ts')
            if frozen['train_sha256']!=sha(Path(data)/n/f'{n}_TRAIN.ts'):raise ValueError('Training file changed')
            fitted={};failures=[];timings={};eligible={r['candidate'] for r in report['ranking']}
            # All audit candidates and the selected winner are fixed before test I/O.
            for name,est in candidates('signal_window',seed,True,task='regression'):
                if name not in eligible:continue
                start=time.perf_counter()
                try:
                    fitted[name]=frozen['estimator'] if name==report['selected'] else clone(est).fit(X,y)
                    timings[name]=None if name==report['selected'] else time.perf_counter()-start
                except Exception as exc:failures.append({'candidate':name,'phase':'refit','error':f'{type(exc).__name__}: {exc}'})
            rec=next(r for r in p['datasets'] if r['dataset']==n)
            if sha(Path(data)/n/f'{n}_TEST.ts')!=rec['test_sha256']:raise ValueError('Test file changed')
            Xt,yt=read(Path(data)/n/f'{n}_TEST.ts');pred=pd.DataFrame({'row':np.arange(len(yt)),'truth':yt});scores=[]
            for name,est in fitted.items():
                start=time.perf_counter()
                try:
                    guess=np.asarray(est.predict(Xt),dtype=float)
                    if guess.shape!=yt.shape or not np.isfinite(guess).all():raise ValueError('Invalid prediction')
                    pred[name]=guess
                    scores.append({'candidate':name,**score(yt,guess),'refit_seconds':timings[name],'reused_frozen_selected_model':name==report['selected'],'predict_and_metrics_seconds':time.perf_counter()-start})
                except Exception as exc:failures.append({'candidate':name,'phase':'predict','error':f'{type(exc).__name__}: {exc}'})
            name=report['selected'];selected=next(s for s in scores if s['candidate']==name);oracle=min(scores,key=lambda s:s['rmse'])
            residual=np.asarray(pred[name])-yt;pred['selected_residual']=residual;pred['selected_abs_error']=np.abs(residual)
            pred.to_csv(d/'test_predictions.csv.gz',index=False,compression='gzip')
            cv={r['candidate']:r for r in report['ranking']};flat=[]
            for s in scores:
                flat.append({**s,'cv_rmse':cv[s['candidate']]['mean_rmse'],'cv_mae':cv[s['candidate']]['mean_mae'],
                    'cv_r2':cv[s['candidate']]['mean_r2'],'selected':s['candidate']==name})
            pd.DataFrame(flat).to_csv(d/'candidate_test_metrics.csv',index=False)
            refs={}
            for baseline in ['raw_ridge_a1','dummy_mean','minirocket_ridge_regressor']:
                if baseline in pred:
                    refs[baseline]={'metrics':next(s for s in scores if s['candidate']==baseline),
                        'paired_difference':paired_rmse(yt,pred[name].to_numpy(),pred[baseline].to_numpy(),p['bootstrap_replicates'])}
            # Error slices are post-test diagnostics, not model selection criteria.
            quantiles=np.unique(np.quantile(yt,np.linspace(0,1,6)));bins=np.digitize(yt,quantiles[1:-1]);slices=[]
            for b in np.unique(bins):
                ix=bins==b;slices.append({'bin':int(b),'target_min':float(yt[ix].min()),'target_max':float(yt[ix].max()),**score(yt[ix],pred.loc[ix,name].to_numpy())})
            corr=spearmanr([cv[s['candidate']]['mean_rmse'] for s in scores],[s['rmse'] for s in scores]).statistic
            ev={'dataset':n,'seed':seed,'role':rec['role'],'evaluated_utc':utc(),'selected':name,'selected_metrics':selected,
                'test_oracle':oracle,'selection_regret_rmse':max(0.,selected['rmse']-oracle['rmse']),
                'relative_selection_regret':max(0.,selected['rmse']/oracle['rmse']-1.) if oracle['rmse'] else None,
                'tied_test_best':bool(np.isclose(selected['rmse'],oracle['rmse'],rtol=1e-10,atol=1e-12)),
                'within_five_percent_of_best':bool(selected['rmse']<=oracle['rmse']*1.05+1e-12),
                'test_rank_min':1+sum(s['rmse']<selected['rmse']-1e-12 for s in scores),
                'candidate_metrics':scores,'failed_candidates_search':report['failed_candidates'],'failed_candidates_audit':failures,
                'references':refs,'cv_test_rmse_spearman':float(corr),'target_quantile_error_slices':slices,
                'largest_errors':pred.nlargest(min(10,len(pred)),'selected_abs_error')[['row','truth',name,'selected_residual','selected_abs_error']].to_dict('records'),
                'train_rows':len(y),'test_rows':len(yt),'features':X.shape[1],'train_wall_seconds':report['benchmark_train_wall_seconds'],
                'candidate_refit_seconds':sum(v for v in timings.values() if v is not None),'selected_final_refit_seconds':report.get('final_refit_seconds'),'train_sha256':rec['train_sha256'],'test_sha256':rec['test_sha256'],
                'protocol_sha256':sha(Path(out)/'protocol.json'),'code_sha256':p['code_sha256'],
                'audit_note':'Test oracle is a hindsight diagnostic and never used to modify the frozen model. RMSE uses distributed target units without test-fitted scaling.'}
            dump(d/'evaluation.json',ev)
            return {'dataset':n,'seed':seed,'selected':name,'rmse':selected['rmse'],'test_oracle_rmse':oracle['rmse'],'regret':ev['selection_regret_rmse']}
        except Exception as exc:
            err={'dataset':n,'seed':seed,'error':f'{type(exc).__name__}: {exc}','traceback':traceback.format_exc()};dump(d/'evaluation_failure.json',err);return err


def claimed_evaluate_one(job):
    out,data,n,seed=job;dest=Path(out)/n/f'seed_{seed}'
    lock=dest/'.evaluate.lock';started=time.monotonic()
    while True:
        if (dest/'evaluation.json').exists():return {'dataset':n,'seed':seed,'status':'already_evaluated'}
        try:
            fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);break
        except FileExistsError:
            if (dest/'evaluation_failure.json').exists():return {'dataset':n,'seed':seed,'status':'other_evaluation_failed'}
            if time.monotonic()-started>1200:raise TimeoutError(f'Another evaluation still holds the claim: {n}/{seed}')
            time.sleep(1)
    try:
        with os.fdopen(fd,'w') as f:json.dump({'dataset':n,'seed':seed,'started_utc':utc()},f)
        return evaluate_one(job)
    finally:lock.unlink(missing_ok=True)


def summarize(a):
    out=Path(a.out);check(out);rows=[];candidates_all=[]
    published_path=out/'published_sources.json'
    published={r['name']:r for r in json.loads(published_path.read_text()).get('datasets',[])} if published_path.exists() else {}
    for n in DATASETS:
        for seed in SEEDS:
            d=out/n/f'seed_{seed}'
            if not (d/'evaluation.json').exists():continue
            e=json.loads((d/'evaluation.json').read_text());s=e['selected_metrics']
            rows.append({'dataset':n,'seed':seed,'selected':e['selected'],**{k:s[k] for k in ['rmse','mae','r2','mean_signed_error','p90_absolute_error','max_absolute_error']},
                'test_oracle':e['test_oracle']['candidate'],'oracle_rmse':e['test_oracle']['rmse'],'regret_rmse':e['selection_regret_rmse'],
                'relative_regret':e['relative_selection_regret'],'tied_best':e['tied_test_best'],'within_five_percent':e['within_five_percent_of_best'],
                'test_rank':e['test_rank_min'],'train_rows':e['train_rows'],'test_rows':e['test_rows'],'features':e['features'],
                'train_wall_seconds':e['train_wall_seconds'],'candidate_refit_seconds':e['candidate_refit_seconds'],
                'search_failures':len(e['failed_candidates_search']),'audit_failures':len(e['failed_candidates_audit'])})
            pub=published.get(n,{})
            if 'published_primary_rmse' in pub:
                row=rows[-1];ref=pub['published_primary_rmse'];row['published_primary_rmse']=ref
                row['published_primary_models']='; '.join(pub.get('published_primary_models',[]))
                row['rmse_difference_vs_published']=row['rmse']-ref
                row['published_shortfall']=max(0.,row['rmse']-ref)
                row['bounded_pool_shortfall']=max(0.,row['oracle_rmse']-ref)
                row['selection_part_of_shortfall']=min(row['published_shortfall'],row['regret_rmse'])
                row['audit_outcome']='meets_published_point' if row['rmse']<=ref+1e-12 else 'candidate_available_but_not_selected' if row['oracle_rmse']<=ref+1e-12 else 'bounded_pool_below_published_point'
            f=pd.read_csv(d/'candidate_test_metrics.csv');f.insert(0,'dataset',n);f.insert(1,'seed',seed);candidates_all.append(f)
    frame=pd.DataFrame(rows);frame.to_csv(out/'summary.csv',index=False)
    if len(frame):frame[frame.seed==42].to_csv(out/'primary_seed42_summary.csv',index=False)
    if candidates_all:pd.concat(candidates_all).to_csv(out/'all_candidate_metrics.csv',index=False)
    stability=[]
    if len(frame):
        for n,g in frame.groupby('dataset'):
            stability.append({'dataset':n,'seeds_completed':len(g),'selected_counts':g.selected.value_counts().to_dict(),
                'mean_rmse':g.rmse.mean(),'min_rmse':g.rmse.min(),'max_rmse':g.rmse.max(),'mean_relative_regret':g.relative_regret.mean(),
                'test_best_count':int(g.tied_best.sum()),'within_five_percent_count':int(g.within_five_percent.sum())})
    dump(out/'selection_stability.json',stability);print(frame.to_string(index=False))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['register','train','evaluate','summarize'])
    ap.add_argument('--data',default=str(DATA));ap.add_argument('--out',default=str(OUT));ap.add_argument('--workers',type=int,default=3)
    ap.add_argument('--datasets',nargs='+');ap.add_argument('--seeds',nargs='+',type=int);a=ap.parse_args()
    if a.action=='register':register(a);return
    if a.action=='summarize':summarize(a);return
    check(a.out);names=a.datasets or DATASETS;seeds=a.seeds or SEEDS
    if not set(names).issubset(DATASETS) or not set(seeds).issubset(SEEDS):raise ValueError('Unregistered dataset or seed')
    jobs=[(a.out,a.data,n,s) for n in names for s in seeds]
    if a.action=='evaluate':
        if not (Path(a.out)/'TEST_EVALUATION_AUTHORIZED.json').exists():raise RuntimeError('Test gate is closed')
        for _,_,n,s in jobs:
            if not (Path(a.out)/n/f'seed_{s}'/'train_complete.json').exists():raise RuntimeError(f'Training incomplete: {n}/{s}')
    function=claimed_train_one if a.action=='train' else claimed_evaluate_one
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
        fs=[pool.submit(function,j) for j in jobs]
        for f in concurrent.futures.as_completed(fs):
            try:print(json.dumps(clean(f.result())),flush=True)
            except Exception as exc:print(json.dumps({'error':repr(exc)}),flush=True)

if __name__=='__main__':main()
