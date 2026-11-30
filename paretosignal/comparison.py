"""Controlled side-by-side baseline comparison for ParetoSignal.

Runs independent experiments with identical external train/validation/test
partitions (same dataset+seed). Competitor results use only their designated
backend(s); the full system is a separate arm. A supervisor enforces a strict
whole-process wall deadline, including startup, preprocessing and export.

Important: the same objective splits are used, but PySR/FLAML each have their
own INTERNAL hyperparameter training splits, as intended. There is no test-set
selection. All-candidate test auditing is intentionally disabled.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from time import perf_counter
import platform
import traceback
import numpy as np
import pandas as pd
from .workbench import Workbench, WorkbenchSettings

ARMS = {
    'sklearn_only': ('sklearn',),
    'sklearn_resource': ('sklearn',),
    'adaptive_only': ('adaptive',),
    'flaml_only': ('flaml',),
    'pysr_only': ('pysr',),
    'pysr_native': ('pysr',),
    'hybrid_raw': ('flaml','pysr'),
    'paretosignal_full': ('adaptive','flaml','pysr'),
    'paretosignal_accuracy_ablation': ('adaptive','flaml','pysr'),
    'representation_ablation': ('adaptive','flaml','pysr'),
}
REQUIRES = {'adaptive':'optuna','flaml':'flaml','pysr':'pysr'}

def _available(mod):
    try:return importlib.util.find_spec(mod) is not None
    except Exception:return False

def _config(item, arm, budget, seed, max_features, tolerance, constraints):
    backend=list(ARMS[arm]);task=item['task']
    if task=='classification':backend=[b for b in backend if b!='pysr']
    views=['raw'] if arm not in ('paretosignal_full','paretosignal_accuracy_ablation') else item.get('views',['raw'])
    # Reserve 45% for imports, fixed fits, profiling, selection and export.
    # All work is additionally subject to the supervisor's whole-arm deadline.
    budgeted=[b for b in backend if b in ('adaptive','flaml','pysr')]
    per_call=max(.05, .55*budget/max(1,len(budgeted)*len(views)))
    policy='fastest_near_best' if arm in ('paretosignal_full','hybrid_raw','sklearn_resource') else 'best_accuracy'
    # Important ablations: identical model candidate pool, different selection
    # policy. Views = raw for representation_ablation.
    if arm=='representation_ablation':views=['raw']
    kwargs=dict(task=task,backend_names=tuple(backend),views=tuple(views),seed=int(seed),
                adaptive_seconds=per_call,adaptive_trials=1000,adaptive_top_k=4,
                flaml_seconds=per_call,pysr_iterations=100000,pysr_timeout_seconds=per_call,
                max_pysr_features=max_features,error_tolerance=tolerance,
                selection_policy=policy,strict_backends=True,
                audit_all_test_models=False,max_rows=1000000,
                split_strategy='chronological' if item.get('recommended_split')=='chronological' else 'random',
                profile_repeats=31,
                embargo_rows=int(item.get('embargo_rows', 1 if item.get('recommended_split')=='chronological' else 0)),
                pysr_selection='native' if arm=='pysr_native' else 'external')
    for k,v in constraints.items():kwargs[k]=v
    return WorkbenchSettings(**kwargs), int(per_call*len(budgeted)*len(views))

def _data(item, suite):
    f=Path(suite)/item['file'];df=pd.read_csv(f)
    forbidden={item['target'],item.get('truth'),item.get('groups'),'ground_truth_target','trajectory_id','subject_id'}
    feats=item.get('features') or [c for c in df if c not in forbidden]
    if set(feats)&forbidden:raise ValueError('Target, truth or group column cannot be a feature')
    if len(feats)!=len(set(feats)):raise ValueError('Duplicate feature names')
    for c in feats+[item['target']]:
        if c not in df:raise ValueError(f'Missing {c} in {f}')
    X=df[feats].to_numpy(dtype=float)
    y=df[item['target']].to_numpy()
    if item['task']=='regression':y=y.astype(float)
    groups=df[item['groups']].to_numpy() if item.get('groups') else None
    truth=df[item['truth']].to_numpy(dtype=float) if item.get('truth') else None
    return X,y,groups,truth,feats

def _row(dataset,arm,seed,status,nominal_budget,measured=None,error=None):
    return dict(dataset=dataset,arm=arm,seed=seed,status=status,
                nominal_search_budget_s=nominal_budget,actual_total_wall_s=measured,
                error_message=error or '')

def _hash_splits(engine):
    return {f'{k}_hash':hashlib.sha256(np.sort(v).astype('int64').tobytes()).hexdigest()[:16]
            for k,v in engine.split_indices_.items()}

def _run_one_local(item,suite,out,arm,seed,budget,max_features=12,tolerance=.05,constraints=None,save_full=True):
    constraints=constraints or {}
    st,nominal=_config(item,arm,budget,seed,max_features,tolerance,constraints)
    missing=[b for b in st.backend_names if b in REQUIRES and not _available(REQUIRES[b])]
    if missing:
        return _row(item['name'],arm,seed,'UNAVAILABLE_DEPENDENCY',nominal,error='Not installed: '+','.join(missing))
    if item['task']=='classification' and arm in ('pysr_only','pysr_native'):
        return _row(item['name'],arm,seed,'NOT_APPLICABLE',0,error='PySR is a regression backend; classification is not supported')
    X,y,groups,truth,feat=_data(item,suite)
    stamp=perf_counter()
    engine=None
    try:
        engine=Workbench(st).fit(X,y,groups=groups,ground_truth=truth,
                                 feature_columns=feat,formula=item.get('equation'))
        fit_wall=perf_counter()-stamp
        actual=fit_wall
        result=engine.summary()
        folder=Path(out)/item['name']/arm/f'seed_{seed}'
        profile_start=perf_counter()
        if save_full:
            engine.save(folder)
            from .measurement import profile_saved
            extra=profile_saved(folder,engine.X_validation_,engine.selected_.estimator.predict(engine.X_validation_[:64]))
        else:
            extra={}
        profile_wall=perf_counter()-profile_start
        complete='COMPLETED' if not engine.errors else 'COMPLETED_WITH_SKIPS'
        m=result.get('test_metrics',{})
        sel=engine.selected_
        row=_row(item['name'],arm,seed,complete,nominal,measured=actual,error=' | '.join(engine.errors))
        row.update(_hash_splits(engine))
        row.update(extra)
        row['candidate_scoring_profiling_wall_s']=engine.candidate_scoring_profiling_wall_s_
        row.update(fit_selection_profile_wall_s=fit_wall, export_verification_wall_s=profile_wall,
                   native_selection=(arm in ('flaml_only','pysr_native')),
                   normalization_scale_train=float(np.std(y[engine.split_indices_['train']])) if item['task']=='regression' else 1.)
        row['normalized_test_error']=result['test_error']/max(row['normalization_scale_train'],1e-12)
        row.update(task=item['task'],n_train=engine.splits['train_rows'],n_validation=engine.splits['validation_rows'],n_test=engine.splits['test_rows'],
                   selection_status=result['selection_status'],model=sel.label,backend=sel.backend,
                   view=sel.view,n_candidates=result['n_candidates'],
                   val_error=result['validation_error'],test_error=result['test_error'],
                   test_accuracy=m.get('accuracy'),test_precision_macro=m.get('precision_macro'),
                   test_recall_macro=m.get('recall_macro'),test_f1_macro=m.get('f1_macro'),
                   test_rmse=m.get('rmse'),truth_rmse=m.get('rmse_vs_noiseless_truth'),
                   noise_floor_rmse=m.get('data_noise_rmse'),
                   test_r2=m.get('r2'),
                   single_sample_p50_ms=result['selected_latency'].get('single_p50_ms'),
                   single_sample_p95_ms=result['selected_latency'].get('single_p95_ms'),
                   batch_ms_per_row=result['latency_ms_per_sample_batched'],
                   serialized_model_kib=result['serialized_model_kb'],
                   inference_big_o=result['selected_complexity'].get('predict_total_big_o_per_sample','unknown'),
                   training_big_o=result['selected_complexity'].get('model_train_big_o','unknown'),
                   structural_complexity_proxy=sel.complexity_proxy,
                   selected_equation=result.get('selected_equation'),
                   n_pareto=result.get('n_pareto'),
                   constraint_violations='; '.join(result.get('selected_violations',[])),
                   train_seconds_selected=sel.train_s,
                   selected_train_peak_rss_mb=engine.details[id(sel)].get('train_peak_rss_mb'),
                   ground_truth_formula=item.get('equation'),
                   budget_overrun=(actual>budget),
                   actual_over_budget_ratio=round(actual/budget,3) if budget else None)
        complexity=result['selected_complexity']
        row['operation_estimate']=complexity.get('operation_estimate')
        row['operation_unit']=complexity.get('operation_unit','unknown')
        if truth is not None:
            test_truth=truth[engine.split_indices_['test']]
            # Dimensionless relative function error. NOT exact symbolic recovery.
            row['functional_nrmse']=m['rmse_vs_noiseless_truth']/max(float(np.std(test_truth)),1e-10)
            row['functional_recovery_at_5pct']=bool(row['functional_nrmse']<=0.05)
        if save_full:
            (folder/'competitor_record.json').write_text(json.dumps(row,indent=2,default=str),encoding='utf-8')
        return row
    except Exception as e:
        folder=Path(out)/item['name']/arm/f'seed_{seed}'
        folder.mkdir(parents=True,exist_ok=True)
        (folder/'failure.log').write_text(traceback.format_exc(),encoding='utf-8')
        return _row(item['name'],arm,seed,'FAILED',nominal,measured=perf_counter()-stamp,
                    error=f'{type(e).__name__}: {e}')

def summarize(df):
    ok=df[df.status.isin(['COMPLETED'])].copy()
    if ok.empty:return pd.DataFrame(),pd.DataFrame()
    group_cols=['dataset','arm']
    fields=['normalized_test_error','inference_peak_rss_mb','test_error','truth_rmse','functional_nrmse','single_sample_p95_ms','batch_ms_per_row',
            'serialized_model_kib','actual_total_wall_s']
    avail=[x for x in fields if x in ok]
    summ=ok.groupby(group_cols,dropna=False).agg(
        runs=('seed','count'),
        **{f'{field}_mean':(field,'mean') for field in avail},
        **{f'{field}_std':(field,'std') for field in avail}
    ).reset_index()
    from scipy.stats import t
    for field in avail:
        counts=ok.groupby(group_cols)[field].count().to_numpy()
        half=t.ppf(.975,counts-1)*summ[f'{field}_std']/np.sqrt(counts)
        summ[f'{field}_ci95_low']=summ[f'{field}_mean']-half
        summ[f'{field}_ci95_high']=summ[f'{field}_mean']+half
    agreement=ok.groupby(group_cols).apply(lambda g: g.groupby(['backend','view','model']).size().max()/len(g),include_groups=False)
    summ['selection_agreement']=agreement.to_numpy()
    # Paired per-dataset/per-seed differences: baseline competitor minus full;
    # positive improvement means ParetoSignal lower error/latency/size.
    full=ok[ok.arm=='paretosignal_full']
    comp=ok[ok.arm!='paretosignal_full']
    pairs=comp.merge(full,on=['dataset','seed'],suffixes=('_competitor','_full'))
    for metric in ('test_error','truth_rmse','single_sample_p95_ms','serialized_model_kib','actual_total_wall_s'):
        x=f'{metric}_competitor';y=f'{metric}_full'
        if x in pairs and y in pairs:
            pairs[f'{metric}_saved_by_full']=pairs[x]-pairs[y]
    return summ,pairs

def make_plots(df,out):
    """Generate simple per-dataset resource/accuracy Pareto plots for slides."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out);good=df[df.status.isin(['COMPLETED'])]
    for name,sub in good.groupby('dataset'):
        fig,ax=plt.subplots(figsize=(9,5.2))
        for arm,armdata in sub.groupby('arm'):
            x=float(np.nanmedian(armdata['single_sample_p95_ms'].astype(float)))
            y=float(np.nanmedian(armdata['test_error'].astype(float)))
            if not (np.isfinite(x) and np.isfinite(y)):continue
            ax.scatter([x],[y],s=80)
            ax.annotate(arm,(x,y),xytext=(5,5),textcoords='offset points',fontsize=8)
        ax.set(xlabel='Measured single-example inference p95 (ms)',
               ylabel='Held-out test error (RMSE or 1 - balanced accuracy)',
               title=f'{name}: accuracy vs inference latency')
        ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(out/f'{name}_error_vs_latency.png',dpi=160)
        plt.close(fig)

def run_one(item,suite,out,arm,seed,budget,max_features=12,tolerance=.05,constraints=None,save_full=True):
    from .runner import isolated_run
    return isolated_run(item,suite,out,arm,seed,budget,max_features,tolerance,constraints,save_full)


def run_suite(suite,out,dataset_names=None,arms=None,seeds=(42,43,44),budget=45,max_features=12,
              tolerance=.05,constraints=None,save_full=True):
    from .runner import run_resumable_suite
    return run_resumable_suite(suite,out,dataset_names,arms,seeds,budget,max_features,
                               tolerance,constraints,save_full)

def main(argv=None):
    p=argparse.ArgumentParser(description='Controlled ParetoSignal vs stand-alone AutoML/symbolic baselines')
    p.add_argument('--suite',default='advanced_benchmarks')
    p.add_argument('--out',default=None)
    p.add_argument('--datasets',default='lorenz_dz,fitzhugh_nagumo_dv,van_der_pol_dw,emg_inspired_windows',
                   help='Comma separated dataset names, or ALL')
    p.add_argument('--arms',default='sklearn_only,flaml_only,pysr_only,hybrid_raw,paretosignal_full,paretosignal_accuracy_ablation',
                   help='Comma separated arms, or ALL')
    p.add_argument('--seeds',default='42,43,44')
    p.add_argument('--budget',type=int,default=60,help='Strict total wall-clock seconds per arm, including startup and exports')
    p.add_argument('--tolerance',type=float,default=.05)
    p.add_argument('--max-pysr-features',type=int,default=12)
    p.add_argument('--max-latency-ms',type=float)
    p.add_argument('--max-model-kb',type=float)
    p.add_argument('--max-validation-error',type=float)
    p.add_argument('--min-balanced-accuracy',type=float)
    p.add_argument('--no-save-models',action='store_true')
    args=p.parse_args(argv)
    names=None if args.datasets.upper()=='ALL' else [s.strip() for s in args.datasets.split(',')]
    arms=list(ARMS) if args.arms.upper()=='ALL' else [s.strip() for s in args.arms.split(',')]
    constraints={k:v for k,v in dict(max_latency_ms=args.max_latency_ms,max_model_kb=args.max_model_kb,
                max_validation_error=args.max_validation_error,min_balanced_accuracy=args.min_balanced_accuracy).items() if v is not None}
    run_suite(args.suite,args.out,names,arms,[int(v) for v in args.seeds.split(',')],args.budget,
              args.max_pysr_features,args.tolerance,constraints,save_full=not args.no_save_models)
if __name__=='__main__':main()
