"""Summarize observed results; never rank unsuccessful trials."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t

root=Path(__file__).resolve().parents[1]
all_rows=[]
for directory in ('controlled_10_seed','matched_60s','advanced_smoke','published_smoke','published_context','ecg_verified'):
    p=root/'comparison_reports'/directory/'comparison_runs.csv'
    if p.exists():
        df=pd.read_csv(p);df['experiment']=directory;all_rows.append(df)
if not all_rows:raise SystemExit('No measured result files')
runs=pd.concat(all_rows,ignore_index=True);runs.to_csv(root/'validation'/'all_measured_runs.csv',index=False)
counts=runs.groupby(['experiment','arm','status']).size().rename('trials').reset_index()
counts.to_csv(root/'validation'/'status_counts.csv',index=False)
good=runs[runs.status.eq('COMPLETED')].copy()
pareto=[]
for keys,g in good.groupby(['experiment','dataset','seed']):
    fields=['normalized_test_error','single_sample_p95_ms','inference_peak_rss_mb','actual_total_wall_s']
    matrix=g[fields].to_numpy(float)
    for idx,(index,row) in enumerate(g.iterrows()):
        valid=np.isfinite(matrix).all(1)
        dominated=bool(np.any(valid & np.all(matrix<=matrix[idx],axis=1)&np.any(matrix<matrix[idx],axis=1))) if valid[idx] else None
        pareto.append(dict(experiment=keys[0],dataset=keys[1],seed=keys[2],arm=row.arm,pareto_4_objective=(not dominated) if dominated is not None else None))
pd.DataFrame(pareto).to_csv(root/'validation'/'empirical_pareto_membership.csv',index=False)
# Show each measured trial, rather than hiding failed-trial counts or averaging tasks.
for (exp,dataset),g in good.groupby(['experiment','dataset']):
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for arm,a in g.groupby('arm'):
        axes[0].scatter(a.single_sample_p95_ms,a.normalized_test_error,label=arm,s=38,alpha=.8)
        axes[1].scatter(a.inference_peak_rss_mb,a.normalized_test_error,label=arm,s=38,alpha=.8)
    axes[0].set_xlabel('Warm single-example p95 (ms)');axes[1].set_xlabel('Fresh-process inference peak RSS (MiB)')
    for ax in axes:
        ax.set_ylabel('Normalized regression error / classification error');ax.grid(alpha=.2)
    axes[1].legend(fontsize=7)
    fig.suptitle(f'{dataset} · {exp}',fontsize=12)
    fig.savefig(root/'validation'/f'{exp}_{dataset}_resource_front.png',dpi=170);plt.close(fig)
# Paired uncertainty, only for actually matched completed runs and identical budgets.
paired=[]
for (exp,dataset),g in good.groupby(['experiment','dataset']):
    full=g[g.arm.eq('paretosignal_full')]
    for arm,a in g[~g.arm.eq('paretosignal_full')].groupby('arm'):
        joined=a.merge(full,on=['seed','strict_total_wall_budget_s'],suffixes=('_baseline','_full'))
        for field in ('test_error','single_sample_p95_ms','inference_peak_rss_mb','actual_total_wall_s'):
            diff=joined[field+'_baseline']-joined[field+'_full'];n=len(diff)
            if not n:continue
            mean=float(diff.mean());half=float(t.ppf(.975,n-1)*diff.std(ddof=1)/np.sqrt(n)) if n>1 else np.nan
            paired.append(dict(experiment=exp,dataset=dataset,baseline=arm,metric=field,n_pairs=n,
                baseline_minus_full_mean=mean,ci95_low=mean-half,ci95_high=mean+half))
pd.DataFrame(paired).to_csv(root/'validation'/'paired_difference_intervals.csv',index=False)
print(counts.to_string(index=False))
print('\nCompleted metrics:')
print(good[['experiment','dataset','arm','seed','test_error','actual_total_wall_s']].to_string(index=False))
