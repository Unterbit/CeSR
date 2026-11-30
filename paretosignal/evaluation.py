"""Outer evaluation of the complete model-selection procedure.

Outer test rows are never passed to Workbench.fit. Each outer training partition
runs an independent Workbench search/selection. Metrics estimate this procedure,
not the performance of a single final model and not a final untouched test set.
"""
from __future__ import annotations
from dataclasses import replace,asdict
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .optimization import training_cv_splits
from .workbench import Workbench,WorkbenchSettings,metrics_for


def _native(x):
    if isinstance(x,np.generic):return x.item()
    raise TypeError(f'Cannot serialize {type(x)}')


def majority_group_metrics(y,pred,groups,positive_label=None):
    """Diagnostic per-subject majority vote; require one true label per subject."""
    data=pd.DataFrame({'truth':y,'prediction':pred,'group':groups});out=[];ties=0
    for group,part in data.groupby('group',sort=False,dropna=False):
        labels=part.truth.unique()
        if len(labels)!=1: raise ValueError(f'Group {group!r} has multiple target labels; group-level accuracy is undefined')
        counts=part.prediction.value_counts(sort=False)
        choices=counts[counts==counts.max()].index.tolist()
        # Deterministic tie-break: sorted label string; disclose count.
        if len(choices)>1:ties+=1
        chosen=sorted(choices,key=str)[0]
        out.append((labels[0],chosen))
    m=metrics_for('classification',np.asarray([r[0] for r in out]),np.asarray([r[1] for r in out]),positive_label)
    return {'n_groups':len(out),'ties':ties,'tie_break':'lexicographically smallest label as text','metrics':m}


def evaluate_search(X,y,settings:WorkbenchSettings,*,groups=None,outer_folds=3,outer_repeats=1,seed=42,group_metric=False):
    X=np.asarray(X,dtype=float);y=np.asarray(y);g=np.asarray(groups) if groups is not None else None
    if X.ndim!=2 or y.ndim!=1 or len(X)!=len(y):raise ValueError('X and y must be aligned')
    if np.isinf(X).any() or (np.isnan(X).any() and not settings.impute_missing):raise ValueError('Predictors contain nonfinite values; tabular missing values require imputation')
    if pd.isna(y).any() or (settings.task=='regression' and not np.isfinite(y.astype(float)).all()):raise ValueError('Target contains missing or nonfinite values')
    if g is not None and (len(g)!=len(y) or pd.isna(g).any()):raise ValueError('Group identifiers must be aligned and nonmissing')
    if group_metric:
        if g is None or settings.task!='classification':raise ValueError('Group majority metrics require classification and a group column')
        check=pd.DataFrame({'g':g,'y':y}).groupby('g',dropna=False).y.nunique(dropna=False)
        if (check!=1).any():raise ValueError('Each group must have one fixed target for majority-vote evaluation')
    if not 1<=int(outer_repeats)<=10:raise ValueError('outer_repeats must be in [1,10]')
    if settings.split_strategy=='chronological' and outer_repeats!=1:
        raise ValueError('Repeated chronological folds would be identical; use a single forward evaluation')
    all_splits=[]
    for repeat in range(int(outer_repeats)):
        split_groups=g
        if g is not None and settings.split_strategy!='chronological':
            # Relabel groups before deterministic GroupKFold to vary equal-size
            # assignments; labels preserve exact membership, never raw features.
            codes,unique=pd.factorize(g,sort=False)
            split_groups=np.random.default_rng(seed+repeat).permutation(len(unique))[codes]
        splits=training_cv_splits(X,y,settings.task,seed+repeat,groups=split_groups,
            chronological=settings.split_strategy=='chronological',embargo_rows=settings.embargo_rows,folds=outer_folds)
        all_splits.extend((repeat+1,a,b) for a,b in splits)
    records=[];predictions=[];members=[]
    for i,(repeat,tr,te) in enumerate(all_splits,1):
        for idx in tr:members.append({'repeat':repeat,'fold':i,'row_index':int(idx),'role':'outer_train'})
        for idx in te:members.append({'repeat':repeat,'fold':i,'row_index':int(idx),'role':'outer_test'})
        rec={'repeat':repeat,'fold':i,'n_outer_train':len(tr),'n_outer_test':len(te),'status':'FAILED'}
        try:
            local=replace(settings,seed=seed+i)
            e=Workbench(local).fit(X[tr],y[tr],groups=g[tr] if g is not None else None)
            p=e.selected_.estimator.predict(X[te]); score=e._scores(y[te],p)[0]
            metric=metrics_for(settings.task,y[te],p,getattr(e,'positive_label_',None))
            rec.update(status='COMPLETED',selected=e.selected_.label,backend=e.selected_.backend,view=e.selected_.view,
                inner_selection_status=e.selection_status,inner_violations='; '.join(e.summary()['selected_violations']),
                outer_error=float(score),outer_metrics=json.dumps(metric,default=_native),
                backend_errors=json.dumps(e.errors))
            requirements={'accuracy':settings.min_accuracy,'balanced_accuracy':settings.min_balanced_accuracy,
                          'sensitivity':settings.min_sensitivity,'specificity':settings.min_specificity,
                          'rmse':settings.max_validation_error}
            checks={}
            for name,limit in requirements.items():
                if limit is None:continue
                observed=metric.get(name)
                valid=observed is not None and np.isfinite(observed)
                passed=bool(valid and (observed<=limit if name=='rmse' else observed>=limit))
                checks[name]={'required':limit,'observed':observed,'point_estimate_passed':passed}
            rec['outer_requirement_results']=json.dumps(checks,default=_native)
            rec['outer_requirements_met']=all(q['point_estimate_passed'] for q in checks.values()) if checks else None
            if group_metric:
                gm=majority_group_metrics(y[te],p,g[te],getattr(e,'positive_label_',None))
                rec['outer_group_metrics']=json.dumps(gm,default=_native)
            for index,truth,pred in zip(te,y[te],p):
                predictions.append({'repeat':repeat,'fold':i,'row_index':int(index),'truth':truth,'prediction':pred,
                                    'group':g[index] if g is not None else None})
        except Exception as exc:
            rec['failure']=f'{type(exc).__name__}: {exc}'
        records.append(rec)
        print(f"Outer fold {i}/{len(all_splits)}: {rec['status']}",flush=True)
    completed=[r for r in records if r['status']=='COMPLETED']
    errors=[r['outer_error'] for r in completed]
    warning_folds=sum(bool(json.loads(r['backend_errors'])) or r['inner_selection_status']!='FEASIBLE_MODEL_SELECTED' for r in completed)
    missed_requirements=sum(r.get('outer_requirements_met') is False for r in completed)
    status='INCOMPLETE' if len(completed)!=len(records) else ('COMPLETED_WITH_WARNINGS' if warning_folds or missed_requirements else 'COMPLETED')
    summary={'status':status,
        'outer_folds_requested':len(all_splits),'folds_per_repeat':outer_folds,'outer_repeats':outer_repeats,'outer_folds_completed':len(completed),'settings':asdict(settings),
        'mean_outer_error':float(np.mean(errors)) if errors else None,
        'std_outer_error':float(np.std(errors,ddof=1)) if len(errors)>1 else None,
        'fold_weighting':'unweighted mean across completed outer folds',
        'selection_counts':pd.Series([r['backend']+'/'+r['view'] for r in completed],dtype=object).value_counts().to_dict(),
        'folds_with_backend_warnings_or_infeasible_selection':warning_folds,
        'outer_folds_missing_point_estimate_requirements':missed_requirements,
        'outer_folds_with_performance_requirements':sum(r.get('outer_requirements_met') is not None for r in completed),
        'outer_folds_meeting_requirements_on_point_estimates':sum(r.get('outer_requirements_met') is True for r in completed),
        'infeasible_inner_selections':sum(r['inner_selection_status']!='FEASIBLE_MODEL_SELECTED' for r in completed),
        'interpretation':'Outer folds evaluate the complete selection procedure, not a single final model. Do not choose a candidate using outer results and still call them unbiased. Use new independent data for final verification; fold standard deviation is descriptive, not a confidence interval; repeated folds reuse rows and are not independent.',
        'group_metrics_note':'Majority vote on fixed per-group labels, ties broken lexicographically; not automatically the deployment decision rule.' if group_metric else None}
    return summary,pd.DataFrame(records),pd.DataFrame(predictions,columns=['repeat','fold','row_index','truth','prediction','group']),pd.DataFrame(members,columns=['repeat','fold','row_index','role'])


def write_evaluation(out,result):
    path=Path(out);path.mkdir(parents=True,exist_ok=True)
    summary,folds,predictions,members=result
    (path/'evaluation_summary.json').write_text(json.dumps(summary,indent=2,default=_native),encoding='utf-8')
    folds.to_csv(path/'outer_fold_results.csv',index=False)
    predictions.to_csv(path/'outer_predictions.csv',index=False)
    members.to_csv(path/'outer_membership.csv',index=False)
    return path
