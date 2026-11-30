"""User-facing analysis engine on top of the PySR / FLAML / sklearn core.

NO holdout leakage: models are fit on training; selection uses validation only.
A ground-truth column is used only for post-selection diagnostics on test rows.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import math
import warnings
from typing import Optional
from time import perf_counter
from sklearn.pipeline import Pipeline
from .features import FeatureView
import numpy as np
import pandas as pd
from sklearn.metrics import (mean_squared_error,mean_absolute_error,r2_score,
    accuracy_score,balanced_accuracy_score,precision_score,recall_score,f1_score,
    confusion_matrix)
from .engine import SearchEngine,Settings
from .benchmarks import observed_process_memory, inference_latency,latency_scale
from .complexity import describe,safe_params


@dataclass
class WorkbenchSettings(Settings):
    max_validation_error: Optional[float]=None
    min_balanced_accuracy: Optional[float]=None
    min_accuracy: Optional[float]=None
    min_sensitivity: Optional[float]=None
    min_specificity: Optional[float]=None
    max_training_seconds: Optional[float]=None
    selection_policy: str='fastest_near_best'  # other options: smallest_near_best, best_accuracy
    profile_repeats: int=9
    audit_all_test_models: bool=False
    max_rows: int=12000  # resource safety limit for accidental enormous uploads
    split_strategy: str='random'  # random or chronological by input row order
    embargo_rows: int=0  # only for ungrouped chronological splits


class Workbench(SearchEngine):
    def __init__(self,settings:WorkbenchSettings):
        super().__init__(settings)
        self.details={}
        self.selection_status='NOT_RUN'
        self.ground_truth_formula=None
        self.columns=[]
        self.test_audit=None

    def _split(self,X,y,groups=None):
        if self.s.split_strategy not in ('random','chronological'):
            raise ValueError('split_strategy must be random or chronological')
        if self.s.split_strategy=='random':return super()._split(X,y,groups)
        # The caller is responsible for sorting rows by time before this method.
        if groups is not None:
            if self.s.embargo_rows:raise ValueError('embargo_rows with chronological group split is unsupported')
            group_values=np.asarray(groups)
            runs=group_values[np.r_[True,group_values[1:]!=group_values[:-1]]]
            if len(runs)!=len(pd.unique(group_values)):
                raise ValueError('Chronological groups must occupy contiguous blocks in input order')
            unique=pd.unique(group_values)  # preserves first-appearance order
            n=len(unique)
            if n<5:raise ValueError('Need at least five ordered groups for chronological group holdout')
            nt=max(1,int(np.ceil(n*self.s.test_fraction)))
            nv=max(1,int(np.ceil(n*self.s.validation_fraction)))
            if n-nt-nv<2:raise ValueError('Too few training groups after splitting')
            train_ids=unique[:n-nt-nv]
            valid_ids=unique[n-nt-nv:n-nt]
            test_ids=unique[n-nt:]
            g=np.asarray(groups)
            return (np.flatnonzero(np.isin(g,train_ids)),
                    np.flatnonzero(np.isin(g,valid_ids)),
                    np.flatnonzero(np.isin(g,test_ids)))
        n=len(y);gap=int(self.s.embargo_rows)
        if gap<0:raise ValueError('embargo_rows cannot be negative')
        nt=max(1,int(np.ceil(n*self.s.test_fraction)))
        nv=max(1,int(np.ceil(n*self.s.validation_fraction)))
        te_start=n-nt
        va_end=te_start-gap
        va_start=va_end-nv
        tr_end=va_start-gap
        if tr_end<12 or va_start<0:raise ValueError('Not enough training rows after embargo gaps')
        return np.arange(tr_end),np.arange(va_start,va_end),np.arange(te_start,n)

    def _record(self,estimator,label,backend,view,Xtr,ytr,Xva,yva,train_s,equation=None,complexity=None):
        record_start=perf_counter()
        n=len(self.candidates)
        super()._record(estimator,label,backend,view,Xtr,ytr,Xva,yva,train_s,equation=equation,complexity=complexity)
        cand=self.candidates[n]
        try:
            benchmarks=inference_latency(estimator,Xva,repeats=self.s.profile_repeats)
            cand.latency_ms=benchmarks['batch_per_row_ms']
        except Exception as exc:
            benchmarks={'single_p50_ms':float('nan'),'single_p95_ms':float('nan'),
                'batch_p50_ms':float('nan'),'batch_p95_ms':float('nan'),
                'batch_size':0,'batch_per_row_ms':float('nan'),'warning':str(exc)}
        try:
            complexity_result=describe(estimator,view,Xtr.shape[1],len(Xtr))
        except Exception as exc:
            complexity_result={'model_type':type(estimator).__name__, 'predict_total_big_o_per_sample':'unknown',
                               'caveat':f'Complexity introspection failed: {exc}'}
        self.details[id(cand)]={'latency':benchmarks, 'complexity':complexity_result,
             'validation_metrics':metrics_for(self.s.task,yva,estimator.predict(Xva),getattr(self,'positive_label_',None)),
             'configuration':safe_params(estimator), 'train_peak_rss_mb':float('nan'),
             'train_rss_increase_mb':float('nan')}
        self.candidate_scoring_profiling_wall_s_+=perf_counter()-record_start

    def _adaptive(self,Xtr,ytr,Xva,yva,view):
        # Optuna performs multiple internal fits. Its search overhead is shared;
        # peak RSS is an approximate observation of the full tuning phase.
        return self._training_profile(super()._adaptive,Xtr,ytr,Xva,yva,view)

    def _training_profile(self,func,*args):
        start=len(self.candidates)
        with observed_process_memory() as obs:
            result=func(*args)
        for cand in self.candidates[start:]:
            self.details[id(cand)]['train_peak_rss_mb']=obs.peak_mb
            self.details[id(cand)]['train_rss_increase_mb']=obs.peak_increment_mb
        return result

    def _sklearn(self,Xtr,ytr,Xva,yva,view):
        # Unlike an entire AutoML search, sklearn baselines can be profiled independently.
        for name,model in self._sklearn_models():
            pipe=Pipeline([('features',FeatureView(view,impute_missing=self.s.impute_missing)),('model',model)])
            try:
                with observed_process_memory() as obs:
                    t=perf_counter();pipe.fit(Xtr,ytr);seconds=perf_counter()-t
                self._record(pipe,name,'sklearn',view,Xtr,ytr,Xva,yva,seconds)
                detail=self.details[id(self.candidates[-1])]
                detail['train_peak_rss_mb']=obs.peak_mb
                detail['train_rss_increase_mb']=obs.peak_increment_mb
            except Exception as exc:
                self.errors.append(f'sklearn {name}/{view}: {exc}')
    def _oscillator(self,*args):return self._training_profile(super()._oscillator,*args)
    def _symbolic(self,*args):return self._training_profile(super()._symbolic,*args)
    def _flaml(self,*args):return self._training_profile(super()._flaml,*args)
    def _pysr(self,*args):return self._training_profile(super()._pysr,*args)
    def _dtw(self,*args):return self._training_profile(super()._dtw,*args)

    def _reasons(self,c):
        s=self.s; violations=[]
        if not np.isfinite(c.latency_ms):violations.append('latency unavailable')
        if not np.isfinite(c.serialized_kb):violations.append('serialized model size unavailable')
        if s.max_latency_ms is not None and c.latency_ms>s.max_latency_ms:
            violations.append(f'batch latency {c.latency_ms:.5g} > {s.max_latency_ms:g} ms/row')
        if s.max_model_kb is not None and c.serialized_kb>s.max_model_kb:
            violations.append(f'model size {c.serialized_kb:.4g} > {s.max_model_kb:g} KiB')
        if s.max_training_seconds is not None and c.train_s>s.max_training_seconds:
            violations.append(f'training time {c.train_s:.4g} > {s.max_training_seconds:g} seconds')
        if s.task=='regression' and s.max_validation_error is not None and c.val_error>s.max_validation_error:
            violations.append(f'validation RMSE {c.val_error:.4g} > {s.max_validation_error:g}')
        if s.task=='classification' and s.min_accuracy is not None and self.details[id(c)]['validation_metrics']['accuracy']<s.min_accuracy:
            violations.append(f"validation accuracy {self.details[id(c)]['validation_metrics']['accuracy']:.4g} < {s.min_accuracy:g}")
        if s.task=='classification':
            for name in ('sensitivity','specificity'):
                limit=getattr(s,'min_'+name)
                score=self.details[id(c)]['validation_metrics'].get(name,float('nan'))
                if limit is not None and (not np.isfinite(score) or score<limit):
                    violations.append(f'validation {name} {score:.4g} < {limit:g} or undefined')
        if s.task=='classification' and s.min_balanced_accuracy is not None and self.details[id(c)]['validation_metrics']['balanced_accuracy']<s.min_balanced_accuracy:
            violations.append(f"balanced accuracy {self.details[id(c)]['validation_metrics']['balanced_accuracy']:.4g} < {s.min_balanced_accuracy:g}")
        return violations

    def _select(self):
        if self.s.selection_policy not in ('fastest_near_best','smallest_near_best','best_accuracy'):
            raise ValueError(f'Unknown selection policy: {self.s.selection_policy}')
        feasible=[c for c in self.candidates if not self._reasons(c)]
        pareto=[c for c in self.candidates if not any(self._dominates(d,c)
                                                    for d in self.candidates if d is not c)]
        if not feasible:
            # Diagnostic reference only, not presented as a satisfying recommendation.
            self.selection_status='NO_FEASIBLE_MODEL'
            ranked=[c for c in self.candidates if np.isfinite(c.val_error)]
            if not ranked:raise RuntimeError('All candidates produced invalid validation scores')
            return min(ranked,key=lambda c:c.val_error),pareto,feasible
        best=min(c.val_error for c in feasible)
        threshold=best*(1+self.s.error_tolerance)+1e-8
        near=[c for c in feasible if c.val_error<=threshold]
        if self.s.selection_policy=='fastest_near_best':
            selected=min(near,key=lambda c:(c.latency_ms,c.serialized_kb,c.val_error))
        elif self.s.selection_policy=='smallest_near_best':
            selected=min(near,key=lambda c:(c.serialized_kb,c.latency_ms,c.val_error))
        else:
            selected=min(feasible,key=lambda c:(c.val_error,c.latency_ms,c.serialized_kb))
        self.selection_status='FEASIBLE_MODEL_SELECTED'
        return selected,pareto,feasible

    def fit(self,X,y,groups=None,ground_truth=None,feature_columns=None,formula=None):
        X=np.asarray(X,dtype=float)
        if self.s.validation_fraction<=0 or self.s.test_fraction<=0 or self.s.validation_fraction+self.s.test_fraction>=.8:
            raise ValueError('Validation/test fractions must be positive and leave at least 20% for training')
        if self.s.error_tolerance<0:raise ValueError('error_tolerance cannot be negative')
        if self.s.task!='classification' and (self.s.min_sensitivity is not None or self.s.min_specificity is not None):
            raise ValueError('Sensitivity and specificity requirements apply only to classification')
        if (self.s.min_sensitivity is not None or self.s.min_specificity is not None) and self.s.positive_label is None:
            raise ValueError('Provide positive_label for sensitivity/specificity requirements')
        for name in ('min_sensitivity','min_specificity'):
            v=getattr(self.s,name)
            if v is not None and not 0<=v<=1: raise ValueError(f'{name} must be in [0,1]')
        if self.s.min_accuracy is not None and not 0<=self.s.min_accuracy<=1:
            raise ValueError('min_accuracy must be in [0,1]')
        if self.s.min_balanced_accuracy is not None and not 0<=self.s.min_balanced_accuracy<=1:
            raise ValueError('min_balanced_accuracy must be in [0,1]')
        if len(X)>self.s.max_rows:raise ValueError(f'Dataset exceeds configured row limit ({self.s.max_rows}).')
        if X.ndim!=2 or X.shape[1]<1:raise ValueError('At least one numeric feature column is required')
        if ground_truth is not None:
            truth=np.asarray(ground_truth,dtype=float)
            if truth.shape!=(len(X),) or not np.isfinite(truth).all():
                raise ValueError('Ground truth must be one finite numerical value per row')
            if self.s.task!='regression':
                raise ValueError('Noiseless ground-truth target comparison is for regression only')
        if feature_columns is not None and len(feature_columns)!=X.shape[1]:
            raise ValueError('Feature name count does not match input columns')
        self.candidate_scoring_profiling_wall_s_=0.
        self.details={};self.ground_truth_formula=formula
        self.columns=feature_columns or [f'x{i}' for i in range(X.shape[1])]
        super().fit(X,y,groups=groups)
        tr,va,te=(self.split_indices_[key] for key in ('train','validation','test'))
        self.splits={'train_rows':len(tr),'validation_rows':len(va),'test_rows':len(te),
           'group_independent':groups is not None,'seed':self.s.seed,
           'split_strategy':self.s.split_strategy,'embargo_rows':self.s.embargo_rows,
           'scoring_unit':'row (not patient aggregate)',
           'group_split_attempts':getattr(self,'group_split_attempts_',None),
           'group_warning':'Group membership supplied by user; independence depends on correct identifiers.' if groups is not None else 'No groups supplied; independent rows assumed.'}
        self.X_validation_=X[va]
        self.y_test_=np.asarray(y)[te]
        self.X_test_=X[te]
        self.truth_test_=truth[te] if ground_truth is not None else None
        self.test_metrics_=metrics_for(self.s.task,self.y_test_,self.test_predictions_,getattr(self,'positive_label_',None))
        self.test_intervals_={'status':'not applicable'}
        if self.s.task=='classification':
            test_groups=np.asarray(groups)[te] if groups is not None else None
            if test_groups is not None and len(np.unique(test_groups))<len(test_groups):
                self.test_intervals_={'status':'not provided: multiple rows per group; row-level independence does not hold'}
            else:
                from scipy.stats import binomtest
                def interval(mask):
                    total=int(np.sum(mask)); correct=int(np.sum((self.test_predictions_==self.y_test_)&mask))
                    if total==0:return None
                    ci=binomtest(correct,total).proportion_ci(confidence_level=.95,method='wilson')
                    return {'correct':correct,'total':total,'lower':float(ci.low),'upper':float(ci.high)}
                self.test_intervals_={'status':'95% Wilson intervals; assumes independent test rows',
                    'accuracy':interval(np.ones(len(te),dtype=bool))}
                if getattr(self,'positive_label_',None) is not None:
                    pos=self.y_test_==self.positive_label_
                    self.test_intervals_['sensitivity']=interval(pos)
                    self.test_intervals_['specificity']=interval(~pos)
        if self.truth_test_ is not None:
            self.test_metrics_['rmse_vs_noiseless_truth']=float(np.sqrt(mean_squared_error(self.truth_test_,self.test_predictions_)))
            self.test_metrics_['mae_vs_noiseless_truth']=float(mean_absolute_error(self.truth_test_,self.test_predictions_))
            self.test_metrics_['data_noise_rmse']=float(np.sqrt(mean_squared_error(self.truth_test_,self.y_test_)))
        self.best_validation_error_=min(c.val_error for c in self.candidates)
        self.pareto_count_=len(self.pareto_)
        self.test_audit=None
        if self.s.audit_all_test_models:
            records=[]
            for c in self.candidates:
                try:
                    pred=c.estimator.predict(X[te])
                    score=self._scores(self.y_test_,pred)[0]
                    records.append({'candidate':c.label,'backend':c.backend,'view':c.view,'post_selection_test_error':score})
                except Exception as exc:
                    records.append({'candidate':c.label,'backend':c.backend,'view':c.view,'post_selection_test_error':np.nan,'problem':str(exc)})
            self.test_audit=pd.DataFrame(records)
        return self

    def candidate_table(self):
        records=[]
        for i,c in enumerate(self.candidates):
            det=self.details.get(id(c),{})
            lat=det.get('latency',{})
            comp=det.get('complexity',{})
            vmetrics=det.get('validation_metrics',{})
            why=self._reasons(c)
            records.append({'id':i+1,'selected':c is self.selected_,'pareto':any(c is p for p in self.pareto_),
                'feasible':len(why)==0,'violations':'; '.join(why),
                'label':c.label,'backend':c.backend,'view':c.view,
                'validation_error':c.val_error,'validation_secondary':c.val_secondary,
                'validation_accuracy':vmetrics.get('accuracy',float('nan')),
                'validation_precision_macro':vmetrics.get('precision_macro',float('nan')),
                'validation_f1_macro':vmetrics.get('f1_macro',float('nan')),
                'validation_r2':vmetrics.get('r2',float('nan')),
                'validation_mae':vmetrics.get('mae',float('nan')),
                'balanced_accuracy':vmetrics.get('balanced_accuracy',np.nan),
                'validation_sensitivity':vmetrics.get('sensitivity',np.nan),
                'validation_specificity':vmetrics.get('specificity',np.nan),
                'batch_ms_per_row':c.latency_ms,
                'single_p50_ms':lat.get('single_p50_ms',float('nan')),
                'single_p95_ms':lat.get('single_p95_ms',float('nan')),
                'batch_p95_ms':lat.get('batch_p95_ms',float('nan')),
                'model_kib':c.serialized_kb,'structural_complexity_proxy':c.complexity_proxy,
                'inference_big_o':comp.get('predict_total_big_o_per_sample','unknown'),
                'training_big_o':comp.get('model_train_big_o','unknown'),
                'train_seconds':c.train_s,'train_peak_rss_mb':det.get('train_peak_rss_mb',float('nan')),
                'train_rss_increase_mb':det.get('train_rss_increase_mb',float('nan')),
                'model_config':det.get('configuration',''),'equation':c.equation or '',
                'tuning_details':c.notes})
        return pd.DataFrame(records)

    def model_details(self):
        return [{'label':c.label,'backend':c.backend,'view':c.view,
                 'complexity':self.details[id(c)]['complexity'],
                 'configuration':self.details[id(c)]['configuration'],
                 'latency':self.details[id(c)]['latency'],
                 'validation_metrics':self.details[id(c)]['validation_metrics']}
                for c in self.candidates]

    def summary(self):
        result=super().summary()
        result.update(selection_status=self.selection_status,
            selected_violations=self._reasons(self.selected_),
            selection_policy=self.s.selection_policy,
            n_feasible=len(self.feasible_),
            accuracy_slack_relative=self.s.error_tolerance,
            requirements={k:getattr(self.s,k) for k in
             ('max_validation_error','min_balanced_accuracy','min_accuracy','min_sensitivity','min_specificity','max_latency_ms','max_model_kb','max_training_seconds')},
            test_metrics=getattr(self,'test_metrics_',None),
            test_confidence_intervals=getattr(self,'test_intervals_',None),
            splits=getattr(self,'splits',None),
            ground_truth_formula=self.ground_truth_formula,
            selected_complexity=self.details[id(self.selected_)]['complexity'],
            selected_latency=self.details[id(self.selected_)]['latency'],
            selected_configuration=self.details[id(self.selected_)]['configuration'],
            best_validation_error=min(c.val_error for c in self.candidates),
            candidate_failures_and_skips=self.errors,
            test_goal_met=(None if self.s.min_accuracy is None or self.s.task!='classification' else self.test_metrics_['accuracy']>=self.s.min_accuracy),
            test_requirement_results=({name:{'required':limit,'observed':self.test_metrics_.get(name),
                'point_estimate_passed':bool(np.isfinite(self.test_metrics_.get(name,float('nan'))) and self.test_metrics_.get(name)>=limit)}
                for name,limit in (('accuracy',self.s.min_accuracy),('balanced_accuracy',self.s.min_balanced_accuracy),
                    ('sensitivity',self.s.min_sensitivity),('specificity',self.s.min_specificity)) if limit is not None}
                if self.s.task=='classification' else {}))
        return result

    def save(self,folder):
        folder=super().save(folder)
        (folder/'feature_columns.json').write_text(json.dumps(self.columns,indent=2))
        candidate_table=self.candidate_table()
        candidate_table.to_csv(folder/'candidate_comparison.csv',index=False)
        from .rankings import candidate_rankings
        candidate_rankings(candidate_table).to_csv(folder/'separate_candidate_rankings.csv',index=False)
        (folder/'complexity_analysis.json').write_text(json.dumps(self.model_details(),indent=2,default=str),encoding='utf-8')
        (folder/'summary.json').write_text(json.dumps(self.summary(),indent=2,default=str),encoding='utf-8')
        if self.test_audit is not None:
            self.test_audit.to_csv(folder/'POST_SELECTION_test_audit.csv',index=False)
        if self.s.task=='regression' and self.truth_test_ is not None:
            pd.DataFrame({'truth_noisy':self.y_test_,'truth_noiseless':self.truth_test_,
                 'prediction':self.test_predictions_}).to_csv(folder/'test_vs_ground_truth.csv',index=False)
        if self.s.task=='classification':
            labels=np.unique(np.concatenate([self.y_test_,self.test_predictions_]))
            pd.DataFrame(confusion_matrix(self.y_test_,self.test_predictions_,labels=labels),
                         index=[f'true_{x}' for x in labels],
                         columns=[f'pred_{x}' for x in labels]).to_csv(folder/'test_confusion_matrix.csv')
        scaling=latency_scale(self.selected_.estimator,self.X_validation_)
        pd.DataFrame(scaling).to_csv(folder/'selected_latency_scaling.csv',index=False)
        (folder/'README_METRICS.md').write_text('''# Understanding the benchmark numbers

- **Validation** controls selection. **Test** is used only after selection (and the optional all-candidate post-selection audit is explicitly NOT used for selection).
- `validation_error`: regression RMSE, or 1 minus the requested classification objective (lower is better); see summary.json.
- `batch_ms_per_row`: measured median batched inference wall-time / batch size, including preprocessing; **not single-sample latency**. Single p50/p95 is provided separately. Low values are noisy and hardware-dependent.
- `model_kib`: serialized model bytes / 1024; **not RAM usage**.
- `train_peak_rss_mb`: approximate sampled *process + descendants* RSS during backend training; it may miss spikes and double-count shared memory. It is not peak device RAM. Rows from the same backend search share a measurement.
- `structural_complexity_proxy`: coefficients / tree nodes / symbolic nodes, depending on family. **Never directly compare across families**.
- `train_seconds`: adaptive finalists show full shared Optuna search time plus their refit time; do NOT sum across finalists. FLAML/PySR also include backend search.
- `adaptive_tuning_trials.csv`: training-only optimization evaluations, including sampled hyperparameter configurations and inner scores.
- `inference_big_o` and `training_big_o`: conditional theoretical growth based on recognized algorithms and feature transforms, not measured speed. `unknown` means no defensible general formula is offered. Big-O of AutoML hyperparameter search is budget/space-dependent.
- `selected_latency_scaling.csv`: empirical batch-size sweep, not proof of asymptotic complexity.
- `ground_truth`: noiseless target used exclusively for post-selection diagnostic errors; not given to training, preprocessing, model selection, or hyperparameter optimization.
- `NO_FEASIBLE_MODEL`: selected candidate is only a diagnostic reference and **does not meet requested requirements**.
- The tool neither verifies clinical safety nor guarantees deployment behavior; profile on the deployment hardware.
''',encoding='utf-8')
        return folder


def metrics_for(task,y,pred,positive_label=None):
    if task=='regression':
        return {'rmse':float(np.sqrt(mean_squared_error(y,pred))),
            'mae':float(mean_absolute_error(y,pred)),
            'r2':float(r2_score(y,pred)) if len(y)>1 else float('nan')}
    result={'accuracy':float(accuracy_score(y,pred)),
            'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
            'precision_macro':float(precision_score(y,pred,average='macro',zero_division=0)),
            'recall_macro':float(recall_score(y,pred,average='macro',zero_division=0)),
            'f1_macro':float(f1_score(y,pred,average='macro',zero_division=0))}
    if positive_label is not None:
        y=np.asarray(y);pred=np.asarray(pred)
        positive=y==positive_label;negative=~positive
        result['sensitivity']=float(np.mean(pred[positive]==y[positive])) if np.any(positive) else float('nan')
        result['specificity']=float(np.mean(pred[negative]==y[negative])) if np.any(negative) else float('nan')
        result['positive_label']=str(positive_label)
    return result
