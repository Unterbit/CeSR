"""Run a bounded, synthetic-only nested ensemble worker development check."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import joblib
    import numpy as np
    from sklearn.datasets import make_classification
    from paretosignal.automl.registry import list_pipelines
    from paretosignal.automl.resources import BoundedWorker
    from paretosignal.automl.nested_ensemble import audit_nested_evidence, audit_refit_evidence
    from paretosignal.automl.validation import make_splits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, help='New directory for a sanitized synthetic receipt')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    X,y = make_classification(n_samples=120,n_features=5,n_informative=4,n_redundant=0,random_state=21)
    pairs,_ = make_splits(y,'classification',split='iid',folds=3,seed=42)
    registry = {spec.id:spec for spec in list_pipelines()}
    ids = ['classification.tabular.raw.logistic','classification.tabular.raw.decision_tree']
    members = [{'spec':registry[ident].to_dict(),'params':{},'seed':42} for ident in ids]
    with tempfile.TemporaryDirectory(prefix='nested-ensemble-',dir=out) as temp:
        path=Path(temp)/'data.joblib'
        data={'X':X,'y':y,'task':'classification','metric':'accuracy','n_classes':2,
              'positive_index':1,'split':'iid','splits':pairs}
        request={'op':'confirm_frozen_ensemble','members':members,'inner_folds':3,'seed':42}
        joblib.dump(data,path)
        with BoundedWorker(path,memory_limit_mb=2048,threads=1) as worker:
            result=worker.run(request,timeout_s=45)
            if result['status'] != 'complete':
                raise RuntimeError('Nested ensemble check failed: '+str(result.get('error')))
            refit_request={**request,'op':'refit_frozen_ensemble','model_path':str(Path(temp)/'ensemble.joblib')}
            refit=worker.run(refit_request,timeout_s=45)
        if refit['status'] != 'complete':
            raise RuntimeError('Ensemble refit failed: '+str(refit.get('error')))
        refit_audit=audit_refit_evidence(refit,refit_request,data)
        if refit_audit['status'] != 'verified':
            raise RuntimeError('Refit recorded evidence could not be verified: '+refit_audit['reason'])
        if refit['recipe_policy_sha256'] != result['recipe_policy_sha256']:
            raise RuntimeError('Confirmation and refit use different frozen recipes or policies.')
        model=joblib.load(refit['model_path'])
        predictions=model.predict(X)
        probabilities=model.predict_proba(X)
        if len(predictions) != len(y) or not np.allclose(probabilities.sum(axis=1),1):
            raise RuntimeError('Reloaded ensemble did not produce valid predictions.')
    if result['status'] != 'complete':
        raise RuntimeError('Nested ensemble check failed: '+str(result.get('error')))
    audit=audit_nested_evidence(result,request,data)
    if audit['status'] != 'verified':
        raise RuntimeError('Nested ensemble recorded evidence could not be verified: '+audit['reason'])
    receipt={'kind':'synthetic_nested_ensemble_development','data':'generated classification training data; no held-out TEST',
             'rows':len(y),'seed':21,'metric':'accuracy','outer_folds':3,'inner_folds':3,
             'member_ids':ids,'weight_selection':result['weight_selection'],
             'recipe_policy_sha256':result['recipe_policy_sha256'],
             'recorded_evidence_audit':audit,
             'fold_scores':[row['score'] for row in result['folds']],
             'fold_weights':[row['weights'] for row in result['folds']],
             'inner_member_fits':sum(row['inner_member_fits'] for row in result['folds']),
             'outer_member_refits':sum(row['outer_member_refits'] for row in result['folds']),
             'full_train_refit':{'weights':refit['weights'],'inner_member_fits':refit['inner_member_fits'],
                 'full_member_refits':refit['full_member_refits'],'export_verified':refit['export_verified'],
                 'reloaded_predictions':len(predictions),'recorded_evidence_audit':refit_audit,
                 'elapsed_s':refit['elapsed_s'],'peak_rss_mb':refit['peak_rss_mb']},
             'mean_fold_score':result['score'],'elapsed_s':result['elapsed_s'],
             'peak_rss_mb':result['peak_rss_mb'],'threads':1,'timeout_s':45,
             'limitation':'Frozen-recipe training-only confirmation and isolated refit; no comparison, independent test or search integration.'}
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt,indent=2))


if __name__ == '__main__':
    main()
