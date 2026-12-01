"""Run one allowlisted local development job through the real CeSR engine."""
import argparse,hashlib,json
from pathlib import Path
import pandas as pd
from sklearn.datasets import make_classification
from paretosignal.automl.contracts import SearchSettings,TaskSpec
from paretosignal.automl.engine import AutoML


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--job-id');a=p.parse_args()
    from .queue import validate_job, source_digest, job_environment_identity
    spec=validate_job(json.loads(a.job.read_text()))
    from paretosignal.collective.contracts import encode
    job_id=hashlib.sha256(encode(spec)).hexdigest()
    if a.job_id is not None and a.job_id!=job_id:
        raise ValueError('The seed job changed after it was queued')
    if spec['source_digest']!=source_digest() or (spec['environment_digest'],spec['registry_digest'])!=job_environment_identity():
        raise ValueError('The frozen source or environment changed before the seed job started')
    d=spec['dataset']
    from paretosignal.automl.data import dataset_fingerprint
    public=d.get('kind')=='openml_development'
    if public:
        from .openml_seed import read_checked,parse_checked
        X,y=parse_checked(read_checked(a.out.parents[2]/'development-inputs',d['openml_id']),d['openml_id'])
        lineage=d['lineage'];folds=3
    else:
        X,y=make_classification(n_samples=d['rows'],n_features=d['features'],n_informative=4,n_redundant=0,class_sep=1.1,random_state=d['generator_seed'])
        X=pd.DataFrame(X,columns=[f'x{i}' for i in range(d['features'])])
        from paretosignal.collective.public_data import approved_fingerprints
        if dataset_fingerprint(X,y) not in approved_fingerprints(d['catalogue_id']):
            raise ValueError('Generated training data do not match the approved catalogue identity')
        lineage=d['catalogue_id'];folds=2
    fingerprint=dataset_fingerprint(X,y)
    settings=SearchSettings(time_budget_s=spec['budget_s'],trial_timeout_s=min(8,spec['budget_s']),max_trials=7,shortlist_size=5,finalists=3,folds=folds,seed=spec['seed'],threads_per_trial=spec['threads'],symbolic='off',signal_backends=False,ensemble=False,experience_mode='read_write',experience_path=str(a.out/'experience.sqlite3'),lineage_id=lineage,candidate_ids=['classification.tabular.raw.logistic','classification.tabular.raw.decision_tree','classification.tabular.raw.gaussian_nb'])
    engine=AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),settings).fit(X,y)
    if engine.experience_run_id_ is None or engine.report_['experience']['warnings']:
        raise RuntimeError('Development experience recording failed')
    import numpy as np
    from paretosignal.automl.artifacts import load_bundle
    engine.save(a.out/'model')
    if not np.array_equal(engine.predict(X),load_bundle(a.out/'model').predict(X)):
        raise RuntimeError('Export prediction verification failed')
    report={'job_type':'openml_development' if public else 'synthetic_development','job_id':job_id,'seed':spec['seed'],'budget_s':spec['budget_s'],'source_digest':spec['source_digest'],
            'environment_digest':spec['environment_digest'],'registry_digest':spec['registry_digest'],'training_fingerprint':fingerprint,
            'training_cv_accuracy':engine.report_['validation_score'],'selected':engine.report_['selected_pipeline']['id'],'search_elapsed_s':engine.report_['search']['elapsed_s'],
            'trials':engine.report_['search']['n_trials'],'model_export_verified':True,'independent_test_used':False}
    if public:
        from paretosignal.automl.experience import ExperienceStore
        # Leave room for SQLite's temporary journal suffix on Windows.
        frozen=a.out/'ev.db'
        store=ExperienceStore(a.out/'experience.sqlite3',read_only=True)
        try:store.backup(frozen)
        finally:store.close()
        report.update(openml_id=d['openml_id'],lineage=d['lineage'],source_sha256=d['sha256'],
                      experience_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest())
    else:report['catalogue_id']=d['catalogue_id']
    (a.out/'receipt.json').write_text(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
