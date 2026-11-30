"""Run one allowlisted synthetic development job through the real CeSR engine."""
import argparse,json
from pathlib import Path
import pandas as pd
from sklearn.datasets import make_classification
from paretosignal.automl.contracts import SearchSettings,TaskSpec
from paretosignal.automl.engine import AutoML


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    spec=json.loads(a.job.read_text());d=spec['dataset']
    X,y=make_classification(n_samples=d['rows'],n_features=d['features'],n_informative=4,n_redundant=0,class_sep=1.1,random_state=d['generator_seed'])
    X=pd.DataFrame(X,columns=[f'x{i}' for i in range(d['features'])])
    settings=SearchSettings(time_budget_s=spec['budget_s'],trial_timeout_s=min(8,spec['budget_s']),max_trials=7,shortlist_size=5,finalists=3,folds=2,seed=spec['seed'],threads_per_trial=spec['threads'],symbolic='off',signal_backends=False,ensemble=False,experience_mode='read_write',experience_path=str(a.out/'experience.sqlite3'),lineage_id=d['catalogue_id'],candidate_ids=['classification.tabular.raw.logistic','classification.tabular.raw.decision_tree','classification.tabular.raw.gaussian_nb'])
    engine=AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),settings).fit(X,y)
    import numpy as np
    from paretosignal.automl.artifacts import load_bundle
    engine.save(a.out/'model')
    if not np.array_equal(engine.predict(X),load_bundle(a.out/'model').predict(X)):
        raise RuntimeError('Export prediction verification failed')
    report={'job_type':'synthetic_development','catalogue_id':d['catalogue_id'],'seed':spec['seed'],'budget_s':spec['budget_s'],'source_digest':spec['source_digest'],
            'training_cv_accuracy':engine.report_['validation_score'],'selected':engine.report_['selected_pipeline']['id'],'search_elapsed_s':engine.report_['search']['elapsed_s'],
            'trials':engine.report_['search']['n_trials'],'model_export_verified':True,'independent_test_used':False}
    (a.out/'receipt.json').write_text(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
