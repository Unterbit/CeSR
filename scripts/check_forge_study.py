"""Synthetic-only smoke check for the Forge registered-study commands."""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from forge.cli import main as forge


def invoke(args):
    output=io.StringIO()
    with contextlib.redirect_stdout(output):
        status=forge(args)
    result=json.loads(output.getvalue())
    if status:raise ValueError(f'Forge study command failed: {result}')
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(42);X=rng.normal(size=(90,3));y=2*X[:,0]-3*X[:,1]+rng.normal(scale=.1,size=90)
    train=args.out/'train.npz';test=args.out/'test.npz'
    np.savez(train,X=X[:70],y=y[:70]);np.savez(test,X=X[70:],y=y[70:])
    def file_hash(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    common={'time_budget_s':25.,'trial_timeout_s':8.,'max_trials':4,'shortlist_size':3,
            'finalists':1,'folds':2,'threads_per_trial':1,'ensemble':False,'symbolic':'off','signal_backends':False}
    config={'name':'Forge synthetic workflow check','datasets':[{'name':'fixture','task':'regression','metric':'rmse',
        'input_kind':'tabular','split':'iid','lineage_id':'fixture-forge-study','evidence_class':'synthetic_development',
        'evaluation_unit':'iid_rows','train':{'path':str(train.resolve()),'sha256':file_hash(train)},
        'test':{'path':str(test.resolve()),'sha256':file_hash(test)}}],
        'variants':[{'name':'coverage','role':'blind_search','settings':{**common,'search_policy':'coverage_first'}},
                    {'name':'adaptive','role':'blind_search','settings':{**common,'search_policy':'adaptive_multifidelity'}}],
        'seeds':[42]}
    config_path=args.out/'config.json';config_path.write_text(json.dumps(config,indent=2),encoding='utf-8')
    study=args.out/'study'
    registered=invoke(['study-register','--config',str(config_path),'--out',str(study)])
    trained=invoke(['study-train','--out',str(study)])
    if any(row['status']!='complete' for row in trained['runs']):raise ValueError('A synthetic study arm failed')
    sealed=invoke(['study-seal','--out',str(study)])
    evaluated=invoke(['study-evaluate','--out',str(study)])
    if evaluated['completed_outcomes']!=registered['registered_runs']:raise ValueError('Incomplete study coverage')
    result={'kind':'forge_synthetic_registered_study','registered_runs':registered['registered_runs'],
        'training_statuses':[row['status'] for row in trained['runs']],'sealed_runs':sealed['runs'],
        'evaluation_outcomes':evaluated['completed_outcomes'],'budget_s_per_run':25,'threads':1,
        'test_boundary':'registered protocol requires sealing before evaluation',
        'limitation':'Synthetic development workflow check; no independent performance claim.'}
    (args.out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':main()
