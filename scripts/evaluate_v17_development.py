"""Development-only predeclared synthetic v16/v17 frozen comparison."""
from pathlib import Path
import os,sys,json,subprocess,hashlib,argparse,tomllib

def main():
    import pandas as pd
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    parser=argparse.ArgumentParser(description='Reproducible synthetic development comparison; not a final benchmark.')
    parser.add_argument('--baseline',type=Path,required=True,help='Extracted original CeSR v0.16 application directory')
    parser.add_argument('--output',type=Path,required=True,help='New output directory')
    args=parser.parse_args()
    repo=Path(__file__).resolve().parents[1];baseline=args.baseline.resolve();out=args.output.resolve()
    version=tomllib.loads((baseline/'pyproject.toml').read_text())['project']
    if version.get('name')!='cesr-workbench' or version.get('version')!='0.16.0':raise ValueError('Baseline must be CeSR v0.16.0')
    if out.is_relative_to(repo) or out.is_relative_to(baseline):raise ValueError('Output must be outside both source trees')
    out.mkdir(parents=True,exist_ok=False);sys.path.insert(0,str(repo))
    from paretosignal.automl import audit_protocol as protocol
    X,y=make_classification(n_samples=240,n_features=6,n_informative=4,n_redundant=0,class_sep=.9,flip_y=.05,random_state=125)
    ix,jx=train_test_split(list(range(len(y))),test_size=.25,stratify=y,random_state=7)
    df=pd.DataFrame(X,columns=[f'x{i}' for i in range(6)]);df['label']=y
    train=out/'train.csv';test=out/'test.csv';df.iloc[ix].to_csv(train,index=False);df.iloc[jx].to_csv(test,index=False)
    setup={'development_only':True,'generator_seed':125,'split_seed':7,'n_train':len(ix),'n_test':len(jx),'budget_s':20,'max_trials':8,'folds':2,'seed':42,'source_lineage':'dev-prior','evaluation_lineage':'dev-evaluation','train_sha256':protocol.file_hash(train),'test_sha256':protocol.file_hash(test)}
    (out/'preregistered_setup.json').write_text(json.dumps(setup,indent=2))
    env=os.environ.copy()
    if env.get('PYTHONPATH'):
        env['PYTHONPATH']=os.pathsep.join(str(Path(part).resolve()) for part in env['PYTHONPATH'].split(os.pathsep) if part)
    common=['--task','classification','--input-kind','tabular','--split','iid','--metric','accuracy','--goal','predict label','--budget','20','--max-trials','8','--shortlist','4','--finalists','2','--folds','2','--trial-timeout','8','--memory-mb','2048','--threads','1','--seed','42','--symbolic','off','--no-ensemble','--no-signal-backends']
    prior_db=out/'experience.sqlite3'
    cmd=[sys.executable,'-m','paretosignal.automl.cli','train','--data',str(repo/'reports/v17_development/dev_classification.csv'),'--target','label','--out',str(out/'source'),*common,'--experience-mode','read_write','--experience-path',str(prior_db),'--lineage-id','dev-prior']
    with (out/'source.log').open('w') as f:subprocess.run(cmd,cwd=repo,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    cmd=[sys.executable,'-m','paretosignal.automl.cli','train','--data',str(train),'--target','label','--out',str(out/'v16'),*common]
    with (out/'v16_train.log').open('w') as f:subprocess.run(cmd,cwd=baseline,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    config={'name':'Synthetic development frozen arms','datasets':[{'name':'synthetic_125','task':'classification','metric':'accuracy','input_kind':'tabular','target':'label','split':'iid','lineage_id':'dev-evaluation','evidence_class':'synthetic_development','evaluation_unit':'iid_rows','train':{'path':str(train),'sha256':setup['train_sha256']},'test':{'path':str(test),'sha256':setup['test_sha256']}}],
     'variants':[{'name':'cold','role':'blind_search','settings':{'time_budget_s':20.,'trial_timeout_s':8.,'max_trials':8,'shortlist_size':4,'finalists':2,'folds':2,'ensemble':False,'symbolic':'off','signal_backends':False}},
                 {'name':'neighbor','role':'blind_search','settings':{'time_budget_s':20.,'trial_timeout_s':8.,'max_trials':8,'shortlist_size':4,'finalists':2,'folds':2,'ensemble':False,'symbolic':'off','signal_backends':False,'experience_mode':'read','meta_routing':'neighbors'}}],
     'seeds':[42],'experience_snapshot':{'path':str(prior_db)}}
    study=out/'study';plan=protocol.register(config,study,repo=repo)
    original=Path.open
    def guard(self,*args,**kwargs):
     if self.resolve()==test.resolve():raise RuntimeError('Test bytes opened during registered training')
     return original(self,*args,**kwargs)
    Path.open=guard
    try:receipts=protocol.train_registered(study)
    finally:Path.open=original
    if any(r['status']!='complete' for r in receipts):raise RuntimeError('Training failed: '+str([(r['run_id'],r.get('error')) for r in receipts]))
    seal=protocol.seal(study)
    v16_files={p.relative_to(out/'v16/model').as_posix():protocol.file_hash(p) for p in sorted((out/'v16/model').rglob('*')) if p.is_file()}
    (out/'v16_seal.json').write_text(json.dumps({'model_files':v16_files,'test_opened_during_training':False,'audit_seal':seal['seal_sha256']},indent=2))
    snapshot=study/'experience_snapshot.sqlite3';before=protocol.file_hash(snapshot);live_before=protocol.file_hash(prior_db)
    summary=protocol.evaluate_registered(study)
    cmd=[sys.executable,'-m','paretosignal.automl.cli','score','--model',str(out/'v16/model'),'--data',str(test),'--target','label','--out',str(out/'v16_score.json')]
    with (out/'v16_score.log').open('w') as f:subprocess.run(cmd,cwd=baseline,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    assert before==protocol.file_hash(snapshot) and live_before==protocol.file_hash(prior_db)
    assert all(protocol.file_hash(out/'v16/model'/p)==sha for p,sha in v16_files.items())
    print('snapshot_sha256',before,'live_sha256',live_before,flush=True)
    for job in plan['jobs']:
     p=study/'runs'/job['run_id'];r=json.loads((p/'training_receipt.json').read_text());e=json.loads((p/'evaluation.json').read_text());report=json.loads((p/'bundle/report.json').read_text());print(json.dumps({'arm':job['variant'],'selected':r['selected_pipeline']['pipeline_id'],'cv':r['selection_score'],'test':e['score'],'elapsed':report['search']['elapsed_s'],'trials':report['search']['n_trials'],'transfer_lineages':report.get('experience',{}).get('transfer_lineages'),'status':e['status']}),flush=True)
    v16=json.loads((out/'v16/training_result.json').read_text())['report']; score=json.loads((out/'v16_score.json').read_text());print(json.dumps({'arm':'v16','selected':v16['selected_pipeline']['pipeline_id'],'cv':v16['validation_score'],'test':score.get('evaluation',{}).get('metrics',{}).get('accuracy'),'elapsed':v16['search']['elapsed_s'],'trials':v16['search']['n_trials']}),flush=True)

if __name__ == "__main__":
    main()
