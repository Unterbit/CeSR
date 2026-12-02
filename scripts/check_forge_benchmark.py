"""Real local synthetic smoke run of Forge's matched-history benchmark."""
import argparse,contextlib,hashlib,io,json,base64
from datetime import datetime,timedelta,timezone
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding,PublicFormat
from paretosignal.collective.contracts import CATALOGUE_DIGEST
from paretosignal.cortex.packages import make_package
from pathlib import Path
import numpy as np
from sklearn.datasets import make_classification
from paretosignal.automl import AutoML,SearchSettings,TaskSpec
from paretosignal.automl.experience import ExperienceStore
from forge.cli import main as forge

def invoke(args):
    out=io.StringIO()
    with contextlib.redirect_stdout(out): status=forge(args)
    result=json.loads(out.getvalue())
    if status:raise RuntimeError(str(result))
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    X,y=make_classification(n_samples=120,n_features=6,n_informative=4,random_state=211)
    prior=a.out/'prior.sqlite3'
    cfg=SearchSettings(time_budget_s=20,trial_timeout_s=6,max_trials=6,shortlist_size=5,folds=3,threads_per_trial=1,ensemble=False,symbolic='off',signal_backends=False,experience_mode='read_write',experience_path=str(prior),lineage_id='synthetic.prior',experimental_models=True)
    m=AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),cfg).fit(X,y)
    snapshot=a.out/'prior_snapshot.sqlite3';store=ExperienceStore(prior,read_only=True)
    try:store.backup(snapshot)
    finally:store.close()
    X,y=make_classification(n_samples=140,n_features=6,n_informative=4,random_state=319)
    train=a.out/'train.npz';test=a.out/'test.npz';np.savez(train,X=X[:100],y=y[:100]);np.savez(test,X=X[100:],y=y[100:])
    h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    manifest={'format':1,'excluded_lineages':['synthetic.related-protected'],'datasets':[{'name':'synthetic_check','task':'classification','metric':'accuracy','input_kind':'tabular','split':'iid','lineage_id':'synthetic.eval','evidence_class':'synthetic_development','evaluation_unit':'iid_rows','train':{'path':str(train.resolve()),'sha256':h(train)},'test':{'path':str(test.resolve()),'sha256':h(test)}}]}
    key=Ed25519PrivateKey.generate();pub=key.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw)
    policy={'format':1,'type':'empirical_v1','feature_schema':1,'registry_digest':CATALOGUE_DIGEST,
      'groups':[{'task':'classification','input_kind':'tabular','metric':'accuracy','split':'iid','folds':3,
                 'lineages':[{'catalogue_id':'dev.synthetic.001','profile':{'rows_log2_bin':7,'features_log2_bin':3,'missing_bin':0,'imbalance_bin':0},
                              'pipelines':[{'pipeline_id':'classification.tabular.raw.logistic','rank':80.,'runtime_s':1.,'params':{'C':1.,'class_weight':None,'scaler':'standard'}}]}]}],
      'source_counts':{'installations':1,'public_lineages':1,'events':1}}
    package=a.out/'fixture_policy.json';package.write_bytes(make_package(policy,key,sequence=1,key_id='fixture',expires_at=(datetime.now(timezone.utc)+timedelta(days=1)).isoformat()))
    keys=a.out/'fixture_keys.json';keys.write_text(json.dumps({'fixture':base64.b64encode(pub).decode()}),encoding='utf-8')
    path=a.out/'manifest.json';path.write_text(json.dumps(manifest),encoding='utf-8');study=a.out/'study'
    registered=invoke(['benchmark-register','--manifest',str(path),'--experience',str(snapshot),'--out',str(study),'--budget','25','--max-trials','6','--folds','3','--experimental-models','--cortex-package',str(package),'--cortex-keys',str(keys)])
    trained=invoke(['study-train','--out',str(study)]);sealed=invoke(['study-seal','--out',str(study)]);evaluated=invoke(['study-evaluate','--out',str(study)]);comp=invoke(['benchmark-summary','--out',str(study)])
    result={'registered':registered,'trained':trained,'sealed':sealed,'evaluated_outcomes':evaluated['completed_outcomes'],'comparison':comp,'prior_training_cv':m.report_['validation_score'],'scope':'synthetic workflow only; manually constructed test policy, shared generator and one seed; no independent benefit claim'}
    (a.out/'smoke_receipt.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
