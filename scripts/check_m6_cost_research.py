"""Evaluate inactive runtime/completion diagnostics on local training experience."""
import argparse
import hashlib
import json
from pathlib import Path

from paretosignal.automl import TaskSpec
from paretosignal.automl.experience import ExperienceStore,digest
from paretosignal.automl.experience_identity import environment_identity
from paretosignal.automl.meta_cost_research import grouped_cost_diagnostic,project_costs


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--experience',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--exclude-lineage',action='append',default=[])
    parser.add_argument('--exclude-fingerprint',action='append',default=[])
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    snapshot=args.out/'experience_snapshot.sqlite3'
    source=ExperienceStore(args.experience,read_only=True)
    try:source.backup(snapshot)
    finally:source.close()
    snapshot_sha=sha(snapshot);environment,registry=environment_identity()
    store=ExperienceStore(snapshot,read_only=True)
    try:
        task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
        records=project_costs(store,task,folds=3,environment=environment,
            excluded_lineages=args.exclude_lineage,excluded_fingerprints=args.exclude_fingerprint)
    finally:store.close()
    result=grouped_cost_diagnostic(records)
    result.update(snapshot_sha256=snapshot_sha,projection_sha256=digest(records),
        environment_digest=environment,registry_digest=registry,task='classification',metric='accuracy',
        diagnostic_script_sha256=sha(Path(__file__)),
        diagnostic_module_sha256=sha(Path(__file__).resolve().parents[1]/'paretosignal'/'automl'/'meta_cost_research.py'),
        split='iid',folds_per_source=3,independent_test_used=False,
        protected_lineage_exclusions=len(args.exclude_lineage),protected_fingerprint_exclusions=len(args.exclude_fingerprint),
        observed_timeouts=sum(o['status']=='timeout' for r in records for o in r['observations']))
    if sha(snapshot)!=snapshot_sha:raise ValueError('Frozen snapshot changed')
    (args.out/'receipt.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'source_lineages':result['source_lineages'],'timeouts':result['observed_timeouts'],
        'activated':result['activated'],'receipt':str(args.out/'receipt.json')}))


if __name__=='__main__':main()
