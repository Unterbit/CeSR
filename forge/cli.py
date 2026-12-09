"""Developer-only Forge: bounded local development jobs and empirical policy fitting."""
from __future__ import annotations
import argparse,json,os,hashlib
from pathlib import Path
from .queue import Queue,validate_manifest,plan_jobs,plan_openml_jobs
from paretosignal.cortex.empirical import fit
from paretosignal.collective.contracts import encode
from paretosignal.automl.audit_protocol import AuditProtocolError


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for name in ('init','enqueue','run','status'):
        q=sub.add_parser(name);q.add_argument('--workspace',required=True,type=Path)
        if name=='enqueue':
            q.add_argument('--manifest',required=True,type=Path);q.add_argument('--budget',type=float,default=20);q.add_argument('--seeds',type=int,default=1);q.add_argument('--threads',type=int,default=1)
            q.add_argument('--max-datasets',type=int);q.add_argument('--exclude-catalogue-id',action='append',default=[])
            q.add_argument('--dry-run',action='store_true',help='Validate and preview without creating or changing a workspace')
        if name=='run':q.add_argument('--max-hours',type=float,required=True);q.add_argument('--max-jobs',type=int,default=20);q.add_argument('--resume',action='store_true')
    valid=sub.add_parser('validate-manifest');valid.add_argument('--manifest',required=True,type=Path)
    public=sub.add_parser('enqueue-openml',help='Queue reviewed local OpenML development inputs; never downloads or contributes')
    public.add_argument('--workspace',required=True,type=Path);public.add_argument('--data',required=True,type=Path)
    public.add_argument('--budget',type=float,default=20);public.add_argument('--seeds',type=int,default=1)
    public.add_argument('--threads',type=int,default=1);public.add_argument('--max-datasets',type=int)
    public.add_argument('--openml-id',type=int,action='append',help='Reviewed dataset ID; repeat to select specific inputs')
    public.add_argument('--exclude-lineage',action='append',default=[]);public.add_argument('--dry-run',action='store_true')
    seed_snapshot=sub.add_parser('snapshot-development',help='Build a local ledger from verified public development jobs')
    seed_snapshot.add_argument('--workspace',required=True,type=Path);seed_snapshot.add_argument('--out',required=True,type=Path)
    seed_snapshot.add_argument('--exclude-lineage',action='append',default=[]);seed_snapshot.add_argument('--max-jobs',type=int,default=100)
    research=sub.add_parser('train-local-cortex',help='Fit a local-only research policy from provenance-checked full-CV ledgers')
    research.add_argument('--manifest',required=True,type=Path);research.add_argument('--out',required=True,type=Path)
    research.add_argument('--exclude-lineage',action='append',default=[])
    benchmark=sub.add_parser('benchmark-register',help='Register a matched local cold versus neighbor-history study')
    benchmark.add_argument('--manifest',type=Path,required=True);benchmark.add_argument('--experience',type=Path,required=True)
    benchmark.add_argument('--out',type=Path,required=True);benchmark.add_argument('--budget',type=float,default=30)
    benchmark.add_argument('--max-trials',type=int,default=None,help='Hard trial limit; omit for a time-scaled default');benchmark.add_argument('--folds',type=int,default=3)
    benchmark.add_argument('--threads',type=int,default=1);benchmark.add_argument('--seed',type=int,action='append')
    benchmark.add_argument('--experimental-models',action='store_true')
    benchmark.add_argument('--experimental-equations',action='store_true',help='Compare experimental protected-ratio equations in all arms')
    benchmark.add_argument('--cortex-package',type=Path,help='Optional signed experimental pilot policy')
    benchmark.add_argument('--cortex-keys',type=Path,help='Pinned public-key configuration for the signed policy')
    benchmark.add_argument('--research-cortex-package',type=Path,help='Optional separately signed local research policy')
    benchmark.add_argument('--research-cortex-keys',type=Path,help='Pinned public keys for the local research policy')
    benchmark.add_argument('--learned-research-cortex',action='store_true',help='Add the experimental learned local Cortex comparison arm')
    benchmark.add_argument('--conservative-research-cortex',action='store_true',help='Add the experimental conservative Cortex comparison arm')
    benchmark.add_argument('--validated-research-cortex',action='store_true',help='Add the source-validated experimental Cortex comparison arm')
    benchmark.add_argument('--probe-research-cortex',action='store_true',help='Add the experimental training-CV probe comparison arm')
    benchmark.add_argument('--profiled-probe-research-cortex',action='store_true',help='Add the profile-aware probe and candidate-promotion arm')
    benchmark.add_argument('--guarded-probe-research-cortex',action='store_true',help='Add the source-consistency guarded probe arm')
    benchmark_report=sub.add_parser('benchmark-summary',help='Show a sealed matched-history comparison after evaluation')
    benchmark_report.add_argument('--out',type=Path,required=True)
    gate=sub.add_parser('gate-register',help='Freeze policy comparison criteria before either study opens held-out data')
    gate.add_argument('--config',type=Path,required=True);gate.add_argument('--out',type=Path,required=True)
    gate_assess=sub.add_parser('gate-assess',help='Assess sealed matched models without activating or publishing a policy')
    gate_assess.add_argument('--out',type=Path,required=True)
    for action in ('study-register','study-train','study-seal','study-evaluate','study-close-interrupted'):
        study=sub.add_parser(action,help='Use the existing local registered-study boundary')
        study.add_argument('--out',type=Path,required=True)
        if action=='study-register':study.add_argument('--config',type=Path,required=True)
        if action=='study-train':study.add_argument('--run-id',action='append')
        if action=='study-close-interrupted':study.add_argument('--run-id',required=True)
    snapshot=sub.add_parser('snapshot');snapshot.add_argument('--endpoint',required=True);snapshot.add_argument('--out',required=True,type=Path);snapshot.add_argument('--allow-loopback-http',action='store_true')
    train=sub.add_parser('train-cortex',help='Fit a candidate from a local accepted export; this does not approve or publish it')
    train.add_argument('--snapshot',required=True,type=Path);train.add_argument('--out',required=True,type=Path);train.add_argument('--exclude-catalogue-id',action='append',default=[]);train.add_argument('--include-private-reviewed',action='store_true',help='Include only separately reviewed private aggregates meeting per-cell suppression thresholds');train.add_argument('--endpoint');train.add_argument('--allow-loopback-http',action='store_true')
    preview=sub.add_parser('preview-job');preview.add_argument('--workspace',required=True,type=Path);preview.add_argument('--outbox',required=True,type=Path);preview.add_argument('--job-id',required=True);preview.add_argument('--backfill-approved',action='store_true')
    approve=sub.add_parser('queue-preview');approve.add_argument('--outbox',required=True,type=Path);approve.add_argument('--preview-id',required=True);approve.add_argument('--approve',required=True,action='store_true')
    sync=sub.add_parser('sync');sync.add_argument('--outbox',required=True,type=Path);sync.add_argument('--endpoint',required=True);sync.add_argument('--allow-loopback-http',action='store_true')
    meta=sub.add_parser('validate-cortex');meta.add_argument('--snapshot',required=True,type=Path);meta.add_argument('--out',required=True,type=Path);meta.add_argument('--seed',type=int,default=42)
    keygen=sub.add_parser('keygen');keygen.add_argument('--private-key',required=True,type=Path);keygen.add_argument('--public-key',required=True,type=Path);keygen.add_argument('--key-id',required=True)
    vault=sub.add_parser('keygen-vault',help='Create a Windows current-user signing vault outside the repository');vault.add_argument('--directory',required=True,type=Path);vault.add_argument('--key-id',required=True)
    backup=sub.add_parser('backup-signing-key',help='Create a portable encrypted recovery copy outside the repository');backup.add_argument('--vault-directory',required=True,type=Path);backup.add_argument('--out',required=True,type=Path)
    release=sub.add_parser('package');release.add_argument('--snapshot',required=True,type=Path);release.add_argument('--candidate',required=True,type=Path);release.add_argument('--endpoint',required=True);release.add_argument('--allow-loopback-http',action='store_true');release.add_argument('--private-key',required=True,type=Path);release.add_argument('--vault-directory',type=Path,help='Windows DPAPI passphrase vault; otherwise use CESR_SIGNING_PASSPHRASE');release.add_argument('--reader-token-file',type=Path,help='Protected reader credential file; otherwise use CESR_FORGE_READER_TOKEN');release.add_argument('--key-id',required=True);release.add_argument('--sequence',required=True,type=int);release.add_argument('--revision',required=True,type=int);release.add_argument('--revoke',action='append',type=int,default=[]);release.add_argument('--out',required=True,type=Path);release.add_argument('--approve-pilot',action='store_true',required=True);release.add_argument('--approve-private-review',action='store_true')
    args=p.parse_args(argv)
    try:
        if args.command=='train-local-cortex':
            import base64
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
            from cryptography.hazmat.primitives.serialization import Encoding,PublicFormat
            from paretosignal.cortex.local_research import fit_sources,make_local_package,VerifiedLocalResearchPolicy
            from paretosignal.cortex.packages import read_bounded_file
            policy=fit_sources(json.loads(read_bounded_file(args.manifest,1024*1024)),excluded_lineages=args.exclude_lineage)
            key=Ed25519PrivateKey.generate();public=key.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw)
            package=make_local_package(policy,key);VerifiedLocalResearchPolicy(package,{'local-research':public})
            args.out.mkdir(parents=True,exist_ok=False)
            (args.out/'policy.json').write_bytes(encode(policy));(args.out/'local-research.json').write_bytes(package)
            (args.out/'public-keys.json').write_bytes(encode({'local-research':base64.b64encode(public).decode('ascii')}))
            result={'policy_sha256':hashlib.sha256(package).hexdigest(),'source_counts':policy['source_counts'],
                    'channel':'local_research','published':False,'activated':False}
            (args.out/'receipt.json').write_bytes(encode(result))
        elif args.command=='benchmark-register':
            from .benchmark import register
            from paretosignal.automl.audit_protocol import read_json
            result=register(read_json(args.manifest),args.experience,args.out,repo=Path(__file__).resolve().parents[1],
                budget=args.budget,max_trials=args.max_trials,folds=args.folds,threads=args.threads,
                seeds=args.seed or [42],experimental_models=args.experimental_models,
                cortex_package=args.cortex_package,cortex_keys=args.cortex_keys,
                research_cortex_package=args.research_cortex_package,research_cortex_keys=args.research_cortex_keys,
                learned_research_cortex=args.learned_research_cortex,
                conservative_research_cortex=args.conservative_research_cortex,
                validated_research_cortex=args.validated_research_cortex,
                probe_research_cortex=args.probe_research_cortex,
                profiled_probe_research_cortex=args.profiled_probe_research_cortex,
                guarded_probe_research_cortex=args.guarded_probe_research_cortex,
                experimental_equations=args.experimental_equations)
        elif args.command=='benchmark-summary':
            from .benchmark import comparison
            result=comparison(args.out)
        elif args.command=='gate-register':
            from .promotion import register
            from paretosignal.automl.audit_protocol import read_json
            result=register(read_json(args.config),args.out)
        elif args.command=='gate-assess':
            from .promotion import assess
            result=assess(args.out)
        elif args.command.startswith('study-'):
            from paretosignal.automl import audit_protocol as audit
            if args.command=='study-register':
                plan=audit.register(audit.read_json(args.config),args.out,repo=Path(__file__).resolve().parents[1])
                result={'plan_sha256':plan['plan_sha256'],'registered_runs':len(plan['jobs']),'test_opened':False}
            elif args.command=='study-train':
                rows=audit.train_registered(args.out,run_ids=args.run_id)
                result={'runs':[{'run_id':row['run_id'],'status':row['status'],'wall_s':row.get('wall_s')} for row in rows],
                        'test_opened':False}
            elif args.command=='study-seal':
                sealed=audit.seal(args.out)
                result={'seal_sha256':sealed['seal_sha256'],'runs':len(sealed['runs']),'test_opened':False}
            elif args.command=='study-evaluate':
                summary=audit.evaluate_registered(args.out)
                result={'completed_outcomes':summary.get('completed_outcomes'),'registered_runs':summary.get('registered_runs'),
                        'variants':summary.get('variants'),'test_boundary':'evaluation_after_verified_seal'}
            else:
                row=audit.close_interrupted(args.out,args.run_id)
                result={'run_id':row['run_id'],'status':row['status'],'test_opened':False}
        elif args.command=='snapshot-development':
            from .development_snapshot import build_snapshot
            result=build_snapshot(args.workspace,args.out,excluded=args.exclude_lineage,max_jobs=args.max_jobs)
        elif args.command=='validate-cortex':
            from .meta_validation import validate_grouped
            from paretosignal.cortex.packages import read_bounded_file
            if args.out.exists():raise ValueError('Output already exists')
            data=json.loads(read_bounded_file(args.snapshot,64*1024*1024));result=validate_grouped(data['records'],seed=args.seed)
            args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_bytes(encode(result))
        elif args.command=='preview-job':
            import sqlite3
            from urllib.parse import quote
            from paretosignal.collective.outbox import Outbox
            from paretosignal.collective.privacy import project_run
            q=Queue(args.workspace)
            try:
                row=q.db.execute("SELECT * FROM jobs WHERE job_id=? AND status='succeeded'",(args.job_id,)).fetchone()
                if not row:raise ValueError('Completed job not found')
                spec=json.loads(row['spec_json'])
                if spec['dataset'].get('kind')=='openml_development':
                    raise ValueError('OpenML development jobs are local only and cannot be projected as pilot contributions')
                db=q.root/'runs'/row['job_id']/('attempt-'+str(row['attempts']))/'experience.sqlite3'
                with sqlite3.connect('file:'+quote(str(db))+'?mode=ro',uri=True) as connection:
                    rows=connection.execute('SELECT run_id FROM runs').fetchall()
                if len(rows)!=1:raise ValueError('Expected one local training run')
                outbox=Outbox(args.outbox)
                try:
                    batches=project_run(db,rows[0][0],outbox,spec['dataset']['catalogue_id'],allow_backfill=args.backfill_approved)
                    result={'preview_id':outbox.save_preview(batches),'batches':batches,'notice':'Review the bounded training-only summaries before approval.'}
                finally:outbox.close()
            finally:q.close()
        elif args.command=='queue-preview':
            from paretosignal.collective.outbox import Outbox
            outbox=Outbox(args.outbox)
            try:result={'queued_batches':outbox.approve_preview(args.preview_id)}
            finally:outbox.close()
        elif args.command=='sync':
            from paretosignal.collective.outbox import Outbox
            from paretosignal.collective.client import sync_once
            outbox=Outbox(args.outbox)
            try:result=sync_once(outbox,args.endpoint,os.environ.get('CESR_CONTRIBUTOR_TOKEN',''),allow_loopback_http=args.allow_loopback_http)
            finally:outbox.close()
        elif args.command=='keygen':
            from .release import create_key
            result=create_key(args.private_key,args.public_key,args.key_id,os.environ.get('CESR_SIGNING_PASSPHRASE','').encode())
        elif args.command=='keygen-vault':
            from .signing_vault import create_vault
            if args.directory.expanduser().absolute().is_relative_to(Path(__file__).resolve().parents[1]):raise ValueError('Keep the signing vault outside the repository')
            result=create_vault(args.directory,args.key_id)
        elif args.command=='backup-signing-key':
            from .signing_vault import create_recovery_copy
            if args.out.expanduser().absolute().is_relative_to(Path(__file__).resolve().parents[1]):raise ValueError('Keep the recovery copy outside the repository')
            result=create_recovery_copy(args.vault_directory,args.out)
        elif args.command=='package':
            from .release import build
            from .nexus_reader import NexusReader
            from paretosignal.cortex.packages import read_bounded_file
            token=os.environ.get('CESR_FORGE_READER_TOKEN','')
            if args.reader_token_file is not None:
                path=args.reader_token_file.expanduser().absolute()
                if path.is_symlink() or not path.is_file() or path.stat().st_size>128 or any(p.is_symlink() for p in path.parents if p.exists()):raise ValueError('Unsafe reader credential file')
                token=path.read_text(encoding='ascii').strip()
            passphrase=os.environ.get('CESR_SIGNING_PASSPHRASE','').encode()
            if args.vault_directory is not None:
                from .signing_vault import load_passphrase
                passphrase=load_passphrase(args.vault_directory)
            reader=NexusReader(args.endpoint,token,allow_loopback_http=args.allow_loopback_http)
            result=build(read_bounded_file(args.snapshot,64*1024*1024),read_bounded_file(args.candidate),reader,args.private_key,passphrase,key_id=args.key_id,sequence=args.sequence,revision=args.revision,revoked=args.revoke,out=args.out,approved=args.approve_pilot,private_review_approved=args.approve_private_review)
        elif args.command=='validate-manifest':validate_manifest(json.loads(args.manifest.read_text()));result={'valid':True}
        elif args.command=='snapshot':
            from .nexus_reader import NexusReader
            if args.out.exists():raise ValueError('Output already exists')
            reader=NexusReader(args.endpoint,os.environ.get('CESR_FORGE_READER_TOKEN',''),allow_loopback_http=args.allow_loopback_http)
            data=reader.export();raw=encode(data);args.out.parent.mkdir(parents=True,exist_ok=True)
            fd=os.open(args.out,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            with os.fdopen(fd,'wb') as stream:stream.write(raw)
            result={'snapshot':str(args.out),'sha256':hashlib.sha256(raw).hexdigest(),'records':len(data['records']),'watermark':data['watermark']}
        elif args.command=='train-cortex':
            if args.out.exists():raise ValueError('Output already exists')
            from paretosignal.cortex.packages import read_bounded_file
            raw=read_bounded_file(args.snapshot,64*1024*1024);snapshot=json.loads(raw)
            reader=None
            if args.endpoint:
                from .nexus_reader import NexusReader
                reader=NexusReader(args.endpoint,os.environ.get('CESR_FORGE_READER_TOKEN',''),allow_loopback_http=args.allow_loopback_http)
                reader.assert_current(snapshot)
            policy=fit(snapshot['records'],exclusions=args.exclude_catalogue_id,include_private=args.include_private_reviewed)
            if reader:reader.assert_current(snapshot)
            args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_bytes(encode({'format':1,'snapshot_sha256':hashlib.sha256(raw).hexdigest(),'exclusions':args.exclude_catalogue_id,'include_private':args.include_private_reviewed,'policy':policy}))
            result={'candidate':str(args.out),'source_counts':policy['source_counts'],'snapshot_sha256':hashlib.sha256(raw).hexdigest(),'release_approved':False,'privacy_epoch_verified':bool(reader)}
        elif args.command=='enqueue-openml' and args.dry_run:
            jobs,_=plan_openml_jobs(args.data,budget=args.budget,seeds=args.seeds,threads=args.threads,
                                     max_datasets=args.max_datasets,excluded=args.exclude_lineage,identifiers=args.openml_id)
            result={'dry_run':True,'planned_jobs':len(jobs),'openml_ids':list(dict.fromkeys(spec['dataset']['openml_id'] for _,spec in jobs)),
                    'total_declared_search_budget_s':sum(spec['budget_s'] for _,spec in jobs),
                    'note':'Local development only; worker startup, cleanup and saving may add time.'}
        elif args.command=='enqueue' and args.dry_run:
            jobs=plan_jobs(json.loads(args.manifest.read_text()),budget=args.budget,seeds=args.seeds,threads=args.threads,
                           max_datasets=args.max_datasets,excluded=args.exclude_catalogue_id)
            result={'dry_run':True,'planned_jobs':len(jobs),'catalogue_ids':list(dict.fromkeys(spec['dataset']['catalogue_id'] for _,spec in jobs)),
                    'total_declared_search_budget_s':sum(spec['budget_s'] for _,spec in jobs),
                    'source_digest':jobs[0][1]['source_digest'] if jobs else None,
                    'environment_digest':jobs[0][1]['environment_digest'] if jobs else None,
                    'note':'Training, worker startup, cleanup and model saving can exceed the sum of search budgets.'}
        else:
            q=Queue(args.workspace)
            try:
                if args.command=='init':result={'workspace':str(q.root),'status':'initialized'}
                elif args.command=='enqueue':result={'new_jobs':q.enqueue(json.loads(args.manifest.read_text()),budget=args.budget,seeds=args.seeds,threads=args.threads,max_datasets=args.max_datasets,excluded=args.exclude_catalogue_id)}
                elif args.command=='enqueue-openml':result={'new_jobs':q.enqueue_openml(args.data,budget=args.budget,seeds=args.seeds,threads=args.threads,max_datasets=args.max_datasets,excluded=args.exclude_lineage,identifiers=args.openml_id)}
                elif args.command=='run':result=q.run(max_hours=args.max_hours,resume=args.resume,max_jobs=args.max_jobs)
                else:result=q.status()
            finally:q.close()
        print(json.dumps(result,indent=2,allow_nan=False));return 0
    except (AuditProtocolError,ValueError,OSError,KeyError,json.JSONDecodeError) as exc:
        print(json.dumps({'error':str(exc)}));return 2
if __name__=='__main__':raise SystemExit(main())
