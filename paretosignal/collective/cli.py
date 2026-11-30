"""Manage opt-in consent, exact previews and one-shot synchronization."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from .outbox import Outbox
from .privacy import project_run
from .client import sync_once,withdraw


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--outbox',required=True,type=Path,help='Private local outbox database path')
    sub=p.add_subparsers(dest='command',required=True);sub.add_parser('status')
    connection=sub.add_parser('configure-connection',help='Set trusted service and release URLs locally; never accepts browser-supplied endpoints');connection.add_argument('--workspace',required=True,type=Path);connection.add_argument('--endpoint',required=True);connection.add_argument('--release-source');connection.add_argument('--allow-loopback-http',action='store_true')
    mode=sub.add_parser('configure');mode.add_argument('mode',choices=['offline','receive_only','contribute']);mode.add_argument('--authorize-public-development',action='store_true');mode.add_argument('--authorize-private-aggregate',action='store_true');mode.add_argument('--confirm-not-restricted',action='store_true');mode.add_argument('--scope',choices=['public_development','reviewed_private_aggregate'],default='public_development');mode.add_argument('--endpoint');mode.add_argument('--allow-loopback-http',action='store_true',help='Local test only')
    preview=sub.add_parser('preview');preview.add_argument('--experience',required=True,type=Path);preview.add_argument('--run-id',required=True);preview.add_argument('--public-catalogue-id')
    preview.add_argument('--backfill-approved',action='store_true',help='Explicitly include a run started before the current consent')
    queue=sub.add_parser('queue');queue.add_argument('--preview-id',required=True);queue.add_argument('--approve',action='store_true',required=True,help='Confirm you reviewed this exact preview and have authority to share it')
    retry=sub.add_parser('retry');retry.add_argument('--batch-id',required=True)
    install=sub.add_parser('install-package');install.add_argument('--store',required=True,type=Path);install.add_argument('--trusted-keys',required=True,type=Path);install.add_argument('--index',required=True,type=Path);install.add_argument('--package',type=Path)
    update=sub.add_parser('check-update');update.add_argument('--source',required=True);update.add_argument('--store',required=True,type=Path);update.add_argument('--trusted-keys',required=True,type=Path);update.add_argument('--allow-loopback-http',action='store_true')
    deletion=sub.add_parser('withdraw');deletion.add_argument('--endpoint',required=True);deletion.add_argument('--scope',choices=['batch','run','task','all']);deletion.add_argument('--scope-token');deletion.add_argument('--request-id');deletion.add_argument('--confirm',action='store_true',required=True);deletion.add_argument('--allow-loopback-http',action='store_true');deletion.add_argument('--allow-offline-request',action='store_true')
    sync=sub.add_parser('sync');sync.add_argument('--endpoint',required=True);sync.add_argument('--allow-loopback-http',action='store_true',help='Local test only')
    args=p.parse_args(argv);store=Outbox(args.outbox)
    try:
        if args.command=='status':result=store.status()
        elif args.command=='configure-connection':
            from .configuration import write_config
            result=write_config(args.workspace,args.endpoint,args.release_source,allow_loopback_http=args.allow_loopback_http)
        elif args.command=='configure':store.configure(args.mode,authorized=args.authorize_private_aggregate if args.scope=='reviewed_private_aggregate' else args.authorize_public_development,endpoint=args.endpoint,allow_loopback_http=args.allow_loopback_http,scope=args.scope,private_authorized=args.authorize_private_aggregate,unrestricted_confirmed=args.confirm_not_restricted);result=store.status()
        elif args.command=='preview':
            batches=project_run(args.experience,args.run_id,store,args.public_catalogue_id,allow_backfill=args.backfill_approved)
            result={'preview_id':store.save_preview(batches),'batches':batches,'notice':'Preview only; derived metadata can be sensitive and are not anonymous.'}
        elif args.command=='queue':result={'queued_batches':store.approve_preview(args.preview_id)}
        elif args.command=='retry':store.retry(args.batch_id);result={'status':'pending'}
        elif args.command=='check-update':
            from paretosignal.cortex.activation import PackageStore
            from paretosignal.cortex.trust import load_trusted_keys
            from paretosignal.cortex.update import check_update
            packages=PackageStore(args.store,load_trusted_keys(args.trusted_keys))
            try:result=check_update(store,packages,args.source,allow_loopback_http=args.allow_loopback_http)
            finally:packages.close()
        elif args.command=='withdraw':result=withdraw(store,args.endpoint,os.environ.get('CESR_CONTRIBUTOR_TOKEN',''),scope=args.scope,scope_token=args.scope_token,request_id=args.request_id,allow_loopback_http=args.allow_loopback_http,allow_offline_request=args.allow_offline_request)
        elif args.command=='install-package':
            from paretosignal.cortex.activation import PackageStore
            from paretosignal.cortex.trust import load_trusted_keys
            from paretosignal.cortex.packages import read_bounded_file
            packages=PackageStore(args.store,load_trusted_keys(args.trusted_keys))
            try:result=packages.activate(read_bounded_file(args.index),read_bounded_file(args.package) if args.package else None)
            finally:packages.close()
        else:result=sync_once(store,args.endpoint,os.environ.get('CESR_CONTRIBUTOR_TOKEN',''),allow_loopback_http=args.allow_loopback_http)
        print(json.dumps(result,indent=2,allow_nan=False));return 0
    except (ValueError,OSError) as exc:print(json.dumps({'error':str(exc)}));return 2
    finally:store.close()
if __name__=='__main__':raise SystemExit(main())
