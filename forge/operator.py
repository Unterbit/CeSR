"""Provision, rotate and revoke Nexus credentials through an authorized Wrangler D1 command.

Credentials are generated locally and written once to a new private file. The
raw secret never appears in command arguments, SQL, console output or logs.
Remote operations require a separate explicit flag and an already-authorized
Wrangler session. This module does not create accounts or enable billing.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import tempfile
import uuid
from .private_files import open_private_exclusive

ROOT=Path(__file__).resolve().parents[1]


def _private_new(path:Path, token:str):
    path=path.expanduser().absolute()
    if path.is_symlink() or any(p.is_symlink() for p in path.parents if p.exists()):raise ValueError('Unsafe credential path')
    path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    fd=open_private_exclusive(path)
    with os.fdopen(fd,'w',encoding='ascii') as f:
        f.write(token+'\n');f.flush();os.fsync(f.fileno())
    return path


def _wrangler_json(output):
    # Remote --file imports may write progress lines before the JSON receipt.
    for line in output.splitlines(keepends=True):
        if line.lstrip().startswith('['):
            start=output.index(line)
            try:return json.loads(output[start:])
            except json.JSONDecodeError:break
    raise ValueError('D1 operation did not return a valid receipt')


def _run(database,sql,*,expected_id,expected_hash=None,expected_active=1,remote=False,confirm_remote=False,persist_to=None,config=None):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',database):raise ValueError('Invalid database name')
    try:
        if str(uuid.UUID(expected_id,version=4)) != expected_id:raise ValueError()
    except (ValueError,TypeError,AttributeError):raise ValueError('Invalid installation ID') from None
    if remote and not confirm_remote:raise ValueError('Remote D1 mutation requires --confirm-remote')
    if remote and persist_to is not None:raise ValueError('Local persistence directory cannot be used remotely')
    executable=ROOT/'nexus/node_modules/.bin'/('wrangler.cmd' if os.name=='nt' else 'wrangler')
    if not executable.is_file():raise ValueError('Run npm ci in nexus before using the operator tool')
    fd,name=tempfile.mkstemp(prefix='cesr-d1-command-',suffix='.sql')
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:f.write(sql)
        cmd=[str(executable),'d1','execute',database,'--remote' if remote else '--local','--file',name,'--json']
        if persist_to is not None:cmd+=['--persist-to',str(Path(persist_to).expanduser().absolute())]
        if config is not None:
            configuration=Path(config).expanduser().absolute()
            if configuration.is_symlink() or not configuration.is_file() or any(p.is_symlink() for p in configuration.parents if p.exists()):
                raise ValueError('Choose an existing safe Wrangler configuration')
            cmd+=['--config',str(configuration)]
        env=os.environ.copy();env['WRANGLER_SEND_METRICS']='false'
        if not remote and os.name=='posix':env['NODE_OPTIONS']=(env.get('NODE_OPTIONS','')+' --require='+str(ROOT/'scripts/local_node_network_fix.cjs')).strip()
        result=subprocess.run(cmd,cwd=ROOT/'nexus',env=env,text=True,encoding='utf-8',errors='replace',stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=60)
        if result.returncode:raise ValueError('D1 operation failed; check Wrangler authentication and database configuration')
        data=_wrangler_json(result.stdout)
        if not isinstance(data,list) or len(data)!=1 or not data[0].get('success') or len(data[0].get('results',[]))!=1:
            raise ValueError('D1 operation did not confirm one credential; the credential file was preserved for recovery')
        if remote:
            summary=data[0]['results'][0]
            if summary.get('Total queries executed')!=1 or summary.get('Rows written',0)<1:
                raise ValueError('D1 operation did not change a credential; inspect the database before retrying')
            # Remote file imports do not return RETURNING rows. Verify the exact
            # row in a second read; the stored hash is never printed or passed
            # in the command line.
            query="SELECT installation_id,token_hash,active FROM installations WHERE installation_id='"+expected_id+"'"
            check=[str(executable),'d1','execute',database,'--remote','--command',query,'--json']
            if config is not None:check+=['--config',str(configuration)]
            checked=subprocess.run(check,cwd=ROOT/'nexus',env=env,text=True,encoding='utf-8',errors='replace',stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=60)
            if checked.returncode:raise ValueError('D1 credential verification failed; inspect the database before retrying')
            rows=_wrangler_json(checked.stdout)
            if not isinstance(rows,list) or len(rows)!=1 or not rows[0].get('success') or len(rows[0].get('results',[]))!=1:
                raise ValueError('D1 credential verification failed; inspect the database before retrying')
            row=rows[0]['results'][0]
            if row.get('installation_id')!=expected_id or row.get('active')!=expected_active or (expected_hash is not None and row.get('token_hash')!=expected_hash):
                raise ValueError('D1 credential verification failed; inspect the database before retrying')
        elif data[0]['results'][0].get('installation_id')!=expected_id:
            raise ValueError('D1 operation did not confirm one credential; the credential file was preserved for recovery')
    finally:
        Path(name).unlink(missing_ok=True)


def provision(database,role,tier,credential_out,*,remote=False,confirm_remote=False,persist_to=None,expires_days=None,config=None):
    if role not in ('contributor','forge_reader','operator') or tier not in ('public_dev','academic','operator'):raise ValueError('Invalid role or tier')
    if (role=='contributor') != (tier in ('public_dev','academic')):raise ValueError('Contributor and operator tiers must match their roles')
    if expires_days is not None and (type(expires_days) is not int or not 1<=expires_days<=365):raise ValueError('Expiry must be 1–365 days')
    ident=str(uuid.uuid4());token=secrets.token_urlsafe(32);token_hash=hashlib.sha256(token.encode('ascii')).hexdigest()
    now=datetime.now(timezone.utc);created=now.isoformat();expires=(now+timedelta(days=expires_days)).isoformat() if expires_days else None
    path=_private_new(Path(credential_out),token)
    try:
        expiry="NULL" if expires is None else "'"+expires+"'"
        sql=("INSERT INTO installations(installation_id,token_hash,role,tier,active,expires_at,created_at) VALUES "
             f"('{ident}','{token_hash}','{role}','{tier}',1,{expiry},'{created}') RETURNING installation_id;")
        _run(database,sql,expected_id=ident,expected_hash=token_hash,remote=remote,confirm_remote=confirm_remote,persist_to=persist_to,config=config)
    except BaseException:
        # A command can time out after D1 commits. Preserve the only copy of
        # the credential until an operator has checked the actual outcome.
        raise
    return {'installation_id':ident,'role':role,'tier':tier,'credential_file':str(path),'expires_at':expires,'remote':remote}


def rotate(database,ident,credential_out,*,remote=False,confirm_remote=False,persist_to=None,config=None):
    try:
        if str(uuid.UUID(ident,version=4))!=ident:raise ValueError()
    except (TypeError,ValueError,AttributeError):raise ValueError('Invalid installation ID') from None
    token=secrets.token_urlsafe(32);token_hash=hashlib.sha256(token.encode('ascii')).hexdigest();path=_private_new(Path(credential_out),token)
    try:
        _run(database,f"UPDATE installations SET token_hash='{token_hash}' WHERE installation_id='{ident}' AND active=1 RETURNING installation_id;",expected_id=ident,expected_hash=token_hash,remote=remote,confirm_remote=confirm_remote,persist_to=persist_to,config=config)
    except BaseException:raise
    return {'installation_id':ident,'credential_file':str(path),'rotated':True,'remote':remote}


def revoke(database,ident,*,remote=False,confirm_remote=False,persist_to=None,config=None):
    try:
        if str(uuid.UUID(ident,version=4))!=ident:raise ValueError()
    except (TypeError,ValueError,AttributeError):raise ValueError('Invalid installation ID') from None
    _run(database,f"UPDATE installations SET active=0 WHERE installation_id='{ident}' AND active=1 RETURNING installation_id;",expected_id=ident,expected_active=0,remote=remote,confirm_remote=confirm_remote,persist_to=persist_to,config=config)
    return {'installation_id':ident,'revoked':True,'remote':remote}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for command in ('provision','rotate','revoke'):
        q=sub.add_parser(command);q.add_argument('--database',required=True)
        if command!='revoke':q.add_argument('--credential-out',type=Path,required=True)
        q.add_argument('--remote',action='store_true');q.add_argument('--confirm-remote',action='store_true');q.add_argument('--persist-to',type=Path);q.add_argument('--config',type=Path,help='Explicit Wrangler configuration')
        if command=='provision':q.add_argument('--role',required=True,choices=('contributor','forge_reader','operator'));q.add_argument('--tier',required=True,choices=('public_dev','academic','operator'));q.add_argument('--expires-days',type=int)
        else:q.add_argument('--installation-id',required=True)
    args=p.parse_args(argv)
    try:
        common=dict(remote=args.remote,confirm_remote=args.confirm_remote,persist_to=args.persist_to,config=args.config)
        if args.command=='provision':result=provision(args.database,args.role,args.tier,args.credential_out,expires_days=args.expires_days,**common)
        elif args.command=='rotate':result=rotate(args.database,args.installation_id,args.credential_out,**common)
        else:result=revoke(args.database,args.installation_id,**common)
        print(json.dumps(result,indent=2));return 0
    except (ValueError,OSError,subprocess.TimeoutExpired) as exc:
        print(json.dumps({'error':str(exc)}),file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
