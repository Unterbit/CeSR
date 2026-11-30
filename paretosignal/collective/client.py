"""Explicit, single-batch synchronization; never invoked by model training."""
from __future__ import annotations
from datetime import datetime, timedelta, timezone
import hashlib
import json
import random
import socket
import urllib.error
import urllib.parse
import urllib.request
from .contracts import strict_load
from .outbox import utcnow

USER_AGENT = 'CeSR-Collective/1'


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl): return None


def validate_endpoint(endpoint, *, allow_loopback_http=False):
    if not isinstance(endpoint,str) or len(endpoint)>2048: raise ValueError('Invalid endpoint')
    p=urllib.parse.urlsplit(endpoint)
    if p.username or p.password or p.query or p.fragment or p.path not in ('','/') or not p.hostname: raise ValueError('Invalid endpoint')
    if p.scheme!='https' and not (allow_loopback_http and p.scheme=='http' and p.hostname in ('127.0.0.1','::1','localhost')): raise ValueError('HTTPS required except explicit local testing')
    return endpoint.rstrip('/')


def sync_once(outbox, endpoint, token, *, allow_loopback_http=False, opener=None):
    endpoint=validate_endpoint(endpoint,allow_loopback_http=allow_loopback_http)
    if not isinstance(token,str) or len(token)!=43 or any(c not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-' for c in token): raise ValueError('Invalid credential')
    db=outbox.db;db.execute('BEGIN IMMEDIATE')
    try:
        consent=outbox.require_consent(); now=utcnow()
        if endpoint != consent['endpoint']:raise ValueError('Destination differs from the consented endpoint')
        db.execute("UPDATE batches SET state='retry_wait',lease_until=NULL,last_error='lease_expired' WHERE state='sending' AND lease_until<?",(now,))
        if db.execute("SELECT 1 FROM batches WHERE state='sending'").fetchone(): db.commit();return {'status':'busy'}
        row=db.execute("SELECT * FROM batches WHERE state IN ('pending','retry_wait') AND (next_attempt_at IS NULL OR next_attempt_at<=?) ORDER BY created_at LIMIT 1",(now,)).fetchone()
        if not row: db.commit();return {'status':'empty'}
        lease=(datetime.now(timezone.utc)+timedelta(seconds=60)).isoformat()
        db.execute("UPDATE batches SET state='sending',attempts=attempts+1,lease_until=? WHERE batch_id=?",(lease,row['batch_id']))
        db.commit()
    except BaseException:db.rollback();raise
    try:
        # Re-read consent at the last local point before sending. A revocation
        # concurrently racing an in-flight HTTP request cannot recall its bytes.
        current=outbox.require_consent()
        if current['granted_at']!=consent['granted_at'] or row['consent_at']!=current['granted_at']: raise ValueError('consent_changed')
        request=urllib.request.Request(endpoint+'/v1/contributions',data=bytes(row['payload']),headers={'Content-Type':'application/json','Authorization':'Bearer '+token,'User-Agent':USER_AGENT},method='POST')
        transport=opener or urllib.request.build_opener(_NoRedirect())
        try:
            with transport.open(request,timeout=10) as response:
                code=response.status;raw=response.read(32769);headers=response.headers
        except urllib.error.HTTPError as exc:
            code=exc.code;raw=exc.read(32769);headers=exc.headers
        if len(raw)>32768: raise ValueError('response_too_large')
        if code in (200,201):
            receipt=strict_load(raw)
            if not isinstance(receipt,dict) or set(receipt)!={'batch_id','receipt_id','status','seq','schema'} or receipt['batch_id']!=row['batch_id'] or receipt['schema']!=1 or receipt['status'] not in ('quarantined','accepted','rejected','withdrawn') or type(receipt['seq']) is not int or receipt['seq']<1:
                raise ValueError('invalid_receipt')
            import uuid
            if str(uuid.UUID(receipt['receipt_id'],version=4))!=receipt['receipt_id']: raise ValueError('invalid_receipt')
            with db:
                db.execute("UPDATE batches SET state='acknowledged',receipt=?,lease_until=NULL,last_error=NULL WHERE batch_id=? AND state='sending'",(json.dumps(receipt,sort_keys=True),row['batch_id']))
            return {'status':'acknowledged','moderation':receipt['status']}
        if code in (401,403): state,error='blocked_auth','authentication_required'
        elif code in (409,413,415,422): state,error='rejected',f'http_{code}'
        elif code in (429,500,502,503,504): state,error='retry_wait',f'http_{code}'
        else: state,error='rejected',f'http_{code}'
        retry=None
        if state=='retry_wait':
            attempts=row['attempts']+1
            if attempts>=8:state,error='paused_retry','retries_exhausted'
            else:
                delay=min(21600,5*2**(attempts-1));hint=headers.get('Retry-After')
                if hint and hint.isdigit():delay=max(delay,min(21600,int(hint)))
                delay=min(21600,delay+random.uniform(0,delay*.2))
                retry=(datetime.now(timezone.utc)+timedelta(seconds=delay)).isoformat()
        with db:db.execute('UPDATE batches SET state=?,last_error=?,next_attempt_at=?,lease_until=NULL WHERE batch_id=? AND state=\'sending\'',(state,error,retry,row['batch_id']))
        return {'status':state,'reason':error}
    except (OSError,urllib.error.URLError,socket.timeout,ValueError,TypeError,KeyError,json.JSONDecodeError):
        attempts=row['attempts']+1; state='paused_retry' if attempts>=8 else 'retry_wait'
        next_at=(datetime.now(timezone.utc)+timedelta(seconds=min(21600,5*2**(attempts-1))+random.uniform(0,3))).isoformat()
        with db:db.execute("UPDATE batches SET state=?,last_error='network_or_invalid_response',next_attempt_at=?,lease_until=NULL WHERE batch_id=? AND state='sending'",(state,next_at,row['batch_id']))
        return {'status':state,'reason':'network_or_invalid_response'}


def withdraw(outbox, endpoint, token, *, scope=None, scope_token=None, request_id=None,
             allow_loopback_http=False, allow_offline_request=False, opener=None):
    """Explicit user-requested deletion; retries reuse a durable request ID."""
    import uuid
    endpoint=validate_endpoint(endpoint,allow_loopback_http=allow_loopback_http)
    if not isinstance(token,str) or len(token)!=43 or any(c not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-' for c in token):raise ValueError('Invalid credential')
    consent=outbox.db.execute('SELECT mode,endpoint FROM consent WHERE id=1').fetchone()
    if endpoint!=consent['endpoint']:raise ValueError('Destination differs from the previously authorized endpoint')
    if consent['mode']=='offline' and not allow_offline_request:raise ValueError('Explicit permission for this offline deletion request is required')
    if request_id is None:
        if scope not in ('batch','run','task','all'):raise ValueError('Invalid withdrawal scope')
        if scope=='all':
            if scope_token not in (None,'all'):raise ValueError('Invalid withdrawal scope token')
            scope_token='all'
        else:
            try:
                if str(uuid.UUID(scope_token,version=4))!=scope_token:raise ValueError()
            except (ValueError,TypeError,AttributeError):raise ValueError('Invalid withdrawal scope token') from None
        request_id=str(uuid.uuid4())
        with outbox.db:outbox.db.execute("INSERT INTO withdrawal_requests VALUES(?,?,?,'pending',?)",(request_id,scope,scope_token,utcnow()))
    else:
        row=outbox.db.execute('SELECT * FROM withdrawal_requests WHERE request_id=?',(request_id,)).fetchone()
        if not row:raise ValueError('Unknown local withdrawal request')
        scope,scope_token=row['scope'],row['token']
    payload=json.dumps({'request_id':request_id,'scope':scope,'token':scope_token},separators=(',',':')).encode()
    req=urllib.request.Request(endpoint+'/v1/withdrawals',data=payload,headers={'Content-Type':'application/json','Authorization':'Bearer '+token,'User-Agent':USER_AGENT},method='POST')
    transport=opener or urllib.request.build_opener(_NoRedirect())
    try:
        with transport.open(req,timeout=10) as response:
            raw=response.read(32769)
        result=strict_load(raw)
        if not isinstance(result,dict) or set(result)!={'request_id','status'} or result['request_id']!=request_id or result['status']!='complete':raise ValueError('Invalid withdrawal receipt')
        with outbox.db:outbox.db.execute("UPDATE withdrawal_requests SET state='complete' WHERE request_id=?",(request_id,))
        return {'request_id':request_id,'status':'complete'}
    except (OSError,urllib.error.URLError,ValueError,TypeError):
        return {'request_id':request_id,'status':'pending','reason':'network_or_invalid_response'}
