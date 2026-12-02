"""Single-user loopback dashboard for bounded local Forge jobs.

This is not an authentication or isolation boundary between developers.
"""
from __future__ import annotations
import argparse
import hashlib
import hmac
import json
import secrets
import re
import subprocess
import sys
import threading
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from .queue import Queue, plan_jobs, plan_openml_jobs
from paretosignal.collective.public_data import SEEDS
from paretosignal.automl.audit_protocol import AuditProtocolError

ROOT = Path(__file__).resolve().parents[1]


class JobPlan(BaseModel):
    kind: str = 'synthetic'
    ids: list[str] = Field(min_length=1, max_length=8)
    data: str = ''
    budget: int = Field(default=20, ge=5, le=3600)
    seeds: int = Field(default=1, ge=1, le=10)
    threads: int = Field(default=1, ge=1, le=8)


class RunLimits(BaseModel):
    max_hours: float = Field(default=.5, gt=0, le=24)
    max_jobs: int = Field(default=10, ge=1, le=100)
    resume: bool = False


class EnqueuePlan(JobPlan):
    preview_ticket: str


class StudyAction(BaseModel):
    name: str = Field(pattern=r'^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$')
    action: str
    manifest: str = ''
    experience: str = ''
    budget: int = Field(default=30, ge=5, le=3600)
    max_trials: int = Field(default=10, ge=2, le=1000)
    folds: int = Field(default=3, ge=2, le=20)
    threads: int = Field(default=1, ge=1, le=8)
    experimental_models: bool = False
    seeds: list[int] = Field(default_factory=lambda:[42], min_length=1, max_length=10)
    confirm_test: bool = False
    cortex_package: str = ''
    cortex_keys: str = ''


def synthetic_manifest(ids):
    if len(ids) != len(set(ids)) or any(i not in SEEDS for i in ids):
        raise ValueError('Choose unique approved synthetic datasets.')
    return {'format': 1, 'datasets': [{'catalogue_id': i, 'generator': 'sklearn_make_classification',
        'generator_seed': SEEDS[i], 'rows': 130, 'features': 6, 'role': 'development'} for i in ids]}


def plan(plan):
    options = dict(budget=plan.budget, seeds=plan.seeds, threads=plan.threads)
    if plan.kind == 'synthetic':
        return plan_jobs(synthetic_manifest(plan.ids), **options)
    if plan.kind == 'openml':
        try:
            identifiers = [int(x) for x in plan.ids]
        except ValueError as exc:
            raise ValueError('OpenML IDs must be numbers.') from exc
        if not plan.data.strip():
            raise ValueError('Choose a local directory containing the reviewed files.')
        jobs, _ = plan_openml_jobs(Path(plan.data), identifiers=identifiers, **options)
        return jobs
    raise ValueError('Unknown dataset source.')


def create_app(workspace: Path, port: int = 8768):
    workspace = Path(workspace).expanduser().absolute()
    token = secrets.token_urlsafe(32)
    state = {'process': None, 'study_process': None, 'study_name': None}
    lock = threading.Lock()
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    origin = f'http://127.0.0.1:{port}'

    def ticket(item):
        data = item.model_dump(exclude={'preview_ticket'})
        raw = json.dumps(data, sort_keys=True, separators=(',', ':')).encode()
        return hmac.new(token.encode(), raw, hashlib.sha256).hexdigest()

    @app.middleware('http')
    async def boundary(request: Request, call_next):
        if request.headers.get('host') != f'127.0.0.1:{port}':
            from fastapi.responses import PlainTextResponse
            return PlainTextResponse('Invalid host', status_code=403)
        if request.method != 'GET' and (request.headers.get('origin') != origin or
                not secrets.compare_digest(request.headers.get('x-forge-token', ''), token)):
            from fastapi.responses import PlainTextResponse
            return PlainTextResponse('Invalid request', status_code=403)
        response = await call_next(request)
        response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Content-Security-Policy'] = "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"
        return response

    @app.get('/', response_class=HTMLResponse)
    def home():
        page = (Path(__file__).parent/'dashboard.html').read_text(encoding='utf-8')
        return HTMLResponse(page.replace('__FORGE_TOKEN__', token))

    @app.get('/api/status')
    def status():
        q = Queue(workspace)
        try: result = q.status()
        finally: q.close()
        for job in result['jobs']:
            job['evidence'] = None
            if job['status'] != 'succeeded':
                continue
            try:
                job_id = job['job_id']
                if len(job_id) != 64 or any(c not in '0123456789abcdef' for c in job_id):
                    raise ValueError('Invalid job identity')
                receipt = workspace/'runs'/job_id/f"attempt-{job['attempts']}"/'receipt.json'
                if receipt.is_symlink() or any(p.is_symlink() for p in receipt.parents if p.exists()):
                    raise ValueError('Unsafe receipt path')
                if receipt.stat().st_size > 65536:
                    raise ValueError('Receipt is too large')
                raw = receipt.read_bytes()
                if hashlib.sha256(raw).hexdigest() != job['receipt_sha256']:
                    raise ValueError('Receipt hash mismatch')
                data = json.loads(raw)
                job['evidence'] = {key: data.get(key) for key in
                    ('selected', 'training_cv_accuracy', 'trials', 'model_export_verified')}
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                job['evidence'] = {'error': 'Receipt unavailable or changed'}
        proc = state['process']
        result['worker_active'] = proc is not None and proc.poll() is None
        result['worker_exit_code'] = None if proc is None else proc.poll()
        result['workspace'] = str(workspace)
        return result

    @app.post('/api/preview')
    def preview(item: JobPlan):
        try: jobs = plan(item)
        except (ValueError, OSError) as exc: raise HTTPException(400, str(exc)) from exc
        return {'count': len(jobs), 'datasets': item.ids, 'budget_s': item.budget,
                'seeds': item.seeds, 'threads': item.threads,
                'total_search_seconds': sum(spec['budget_s'] for _, spec in jobs),
                'job_ids': [job_id for job_id, _ in jobs], 'preview_ticket': ticket(item)}

    @app.post('/api/enqueue')
    def enqueue(item: EnqueuePlan):
        try:
            if not hmac.compare_digest(item.preview_ticket, ticket(item)):
                raise ValueError('Review this exact plan before adding jobs.')
            # Revalidate source and limits when actually queued.
            plan(item)
            q = Queue(workspace)
            try:
                options = dict(budget=item.budget, seeds=item.seeds, threads=item.threads)
                if item.kind == 'synthetic': count = q.enqueue(synthetic_manifest(item.ids), **options)
                else: count = q.enqueue_openml(Path(item.data), identifiers=[int(i) for i in item.ids], **options)
            finally: q.close()
            return {'added': count}
        except (ValueError, OSError) as exc: raise HTTPException(400, str(exc)) from exc

    @app.post('/api/run')
    def run(limits: RunLimits):
        with lock:
            proc = state['process']
            study_proc = state['study_process']
            if (proc is not None and proc.poll() is None) or (study_proc is not None and study_proc.poll() is None):
                raise HTTPException(409, 'A dashboard worker or study is already running.')
            workspace.mkdir(parents=True, exist_ok=True)
            log = (workspace/'dashboard-worker.log').open('a', encoding='utf-8')
            args = [sys.executable, '-m', 'forge.cli', 'run', '--workspace', str(workspace),
                    '--max-hours', str(limits.max_hours), '--max-jobs', str(limits.max_jobs)]
            if limits.resume: args.append('--resume')
            try:
                import os
                env = os.environ.copy()
                for key in ('CESR_CONTRIBUTOR_TOKEN','CESR_FORGE_READER_TOKEN','CESR_SIGNING_PASSPHRASE'):
                    env.pop(key, None)
                state['process'] = subprocess.Popen(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0)
            finally: log.close()
        return {'started': True}

    @app.post('/api/study')
    def study(item: StudyAction):
        if item.action not in ('register','train','seal','evaluate'):
            raise HTTPException(400, 'Unknown study action.')
        if item.action == 'evaluate' and not item.confirm_test:
            raise HTTPException(400, 'Confirm that this will open the registered test data.')
        study_root = workspace/'studies'
        target = study_root/item.name
        if target.is_symlink() or study_root.is_symlink() or any(p.is_symlink() for p in target.parents if p.exists()):
            raise HTTPException(400, 'Unsafe study path.')
        with lock:
            active = state['study_process']
            queue_active = state['process']
            if (active is not None and active.poll() is None) or (queue_active is not None and queue_active.poll() is None):
                raise HTTPException(409, 'Wait for the current dashboard job to finish.')
            if item.action == 'register':
                if target.exists(): raise HTTPException(400, 'Choose a new study name.')
                if not item.manifest.strip() or not item.experience.strip():
                    raise HTTPException(400, 'Provide a local dataset manifest and experience snapshot.')
                args = ['benchmark-register','--manifest',item.manifest,'--experience',item.experience,
                        '--out',str(target),'--budget',str(item.budget),'--max-trials',str(item.max_trials),
                        '--folds',str(item.folds),'--threads',str(item.threads)]
                if len(item.seeds)!=len(set(item.seeds)) or any(seed<0 for seed in item.seeds):
                    raise HTTPException(400, 'Use distinct nonnegative study seeds.')
                for seed in item.seeds: args.extend(['--seed',str(seed)])
                if item.experimental_models: args.append('--experimental-models')
                if bool(item.cortex_package.strip()) != bool(item.cortex_keys.strip()):
                    raise HTTPException(400, 'Provide both a signed Cortex package and its trusted public keys.')
                if item.cortex_package.strip():
                    args.extend(['--cortex-package',item.cortex_package,'--cortex-keys',item.cortex_keys])
            else:
                if not (target/'protocol.json').is_file(): raise HTTPException(400, 'Study not found.')
                args = ['study-'+item.action,'--out',str(target)]
            study_root.mkdir(parents=True, exist_ok=True)
            log_path = study_root/(item.name+'-dashboard.log')
            if log_path.is_symlink(): raise HTTPException(400, 'Unsafe study log path.')
            log = log_path.open('a', encoding='utf-8')
            try:
                import os
                env=os.environ.copy()
                for key in ('CESR_CONTRIBUTOR_TOKEN','CESR_FORGE_READER_TOKEN','CESR_SIGNING_PASSPHRASE'): env.pop(key,None)
                state['study_process']=subprocess.Popen([sys.executable,'-m','forge.cli',*args],cwd=ROOT,env=env,
                    stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=='win32' else 0)
                state['study_name']=item.name
            finally: log.close()
        return {'started':True,'study':item.name,'action':item.action}

    @app.get('/api/study/{name}')
    def study_status(name: str):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',name): raise HTTPException(400, 'Invalid study name.')
        target=workspace/'studies'/name
        if target.is_symlink() or any(p.is_symlink() for p in target.parents if p.exists()): raise HTTPException(400, 'Unsafe study path.')
        process=state['study_process'] if state['study_name']==name else None
        result={'active':process is not None and process.poll() is None,
                'exit_code':None if process is None else process.poll(),
                'registered':(target/'protocol.json').is_file(), 'sealed':(target/'seal.json').is_file(),
                'evaluated':(target/'summary.json').is_file()}
        log_path=workspace/'studies'/(name+'-dashboard.log')
        if result['exit_code'] not in (None,0) and log_path.is_file() and not log_path.is_symlink():
            with log_path.open('rb') as log:
                log.seek(max(0,log_path.stat().st_size-4096))
                result['log_tail']=log.read(4096).decode('utf-8',errors='replace')
        if result['registered']:
            try:
                from paretosignal.automl.audit_protocol import _load_plan, read_json
                protocol=_load_plan(target,verify_source=False)
                result['runs'] = []
                for job in protocol['jobs']:
                    receipt=target/'runs'/job['run_id']/'training_receipt.json'
                    status='pending'
                    if receipt.is_file(): status=read_json(receipt).get('status','unknown')
                    elif (receipt.parent/'training_started.json').is_file(): status='started_or_interrupted'
                    result['runs'].append({'dataset':job['dataset'],'variant':job['variant'],
                                           'seed':job['settings']['seed'],'status':status})
            except (AuditProtocolError,ValueError,OSError,KeyError) as exc: result['error']=str(exc)
        if result['evaluated']:
            try:
                from .benchmark import comparison
                result['comparison']=comparison(target)
            except (AuditProtocolError,ValueError,OSError,KeyError) as exc: result['error']=str(exc)
        return result

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8768)
    parser.add_argument('--workspace', type=Path, default=ROOT/'workspace'/'forge-dashboard')
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535: parser.error('Choose a port between 1024 and 65535.')
    import uvicorn, webbrowser
    url = f'http://127.0.0.1:{args.port}/'
    print(f'Forge dashboard: {url} (single-user, local only)', flush=True)
    threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(create_app(args.workspace, args.port), host='127.0.0.1', port=args.port, log_level='warning')


if __name__ == '__main__': main()
