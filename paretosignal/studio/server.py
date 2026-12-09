"""Local HTTP API: review a plan, run an isolated search, inspect and use its result."""
from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import errno
import hashlib
import base64
import io
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any
import uuid
import zipfile

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
import numpy as np
import pandas as pd
import psutil
from starlette.concurrency import run_in_threadpool

from paretosignal.automl.artifacts import json_safe, load_bundle
from paretosignal.automl.data import load_dataset
from .intake import (MAX_UPLOAD, MAX_ROWS, MAX_CELLS, METRIC_LABELS, InspectionFailure, atomic_json,
                     inspect_plan, prepare_data, read_images, read_table, sha256)

LOG = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TERMINAL = {"complete", "failed", "cancelled", "interrupted"}


def now():
    return datetime.now(timezone.utc).isoformat()


def valid_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{32}", value):
        raise HTTPException(404, "That local item was not found.")
    return value


def read_json(path):
    path=Path(path)
    # Atomic replacement can briefly conflict with readers on Windows. Match
    # the existing bounded writer retry; never mask other errors or invalid JSON.
    for attempt in range(21):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except PermissionError as exc:
            code=getattr(exc,'winerror',None)
            transient=code in (5,32,33) or (code is None and exc.errno in (errno.EACCES,errno.EPERM))
            if os.name != 'nt' or not transient or attempt == 20:
                raise
            time.sleep(.05)


def public_plan(plan):
    return {k: v for k, v in plan.items() if not k.startswith("_")}


def plan_identity(plan):
    identity = {k: plan[k] for k in ("_task", "_settings", "_source_sha256", "dataset_id")}
    if '_global_snapshot' in plan:
        identity['_global_snapshot'] = plan['_global_snapshot']
    if '_contribution' in plan:
        identity['_contribution'] = plan['_contribution']
    return identity


class RunManager:
    def __init__(self, workspace):
        self.root = Path(workspace).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        for name in ("datasets", "runs"):
            (self.root / name).mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self.processes = {}
        self.model_cache = {}
        self.model_locks = {}
        self.interpret_locks = {}

    def dataset_dir(self, ident):
        path = self.root / "datasets" / valid_id(ident)
        if not (path / "metadata.json").is_file():
            raise HTTPException(404, "This upload is no longer available. Choose the file again.")
        return path

    def run_dir(self, ident):
        path = self.root / "runs" / valid_id(ident)
        if not (path / "state.json").is_file():
            raise HTTPException(404, "This training run was not found.")
        return path

    def upload(self, data, filename):
        ident = uuid.uuid4().hex
        filename = Path(str(filename).replace("\\", "/")).name[:200]
        suffix = Path(filename).suffix.lower()
        if suffix not in {".csv", ".tsv", ".ts", ".npz", ".zip"}:
            raise ValueError("Choose a CSV, TSV, labelled .ts, NPZ, or labelled image ZIP.")
        folder = self.root / "datasets" / ident
        folder.mkdir()
        (folder / ("source" + suffix)).write_bytes(data)
        atomic_json(folder / "metadata.json", {"id": ident, "filename": filename, "source": "source" + suffix,
                                               "created_at": now(), "bytes": len(data)})
        return ident

    def interpret(self, ident, goal, options):
        ident = valid_id(ident)
        with self.lock:
            lock = self.interpret_locks.setdefault(ident, threading.Lock())
        with lock, self.lock:
            return self._interpret(ident, goal, options)

    def _interpret(self, ident, goal, options):
        if not isinstance(goal, str) or len(goal) > 4000 or not isinstance(options, dict):
            raise ValueError("Use a description of up to 4,000 characters and valid prediction settings.")
        folder = self.dataset_dir(ident)
        metadata = read_json(folder / "metadata.json")
        # Browser settings may select a mode, but never provide database paths.
        if any(key in options for key in ("experience_path", "experience_snapshot_path", "experience_snapshot_sha256")):
            raise ValueError("Experience paths are managed by this workspace.")
        mode = options.get("experience_mode", "off")
        resume = options.get("resume_mode", "off")
        meta_routing = options.get("meta_routing", "heuristic")
        lineage = options.get("lineage_id") or None
        retain_checkpoints = options.get("retain_checkpoints", False)
        use_global_policy = options.get('use_global_policy', False)
        contribute_run = options.get('contribute_run', False)
        public_catalogue_id = options.get('public_catalogue_id') or None
        private_scope = options.get('contribution_scope') == 'reviewed_private_aggregate'
        if not isinstance(contribute_run,bool):
            raise ValueError('Contribution selection must be true or false.')
        if contribute_run:
            if options.get('contribution_scope', 'public_development') not in ('public_development', 'reviewed_private_aggregate'):
                raise ValueError('Choose a supported contribution scope.')
            from paretosignal.collective.contracts import CATALOGUE
            if mode != 'read_write':raise ValueError('Contribution requires local learning to be enabled.')
            if private_scope:
                if public_catalogue_id is not None or options.get('private_authorized') is not True or options.get('unrestricted_confirmed') is not True:
                    raise ValueError('Confirm project authorization and that this data is not restricted or regulated.')
            else:
                if public_catalogue_id not in CATALOGUE['public_catalogue_ids']:raise ValueError('Select an approved public development dataset.')
                if lineage and lineage != public_catalogue_id:raise ValueError('Use the approved dataset identifier as the family identifier for this contribution.')
                lineage = public_catalogue_id
        if not isinstance(use_global_policy, bool):
            raise ValueError('Global intelligence selection must be true or false.')
        if not isinstance(retain_checkpoints, bool):
            raise ValueError("Checkpoint retention must be true or false.")
        if mode == 'off' and retain_checkpoints:
            raise ValueError("Private checkpoints require local experience.")
        if meta_routing not in {'heuristic','neighbors'} or (lineage is not None and (not isinstance(lineage,str) or not lineage.strip() or len(lineage)>256)):
            raise ValueError("Choose a supported routing mode and a valid dataset family identifier.")
        if mode not in {"off", "read", "read_write"} or resume not in {"off", "warm_start"}:
            raise ValueError("Choose a supported local experience mode and start option.")
        if mode == "off" and (resume != "off" or meta_routing != "heuristic"):
            raise ValueError("Warm starts and neighbor routing require local experience.")
        if options.get('confirmation_mode', 'off') == 'common_cv':
            if mode != 'off' and ((retain_checkpoints and resume != 'warm_start') or options.get('confirmation_ensemble',False)):
                raise ValueError('For confirmation, checkpoint reuse requires Warm start and no ensemble.')
            if contribute_run:
                raise ValueError('Experimental finalist confirmation cannot contribute local experience in this run.')
        plan = inspect_plan(folder / metadata["source"], metadata["filename"], goal, options)
        if contribute_run:
            from paretosignal.automl.contracts import TaskSpec
            from paretosignal.automl.data import dataset_fingerprint
            reviewed_task=TaskSpec(**plan['_task'])
            if not plan['ready'] or reviewed_task.input_kind!='tabular':
                raise ValueError('Review a complete tabular task before contributing.')
            reviewed=prepare_data(folder / metadata['source'],reviewed_task)
            if private_scope:
                if reviewed_task.split!='iid' or len(reviewed.X)<256 or reviewed.X.shape[1]<8:
                    raise ValueError('Private aggregate contribution requires IID data with at least 256 rows and 8 features.')
                if reviewed_task.task=='classification' and min(np.unique(reviewed.y,return_counts=True)[1])<20:
                    raise ValueError('Private classification requires at least 20 examples per class.')
            else:
                from paretosignal.collective.public_data import approved_fingerprints
                if reviewed_task.task!='classification' or dataset_fingerprint(reviewed.X,reviewed.y) not in approved_fingerprints(public_catalogue_id):
                    raise ValueError('The reviewed training data do not match that approved public synthetic dataset.')
        if mode != "off":
            from paretosignal.automl.experience import ExperienceStore
            from paretosignal.automl.contracts import SearchSettings
            db_path = self.root / "experience" / "experience.sqlite3"
            if mode == "read" and not db_path.is_file():
                raise ValueError("No local experience exists yet. Choose off or allow local learning first.")
            store = ExperienceStore(db_path, read_only=(mode == "read"))
            try:
                snapshot_dir = folder / "experience-snapshots"
                snapshot_dir.mkdir(mode=0o700, exist_ok=True)
                if snapshot_dir.is_symlink() or not snapshot_dir.resolve().is_relative_to(folder.resolve()):
                    raise ValueError("Unsafe workspace experience snapshot directory.")
                tmp = snapshot_dir / (uuid.uuid4().hex + ".sqlite3")
                store.backup(tmp)
                snapshot_sha = sha256(tmp)
                # Encode all 256 digest bits compactly: a 64-character hex
                # filename can exceed the Windows path limit in nested workspaces.
                snapshot_name = base64.urlsafe_b64encode(bytes.fromhex(snapshot_sha)).decode('ascii').rstrip('=')
                target = snapshot_dir / (snapshot_name + ".sqlite3")
                if target.exists():
                    tmp.unlink()
                    if sha256(target) != snapshot_sha:
                        raise ValueError("The stored experience snapshot failed its integrity check.")
                else:
                    os.replace(tmp, target)
                snap = ExperienceStore(target, read_only=True)
                try:
                    counts = snap.stats()
                finally:
                    snap.close()
            finally:
                store.close()
            settings = SearchSettings(**plan['_settings'])
            settings.experience_mode = mode
            settings.experience_path = str(db_path)
            settings.experience_snapshot_path = str(target)
            settings.experience_snapshot_sha256 = snapshot_sha
            settings.resume_mode = resume
            settings.retain_checkpoints = retain_checkpoints
            settings.meta_routing = meta_routing
            settings.lineage_id = lineage
            settings.validate()
            plan['_settings'] = settings.to_dict()
            shown = settings.to_dict()
            shown['experience_path'] = shown['experience_snapshot_path'] = shown['lineage_id'] = None
            plan['plan']['settings'] = shown
            if settings.confirmation_mode == 'common_cv':
                plan['plan']['confirmation_explanation'] = plan['plan']['confirmation_explanation'].replace(
                    'No local experience is used.',
                    'Local experience is read only; this run writes no experience.' if mode == 'read' else
                    'Only discovery-CV observations are saved locally; confirmation scores and the selected incumbent are not recorded as experience.')
                if resume == 'warm_start':
                    plan['plan']['confirmation_explanation'] += ' Prior recipes are re-evaluated; a revalidated incumbent is included when sufficient finalist slots remain.'
                if retain_checkpoints:
                    plan['plan']['confirmation_explanation'] += ' An authenticated compatible existing checkpoint may be reused; this confirmation run saves no new checkpoint.'
            plan['plan']['experience'] = {'mode':mode, 'resume_mode':resume, 'snapshot_sha256':snapshot_sha,
                'datasets':counts['datasets'], 'configurations':counts['configurations'], 'trials':counts['trials'],
                'meta_routing':meta_routing, 'lineage_known':bool(lineage), 'retain_checkpoints':retain_checkpoints,
                'explanation':((('Prior recipes are re-evaluated. ' if resume == 'warm_start' else 'Fresh search. ') +
                    ('Compatible unrelated local discovery evidence may guide search priorities. '
                    if settings.meta_routing == 'neighbors' else 'Neighbor history does not guide search priorities. ') +
                    ('Local experience is read only; this run writes no experience.' if mode == 'read' else 'Only discovery-CV observations are saved locally.'))
                    if settings.confirmation_mode == 'common_cv' else
                    'Local training-CV history is frozen for this plan. Evaluation data does not teach CeSR.')}
        else:
            plan['plan']['experience'] = {'mode':'off','resume_mode':'off','explanation':'No experience is read or written.'}
        if use_global_policy:
            from paretosignal.cortex.activation import PackageStore
            from paretosignal.cortex.trust import load_trusted_keys
            if mode == 'off' and lineage:
                from paretosignal.automl.contracts import SearchSettings
                settings=SearchSettings(**plan['_settings']);settings.lineage_id=lineage;settings.validate()
                plan['_settings']=settings.to_dict()
            keys_path = self.root / 'intelligence' / 'trusted_keys.json'
            store_path = self.root / 'intelligence' / 'intelligence.sqlite3'
            if not keys_path.is_file() or not store_path.is_file():
                raise ValueError('No trusted experimental intelligence package is installed in this workspace.')
            keys=load_trusted_keys(keys_path); store=PackageStore(store_path,keys)
            try: snapshot=store.frozen_snapshot()
            finally: store.close()
            if snapshot is None:
                raise ValueError('No valid experimental intelligence package is active.')
            plan['_global_snapshot']={'index':base64.b64encode(snapshot['index']).decode('ascii'),
                'package':base64.b64encode(snapshot['package']).decode('ascii'),
                'keys':{k:base64.b64encode(v).decode('ascii') for k,v in keys.items()},
                'index_sha256':snapshot['index_sha256'],'package_sha256':snapshot['package_sha256']}
            plan['plan']['global_intelligence']={'enabled':True,'channel':'pilot','sequence':snapshot['sequence'],
                'package_sha256':snapshot['package_sha256'],'validation_status':'experimental'}
        else:
            plan['plan']['global_intelligence']={'enabled':False}
        if contribute_run:
            from paretosignal.collective.outbox import Outbox
            outbox_path=self.root/'intelligence'/'outbox.sqlite3'
            if not outbox_path.is_file():
                raise ValueError('Configure contribution consent and its destination locally before opting in.')
            outbox=Outbox(outbox_path)
            try:consent=outbox.require_consent()
            finally:outbox.close()
            expected_scope='reviewed_private_aggregate' if private_scope else 'public_development'
            if consent['scope']!=expected_scope:raise ValueError('The selected contribution type differs from the consent for this workspace.')
            plan['_contribution']={'catalogue_id':public_catalogue_id,'scope':expected_scope,'consent_at':consent['granted_at'],'endpoint':consent['endpoint']}
            plan['plan']['collective_contribution']={'enabled':True,'catalogue_id':public_catalogue_id,
                'destination':consent['endpoint'],'scope':expected_scope,
                'notice':'Approved training-only summaries are queued locally after this run; evaluation scores and data rows are excluded.'}
        else:
            plan['plan']['collective_contribution']={'enabled':False}
        plan["dataset_id"] = ident
        identity = plan_identity(plan)
        plan["plan_token"] = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
        atomic_json(folder / "plan.json", plan)
        return public_plan(plan)

    def backup_experience(self):
        from paretosignal.automl.experience import ExperienceStore
        with self.lock:
            path = self.root / 'experience' / 'experience.sqlite3'
            if not path.is_file():
                raise HTTPException(404, 'No local experience exists yet.')
            destination = path.parent / ('backup-' + uuid.uuid4().hex + '.sqlite3')
            store = ExperienceStore(path, read_only=True)
            try:
                store.backup(destination)
            finally:
                store.close()
            return destination

    def clear_experience(self):
        from paretosignal.automl.experience import ExperienceStore
        with self.lock:
            if any(r['status']=='running' for r in self.runs()):
                raise HTTPException(409, 'Stop or finish the current training run before clearing experience.')
            directories=[]
            for folder in (self.root / 'datasets').iterdir():
                snapshot = folder / 'experience-snapshots'
                if snapshot.exists():
                    if folder.is_symlink() or snapshot.is_symlink() or not snapshot.resolve().is_relative_to(folder.resolve()):
                        raise ValueError('Unsafe snapshot directory; experience was not cleared.')
                    directories.append(snapshot)
            path = self.root / 'experience' / 'experience.sqlite3'
            checkpoint_dir = path.with_name(path.name + '.checkpoints')
            if checkpoint_dir.is_symlink():
                raise ValueError('Unsafe checkpoint directory; experience was not cleared.')
            backup_paths = list(path.parent.glob('experience.sqlite3.v*-backup-*.sqlite3')) if path.parent.is_dir() else []
            if any(backup.is_symlink() for backup in backup_paths):
                raise ValueError('Unsafe migration backup path; experience was not cleared.')
            if path.is_file():
                store = ExperienceStore(path)
                try:
                    store.purge()
                finally:
                    store.close()
            for snapshot in directories:
                shutil.rmtree(snapshot)
            if checkpoint_dir.is_dir():
                shutil.rmtree(checkpoint_dir)
            for backup in backup_paths:
                backup.unlink()
            return {'cleared':True, 'model_bundles_deleted':False}

    def _process(self, ident, state):
        existing = self.processes.get(ident)
        if existing is not None:
            try:
                alive = existing.poll() is None if isinstance(existing, subprocess.Popen) else existing.is_running() and existing.status() != psutil.STATUS_ZOMBIE
                return existing if alive else None
            except psutil.Error:
                return None
        identity_file = self.root / "runs" / ident / "process.json"
        if not state.get("pid") and identity_file.is_file():
            state = dict(state, **read_json(identity_file))
        pid = state.get("pid")
        if pid:
            try:
                process = psutil.Process(pid)
                command = process.cmdline()
                expected = str(self.root / "runs" / ident)
                if ("paretosignal.studio.job" in command and expected in command
                    and abs(process.create_time() - state.get("process_created", -1)) < .1):
                    self.processes[ident] = process
                    return process
            except psutil.Error:
                pass
        return None

    def state(self, ident, result=True):
        with self.lock:
            return self._state(ident, result)

    def _state(self, ident, result=True):
        folder = self.run_dir(ident)
        state = read_json(folder / "state.json")
        if state["status"] == "running":
            process = self._process(ident, state)
            if process is None:
                state = read_json(folder / "state.json")
                if state["status"] == "running":
                    state.update(status="interrupted", stage="interrupted", updated_at=now(),
                                 message="The training process stopped before it saved a result.",
                                 error="Training was interrupted. Review the preserved plan and start another run.")
                    atomic_json(folder / "state.json", state)
            else:
                state["elapsed_s"] = max(0, time.time() - state.get("started_epoch", time.time()))
                state["progress"] = min(.99, state["elapsed_s"] / state["budget_s"])
        state.pop("pid", None)
        state.pop("process_created", None)
        state.pop("started_epoch", None)
        if not result:
            if state.get("result"):
                state["score"] = state["result"].get("score")
                state["metric"] = state["result"].get("metric")
                state["selected_name"] = state["result"].get("selected", {}).get("name")
            state.pop("result", None)
            state.pop("events", None)
            state.pop("candidates", None)
        return state

    def runs(self):
        output = []
        for f in sorted((self.root / "runs").glob("*/state.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                output.append(self.state(f.parent.name, result=False))
            except (OSError, ValueError):
                LOG.exception("Could not read a local run record")
        return output

    def start(self, ident, token):
        with self.lock:
            if any(r["status"] == "running" for r in self.runs()):
                raise HTTPException(409, "A search is already running. Let it finish or stop it before starting another.")
            folder = self.dataset_dir(ident)
            if not (folder / "plan.json").is_file():
                raise HTTPException(409, "Review the training plan before starting.")
            plan = read_json(folder / "plan.json")
            identity = plan_identity(plan)
            actual_token = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
            if not token or token != plan["plan_token"] or token != actual_token:
                raise HTTPException(409, "Your request changed. Refresh the interpretation and review the updated plan.")
            if '_global_snapshot' in plan:
                from paretosignal.cortex.activation import PackageStore
                from paretosignal.cortex.trust import load_trusted_keys
                keys_path=self.root/'intelligence'/'trusted_keys.json'
                keys=load_trusted_keys(keys_path)
                store=PackageStore(self.root/'intelligence'/'intelligence.sqlite3',keys)
                try: current=store.frozen_snapshot()
                finally: store.close()
                frozen=plan['_global_snapshot']
                key_values={k:base64.b64encode(v).decode('ascii') for k,v in keys.items()}
                if not current or current['index_sha256']!=frozen['index_sha256'] or current['package_sha256']!=frozen['package_sha256'] or key_values!=frozen['keys']:
                    raise HTTPException(409, 'The intelligence package or trusted keys changed. Review the plan again.')
            if '_contribution' in plan:
                from paretosignal.collective.outbox import Outbox
                outbox=Outbox(self.root/'intelligence'/'outbox.sqlite3')
                try:
                    try: consent=outbox.require_consent()
                    except ValueError as exc: raise HTTPException(409,'Contribution consent changed. Review the plan again.') from exc
                finally: outbox.close()
                if consent['granted_at']!=plan['_contribution']['consent_at'] or consent['endpoint']!=plan['_contribution']['endpoint'] or consent['scope']!=plan['_contribution']['scope']:
                    raise HTTPException(409,'Contribution consent changed. Review the plan again.')
            snapshot_path = plan.get('_settings', {}).get('experience_snapshot_path')
            if snapshot_path:
                snapshot = Path(snapshot_path)
                expected_dir = (folder / 'experience-snapshots').resolve()
                if snapshot.is_symlink() or not snapshot.resolve().is_relative_to(expected_dir) or not snapshot.is_file() or sha256(snapshot) != plan['_settings'].get('experience_snapshot_sha256'):
                    raise HTTPException(409, "The reviewed local experience snapshot changed. Review the plan again.")
            if not plan["ready"]:
                raise HTTPException(422, " ".join(plan.get("questions", [])) or "Complete the prediction settings before training.")
            metadata = read_json(folder / "metadata.json")
            source = folder / metadata["source"]
            if sha256(source) != plan["_source_sha256"]:
                raise HTTPException(409, "The dataset changed. Inspect it again before training.")
            run_id = uuid.uuid4().hex
            dest = self.root / "runs" / run_id
            dest.mkdir()
            state = {"id": run_id, "run_id": run_id, "status": "running", "name": f"Predict {plan['_task']['target']}",
                "dataset_name": metadata["filename"], "goal": plan["_task"]["goal"], "created_at": now(), "updated_at": now(),
                "started_epoch": time.time(), "elapsed_s": 0, "budget_s": plan["_settings"]["time_budget_s"], "progress": 0,
                "stage": "prepare", "message": "Preparing your data and starting an isolated training worker.", "error": None,
                "events": [], "candidates": [], "interpretation": plan["interpretation"], "result": None,
                "priorities": plan["plan"].get("priorities"), "search_depth": plan["_settings"].get("search_depth", "standard")}
            atomic_json(dest / "request.json", {"plan": plan, "source": str(source), "dataset_id": ident})
            atomic_json(dest / "state.json", state)
            environment = os.environ.copy()
            for secret in ('CESR_CONTRIBUTOR_TOKEN','CESR_FORGE_READER_TOKEN','CESR_SIGNING_PASSPHRASE'):
                environment.pop(secret,None)
            environment.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                               TF_CPP_MIN_LOG_LEVEL="2", TF_NUM_INTRAOP_THREADS="1", TF_NUM_INTEROP_THREADS="1")
            environment["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
            with (dest / "training.log").open("w", encoding="utf-8") as log:
                process = subprocess.Popen([sys.executable, "-m", "paretosignal.studio.job", "--run-dir", str(dest)],
                    cwd=PROJECT_ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=os.name == "posix")
            self.processes[run_id] = process
            # Save process identity separately so progress updates cannot lose restart/cancel metadata.
            atomic_json(dest / "process.json", {"pid": process.pid, "process_created": psutil.Process(process.pid).create_time()})
            return {"run_id": run_id, "status": "running"}

    def cancel(self, ident, interrupted=False):
        with self.lock:
            folder = self.run_dir(ident)
            state = read_json(folder / "state.json")
            if state["status"] in TERMINAL:
                return self.state(ident)
            if (folder / "process.json").exists():
                state.update(read_json(folder / "process.json"))
            process = self._process(ident, state)
            owners = []
            if state.get("pid") is not None and state.get("process_created") is not None:
                owners.append((state["pid"], state["process_created"]))
            if process is not None:
                try:
                    parent = psutil.Process(process.pid)
                    # Freeze the controller before taking a descendant snapshot,
                    # so killing a worker cannot cause it to spawn a replacement.
                    try:
                        parent.suspend()
                    except psutil.Error:
                        pass
                    descendants = parent.children(recursive=True)
                    # On Windows a virtual-environment launcher may spawn the
                    # actual Python controller, which owns the experience lease.
                    for child in descendants:
                        try:
                            owners.append((child.pid, child.create_time()))
                        except psutil.Error:
                            pass
                    parent.kill()
                    for child in reversed(descendants):
                        try:
                            if os.name == "posix" and os.getpgid(child.pid) == child.pid:
                                import signal
                                os.killpg(child.pid, signal.SIGKILL)
                            child.kill()
                        except (psutil.Error, ProcessLookupError, PermissionError):
                            pass
                    psutil.wait_procs([parent, *descendants], timeout=2)
                except psutil.Error:
                    pass
            state = read_json(folder / "state.json")
            if state["status"] not in TERMINAL:
                status = "interrupted" if interrupted else "cancelled"
                process_file = folder / "process.json"
                db_path = self.root / 'experience' / 'experience.sqlite3'
                if process_file.is_file() and db_path.is_file():
                    try:
                        from paretosignal.automl.experience import ExperienceStore
                        store = ExperienceStore(db_path)
                        try:
                            for pid, created in owners:
                                store.recover_owner(pid,created,outcome=status,
                                    elapsed_s=max(0,time.time()-state.get('started_epoch',time.time())))
                        finally:
                            store.close()
                    except Exception as exc:
                        state['experience_warning'] = 'Experience recovery could not be completed ('+type(exc).__name__+').'
                state.update(status=status, stage=status, updated_at=now(),
                    message="Search stopped. Your dataset and request are saved; start a new run when ready.",
                    elapsed_s=max(0, time.time()-state.get("started_epoch", time.time())), error=None, result=None)
                atomic_json(folder / "state.json", state)
            return self.state(ident)

    def bundle(self, ident):
        state = self.state(ident)
        if state["status"] != "complete":
            raise HTTPException(409, "Wait for a completed model before predicting or evaluating.")
        with self.lock:
            lock = self.model_locks.setdefault(ident, threading.Lock())
        with lock:
            with self.lock:
                loaded = self.model_cache.get(ident)
            if loaded is None:
                loaded = load_bundle(self.run_dir(ident) / "bundle")
                with self.lock:
                    if len(self.model_cache) >= 3:
                        self.model_cache.pop(next(iter(self.model_cache)))
                    self.model_cache[ident] = loaded
            return loaded

    def close(self):
        for run in self.runs():
            if run["status"] == "running":
                self.cancel(run["id"], interrupted=True)


async def upload_bytes(file):
    try:
        data = await file.read(MAX_UPLOAD + 1)
    finally:
        await file.close()
    if not data:
        raise HTTPException(422, "Choose a file with some examples.")
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Choose a dataset no larger than 32 MB.")
    return data


def prediction_input(path, model, images=False, evaluation=False):
    path = Path(path)
    if path.suffix.lower() == ".zip":
        if not images:
            raise ValueError("This model expects a feature table or signal windows, not images.")
        frame, y, names = read_images(path, labelled=evaluation)
        return frame, y if evaluation else None, names
    if images:
        raise ValueError("For this image model, upload a ZIP of images.")
    if path.suffix.lower() in {".csv", ".tsv"}:
        frame = read_table(path)
        target = model.task.target
        if evaluation and model.task.task == "classification" and target in frame:
            labels = pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else ",",
                                 encoding="utf-8-sig", usecols=[target], dtype=str, keep_default_na=False)[target]
            frame[target] = labels.mask(labels.str.strip().eq(""), np.nan)
        y = frame[target].to_numpy() if target in frame else None
        if evaluation and y is None:
            raise ValueError(f"Include the known answer column {target!r} for evaluation.")
        missing = [c for c in model.feature_names if c not in frame]
        if missing:
            raise ValueError("Missing model inputs: " + ", ".join(missing[:12]))
        return frame[model.feature_names], y, None
    if path.suffix.lower() == ".ts":
        if evaluation:
            data = load_dataset(path, input_kind=model.input_kind)
            values, target_values = data.X, data.y
        else:
            from paretosignal.automl.cli import read_prediction_input
            values, _ = read_prediction_input(path, model)
            target_values = None
        if len(values) > MAX_ROWS or values.size > MAX_CELLS:
            raise ValueError("This prediction file exceeds the local workspace limit.")
        if np.shape(values)[1] != len(model.feature_names):
            raise ValueError("The signal length differs from the trained model.")
        frame = pd.DataFrame(values, columns=model.feature_names) if model.input_kind == "tabular" else values
        return frame, target_values, None
    if path.suffix.lower() == ".npz":
        with zipfile.ZipFile(path) as z:
            if sum(m.file_size for m in z.infolist()) > 160*1024**2:
                raise ValueError("This NPZ expands beyond the local workspace limit.")
        with np.load(path, allow_pickle=False) as data:
            if "X" not in data:
                raise ValueError("A prediction NPZ must contain an X array with the model inputs.")
            X = data["X"]
            if X.ndim == 3 and X.shape[1] == 1:
                X = X[:, 0, :]
            if X.ndim != 2 or len(X) > MAX_ROWS or X.size > MAX_CELLS or X.shape[1] != len(model.feature_names):
                raise ValueError("NPZ X must have the trained model's input width and fit the row/cell limits.")
            if "feature_names" in data and list(map(str, data["feature_names"])) != model.feature_names:
                raise ValueError("NPZ feature_names must match the trained input order.")
            y = data["y"] if "y" in data else None
        if evaluation and y is None:
            raise ValueError("Evaluation NPZ needs a y array with known answers.")
        return pd.DataFrame(X, columns=model.feature_names) if model.input_kind == "tabular" else X, y, None
    raise ValueError("Use CSV, TSV, .ts, or NPZ with the same inputs as training.")


def create_app(workspace=None, static_root=None):
    manager = RunManager(workspace or os.environ.get("CESR_WORKSPACE", PROJECT_ROOT / "workspace"))

    @asynccontextmanager
    async def lifespan(app):
        yield
        manager.close()

    app = FastAPI(title="CeSR Model Studio", version="0.17.1", lifespan=lifespan)
    app.state.manager = manager

    @app.middleware("http")
    async def local_origin(request: Request, call_next):
        # A local service should not accept a drive-by browser request from another website.
        origin = request.headers.get("origin")
        if origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
            return JSONResponse({"detail": "Open CeSR directly in its local browser tab."}, status_code=403)
        host = request.url.hostname
        if host not in {"localhost", "127.0.0.1", "::1", "testserver"}:
            return JSONResponse({"detail": "This CeSR workspace accepts local connections only."}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        return response

    @app.exception_handler(ValueError)
    async def value_error(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.exception_handler(InspectionFailure)
    async def inspection_error(request, exc):
        LOG.exception("Internal data inspection failed", exc_info=exc)
        return JSONResponse({"detail": "CeSR could not finish checking this file. Retry the data review; if this repeats, share the error details from the terminal.",
                             "error_code": "internal_inspection_error"}, status_code=500)

    @app.exception_handler(Exception)
    async def unexpected_error(request, exc):
        LOG.exception("Local API request failed", exc_info=exc)
        return JSONResponse({"detail": "This action could not finish. Your saved runs are preserved; check the local terminal for details."}, status_code=500)

    @app.get("/api/health")
    def health():
        from paretosignal.automl.registry import list_pipelines, availability
        specs = list_pipelines()
        return {"version": "0.17.1", "status": "ready", "active_run": next((r["id"] for r in manager.runs() if r["status"] == "running"), None),
                "limits": {"upload_mb": 32, "max_rows": MAX_ROWS}, "formats": ["csv", "tsv", "ts", "npz", "zip"],
                "catalogue": {"total": len(specs), "available": sum(availability(s)[0] for s in specs)},
                "capabilities": {"local": True, "categorical_tables": True, "signal_windows": True,
                    "image_baselines": True, "independent_evaluation": True, "audits": True, "pretrained_selector": False,
                    "objective_priorities": True, "search_depths": ["quick", "standard", "deep"]}}

    @app.post("/api/inspect")
    async def inspect(dataset: UploadFile = File(...), goal: str = Form("", max_length=4000), options: str = Form("{}", max_length=20000)):
        try:
            choices = json.loads(options)
        except json.JSONDecodeError as exc:
            raise ValueError("Prediction settings could not be read.") from exc
        data = await upload_bytes(dataset)
        ident = await run_in_threadpool(manager.upload, data, dataset.filename or "dataset.csv")
        return await run_in_threadpool(manager.interpret, ident, goal, choices)

    @app.post("/api/interpret")
    async def interpret(body: dict[str, Any]):
        return await run_in_threadpool(manager.interpret, body.get("dataset_id"), body.get("goal", ""), body.get("options", {}))

    @app.post("/api/runs")
    def start_run(body: dict[str, Any]):
        return manager.start(body.get("dataset_id"), body.get("plan_token"))

    @app.get("/api/experience/backup")
    def backup_experience():
        from starlette.background import BackgroundTask
        path = manager.backup_experience()
        return FileResponse(path, media_type="application/vnd.sqlite3", filename="CeSR_experience_backup.sqlite3",
                            background=BackgroundTask(path.unlink, missing_ok=True))

    @app.post("/api/experience/clear")
    def clear_experience(body: dict[str, Any]):
        if body.get('confirm') is not True:
            raise HTTPException(422, 'Confirm clearing local experience.')
        return manager.clear_experience()

    @app.get('/api/collective/status')
    async def collective_status():
        from paretosignal.collective.outbox import Outbox
        path=manager.root/'intelligence'/'outbox.sqlite3'
        if not path.is_file():
            return {'mode':'offline','revoked':True,'endpoint':None,'counts':{}}
        outbox=Outbox(path)
        try:return outbox.status()
        finally:outbox.close()

    @app.post('/api/collective/leave')
    async def collective_leave(request: Request):
        value=await request.json()
        if not isinstance(value,dict) or value != {'confirm':True}:
            raise HTTPException(422,'Confirm that you want to stop sharing and remove unsent records.')
        from paretosignal.collective.outbox import Outbox
        path=manager.root/'intelligence'/'outbox.sqlite3'
        if path.is_file():
            outbox=Outbox(path)
            try:outbox.configure('offline')
            finally:outbox.close()
        return {'mode':'offline','unsent_removed':True,'remote_deletion':'not_requested'}

    @app.post('/api/collective/sync')
    async def collective_sync():
        def run_sync():
            from paretosignal.collective.outbox import Outbox
            from paretosignal.collective.client import sync_once
            from paretosignal.collective.credentials import get_credential
            path=manager.root/'intelligence'/'outbox.sqlite3'
            if not path.is_file():raise ValueError('Contribution consent has not been configured.')
            outbox=Outbox(path)
            try:
                consent=outbox.require_consent()
                token=get_credential(manager.root)
                return sync_once(outbox,consent['endpoint'],token,allow_loopback_http=os.environ.get('CESR_LOCAL_NEXUS_TEST')=='1')
            finally:outbox.close()
        return await run_in_threadpool(run_sync)

    @app.get('/api/collective/preview-next')
    async def collective_preview_next():
        from paretosignal.collective.outbox import Outbox
        from paretosignal.collective.contracts import strict_load
        from paretosignal.collective.client import utcnow
        path=manager.root/'intelligence'/'outbox.sqlite3'
        if not path.is_file():raise ValueError('Contribution consent has not been configured.')
        outbox=Outbox(path)
        try:
            consent=outbox.require_consent()
            row=outbox.db.execute("SELECT payload,consent_at FROM batches WHERE state IN ('pending','retry_wait') AND (next_attempt_at IS NULL OR next_attempt_at<=?) ORDER BY created_at LIMIT 1",(utcnow(),)).fetchone()
            if not row:return {'status':'empty'}
            if row['consent_at']!=consent['granted_at']:raise ValueError('Contribution consent has changed; review again.')
            return {'status':'ready','destination':consent['endpoint'],'payload':strict_load(row['payload'])}
        finally:outbox.close()

    @app.post('/api/collective/join')
    async def collective_join(request: Request):
        value=await request.json()
        if not isinstance(value,dict) or set(value)!={'token','scope','authorized','unrestricted_confirmed'} or value['authorized'] is not True or value['scope'] not in ('public_development','reviewed_private_aggregate') or type(value['unrestricted_confirmed']) is not bool:
            raise HTTPException(422,'Confirm the contribution scope and authorization.')
        def join():
            from paretosignal.collective.credentials import save_credential,valid_token
            from paretosignal.collective.configuration import read_config
            from paretosignal.collective.outbox import Outbox
            if not valid_token(value['token']):raise ValueError('Invalid contributor credential')
            if value['scope']=='reviewed_private_aggregate' and not value['unrestricted_confirmed']:raise ValueError('Confirm that the data are not restricted or regulated')
            config=read_config(manager.root)
            with manager.lock:
                outbox=Outbox(manager.root/'intelligence'/'outbox.sqlite3')
                try:
                    save_credential(manager.root,value['token'])
                    outbox.configure('contribute',authorized=True,scope=value['scope'],private_authorized=value['scope']=='reviewed_private_aggregate',unrestricted_confirmed=value['unrestricted_confirmed'],endpoint=config['nexus_endpoint'],allow_loopback_http=config['local_test'] and os.environ.get('CESR_LOCAL_NEXUS_TEST')=='1')
                    return outbox.status()
                finally:outbox.close()
        return await run_in_threadpool(join)

    @app.post('/api/collective/receive-only')
    async def collective_receive_only(request: Request):
        value=await request.json()
        if value != {'confirm':True}:raise HTTPException(422,'Confirm receive-only mode and removal of unsent contributions.')
        from paretosignal.collective.outbox import Outbox
        outbox=Outbox(manager.root/'intelligence'/'outbox.sqlite3')
        try:outbox.configure('receive_only');return outbox.status()
        finally:outbox.close()

    @app.post('/api/collective/withdraw-all')
    async def collective_withdraw_all(request: Request):
        value=await request.json()
        if value != {'confirm':True}:raise HTTPException(422,'Confirm the remote deletion request.')
        def remove():
            from paretosignal.collective.outbox import Outbox
            from paretosignal.collective.credentials import get_credential
            from paretosignal.collective.client import withdraw
            path=manager.root/'intelligence'/'outbox.sqlite3'
            if not path.is_file():raise ValueError('There is no contribution history to withdraw')
            outbox=Outbox(path)
            try:
                endpoint=outbox.status()['endpoint']
                pending=outbox.db.execute("SELECT request_id FROM withdrawal_requests WHERE scope='all' AND state='pending' ORDER BY created_at DESC LIMIT 1").fetchone()
                result=withdraw(outbox,endpoint,get_credential(manager.root),scope='all',request_id=pending['request_id'] if pending else None,allow_loopback_http=os.environ.get('CESR_LOCAL_NEXUS_TEST')=='1',allow_offline_request=True)
                if result['status']=='complete':outbox.configure('offline')
                return result
            finally:outbox.close()
        return await run_in_threadpool(remove)

    @app.post('/api/collective/update')
    async def collective_update():
        def update():
            from paretosignal.collective.configuration import read_config
            from paretosignal.collective.outbox import Outbox
            from paretosignal.cortex.activation import PackageStore
            from paretosignal.cortex.trust import load_trusted_keys
            from paretosignal.cortex.update import check_update
            config=read_config(manager.root)
            if not config['release_source']:raise ValueError('The operator has not configured an intelligence release source')
            folder=manager.root/'intelligence';outbox=Outbox(folder/'outbox.sqlite3')
            try:
                store=PackageStore(folder/'intelligence.sqlite3',load_trusted_keys(folder/'trusted_keys.json'))
                try:return check_update(outbox,store,config['release_source'],allow_loopback_http=config['local_test'] and os.environ.get('CESR_LOCAL_NEXUS_TEST')=='1')
                finally:store.close()
            finally:outbox.close()
        return await run_in_threadpool(update)

    @app.get("/api/runs")
    def list_runs():
        return {"runs": manager.runs()}

    @app.get("/api/runs/{ident}")
    def run_state(ident: str):
        return manager.state(ident)

    @app.post("/api/runs/{ident}/cancel")
    def cancel(ident: str):
        return manager.cancel(ident)

    @app.get("/api/runs/{ident}/download/{kind}")
    def download(ident: str, kind: str):
        folder = manager.run_dir(ident)
        files = {"model": (folder / "trained_model.zip", "application/zip", "CeSR_trained_model.zip"),
                 "report": (folder / "bundle/report.json", "application/json", "CeSR_training_report.json"),
                 "readable-report": (folder / "bundle/readable_report.md", "text/markdown", "CeSR_model_report.md"),
                 "leaderboard": (folder / "bundle/leaderboard.csv", "text/csv", "CeSR_model_comparison.csv"),
                 "audit": (folder / "audit.json", "application/json", "CeSR_search_audit.json")}
        if kind not in files or not files[kind][0].is_file():
            raise HTTPException(404, "This download is not ready yet.")
        path, media, name = files[kind]
        return FileResponse(path, media_type=media, filename=name)

    @app.get("/api/runs/{ident}/audit")
    def get_audit(ident: str):
        path = manager.run_dir(ident) / "audit.json"
        return read_json(path) if path.is_file() else {}

    @app.get("/api/audits")
    def audits():
        rows = []
        for run in manager.runs():
            path = manager.run_dir(run["id"]) / "audit.json"
            if path.is_file():
                rows.append({"run_id": run["id"], "name": run["name"], "status": run["status"], "audit": read_json(path)})
        studies = []
        for f in sorted((PROJECT_ROOT / "reports/v15_validation").glob("*/summary.json")):
            studies.append({"name": f.parent.name, "summary": read_json(f), "download_url": f"/api/studies/{f.parent.name}",
                            "version": "0.15.0", "historical": True,
                            "scope": "Historical v0.15 development evaluation; not a v0.16 accuracy result."})
        return {"runs": rows, "studies": studies}

    @app.get("/api/studies/{name}")
    def study(name: str):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            raise HTTPException(404)
        path = PROJECT_ROOT / "reports/v15_validation" / name / "summary.json"
        if not path.is_file():
            raise HTTPException(404, "That study summary was not found.")
        return FileResponse(path, media_type="application/json", filename=f"CeSR_{name}_audit.json")

    async def store_predict_file(ident, dataset):
        data = await upload_bytes(dataset)
        suffix = Path(dataset.filename or "data.csv").suffix.lower()
        if suffix not in {".csv", ".tsv", ".ts", ".npz", ".zip"}:
            raise ValueError("Choose a supported data file.")
        token = uuid.uuid4().hex
        folder = manager.run_dir(ident) / "predictions" / token
        folder.mkdir(parents=True)
        path = folder / ("input" + suffix)
        path.write_bytes(data)
        return token, folder, path

    def calculate_prediction(ident, token, folder, path, evaluate=False, reference=None):
        model = manager.bundle(ident)
        request = read_json(manager.run_dir(ident) / "request.json")
        images = Path(request["source"]).suffix.lower() == ".zip"
        X, y, names = prediction_input(path, model, images, evaluate)
        predictions = model.predict(X)
        frame = pd.DataFrame({"row": np.arange(1, len(predictions)+1), "prediction": predictions})
        if names is not None:
            frame.insert(1, "image", names)
        if evaluate:
            frame["actual"] = y
        frame.to_csv(folder / "predictions.csv", index=False)
        warnings = []
        if not evaluate:
            return json_safe({"columns": list(frame), "rows": frame.head(100).values.tolist(), "total_rows": len(frame),
                "download_url": f"/api/runs/{ident}/predictions/{token}/csv", "warnings": warnings})
        from paretosignal.automl.audits import error_analysis, compare_reference, overlap_diagnostic
        evaluation = model.evaluate(X, y)
        metric = model.report["metric"]
        score = evaluation["metrics"].get(metric)
        warnings.append("This file was scored after model selection and did not change the fitted model. Confirm that it was excluded from training and earlier development.")
        train = prepare_data(Path(request["source"]), model.task)
        overlap_report = overlap_diagnostic(train.X, train.y, X, y)
        overlap = overlap_report["matching_predictor_rows"]
        if overlap:
            warnings.append(f"{overlap} evaluation input row(s) exactly match training inputs. This is not a clean independent assessment of those rows.")
        target_range = None if model.task.task == "classification" else (float(np.min(train.y)), float(np.max(train.y)))
        result = {"metrics": evaluation["metrics"], "metric": metric, "metric_label": METRIC_LABELS.get(metric, metric), "score": score,
                  "reference_score": reference, "reference_met": None, "training_input_overlap": overlap,
                  "overlap": overlap_report,
                  "error_analysis": error_analysis(y, predictions, model.task.task, class_names=model.classes_, train_target_range=target_range),
                  "warnings": warnings, "download_url": f"/api/runs/{ident}/predictions/{token}/evaluation",
                  "predictions_url": f"/api/runs/{ident}/predictions/{token}/csv", "model_refitted": False}
        if reference is not None and score is not None:
            result["reference_met"] = compare_reference(score, reference, metric)["reference_met"]
        atomic_json(folder / "evaluation.json", result)
        return json_safe(result)

    @app.post("/api/runs/{ident}/predict")
    async def predict(ident: str, dataset: UploadFile = File(...)):
        await run_in_threadpool(manager.bundle, ident)
        token, folder, path = await store_predict_file(ident, dataset)
        return await run_in_threadpool(calculate_prediction, ident, token, folder, path)

    @app.post("/api/runs/{ident}/evaluate")
    async def evaluate(ident: str, dataset: UploadFile = File(...), reference_score: str = Form("")):
        await run_in_threadpool(manager.bundle, ident)
        reference = float(reference_score) if reference_score.strip() else None
        if reference is not None and not np.isfinite(reference):
            raise ValueError("A reference score must be a finite number.")
        token, folder, path = await store_predict_file(ident, dataset)
        return await run_in_threadpool(calculate_prediction, ident, token, folder, path, True, reference)

    @app.get("/api/runs/{ident}/predictions/{token}/{kind}")
    def prediction_download(ident: str, token: str, kind: str):
        folder = manager.run_dir(ident) / "predictions" / valid_id(token)
        filename = {"csv": "predictions.csv", "evaluation": "evaluation.json"}.get(kind)
        if filename is None or not (folder / filename).is_file():
            raise HTTPException(404, "This result was not found.")
        return FileResponse(folder / filename, filename=filename, media_type="text/csv" if kind == "csv" else "application/json")

    @app.get("/api/samples")
    def samples():
        return {"samples": [
            {"id": "homes", "name": "Home prices", "description": "Generated practice data with numeric and categorical inputs.",
             "goal": "Predict the sale price of a home from its size, age, bedrooms, and neighbourhood.", "filename": "cesr_example_homes.csv", "options": {"target": "sale_price", "task": "regression"}},
            {"id": "signals", "name": "Signal patterns", "description": "Generated waveform windows with three labelled patterns.",
             "goal": "Classify each signal window into its pattern. Each row contains ordered waveform samples.", "filename": "cesr_example_signals.csv", "options": {"target": "pattern", "input_kind": "signal_window", "task": "classification"}},
            {"id": "groups", "name": "Machine groups", "description": "Generated repeated measurements from separate machines.",
             "goal": "Predict output for new machines. Keep measurements from the same machine together.", "filename": "cesr_example_groups.csv", "options": {"target": "output", "task": "regression", "group_column": "machine_id", "split": "group"}}]}

    @app.get("/api/samples/{ident}")
    def sample(ident: str):
        rng = np.random.default_rng(20261124)
        n = 180
        if ident == "homes":
            area = rng.uniform(650, 3800, n).round()
            age = rng.integers(0, 70, n)
            bedrooms = np.clip((area/650+rng.normal(0,.4,n)).round(), 1, 6).astype(int)
            neighbourhood = rng.choice(["North", "Central", "Riverside"], n)
            price = 60000 + area*165 - age*780 + (neighbourhood=="Central")*42000 + rng.normal(0,18000,n)
            frame = pd.DataFrame({"area_sqft":area,"age_years":age,"bedrooms":bedrooms,"neighbourhood":neighbourhood,"sale_price":price.round()})
        elif ident == "signals":
            labels = np.arange(n)%3
            x = np.linspace(0, 2*np.pi, 64)
            values = np.array([np.sin(x*(label+1)+rng.uniform(0,.3)) + rng.normal(0,.15,64) for label in labels])
            frame = pd.DataFrame(values.round(5), columns=[f"sample_{i}" for i in range(64)])
            frame["pattern"] = np.array(["slow", "medium", "fast"])[labels]
        elif ident == "groups":
            machine = np.repeat(np.arange(30),6)
            load = rng.uniform(0,100,n)
            temperature = rng.normal(45,8,n)
            frame = pd.DataFrame({"machine_id":machine,"load":load.round(2),"temperature":temperature.round(2),
                                  "output":(30+1.8*load-.4*temperature+rng.normal(0,4,n)).round(3)})
        else:
            raise HTTPException(404, "Choose one of the available examples.")
        return Response(frame.to_csv(index=False), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="cesr_example_{ident}.csv"'})

    static = Path(static_root or PROJECT_ROOT / "static")
    if static.is_dir():
        app.mount("/static", StaticFiles(directory=static), name="static")

    @app.get("/")
    def index():
        return FileResponse(static / "index.html")

    return app
