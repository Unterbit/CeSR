"""Opt-in private incumbent checkpoints, authenticated before model loading.

Receipts and OOF predictions are local private artifacts, never transfer data.
No checkpoint is accepted unless signed with this workspace's local secret.
"""
from __future__ import annotations
import hashlib
import hmac
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile

import numpy as np
import pandas as pd

from .experience import canonical


def _feed(h, tag, payload=b''):
    h.update(tag + len(payload).to_bytes(8, 'big') + payload)


def _scalar(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return b'n', b''
    if isinstance(value, np.generic):
        if isinstance(value, np.datetime64):
            if np.isnat(value): return b'n', b''
            return b't', str(value.astype('datetime64[ns]')).encode('ascii')
        value = value.item()
    if isinstance(value, bool): return b'b', b'1' if value else b'0'
    if isinstance(value, int): return b'i', str(value).encode('ascii')
    if isinstance(value, float):
        if math.isnan(value): return b'n', b''
        return b'f', struct.pack('>d', value)
    if isinstance(value, str): return b's', value.encode('utf-8')
    if isinstance(value, bytes): return b'y', value
    if isinstance(value, pd.Timestamp): return b't', value.isoformat().encode('utf-8')
    raise ValueError('Unsupported data type for strict checkpoint identity')


def strict_data_digest(*values):
    """SHA-256 over ordered typed cells/schema; never persists cell values."""
    h=hashlib.sha256()
    _feed(h,b'v',b'cesr-strict-content-v1')
    for value in values:
        if value is None:
            _feed(h,b'N');continue
        frame=value if isinstance(value,pd.DataFrame) else pd.DataFrame(np.asarray(value))
        _feed(h,b'S',canonical({'shape':list(frame.shape),'columns':[str(c) for c in frame.columns],
                                 'dtypes':[str(d) for d in frame.dtypes]}).encode('utf-8'))
        for column in frame.columns:
            # The per-cell type and explicit lengths avoid ambiguous encodings.
            for item in frame[column].array:
                tag, payload = _scalar(item)
                _feed(h,tag,payload)
    return h.hexdigest()


def _sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):h.update(block)
    return h.hexdigest()


def _safe(path):
    path=Path(path).absolute()
    if path.is_symlink() or any(p.is_symlink() for p in path.parents):
        raise ValueError('Checkpoint path must not traverse symlinks')
    return path


def _secret(root, *, create):
    key_path=_safe(root/'local.key')
    if create:
        root.mkdir(mode=0o700,parents=True,exist_ok=True)
        try:
            fd=os.open(key_path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        except FileExistsError:
            pass
        else:
            with os.fdopen(fd,'wb') as out:out.write(os.urandom(32))
    if not key_path.is_file() or key_path.stat().st_size!=32:
        raise ValueError('Local checkpoint key is absent or invalid')
    if os.name=='posix' and key_path.stat().st_mode & 0o077:
        raise ValueError('Local checkpoint key is not private')
    return key_path.read_bytes()


def save_checkpoint(database_path, *, model_path, row, result, strict_identity, evaluation_signature, policy_signature, environment_digest, trial_id):
    root=_safe(Path(database_path).absolute().with_name(Path(database_path).name+'.checkpoints'))
    key=_secret(root,create=True)
    temp=Path(tempfile.mkdtemp(prefix='.pending-',dir=root))
    try:
        model=_safe(temp/'model.joblib'); shutil.copyfile(_safe(model_path),model); os.chmod(model,0o600)
        arrays={}
        for name in ('oof','oof_mask','oof_proba','oof_decision'):
            val=result.get(name)
            if val is not None:
                arr=np.asarray(val)
                if arr.dtype.kind not in 'biuf':raise ValueError('Checkpoint predictions must be numerical')
                arrays[name]=arr
        if not {'oof','oof_mask'} <= arrays.keys():raise ValueError('Checkpoint needs aligned validation predictions')
        oof=temp/'oof.npz';np.savez_compressed(oof,**arrays);os.chmod(oof,0o600)
        keep=('pipeline_id','name','family','representation','backend','params','seed','resource','complexity','score','loss','fold_scores','fold_count','model_bytes','latency_ms_per_row','export_verified','equation','equation_details')
        safe_row={k:row.get(k) for k in keep}
        # metadata is constrained to current local engine output and JSON only.
        manifest={'format':'cesr-incumbent-checkpoint-v1','strict_identity':strict_identity,'evaluation_signature':evaluation_signature,
                  'policy_signature':policy_signature,'environment_digest':environment_digest,'trial_id':trial_id,
                  'model_sha256':_sha(model),'oof_sha256':_sha(oof),'row':safe_row}
        raw=canonical(manifest).encode('utf-8');signature=hmac.new(key,raw,hashlib.sha256).hexdigest()
        (temp/'manifest.json').write_bytes(raw);os.chmod(temp/'manifest.json',0o600)
        destination=_safe(root/signature)
        if destination.exists():raise ValueError('Checkpoint receipt already exists')
        os.replace(temp,destination)
        return signature
    finally:
        if temp.exists():shutil.rmtree(temp)


def load_checkpoint(database_path, receipt, *, strict_identity, evaluation_signature, policy_signature, environment_digest, trial_id, n_rows):
    """Authenticate metadata and bytes. Caller must verify model in bounded worker."""
    if not isinstance(receipt,str) or not re.fullmatch('[0-9a-f]{64}',receipt):raise ValueError('Invalid checkpoint receipt')
    root=_safe(Path(database_path).absolute().with_name(Path(database_path).name+'.checkpoints'))
    key=_secret(root,create=False);folder=_safe(root/receipt)
    if not folder.is_dir():raise ValueError('Checkpoint is absent')
    path=_safe(folder/'manifest.json');raw=path.read_bytes()
    if len(raw)>128*1024 or not hmac.compare_digest(hmac.new(key,raw,hashlib.sha256).hexdigest(),receipt):
        raise ValueError('Checkpoint receipt authentication failed')
    meta=json.loads(raw)
    expected={'format':'cesr-incumbent-checkpoint-v1','strict_identity':strict_identity,'evaluation_signature':evaluation_signature,
              'policy_signature':policy_signature,'environment_digest':environment_digest,'trial_id':trial_id}
    if any(meta.get(k)!=v for k,v in expected.items()):raise ValueError('Checkpoint context is incompatible')
    model=_safe(folder/'model.joblib');oof=_safe(folder/'oof.npz')
    if _sha(model)!=meta['model_sha256']:raise ValueError('Checkpoint model failed integrity verification')
    raw_oof=oof.read_bytes()
    if hashlib.sha256(raw_oof).hexdigest()!=meta['oof_sha256']:raise ValueError('Checkpoint predictions failed integrity verification')
    with np.load(io.BytesIO(raw_oof),allow_pickle=False) as data:
        if not {'oof','oof_mask'} <= set(data.files) or set(data.files)-{'oof','oof_mask','oof_proba','oof_decision'}:raise ValueError('Invalid checkpoint prediction arrays')
        arrays={k:np.asarray(data[k]) for k in data.files}
    if any(a.dtype.kind not in 'biuf' or len(a)!=n_rows for a in arrays.values()):raise ValueError('Invalid checkpoint prediction dimensions')
    if arrays['oof'].ndim!=1 or arrays['oof_mask'].ndim!=1 or arrays['oof_mask'].dtype.kind!='b':raise ValueError('Invalid checkpoint validation mask')
    if not np.any(arrays['oof_mask']) or not np.all(np.isfinite(arrays['oof'][arrays['oof_mask']])):raise ValueError('Invalid checkpoint validation predictions')
    return {'row':meta['row'],'model_path':str(model),'model_sha256':meta['model_sha256'],**arrays}


def copy_verified_model(saved, destination):
    """Copy into the private search directory, then hash the exact copied bytes."""
    destination = _safe(destination)
    fd = os.open(destination,os.O_WRONLY | os.O_CREAT | os.O_EXCL,0o600)
    try:
        with os.fdopen(fd,'wb') as output, _safe(saved['model_path']).open('rb') as source:
            shutil.copyfileobj(source,output,length=1024*1024)
        if _sha(destination) != saved['model_sha256']:
            raise ValueError('Checkpoint changed while it was copied')
        return str(destination)
    except BaseException:
        destination.unlink(missing_ok=True)
        raise


def discard_checkpoint(database_path, receipt):
    if not isinstance(receipt,str) or not re.fullmatch('[0-9a-f]{64}',receipt):
        raise ValueError('Invalid checkpoint receipt')
    root=_safe(Path(database_path).absolute().with_name(Path(database_path).name+'.checkpoints'))
    folder=_safe(root/receipt)
    if folder.is_dir():shutil.rmtree(folder)


def verify_observations(saved, prior, *, y, splits, metric, positive_index, n_classes):
    """Recompute recorded scores on the same training-only folds and masks."""
    from .metrics import score_predictions, loss_from_score
    row=saved['row'];pred=saved['oof'];mask=saved['oof_mask']
    stored_params=json.loads(prior['params_json'])
    if row.get('family') == 'ensemble':
        recipe = row.get('params',{})
        matches=all(recipe.get(k)==stored_params.get(k) for k in ('members','weights','weight_configurations_evaluated'))
    else:
        matches=row.get('params') == stored_params
    if row.get('pipeline_id') != prior['pipeline_id'] or not matches:
        raise ValueError('Checkpoint recipe does not match the ledger')
    if row.get('fold_count') != len(splits) or len(row.get('fold_scores') or []) != len(splits):
        raise ValueError('Checkpoint folds are incomplete')
    expected=np.zeros(len(y),dtype=bool)
    for _,valid in splits: expected[valid]=True
    if not np.array_equal(mask,expected):raise ValueError('Checkpoint fold mask differs')
    proba=saved.get('oof_proba');decision=saved.get('oof_decision')
    if proba is not None and (n_classes is None or proba.ndim!=2 or proba.shape!=(len(y),n_classes) or not np.isfinite(proba[mask]).all()):
        raise ValueError('Checkpoint probabilities do not match task')
    if decision is not None and (not np.isfinite(decision[mask]).all()):raise ValueError('Invalid checkpoint decision scores')
    scores=[]
    for _,valid in splits:
        score=score_predictions(y[valid],pred[valid],metric,
            proba=None if proba is None else proba[valid],decision=None if decision is None else decision[valid],positive_index=positive_index)
        scores.append(float(score))
    if not np.allclose(scores,row['fold_scores'],rtol=1e-10,atol=1e-12) or not math.isclose(float(np.mean(scores)),float(prior['score']),rel_tol=1e-10,abs_tol=1e-12):
        raise ValueError('Checkpoint score does not match stored training evidence')
    if not math.isclose(loss_from_score(float(np.mean(scores)),metric),float(prior['loss']),rel_tol=1e-10,abs_tol=1e-12):
        raise ValueError('Checkpoint loss does not match stored training evidence')
    return scores
