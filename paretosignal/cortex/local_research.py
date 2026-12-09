"""Explicitly local, provenance-checked empirical Cortex research policies.

This separate format is not a pilot release, is not accepted by Nexus or the
production package updater, and cannot activate the disabled learned policy.
All inputs are training-only ledgers and matching reviewed local datasets.
"""
from __future__ import annotations
import base64
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from urllib.parse import quote
import sqlite3
import zipfile

import numpy as np
import pandas as pd
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from sklearn.preprocessing import LabelEncoder
from paretosignal.automl.data import dataset_fingerprint, profile_data
from paretosignal.automl.experience import lineage_digest
from paretosignal.automl.validation import make_splits
from paretosignal.collective.contracts import CATALOGUE, CATALOGUE_DIGEST, encode, valid_recipe
from paretosignal.collective.privacy import _bin, _fraction

MAX_BYTES=64*1024*1024


def _valid_local_recipe(pipeline, params, *, extended=False):
    """Allow strictly bounded local symbolic recipes without changing Nexus."""
    if valid_recipe(pipeline, params):
        return True
    # Local v3 records these exact built-in defaults, which the public v1
    # catalogue cannot describe. Do not widen Nexus or accept arbitrary values.
    supported_defaults={f'{task}.tabular.raw.{family}' for task, families in (
        ('classification',('hist_gradient_boosting','rbf_svm','gradient_boosting','xgboost','lightgbm','catboost')),
        ('regression',('hist_gradient_boosting','rbf_svr','gradient_boosting','xgboost','lightgbm','catboost'))) for family in families}
    if extended and pipeline in supported_defaults and isinstance(params,dict):
        from paretosignal.automl.registry import get_pipeline, default_parameters
        try:
            return encode(params)==encode(default_parameters(get_pipeline(pipeline)))
        except (ValueError,TypeError,KeyError):
            return False
    if not isinstance(params, dict) or pipeline not in {
        'regression.tabular.raw.sparse_equation', 'regression.tabular.raw.equation_network',
        'regression.tabular.raw.pysr'}:
        return False
    def num(k, lo, hi):
        return type(params.get(k)) in (int,float) and math.isfinite(params[k]) and lo <= params[k] <= hi
    def integer(k, lo, hi):
        return type(params.get(k)) is int and lo <= params[k] <= hi
    if params.get('scaler') != 'standard' or not integer('max_features',1,8):
        return False
    family = pipeline.rsplit('.',1)[1]
    if family == 'sparse_equation':
        return (set(params)=={'scaler','max_features','alpha','max_terms','nonlinear'} and
                num('alpha',1e-6,1) and integer('max_terms',1,40) and type(params['nonlinear']) is bool)
    if family == 'equation_network':
        return (set(params)=={'scaler','max_features','units','alpha','max_iter','restarts','prune_threshold'} and
                integer('units',1,4) and num('alpha',1e-6,1) and integer('max_iter',1,1000) and
                integer('restarts',1,8) and num('prune_threshold',0,1))
    return (set(params)=={'scaler','max_features','niterations','timeout_s','maxsize','operators'} and
            integer('niterations',1,1000) and num('timeout_s',1,3600) and integer('maxsize',1,100) and
            params['operators'] in ('polynomial','general'))


def _valid_task(task, metric):
    return ((task == 'classification' and metric in ('accuracy','balanced_accuracy','f1_macro')) or
            (task == 'regression' and metric in ('rmse','mae','r2')))


def _read(path, expected=None):
    path=Path(path).expanduser().absolute()
    if path.is_symlink() or any(p.is_symlink() for p in path.parents if p.exists()) or not path.is_file():
        raise ValueError('Research source must be a regular local file without symlinks')
    if path.stat().st_size>MAX_BYTES:raise ValueError('Research source exceeds size limit')
    raw=path.read_bytes();digest=hashlib.sha256(raw).hexdigest()
    if expected is not None and digest!=expected:raise ValueError('Research source checksum mismatch')
    return raw,digest


def _profile(profile):
    return {'rows_log2_bin':_bin(profile['n_rows'],30),'features_log2_bin':_bin(profile['n_features'],24),
            'missing_bin':_fraction(profile.get('missing_fraction')),
            'imbalance_bin':_fraction(1/max(1,profile['class_imbalance'])) if profile.get('class_imbalance') else None}


def fit_sources(manifest, *, excluded_lineages=()):
    """Fit ranks from matched, immutable training data and full-CV ledgers.

    Source attribution/rights and independence are declared, not established
    by hashes. Group splits are recomputed using the actual groups and seed.
    """
    import io
    if not isinstance(manifest,dict) or set(manifest)!={'format','sources'} or manifest['format']!=1:
        raise ValueError('Use research source manifest format 1')
    sources=manifest['sources'];excluded=set(excluded_lineages)
    if not isinstance(sources,list) or not 1<=len(sources)<=100:raise ValueError('Provide 1 to 100 training sources')
    by_task=defaultdict(lambda:defaultdict(list));profiles={};provenance=[];lineages=set();events=0;requires_v3=False
    required={'lineage','dataset_path','dataset_sha256','ledger_path','ledger_sha256','task','metric','split','folds','source_url','license_url','frame_columns'}
    for source in sources:
        if not isinstance(source,dict) or set(source)!=required:raise ValueError('Invalid source manifest entry')
        lineage=source['lineage']
        if not isinstance(lineage,str) or not lineage.strip() or len(lineage)>256 or lineage in lineages:
            raise ValueError('Every source needs a unique declared lineage')
        lineages.add(lineage)
        if lineage in excluded:continue
        if not _valid_task(source['task'],source['metric']) or source['split'] not in ('iid','group') or type(source['folds']) is not int or not 2<=source['folds']<=10:
            raise ValueError('Unsupported training task or split')
        if type(source['frame_columns']) is not bool or any(not isinstance(source[k],str) or not source[k].startswith('https://') for k in ('source_url','license_url')):
            raise ValueError('Document public source and license URLs')
        raw,data_sha=_read(source['dataset_path'],source['dataset_sha256'])
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            if sum(item.file_size for item in archive.infolist())>256*1024*1024:
                raise ValueError('Research dataset expands beyond the local limit')
        with np.load(io.BytesIO(raw),allow_pickle=False) as z:
            X=np.asarray(z['X']);y=np.asarray(z['y']);groups=np.asarray(z['groups']) if 'groups' in z else None
            names=np.asarray(z['feature_names']).tolist() if 'feature_names' in z else None
        if X.ndim!=2 or y.ndim!=1 or len(X)!=len(y) or not len(y) or (source['split']=='group' and (groups is None or groups.ndim!=1 or len(groups)!=len(y))):
            raise ValueError('Invalid source training data or groups')
        if source['split']=='iid' and groups is not None:raise ValueError('IID sources cannot silently carry group identifiers')
        if source['frame_columns']:
            if not names or len(names)!=X.shape[1] or len(set(names))!=len(names):raise ValueError('Invalid source feature names')
            X=pd.DataFrame(X,columns=names)
        fingerprint=dataset_fingerprint(X,y)
        _,ledger_sha=_read(source['ledger_path'],source['ledger_sha256'])
        db=sqlite3.connect('file:'+quote(str(Path(source['ledger_path']).absolute()))+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
        try:
            if db.execute('PRAGMA quick_check').fetchone()[0]!='ok' or db.execute('PRAGMA foreign_key_check').fetchone():raise ValueError('Invalid ledger')
            datasets=db.execute('SELECT * FROM datasets WHERE content_fingerprint=? AND lineage_id=?',
                                (fingerprint,lineage_digest(lineage))).fetchall()
            if len(datasets)!=1:raise ValueError('Ledger must contain exactly one matching dataset identity')
            dataset=datasets[0]
            if dataset['content_fingerprint']!=fingerprint or dataset['lineage_id']!=lineage_digest(lineage) or dataset['task']!=source['task'] or dataset['input_kind']!='tabular':
                raise ValueError('Training dataset identity or lineage does not match the ledger')
            runs=db.execute('SELECT * FROM runs WHERE dataset_id=? ORDER BY rowid',(dataset['dataset_id'],)).fetchall()
            if not runs:raise ValueError('Training ledger has no runs')
            profile=_profile(json.loads(dataset['meta_features_json']))
            if profile!=_profile(profile_data(X,y,source['task'],'tabular')):
                raise ValueError('Ledger profile does not match the training dataset')
            key=(source['task'],'tabular',source['metric'],source['split'],source['folds'],lineage)
            profiles[key]=profile
            for run in runs:
                settings=json.loads(run['settings_json']);folds=settings.get('folds')
                if run['status']!='complete' or run['dataset_id']!=dataset['dataset_id'] or run['metric']!=source['metric'] or run['split_strategy']!=source['split'] or folds!=source['folds']:
                    raise ValueError('Ledger contains an incompatible or unfinished training run')
                encoded=LabelEncoder().fit_transform(y) if source['task']=='classification' else np.asarray(y,dtype=float)
                _,split_info=make_splits(encoded,source['task'],folds=folds,seed=run['seed'],split=source['split'],groups=groups)
                if split_info['split_sha256']!=run['split_sha256']:raise ValueError('Training CV split or groups do not match the ledger')
                trials=db.execute('''SELECT t.*,c.pipeline_id,c.params_json FROM trials t JOIN configurations c ON c.config_id=t.config_id
                    WHERE t.run_id=? AND t.status='complete' AND t.export_verified=1 AND t.evidence_kind='full_training_cv'
                    AND t.n_folds_expected=? AND t.n_folds_completed=?''',(run['run_id'],folds,folds)).fetchall()
                eligible=[]
                for trial in trials:
                    params=json.loads(trial['params_json']);fid=json.loads(trial['fidelity_json']);loss=trial['loss']
                    if fid.get('resource')==1.0 and loss is not None and math.isfinite(loss) and _valid_local_recipe(trial['pipeline_id'],params,extended=True):
                        eligible.append((trial,params))
                        if not _valid_local_recipe(trial['pipeline_id'],params):requires_v3=True
                # Rank unique configurations, never use test scores or partial-fidelity fits.
                losses={t['config_id']:float(t['loss']) for t,_ in eligible}
                if len(losses)<3:continue
                vals=list(losses.values())
                for trial,params in eligible:
                    loss=losses[trial['config_id']];worse=sum(x>loss for x in vals);ties=sum(x==loss for x in vals)
                    rank=100*(worse+(ties-1)/2)/(len(vals)-1)
                    by_task[key][trial['pipeline_id']].append((rank,params,trial['elapsed_s']));events+=1
        finally:db.close()
        if not by_task[key]:raise ValueError('Source has no eligible full-CV portfolio of at least three recipes')
        provenance.append({'lineage':lineage,'dataset_sha256':data_sha,'ledger_sha256':ledger_sha,
                           'training_fingerprint':fingerprint,'source_url':source['source_url'],'license_url':source['license_url']})
    entries=[]
    for key,by_pipeline in sorted(by_task.items()):
        task,kind,metric,split,folds,lineage=key
        pipelines=[]
        for pid,samples in sorted(by_pipeline.items()):
            best=sorted(samples,key=lambda x:(-x[0],encode(x[1])))[0]
            times=[v[2] for v in samples if v[2] is not None and math.isfinite(v[2])]
            pipelines.append({'pipeline_id':pid,'rank':float(median(v[0] for v in samples)),
                              'runtime_s':float(median(times)) if times else None,'params':best[1]})
        entries.append({'task':task,'input_kind':kind,'metric':metric,'split':split,'folds':folds,
                        'lineage':lineage,'profile':profiles[key],'pipelines':pipelines})
    if not entries:raise ValueError('No eligible research evidence')
    version = 3 if requires_v3 else 2 if any(e['task']=='regression' for e in entries) else 1
    policy={'format':version,'kind':f'local_research_empirical_v{version}','registry_digest':CATALOGUE_DIGEST,
            'entries':entries,'provenance':provenance,'source_counts':{'lineages':len(entries),'events':events}}
    validate(policy);return policy


def validate(policy):
    if not isinstance(policy,dict) or set(policy)!={'format','kind','registry_digest','entries','provenance','source_counts'} or type(policy['format']) is not int or policy['format'] not in (1,2,3) or policy['kind']!=f"local_research_empirical_v{policy['format']}" or policy['registry_digest']!=CATALOGUE_DIGEST:
        raise ValueError('Invalid local research policy')
    if not isinstance(policy['entries'],list) or not 1<=len(policy['entries'])<=100 or not isinstance(policy['provenance'],list) or len(policy['provenance'])!=len(policy['entries']):raise ValueError('Invalid research evidence')
    if not isinstance(policy['source_counts'],dict) or set(policy['source_counts'])!={'lineages','events'} or policy['source_counts']['lineages']!=len(policy['entries']) or type(policy['source_counts']['events']) is not int or not 1<=policy['source_counts']['events']<=100000:raise ValueError('Invalid evidence counts')
    seen=set()
    for entry in policy['entries']:
        if set(entry)!={'task','input_kind','metric','split','folds','lineage','profile','pipelines'} or not _valid_task(entry['task'],entry['metric']) or (policy['format']==1 and entry['task']!='classification') or entry['input_kind']!='tabular' or entry['split'] not in ('iid','group') or type(entry['folds']) is not int or not 2<=entry['folds']<=10:
            raise ValueError('Invalid research task')
        lineage=entry['lineage'];
        if not isinstance(lineage,str) or not lineage.strip() or len(lineage)>256 or lineage in seen:raise ValueError('Invalid research lineage')
        seen.add(lineage);p=entry['profile']
        if not isinstance(p,dict) or set(p)!={'rows_log2_bin','features_log2_bin','missing_bin','imbalance_bin'} or any(type(p[k]) is not int or not 0<=p[k]<=m for k,m in [('rows_log2_bin',30),('features_log2_bin',24)]) or any(p[k] is not None and (type(p[k]) is not int or not 0<=p[k]<=10) for k in ('missing_bin','imbalance_bin')):raise ValueError('Invalid research profile')
        if not isinstance(entry['pipelines'],list) or not 1<=len(entry['pipelines'])<=100:raise ValueError('Invalid pipeline list')
        ids=set()
        for item in entry['pipelines']:
            if (set(item)!={'pipeline_id','rank','runtime_s','params'} or not _valid_local_recipe(item['pipeline_id'],item['params'],extended=policy['format']>=3) or
                    (policy['format']==1 and not valid_recipe(item['pipeline_id'],item['params'])) or
                    item['pipeline_id'] in ids or not item['pipeline_id'].startswith(entry['task']+'.tabular.')):
                raise ValueError('Invalid research recipe')
            ids.add(item['pipeline_id'])
            if type(item['rank']) not in (int,float) or not math.isfinite(item['rank']) or not 0<=item['rank']<=100 or (item['runtime_s'] is not None and (type(item['runtime_s']) not in (int,float) or not math.isfinite(item['runtime_s']) or item['runtime_s']<0)):
                raise ValueError('Invalid research rank or runtime')
    for prov in policy['provenance']:
        if not isinstance(prov,dict) or set(prov)!={'lineage','dataset_sha256','ledger_sha256','training_fingerprint','source_url','license_url'} or prov['lineage'] not in seen or any(not isinstance(prov[k],str) or len(prov[k])!=64 or any(c not in '0123456789abcdef' for c in prov[k]) for k in ('dataset_sha256','ledger_sha256','training_fingerprint')) or any(not isinstance(prov[k],str) or not prov[k].startswith('https://') for k in ('source_url','license_url')):raise ValueError('Invalid research provenance')
    if len({x['lineage'] for x in policy['provenance']})!=len(seen):raise ValueError('Duplicate provenance')
    return policy


def recommend(policy,profile,task,candidate_ids,*,folds,excluded_lineages=()):
    validate(policy);query=_profile(profile);evidence=defaultdict(list);excluded=set(excluded_lineages)
    for entry in policy['entries']:
        if entry['lineage'] in excluded or (entry['task'],entry['input_kind'],entry['metric'],entry['split'],entry['folds'])!=(task.task,task.input_kind,task.metric,task.split,folds):continue
        p=entry['profile'];distance=abs(query['rows_log2_bin']-p['rows_log2_bin'])+abs(query['features_log2_bin']-p['features_log2_bin'])
        if distance>4:continue
        for item in entry['pipelines']:
            if item['pipeline_id'] in candidate_ids:evidence[item['pipeline_id']].append((item['rank'],entry['lineage'],item['params'],distance))
    result={}
    for pid,values in evidence.items():
        support=len({v[1] for v in values});rank=sum(v[0]/(1+v[3]) for v in values)/sum(1/(1+v[3]) for v in values)
        result[pid]={'priority_delta':min(.6,support/(support+10))*(rank-50)/100,
                     'support':support,'recipe_support':support,'rank':rank,
                     'params':min(values,key=lambda x:(x[3],-x[0]))[2]}
    return result


def make_local_package(policy,key,*,key_id='local-research',days=14):
    validate(policy)
    if not isinstance(key,Ed25519PrivateKey) or not isinstance(key_id,str) or not key_id or len(key_id)>64 or type(days) is not int or not 1<=days<=30:raise ValueError('Invalid local research signing parameters')
    now=datetime.now(timezone.utc)
    body={'format':1,'kind':'local_research_package_v1','key_id':key_id,
          'created_at':now.isoformat(),'expires_at':(now+timedelta(days=days)).isoformat(),'policy':policy}
    return encode({'body':body,'signature':base64.b64encode(key.sign(encode(body))).decode('ascii')})


class VerifiedLocalResearchPolicy:
    """Verified local experiment input; never an activated production policy."""
    channel='local_research'
    sequence=0
    def __init__(self,raw,trusted_keys):
        if not isinstance(raw,bytes) or len(raw)>5*1024*1024:raise ValueError('Invalid research package size')
        def unique(pairs):
            d={}
            for k,v in pairs:
                if k in d:raise ValueError('Duplicate package key')
                d[k]=v
            return d
        doc=json.loads(raw.decode('utf-8'),object_pairs_hook=unique,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('Invalid number')))
        if not isinstance(doc,dict) or set(doc)!={'body','signature'}:raise ValueError('Invalid research envelope')
        body=doc['body']
        if not isinstance(body,dict) or set(body)!={'format','kind','key_id','created_at','expires_at','policy'} or body['format']!=1 or body['kind']!='local_research_package_v1' or body['key_id'] not in trusted_keys:raise ValueError('Invalid research envelope')
        try:
            Ed25519PublicKey.from_public_bytes(trusted_keys[body['key_id']]).verify(base64.b64decode(doc['signature'],validate=True),encode(body))
            created=datetime.fromisoformat(body['created_at']);expires=datetime.fromisoformat(body['expires_at'])
            if created.tzinfo is None or expires.tzinfo is None or not created<expires or expires<=datetime.now(timezone.utc):raise ValueError('Expired research package')
        except Exception as exc:raise ValueError('Invalid signature or expiry') from exc
        validate(body['policy']);self._bytes=encode(body['policy']);self.sha256=hashlib.sha256(raw).hexdigest()
    def recommend(self,profile,task,candidates,*,folds,excluded_lineages=()):
        return recommend(json.loads(self._bytes),profile,task,candidates,folds=folds,excluded_lineages=excluded_lineages)
