"""Project explicitly approved local TRAIN-only records to bounded summaries."""
from __future__ import annotations
import json
import math
import sqlite3
import uuid
from pathlib import Path
from .contracts import CATALOGUE, CATALOGUE_DIGEST, MAX_TRIALS, valid_recipe, validate_batch


def _bin(value, maximum):
    return max(0, min(maximum, int(math.floor(math.log2(max(1.0, float(value)))))))


def _fraction(value):
    if value is None: return None
    if type(value) not in (int,float) or not math.isfinite(value): return None
    return min(10,max(0,round(float(value)*10)))


def project_run(experience_path, run_id, outbox, catalogue_id=None, *, protected_lineages=(), allow_backfill=False):
    """Preview a closed run. Caller must inspect and explicitly enqueue returned batches.

    Public data require a verified catalogue fingerprint. Private aggregate
    consent is workspace-scoped, excludes restricted/regulated data and is
    quarantined for manual review; thresholds are risk reduction, not anonymity.
    """
    consent = outbox.require_consent()
    private=consent['scope']=='reviewed_private_aggregate'
    if private and catalogue_id is not None:raise ValueError('Private contributions cannot declare a public catalogue ID')
    if not private and catalogue_id not in CATALOGUE['public_catalogue_ids']: raise ValueError('Unapproved public catalogue')
    path = Path(experience_path).expanduser().absolute()
    if path.is_symlink() or any(p.is_symlink() for p in path.parents if p.exists()): raise ValueError('Unsafe experience path')
    from urllib.parse import quote
    db = sqlite3.connect('file:' + quote(str(path)) + '?mode=ro', uri=True, timeout=5); db.row_factory = sqlite3.Row
    try:
        db.execute('BEGIN')
        run = db.execute('SELECT r.*,d.task,d.input_kind,d.meta_features_json,d.lineage_id,d.content_fingerprint FROM runs r JOIN datasets d ON d.dataset_id=r.dataset_id WHERE r.run_id=?',(run_id,)).fetchone()
        if not run or run['status'] not in ('complete','interrupted','cancelled','failed'): raise ValueError('Closed training run required')
        if run['started_at'] < consent['granted_at'] and not allow_backfill: raise ValueError('Pre-consent history requires deliberate backfill approval')
        if run['lineage_id'] in set(protected_lineages) or (not private and not run['lineage_id']): raise ValueError('Protected or unknown lineage')
        if run['input_kind'] != 'tabular': raise ValueError('Contribution projection currently supports tabular runs only')
        if not private:
            from .public_data import approved_fingerprints
            if run['content_fingerprint'] not in approved_fingerprints(catalogue_id):
                raise ValueError('Run content does not match the approved public synthetic catalogue')
        profile = json.loads(run['meta_features_json']); settings = json.loads(run['settings_json'])
        if private:
            rows_count=profile.get('n_rows');features_count=profile.get('n_features')
            if (run['split_strategy']!='iid' or rows_count is None or features_count is None or
                    rows_count<256 or features_count<8):raise ValueError('Private aggregate requires IID data with at least 256 rows and 8 features')
            if run['task']=='classification':
                classes=profile.get('n_classes');imbalance=profile.get('class_imbalance')
                if (not classes or classes<2 or not imbalance or imbalance<1 or
                        rows_count/(1+(classes-1)*imbalance)<20 or _fraction(1/imbalance)<1):
                    raise ValueError('Private classification needs sufficient representation in each class')
        folds = int(settings['folds'])
        rows = db.execute('''SELECT t.*, c.pipeline_id, c.params_json FROM trials t JOIN configurations c ON c.config_id=t.config_id WHERE t.run_id=? AND t.status NOT IN ('running','reused') ORDER BY t.attempt_no''',(run_id,)).fetchall()
        eligible = []
        for r in rows:
            params = json.loads(r['params_json'])
            if not valid_recipe(r['pipeline_id'],params): continue
            fidelity = json.loads(r['fidelity_json'])
            if r['evidence_kind'] == 'full_training_cv' and fidelity.get('resource') == 1.0 and r['n_folds_expected'] == folds:
                fid = 'full_cv'; evidence = 'full_training_cv'
            elif r['evidence_kind'] == 'screening_cv': fid = 'screening_cv'; evidence = 'screening_cv'
            else: fid = 'resource_only'; evidence = 'resource_only'
            eligible.append((r,params,fid,evidence))
        # One comparable score per unique configuration. Repeated attempts do not
        # increase portfolio size, and no external evaluation fields are read.
        losses = {}
        for r, params, fid, evidence in eligible:
            if fid == 'full_cv' and r['status'] == 'complete' and r['n_folds_completed'] == folds and r['loss'] is not None and math.isfinite(r['loss']):
                losses.setdefault(r['config_id'], float(r['loss']))
        n = len(losses)
        quality = {}
        if n >= 3:
            vals = list(losses.values())
            for key, loss in losses.items():
                worse = sum(x > loss for x in vals); ties = sum(x == loss for x in vals)
                quality[key] = round(100*(worse + (ties-1)/2)/(n-1))
        common = {'schema':1,'run_token':outbox.token('run',run_id),'task_token':outbox.token('task',run['dataset_id']),
                  'app_version':run['software_version'],'registry_digest':CATALOGUE_DIGEST,'feature_schema':1,'consent_policy':consent['policy'],
                  'data_scope':consent['scope'],'public_catalogue_id':catalogue_id,'task':run['task'],'input_kind':run['input_kind'],
                  'metric':run['metric'],'split_strategy':run['split_strategy'],'fold_count':folds,
                  'profile':{'rows_log2_bin':_bin(profile['n_rows'],30),'features_log2_bin':_bin(profile['n_features'],24),
                             'missing_bin':_fraction(profile.get('missing_fraction')),
                             'imbalance_bin':_fraction(1/max(1,profile['class_imbalance'])) if profile.get('class_imbalance') else None},
                  'budget_s_bin':min(86400,max(1,int(math.ceil(run['budget_s']/10)*10))), 'hardware_class':'cpu_unspecified','intelligence_seq':0}
        observations = []
        for r,params,fid,evidence in eligible:
            q = quality.get(r['config_id']) if fid == 'full_cv' and r['status'] == 'complete' and r['n_folds_completed'] == folds else None
            elapsed = r['elapsed_s']; runtime = None if elapsed is None else min(86400,max(0, int(math.ceil(elapsed/5)*5)))
            observations.append({'event_id':outbox.token('event',r['trial_id']),'pipeline_id':r['pipeline_id'],'params':params,'fidelity':fid,
                'status':r['status'],'evidence_kind':evidence,'folds_done':min(folds,r['n_folds_completed']),
                'relative_quality_bin':q,'portfolio_size':n if q is not None else None,'runtime_s_bin':runtime,'censored':r['status'] in ('timeout','memory_limit')})
        result=[]
        for i in range(0,len(observations),MAX_TRIALS):
            batch = dict(common,batch_id=str(uuid.uuid4()),trials=observations[i:i+MAX_TRIALS]); validate_batch(batch); result.append(batch)
        return result
    finally:
        db.close()
