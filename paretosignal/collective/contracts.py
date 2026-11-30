"""Strict v1 collective contribution contract, shared with Nexus via a catalogue."""
from __future__ import annotations
import hashlib
import json
import math
import re
import uuid
from importlib.resources import files

MAX_BYTES = 32768
MAX_TRIALS = 8
CATALOGUE_BYTES = files('paretosignal.collective').joinpath('public_catalogue_v1.json').read_bytes()
CATALOGUE_DIGEST = hashlib.sha256(CATALOGUE_BYTES).hexdigest()
CATALOGUE = json.loads(CATALOGUE_BYTES)


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('utf-8')


def strict_load(raw):
    if not isinstance(raw, bytes) or len(raw) > MAX_BYTES:
        raise ValueError('invalid_size')
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result: raise ValueError('duplicate_key')
            result[key] = value
        return result
    def invalid(value): raise ValueError('nonfinite')
    try:
        return json.loads(raw.decode('utf-8'), object_pairs_hook=pairs, parse_constant=invalid)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError('invalid_json') from exc


def _keys(obj, expected):
    if not isinstance(obj, dict) or set(obj) != set(expected): raise ValueError('invalid_keys')


def _integer(value, low, high):
    if type(value) is not int or not low <= value <= high: raise ValueError('invalid_integer')


def _uuid(value):
    try:
        if not isinstance(value, str) or str(uuid.UUID(value, version=4)) != value or uuid.UUID(value).version != 4:
            raise ValueError()
    except (ValueError, AttributeError): raise ValueError('invalid_id') from None


def _param(value, rule):
    kind = rule['kind']
    # JSON has a single number type, and JavaScript canonicalization may turn
    # 1.0 into 1. Booleans remain distinct from numeric values.
    def same(a, b):
        if type(a) in (int, float) and type(b) in (int, float):
            return math.isfinite(a) and a == b
        return type(a) is type(b) and a == b
    if kind == 'fixed': return same(value, rule['value'])
    if kind == 'categorical': return any(same(value, v) for v in rule['values'])
    if type(value) not in (int, float) or not math.isfinite(value): return False
    lo, hi = rule['values']
    if not lo <= value <= hi: return False
    if kind == 'int' and (type(value) is not int or (value-lo) % rule['step']): return False
    if kind == 'float' and rule['step'] is not None and not math.isclose((value-lo)/rule['step'], round((value-lo)/rule['step']), abs_tol=1e-8): return False
    return kind in ('int', 'float')


def valid_recipe(pipeline, params):
    rule = CATALOGUE['pipelines'].get(pipeline)
    if not rule or not isinstance(params, dict) or set(params) != set(rule['parameters']): return False
    return all(_param(v, rule['parameters'][k]) for k, v in params.items())


def validate_batch(batch):
    _keys(batch, ('schema','batch_id','run_token','task_token','app_version','registry_digest','feature_schema','consent_policy','data_scope','public_catalogue_id','task','input_kind','metric','split_strategy','fold_count','profile','budget_s_bin','hardware_class','intelligence_seq','trials'))
    if batch['schema'] != 1 or type(batch['schema']) is not int or batch['feature_schema'] != 1 or type(batch['feature_schema']) is not int or type(batch['consent_policy']) is not int: raise ValueError('unsupported_schema')
    for k in ('batch_id','run_token','task_token'): _uuid(batch[k])
    if not isinstance(batch['app_version'], str) or not re.fullmatch(r'[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}', batch['app_version']): raise ValueError('invalid_version')
    if batch['registry_digest'] != CATALOGUE_DIGEST: raise ValueError('invalid_registry')
    public = batch['data_scope']=='public_development' and batch['consent_policy']==1 and batch['public_catalogue_id'] in CATALOGUE['public_catalogue_ids']
    private = batch['data_scope']=='reviewed_private_aggregate' and batch['consent_policy']==2 and batch['public_catalogue_id'] is None
    if not (public or private): raise ValueError('invalid_catalogue')
    if batch['task'] not in ('classification','regression') or batch['input_kind'] != 'tabular' or batch['split_strategy'] not in ('iid','group','time'): raise ValueError('invalid_task')
    if batch['metric'] not in ('accuracy','balanced_accuracy','f1_macro','roc_auc','average_precision','log_loss','recall','precision','f2','rmse','mae','r2'): raise ValueError('invalid_metric')
    if batch['task'] == 'classification' and batch['metric'] in ('rmse','mae','r2'): raise ValueError('invalid_metric')
    if batch['task'] == 'regression' and batch['metric'] not in ('rmse','mae','r2'): raise ValueError('invalid_metric')
    _integer(batch['fold_count'],2,20); _integer(batch['budget_s_bin'],1,86400); _integer(batch['intelligence_seq'],0,2**31-1)
    if batch['hardware_class'] != 'cpu_unspecified': raise ValueError('invalid_hardware')
    profile = batch['profile']; _keys(profile, ('rows_log2_bin','features_log2_bin','missing_bin','imbalance_bin'))
    _integer(profile['rows_log2_bin'],0,30); _integer(profile['features_log2_bin'],0,24)
    for k in ('missing_bin','imbalance_bin'):
        if profile[k] is not None: _integer(profile[k],0,10)
    if private and (batch['split_strategy']!='iid' or profile['rows_log2_bin']<8 or profile['features_log2_bin']<3 or (batch['task']=='classification' and (profile['imbalance_bin'] is None or profile['imbalance_bin']<1))): raise ValueError('private_minimum_not_met')
    trials = batch['trials']
    if not isinstance(trials,list) or not 1 <= len(trials) <= MAX_TRIALS: raise ValueError('invalid_trials')
    seen = set()
    for t in trials:
        _keys(t, ('event_id','pipeline_id','params','fidelity','status','evidence_kind','folds_done','relative_quality_bin','portfolio_size','runtime_s_bin','censored'))
        _uuid(t['event_id'])
        if t['event_id'] in seen: raise ValueError('duplicate_event')
        seen.add(t['event_id'])
        if not isinstance(t['pipeline_id'],str) or not valid_recipe(t['pipeline_id'],t['params']): raise ValueError('invalid_recipe')
        spec = CATALOGUE['pipelines'][t['pipeline_id']]
        if spec['task'] != batch['task'] or spec['input_kind'] != batch['input_kind']: raise ValueError('invalid_pipeline_task')
        if t['fidelity'] not in ('screening_cv','full_cv','resource_only') or t['status'] not in ('complete','pruned','timeout','memory_limit','failed','unavailable','incompatible','cancelled','interrupted'): raise ValueError('invalid_state')
        expected = {'screening_cv':'screening_cv','full_cv':'full_training_cv','resource_only':'resource_only'}[t['fidelity']]
        if t['evidence_kind'] != expected: raise ValueError('invalid_evidence')
        _integer(t['folds_done'],0,batch['fold_count'])
        if type(t['censored']) is not bool: raise ValueError('invalid_censor')
        if t['runtime_s_bin'] is not None: _integer(t['runtime_s_bin'],0,86400)
        if t['relative_quality_bin'] is not None:
            _integer(t['relative_quality_bin'],0,100); _integer(t['portfolio_size'],3,10000)
            if t['status'] != 'complete' or t['fidelity'] != 'full_cv' or t['folds_done'] != batch['fold_count']: raise ValueError('invalid_quality')
        elif t['portfolio_size'] is not None: raise ValueError('invalid_quality')
        if t['censored'] != (t['status'] in ('timeout','memory_limit')): raise ValueError('invalid_censor')
    if len(encode(batch)) > MAX_BYTES: raise ValueError('invalid_size')
    return batch
