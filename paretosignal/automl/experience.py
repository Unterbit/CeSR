"""Private, training-only trial ledger. This module never accepts test outcomes.

The current format is intentionally conservative: it records observations and
returns compatible recipes; it does not deserialize models or reuse scores.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import uuid
from datetime import datetime, timezone

SCHEMA_VERSION = 3
EVIDENCE = {'not_evaluated', 'screening_cv', 'full_training_cv', 'resource_only', 'ensemble_selection_cv'}
STATUSES = {'running', 'complete', 'pruned', 'timeout', 'memory_limit', 'failed', 'unavailable', 'incompatible', 'cancelled', 'interrupted', 'reused'}
PROFILE_KEYS = ('n_rows', 'n_features', 'numeric_fraction', 'missing_fraction', 'feature_sample_ratio', 'n_classes', 'class_imbalance', 'mean_lag1_correlation', 'spectral_peak_ratio', 'constant_feature_fraction')


def now():
    return datetime.now(timezone.utc).isoformat()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def finite(value, *, nonnegative=False):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('Expected a finite numeric observation')
    if nonnegative and value < 0:
        raise ValueError('Cost must be nonnegative')
    return float(value)


def training_contract_digest(task, metric, split):
    return digest({'version':2, 'task':task.task, 'kind':task.input_kind, 'metric':metric, 'split':split,
                   'gap':task.gap, 'sampling_rate':task.sampling_rate})


def safe_profile(profile):
    result = {}
    for key in PROFILE_KEYS:
        val = profile.get(key)
        if hasattr(val, 'item'):
            val = val.item()
        if val is not None:
            result[key] = finite(val)
    return result


SCHEMA = '''
CREATE TABLE datasets(dataset_id TEXT PRIMARY KEY, content_fingerprint TEXT NOT NULL, fingerprint_version INTEGER NOT NULL, lineage_id TEXT, input_kind TEXT NOT NULL, task TEXT NOT NULL, profile_version INTEGER NOT NULL, meta_features_json TEXT NOT NULL CHECK(json_valid(meta_features_json)), provenance TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE runs(run_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL REFERENCES datasets(dataset_id), parent_run_id TEXT REFERENCES runs(run_id), evaluation_signature TEXT NOT NULL, split_sha256 TEXT NOT NULL, metric TEXT NOT NULL, split_strategy TEXT NOT NULL, task_contract_digest TEXT NOT NULL, environment_digest TEXT NOT NULL, software_version TEXT NOT NULL, registry_digest TEXT NOT NULL, settings_json TEXT NOT NULL CHECK(json_valid(settings_json)), snapshot_id TEXT, seed INTEGER NOT NULL, budget_s REAL NOT NULL CHECK(budget_s > 0), status TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT, elapsed_s REAL, stop_reason TEXT);
CREATE TABLE configurations(config_id TEXT PRIMARY KEY, pipeline_id TEXT NOT NULL, family TEXT NOT NULL, representation TEXT NOT NULL, backend TEXT NOT NULL, recipe_version TEXT NOT NULL, params_json TEXT NOT NULL CHECK(json_valid(params_json)), backend_versions_json TEXT NOT NULL CHECK(json_valid(backend_versions_json)));
CREATE TABLE trials(trial_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(run_id), config_id TEXT NOT NULL REFERENCES configurations(config_id), attempt_no INTEGER NOT NULL, seed INTEGER NOT NULL, fidelity_json TEXT NOT NULL CHECK(json_valid(fidelity_json)), evaluation_key TEXT NOT NULL, stage TEXT NOT NULL, status TEXT NOT NULL, evidence_kind TEXT NOT NULL, n_folds_expected INTEGER NOT NULL, n_folds_completed INTEGER NOT NULL DEFAULT 0, score REAL, loss REAL, allocated_timeout_s REAL, elapsed_s REAL, fit_s REAL, refit_s REAL, peak_rss_mb REAL, model_bytes INTEGER, latency_ms REAL, export_verified INTEGER NOT NULL DEFAULT 0, failure_code TEXT, reused_from_trial_id TEXT REFERENCES trials(trial_id), started_at TEXT NOT NULL, finished_at TEXT, UNIQUE(run_id,attempt_no));
CREATE TABLE fold_observations(trial_id TEXT NOT NULL REFERENCES trials(trial_id), repeat_index INTEGER NOT NULL, fold_index INTEGER NOT NULL, fold_digest TEXT NOT NULL, fidelity_digest TEXT NOT NULL, score REAL NOT NULL, fit_s REAL, PRIMARY KEY(trial_id,repeat_index,fold_index));
CREATE TABLE decisions(run_id TEXT NOT NULL REFERENCES runs(run_id), event_index INTEGER NOT NULL, event_type TEXT NOT NULL, policy_version TEXT NOT NULL, reason_json TEXT NOT NULL CHECK(json_valid(reason_json)), created_at TEXT NOT NULL, PRIMARY KEY(run_id,event_index));
CREATE TABLE incumbents(evaluation_signature TEXT NOT NULL, policy_signature TEXT NOT NULL, trial_id TEXT NOT NULL REFERENCES trials(trial_id), checkpoint_digest TEXT, updated_at TEXT NOT NULL, PRIMARY KEY(evaluation_signature,policy_signature));
CREATE TABLE meta_snapshots(snapshot_id TEXT PRIMARY KEY, training_cutoff TEXT NOT NULL, data_manifest_digest TEXT NOT NULL, model_digest TEXT NOT NULL, feature_schema_version INTEGER NOT NULL, policy_version TEXT NOT NULL, validation_summary_json TEXT NOT NULL CHECK(json_valid(validation_summary_json)), created_at TEXT NOT NULL);
CREATE INDEX trial_cache_idx ON trials(evaluation_key,status);
CREATE INDEX trial_run_idx ON trials(run_id,status);
CREATE INDEX dataset_fingerprint_idx ON datasets(content_fingerprint);
CREATE INDEX dataset_lineage_idx ON datasets(lineage_id);
CREATE INDEX run_task_idx ON runs(dataset_id,metric,split_strategy);
'''


MIGRATION_V2 = '''
CREATE TABLE legacy_imports(
    record_digest TEXT PRIMARY KEY,
    fingerprint TEXT NOT NULL,
    lineage_digest TEXT,
    task TEXT NOT NULL,
    input_kind TEXT NOT NULL,
    metric TEXT NOT NULL,
    split_strategy TEXT NOT NULL,
    profile_json TEXT NOT NULL CHECK(json_valid(profile_json)),
    results_json TEXT NOT NULL CHECK(json_valid(results_json)),
    imported_at TEXT NOT NULL
);
CREATE INDEX legacy_task_idx ON legacy_imports(task,input_kind,metric,split_strategy);
CREATE TABLE run_leases(run_id TEXT PRIMARY KEY REFERENCES runs(run_id), host_digest TEXT NOT NULL, pid INTEGER NOT NULL, process_created REAL NOT NULL);
'''


MIGRATION_V3 = """
CREATE TABLE ensemble_members(
    trial_id TEXT NOT NULL REFERENCES trials(trial_id),
    member_trial_id TEXT NOT NULL REFERENCES trials(trial_id),
    weight REAL NOT NULL CHECK(weight > 0 AND weight <= 1),
    PRIMARY KEY(trial_id,member_trial_id)
);
"""


def lineage_digest(value):
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise ValueError('Lineage must be a nonempty string of at most 256 characters')
    return digest({'lineage_v1': value.strip()})


class ExperienceStore:
    def __init__(self, path, *, read_only=False):
        self.path = Path(path).expanduser().absolute()
        self.read_only = read_only
        if self.path.is_symlink() or any(p.is_symlink() for p in self.path.parents if p.exists()):
            raise ValueError('Experience path must not traverse a symbolic link')
        if read_only:
            from urllib.parse import quote
            self.db = sqlite3.connect('file:' + quote(str(self.path)) + '?mode=ro', uri=True, timeout=5)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
            os.close(fd)
            self.db = sqlite3.connect(str(self.path), timeout=5)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA foreign_keys=ON')
        self.db.execute('PRAGMA busy_timeout=5000')
        version = self.db.execute('PRAGMA user_version').fetchone()[0]
        if version > SCHEMA_VERSION:
            self.db.close()
            raise ValueError('Experience database uses an unsupported future schema')
        if version == 0:
            if read_only:
                self.db.close()
                raise ValueError('Uninitialized experience database')
            # Recheck under the writer lock: another process may have created
            # the schema after our initial read and before lock acquisition.
            self.db.execute('BEGIN IMMEDIATE')
            try:
                version = self.db.execute('PRAGMA user_version').fetchone()[0]
                if version == 0:
                    if self.db.execute("SELECT count(*) FROM sqlite_master WHERE type='table'").fetchone()[0]:
                        raise ValueError('Unrecognized existing database; refusing to migrate')
                    for statement in (SCHEMA + MIGRATION_V2 + MIGRATION_V3).split(';'):
                        if statement.strip():
                            self.db.execute(statement)
                    self.db.execute('PRAGMA user_version=3')
                    version = SCHEMA_VERSION
                elif version > SCHEMA_VERSION:
                    raise ValueError('Experience database uses an unsupported future schema')
                self.db.commit()
            except BaseException:
                self.db.rollback()
                self.db.close()
                raise
        if not read_only:
            self.db.execute('PRAGMA journal_mode=WAL')
        if version < SCHEMA_VERSION:
            if read_only:
                self.db.close()
                raise ValueError('Experience database needs a writable migration before reading')
            self._migrate()

    def _migrate(self):
        # Hold the writer lock while backing up a separate read connection and
        # applying DDL; no committed writer can slip between backup and upgrade.
        self.db.execute('BEGIN IMMEDIATE')
        try:
            version = self.db.execute('PRAGMA user_version').fetchone()[0]
            if version == SCHEMA_VERSION:
                self.db.commit()
                return
            if version not in {1, 2}:
                raise ValueError('Unsupported schema migration')
            backup = self.path.with_name(self.path.name + f'.v{version}-backup-' + uuid.uuid4().hex + '.sqlite3')
            descriptor = os.open(backup, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(descriptor)
            source = sqlite3.connect(str(self.path), timeout=5)
            destination = sqlite3.connect(str(backup))
            try:
                source.backup(destination)
                if destination.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                    raise ValueError('Pre-migration backup failed integrity check')
            finally:
                destination.close()
                source.close()
            # executescript commits implicitly, so execute statements one at a time.
            for statement in ((MIGRATION_V2 if version == 1 else '') + MIGRATION_V3).split(';'):
                if statement.strip():
                    self.db.execute(statement)
            self.db.execute('PRAGMA user_version=3')
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def close(self):
        self.db.close()

    def snapshot(self, evaluation_signature, environment_digest):
        # Single read transaction freezes the set before the current run writes.
        own_transaction = not self.db.in_transaction
        if own_transaction:
            self.db.execute('BEGIN')
        try:
            rows = self.db.execute('''SELECT c.pipeline_id,c.params_json,t.loss,t.trial_id,r.run_id
              FROM trials t JOIN runs r ON r.run_id=t.run_id JOIN configurations c ON c.config_id=t.config_id
              WHERE r.evaluation_signature=? AND r.environment_digest=? AND t.status='complete'
              AND t.evidence_kind='full_training_cv' AND t.export_verified=1 AND t.loss IS NOT NULL
              AND t.n_folds_completed=t.n_folds_expected
              ORDER BY t.loss,t.trial_id''', (evaluation_signature, environment_digest)).fetchall()
            recipes = [dict(row) for row in rows]
            if own_transaction:
                self.db.commit()
        except BaseException:
            self.db.rollback()
            raise
        return recipes, digest(recipes)

    def cumulative(self, evaluation_signature, environment_digest):
        row=self.db.execute("""SELECT count(*) AS n, coalesce(sum(elapsed_s),0) AS seconds,
                     sum(CASE WHEN elapsed_s IS NULL THEN 1 ELSE 0 END) AS unknown
                     FROM runs WHERE evaluation_signature=? AND environment_digest=?""",
                     (evaluation_signature,environment_digest)).fetchone()
        return {'prior_runs':int(row['n']),'prior_known_elapsed_s':float(row['seconds']),
                'prior_unknown_elapsed_runs':int(row['unknown'] or 0)}

    def incumbent(self, evaluation_signature, policy_signature, environment_digest):
        row = self.db.execute("""SELECT t.trial_id,t.loss,t.score,t.n_folds_expected,c.pipeline_id,c.params_json,i.checkpoint_digest FROM incumbents i
            JOIN trials t ON t.trial_id=i.trial_id JOIN configurations c ON c.config_id=t.config_id
            JOIN runs r ON r.run_id=t.run_id
            WHERE i.evaluation_signature=? AND i.policy_signature=? AND r.environment_digest=?
              AND t.status='complete' AND t.evidence_kind IN ('full_training_cv','ensemble_selection_cv')
              AND t.n_folds_completed=t.n_folds_expected AND t.export_verified=1""",
            (evaluation_signature,policy_signature,environment_digest)).fetchone()
        return dict(row) if row else None

    def set_incumbent(self, evaluation_signature, policy_signature, trial_id, checkpoint_digest=None, *, only_if_absent=False):
        with self.db:
            row = self.db.execute("""SELECT r.evaluation_signature,t.status,t.evidence_kind,t.n_folds_expected,
                   t.n_folds_completed,t.export_verified FROM trials t JOIN runs r ON r.run_id=t.run_id WHERE t.trial_id=?""",(trial_id,)).fetchone()
            if not row or row['evaluation_signature'] != evaluation_signature or row['status'] != 'complete' or row['evidence_kind'] not in {'full_training_cv','ensemble_selection_cv'} or row['n_folds_expected'] != row['n_folds_completed'] or not row['export_verified']:
                raise ValueError('Incumbent must be a verified full-CV training trial')
            if only_if_absent:
                cursor = self.db.execute('INSERT OR IGNORE INTO incumbents VALUES (?,?,?,?,?)',
                    (evaluation_signature,policy_signature,trial_id,checkpoint_digest,now()))
            else:
                cursor = self.db.execute("""INSERT INTO incumbents VALUES (?,?,?,?,?) ON CONFLICT(evaluation_signature,policy_signature)
                     DO UPDATE SET trial_id=excluded.trial_id,checkpoint_digest=excluded.checkpoint_digest,updated_at=excluded.updated_at""",
                     (evaluation_signature,policy_signature,trial_id,checkpoint_digest,now()))
            return bool(cursor.rowcount)

    def record_reuse(self, run_id, attempt, prior_trial_id, elapsed_s):
        """Reference an earlier observation without claiming another model fit."""
        reused = uuid.uuid4().hex
        with self.db:
            prior = self.db.execute("""SELECT t.*, r.evaluation_signature FROM trials t JOIN runs r ON r.run_id=t.run_id
                    WHERE t.trial_id=? AND t.status='complete' AND t.evidence_kind IN ('full_training_cv','ensemble_selection_cv')
                    AND t.n_folds_expected=t.n_folds_completed AND t.export_verified=1""",(prior_trial_id,)).fetchone()
            current = self.db.execute('SELECT evaluation_signature FROM runs WHERE run_id=?',(run_id,)).fetchone()
            if not prior or not current or prior['evaluation_signature']!=current['evaluation_signature']:
                raise ValueError('Reused evidence must reference a matching completed training trial')
            self.db.execute("""INSERT INTO trials(trial_id,run_id,config_id,attempt_no,seed,fidelity_json,evaluation_key,
              stage,status,evidence_kind,n_folds_expected,n_folds_completed,score,loss,elapsed_s,export_verified,
              reused_from_trial_id,started_at,finished_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
              (reused,run_id,prior['config_id'],attempt,prior['seed'],prior['fidelity_json'],prior['evaluation_key'],
               'incumbent_reuse','reused',prior['evidence_kind'],prior['n_folds_expected'],0,prior['score'],prior['loss'],
               finite(elapsed_s,nonnegative=True),1,prior_trial_id,now(),now()))
        return reused

    def begin_run(self, *, fingerprint, profile, task, metric, split, split_digest, evaluation_signature, environment_digest, registry_digest, seed, budget_s, settings, snapshot_id=None, lineage_id=None):
        lineage = lineage_digest(lineage_id)
        dataset_id = digest({'fingerprint': fingerprint, 'task': task.task, 'input_kind': task.input_kind, 'lineage': lineage})
        run_id = uuid.uuid4().hex
        permitted = {k: settings[k] for k in ('time_budget_s', 'max_trials', 'folds', 'seed', 'trial_timeout_s', 'memory_limit_mb', 'threads_per_trial', 'search_policy', 'selection_mode')}
        permitted.update({k:settings.get(k,default) for k,default in
                          (('confirmation_mode','off'),('confirmation_repeats',1),('confirmation_ensemble',False))})
        import psutil
        import socket
        owner = psutil.Process(os.getpid())
        host = digest({'host': socket.gethostname()})
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO datasets VALUES (?,?,?,?,?,?,?,?,?,?)', (dataset_id, fingerprint, 1, lineage, task.input_kind, task.task, 1, canonical(safe_profile(profile)), 'local', now()))
            self.db.execute('INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', (run_id, dataset_id, None, evaluation_signature, split_digest, metric, split, training_contract_digest(task, metric, split), environment_digest, '0.17.1', registry_digest, canonical(permitted), snapshot_id, seed, finite(budget_s, nonnegative=True), 'running', now(), None, None, None))
            self.db.execute('INSERT INTO run_leases VALUES (?,?,?,?)', (run_id,host,os.getpid(),owner.create_time()))
        return run_id

    def begin_trial(self, run_id, attempt, spec, params, seed, resource, fold_count, stage, timeout, evaluation_signature, environment_digest):
        # Refuse arbitrary objects and nonfinite floats; trial parameter values are
        # registry-generated primitives, not a generic report or external result.
        if not isinstance(params, dict) or any(not isinstance(k, str) or not isinstance(v, (str, int, float, bool, type(None))) for k,v in params.items()):
            raise ValueError('Invalid recipe parameters')
        params_json = canonical(params)
        config_id = digest({'pipeline_id': spec.id, 'params': params, 'registry': environment_digest})
        fidelity = {'resource': finite(resource, nonnegative=True), 'folds': int(fold_count)}
        trial_id = uuid.uuid4().hex
        key = digest({'config': config_id, 'seed': seed, 'fidelity': fidelity, 'evaluation': evaluation_signature})
        evidence = 'not_evaluated' if stage == 'proposal' else 'screening_cv' if stage == 'screen' else 'full_training_cv'
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO configurations VALUES (?,?,?,?,?,?,?,?)', (config_id, spec.id, spec.family, spec.representation, spec.backend, 'v16-registry', params_json, canonical({'environment_digest': environment_digest})))
            existing = self.db.execute('SELECT trial_id,config_id,seed,fidelity_json,evaluation_key,stage,n_folds_expected FROM trials WHERE run_id=? AND attempt_no=?', (run_id,attempt)).fetchone()
            if existing:
                if (existing['config_id'],existing['seed'],existing['fidelity_json'],existing['evaluation_key'],existing['stage'],existing['n_folds_expected']) != (config_id,seed,canonical(fidelity),key,stage,fold_count):
                    raise ValueError('Conflicting replay for trial attempt')
                return existing['trial_id']
            self.db.execute('INSERT INTO trials(trial_id,run_id,config_id,attempt_no,seed,fidelity_json,evaluation_key,stage,status,evidence_kind,n_folds_expected,allocated_timeout_s,started_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)', (trial_id,run_id,config_id,attempt,seed,canonical(fidelity),key,stage,'running',evidence,fold_count,finite(timeout,nonnegative=True),now()))
        return trial_id

    def begin_ensemble(self, run_id, attempt, members, weights, seed, n_folds, timeout, evaluation_signature, environment_digest, identifier='ensemble.convex_oof', weight_configurations_evaluated=0):
        if identifier not in {'ensemble.convex_oof','ensemble.equal_weight'}:
            raise ValueError('Unsupported ensemble identity')
        if len(members) < 2 or len(members) != len(weights) or len(set(members)) != len(members):
            raise ValueError('An ensemble needs distinct recorded members')
        weights = [finite(w,nonnegative=True) for w in weights]
        if any(w <= 0 or w > 1 for w in weights) or not math.isclose(sum(weights),1.,rel_tol=1e-8,abs_tol=1e-8):
            raise ValueError('Invalid ensemble weights')
        with self.db:
            configs=[]
            names=[]
            for member in members:
                row=self.db.execute("SELECT t.config_id,t.status,t.run_id,c.pipeline_id FROM trials t JOIN configurations c ON c.config_id=t.config_id WHERE t.trial_id=?",(member,)).fetchone()
                if not row or row['run_id']!=run_id or row['status'] not in {'complete','reused'}:
                    raise ValueError('Ensemble member must be recorded in this run')
                configs.append(row['config_id'])
                names.append(row['pipeline_id'])
            recipe={'members':names,'member_config_ids':configs,'weights':weights,'weight_configurations_evaluated':int(weight_configurations_evaluated),'weight_selection':'training_oof'}
            config_id=digest({'pipeline_id':identifier,'recipe':recipe,'environment':environment_digest})
            self.db.execute('INSERT OR IGNORE INTO configurations VALUES (?,?,?,?,?,?,?,?)',
                (config_id,identifier,'ensemble','combined','sklearn','oof-selection-v1',canonical(recipe),canonical({'environment_digest':environment_digest})))
            fidelity={'folds':n_folds,'resource':1.0}
            trial_id=uuid.uuid4().hex
            key=digest({'config':config_id,'seed':seed,'fidelity':fidelity,'evaluation':evaluation_signature})
            self.db.execute("""INSERT INTO trials(trial_id,run_id,config_id,attempt_no,seed,fidelity_json,evaluation_key,stage,status,evidence_kind,n_folds_expected,allocated_timeout_s,started_at)
                 VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",(trial_id,run_id,config_id,attempt,seed,canonical(fidelity),key,'ensemble','running','ensemble_selection_cv',n_folds,finite(timeout,nonnegative=True),now()))
            for member,weight in zip(members,weights):
                self.db.execute('INSERT INTO ensemble_members VALUES (?,?,?)',(trial_id,member,weight))
        return trial_id

    def record_fold(self, trial_id, index, fold_digest, fidelity_digest, score):
        value = finite(score)
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError('Invalid fold index')
        with self.db:
            trial = self.db.execute('SELECT status,n_folds_expected FROM trials WHERE trial_id=?',(trial_id,)).fetchone()
            if not trial or index >= trial['n_folds_expected']:
                raise ValueError('Invalid trial or fold index')
            previous = self.db.execute('SELECT fold_digest,fidelity_digest,score FROM fold_observations WHERE trial_id=? AND repeat_index=0 AND fold_index=?',(trial_id,index)).fetchone()
            if previous:
                if (previous['fold_digest'],previous['fidelity_digest'],previous['score']) != (fold_digest,fidelity_digest,value):
                    raise ValueError('Conflicting replay for fold observation')
                return
            if trial['status'] != 'running':
                raise ValueError('Cannot append folds to a terminal trial')
            self.db.execute('INSERT INTO fold_observations VALUES (?,?,?,?,?,?,?)', (trial_id,0,index,fold_digest,fidelity_digest,value,None))
            self.db.execute('UPDATE trials SET n_folds_completed=(SELECT count(*) FROM fold_observations WHERE trial_id=?) WHERE trial_id=?', (trial_id,trial_id))

    def finish_trial(self, trial_id, outcome):
        if any(str(k).casefold().startswith(('test', 'holdout', 'published')) for k in outcome):
            raise ValueError('External evaluation fields are forbidden in training experience')
        status = outcome.get('status')
        if status not in STATUSES - {'running', 'reused'}:
            raise ValueError('Unsupported trial status')
        score = finite(outcome.get('score'))
        loss = finite(outcome.get('loss'))
        model_bytes = outcome.get('model_bytes')
        if model_bytes is not None and (isinstance(model_bytes,bool) or not isinstance(model_bytes,int) or model_bytes < 0):
            raise ValueError('Invalid model size')
        elapsed = finite(outcome.get('elapsed_s'),nonnegative=True)
        fit_s = finite(outcome.get('fit_seconds'),nonnegative=True)
        refit_s = finite(outcome.get('refit_seconds'),nonnegative=True)
        peak = finite(outcome.get('peak_rss_mb'),nonnegative=True)
        latency = finite(outcome.get('latency_ms_per_row'),nonnegative=True)
        verified = int(bool(outcome.get('export_verified')))
        with self.db:
            trial = self.db.execute('SELECT * FROM trials WHERE trial_id=?',(trial_id,)).fetchone()
            if not trial:
                raise ValueError('Trial is missing')
            if trial['status'] != 'running':
                old = (trial['status'],trial['score'],trial['loss'],trial['elapsed_s'],trial['fit_s'],trial['refit_s'],trial['peak_rss_mb'],trial['model_bytes'],trial['latency_ms'],trial['export_verified'])
                new = (status,score,loss,elapsed,fit_s,refit_s,peak,model_bytes,latency,verified)
                if old == new:
                    return
                raise ValueError('Conflicting replay for terminal trial')
            if status == 'complete' and (score is None or loss is None or trial['n_folds_expected'] != trial['n_folds_completed']):
                raise ValueError('A completed trial needs finite scores and all expected folds')
            evidence = 'not_evaluated' if status in {'unavailable','incompatible'} else None
            self.db.execute('''UPDATE trials SET status=?,score=?,loss=?,elapsed_s=?,fit_s=?,refit_s=?,peak_rss_mb=?,model_bytes=?,latency_ms=?,export_verified=?,failure_code=?,finished_at=?,evidence_kind=coalesce(?,evidence_kind) WHERE trial_id=?''', (status,score,loss,elapsed,fit_s,refit_s,peak,model_bytes,latency,verified, None if status=='complete' else status,now(),evidence,trial_id))

    def finish_run(self, run_id, elapsed, reason, *, status='complete'):
        if status not in {'complete','failed','cancelled','interrupted'}:
            raise ValueError('Invalid run outcome')
        with self.db:
            if status != 'complete':
                self.db.execute("UPDATE trials SET status=?,failure_code=?,finished_at=? WHERE run_id=? AND status='running'",(status,'run_'+status,now(),run_id))
            self.db.execute("UPDATE runs SET status=?,finished_at=?,elapsed_s=?,stop_reason=? WHERE run_id=? AND status='running'", (status,now(),finite(elapsed,nonnegative=True),reason,run_id))

    def purge(self):
        """Remove ledger records while holding a writer lock; reject live owners."""
        import psutil
        import socket
        host = digest({'host': socket.gethostname()})
        self.db.execute('BEGIN IMMEDIATE')
        try:
            running = self.db.execute("SELECT l.host_digest,l.pid,l.process_created FROM runs r LEFT JOIN run_leases l ON r.run_id=l.run_id WHERE r.status='running'").fetchall()
            for row in running:
                if row['pid'] is None or row['host_digest'] != host:
                    raise ValueError('Cannot verify a running experience owner')
                try:
                    owner = psutil.Process(row['pid'])
                    if abs(owner.create_time()-row['process_created']) < .1 and owner.is_running() and owner.status()!=psutil.STATUS_ZOMBIE:
                        raise ValueError('Cannot clear experience while a training run is active')
                except psutil.NoSuchProcess:
                    pass
                except psutil.AccessDenied as exc:
                    raise ValueError('Cannot verify a running experience owner') from exc
            self.db.execute('PRAGMA secure_delete=ON')
            for table in ('incumbents','decisions','ensemble_members','fold_observations','trials','configurations','run_leases','runs','legacy_imports','datasets','meta_snapshots'):
                self.db.execute('DELETE FROM '+table)
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise
        self.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')

    def recover_run(self, run_id, *, outcome='interrupted', elapsed_s=None):
        """Close a dead local owner explicitly, without touching live writers."""
        import psutil
        import socket
        if outcome not in {'interrupted','cancelled'}:
            raise ValueError('Invalid recovery outcome')
        elapsed_s = finite(elapsed_s,nonnegative=True)
        with self.db:
            row = self.db.execute('SELECT r.status,l.host_digest,l.pid,l.process_created FROM runs r LEFT JOIN run_leases l ON l.run_id=r.run_id WHERE r.run_id=?', (run_id,)).fetchone()
            if row is None or row['status'] != 'running':
                raise ValueError('Run is missing or is not running')
            if row['pid'] is None or row['host_digest'] != digest({'host': socket.gethostname()}):
                raise ValueError('Cannot verify ownership of this run')
            try:
                owner = psutil.Process(row['pid'])
                if abs(owner.create_time() - row['process_created']) < .1 and owner.is_running() and owner.status() != psutil.STATUS_ZOMBIE:
                    raise ValueError('Run owner is still alive')
            except psutil.NoSuchProcess:
                pass
            except psutil.AccessDenied as exc:
                raise ValueError('Cannot verify run owner') from exc
            self.db.execute("UPDATE trials SET status=?, failure_code=?, finished_at=? WHERE run_id=? AND status='running'", (outcome,outcome,now(),run_id))
            self.db.execute("UPDATE runs SET status=?,finished_at=?,stop_reason=?,elapsed_s=? WHERE run_id=? AND status='running'", (outcome,now(),'owner_'+outcome,elapsed_s,run_id))

    def recover_owner(self, pid, process_created, *, outcome, elapsed_s):
        import socket
        host=digest({'host':socket.gethostname()})
        rows=self.db.execute("""SELECT r.run_id FROM runs r JOIN run_leases l ON r.run_id=l.run_id
                               WHERE r.status='running' AND l.host_digest=? AND l.pid=? AND abs(l.process_created-?)<0.1""",
                             (host,pid,process_created)).fetchall()
        for row in rows:
            self.recover_run(row['run_id'],outcome=outcome,elapsed_s=elapsed_s)
        return len(rows)

    def import_legacy(self, path):
        """Import validated training-CV summaries, without recipes or row data.

        The source is never modified. Content-identical records are idempotent.
        """
        import re
        from .routing import _validate_record
        source = Path(path)
        if source.stat().st_size > 64 * 1024 * 1024:
            raise ValueError('Legacy source exceeds 64 MiB')
        inserted = duplicates = 0
        pending = []
        def reject_external(value):
            if isinstance(value, dict):
                for key, item in value.items():
                    if str(key).casefold().startswith(('test', 'holdout', 'published', 'reference')):
                        raise ValueError('External evaluation fields are forbidden')
                    reject_external(item)
            elif isinstance(value, list):
                for item in value:
                    reject_external(item)
        with source.open(encoding='utf-8') as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    raw = json.loads(line)
                    reject_external(raw)
                    _validate_record(raw)
                    top_keys = {'schema_version','created_at','evidence','task','input_kind','metric','split','profile','results'}
                    profile_keys = set(PROFILE_KEYS) | {'fingerprint','dataset_id','source_group','task','input_kind'}
                    result_keys = {'id','family','representation','loss','elapsed_s'}
                    if set(raw)-top_keys or set(raw['profile'])-profile_keys or any(set(item)-result_keys for item in raw['results']):
                        raise ValueError('Legacy record contains unsupported fields')
                    if raw.get('split', 'iid') not in {'iid', 'group', 'time'}:
                        raise ValueError('Invalid split strategy')
                    if raw['metric'] not in {'accuracy', 'balanced_accuracy', 'f1_macro', 'roc_auc', 'average_precision', 'log_loss', 'recall', 'precision', 'f2', 'rmse', 'mae', 'r2'}:
                        raise ValueError('Unsupported metric')
                    regression_metrics = {'rmse','mae','r2'}
                    if (raw['task'] == 'regression') != (raw['metric'] in regression_metrics):
                        raise ValueError('Metric does not match task')
                    profile = safe_profile(raw['profile'])
                    fingerprint = raw['profile']['fingerprint']
                    if not re.fullmatch(r'[0-9a-f]{64}', fingerprint):
                        raise ValueError('Invalid fingerprint')
                    lineage = raw['profile'].get('source_group')
                    lineage = lineage_digest(lineage) if lineage else None
                    observations = []
                    for item in raw['results']:
                        identifier = item['id']
                        parts = identifier.split('.')
                        if len(parts) != 4 or not all(re.fullmatch(r'[a-zA-Z0-9_]+', x) for x in parts):
                            raise ValueError('Invalid pipeline identity')
                        if parts[0] != raw['task'] or parts[1] != raw['input_kind']:
                            raise ValueError('Pipeline and task disagree')
                        observations.append({'id': identifier, 'family': parts[3], 'loss': finite(item['loss'])})
                    observations.sort(key=lambda v: (v['id'], v['loss']))
                    obj = {'fingerprint': fingerprint, 'lineage': lineage, 'task': raw['task'], 'kind': raw['input_kind'],
                           'metric': raw['metric'], 'split': raw.get('split','iid'), 'profile': profile, 'results': observations}
                    pending.append((digest(obj), fingerprint, lineage, raw['task'], raw['input_kind'], raw['metric'],
                                    obj['split'], canonical(profile), canonical(observations), now()))
                except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                    raise ValueError(f'Invalid legacy training record on line {line_no}') from exc
        with self.db:
            for row in pending:
                cur = self.db.execute('INSERT OR IGNORE INTO legacy_imports VALUES (?,?,?,?,?,?,?,?,?,?)', row)
                inserted += cur.rowcount
                duplicates += 1 - cur.rowcount
        return {'inserted': inserted, 'duplicates': duplicates}

    def transfer_snapshot(self, profile, task, *, lineage_id, excluded_lineages=(), excluded_fingerprints=(), expected_folds=None, expected_environment=None, include_legacy=True):
        """Return one matched training-CV portfolio per known unrelated lineage.

        Unknown lineage is excluded: semantic variants cannot safely be declared
        independent from an unlabeled source. Never reads independent scores.
        """
        lineage = lineage_digest(lineage_id)
        if lineage is None:
            return [], digest([])
        excluded = {lineage, *(lineage_digest(x) for x in excluded_lineages)}
        blocked_fingerprints = set(excluded_fingerprints) | {profile['fingerprint']}
        own_transaction = not self.db.in_transaction
        if own_transaction:
            self.db.execute('BEGIN')
        try:
            rows = self.db.execute("""SELECT d.lineage_id, d.content_fingerprint, d.meta_features_json,
                r.run_id,r.started_at,c.pipeline_id,c.family,t.loss
                FROM datasets d JOIN runs r ON r.dataset_id=d.dataset_id
                JOIN trials t ON t.run_id=r.run_id JOIN configurations c ON c.config_id=t.config_id
                WHERE d.task=? AND d.input_kind=? AND r.metric=? AND r.split_strategy=? AND r.task_contract_digest=?
                  AND (? IS NULL OR t.n_folds_expected=?)
                  AND (? IS NULL OR r.environment_digest=?)
                  AND d.lineage_id IS NOT NULL AND t.status='complete'
                  AND t.evidence_kind='full_training_cv' AND t.n_folds_completed=t.n_folds_expected
                  AND t.loss IS NOT NULL AND t.export_verified=1
                ORDER BY r.started_at DESC, r.run_id DESC, t.attempt_no ASC""",
                (task.task,task.input_kind,task.metric,task.split,training_contract_digest(task,task.metric,task.split),expected_folds,expected_folds,expected_environment,expected_environment)).fetchall()
            legacy = (self.db.execute("""SELECT * FROM legacy_imports WHERE task=? AND input_kind=? AND metric=? AND split_strategy=?
                                      AND lineage_digest IS NOT NULL ORDER BY imported_at DESC, record_digest DESC""",
                                     (task.task,task.input_kind,task.metric,task.split)).fetchall() if include_legacy else [])
            if own_transaction:
                self.db.commit()
        except BaseException:
            self.db.rollback()
            raise
        grouped = {}
        for row in rows:
            if row['lineage_id'] in excluded or row['content_fingerprint'] in blocked_fingerprints:
                continue
            key = (row['lineage_id'], row['run_id'])
            if key not in grouped:
                grouped[key] = {'lineage': row['lineage_id'], 'fingerprint': row['content_fingerprint'],
                                'profile': json.loads(row['meta_features_json']), 'results': []}
            grouped[key]['results'].append({'id': row['pipeline_id'], 'family': row['family'], 'loss': row['loss']})
        # Only one portfolio per lineage; no run or dataset has multiple votes.
        by_lineage = {}
        for (source_lineage, _), record in grouped.items():
            if len({v['id'] for v in record['results']}) >= 2:
                by_lineage.setdefault(source_lineage, record)
        for row in legacy:
            if row['lineage_digest'] in excluded or row['fingerprint'] in blocked_fingerprints:
                continue
            results = json.loads(row['results_json'])
            if len({v['id'] for v in results}) >= 2:
                by_lineage.setdefault(row['lineage_digest'], {'lineage': row['lineage_digest'], 'fingerprint': row['fingerprint'],
                                      'profile': json.loads(row['profile_json']), 'results': results})
        snapshot = list(by_lineage.values())
        return snapshot, digest(snapshot)

    def stats(self):
        return {table:self.db.execute('SELECT count(*) FROM '+table).fetchone()[0] for table in ('datasets','runs','configurations','trials','fold_observations')}

    def backup(self, destination):
        destination = Path(destination)
        if destination.exists():
            raise ValueError('Backup destination already exists')
        other = sqlite3.connect(str(destination))
        try:
            self.db.backup(other)
            # A frozen backup is self-contained. DELETE mode avoids read-only
            # opens creating WAL/shared-memory sidecars beside the snapshot.
            other.execute('PRAGMA journal_mode=DELETE')
            other.commit()
        finally:
            other.close()
        os.chmod(destination,0o600)
