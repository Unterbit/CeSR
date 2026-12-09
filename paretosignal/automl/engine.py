"""Task-aware, budgeted pipeline search.

Search scores are selection cross-validation evidence, not independent test
performance. Screening, parameter tuning and ensemble selection all use TRAIN.
Every completed finalist has been refitted and exported before it is eligible.
"""
from __future__ import annotations

from dataclasses import replace
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import time
from typing import Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from .contracts import SearchSettings, TaskSpec
from .metrics import resolve_metric, loss_from_score, score_predictions, metric_report
from .models import TrainedPipeline
from .validation import make_splits, take_rows


class AutoML:
    """Fit a complete predictive pipeline using one shared search budget."""

    def __init__(self, task: TaskSpec | None = None, settings: SearchSettings | None = None, *, policy_snapshot=None):
        self.task = task or TaskSpec()
        self.settings = settings or SearchSettings()
        self.policy_snapshot = policy_snapshot

    def fit(self, X, y, *, groups=None, times=None, feature_names=None, output_dir=None,
            progress_callback: Callable | None = None):
        from .data import profile_data, protected_role, normalize_times
        from .intake import infer_task
        from .registry import list_pipelines, availability, compatible, default_parameters, suggest_parameters
        from .routing import rank_pipelines
        from .resources import BoundedWorker
        import optuna

        started = time.monotonic()
        self.settings.validate()
        self.experience_run_id_ = None
        if self.policy_snapshot is not None:
            from paretosignal.cortex.packages import VerifiedPolicy
            from paretosignal.cortex.local_research import VerifiedLocalResearchPolicy
            from paretosignal.cortex.learned_research import LearnedResearchPolicy
            if not isinstance(self.policy_snapshot, (VerifiedPolicy, VerifiedLocalResearchPolicy, LearnedResearchPolicy)):
                raise ValueError("Global policy must be an explicitly verified snapshot.")
            if self.settings.search_policy == 'fixed_portfolio' or self.settings.routing == 'uniform':
                raise ValueError("Fixed-portfolio and uniform controls cannot use a global policy.")
            if self.settings.exploration_fraction < .2:
                raise ValueError("Global policy requires at least 20% protected exploration.")
        if self.settings.retain_candidates and (output_dir is None or Path(output_dir).suffix.lower() == ".zip"):
            raise ValueError("Candidate retention requires an output_dir folder, not a ZIP path.")
        if self.settings.retain_candidates and (Path(output_dir).expanduser().resolve() / "candidates").exists():
            raise ValueError("Candidate-retention destination already contains a run; choose a new output_dir.")
        task = replace(self.task, assumptions=list(self.task.assumptions), warnings=list(self.task.warnings), questions=list(self.task.questions))
        for name in ("max_latency_ms", "max_model_mb", "sampling_rate"):
            value = getattr(task, name)
            if value is not None and (not np.isfinite(float(value)) or float(value) <= 0):
                raise ValueError(f"{name} must be a finite positive number.")
        if isinstance(task.gap, bool) or not isinstance(task.gap, int) or task.gap < 0:
            raise ValueError("The chronological gap must be a nonnegative integer.")
        if task.questions:
            raise ValueError(" ".join(task.questions))
        original_y = np.asarray(y)
        if original_y.ndim != 1 or pd.isna(original_y).any():
            raise ValueError("Supply one non-missing target label per training example.")
        if not hasattr(X, "shape"):
            X = np.asarray(X)
        if len(X.shape) != 2 or len(X) != len(original_y):
            raise ValueError("Inputs must be a two-dimensional table with one target per row.")
        if X.shape[1] == 0:
            raise ValueError("No predictor columns were supplied.")
        if task.task == "auto":
            context = pd.DataFrame({"target": original_y})
            if groups is not None:
                context["group_id"] = np.asarray(groups)
            if times is not None:
                context["timestamp"] = np.asarray(times)
            inferred = infer_task(task.goal, context, target="target", input_kind=task.input_kind,
                                  group_column="group_id" if groups is not None else None,
                                  time_column="timestamp" if times is not None else None,
                                  split=task.split, metric=task.metric, positive_label=task.positive_label)
            task.task = inferred.task
            task.assumptions += inferred.assumptions
            task.warnings += inferred.warnings
            if inferred.questions:
                raise ValueError(" ".join(inferred.questions))
            if task.metric == "auto":
                task.metric = inferred.metric
            task.prefer_equation = task.prefer_equation or inferred.prefer_equation
            if task.split == "auto":
                task.split = inferred.split
            if task.input_kind == "auto":
                task.input_kind = inferred.input_kind
        if task.task not in {"classification", "regression"}:
            raise ValueError("Choose categorical prediction or numerical prediction.")
        if task.input_kind == "auto":
            task.input_kind = "tabular"
        if task.input_kind not in {"tabular", "signal_window"}:
            raise ValueError("Supported inputs are tables and fixed-length univariate signal windows.")
        if feature_names is None:
            feature_names = list(map(str, X.columns)) if hasattr(X, "columns") else [f"sample_{i}" if task.input_kind == "signal_window" else f"feature_{i}" for i in range(X.shape[1])]
        feature_names = list(map(str, feature_names))
        if len(feature_names) != X.shape[1] or len(set(feature_names)) != len(feature_names):
            raise ValueError("Feature names must be unique and match the input width.")
        if hasattr(X, "columns"):
            X = X.copy()
            X.columns = list(map(str, X.columns))
            if feature_names != list(X.columns):
                raise ValueError("For a DataFrame, feature_names must match its columns in their supplied order.")
            forbidden = {task.target, task.group_column, task.time_column} - {None}
            if forbidden.intersection(X.columns):
                raise ValueError("Target, group and time metadata must be excluded from predictors. Use load_dataset() to apply the schema.")
            protected = [c for c in X.columns if protected_role(c)]
            if protected:
                raise ValueError("Exclude identifier/time/truth columns from predictors and supply their validation role separately: " + ", ".join(protected))
            for name in X.columns:
                if np.array_equal(X[name].to_numpy(), original_y):
                    raise ValueError(f"Input column {name!r} exactly duplicates the target.")
        elif task.input_kind == "tabular":
            X = pd.DataFrame(X, columns=feature_names)
        if task.input_kind == "signal_window":
            X = np.asarray(X, dtype=float)
            if np.isinf(X).any():
                raise ValueError("Signal windows contain infinity.")
        for metadata, label in ((groups, "group"), (times, "time")):
            if metadata is not None and (np.asarray(metadata).ndim != 1 or len(metadata) != len(X) or pd.isna(metadata).any()):
                raise ValueError(f"The {label} array must contain one non-missing value per row.")
        groups = None if groups is None else np.asarray(groups)
        times = None if times is None else normalize_times(times)
        order = np.arange(len(X))
        if times is not None:
            order = np.argsort(times, kind="stable")
            X, original_y, times = take_rows(X, order), original_y[order], times[order]
            if groups is not None:
                groups = groups[order]
        label_encoder = None
        if task.task == "classification":
            label_encoder = LabelEncoder().fit(original_y)
            y = label_encoder.transform(original_y)
            if len(label_encoder.classes_) < 2:
                raise ValueError("Classification requires at least two different labels.")
            classes = label_encoder.classes_
            positive = 1
            if task.positive_label is not None:
                matched = np.flatnonzero(np.array([str(v) == str(task.positive_label) for v in classes]))
                if len(matched) != 1:
                    raise ValueError("The chosen positive label is not present in the training labels.")
                positive = int(matched[0])
        else:
            y = original_y.astype(float)
            if not np.isfinite(y).all():
                raise ValueError("Numerical targets must be finite.")
            classes, positive = None, 1
        task.metric = resolve_metric(task.task, task.metric, y)
        if task.metric in {"recall", "precision", "f2", "average_precision"} and task.positive_label is None:
            raise ValueError("Choose the positive label explicitly for this directed classification objective.")
        if self.settings.holdout_fraction:
            raise ValueError("For independent evaluation, provide a separate labelled test file after training; automatic holdout creation is not enabled.")
        splits, split_report = make_splits(y, task.task, folds=self.settings.folds, seed=self.settings.seed,
                                           split=task.split, groups=groups, times=times, gap=task.gap)
        task.split = split_report["strategy"]
        self.task = task
        self.classes_ = classes
        self.positive_index_ = positive
        self.feature_names_ = feature_names
        self.profile_ = profile_data(X, original_y, task.task, task.input_kind)
        self.profile_.update(n_rows=len(y), n_samples=len(y), n_features=X.shape[1],
                             n_classes=0 if classes is None else len(classes),
                             feature_names=feature_names, split=task.split)
        input_profile_elapsed = time.monotonic() - started
        self.leaderboard_ = []
        self.routing_ = []
        self._records = []
        warnings = list(task.warnings) + split_report["warnings"]
        if len(y) < 100:
            warnings.append("Few labelled examples are available. Model rankings may change substantially with another training sample.")
        if task.split == "time":
            warnings.append("Chronological CV scores only later folds; the initial training block has no out-of-fold prediction.")
        if task.metric in {"recall", "precision", "f2"}:
            warnings.append("This objective optimizes the model's native decision rule; no recall or false-alarm constraint is guaranteed.")

        def emit(stage, message, **extra):
            if progress_callback is not None:
                event = dict(stage=stage, message=message,
                             progress=min(.99, (time.monotonic() - started) / self.settings.time_budget_s),
                             elapsed_s=time.monotonic() - started, trials=len(self.leaderboard_), **extra)
                progress_callback(event)

        emit("profile", "Understanding your data and preparing independent validation folds.")
        catalogue = list_pipelines(task=task.task, input_kind=task.input_kind, include_optional=True,
                                   include_experimental=self.settings.experimental_models,
                                   include_experimental_equations=self.settings.experimental_equations)
        catalogue_by_id = {s.id: s for s in catalogue}
        if self.settings.candidate_ids:
            unknown = set(self.settings.candidate_ids) - set(catalogue_by_id)
            if unknown:
                raise ValueError("Candidate IDs are unknown or do not match this task: " + ", ".join(sorted(unknown)))
        for identifier, overrides in (self.settings.candidate_parameters or {}).items():
            if identifier not in catalogue_by_id:
                raise ValueError(f"Unknown candidate parameter scope: {identifier}")
            unknown = set(overrides) - set(default_parameters(catalogue_by_id[identifier], self.profile_))
            if unknown:
                raise ValueError(f"Unknown parameters for {identifier}: " + ", ".join(sorted(unknown)))
        available, unavailable = [], []
        for spec in catalogue:
            ok, reason = availability(spec)
            if ok:
                ok, reason = compatible(spec, self.profile_, task)
            symbolic = spec.family in {"sparse_equation", "rational_equation", "equation_network", "pysr"}
            if symbolic and self.settings.symbolic == "off":
                ok, reason = False, "Equation search is disabled for this run."
            elif symbolic and self.settings.symbolic == "auto" and not task.prefer_equation:
                if spec.family in {"pysr", "equation_network"} or X.shape[1] > 12:
                    ok, reason = False, "This optional equation search is reserved for an equation request or explicit symbolic mode."
            if self.settings.candidate_ids and spec.family != "baseline" and spec.id not in self.settings.candidate_ids:
                ok, reason = False, "Outside the explicitly declared candidate portfolio."
            if not self.settings.signal_backends and spec.input_kind == "signal_window" and spec.backend not in {"sklearn", "numpy", "scipy", "symbolic"} and not symbolic:
                ok, reason = False, "Optional signal backends are disabled."
            if task.metric == "log_loss" or (task.metric == "roc_auc" and classes is not None and len(classes) > 2):
                if not spec.supports_proba:
                    ok, reason = False, "The requested metric requires probability predictions."
            (available if ok else unavailable).append(spec if ok else {"id": spec.id, "reason": reason})
        if self.settings.candidate_ids:
            blocked = [row for row in unavailable if row["id"] in self.settings.candidate_ids]
            if blocked and self.settings.search_policy != "fixed_portfolio":
                raise ValueError("Requested candidate unavailable: " + "; ".join(f"{r['id']}: {r['reason']}" for r in blocked))
        if not available:
            raise ValueError("No installed pipeline supports this task. Check the data type and optional backends.")
        baseline = next((s for s in available if s.family == "baseline"), None)
        if baseline is None:
            raise RuntimeError("The registry must provide an explicit baseline.")
        nonbaseline = [s for s in available if s.family != "baseline"]
        from .scheduling import protected_portfolio, choose_tuning_candidate, coverage_report, depth_policy, discovery_parameters
        search_plan = depth_policy(self.settings)
        # Experience is training-only and opt-in. A snapshot is taken before
        # this run starts writing so recommendations do not change mid-search.
        experience = None
        experience_run = None
        experience_recipes = []
        prior_incumbent = None
        incumbent_revalidated = False
        incumbent_revalidated_loss = None
        incumbent_revalidated_trial = None
        incumbent_decision = "no_prior"
        checkpoint_status = "disabled" if not self.settings.retain_checkpoints else "unavailable"
        checkpoint_strict_identity = None
        checkpoint_reused = False
        cumulative = {'prior_runs':0,'prior_known_elapsed_s':0.0,'prior_unknown_elapsed_runs':0}
        ledger_trials = {}
        transfer_records = []
        experience_snapshot = None
        experience_warnings = []
        experience_counts = {"trial_starts": 0, "folds": 0, "warm_started": 0, "historical_tuning_enqueued": 0, "ensemble_trials": 0, "proposal_failures": 0}
        evaluation_signature = environment_digest = registry_digest = None
        if self.settings.experience_mode != "off":
            from .experience import ExperienceStore, digest as experience_digest
            from .experience_identity import evaluation_identity, environment_identity
            try:
                evaluation_signature = evaluation_identity(X, original_y, groups, times, task, positive, split_report, self.settings.seed)
                environment_digest, registry_digest = environment_identity()
                import platform, socket
                policy_signature = experience_digest({'selection_mode': self.settings.selection_mode,
                    'selection_tolerance': self.settings.selection_tolerance, 'accuracy_guardrail': self.settings.accuracy_guardrail,
                    'weights': self.settings.objective_weights, 'max_latency_ms': task.max_latency_ms,
                    'max_model_mb': task.max_model_mb, 'prefer_equation': task.prefer_equation,
                    'host': socket.gethostname(), 'machine': platform.machine(),
                    'candidate_ids': self.settings.candidate_ids, 'candidate_parameters': self.settings.candidate_parameters,
                    'search_policy': self.settings.search_policy, 'symbolic': self.settings.symbolic,
                    'signal_backends': self.settings.signal_backends, 'ensemble': self.settings.ensemble,
                    **({'experimental_equations': True} if self.settings.experimental_equations else {}),
                    **({'experimental_models': True} if self.settings.experimental_models else {})})
                if self.settings.retain_checkpoints:
                    from .checkpoints import strict_data_digest
                    from pathlib import Path as _Path
                    root = _Path(__file__).resolve().parents[1]
                    import importlib.metadata
                    code_files = sorted(root.rglob('*.py'))
                    code_hash = experience_digest({p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in code_files})
                    packages = sorted((d.metadata.get('Name','').lower(), d.version) for d in importlib.metadata.distributions())
                    checkpoint_strict_identity = experience_digest({'data':strict_data_digest(X,original_y,groups,times), 'code':code_hash,
                        'python':platform.python_version(), 'environment':environment_digest, 'packages':packages})
                snapshot_path = self.settings.experience_snapshot_path
                if snapshot_path:
                    snapshot_file = Path(snapshot_path)
                    def file_sha(path):
                        h = hashlib.sha256()
                        with path.open('rb') as handle:
                            for block in iter(lambda: handle.read(1024 * 1024), b''):
                                h.update(block)
                        return h.hexdigest()
                    if file_sha(snapshot_file) != self.settings.experience_snapshot_sha256:
                        raise ValueError("Reviewed experience snapshot changed; review the training plan again.")
                    reader = ExperienceStore(snapshot_file, read_only=True)
                else:
                    reader = ExperienceStore(self.settings.experience_path, read_only=self.settings.experience_mode == "read")
                experience = reader
                try:
                    reader.db.execute('BEGIN')
                    if self.settings.resume_mode == 'warm_start':
                        experience_recipes, resume_digest = reader.snapshot(evaluation_signature, environment_digest)
                        prior_incumbent = reader.incumbent(evaluation_signature, policy_signature, environment_digest)
                        cumulative = reader.cumulative(evaluation_signature, environment_digest)
                    else:
                        experience_recipes, resume_digest, prior_incumbent = [], experience_digest([]), None
                    transfer_records, transfer_digest = reader.transfer_snapshot(self.profile_, task, lineage_id=self.settings.lineage_id,
                        excluded_lineages=self.settings.excluded_lineages, excluded_fingerprints=self.settings.excluded_fingerprints, expected_folds=len(splits), expected_environment=environment_digest,
                        include_legacy=self.settings.confirmation_mode != 'common_cv') if self.settings.meta_routing == "neighbors" else ([], experience_digest([]))
                    reader.db.commit()
                    if snapshot_path and file_sha(snapshot_file) != self.settings.experience_snapshot_sha256:
                        raise ValueError("Reviewed experience snapshot changed during loading.")
                except BaseException:
                    reader.db.rollback()
                    raise
                experience_snapshot = experience_digest({'resume': resume_digest, 'transfer': transfer_digest, 'incumbent': prior_incumbent})
                if snapshot_path:
                    reader.close()
                    experience = None
                    if self.settings.experience_mode == "read_write":
                        experience = ExperienceStore(self.settings.experience_path)
                if self.settings.experience_mode == "read_write":
                    experience_run = experience.begin_run(fingerprint=self.profile_["fingerprint"], profile=self.profile_, task=task,
                        metric=task.metric, split=task.split, split_digest=split_report["split_sha256"],
                        evaluation_signature=evaluation_signature, environment_digest=environment_digest, registry_digest=registry_digest,
                        seed=self.settings.seed, budget_s=self.settings.time_budget_s, settings=self.settings.to_dict(), snapshot_id=experience_snapshot,
                        lineage_id=self.settings.lineage_id)
                    self.experience_run_id_ = experience_run
            except Exception as exc:
                # Continue the existing cold search; never claim evidence persisted.
                if self.settings.experience_snapshot_path:
                    if experience is not None:
                        experience.close()
                    raise ValueError("Reviewed experience snapshot is unavailable or changed; review the plan again.") from exc
                experience_warnings.append("Experience unavailable; cold search continued (" + type(exc).__name__ + ").")
                if experience is not None:
                    experience.close()
                experience = None
                experience_run = None
                experience_recipes = []
                transfer_records = []
        try:
            routing_started = time.monotonic()
            ranking = rank_pipelines(nonbaseline, self.profile_, task, history_path=self.settings.history_path,
                                     seed=self.settings.seed, exploration_fraction=self.settings.exploration_fraction,
                                     experience_records=transfer_records if self.settings.meta_routing == "neighbors" else None)
            global_trace = {'enabled':False, 'reason':'not_configured', 'support':0}
            priors = {}
            global_recipes_applied = set()
            if self.policy_snapshot is not None:
                exclusions = list(self.settings.excluded_lineages)
                if self.settings.lineage_id:
                    exclusions.append(self.settings.lineage_id)
                priors = self.policy_snapshot.recommend(self.profile_, task, [r['id'] for r in ranking],
                                                        folds=self.settings.folds, excluded_lineages=exclusions)
                for row in ranking:
                    prior = priors.get(row['id'])
                    if prior:
                        row['global_priority_delta'] = prior['priority_delta']
                        row['global_support'] = prior['support']
                        row['score'] += prior['priority_delta']
                        row['reasons'].append('Experimental global training-CV rank prior; current data still require validation.')
                ranking.sort(key=lambda row: (-row['score'], row['cost'], row['id']))
                no_prior_reason = ('no_validated_prior' if getattr(self.policy_snapshot,'channel',None)=='local_research_validated_v1'
                                   else 'no_compatible_prior')
                global_trace = {'enabled':bool(priors), 'reason':'compatible_prior' if priors else no_prior_reason,
                                'support':max((p['support'] for p in priors.values()),default=0),
                                'package_sha256':self.policy_snapshot.sha256,'sequence':self.policy_snapshot.sequence,
                                'channel':getattr(self.policy_snapshot,'channel','pilot'),'validation_status':'experimental'}
                if getattr(self.policy_snapshot,'channel',None)=='local_research_validated_v1':
                    global_trace['validated_candidates']=[{'pipeline_id':pid, 'support':p['support'],
                        'loo_mse':p['loo_mse'], 'loo_baseline_mse':p['loo_baseline_mse'],
                        'nearest_profile_distance':p['nearest_profile_distance']} for pid,p in sorted(priors.items())]
            self.routing_ = ranking
            by_id = {s.id: s for s in available}
            ordered = [by_id[r["id"]] for r in ranking if r["id"] in by_id]
            if self.settings.routing == "uniform":
                ordered = sorted(nonbaseline, key=lambda s: s.id)
                rng = np.random.default_rng(self.settings.seed)
                ordered = [ordered[i] for i in rng.permutation(len(ordered))]
            shortlist = self._shortlist(ordered, self.settings.shortlist_size,
                                        exploration_fraction=self.settings.exploration_fraction, seed=self.settings.seed)
            anchors = []
            transfer_exploration = []
            if self.settings.search_policy == "fixed_portfolio":
                shortlist = [catalogue_by_id[key] for key in self.settings.candidate_ids if catalogue_by_id[key].family != "baseline"]
            elif self.settings.search_policy in {"coverage_first", "adaptive_multifidelity"}:
                protected = protected_portfolio(ordered, task, limit=min(len(ordered), self.settings.shortlist_size))
                # Protect the explicit domain portfolio and retain heuristic/exploratory
                # diversity in the remaining slots. No dataset identity is consulted.
                anchor_limit = min(search_plan["anchor_target"], max(1, self.settings.max_trials - 3), len(shortlist))
                # The opt-in research policy may use a smaller protected core,
                # but only after it supplied compatible evidence. All other
                # policies and abstentions retain the existing allocation.
                research_cap = getattr(self.policy_snapshot, 'research_anchor_cap', None)
                if global_trace['enabled'] and research_cap is not None:
                    anchor_limit = min(anchor_limit, research_cap)
                    global_trace['research_anchor_cap'] = research_cap
                if self.settings.search_policy == "adaptive_multifidelity":
                    anchor_limit = min(anchor_limit, 2, max(1, (self.settings.max_trials - 3) // 2))
                anchors = protected[:anchor_limit]
                if self.settings.experimental_models and self.settings.search_policy == 'coverage_first':
                    from .scheduling import reserve_experimental_anchor
                    anchors,experimental_anchor=reserve_experimental_anchor(ordered,anchors,seed=self.settings.seed)
                    search_plan['experimental_anchor']=experimental_anchor
                mandatory = [s for s in protected if s.family in {"freshprince", "tsf", "hydra", "mr_hydra", "resnet", "inceptiontime"}]
                shortlist = list(dict((s.id, s) for s in anchors + mandatory + shortlist).values())[:self.settings.shortlist_size]
                if (self.settings.meta_routing == 'neighbors' and any(row['history_datasets'] for row in ranking)) or global_trace['enabled']:
                    from .scheduling import reserve_transfer_exploration
                    shortlist, transfer_exploration = reserve_transfer_exploration(ordered, shortlist, anchors + mandatory,
                        limit=self.settings.shortlist_size, fraction=self.settings.exploration_fraction, seed=self.settings.seed)
            def parameters(spec):
                base = default_parameters(spec, self.profile_)
                cold_base = dict(base)
                if spec.id in priors and priors[spec.id].get('recipe_support',0) >= 2 and priors[spec.id].get('params') is not None:
                    candidate = priors[spec.id]['params']
                    base = dict(candidate)
                # Resource adaptation and explicit user overrides continue to
                # take precedence over any public training-derived recipe.
                result = discovery_parameters(spec, base, self.settings)
                result.update((self.settings.candidate_parameters or {}).get(spec.id, {}))
                if spec.id in priors and priors[spec.id].get('recipe_support',0) >= 2 and priors[spec.id].get('params') is not None:
                    cold_result = discovery_parameters(spec, cold_base, self.settings)
                    cold_result.update((self.settings.candidate_parameters or {}).get(spec.id, {}))
                    if result != cold_result:
                        global_recipes_applied.add(spec.id)
                return result
            routing_elapsed = time.monotonic() - routing_started
            emit("route", f"Prioritized {len(shortlist)} pipelines from {len(available)} compatible installed options.",
                 search_depth=self.settings.search_depth, search_plan=search_plan)
            deadline = started + self.settings.time_budget_s
            confirmation_enabled = self.settings.confirmation_mode == 'common_cv'
            discovery_deadline = min(deadline, started + self.settings.time_budget_s * .60) if confirmation_enabled else deadline
            confirmation_reserve = min(max(0,self.settings.max_trials - 3),
                max(2,self.settings.finalists) * self.settings.confirmation_repeats + int(self.settings.confirmation_ensemble)) if confirmation_enabled else 0
            confirmation_report = {'status':'not_requested', 'attempts':[], 'candidates':[], 'protocols':[]}
            confirmation_worker_starts = 0
            confirmation_peak_rss = 0.0
            effective_timeout = self.settings.trial_timeout_s
            successes = []
            optuna_trials = 0
            duplicate_proposals = 0
            coverage_waves = 1
            attempted_configs = {}
            probe_results = []
            adaptive_trace = None
            if self.settings.search_policy == "adaptive_multifidelity":
                search_plan.update(fidelity="Protected full-CV anchors; other recipes screen on one common fold at full recipe resource, then promoted recipes complete full CV and verified refitting.",
                    limitation="Experimental two-rung policy: resource/subsample rungs are not implemented; final report and bundle saving can exceed the search deadline.")
            self._oof = None
            self.candidate_artifacts_ = []
            unavailable_by_id = {row["id"]: row["reason"] for row in unavailable}
            with tempfile.TemporaryDirectory(prefix="cesr-search-") as temp:
                temp = Path(temp)
                payload = dict(X=X, y=y, task=task.task, metric=task.metric, n_classes=None if classes is None else len(classes),
                               positive_index=positive, profile=self.profile_, split=task.split, splits=splits)
                if self.settings.confirmation_ensemble:
                    payload.update(groups=groups, times=times)
                dataset_path = temp / "training.joblib"
                joblib.dump(payload, dataset_path, compress=0)
                cache = str(temp / "feature-cache") if self.settings.cache_features else None
                with BoundedWorker(dataset_path, memory_limit_mb=self.settings.memory_limit_mb,
                                   threads=self.settings.threads_per_trial) as worker:

                    preserved_incumbent = None
                    if (self.settings.retain_checkpoints and self.settings.resume_mode == 'warm_start'
                            and prior_incumbent and prior_incumbent.get('checkpoint_digest')):
                        try:
                            from .checkpoints import load_checkpoint, verify_observations, copy_verified_model
                            verify_started = time.monotonic()
                            saved = load_checkpoint(self.settings.experience_path, prior_incumbent['checkpoint_digest'],
                                strict_identity=checkpoint_strict_identity, evaluation_signature=evaluation_signature,
                                policy_signature=policy_signature, environment_digest=environment_digest,
                                trial_id=prior_incumbent['trial_id'], n_rows=len(y))
                            if saved['row']['family'] == 'ensemble':
                                if not self.settings.ensemble or any(x not in by_id for x in saved['row']['params']['members']):
                                    raise ValueError('Prior ensemble members are unavailable')
                                saved_spec = None
                            else:
                                if saved['row']['pipeline_id'] not in by_id:
                                    raise ValueError('Prior model is no longer compatible or available')
                                saved_spec = by_id[saved['row']['pipeline_id']]
                            verify_observations(saved,prior_incumbent,y=y,splits=splits,metric=task.metric,
                                                positive_index=positive,n_classes=None if classes is None else len(classes))
                            verified_input = copy_verified_model(saved,temp/'authenticated-incumbent.joblib')
                            verified = worker.run({'op':'verify_checkpoint', 'checkpoint_path':verified_input,
                                'model_path':str(temp/'verified-incumbent.joblib')},
                                timeout_s=min(effective_timeout,max(0.0,deadline-time.monotonic()-.1)))
                            if verified.get('status') != 'complete' or not verified.get('export_verified') or not self._feasible(verified):
                                raise ValueError('Prior model cannot be verified under current limits')
                            row = dict(saved['row'], status='complete', stage='incumbent_reuse', metric=task.metric,
                                       validation_score_kind='selection_cv', feasible=True,
                                       evidence_origin='prior_training_cv_reused', reused_from_trial_id=prior_incumbent['trial_id'],
                                       elapsed_s=verified.get('elapsed_s',0.0), allocated_timeout_s=0.0,
                                       model_bytes=verified['model_bytes'], latency_ms_per_row=verified['latency_ms_per_row'])
                            result = dict(verified, score=row['score'],loss=row['loss'],fold_scores=row['fold_scores'],
                                          fold_count=row['fold_count'], oof=saved['oof'],oof_mask=saved['oof_mask'],
                                          oof_proba=saved.get('oof_proba'),oof_decision=saved.get('oof_decision'))
                            preserved_incumbent = {'row':row,'spec':saved_spec,'result':result}
                            checkpoint_status = 'verified'
                        except Exception as exc:
                            checkpoint_status = 'invalid_or_unavailable'
                            experience_warnings.append('Prior checkpoint unavailable; new fits remain required ('+type(exc).__name__+').')

                    def evaluate(spec, params, stage, *, resource=1.0, fold_count=None, trial=None, timeout_cap=None):
                        nonlocal experience_run, duplicate_proposals
                        if self.settings.resume_mode == "warm_start" and stage != "screen":
                            local_key = (spec.id, json.dumps(params, sort_keys=True, default=str))
                            if local_key in attempted_configs and attempted_configs[local_key].get("status") == "complete":
                                duplicate_proposals += 1
                                return attempted_configs[local_key]
                        if len(self.leaderboard_) >= self.settings.max_trials or time.monotonic() >= discovery_deadline - .2:
                            return None
                        index = len(self.leaderboard_)
                        seed = self.settings.seed
                        row = {"trial": index, "pipeline_id": spec.id, "id": spec.id, "name": spec.name,
                               "family": spec.family, "representation": spec.representation, "backend": spec.backend,
                               "stage": stage, "resource": resource, "params": params, "seed": seed,
                               "complexity": spec.complexity, "status": "running"}
                        allowance = min(effective_timeout, discovery_deadline - time.monotonic() - .1)
                        if timeout_cap is not None:
                            allowance = min(allowance, timeout_cap)
                        row["allocated_timeout_s"] = max(0.0, allowance)
                        self.leaderboard_.append(row)
                        ledger_trial = None
                        if experience is not None and experience_run is not None:
                            try:
                                ledger_trial = experience.begin_trial(experience_run, index, spec, params, seed, resource,
                                    fold_count or len(splits), stage, row["allocated_timeout_s"], evaluation_signature, environment_digest)
                                experience_counts["trial_starts"] += 1
                                ledger_trials[index] = ledger_trial
                            except Exception as exc:
                                experience_warnings.append("Experience write stopped (" + type(exc).__name__ + ").")
                                experience_run = None
                        if spec.id in unavailable_by_id:
                            row.update(status="unavailable", error=unavailable_by_id[spec.id], elapsed_s=0.0,
                                       allocated_timeout_s=0.0, metric=task.metric,
                                       validation_score_kind="not_evaluated", feasible=False)
                            emit("trial_complete", f"{spec.name}: unavailable.", pipeline=spec.name,
                                 status="unavailable", reason=row["error"], trial_stage=stage)
                            if ledger_trial is not None and experience_run is not None:
                                try:
                                    experience.finish_trial(ledger_trial, row)
                                except Exception as exc:
                                    experience_warnings.append("Experience write stopped (" + type(exc).__name__ + ").")
                                    experience_run = None
                            return dict(row)
                        emit(stage, f"Testing {spec.name}.", pipeline=spec.name)
                        phase_started = time.monotonic()
                        phase_name = "worker_startup_or_dispatch"
                        phase_elapsed = {}
                        def callback(event):
                            nonlocal experience_run
                            nonlocal phase_started, phase_name
                            event_time = time.monotonic()
                            phase_elapsed[phase_name] = phase_elapsed.get(phase_name, 0.0) + event_time - phase_started
                            phase_started, phase_name = event_time, event.get("event", "unknown")
                            if event.get("event") == "fold" and ledger_trial is not None and experience_run is not None:
                                try:
                                    fold = int(event["fold"])
                                    experience.record_fold(ledger_trial, fold, experience_digest(split_report["membership"][fold]),
                                        experience_digest({"resource": resource, "folds": fold_count or len(splits)}), float(event["score"]))
                                    experience_counts["folds"] += 1
                                except Exception as exc:
                                    experience_warnings.append("Experience write stopped (" + type(exc).__name__ + ").")
                                    experience_run = None
                            if event.get("event") == "fold" and trial is not None:
                                trial.report(event["intermediate_loss"], step=int(event["fold"]))
                                if trial.should_prune():
                                    return False
                            if event.get("event") == "fold":
                                emit("validation", f"{spec.name}: validation fold {int(event['fold']) + 1} completed.",
                                     pipeline=spec.name, fold=int(event["fold"]) + 1,
                                     folds=fold_count or len(splits), fold_score=event["score"], metric=task.metric)
                            if event.get("event") == "refit":
                                emit("refit", f"Saving a fully trained {spec.name}.")
                            return True
                        full = stage != "screen"
                        result = worker.run({"op": "evaluate", "spec": spec.to_dict(), "params": params, "seed": seed,
                                             "resource": resource, "fold_count": fold_count or len(splits), "cache_dir": cache,
                                             "refit": full, "model_path": str(temp / f"candidate-{index}.joblib")},
                                            timeout_s=allowance, on_event=callback)
                        phase_elapsed[phase_name] = phase_elapsed.get(phase_name, 0.0) + time.monotonic() - phase_started
                        row["worker_phase_elapsed_s"] = phase_elapsed
                        if result["status"] == "complete" and full and (
                                result.get("fold_count") != len(splits) or not result.get("export_verified") or
                                not result.get("model_path") or not Path(result["model_path"]).is_file()):
                            result["status"] = "failed"
                            result["error"] = "Incomplete validation or unverified refit cannot enter model selection."
                        if ledger_trial is not None and experience_run is not None:
                            try:
                                experience.finish_trial(ledger_trial, result)
                            except Exception as exc:
                                experience_warnings.append("Experience write stopped (" + type(exc).__name__ + ").")
                                experience_run = None
                        for key, value in result.items():
                            if key not in {"oof", "oof_mask", "oof_proba", "oof_decision", "model_path", "traceback"}:
                                row[key] = value
                        row["metric"] = task.metric
                        row["validation_score_kind"] = "selection_cv" if full else "screening_one_fold"
                        if result["status"] == "complete":
                            row["feasible"] = self._feasible(row)
                            if not full and self.settings.search_policy == "adaptive_multifidelity":
                                row["feasible"] = False  # Probes have no verified model or resource measurements.
                            if full:
                                item = {"row": row, "spec": spec, "result": result}
                                successes.append(item)
                        if full:
                            key = (spec.id, json.dumps(params, sort_keys=True, default=str))
                            attempted_configs[key] = result
                        eligible = [item for item in successes if item["row"].get("feasible")]
                        best = min(eligible, key=lambda item: item["row"]["loss"]) if eligible else None
                        preferred = best
                        if eligible and self.settings.selection_mode == "preferences":
                            from .selection import candidate_preferences
                            measured = candidate_preferences(eligible, metric=task.metric,
                                weights=self.settings.objective_weights, guardrail=self.settings.accuracy_guardrail)
                            if measured["ranked_indices"]:
                                preferred = eligible[measured["ranked_indices"][0]]
                        emit("trial_complete", f"{spec.name}: {result['status'].replace('_', ' ')}.",
                             pipeline=spec.name, status=result["status"], trial_stage=stage,
                             validation_score=result.get("score"), metric=task.metric,
                             best_validation_score=None if best is None else best["row"]["score"],
                             best_pipeline=None if best is None else best["row"]["name"],
                             selection_mode=self.settings.selection_mode,
                             preferred_validation_score=None if preferred is None else preferred["row"]["score"],
                             preferred_pipeline=None if preferred is None else preferred["row"]["name"],
                             full_cv_completed=len(successes))
                        return result

                    def record_proposal_failure(spec):
                        nonlocal experience_run
                        if experience is None or experience_run is None:
                            return
                        try:
                            attempt = len(self.leaderboard_)
                            trial_id = experience.begin_trial(experience_run,attempt,spec,{},self.settings.seed,1.0,
                                len(splits),'proposal',0.0,evaluation_signature,environment_digest)
                            experience.finish_trial(trial_id,{'status':'failed','elapsed_s':0.0})
                            ledger_trials[attempt] = trial_id
                            experience_counts['proposal_failures'] += 1
                        except Exception as exc:
                            experience_warnings.append('Proposal evidence could not be saved ('+type(exc).__name__+').')
                            experience_run = None

                    def ensemble_ledger(event, **data):
                        nonlocal experience_run
                        if experience is None or experience_run is None:
                            return None
                        try:
                            if event == 'begin':
                                members = [ledger_trials.get(member['row']['trial']) for member in data['members']]
                                if any(member is None for member in members):
                                    raise ValueError('Missing ensemble member evidence')
                                index = len(self.leaderboard_)
                                token = experience.begin_ensemble(experience_run,index,members,data['weights'],self.settings.seed,
                                    len(splits),data['timeout'],evaluation_signature,environment_digest,identifier=data['identifier'],
                                    weight_configurations_evaluated=data['weight_configurations_evaluated'])
                                ledger_trials[index] = token
                                experience_counts['ensemble_trials'] += 1
                                for i,score in enumerate(data['scores']):
                                    experience.record_fold(token,i,experience_digest(split_report['membership'][i]),
                                        experience_digest({'folds':len(splits),'resource':1.0,'type':'training_oof_ensemble'}),float(score))
                                    experience_counts['folds'] += 1
                                return token
                            if event == 'finish' and data.get('token'):
                                experience.finish_trial(data['token'],data['result'])
                        except Exception as exc:
                            experience_warnings.append('Ensemble evidence could not be saved ('+type(exc).__name__+').')
                            experience_run = None
                        return None

                    baseline_result = evaluate(baseline, parameters(baseline), "baseline")
                    if prior_incumbent:
                        incumbent_decision = "prior_not_revalidated"
                        if prior_incumbent['pipeline_id'] == baseline.id and json.loads(prior_incumbent['params_json']) == parameters(baseline) and baseline_result and baseline_result.get('status') == 'complete' and self._feasible(baseline_result):
                            incumbent_revalidated = True
                            incumbent_revalidated_loss = baseline_result['loss']
                            incumbent_revalidated_trial = next((item['row']['trial'] for item in successes if item['result'] is baseline_result),None)
                            if incumbent_revalidated_trial is not None:self.leaderboard_[incumbent_revalidated_trial]['revalidated_incumbent']=True
                    # Recipes are always evaluated on the current folds; historic
                    # scores never enter this run's selection. Start with the best
                    # eligible compatible prior, while retaining protected anchors.
                    if self.settings.resume_mode == "warm_start":
                        seen_warm = set()
                        warm_candidates = ([prior_incumbent] if prior_incumbent else []) + experience_recipes
                        for prior in warm_candidates:
                            identifier = prior["pipeline_id"]
                            if identifier not in by_id or identifier in seen_warm or by_id[identifier].family == "baseline":
                                continue
                            spec = by_id[identifier]
                            try:
                                warm_params = json.loads(prior["params_json"])
                                valid_keys = set(default_parameters(spec, self.profile_))
                                if not isinstance(warm_params, dict) or set(warm_params) - valid_keys:
                                    continue
                                warm_params.update((self.settings.candidate_parameters or {}).get(identifier, {}))
                                result = evaluate(spec, warm_params, "warm_start", timeout_cap=min(effective_timeout, max(1.0, self.settings.time_budget_s * .20)))
                                if result is not None:
                                    experience_counts["warm_started"] += 1
                                    if prior_incumbent and prior['trial_id'] == prior_incumbent['trial_id'] and warm_params == json.loads(prior_incumbent['params_json']) and result.get('status') == 'complete' and self._feasible(result):
                                        incumbent_revalidated = True
                                        incumbent_revalidated_loss = result['loss']
                                        incumbent_revalidated_trial = next((item['row']['trial'] for item in successes if item['result'] is result),None)
                                        if incumbent_revalidated_trial is not None:self.leaderboard_[incumbent_revalidated_trial]['revalidated_incumbent']=True
                                seen_warm.add(identifier)
                            except (ValueError, TypeError):
                                continue
                            break
                    if self.settings.search_policy == "legacy":
                        if shortlist:
                            evaluate(shortlist[0], parameters(shortlist[0]), "anchor")
                        screen_end = started + .40 * self.settings.time_budget_s
                        max_probes = min(len(shortlist) - 1, max(0, self.settings.max_trials // 2 - 1))
                        for spec in shortlist[1:max_probes + 1]:
                            if time.monotonic() >= screen_end:
                                break
                            result = evaluate(spec, parameters(spec), "screen", resource=.35, fold_count=1)
                            if result and result["status"] == "complete":
                                probe_results.append((result["loss"], spec))
                        probe_results.sort(key=lambda item: (item[0], item[1].cost, item[1].id))
                        promoted = []
                        families = set()
                        for _, spec in probe_results:
                            if spec.family not in families or len(promoted) >= max(1, self.settings.finalists // 2):
                                promoted.append(spec)
                                families.add(spec.family)
                            if len(promoted) >= self.settings.finalists:
                                break
                        # Preserve a candidate outside the highest screening scores so that
                        # cheap screening is not an irrevocable exclusion of every branch.
                        if probe_results and len(probe_results) > len(promoted) and self.settings.exploration_fraction > 0:
                            remaining = [s for _, s in probe_results if s not in promoted]
                            if remaining:
                                rng = np.random.default_rng(self.settings.seed + 19)
                                promoted.append(remaining[int(rng.integers(len(remaining)))])
                        for spec in promoted:
                            evaluate(spec, parameters(spec), "validate")
                        tuning_ids = list(dict.fromkeys([item["spec"].id for item in successes if item["spec"].family != "baseline"] + [s.id for s in promoted]))
                        if not tuning_ids and shortlist:
                            tuning_ids = [shortlist[0].id]
                        optuna.logging.set_verbosity(optuna.logging.WARNING)
                        study = optuna.create_study(direction="minimize",
                                                   sampler=optuna.samplers.TPESampler(seed=self.settings.seed, n_startup_trials=3),
                                                   pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))
                        # Leave a real trial slot and a short export window for an
                        # ensemble; consuming the entire cap here would make that
                        # advertised stage unreachable on every ordinary run.
                        tuning_limit = self.settings.max_trials - int(self.settings.ensemble)
                        ensemble_reserve = min(5.0, self.settings.time_budget_s * .05) if self.settings.ensemble else 1.0
                        while tuning_ids and len(self.leaderboard_) < tuning_limit and time.monotonic() < deadline - max(1.0, ensemble_reserve):
                            trial = study.ask()
                            chosen_id = trial.suggest_categorical("pipeline", tuning_ids)
                            spec = by_id[chosen_id]
                            try:
                                params = suggest_parameters(spec, trial, self.profile_)
                                result = evaluate(spec, params, "tune", trial=trial)
                                optuna_trials += 1
                                if result is None:
                                    study.tell(trial, state=optuna.trial.TrialState.FAIL)
                                    break
                                if result["status"] == "complete":
                                    study.tell(trial, result["loss"])
                                elif result["status"] == "pruned":
                                    study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                                else:
                                    study.tell(trial, state=optuna.trial.TrialState.FAIL)
                            except (ValueError, TypeError) as exc:
                                study.tell(trial, state=optuna.trial.TrialState.FAIL)
                                warnings.append(f"Skipped invalid search configuration for {spec.name}: {exc}")
                                record_proposal_failure(spec)
                                # Count a parameter-space failure; an invalid sampler cannot
                                # keep the scheduler spinning without spending its trial cap.
                                self.leaderboard_.append({"trial": len(self.leaderboard_), "pipeline_id": spec.id,
                                                          "name": spec.name, "stage": "tune", "status": "failed",
                                                          "error": str(exc), "elapsed_s": 0.0})
                        self.optuna_history_ = [{"number": t.number, "state": t.state.name, "value": t.value, "params": t.params,
                                                "intermediate_values": dict(t.intermediate_values)} for t in study.trials]
                    elif self.settings.search_policy == "fixed_portfolio":
                        for spec in shortlist:
                            evaluate(spec, parameters(spec), "portfolio")
                        self.optuna_history_ = []
                    elif self.settings.search_policy == "adaptive_multifidelity":
                        from .scheduling import multifidelity_promotions
                        reserve_s = min(2.0, max(.25, self.settings.time_budget_s * .05))
                        search_deadline = min(deadline - reserve_s, discovery_deadline)
                        trial_limit = self.settings.max_trials - int(self.settings.ensemble) - confirmation_reserve
                        adaptive_trace = {"experimental": True, "screen_folds": [0], "screen_resource": 1.0,
                            "finalization_reserve_s": reserve_s, "promotion_rule": "common-fold loss with seeded family exploration",
                            "protected_full_cv": [spec.id for spec in anchors], "promoted": [], "fallback": None,
                            "confirmation": self.settings.confirmation_mode, "resource_subsampling": "not_implemented"}
                        for spec in anchors:
                            remaining = search_deadline - time.monotonic()
                            if len(self.leaderboard_) >= trial_limit or remaining <= .1:
                                break
                            evaluate(spec, parameters(spec), "anchor", timeout_cap=min(effective_timeout, remaining))
                        contenders = [spec for spec in shortlist if spec not in anchors]
                        slots = max(0, trial_limit - len(self.leaderboard_))
                        n_screens = min(len(contenders), max(0, (slots * 2) // 3))
                        screened = []
                        screened_params = {}
                        for spec in contenders[:n_screens]:
                            remaining = search_deadline - time.monotonic()
                            if remaining <= .1:
                                break
                            params = parameters(spec)
                            result = evaluate(spec, params, "screen", resource=1.0, fold_count=1,
                                timeout_cap=min(effective_timeout, max(.1, self.settings.time_budget_s * .20), remaining))
                            if result is not None:
                                screened.append((result, spec))
                                screened_params[spec.id] = params
                                if result.get("status") == "complete":
                                    probe_results.append((result["loss"], spec))
                        promotion_slots = max(0, trial_limit - len(self.leaderboard_))
                        promoted = multifidelity_promotions(screened, limit=promotion_slots, seed=self.settings.seed,
                            rescue_time_limit=min(effective_timeout,max(0.,search_deadline-time.monotonic())),
                            protected_families=[spec.family for spec in anchors])
                        if not promoted and promotion_slots:
                            # A failed or unaffordable screen must not exclude every contender.
                            promoted = contenders[:promotion_slots]
                            adaptive_trace["fallback"] = "direct_full_cv_without_completed_screen"
                        adaptive_trace["promoted"] = [spec.id for spec in promoted]
                        timeout_ids = {spec.id for result,spec in screened if result.get('status')=='timeout'}
                        adaptive_trace["timeout_rescue_planned"] = [spec.id for spec in promoted if spec.id in timeout_ids]
                        adaptive_trace["timeout_rescue_attempted"] = []
                        for spec in promoted:
                            remaining = search_deadline - time.monotonic()
                            if remaining <= .1:
                                break
                            outcome = evaluate(spec, screened_params.get(spec.id, parameters(spec)), "validate",
                                timeout_cap=min(effective_timeout, remaining))
                            if spec.id in timeout_ids and outcome is not None:
                                adaptive_trace["timeout_rescue_attempted"].append(spec.id)
                        self.optuna_history_ = []
                    else:
                        # Complete several distinct, useful recipes before optimizing
                        # an incumbent. Cheap probes cannot exclude these anchors.
                        for position, spec in enumerate(anchors):
                            remaining_anchors = len(anchors) - position - 1
                            reserve = remaining_anchors * min(3.0, self.settings.time_budget_s * .02)
                            allowance = min(effective_timeout,
                                            max(1.0, self.settings.time_budget_s * search_plan["candidate_fraction"]),
                                            max(.1, deadline - time.monotonic() - reserve - 1.0))
                            evaluate(spec, parameters(spec), "anchor", timeout_cap=allowance)
                        equation_reserved = []
                        if self.settings.experimental_equations and task.task == 'regression':
                            from .scheduling import promote_research_candidates
                            equation_id = 'regression.tabular.raw.rational_equation'
                            shortlist, equation_reserved = promote_research_candidates(
                                shortlist, ordered, anchors, [equation_id],
                                exploration_fraction=self.settings.exploration_fraction,
                                preserve_ids=[s.id for s in mandatory], limit=self.settings.shortlist_size)
                            search_plan['experimental_equation_candidates'] = equation_reserved
                        contenders = [s for s in shortlist if s not in anchors]
                        probe_preferred = []
                        # An opt-in probe policy only observes the already-budgeted,
                        # fully completed training CV anchors. Test data is absent.
                        probe_channel = getattr(self.policy_snapshot, 'channel', None)
                        if probe_channel in {'local_research_probe_v1', 'local_research_probe_v2', 'local_research_probe_v3'}:
                            probe_args = dict(folds=len(splits), excluded_lineages=exclusions)
                            if probe_channel in {'local_research_probe_v2', 'local_research_probe_v3'}:
                                probe_args['profile'] = self.profile_
                            probe_prior, probe_info = self.policy_snapshot.recommend_after_probes(
                                task, [r['id'] for r in ranking], [item['row'] for item in successes], **probe_args)
                            global_trace.update(probe_info, enabled=False, recommendation_available=bool(probe_prior),
                                support=max((p['support'] for p in probe_prior.values()), default=0),
                                probe_candidates=[{'pipeline_id': pid, **prior} for pid, prior in sorted(probe_prior.items())])
                            if probe_prior:
                                probe_preferred = [pid for pid, prior in sorted(probe_prior.items(),
                                    key=lambda item: (-item[1]['priority_delta'], item[0]))
                                    if prior['priority_delta'] > 0]
                                previous_order = [s.id for s in contenders]
                                if probe_channel in {'local_research_probe_v2', 'local_research_probe_v3'}:
                                    from .scheduling import promote_research_candidates
                                    shortlist, promoted = promote_research_candidates(
                                        shortlist, ordered, anchors, probe_preferred,
                                        exploration_fraction=self.settings.exploration_fraction,
                                        preserve_ids=equation_reserved + [s.id for s in mandatory],
                                        limit=self.settings.shortlist_size)
                                    contenders = [s for s in shortlist if s not in anchors]
                                    global_trace['promoted_candidates'] = promoted
                                else:
                                    from paretosignal.cortex.probe_research import prioritize_contenders
                                    contenders = prioritize_contenders(contenders, probe_prior)
                                if [s.id for s in contenders] != previous_order:
                                    global_trace.update(enabled=True, contender_order_changed=True)
                                for row in ranking:
                                    if row['id'] in probe_prior:
                                        row['probe_priority_delta'] = probe_prior[row['id']]['priority_delta']
                                        row['reasons'].append('Experimental training-CV probe prior; independent evaluation is still required.')
                        queue, pending = contenders[:search_plan["wave_size"]], contenders[search_plan["wave_size"]:]
                        studies, tune_counts = {}, Counter()
                        duplicate_streaks, exhausted_ids = Counter(), set()
                        history = []
                        optuna.logging.set_verbosity(optuna.logging.WARNING)
                        reserve = min(5.0, self.settings.time_budget_s * .05) if self.settings.ensemble else .5
                        trial_limit = self.settings.max_trials - int(self.settings.ensemble)
                        tunes_since_challenge = search_plan["tunes_per_challenge"]
                        while len(self.leaderboard_) < trial_limit and time.monotonic() < deadline - max(.5, reserve):
                            if not queue and pending:
                                queue, pending = pending[:search_plan["wave_size"]], pending[search_plan["wave_size"]:]
                                coverage_waves += 1
                                emit("expand", f"Opening comparison wave {coverage_waves}: {len(queue)} additional shortlisted pipelines.",
                                     coverage_wave=coverage_waves, added_candidates=len(queue))
                            preferred_ids = None
                            if self.settings.selection_mode == "preferences":
                                from .selection import candidate_preferences
                                feasible = [item for item in successes if item["row"].get("feasible")]
                                if feasible:
                                    measured = candidate_preferences(feasible, metric=task.metric,
                                        weights=self.settings.objective_weights, guardrail=self.settings.accuracy_guardrail)
                                    preferred_ids = [feasible[index]["row"]["pipeline_id"] for index in measured["ranked_indices"]]
                            elif probe_preferred:
                                # At most half of the tuning-family slots are
                                # promoted by choose_tuning_candidate; successful
                                # CV and breadth protections still apply.
                                preferred_ids = probe_preferred
                            spec = choose_tuning_candidate(successes, tune_counts,
                                limit=min(self.settings.finalists, search_plan["tuning_families"]),
                                preferred_ids=preferred_ids, exhausted_ids=exhausted_ids)
                            distinct_attempted = len({row.get("pipeline_id") for row in self.leaderboard_ if row.get("family") != "baseline"})
                            protect_breadth = (distinct_attempted < min(search_plan["breadth_target"], len(shortlist)) and
                                time.monotonic() - started < self.settings.time_budget_s * search_plan["breadth_fraction"])
                            if queue and (protect_breadth or tunes_since_challenge >= search_plan["tunes_per_challenge"] or spec is None):
                                challenger = queue.pop(0)
                                # Keep a small opportunity for the next contender; the
                                # caller's per-trial ceiling remains a hard maximum.
                                allowance = min(effective_timeout, max(1.0, self.settings.time_budget_s * search_plan["candidate_fraction"]),
                                                max(.1, deadline - time.monotonic() - reserve))
                                evaluate(challenger, parameters(challenger), "challenge", timeout_cap=allowance)
                                tunes_since_challenge = 0
                                continue
                            if spec is None:
                                break
                            if probe_preferred and self.settings.selection_mode != 'preferences':
                                cold_tune = choose_tuning_candidate(successes, tune_counts,
                                    limit=min(self.settings.finalists, search_plan['tuning_families']),
                                    exhausted_ids=exhausted_ids)
                                if cold_tune is not None and cold_tune.id != spec.id:
                                    global_trace.update(enabled=True, tuning_choice_changed=True)
                            if spec.id not in studies:
                                stable_seed = (self.settings.seed + int(hashlib.sha256(spec.id.encode()).hexdigest()[:8], 16)) % (2**32 - 1)
                                studies[spec.id] = optuna.create_study(direction="minimize",
                                    sampler=optuna.samplers.TPESampler(seed=stable_seed, n_startup_trials=search_plan["tpe_startup_trials"]),
                                    pruner=optuna.pruners.NopPruner())
                                # Revisit the recorded starting recipe as a proposal;
                                # exact duplicates reuse its TRAIN-CV evidence below.
                                from .experience_params import valid_enqueued_parameters
                                initial = valid_enqueued_parameters(spec, parameters(spec), self.profile_)
                                if initial:
                                    studies[spec.id].enqueue_trial(initial)
                                if self.settings.resume_mode == 'warm_start':
                                    from .experience_params import valid_enqueued_parameters
                                    seen_recipes = set()
                                    for prior in experience_recipes:
                                        if prior['pipeline_id'] != spec.id:
                                            continue
                                        historical = valid_enqueued_parameters(spec, json.loads(prior['params_json']), self.profile_)
                                        key = json.dumps(historical, sort_keys=True)
                                        if historical and key not in seen_recipes:
                                            studies[spec.id].enqueue_trial(historical)
                                            seen_recipes.add(key)
                                            experience_counts['historical_tuning_enqueued'] += 1
                                            if len(seen_recipes) >= 3:
                                                break
                            study = studies[spec.id]
                            trial = study.ask()
                            trial.set_user_attr("pipeline_id", spec.id)
                            tune_counts[spec.id] += 1
                            optuna_trials += 1
                            try:
                                params = suggest_parameters(spec, trial, self.profile_)
                                params.update((self.settings.candidate_parameters or {}).get(spec.id, {}))
                                key = (spec.id, json.dumps(params, sort_keys=True, default=str))
                                previous = attempted_configs.get(key)
                                if previous is not None:
                                    duplicate_proposals += 1
                                    duplicate_streaks[spec.id] += 1
                                    trial.set_user_attr("reused_configuration", True)
                                    if previous.get("status") == "complete":
                                        study.tell(trial, previous["loss"])
                                    else:
                                        study.tell(trial, state=optuna.trial.TrialState.FAIL)
                                    if duplicate_streaks[spec.id] >= 3:
                                        exhausted_ids.add(spec.id)
                                    tunes_since_challenge += 1
                                    continue
                                duplicate_streaks[spec.id] = 0
                                result = evaluate(spec, params, "tune", trial=trial,
                                                  timeout_cap=max(.1, deadline - time.monotonic() - reserve))
                                if result is None:
                                    study.tell(trial, state=optuna.trial.TrialState.FAIL)
                                    break
                                if result["status"] == "complete":
                                    study.tell(trial, result["loss"])
                                elif result["status"] == "pruned":
                                    study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                                else:
                                    study.tell(trial, state=optuna.trial.TrialState.FAIL)
                            except (ValueError, TypeError) as exc:
                                study.tell(trial, state=optuna.trial.TrialState.FAIL)
                                warnings.append(f"Skipped invalid search configuration for {spec.name}: {exc}")
                                record_proposal_failure(spec)
                                self.leaderboard_.append({"trial": len(self.leaderboard_), "pipeline_id": spec.id,
                                    "name": spec.name, "family": spec.family, "representation": spec.representation,
                                    "stage": "tune", "status": "failed", "error": str(exc), "elapsed_s": 0.0})
                            tunes_since_challenge += 1
                        for identifier, study in studies.items():
                            history.extend({"pipeline_id": identifier, "number": t.number,
                                "state": t.state.name, "value": t.value, "params": t.params,
                                "intermediate_values": dict(t.intermediate_values),
                                "reused_configuration": bool(t.user_attrs.get("reused_configuration", False))} for t in study.trials)
                        self.optuna_history_ = history
                    if preserved_incumbent is not None and (not incumbent_revalidated or
                            (incumbent_revalidated_loss is not None and prior_incumbent['loss'] < incumbent_revalidated_loss)):
                        prior_row = preserved_incumbent['row']
                        prior_row['trial'] = len(self.leaderboard_)
                        self.leaderboard_.append(prior_row)
                        successes.append(preserved_incumbent)
                        checkpoint_reused = True
                        if confirmation_enabled:
                            if incumbent_revalidated_trial is not None:
                                self.leaderboard_[incumbent_revalidated_trial].pop('revalidated_incumbent',None)
                            incumbent_revalidated_trial=prior_row['trial']
                            prior_row['revalidated_incumbent']=True
                        if experience is not None and experience_run is not None:
                            try:
                                ledger_trials[prior_row['trial']] = experience.record_reuse(experience_run,prior_row['trial'],prior_incumbent['trial_id'],prior_row['elapsed_s'])
                            except Exception as exc:
                                experience_warnings.append('Checkpoint reuse could not be recorded ('+type(exc).__name__+').')
                    candidates = [item for item in successes if item["row"].get("feasible")]
                    if not candidates:
                        if experience is not None and experience_run is not None:
                            try:
                                experience.finish_run(experience_run, time.monotonic()-started, 'no_eligible_candidates', status='failed')
                            except Exception:
                                pass
                            experience.close()
                            experience = None
                            experience_run = None
                        raise RuntimeError("No complete trained model satisfied the task and resource constraints. Increase the budget or inspect the trial failures.")
                    if (self.settings.confirmation_ensemble and len(self.leaderboard_) < self.settings.max_trials - confirmation_reserve
                            and time.monotonic() < search_deadline - .1):
                        ensemble = self._try_ensemble(candidates, y, task, splits, worker, temp, search_deadline, emit, ensemble_ledger)
                        if ensemble is not None:
                            successes.append(ensemble)
                            if ensemble['row'].get('feasible'):
                                candidates.append(ensemble)
                    chosen, tie_band = self._choose(candidates, y, task)
                    if confirmation_enabled:
                        from .confirmation import confirmation_protocol, freeze_finalists, evaluate_confirmation, paired_loss_differences
                        discovery_chosen, discovery_tie, discovery_selection = chosen, tie_band, self.selection_details_
                        confirmation_report = {'status':'fallback', 'reason':'insufficient_finalists_or_budget',
                            'attempts':[], 'candidates':[], 'protocols':[], 'fallback_policy':'full_discovery_cv',
                            'requested_repeats':self.settings.confirmation_repeats, 'effective_repeats':0,
                            'aggregation':'unweighted_mean_of_all_recorded_fold_scores',
                            'note':'TRAIN-only confirmation; repeated folds are not independent test evidence. Per-repeat predictions are not retained.'}
                        remaining_slots = self.settings.max_trials - len(self.leaderboard_)
                        preferred_trial = chosen['row']['trial'] if self.settings.selection_mode == 'preferences' else None
                        ensemble_trial = next((item['row']['trial'] for item in candidates
                                               if item['row'].get('family') == 'ensemble'), None) if self.settings.confirmation_ensemble else None
                        if self.settings.confirmation_ensemble:
                            confirmation_report['ensemble_candidate_status'] = 'frozen' if ensemble_trial is not None else 'unavailable'
                        if preferred_trial is not None:
                            confirmation_report['freeze_rule'] = 'preference_v1'
                        elif ensemble_trial is not None:
                            confirmation_report['freeze_rule'] = 'ensemble_v1'
                        if incumbent_revalidated_trial is not None:
                            confirmation_report['incumbent_trial'] = incumbent_revalidated_trial
                            confirmation_report['freeze_rule'] = 'preference_incumbent_v1' if preferred_trial is not None else 'incumbent_v1'
                        try:
                            frozen = freeze_finalists(candidates, limit=min(self.settings.finalists, remaining_slots),
                                                      preferred_trial=preferred_trial, ensemble_trial=ensemble_trial,
                                                      incumbent_trial=incumbent_revalidated_trial)
                        except ValueError as exc:
                            if 'Insufficient slots' not in str(exc):raise
                            confirmation_report['reason']='insufficient_slots_for_required_finalists'
                            frozen=[]
                        if len(frozen) >= 2 and remaining_slots >= len(frozen):
                            try:
                                protocols = confirmation_protocol(y, task.task, split=task.split, folds=len(splits),
                                    seed=self.settings.seed, repeats=self.settings.confirmation_repeats,
                                    groups=groups, times=times, gap=task.gap,
                                    exclude_digests=[split_report['split_sha256']], exclude_memberships=[split_report['membership']])
                                confirmation_report['effective_repeats'] = len(protocols)
                                confirmation_report['repeat_reduction_reason'] = ('invalid_duplicate_or_discovery_identical_split'
                                    if len(protocols) < self.settings.confirmation_repeats else None)
                                confirmation_report['protocols'] = [
                                    {'repeat':p['repeat'], 'seed':p['seed'], 'split_sha256':p['split_sha256'],
                                     'rule':p['rule'], 'time_test_size':p['time_test_size'],
                                     'folds':p['folds'], 'membership':[{'fold':i,'train':a.tolist(),'validation':b.tolist()}
                                         for i,(a,b) in enumerate(p['pairs'])]} for p in protocols]
                                confirmation_report['frozen_trials'] = [item['row']['trial'] for item in frozen]
                                if remaining_slots < len(frozen) * len(protocols) + int(ensemble_trial is not None):
                                    raise ValueError('insufficient_trial_slots_for_common_protocol')
                                # The discovery worker is closed before the confirmation worker starts,
                                # so the same process-tree memory cap is not doubled.
                                worker.close()
                                confirmation_deadline = deadline - min(2.0, max(.25, self.settings.time_budget_s * .05))
                                emit('confirmation', 'Checking frozen finalists on common training folds.',
                                     confirmation_finalists=len(frozen), confirmation_repeats=len(protocols))
                                for protocol in protocols:
                                    confirmation_path = temp / ('confirmation-' + str(protocol['repeat']) + '.joblib')
                                    joblib.dump({**payload, 'splits':protocol['pairs']}, confirmation_path, compress=0)
                                    with BoundedWorker(confirmation_path, memory_limit_mb=self.settings.memory_limit_mb,
                                                       threads=self.settings.threads_per_trial) as confirmation_worker:
                                        for item in frozen:
                                            remaining = confirmation_deadline - time.monotonic()
                                            if remaining <= .1:
                                                break
                                            nested = item['row'].get('family') == 'ensemble'
                                            request = ({'op':'confirm_frozen_ensemble', 'members':item['row']['ensemble_member_recipes'],
                                                'inner_folds':min(3,len(splits)), 'seed':self.settings.seed, 'gap':task.gap}
                                                if nested else {'op':'evaluate', 'spec':item['spec'].to_dict(),
                                                'params':item['row']['params'], 'seed':item['row']['seed'], 'resource':1.0,
                                                'fold_count':len(splits), 'cache_dir':None, 'refit':False})
                                            fit_starts = {'inner':0,'outer':0}
                                            def record_nested_event(event):
                                                if event.get('event') == 'inner_fit': fit_starts['inner'] += 1
                                                elif event.get('event') == 'outer_refit': fit_starts['outer'] += 1
                                            outcome = confirmation_worker.run(request,timeout_s=min(effective_timeout,remaining),
                                                on_event=record_nested_event if nested else None)
                                            attempt = {'trial':item['row']['trial'],
                                                'repeat':protocol['repeat'], 'split_sha256':protocol['split_sha256'],
                                                'status':outcome['status'], 'fold_scores':outcome.get('fold_scores'),
                                                'elapsed_s':outcome.get('elapsed_s',0.0)}
                                            if nested and outcome['status'] == 'complete':
                                                from .nested_ensemble import audit_nested_evidence
                                                checked = audit_nested_evidence(outcome,request,{**payload,'splits':protocol['pairs']})
                                                if checked['status'] != 'verified':
                                                    attempt.update(status='failed', error='Nested confirmation evidence failed validation.')
                                                else:
                                                    attempt['fold_scores'] = [fold['score'] for fold in outcome['folds']]
                                                    attempt['nested_evidence'] = outcome
                                            if nested:
                                                attempt['member_fit_starts'] = fit_starts
                                            confirmation_report['attempts'].append(attempt)
                                            emit('confirmation', f"Confirmation for {item['row']['name']}: {attempt['status'].replace('_',' ')}.",
                                                 confirmation_attempts=len(confirmation_report['attempts']),
                                                 confirmation_repeat=protocol['repeat'] + 1)
                                            if attempt['status'] != 'complete':
                                                break
                                        confirmation_worker_starts += confirmation_worker.starts
                                        confirmation_peak_rss = max(confirmation_peak_rss, confirmation_worker.peak_rss_mb)
                                    if len(confirmation_report['attempts']) < (protocol['repeat'] + 1) * len(frozen):
                                        break
                                evidence = evaluate_confirmation(frozen, protocols, confirmation_report['attempts'], metric=task.metric)
                                confirmation_report.update(evidence)
                                if evidence['status'] == 'complete':
                                    by_trial = {row['trial']:row for row in evidence['candidates']}
                                    confirmed = [{'spec':item['spec'], 'result':item['result'],
                                        'row':dict(item['row'], score=by_trial[item['row']['trial']]['score'],
                                                   loss=by_trial[item['row']['trial']]['loss'],
                                                   fold_scores=by_trial[item['row']['trial']]['fold_scores'])} for item in frozen]
                                    chosen, tie_band = self._choose(confirmed, y, task)
                                    if chosen['row'].get('family') == 'ensemble':
                                        from .nested_ensemble import audit_refit_evidence
                                        remaining = confirmation_deadline - time.monotonic()
                                        if remaining <= .1:
                                            raise ValueError('insufficient_time_for_confirmed_ensemble_refit')
                                        refit_request = {'op':'refit_frozen_ensemble','members':chosen['row']['ensemble_member_recipes'],
                                            'inner_folds':min(3,len(splits)), 'seed':self.settings.seed, 'gap':task.gap,
                                            'model_path':str(temp / 'confirmed-ensemble.joblib')}
                                        refit_starts = {'inner':0,'full':0}
                                        def record_refit_event(event):
                                            if event.get('event') == 'inner_fit': refit_starts['inner'] += 1
                                            elif event.get('event') == 'refit': refit_starts['full'] += 1
                                        with BoundedWorker(dataset_path, memory_limit_mb=self.settings.memory_limit_mb,
                                                           threads=self.settings.threads_per_trial) as refit_worker:
                                            refit = refit_worker.run(refit_request,timeout_s=min(effective_timeout,remaining),on_event=record_refit_event)
                                            confirmation_worker_starts += refit_worker.starts
                                            confirmation_peak_rss = max(confirmation_peak_rss,refit_worker.peak_rss_mb)
                                        confirmation_report['ensemble_refit'] = {k:v for k,v in refit.items() if k not in {'model_path','traceback'}}
                                        confirmation_report['ensemble_refit']['member_fit_starts'] = refit_starts
                                        refit_accepted = (refit['status'] == 'complete' and self._feasible(refit)
                                                and audit_refit_evidence(refit,refit_request,payload)['status'] == 'verified')
                                        confirmation_report['ensemble_refit']['accepted'] = refit_accepted
                                        if not refit_accepted:
                                            raise ValueError('confirmed_ensemble_refit_failed_or_infeasible')
                                        chosen['result'] = {**chosen['result'], **refit}
                                        chosen['row'].update(model_bytes=refit['model_bytes'],latency_ms_per_row=refit['latency_ms_per_row'])
                                    self.selection_details_['rule'] = (
                                        'Maximize the weighted preference score inside the common confirmation-CV quality guardrail.'
                                        if self.settings.selection_mode == 'preferences' else
                                        'Strictly minimize completed common confirmation-CV loss; break exact ties by simplicity.')
                                    confirmation_report['selected_trial'] = chosen['row']['trial']
                                    confirmation_report['paired_loss_differences'] = paired_loss_differences(
                                        evidence['candidates'], chosen['row']['trial'], metric=task.metric)
                                    confirmation_report['paired_variation_note'] = 'Descriptive fold differences; repeated folds are not independent observations or a confidence interval.'
                            except (ValueError, OSError, RuntimeError) as exc:
                                chosen, tie_band, self.selection_details_ = discovery_chosen, discovery_tie, discovery_selection
                                for key in ('selected_trial','paired_loss_differences','paired_variation_note'):
                                    confirmation_report.pop(key,None)
                                confirmation_report.update(status='fallback', reason=str(exc), candidates=[])
                        adaptive_trace['confirmation'] = confirmation_report['status']
                    # Equal-weight ensembles are evaluated with the same OOF membership.
                    # Their CV score participates in selection and is explicitly labeled.
                    ensemble_deadline = search_deadline if self.settings.search_policy == "adaptive_multifidelity" else deadline
                    if (self.settings.ensemble and not confirmation_enabled and self.settings.search_policy != "fixed_portfolio" and
                            len(self.leaderboard_) < self.settings.max_trials and time.monotonic() < ensemble_deadline - 1):
                        ensemble = self._try_ensemble(candidates, y, task, splits, worker, temp, ensemble_deadline, emit, ensemble_ledger)
                        if ensemble is not None:
                            successes.append(ensemble)
                            if ensemble["row"].get("feasible"):
                                candidates.append(ensemble)
                                chosen, tie_band = self._choose(candidates, y, task)
                    estimator = joblib.load(chosen["result"]["model_path"])
                    chosen_trial_id = ledger_trials.get(chosen['row'].get('trial'))
                    if experience is not None and experience_run is not None:
                        try:
                            if confirmation_enabled:
                                # The incumbent table stores discovery-CV trial scores;
                                # a confirmation-selected model is not comparable there.
                                incumbent_decision = 'not_recorded_confirmation_selection'
                            elif chosen['row'].get('reused_from_trial_id'):
                                incumbent_decision = 'prior_checkpoint_retained'
                            elif chosen_trial_id and (prior_incumbent is None or incumbent_revalidated or checkpoint_reused):
                                receipt = None
                                if self.settings.retain_checkpoints:
                                    from .checkpoints import save_checkpoint
                                    receipt = save_checkpoint(self.settings.experience_path, model_path=chosen['result']['model_path'],
                                        row=chosen['row'], result=chosen['result'], strict_identity=checkpoint_strict_identity,
                                        evaluation_signature=evaluation_signature, policy_signature=policy_signature,
                                        environment_digest=environment_digest, trial_id=chosen_trial_id)
                                updated = experience.set_incumbent(evaluation_signature, policy_signature, chosen_trial_id, checkpoint_digest=receipt, only_if_absent=self.settings.resume_mode == 'off')
                                if receipt and not updated:
                                    from .checkpoints import discard_checkpoint
                                    discard_checkpoint(self.settings.experience_path,receipt)
                                    checkpoint_status = 'existing_incumbent_retained'
                                elif receipt:
                                    checkpoint_status = 'saved'
                                incumbent_decision = ('selected_after_comparison' if prior_incumbent else 'initial_recipe_recorded') if updated else 'existing_incumbent_retained'
                            elif prior_incumbent:
                                incumbent_decision = 'prior_retained_unconfirmed'
                        except Exception as exc:
                            experience_warnings.append('Incumbent record or checkpoint could not be saved ('+type(exc).__name__+').')
                    self.selected_name_ = chosen["row"]["name"]
                    self.model_ = TrainedPipeline(estimator, task=task.task, input_kind=task.input_kind,
                                                   feature_names=feature_names, classes=classes)
                    self._oof = {key: chosen["result"].get(key) for key in ("oof", "oof_mask", "oof_proba", "oof_decision")}
                    self._training_y = y
                    self._training_order = order
                    if self.settings.retain_candidates:
                        self.candidate_artifacts_ = self._retain_candidates(
                            successes, output_dir, y, order, feature_names, classes, split_report)
                    peak_rss, starts = max(worker.peak_rss_mb,confirmation_peak_rss), worker.starts + confirmation_worker_starts
            elapsed = time.monotonic() - started
            if experience is not None:
                if experience_run is not None:
                    try:
                        experience.finish_run(experience_run, elapsed, "search_completed")
                    except Exception as exc:
                        experience_warnings.append("Experience run close failed (" + type(exc).__name__ + ").")
                experience.close()
                experience = None
                experience_run = None
            physical_trials = sum(not r.get('reused_from_trial_id') for r in self.leaderboard_) + len(confirmation_report['attempts']) + int('ensemble_refit' in confirmation_report)
            complete = [r for r in self.leaderboard_ if r["status"] == "complete" and r["stage"] != "screen"]
            failures = [r for r in self.leaderboard_ if r["status"] not in {"complete", "pruned"}]
            coverage = coverage_report(catalogue, available, shortlist, anchors, self.leaderboard_)
            selection_budget_remaining = max(0.0, self.settings.time_budget_s - elapsed)
            if self.settings.search_policy == "fixed_portfolio" and all(
                    s.id in {r.get("pipeline_id") for r in self.leaderboard_} for s in shortlist):
                stop_reason = "portfolio_attempted"
            elif physical_trials >= self.settings.max_trials - int(self.settings.ensemble and not self.settings.confirmation_ensemble):
                stop_reason = "trial_limit"
            elif selection_budget_remaining <= max(5.0, self.settings.time_budget_s * .05):
                stop_reason = "time_budget"
            else:
                stop_reason = "no_eligible_candidates_to_tune"
            if coverage["protected_incomplete"]:
                warnings.append(f"{len(coverage['protected_incomplete'])} protected candidate(s) did not finish full validation; the search has incomplete strong-model coverage.")
            if stop_reason == "trial_limit" and selection_budget_remaining > max(5.0, self.settings.time_budget_s * .10):
                warnings.append("The trial-count limit stopped search while time remained. Raise max_trials as well as the time budget to search further.")
            if chosen["row"].get("family") == "baseline":
                warnings.append("The selected model is the baseline; this run did not establish a stronger predictor.")
            warnings.append("Validation scores were used to select this pipeline and are optimistic selection evidence. Evaluate on untouched labelled data to measure independent performance.")
            self.report_ = {
                "version": "0.17.1", "status": "baseline_only" if chosen["row"].get("family") == "baseline" else "trained",
                "task": task.to_dict(), "selected_pipeline": {k: chosen["row"].get(k) for k in ("trial", "pipeline_id", "name", "family", "representation", "backend", "params", "seed")},
                "metric": task.metric, "validation_score": chosen["row"]["score"],
                "validation_score_kind": "confirmation_cv" if confirmation_report['status'] == 'complete' else "selection_cv",
                "validation": split_report, "profile": self.profile_, "classes": None if classes is None else classes.tolist(),
                "positive_label": None if classes is None or len(classes) != 2 else classes[positive].item() if hasattr(classes[positive], "item") else classes[positive],
                "selection": {"tie_tolerance": tie_band, "candidate_count": len(confirmation_report['candidates']) if confirmation_report['status'] == 'complete' else len(complete),
                              **getattr(self, "selection_details_", {"mode": self.settings.selection_mode,
                                  "rule": "Custom selection override; inspect the audit for compliance."})},
                "catalogue": {"total_for_task": len(catalogue), "available_compatible": len(available), "shortlisted": len(shortlist),
                              "shortlist": [s.id for s in shortlist], "excluded": unavailable},
                "coverage": coverage, "candidate_artifacts": self.candidate_artifacts_, "search_plan": search_plan,
                "confirmation": confirmation_report,
                "timing": {"input_validation_split_and_profile_s": input_profile_elapsed, "routing_s": routing_elapsed,
                    "worker_phase_elapsed_s": {phase: sum(row.get("worker_phase_elapsed_s", {}).get(phase, 0.0) for row in self.leaderboard_)
                        for phase in sorted({phase for row in self.leaderboard_ for phase in row.get("worker_phase_elapsed_s", {})})},
                    "note": "Worker phase intervals include event transport and callback overhead; startup or dispatch is combined. Final report and bundle saving are excluded."},
                "routing": ranking, "search": {"elapsed_s": elapsed, "budget_s": self.settings.time_budget_s,
                           "n_trials": physical_trials, "n_reused": int(checkpoint_reused), "n_completed": len(complete),
                           "n_failed": len(failures) + sum(row['status'] not in {'complete','pruned'} for row in confirmation_report['attempts']) + int('ensemble_refit' in confirmation_report and not confirmation_report['ensemble_refit'].get('accepted')),
                           "n_screened": len(probe_results), "optuna_trials": optuna_trials, "worker_starts": starts,
                           "peak_worker_tree_rss_mb": peak_rss, "memory_limit_mb": self.settings.memory_limit_mb,
                           "policy": self.settings.search_policy, "stop_reason": stop_reason,
                           "depth": self.settings.search_depth, "coverage_waves": coverage_waves,
                           "duplicate_proposals_reused": duplicate_proposals,
                           "stages": {stage: {"attempted": sum(row.get("stage") == stage for row in self.leaderboard_),
                                                "completed": sum(row.get("stage") == stage and row.get("status") == "complete" for row in self.leaderboard_),
                                                "elapsed_s": sum(float(row.get("elapsed_s", 0)) for row in self.leaderboard_ if row.get("stage") == stage)}
                                      for stage in dict.fromkeys(row.get("stage") for row in self.leaderboard_)},
                           "unused_budget_s": selection_budget_remaining,
                           "max_trials": self.settings.max_trials,
                           "n_distinct_full_cv": coverage["distinct_full_cv"],
                           "resource_policy": "Shared wall budget; per-trial deadlines and sampled worker-process-tree RSS; completed models are retained.",
                           "adaptive_multifidelity": adaptive_trace,
                           "cleanup_and_reporting_seconds_included": False,
                           "elapsed_scope": "Search, worker cleanup and optional candidate retention; excludes final report assembly and bundle saving."},
                "settings": self.settings.to_dict(), "model_bytes": chosen["row"].get("model_bytes"),
                "latency_ms_per_row": chosen["row"].get("latency_ms_per_row"),
                "latency_measurement": "Median of three warmed prediction batches on this host; not a deployment latency guarantee.",
                "equation": chosen["row"].get("equation"), "equation_details": chosen["row"].get("equation_details"),
                "warnings": list(dict.fromkeys(warnings)),
                "test_data_used_for_selection": False,
            }
            self.report_["experience"] = {"schema_version": 3, "mode": self.settings.experience_mode,
                "resume_mode": self.settings.resume_mode, "snapshot_digest": experience_snapshot,
                "compatible_prior_recipes": len(experience_recipes), "transfer_lineages": len(transfer_records),
                "lineage_known": bool(self.settings.lineage_id), "counts": experience_counts,
                "cumulative": {**cumulative, "new_elapsed_s": elapsed,
                    "known_total_elapsed_s": cumulative['prior_known_elapsed_s']+elapsed},
                "exploration_reserved": len(transfer_exploration),
                "exploration_attempted": len(set(transfer_exploration) & {r.get('pipeline_id') for r in self.leaderboard_}),
                "incumbent": {"prior_found": prior_incumbent is not None, "revalidated": incumbent_revalidated,
                    "decision": incumbent_decision, "checkpoint_available": checkpoint_status in {'verified','saved'},
                    "checkpoint_status": checkpoint_status, "reused": checkpoint_reused},
                "exact_resume": False, "warnings": experience_warnings,
                "note": ("When recording succeeds, only discovery-CV observations are saved. Confirmation scores and the confirmation-selected incumbent are not written to experience."
                    if confirmation_enabled and self.settings.experience_mode == 'read_write' else
                    "Local experience is read only; this search does not write experience."
                    if confirmation_enabled and self.settings.experience_mode == 'read' else
                    "Prior recipes are re-evaluated. An authenticated incumbent checkpoint may be compared on the identical training-CV protocol if re-evaluation fails; independent evaluation outcomes never guide selection.")}
            if confirmation_enabled:
                attempts = confirmation_report['attempts']
                self.report_['search']['stages']['confirmation'] = {'attempted':len(attempts),
                    'completed':sum(row['status']=='complete' for row in attempts),
                    'elapsed_s':sum(float(row.get('elapsed_s',0)) for row in attempts),
                    'nested_inner_member_fit_starts':sum(row.get('member_fit_starts',{}).get('inner',0) for row in attempts),
                    'nested_outer_member_refit_starts':sum(row.get('member_fit_starts',{}).get('outer',0) for row in attempts),
                    'delivery_refit_attempted':int('ensemble_refit' in confirmation_report),
                    'delivery_member_fit_starts':confirmation_report.get('ensemble_refit',{}).get('member_fit_starts',{})}
            self.report_['global_intelligence'] = {**global_trace, 'recipe_proposals_modified': sorted(global_recipes_applied)}
            self.report_["settings"]["experience_path"] = None
            self.report_["settings"]["experience_snapshot_path"] = None
            self.report_["settings"]["lineage_id"] = None
            self.report_["settings"]["excluded_lineages"] = []
            self.report_["settings"]["excluded_fingerprints"] = []
            self.report_["warnings"].extend(experience_warnings)
            self.report_["selected_pipeline"]["id"] = self.report_["selected_pipeline"]["pipeline_id"]
            mask = self._oof["oof_mask"]
            self.report_["validation_metrics"] = metric_report(y[mask], self._oof["oof"][mask], task.task,
                proba=None if self._oof["oof_proba"] is None else self._oof["oof_proba"][mask],
                decision=None if self._oof["oof_decision"] is None else self._oof["oof_decision"][mask], positive_index=positive, class_names=classes)
            self.report_["validation_metrics_note"] = ("Pooled discovery-CV OOF diagnostics from discovery weights, which may differ from the delivered refit weights; selection used separate common confirmation folds."
                if confirmation_report['status'] == 'complete' and chosen['row'].get('family') == 'ensemble' else
                "Pooled discovery-CV OOF diagnostics; selection used separate common confirmation folds."
                if confirmation_report['status'] == 'complete' else
                "Pooled OOF diagnostic metrics; the selection objective above is the mean of fold scores.")
            if self.settings.history_path:
                try:
                    from .routing import HistoryStore
                    records = [dict(r, score_source="selection_cv") for r in complete if r.get("family") != "ensemble"]
                    HistoryStore(self.settings.history_path).record_run(self.profile_, task, records)
                    self.report_["history_recorded"] = True
                except (ValueError, OSError, TypeError) as exc:
                    self.report_["warnings"].append(f"Search completed, but its optional history could not be saved: {exc}")
            if output_dir is not None:
                self.save(output_dir)
            if progress_callback is not None:
                progress_callback(dict(stage="complete", message=f"Your trained model is ready: {self.selected_name_}.", progress=1.0,
                                       elapsed_s=elapsed, trials=len(self.leaderboard_)))
            return self
        finally:
            if experience is not None:
                if experience_run is not None:
                    try:
                        import sys
                        exc = sys.exc_info()[1]
                        status = 'interrupted' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else 'failed'
                        experience.finish_run(experience_run,time.monotonic()-started,'search_aborted',status=status)
                    except Exception:
                        pass
                experience.close()

    def _retain_candidates(self, candidates, output_dir, y, order, feature_names, classes, split_report):
        """Freeze full-CV candidates before any caller supplies an audit TEST set."""
        from .artifacts import write_json
        destination = Path(output_dir).expanduser().resolve()
        candidate_root = destination / "candidates"
        candidate_root.mkdir(parents=True, exist_ok=True)
        # Never mix stale candidates from a previous search into this run's seal.
        if (candidate_root / "manifest.json").exists():
            raise ValueError("Candidate-retention destination already contains a run; choose a new output_dir.")
        manifest = []
        for item in candidates:
            row, result = item["row"], item["result"]
            folder = candidate_root / f"trial-{int(row['trial']):04d}"
            folder.mkdir(exist_ok=False)
            model_path, oof_path = folder / "model.joblib", folder / "oof.npz"
            estimator = joblib.load(result["model_path"])
            wrapped = TrainedPipeline(estimator, task=self.task.task, input_kind=self.task.input_kind,
                                      feature_names=feature_names, classes=classes)
            joblib.dump(wrapped, model_path, compress=3)
            values = {"y": y, "prediction": result["oof"], "mask": result["oof_mask"], "train_order": order}
            if result.get("oof_proba") is not None:
                values["probabilities"] = result["oof_proba"]
            if result.get("oof_decision") is not None:
                values["decision"] = result["oof_decision"]
            np.savez_compressed(oof_path, **values)
            record = {key: row.get(key) for key in (
                "trial", "pipeline_id", "name", "family", "representation", "params", "seed", "stage",
                "score", "loss", "fold_scores", "feasible", "metric")}
            record.update(model_path=model_path.relative_to(destination).as_posix(),
                          model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                          oof_path=oof_path.relative_to(destination).as_posix(),
                          oof_sha256=hashlib.sha256(oof_path.read_bytes()).hexdigest(),
                          model_type="TrainedPipeline", evidence="selection_cv")
            manifest.append(record)
            del wrapped, estimator
        write_json(candidate_root / "manifest.json", {
            "version": "cesr-candidates-1", "models": manifest,
            "classes": None if classes is None else classes.tolist(), "feature_names": feature_names,
            "train_order": order.tolist(), "validation": split_report,
            "test_data_used": False,
        })
        return manifest

    @staticmethod
    def _shortlist(ordered, limit, *, exploration_fraction=.2, seed=42):
        selected, seen_families, seen_representations = [], set(), set()
        explore_slots = min(max(0, limit-2), int(np.ceil(limit * exploration_fraction)))
        priority_limit = max(1, limit-explore_slots)
        family_slots = min(priority_limit, max(2, int(priority_limit * .6)))
        for spec in ordered:
            if len(selected) >= family_slots:
                break
            if spec.family not in seen_families:
                selected.append(spec)
                seen_families.add(spec.family)
                seen_representations.add(spec.representation)
        for spec in ordered:
            if len(selected) >= priority_limit:
                break
            if spec not in selected and spec.representation not in seen_representations:
                selected.append(spec)
                seen_representations.add(spec.representation)
        for spec in ordered:
            if len(selected) >= priority_limit:
                break
            if spec not in selected:
                selected.append(spec)
        remaining = [s for s in ordered if s not in selected]
        if remaining and explore_slots:
            rng = np.random.default_rng(seed + 73)
            exploration = [remaining[i] for i in rng.permutation(len(remaining))[:explore_slots]]
            # Interleave exploratory trials early enough to be reached by a short
            # budget. No compatible family is permanently excluded by its rank.
            for i, spec in enumerate(exploration):
                selected.insert(min(len(selected), 2 + i*3), spec)
        return selected

    def _feasible(self, row):
        if self.task.max_latency_ms is not None and row.get("latency_ms_per_row", float("inf")) > self.task.max_latency_ms:
            return False
        if self.task.max_model_mb is not None and row.get("model_bytes", float("inf")) / 1024**2 > self.task.max_model_mb:
            return False
        return True

    def _choose(self, candidates, y, task):
        from .selection import candidate_preferences, annotate_selection
        if self.settings.selection_mode == "preferences":
            details = candidate_preferences(candidates, metric=task.metric,
                weights=self.settings.objective_weights, guardrail=self.settings.accuracy_guardrail)
            if not details["ranked_indices"]:
                raise RuntimeError("No candidate inside the accuracy guardrail has the requested resource measurements.")
            chosen = candidates[details["ranked_indices"][0]]
            details.update(mode="preferences", effective_mode="preferences",
                rule="Maximize the normalized user-weighted preference score among completed, resource-feasible candidates inside the declared accuracy guardrail.",
                weights_active=True, selection_policy_satisfied=True)
            self.selection_details_ = annotate_selection(candidates, details, chosen)
            return chosen, float(details["guardrail"]["absolute_loss_allowance"])
        best = min(candidates, key=lambda i: i["row"]["loss"])
        band = self.settings.selection_tolerance
        if task.metric in {"rmse", "mae", "log_loss"}:
            band *= max(0.0, best["row"]["score"])
        details = candidate_preferences(candidates, metric=task.metric,
            weights={"accuracy": 100.0, "latency": 0.0, "size": 0.0}, guardrail=self.settings.selection_tolerance)
        near = [item for item, row in zip(candidates, details["candidates"]) if row["within_accuracy_guardrail"]]
        chosen = min(near, key=lambda i: (0 if task.prefer_equation and i["row"].get("equation") else 1,
                                         i["row"].get("complexity", 100), i["row"].get("model_bytes", 10**12),
                                         i["row"]["loss"], i["row"]["pipeline_id"]))
        details.update(mode="accuracy", effective_mode="legacy_tolerance" if band else "accuracy",
            rule="Strictly minimize completed CV loss; break exact ties by simplicity." if not band else
                 "Within the explicitly requested legacy tolerance, prefer a simpler pipeline; no hidden one-observation allowance is added.",
            weights_requested=dict(self.settings.objective_weights), weights_active=False,
            selection_policy_satisfied=True)
        self.selection_details_ = annotate_selection(candidates, details, chosen)
        return chosen, float(band)

    def _try_ensemble(self, candidates, y, task, splits, worker, temp, deadline, emit, ledger_hook=None):
        from itertools import combinations
        members, seen = [], set()
        legacy = self.settings.search_policy == "legacy"
        for item in sorted(candidates, key=lambda i: i["row"]["loss"]):
            family = item["row"].get("family")
            key = family if legacy else (family, item["row"].get("representation"))
            if key in seen or family in {"baseline", "ensemble"}:
                continue
            if task.task == "classification" and item["result"].get("oof_proba") is None:
                continue
            members.append(item)
            seen.add(key)
            if len(members) >= min(3 if legacy else 4, self.settings.finalists):
                break
        if len(members) < 2:
            return None
        mask = members[0]["result"]["oof_mask"]
        if any(not np.array_equal(mask, i["result"]["oof_mask"]) for i in members[1:]):
            return None
        options = [np.full(len(members), 1 / len(members))]
        if not legacy:
            for first, second in combinations(range(len(members)), 2):
                for weight in (.25, .5, .75):
                    weights = np.zeros(len(members))
                    weights[first], weights[second] = weight, 1 - weight
                    options.append(weights)
        best = None
        for weights in options:
            probability = None
            if task.task == "classification":
                probability = np.average([i["result"]["oof_proba"] for i in members], axis=0, weights=weights)
                pred = np.full(len(y), np.nan)
                pred[mask] = np.argmax(probability[mask], axis=1)
            else:
                pred = np.average([i["result"]["oof"] for i in members], axis=0, weights=weights)
            scores = [score_predictions(y[b], pred[b], task.metric,
                proba=None if probability is None else probability[b], positive_index=self.positive_index_)
                for _, b in splits]
            score = float(np.mean(scores))
            criterion = (loss_from_score(score, task.metric), int(np.count_nonzero(weights)))
            if best is None or criterion < best[0]:
                best = (criterion, weights, pred, probability, scores, score)
        best_single_loss = min(i["row"]["loss"] for i in candidates)
        if self.settings.selection_mode == "preferences":
            from .selection import guardrail_definition
            best_single = min(candidates, key=lambda item: item["row"]["loss"])
            allowance = guardrail_definition(task.metric, best_single["row"]["score"], self.settings.accuracy_guardrail)["absolute_loss_allowance"]
            if best[0][0] > best_single_loss + allowance:
                return None
        elif best[0][0] >= best_single_loss and not self.settings.confirmation_ensemble:
            return None
        _, weights, pred, probability, scores, score = best
        chosen_members = [item for item, weight in zip(members, weights) if weight > 0]
        chosen_weights = [float(weight) for weight in weights if weight > 0]
        emit("ensemble", "Checking complementary models using aligned validation predictions.")
        request = {"op": "ensemble", "model_paths": [i["result"]["model_path"] for i in chosen_members],
                   "model_path": str(temp / "ensemble.joblib")}
        if not legacy:
            request["weights"] = chosen_weights
        identifier = "ensemble.equal_weight" if legacy else "ensemble.convex_oof"
        allowance = max(0.0,min(self.settings.trial_timeout_s, deadline - time.monotonic() - .1))
        ledger_token = ledger_hook('begin',members=chosen_members,weights=chosen_weights,scores=scores,timeout=allowance,identifier=identifier,weight_configurations_evaluated=len(options)) if ledger_hook else None
        result = worker.run(request, timeout_s=allowance)
        if ledger_hook:
            ledger_hook('finish',token=ledger_token,result={**result,'score':score,'loss':loss_from_score(score,task.metric)})
        row = dict(trial=len(self.leaderboard_), pipeline_id=identifier, id=identifier,
                   name="Complementary model ensemble", family="ensemble", representation="combined", backend="sklearn",
                   params={"members": [i["row"]["pipeline_id"] for i in chosen_members], "weights": chosen_weights,
                           "weight_configurations_evaluated": len(options)},
                   seed=self.settings.seed, stage="ensemble", resource=1.0, score=score,
                   loss=loss_from_score(score, task.metric), fold_scores=scores, fold_count=len(splits),
                   complexity=sum(i["row"]["complexity"] for i in chosen_members),
                   validation_score_kind="selection_cv", metric=task.metric,
                   **{k:v for k,v in result.items() if k != "model_path"})
        if self.settings.confirmation_ensemble:
            row['ensemble_member_recipes'] = [{'spec':item['spec'].to_dict(), 'params':dict(item['row']['params']),
                                               'seed':item['row']['seed']} for item in members]
            row['params'] = {'members':[item['row']['pipeline_id'] for item in members],
                             'member_trials':[item['row']['trial'] for item in members],
                             'weight_rule':'nested_inner_oof', 'weight_configurations_evaluated':len(options)}
            row['discovery_weights'] = list(map(float,weights))
        row["feasible"] = result["status"] == "complete" and self._feasible(row)
        self.leaderboard_.append(row)
        if result["status"] != "complete":
            return None
        result.update(oof=pred, oof_mask=mask, oof_proba=probability, oof_decision=None)
        return {"row": row, "spec": None, "result": result}

    def predict(self, X):
        if not hasattr(self, "model_"):
            raise RuntimeError("Train a model first.")
        return self.model_.predict(X)

    def predict_proba(self, X):
        if not hasattr(self, "model_"):
            raise RuntimeError("Train a model first.")
        return self.model_.predict_proba(X)

    def evaluate(self, X, y):
        from .artifacts import evaluate_model
        result = evaluate_model(self.model_, X, y, positive_index=self.positive_index_)
        self.report_["evaluation"] = result
        return result

    def save(self, path):
        from .artifacts import save_bundle
        if not hasattr(self, "model_"):
            raise RuntimeError("Train a model before saving it.")
        return save_bundle(self, path)
