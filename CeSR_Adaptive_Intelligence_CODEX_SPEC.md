# CeSR Adaptive Intelligence Engine
## Repository-aware implementation specification for Codex | v0.17–v0.22

**Starting repository:** `CeSR_v0_16` from `CeSR_v0_16_Model_Studio.zip`  
**Primary goal:** reliable discovery of high-performing scientific prediction pipelines, with experience that accumulates across searches.  
**Status:** proposed engineering and experimental specification, not an implemented or validated release.  
**Normative language:** MUST = required; SHOULD = recommended; MAY = optional. Numerical defaults are starting hypotheses to validate, not measured improvements.

## 0. Mission and instructions to Codex

Continue the existing CeSR repository. Do not build a new AutoML application, replace the existing GUI, or rename the project. The most important outcome is predictive generalization, not catalogue size, UI complexity, or a flattering benchmark report. Implement an experience-driven discovery system that learns what to try, how to configure it, how much compute to spend, and how to select among completed candidates.

The desired outcome is for CeSR to discover models within **5% relative degradation of the best credible comparable published reference**, and preferably equal or surpass that reference. This is a measurable research objective, not a guarantee for arbitrary data. Never claim that an unseen dataset has been solved optimally, or that a CV score establishes literature parity. When no comparable reference exists, report the best validated model found and the uncertainty/coverage of the search. Preserve the existing accuracy-first and explicit resource-preference modes.

Implement the milestones in §15 in order, starting with v0.17. Before changing code, inspect the listed source files, run the current tests and a reproducible baseline, and save results. Implement each milestone as working code, tests, documentation, and measured experiments, not as placeholders. Stop at a coherent, tested milestone if resources or optional dependencies prevent completion; report what remains and the exact commands needed. Do not fabricate results, silently relax validation rules, tune against sealed benchmark test sets, or overwrite historical results. Do not spend unlimited time on benchmarks: provide resumable, bounded commands. A release label does not imply its performance targets have been met.

### Core principles

1. **Learn from every eligible training attempt.** Record successes, low-fidelity observations, failures, timeouts and resource measurements; distinguish their evidential value. Raw datasets and test outcomes do not belong in the experience database.
2. **Learn within and across datasets separately.** Same-task continuation remembers exact recipes and observations; transfer across unrelated datasets learns a general search policy. Never treat repeated trials on one dataset as independent datasets.
3. **Keep the engine honest.** History changes search order and allocation, never substitutes for current-dataset validation. Preserve task/split constraints, resource bounds, fit-on-train-only preprocessing and verified exports.
4. **Make broad, cheap discovery possible.** Avoid full refit/export for every exploratory trial. Reserve capacity for strong slow-learning methods and independent finalist confirmation.
5. **Measure improvements scientifically.** Evaluate equal-budget frozen policies, distinguish search regret and selection regret, and keep development data distinct from locked evaluation data.
6. **Local-first, explicit controls.** Experience is private and workspace-local by default; no telemetry, uploads, online downloads or global sharing without explicit permission. Fixed-portfolio audits remain isolated from adaptive search.

## 1. Current repository: verified starting points

The following anchors were inspected in the supplied v0.16 source. Recheck them in the working branch before editing. New modules and APIs below are proposals, not existing symbols.

| Existing path | Current responsibility / relevant finding |
|---|---|
| `paretosignal/automl/engine.py` | `AutoML.fit`, nested `evaluate`, protected breadth waves, in-memory per-pipeline Optuna studies, run-local duplicate handling, `_shortlist`, `_choose`, `_try_ensemble`, final report and end-of-run `HistoryStore.record_run`. `TemporaryDirectory` holds transient fitted models. |
| `paretosignal/automl/routing.py` | `HistoryStore`, `_safe_profile`, `_validate_record`, `_distance`, `_history_evidence`, `rank_pipelines`. JSONL accepts training CV; query excludes same fingerprint/source IDs, keeps latest record per other fingerprint and matches task/input/metric/split. Top eight neighbors influence priorities. Best per-pipeline loss is stored without exact params. |
| `paretosignal/automl/data.py` | `dataset_fingerprint` hashes sorted row hashes, normalizes predictor names; invariant to row order and not sufficient for exact resume or semantic duplicate detection. `profile_data` computes training-only characteristics. |
| `paretosignal/automl/contracts.py` | Serializable `TaskSpec`, `SearchSettings`, `PipelineSpec`; `history_path=None`, `search_policy` coverage_first/legacy/fixed_portfolio, accuracy-first default and explicit preference guardrail. |
| `paretosignal/automl/scheduling.py` | `depth_policy`, `discovery_parameters`, `protected_portfolio`, `choose_tuning_candidate`, `coverage_report`. Preserve fixed recipes and protected anchors. |
| `paretosignal/automl/registry.py` | Catalogue, compatibility, dependency checks, parameter defaults and suggestions, pipeline construction. v0.16 docs list 525 templates; only compatible installed templates are candidates. |
| `paretosignal/automl/worker.py` | `_evaluate` computes CV, fold events, aligned OOF arrays, optional refit; `_save_model` measures latency/size and verifies round trip. Can already skip refit; extend instead of duplicating numerical worker. Current OOF layout assumes each row appears at most once. |
| `paretosignal/automl/resources.py` | `BoundedWorker`: subprocess isolation, deadlines, sampled process-tree memory and cleanup. Reuse for every expensive operation. |
| `paretosignal/automl/validation.py` | `make_splits` validates IID, group and time partitions, gap, class presence, and returns a split digest and membership. No silent fallback from group/time to IID. |
| `paretosignal/automl/metrics.py`, `selection.py` | Canonical score/loss direction and preference/guardrail rules. Do not conflate existing guardrail with relative literature regret. |
| `paretosignal/automl/ensembles.py` | `WeightedEnsemble`; current engine chooses weights using aligned OOF evidence, which is selection evidence rather than independent validation. |
| `paretosignal/automl/artifacts.py`, `audits.py` | Export, load, model bundle, independent evaluation, recomputation of selection/coverage integrity. Extend schemas compatibly. |
| `paretosignal/automl/audit_protocol.py` | Registered train → seal → evaluate protocol, source/environment hashes, receipts and independent holdout evaluation. `train_registered` must never open TEST. |
| `paretosignal/automl/cli.py`, `dashboard.py` | Existing `--history` JSONL path / legacy dashboard. Maintain compatibility. |
| `paretosignal/studio/intake.py` | `settings_from_options` constructs settings with `history_path=None`. Presets are Quick 120 s/16 shortlist/40 trials; Thorough 600 s/32/160; Extended 1,800 s/64/400. |
| `paretosignal/studio/server.py`, `job.py` | Workspace manager, immutable plan identity, source SHA check, subprocess training and bundle export. Server must resolve experience location, not accept arbitrary browser paths. |
| `static/app.js`, `index.html`, `style.css` | Actual Model Studio interface. Keep existing workflow. |
| `scripts/apply_update.py`, `scripts/package_v16_release.py` | Existing updater and packaging patterns. Protect workspaces and preserve models/history across upgrades. |
| `docs/SEARCH_AND_PRIORITIES_V16.md`, `README_CESR_V0_16.md`, `VALIDATION_CESR_V0_16.md` | Existing search policy and limitations; no established consistent literature parity. |
| `reports/v15_validation/`, `reports/v16_validation/` | Historical observations and receipts. Research diagnostics only; do not import published or test scores into experience. |

### Why changes are needed

The engine evaluates only a subset of its catalogue under finite budgets. Selection can be noisy, especially on small datasets, and exploring more configurations increases winner's-curse risk. Current studies and exact recipes are not persisted as reusable search experience. Historical routing is weak and disabled in Studio. Completing a full CV/refit/export for each main-search candidate spends compute that could be used on additional configurations. Existing results cannot isolate whether every failure came from missing methods, search coverage, resource limits, validation ranking, or incomparable references; instrument these causes rather than assuming one.

## 2. Target architecture

```mermaid
flowchart TD
  A[Reviewed training-only task] --> B[Identity + split contract + metafeatures]
  B --> C[Experience snapshot and compatibility filter]
  C --> D[Heuristic + empirical meta-router]
  D --> E[Budgeted multi-fidelity scheduler]
  E --> F[Bounded isolated worker]
  F --> G[Trial evidence ledger]
  G --> E
  G --> H[Confirmed finalists / leakage-safe ensemble]
  H --> I[Measured selection + verified bundle]
  G --> J[(Local experience database)]
  I --> J
  J --> K[Versioned offline meta-model builder]
  K --> C
  I --> L[Independent evaluator / benchmark receipts]
  L --> M[(Separate evaluation store; never router input)]
```

Suggested files (adapt names if existing abstractions suffice):

```text
paretosignal/automl/
  experience.py          # schema, typed writes, queries, snapshots, migration
  identity.py            # exact resume key, split identity, lineage
  meta_features.py       # bounded privacy-aware training profile
  meta_router.py         # history prior, learned rank/runtime/feasibility
  adaptive_scheduler.py  # deterministic promotions, budgets and diversity
  confirmation.py        # common finalist evidence, repeated/outer protocols
  benchmark_metrics.py   # research-only published regret and comparability
  experience_cli.py      # inspect, backup, import, export, delete, train-meta
scripts/
  seed_experience.py     # resumable public TRAIN-only data acquisition/fit
  evaluate_adaptive.py   # registered equal-budget ablations via audit_protocol
  train_meta_router.py   # optional offline model training / release snapshots
  package_v17_release.py # follow existing release/updater structure
```

Do not add all modules as empty shells in v0.17. Add only working pieces required by the current milestone. Retain `AutoML.fit`, `predict`, `evaluate`, `save`, `TaskSpec` and old settings/result deserialization. Preserve legacy and fixed-portfolio behavior as controls.

## 3. Experience configuration and identity

Add validated, backward-compatible settings; the following names/defaults are proposed. Existing callers with no new settings should continue to work. Treat Studio defaults separately from library defaults.

```python
# Proposed additions to SearchSettings
experience_mode: str = "off"  # off | read | read_write
experience_path: str | None = None  # trusted server/CLI/library configuration
resume_mode: str = "off"  # off | warm_start | exact
meta_routing: str = "heuristic"  # heuristic | neighbors | learned
# New adaptive search policy introduced only after v0.17:
# search_policy = "adaptive_multifidelity"
confirmation_mode: str = "standard"  # standard | repeated | nested_audit
confirmation_repeats: int = 2
```

Validate combinations: exact resume requires readable history plus a private compatible checkpoint; off mode does not read or write any experience; read mode never mutates the database or model snapshot; fixed_portfolio ignores warm starts and adaptive routing (reject conflicting settings rather than silently changing audit arms). Continue supporting old `history_path` explicitly, but reject ambiguous simultaneous sources unless a documented migration path exists. Do not silently set experience on for old scientific scripts.

Separate three identifiers:

- **Lineage ID:** dataset family/source/subject cohort/version, declared in public benchmark manifests. Helps block variants and near duplicates from cross-dataset transfer. Unknown lineage must be flagged; do not claim semantic duplicates are all detected.
- **Content fingerprint:** existing row-order-independent fingerprint, for duplicate detection and preventing same dataset from masquerading as independent meta-training tasks. Version its algorithm. Treat hash as potentially sensitive metadata, not anonymization.
- **Exact task/evaluation signature:** canonical SHA-256 over ordered predictor/label content digest, schema/dtypes/feature order, target and label mapping, positive index, groups/times/order, task/input kind/sampling rate, resolved metric, split/gap, exact fold membership digest and validation code version. Include dataset pre-processing provenance. For strict cache reuse also require recipe and environment compatibility (below). No raw metadata arrays in global ledger; store digests only. Hash canonical typed bytes/JSON with explicit null handling; avoid `repr` or string concatenation ambiguities. Do not rely on filenames or existing order-independent fingerprint for exact reuse.

**Configuration identity** = canonical pipeline ID + exact effective parameters (after defaults and resource adaptation) + representation/preprocessing version + pipeline implementation hash + relevant backend versions + fit seed + fidelity specification + evaluation signature. Different resource levels are different observations; a 25-epoch network is not a 300-epoch network. JSON keys sorted, finite primitives only, preserve distinctions between bool/int/float where semantically relevant. Test canonicalization and hash collision handling. Record original suggested params and effective params separately. If a user changes only the wall budget, compatible old evidence may be reused, but all newly spent compute must be accounted for.

## 4. Persistent experience database (v0.17 priority)

Use Python standard-library SQLite, stored under a private workspace directory such as `workspace/experience/experience.sqlite3`. Keep run artifacts in run/checkpoint directories, not in SQL blobs. Do not use a user-controlled path from HTTP input. Protect paths against traversal and symlinks where practical. Local filesystem only for concurrent WAL mode; document network-drive limitations. Use parameterized SQL, `PRAGMA foreign_keys=ON`, bounded busy timeout and WAL when supported. Schema version via `PRAGMA user_version`; transactional migrations, backup before migration, reject unsupported future schemas. Single writer per run, concurrent workspaces/runs safe. No mandatory heavy dependency.

### 4.1 Logical schema (DDL contract)

Implement equivalent SQL with indexes and constraints. IDs are opaque text or UUID; use unique keys, foreign keys and explicit evidence provenance. Store timestamps in UTC. `*_json` fields must be validated against typed allowlists. Do not persist arbitrary worker stdout, exception strings, target names or user-provided descriptions; sanitize errors into codes/classes and local-only diagnostic logs.

```sql
CREATE TABLE datasets (
    dataset_id TEXT PRIMARY KEY,
    content_fingerprint TEXT NOT NULL,
    fingerprint_version INTEGER NOT NULL,
    lineage_id TEXT,
    input_kind TEXT NOT NULL,
    task TEXT NOT NULL,
    profile_version INTEGER NOT NULL,
    meta_features_json TEXT NOT NULL,
    provenance TEXT NOT NULL,  -- local / public_dev / imported_legacy
    created_at TEXT NOT NULL
);
CREATE TABLE runs (
    run_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL REFERENCES datasets(dataset_id),
    parent_run_id TEXT REFERENCES runs(run_id),
    evaluation_signature TEXT NOT NULL,
    split_sha256 TEXT NOT NULL,
    metric TEXT NOT NULL,
    split_strategy TEXT NOT NULL,
    task_contract_digest TEXT NOT NULL,
    environment_digest TEXT NOT NULL,
    software_version TEXT NOT NULL,
    registry_digest TEXT NOT NULL,
    settings_json TEXT NOT NULL, -- allowlisted settings, no paths/secrets
    snapshot_id TEXT,
    seed INTEGER NOT NULL,
    budget_s REAL NOT NULL CHECK(budget_s > 0),
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    elapsed_s REAL,
    stop_reason TEXT
);
CREATE TABLE configurations (
    config_id TEXT PRIMARY KEY,
    pipeline_id TEXT NOT NULL,
    family TEXT NOT NULL,
    representation TEXT NOT NULL,
    backend TEXT NOT NULL,
    recipe_version TEXT NOT NULL,
    params_json TEXT NOT NULL,
    backend_versions_json TEXT NOT NULL
);
CREATE TABLE trials (
    trial_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    config_id TEXT NOT NULL REFERENCES configurations(config_id),
    attempt_no INTEGER NOT NULL,
    seed INTEGER NOT NULL,
    fidelity_json TEXT NOT NULL,
    evaluation_key TEXT NOT NULL,
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    evidence_kind TEXT NOT NULL,
    n_folds_expected INTEGER NOT NULL,
    n_folds_completed INTEGER NOT NULL DEFAULT 0,
    score REAL,
    loss REAL,
    allocated_timeout_s REAL,
    elapsed_s REAL,
    fit_s REAL,
    refit_s REAL,
    peak_rss_mb REAL,
    model_bytes INTEGER,
    latency_ms REAL,
    export_verified INTEGER NOT NULL DEFAULT 0,
    failure_code TEXT,
    reused_from_trial_id TEXT REFERENCES trials(trial_id),
    started_at TEXT NOT NULL,
    finished_at TEXT,
    UNIQUE(run_id, attempt_no)
);
CREATE TABLE fold_observations (
    trial_id TEXT NOT NULL REFERENCES trials(trial_id),
    repeat_index INTEGER NOT NULL,
    fold_index INTEGER NOT NULL,
    fold_digest TEXT NOT NULL,
    fidelity_digest TEXT NOT NULL,
    score REAL NOT NULL,
    fit_s REAL,
    PRIMARY KEY(trial_id, repeat_index, fold_index)
);
CREATE TABLE decisions (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    event_index INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    reason_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY(run_id, event_index)
);
CREATE TABLE incumbents (
    evaluation_signature TEXT NOT NULL,
    policy_signature TEXT NOT NULL,
    trial_id TEXT NOT NULL REFERENCES trials(trial_id),
    checkpoint_digest TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY(evaluation_signature, policy_signature)
);
CREATE TABLE meta_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    training_cutoff TEXT NOT NULL,
    data_manifest_digest TEXT NOT NULL,
    model_digest TEXT NOT NULL,
    feature_schema_version INTEGER NOT NULL,
    policy_version TEXT NOT NULL,
    validation_summary_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX trial_cache_idx ON trials(evaluation_key, status);
CREATE INDEX trial_run_idx ON trials(run_id, status);
CREATE INDEX dataset_fingerprint_idx ON datasets(content_fingerprint);
CREATE INDEX dataset_lineage_idx ON datasets(lineage_id);
CREATE INDEX run_task_idx ON runs(dataset_id, metric, split_strategy);
```

Add DB constraints/enums or typed Python validators for finite metrics, nonnegative costs, stage/status/evidence consistency, and valid JSON. Never store NaN/Inf; missing metrics are null, not zeros. Add schema support for ensemble member configuration/weight identities, optional checkpoint receipts, and snapshot training membership when needed. Keep a strict distinction between configuration recipe and observed evaluation. `config_id` need not encode fidelity or seed if `evaluation_key` does.

### 4.2 Evidence states and durability

States: `running`, `complete`, `pruned`, `timeout`, `memory_limit`, `failed`, `unavailable`, `incompatible`, `cancelled`, `interrupted`, `reused`. Normalize worker statuses without losing original category. `unavailable/incompatible` are not bad predictive scores. A timeout is a right-censored runtime observation; a memory kill is a resource observation. Failed validation/export is not a zero score. `complete` alone does not establish eligibility.

Evidence kinds: `not_evaluated`, `screening_cv`, `full_training_cv`, `confirmation_cv`, `resource_only`, `legacy_training_cv`. No `test`, `published`, `holdout_evaluation` or arbitrary evidence strings accepted. Low fidelity cannot be presented as full CV. If full CV succeeded but export failed, record completed folds and CV evidence separately from delivery failure; do not promote as an exportable winner. Record ensemble validation provenance explicitly.

Write trial-start row before launching worker; upsert fold events as they arrive, then close trial atomically. Incremental commit per completed fold/trial so process death loses at most the active event. Close stale runs only after verifying ownership/lease or explicit recovery; never mark a live other writer interrupted. Replay idempotently by `(run_id, attempt_no)`/fold keys. Database write errors should surface a warning and disable experience for that run (or fail fast for strict audit mode); do not falsely report persisted observations. Record reuse as a reference, not as a new independent fit. No multi-run mutable reads during a registered experiment: materialize and digest a read-only snapshot at run start.

### 4.3 Required API

Proposed typed interface (adapt concrete types to repository conventions):

```python
class ExperienceStore:
    def open(self, *, read_only=False): ...
    def snapshot(self, exclusions, cutoff=None): ...
    def begin_run(self, context): ...
    def begin_trial(self, run_id, recipe, fidelity): ...
    def record_fold(self, trial_id, observation): ...
    def finish_trial(self, trial_id, outcome): ...
    def finish_run(self, run_id, outcome): ...
    def query_transfer(self, profile, task_contract, exclusions): ...
    def query_resume(self, evaluation_signature, environment): ...
    def record_decision(self, run_id, decision): ...
    def update_incumbent(self, candidate, policy_signature): ...
```

Use allowlisted constructors that cannot accept a generic evaluation report or leaderboard containing external scores. Call only from training engine paths. `AutoML.evaluate`, `ModelBundle.evaluate`, `audit_protocol.evaluate_registered` and Studio evaluation endpoints must never write to or influence experience. Add tests that evaluate a bundle, check DB digest/logical content and verify zero new training records. Legacy JSONL migration must validate existing `training_cv` schema, dedupe by source hash, label records as `legacy_training_cv`, never infer missing hyperparameters or exact fold identity, and allow transfer priors only, not exact resume. Keep original JSONL unchanged. Add backup, integrity check, statistics and purge operations; deletion must invalidate derived snapshots and recommendations. Do not deserialize foreign pickle/Joblib history or meta-models.

## 5. Local continuation and incumbent preservation (v0.17)

A second run on identical data should exploit prior work rather than restart blindly.

### Modes

- **Fresh**: no same-task evidence/recipe reuse. Can use a frozen cross-dataset prior when explicitly enabled.
- **Warm start**: take compatible previous exact recipes (not their scores), validate them on current data/folds; use successful params to seed Optuna, then explore. A changed split, seed, package or schema triggers this mode or fresh search, not silent cache reuse.
- **Exact resume**: require matching evaluation/config identity, valid private checkpoint and current availability. Restore completed observations and search state; validate artifact hash and dependency compatibility before loading only locally produced trusted artifacts. Missing artifacts => re-evaluate/refit within budget. No raw data stored in the shared ledger; private checkpoint may store fold predictions and models, opt-in and scoped to this workspace/task. Re-uploaded original TRAIN required if data was removed. Never load user-uploaded arbitrary joblib files.

Use stable per-configuration seeds derived from a recorded run/fit seed policy. Do not accidentally change the incumbent seed when resuming. Store Optuna per-pipeline completed trials and distribution schema; reconstruct using public `add_trial`/`enqueue_trial` APIs or isolated SQLite studies. Keep one study per pipeline, metric/eval contract and compatible search-space version. Never replay low-fidelity results into full-fidelity objectives; store separate studies/rungs as needed. If exact sampler RNG state is not persisted, label continuation statistical, not bitwise identical. Never use private Optuna internals or unsafe pickles for RNG state. Skip known complete exact configurations before launch; retry censored/failed ones only when meaningful resources or dependencies changed, or deliberate retry policy permits.

### Incumbent rules

At start, nominate best previous compatible full-confirmation eligible recipe. Reserve time to confirm/refit it if necessary. At end, compare with new challengers on the same evidence protocol, metric, resource constraints, and policy. Under unchanged exact context, preserve the incumbent if challengers are worse or unconfirmed; do not replace it simply because a new run ended. If artifact/constraints/hardware changed, disclose why strict preservation is impossible. No guarantee of monotonic external test accuracy. Do not compare prior one-fold scores to new full CV or confirmation scores. The preference-policy signature includes selection mode, guardrail, weights, latency/size limits and relevant hardware for costs. Different preferences may legitimately select a different winner. Keep best accuracy and selected preference candidates separately.

Reports: previous incumbent recipe and score provenance; re-evaluated/reused counts; newly evaluated configs; old/new comparable score; newly spent and cumulative wall time; checkpoint status and exactness; why incumbent retained/replaced. Allow cancellation while preserving completed evidence. On insufficient budget for any eligible candidate, give a truthful failure or verified prior compatible incumbent, not a nominal winner.

## 6. Dataset profiling and cross-dataset meta-learning (v0.17–v0.20)

### 6.1 Meta-features

Extend `profile_data` through an explicit allowlisted versioned projection. Use only TRAIN available to the search. For nested assessment compute all adaptive profiles and compatibility decisions on outer-train, not outer-validation. Keep bounded compute; deterministic sampling, missing-value masks and feature availability flags. Do not store raw rows, filenames, columns/label names, subject IDs or hashes of individual rows. Proposed feature groups:

| Group | Examples |
|---|---|
| Shape/schema | log rows, log feature count, ratio, numeric/categorical fractions, categorical cardinality summaries, sparsity, missingness, duplicate fraction, constant feature fraction |
| Classification | log classes, minority fraction, label entropy, imbalance ratio; use encoded labels only |
| Regression | robust target scale/skew/kurtosis, outlier fraction, normalized baseline errors; redact sensitive scale features if privacy policy requires |
| Structure | robust correlations, approximate effective rank/PCA variance ratios, feature redundancy, train-only landmark scores from small fold fits |
| Signals | sequence length, sampling rate availability, lag correlations, spectral concentration/entropy, amplitude variability, periodicity, slope/roughness, missingness |
| Validation | IID/group/time, independent group count and size summary, effective folds, gap, chronological spacing/shift summaries |
| Budget | log time budget, threads, RAM cap, available backends, machine capability class; no device serial identifiers |

Meta-feature extraction itself consumes budget. Use cheap static features first; optional landmarking must be bounded, performed inside valid train folds, and reported as training compute. Feature schema mismatch must degrade to compatible subset or heuristic, not make unvalidated inference.

### 6.2 Initial case-based router (v0.17)

Extend existing nearest-neighbor approach before training any new model. Filter by compatible task, input, resolved metric and split; exclude same content/lineage from transfer, and all protected evaluation lineage IDs. Fit robust median/IQR scaling on source snapshot only (zero-scale safe), log-transform count features, use missingness penalties and require minimum shared dimensions. Cap weight from any one lineage. Aggregate observations across runs without making repeated attempts independent votes. Estimate ranking from comparable full-CV observations at similar fidelity and protocol; normalize within dataset/portfolio (e.g. rank percentile or improvement over common baseline). Do not compare raw RMSE across scales or treat untried methods as losers. Record number of distinct source lineages and confidence; shrink weak priors toward existing heuristic. Retain at least 20% protected exploration in remaining non-anchor proposal slots, configurable and audited. If no useful neighbors, exactly fall back to v0.16 routing (apart from explicit new scheduling choices). Use prior data to enqueue compatible top configurations, sanitize parameters against current registry ranges/types, and retain default recipes and user explicit overrides.

### 6.3 Learned controller (v0.20)

Train offline, not a new neural network every search. Use sklearn-compatible models already available before considering additional optional ML dependencies. Use candidate-conditioned feature vector: dataset features + family/representation/backend + effective recipe parameters (with masks and typed encoding) + fidelity + resource context. Start with regularized linear/ranking baselines and tree ensembles; benchmark rather than assume a neural meta-model is better.

Predict: (a) expected normalized utility or pairwise win probability, (b) predictive uncertainty, (c) runtime distribution including timeout censoring, (d) probability of completion within requested limits. Train predictive quality only on eligible comparable full training CV (or separate fidelity-specific models); never impute failed performance as zero. Learn from censored runs in the cost model (e.g. survival model or conservative lower-bound approach; document limitations). Calibrate uncertainty/completion on held-out source lineages; ensemble dispersion is not automatically calibrated. Weight lineages, record missing-not-at-random search coverage, and mitigate feedback bias through randomized exploration/controlled portfolio data. Pairwise comparisons require same dataset/protocol/fidelity, not unrelated absolute scores. One possible scheduling utility is

```text
priority = P(finish within remaining trial cap) * (expected improvement + beta * uncertainty)
           / max(predicted_cost_seconds, cost_floor) ** alpha
```

Use normalized improvement over a comparable baseline/current candidate, not reference-test results. Exploration, diversity and slow-family reserves override greediness. `alpha`/`beta` are tuning parameters selected only on development lineages. Never rank out-of-distribution tasks with false precision: detect low support/novel feature patterns, fall back to heuristic/neighbor blend. Default minimum training support suggestion: 50 distinct development lineages before activating learned router, with adequate coverage in the relevant modality; use actual held-out improvement and calibration as release criterion, not just count.

Validate by leave-one-lineage-out/grouped folds, temporal snapshot tests and sequential prequential evaluation on independent development tasks. Fit all scaling, imputation, recipe encodings and calibration inside meta-training folds. Compare to uniform, heuristic and neighbor policies using top-k inclusion, pairwise ranking, regret and equal-compute actual search outcomes. Promote a new snapshot only if predefined gates beat or do not materially degrade the previous policy. Snapshot includes source lineage manifest/cutoff, schema, code and package versions, checksums, evaluation and activation receipt. Keep previous snapshots for rollback. Use locally generated trusted models only; distribution format must avoid executing arbitrary imported model objects. Snapshot is immutable per search; every subsequent eligible run may contribute evidence for a future update, not a mid-run change of the policy.

## 7. Adaptive multi-fidelity search (v0.18)

Keep `coverage_first`, `legacy` and `fixed_portfolio` available unchanged for ablations; implement a distinct `adaptive_multifidelity` policy. First instrument v0.16 wall-time by startup, profile, routing, CV, refit/export, worker restart, bookkeeping and final save. Compare against actual bottlenecks before changing caps.

### 7.1 Budget manager

Use `time.monotonic` absolute deadline across profile, router, worker startup, screen, tuning, promotion, confirmation, refit, ensemble and checkpoint/report overhead. If existing API defines search-only allowance, preserve it for old modes; adaptive mode reports both search-only and end-to-end elapsed plus bounded finalization overhead. Registered comparisons MUST use matched end-to-end budgets or consistently declared allowances and controlled CPU resources; report overruns. Keep one shared time pool (not one full budget per backend). Never exceed memory/thread constraints; use `BoundedWorker` including descendants, cleanup on timeout/cancel and stage-level deadlines. Record estimated vs actual cost and censored observations. Reserve enough time for a baseline and at least one verified finalist; if impossible, report inadequate budget. Count physical fits, folds, actual trials, proposals, reuse and failures separately; bound both proposals and fits to prevent duplicate loops.

Suggested starting budget fractions (tune on development tasks): baseline/protected anchors 20%, broad screening 20%, promotion/tuning 30%, confirmation/refit/ensemble 25%, overhead 5%. These are soft envelopes, with hard finalization reserve and shared deadline. Quick may use fewer tiers if data/compute make screening or confirmation uneconomical. Deep mode should increase breadth and promote slow-learning methods, not merely tune the first family for longer. Preserve Studio caps unless a reviewed plan explicitly changes them; expose exact limits and chosen policy.

### 7.2 Fidelity contract

Represent fidelity explicitly: fold IDs, train sample rule/fraction, estimator resource parameter/epochs/trees/kernels, repeat seed, fit seed, and full-recipe target. Do not set `resource=1` and call a depth-adjusted 25-epoch discovery recipe a reproduced publication. A model can be a full-CV candidate of its exact recipe, but not evidence for a different larger recipe. The scheduler must know which backend supports meaningful fidelity and which should run a full small recipe instead. Precompute valid common splits. Use same fold subset within a comparable rung. IID subsampling stratified when appropriate; group subsampling whole groups; chronological subsampling preserves time order, gap and deployment semantics. If class presence or boundary cannot be retained, skip that rung. All preprocessing and any augmentation fit only on the current train slice. Never sample from validation/test into training.

Illustrative rung schedule (not guaranteed for every budget):

| Rung | Typical resources | Evidence / eligibility |
|---|---|---|
| 0 | One common fold, bounded resource (e.g. 25–35%) where valid | Probe only, no refit/export |
| 1 | 2 common folds or increased estimator budget (e.g. 60%) | Screening only |
| 2 | All prescribed folds, exact full candidate recipe | Full search CV, no export yet |
| 3 | Frozen finalist common confirmation split(s), exact recipe | Final selection evidence |
| 4 | Full TRAIN refit, serialization, prediction verification, latency/size | Deliverable if confirmation and constraints pass |

Use successive halving/ASHA-inspired promotion with eta around 3, adapted to time and fidelity comparability. Use synchronous deterministic waves first; asynchronous support only if needed and reproducibility documented. Compare only like-fidelity observations; rank within comparable cohorts, use uncertainty and diversity to avoid eliminating slow starters. Allocate dedicated protected full-CV opportunities to strong compatible domain anchors. Retain at least one exploration challenger from underrepresented families when feasible. If a slow family times out, grant larger trial cap only within user total limits and document unavailable coverage; no hidden budget increase. Partial evidence never wins.

### 7.3 Search loop pseudocode

```python
context = resolve_training_contract_and_splits(...)
prior = freeze_experience_snapshot(context, exclusions)
portfolio = compatible_registry(context)
queue = protected_anchors + resume_recipes + meta_warm_starts + exploration
incumbent = restore_or_revalidate_previous_incumbent(context)
reserve_finalization_budget()
while budget.can_launch_search_trial():
    proposal = choose_next(queue, rung_evidence, prior, cost_model, diversity)
    if exact_cache_hit(proposal, context):
        register_reuse(proposal)
        continue
    record_start(proposal)
    result = bounded_worker.run(proposal, timeout=budget.cap(proposal))
    record_folds_and_outcome(result)
    update_local_search_state(result)
    enqueue_promotions_and_tuning(result)
    if proposal_limit_reached_or_no_progress():
        break
finalists = freeze_candidate_set_from_full_cv_and_incumbent()
confirmed = confirm_on_common_protocol(finalists, remaining_budget)
final_models = refit_export_verify_and_measure(confirmed, remaining_budget)
selected = apply_explicit_selection_policy(final_models)
commit_incumbent_and_report(selected)
```

Local search state may adapt using current training CV; frozen global meta-model cannot learn from a registered evaluation while the study runs. Use the existing `build_pipeline`, worker and Optuna machinery. Extend worker to skip refit for full CV, return separate evidence flags, and support `refit_only` for selected recipes. Preserve export requirements before eligibility, including hard latency/bytes. `max_trials` compatibility semantics must be documented if stages count differently. Reserve top alternatives for export failures, so next eligible model can be selected honestly. Reuse feature caches only when fit scope, fold and representation digest match. No global preprocessing across held-out folds.

## 8. Robust model selection and uncertainty (v0.19)

More search is not sufficient: the candidate with highest noisy CV can be inferior to another candidate. Keep selection evidence and independent generalization assessment distinct. Existing strict accuracy selection means best eligible CV score; preserve that meaning under old policy. New policy selects by a declared common confirmation metric. Do not silently replace accuracy with a lower-confidence bound or resource utility. Uncertainty can guide promotions and tie policy, but any risk-adjusted selection must be explicitly reviewed and audited.

### 8.1 Confirmation of finalists

Freeze finalist set before opening confirmation predictions; include top full-CV recipes, diverse near-leaders, baseline when appropriate, and incumbent. Initial proposed cap 3/5/8 for Quick/Thorough/Extended, configurable. Include any ensemble recipe as a contender. Use identical confirmation folds and seeds across finalists. For IID repeated CV use common stratified or regression splits with deterministic distinct seeds. For groups, use group-disjoint repeats only when enough independent groups exist; for time use predeclared rolling-origin blocks with appropriate gaps, never shuffled repetitions. If valid repeats impossible, report reduced evidence. Never compare candidates with different confirmation splits or missing folds as if complete. Use mean metric under predeclared aggregation; optionally report worst group/time-block, dispersion and paired differences. A repeated-fold score is not an independent test estimate: confirmation reuses TRAIN and can remain optimistic even if splits differ from search.

Existing worker returns one OOF vector with assignments by row; repeated folds overwrite values if passed unchanged. Extend result contract to per-repeat/per-fold records `(repeat, fold, valid_indices, pred, proba, decision, class_order, fit_seed)` or a sparse indexed representation. For chronological folds preserve never-validated rows as masked. No implicit fill with zero. For stacking/ensemble assessment, predictions must be produced by models not trained on the scored rows. Compare on common masks and report coverage. Enforce class alignment for probability metrics, positive-label mapping, and decision-score requirements.

Report paired differences, fold counts, stability/rank agreement and uncertainty limitations. Do not treat folds or repeated CV as independent samples in naive confidence intervals. For sufficiently independent units use a justified group/block bootstrap or corrected resampling estimate; for tiny sample/group count report descriptive variation only. Estimate independent generalization by locked external holdout or nested CV in audit mode. Nested audit: each outer fold reruns the *entire* pipeline including profiling, prior query (excluding all outer task lineage), model search, preprocessing, tuning and ensemble weight fitting inside outer train; outer validation predicts exactly once after final selection. Aggregate outer predictions using predeclared metric and unit. Record total per-outer-fold budget and outer results only in evaluation store. Do not use outer outcomes to train the evaluated policy or choose the final configuration in that same evaluation. Final deployment fit uses the full supplied TRAIN after the audit under its reviewed search plan.

### 8.2 Selection rules and reporting

- Accuracy-first: minimize canonical confirmation loss among completed, export-verified, resource-feasible finalists. Use existing deterministic exact-tie breakers, adapted and disclosed. Preserve strongest search-CV candidate if confirmation is not enabled. If confirmation fails or is unaffordable, use an explicit fallback policy chosen before seeing outcomes (e.g. full common search CV), label incomplete confirmation and avoid mixing score types. Never hide fallback.
- Preference mode: recalculate existing `candidate_preferences` over eligible candidates sharing the final evidence protocol; respect current accuracy guardrail semantics (absolute bounded-metric/R² degradation; relative error increase), hard latency/model-size constraints, and normalized weights. Separate best accuracy from selected preference model.
- Symbolic preference: preserve equation-specific pathway and existing interpretable expression output; do not equate high predictive fit with exact equation recovery. Scientific use may need independent functional/OOD validation beyond generic prediction accuracy.

Report discovery score, confirmation score, number of eligible competitors, score type, paired score uncertainty, coverage, residual failure modes, objective utility and evidence provenance. Add a deterministic audit recomputation for new selection policy. A single number labeled “confidence” is not a calibrated probability of optimality; use descriptive uncertainty until calibration has been measured on independent tasks.

## 9. Ensemble improvements (v0.19)

Keep the existing `WeightedEnsemble` and export format where possible. Extend candidate pool to include diverse accurate and complementary models (different family, representation, residual/error correlation), not merely top CV scores. Use OOF predictions aligned by exact sample/fold and class order. Regression: convex nonnegative weights summing to one; classification: normalized probability blending for probability metrics, with explicit behavior for models without probabilities. Optimize requested metric on valid OOF evidence; regularize toward equal weights and cap member count (initial 3–5). Compare simple average, convex blend and optional stacking only under a shared confirmation protocol. Never treat optimized score on the OOF rows used to choose weights as independent evidence.

**Leakage-safe confirmation:** for each confirmation/outer fold, refit member models and generate inner OOF predictions using only that fold's training subset; fit the blender/meta-estimator there; fit member pipelines on entire fold train, predict validation, then score ensemble. Freeze selection of recipes before confirmation and never tune weights on the confirmation validation labels used to report score. When deployment refits chosen ensemble, derive weights using training-only inner OOF and refit members on all TRAIN. Exact stacking requires enough data and suitable group/time splits. If nested member predictions are unaffordable, keep simpler equal weights or existing OOF-weighted ensemble labeled selection-only; do not mislabel confirmation. If ensemble cannot be verified, fall back to strongest eligible single model. Measure complete ensemble latency/bytes and satisfy same constraints. Record exact member configuration IDs, seed, weight recipe and provenance rather than family IDs alone. Bundle must support `predict`, `predict_proba` where available, round-trip equivalence and legacy bundle loading.

## 10. Model library and compositional discovery (v0.21)

Expand only where benchmark diagnosis shows meaningful coverage or representation gaps. No arbitrary `eval`, generated executable code, web-scraped model code, or automatic untrusted plugin installation. All candidates constructed through registry and explicit typed search spaces. Preserve optional dependency availability checks; distinguish published method from a simplified approximation.

Potential specialist candidates to investigate (not a claim that they are absent or required):

| Modality | Candidate directions |
|---|---|
| Mixed tabular classification/regression | Regularized linear/kernel models, CatBoost/LightGBM/XGBoost where available, strong small-data tabular priors where licensing/hardware allow, feature interaction and monotonic constraints when specified |
| Time-series classification | Existing ROCKET/Hydra/InceptionTime/residual/interval/feature-based families; investigate HIVE-COTE 2.0 or other strong comparators after verifying availability and computational feasibility |
| Time-series regression | FreshPRINCE, ROCKET/Hydra regression adapters, interval/spectral/wavelet representations, calibrated nonlinear regression |
| Scientific symbolic regression | Sparse equation discovery, PySR and constrained symbolic search, dimensional/physical constraints when explicitly supplied, OOD functional recovery |
| Biomedical grouped data | Subject-aware validation, robust scaling, artifact-aware features, calibration and clinically relevant metric selection; no clinical claims from generic accuracy |

Do not claim support for arbitrary multichannel, forecasting, free text, segmentation, detection, survival analysis or native multimodal input until data contracts, models and evaluation exist. Existing `.ts` and image baseline limitations remain explicit.

Implement a typed directed acyclic pipeline grammar or constrained composition registry only after search/selection/memory gains are validated. Nodes: preprocessing → representation → feature selection/reduction → predictor → optional calibrator/ensemble. Define input/output kinds, fit scope, sparse/dense constraints, probability support, dimensional limits, parameter schema, cost, dependencies and version. Use validated mutations (replace compatible representation, tune typed params, add/remove permitted transform, merge complementary pipelines), deterministic seeds and configuration hashes. Cap graph depth/branching/feature expansion; compile to existing sklearn-style pipeline where possible. Prevent target leakage by placing supervised transformations within fold-specific pipeline fit; calibration must use inner train only. Cache expensive features only for identical train partitions and transform contracts. Reject incompatible candidates before allocating worker compute and record reason. Compare dynamic composition to fixed registry under same budget and catalogue availability. Add more advanced neural architecture or evolutionary search only when evidence warrants it.

## 11. Reference performance and failure diagnosis

### 11.1 Published Reference Regret (PRR)

Implement research-only metrics in `benchmark_metrics.py` (or an appropriate existing audit module), not in production router inputs. Let S be selected independent score, S* credible comparable published/reference score. For positive higher-is-better bounded metrics (accuracy, F1, AUC, etc.),

`PRR = (S* - S) / S*`.

For positive lower-is-better error (RMSE, MAE, log loss),

`PRR = (S - S*) / S*`.

Values <=0 match/exceed; values in (0, 0.05] meet threshold; >0.05 miss. Example: 97.38% reference accuracy requires at least 92.511% accuracy, not 92.38%; 87.41% is about 10.24% relative regret. Reference RMSE 10 requires RMSE <=10.5. R² can be negative or zero: report absolute R² difference, separately preregister a 0.05 absolute tolerance if desired; do not mix it with relative PRR rates. Zero reference error: exact zero ties; positive error misses under exact rule, report absolute error gap (relative undefined). Zero reference bounded score: relative undefined, separately report absolute difference. Missing/nonfinite scores: unavailable, never impute. Use canonical metric semantics, double precision and explicit numeric boundary test; distinguish percentage points from relative percentages. Also report absolute score gap, error-rate gap for classification and reference uncertainty where available. Reference regret is not proof of optimality or statistical equivalence.

### 11.2 Reference manifest and comparability

Each reference entry must include dataset identity/version, task, canonical metric and direction, metric aggregation/positive label, split protocol and official train/test provenance, sample counts, target preprocessing/units, method/recipe, publication citation/URL/DOI and reference score provenance, comparator availability, and comparability status with explanation. Categories: `verified_comparable`, `partially_comparable`, `incomparable`, `unknown`, `unavailable`. Report verified comparable separately; do not quietly discard hard tasks to improve rate. Source reference may be a stronger verified reproduction, published result or a declared independent fixed comparator. Never select the reference post hoc because CeSR happened to beat it. Freeze reference list and comparable rules before evaluation. Do not use literature score as optimizer target, stop condition or metafeature in a blind experiment. Literature parity can be reported only after locked model selection and matching metrics/splits; reference provenance and reproduction limits must be explicit. Where original publication did not use matched compute, report both literature parity and equal-budget comparator separately.

### 11.3 Diagnostic metrics

Use `L` = canonical lower-is-better loss. For an optional research-only sealed candidate audit, define:

- **Selection regret:** `L(selected) - min L(completed eligible candidates)` on the locked external test. Only candidates that were frozen before test opening count. Report absolute units and appropriate normalization separately. This is a retrospective oracle, not an available deployment selector.
- **Search/portfolio gap:** best discovered eligible test loss minus the best comparable fixed/reference test loss. Can be negative if CeSR found a better recipe. Neither term is the global optimum.
- **Total reference gap:** selected loss minus comparable reference loss. When all three quantities are defined on the identical test set and metric, total gap decomposes into selection + search/portfolio gap. If references use different aggregation, do not decompose.
- **Coverage:** compatible installed families/templates, attempted, screened, full CV, confirmed, verified, protected anchors completed, unique configurations and not-tried reasons. Track accuracy by budget and family.
- **Cost and reliability:** time to first eligible incumbent, time to best validation candidate, actual end-to-end wall time, fit count, peak RSS, timeout rate, missing dependencies, export failure, fallback and interruption.
- **Transfer effectiveness:** warm-start hit rate, first-k model regret, score/cost differences relative to cold control, number of unique source lineages, confidence calibration and negative-transfer rate.

Retrospective test outcomes may appear in segregated research reports only. Do not use them as labels for the router, to choose candidates for the same sealed benchmark, or to declare subsequent retests on that dataset blind. Mark datasets used for diagnosis/development as such.

## 12. Experience seeding and scientific benchmarking (v0.17 baseline; v0.20–v0.22 scale)

### 12.1 Bootstrap experience corpus

Start with bundled development datasets/known synthetic benchmarks and separately curated public training partitions. Do not ingest archived v0.15 test metrics as training experience. Existing `reports/` provides diagnostic history only. For larger seed corpus consider OpenML (tabular), UCR/UEA (supported signal formats), Monash time-series regression, PhysioNet (subject-aware/licensed subsets), SRBench/Feynman (symbolic) and public learning-curve corpora such as LCBench. These are proposed sources, not verified downloads or licenses. Verify terms, dataset IDs, task mapping, train split/metric semantics and availability before download; no automatic network fetching from Studio. Do not import third-party learning curves as exact CeSR evaluations; if used, separate provenance and validate comparable recipe/resource conventions. Group related datasets, variants, duplicated subsets and augmentations under shared lineage, including train/test mirrors and different published preprocessing. For patient/subject sources use explicit group boundaries and approved data. Only training data enter seed fit.

Proposed stages: pilot 10–20 diverse development lineages; expand to 100+; target 1,000+ distinct lineages and 10,000–100,000 configuration observations when practical. Counts are aspirational, not minimum scientific sufficiency. Prefer balanced coverage and independent lineages over huge numbers of repeated configs. Seed both strong and exploratory recipes so the meta-learner observes counterfactual alternatives. Each acquisition/fit records license/provenance, fingerprint, lineage, train-only file hash, environment, fixed recipe/fidelity and resource caps. Resumable CLI with explicit `--manifest`, `--out`, `--max-datasets`, `--budget-per-dataset`, `--seed`, `--max-total-hours`, `--resume`, `--dry-run` (proposed names). Never use internet or execute external code without authorization. Publish a seed manifest, not proprietary training rows. Version bundled seed DB/snapshot separately; ship read-only public seed experience plus local writable overlay or merge safely with provenance/deduplication.

### 12.2 Three disjoint data partitions by lineage

1. **Meta-training:** generate training-CV experience; fit router and cost models.
2. **Development/meta-validation:** choose features, scheduler hyperparameters and calibration; evaluate negative transfer; can be iterated on, explicitly not blind. Use grouped held-out meta-validation and prequential runs.
3. **Locked final evaluation:** unseen dataset lineages, original test sets sealed. Freeze code, registry, reference manifest, budget and meta snapshot before registering. Exclude all related dataset fingerprints/lineages from experience before fit. Do not learn from evaluation runs until study closed; ideally disable writes entirely, or use isolated scratch DB that is never imported into evaluated snapshot. Keep fresh external tasks for later claims after prior test outcomes are inspected.

For sequential-learning evaluation, predeclare stream order and snapshots, evaluate each new task before it can contribute training-CV experience; score on locked tests separately. A task's CV can enter a future version only after the predeclared evaluation boundary and never make that same task a new blind test. Use group/lineage-aware exclusion even if names differ. Document limits of near-duplicate detection. Keep identical public test partitions across comparator arms. Existing `audit_protocol.register/train_registered/seal/evaluate_registered` provides the foundation; extend registration to include immutable meta snapshot digest, lineage exclusions and declared selection/confirmation protocol. Enforce these hashes at training/seal/evaluation. Never allow live shared experience to change a registered arm mid-study.

### 12.3 Ablation matrix

Use paired tasks, seeds, budgets, installed algorithms, machine resources and split membership. Register full plan before opening test outcomes. Build comparisons incrementally; don't conflate scheduler, library and meta-learning changes in a single version comparison.

| Arm | Purpose |
|---|---|
| v0.16 frozen source/coverage-first, no experience | True baseline |
| Same portfolio + uniform routing | Routing control |
| Existing JSONL neighbor routing | Historical learning baseline |
| SQLite history + neighbor prior + warm starts | v0.17 transfer contribution |
| New multi-fidelity scheduler, no experience | Isolate scheduling gains |
| New scheduler + memory, same selection rule | Combined allocation and transfer |
| Above + confirmation/ensemble changes | Isolate selection gains |
| Learned meta-controller vs neighbor under same scheduler | Demonstrate meta-learning value |
| Dynamic composition vs same fixed portfolio | Search-space expansion benefit |
| Same-task continuation vs independent restarts | Compare equal total cumulative compute, not one short cold run vs many warm runs |
| Strong fixed recipes / compatible established AutoML comparator(s) | Distinguish literature and equal-budget comparison |

Run baseline and smoke on small synthetic tasks and at least a few diverse public development tasks as available. Preserve old reports. For full studies use budgets 120/600/1800 s, seeds initially 3–5 for pilot and 5–10+ where feasible, larger counts for formal power/precision needs. Hardware, library versions and optional backends fixed per study; report GPU/CPU and startup. Report per-task results as well as macro summaries by independent lineage; do not weight datasets by count of trials or seeds. Use paired bootstrap across independent lineages (with seeds aggregated within task), uncertainty intervals and appropriate paired statistical tests with multiple-comparison correction if claiming superiority. Report all failed/missing arms, intention-to-evaluate coverage and verified comparable denominator. Infeasible or unavailable tasks must not disappear from coverage metrics. Report cost of building seed corpus separately and distinguish amortized deployment cost from per-task search cost.

### 12.4 Proposed acceptance metrics

Targets below are release ambitions, not excuses to alter datasets or scores. Preregister final thresholds before opening locked test outcomes. Separate engineering readiness from research performance readiness.

| Metric | Long-term goal |
|---|---|
| Verified comparable independent tasks with relative PRR <= 0.05 | >=95%, report uncertainty and pursue 100% |
| Matched or exceeded reference (PRR <=0) | >=75% |
| Median positive-part PRR (`max(0, PRR)`) | <=0.01 |
| 90th percentile positive-part PRR | <=0.05 |
| Median retrospective selection regret | <=0.01 for bounded scores or explicitly normalized compatible errors; report absolute metric units |
| Learned policy vs cold | Better paired independent score/regret or comparable quality at lower actual compute; confidence and negative-transfer rate reported |
| Exact resume | No unnecessary repeated identical successful evaluations, comparable incumbent not discarded without justification |
| Export reliability | Every declared delivered model passes inference/round-trip; failures surfaced |
| Integrity | Zero known train/test leakage, invalid split fallback, silent resource relaxation, hidden missing-data imputation of scores |

Additionally report worst-case and failure reason per task; do not define success solely as a mean. A low-reference accuracy can make relative 5% lenient, so report absolute score and error-rate differences. When no credible comparable reference, evaluate against predeclared strong fixed controls and label that separately. If targets fail, identify which component failed (coverage, runtime, library, selection, data/metric mismatch) and design next development-only experiment. Do not label release as reliable parity until the locked experiment supports it.

## 13. Studio, CLI, packaging, and privacy

Do not replace the UI. Add a concise **Learning / Experience** section to current review-before-training workflow. Studio proposed default: local read/write for new interactive workspace runs, clearly disclosed and switchable to off; existing library/CLI and audit callers remain off by default. Add toggles/options for experience off/read/read-write, Fresh/Warm start/Resume, and where appropriate standard vs adaptive search. Show: database count of distinct tasks/lineages/configs, whether history used, compatible prior found, previous incumbent, planned budget/confirmation, approximate history snapshot age and exclusions. Keep accuracy first and sliders. Avoid presenting predicted meta-performance as measured accuracy. Add clear "Clear experience" and backup/export controls with confirmation; distinguish deleting history from deleting already exported model bundles. Do not expose raw dataset profiles by default, or let UI accept arbitrary path strings. For benchmark/test evaluation, explicitly say it does not train or improve CeSR.

Integrate with `settings_from_options` allowlist, `RunManager` workspace-root resolution and plan identity, `run_job` trusted settings and progress callback. Include mode, resolved policy, frozen snapshot identifier (or immutable snapshot receipt) and parent-run/evaluation signature in reviewed plan; reject changed settings/input after review. If snapshot changes before training, require new plan or use exact frozen snapshot. Make progress report rung/stage, new vs reused trials, protected coverage, estimated and actual elapsed, confirmation/refit and failure reasons. Show selected validation evidence type, reference status only where verified, and incumbent decision. Preserve old state files, plans, reports and bundle schemas; no invented experience metadata for old runs.

CLI additions proposed: `--experience-mode off|read|read_write`, `--experience-path`, `--resume-mode off|warm_start|exact`, `--meta-routing heuristic|neighbors|learned`, `--search-policy adaptive_multifidelity`, `--confirmation-mode`, `--confirmation-repeats`. Retain existing `--history` semantics. Add management entrypoint such as `python -m paretosignal.automl.experience_cli inspect|backup|migrate|purge|train-meta` and help text. All commands must have runnable examples; don't document flags before implementation.

Local privacy: treat all derived metadata as potentially sensitive. Use safe numeric aggregates and sanitized error codes; prohibit storing paths, raw rows, target names, patient identifiers, raw OOF/label arrays in transfer DB. Local private checkpoint can contain model/OOF artifacts subject to user's explicit retention settings, workspace access and purge; those are not shared or exported as experience. Raw dataset retention follows existing workspace policy. No telemetry or network calls. A future multi-user shared experience service is a separate project, opt-in with permission, licensing, de-identification/privacy risk assessment, authentication, validation against poisoning/duplicate uploads, rate limits and reversible contributions; do not implement by default. Never treat hash or aggregate as automatically anonymous. Metadata imports must be safe JSON/SQLite through validators; reject untrusted model pickle files. Public seed archive contains only licensed metadata, no private traces. Protect backup files and WAL sidecars. On migration/updater use existing rollback approach; never remove `workspace/experience`, checkpoints, venv or user data. Document Windows/macOS/Linux where actually tested; maintain Windows one-click launch. Version docs/manifest, migration compatibility and release notes. Do not claim cross-platform testing unless run.

## 14. Tests, observability and definition of done

Run current test suite before edits; record exact environment, commands, duration and failures. Do not change existing expected results merely to pass new behavior. Add targeted tests first; full suite and existing frontend/update tests at milestone boundaries. Use small deterministic fixtures and fake clocks/workers for scheduler tests; at least one real bounded-worker integration test per supported task/split. Mark expensive/optional dependencies and report skips. Proposed tests:

| Test file / area | Required scenarios |
|---|---|
| `test_experience_store.py` | Schema/migration/rollback, finite values, no test evidence, foreign keys, invalid JSON, read-only, duplicate import, idempotent trial/fold commits, cancellation and interrupted recovery, concurrent writers, lock/write failure, purge and snapshot invalidation |
| `test_experience_identity.py` | Exact identity changes with row order, target mapping, groups/times, gap/splits, seed, backend/registry/recipe/fidelity; content duplicate invariance; deterministic hashes; no raw names in transfer DB |
| `test_experience_resume.py` | Warm recipes are re-evaluated; exact cache hit avoids fit; invalid/missing checkpoint re-evaluates; same score protocol preserves better incumbent; changed constraints/context force remeasurement; resumed/stale trials and budget accounting |
| `test_meta_router.py` | Cold fallback; leave-lineage-out exclusions; same-task exclusion; aggregate distinct lineages, repeated fits not independent; missing features; normalized metric comparisons; invalid params; frozen snapshot; deterministic exploration; no-test-score contamination |
| `test_adaptive_scheduler.py` | Hard deadlines/proposal caps, reserved finalization, protected anchors, family diversity, low-fidelity incomparability, censored timeouts, no partial winner, slow learner rescue, cancellation/process cleanup, refit failure fallback |
| `test_confirmation.py` | Common folds and recipes; no OOF overwrite across repeats; time/group integrity; explicit fallback; candidate set freeze; no false confidence; nested outer data inaccessible during inner search |
| `test_ensemble_confirmation.py` | Class order/masks, OOF alignment, train-only weights, malicious leakage fixture, resource constraints, member identities, bundle parity and fallback |
| `test_reference_regret.py` | Higher/lower directions, exact 5% boundary, zero/missing/negative references, R², scale/units, incomparable protocols, correct denominators, oracle-only diagnostics |
| `test_adaptive_audit_protocol.py` | Register snapshot/lineage exclusion; tamper detection; fit cannot open TEST; evaluate cannot mutate experience; same snapshot across arms; explicit interrupted receipts; no test-led selection |
| Studio integration + `tests/ui` | Immutable review token, trusted workspace path, controls and status, changed plan rejection, cancellation, privacy and purge, old bundle/plan compatibility, UI labels not overclaiming |
| Update/release integration | Workspace/history survives update, migrations backup, rollback, old models remain loadable; no silent dependency installs |

### Minimum real smoke tests

1. Small classification dataset with IID folds: run off/read-write and repeat with warm start; inspect trial/fold records and export predictions.
2. Small mixed categorical/numeric regression dataset: exact identity, cache, normalized errors, model bundle.
3. Fixed-length signal classification: protected family coverage and optional dependency failure accounting.
4. Group and time datasets: enforce independent groups and gap; repeated confirmation only if valid.
5. Kill/cancel a bounded worker and restart: ledger retains committed observations, no orphan child process, interrupted status; no fake completed trial.
6. Separate labelled evaluation file: verify DB and snapshot unchanged. Train/seal/evaluate registered study with experience excluded, then test audit receipt integrity.
7. Resume with insufficient time or invalid artifact: preserve valid incumbent or explicit failure, no partial candidate delivered.

### Reports and receipts

Add `report.experience` and `report.adaptive_search` with schema version, mode, snapshot digest, prior support, parent run, reuse/warm-start counts, evidence persisted, exclusions, database warnings, timing/coverage, incumbent decision, confirmation protocol and stop reason. Keep `report.search`, `report.selection`, `test_data_used_for_selection`, export measurement and existing leaderboard compatibility. Store trial/rung records and scheduler decisions in JSON/CSV plus DB; never leak checkpoint paths in public reports. Generate machine-readable audit summary and human-readable Markdown. Existing audits must independently recompute eligibility, score/policy and split boundaries, not trust success badges. Include exact test commands and actual pass/fail/skip counts; record unavailable deps and environment. No hypothetical numbers in results tables unless clearly labeled fixtures/illustrations.

Definition of done per milestone: implemented code, typed settings, migration/compatibility, targeted tests, relevant regression tests, real smoke runs, measured baseline comparison where feasible, user documentation, reproducible commands, and honest limitations. If accuracy regresses on development tasks, do not make adaptive feature default without investigating or documenting fallback. Maintain feature flags and rollback. Engineering completion is not proof of long-term target attainment.

## 15. Implementation order and release gates

Do not attempt all phases as one giant patch. Build usable increments, run baseline before each meaningful change, and preserve clean commits/checkpoints. Suggested order (versions are planning labels):

### v0.17 — Experience engine and cumulative optimization (implement first)

- Inspect and baseline v0.16, including current routing/search/studio/audit/update tests; record source hash and sample real search receipts. Create development-only fixtures, lineage and snapshot policy.
- Implement versioned SQLite ledger, identities, validation, migration from JSONL and management commands. Integrate trial/fold lifecycle into nested `evaluate`/worker callback including failures and partials, not just successful end-of-run summary. Ensure no evaluation write paths. Add reporting.
- Add conservative aggregate neighbor prior, warm-start exact params, duplicate suppression, checkpoint/resume and incumbent rules. Exact resume may be a separate v0.17.x patch if artifact integrity cannot yet be proven; do not advertise exact if only recipes are restored. Preserve in-memory Optuna behavior for cold controls.
- Wire Studio private workspace path and explicit consent/controls, CLI, plan token/snapshot binding. Test upgrades and exports.
- Gate: real repeat-run smoke evidence with actual counts and wall times; audit isolation; existing regressions addressed; no unsupported claims. Produce `README_CESR_V0_17.md`, `docs/EXPERIENCE_V17.md`, `VALIDATION_CESR_V0_17.md`, migration notes and full/update packaging following existing scripts. If full corpus experiment is not done, say so.

### v0.18 — Adaptive resource allocation

- Instrument current costs, add adaptive policy with separate evidence/delivery states, explicit rungs, worker refit-only operation and budget reserve. Keep existing policy as comparator.
- Protect breadth, diversity, baseline and slow families; verify common-fidelity promotion, failure/censoring semantics and strict budget. Compare matched budgets on development lineages with and without experience. Gate: no partial winners; export reliability; documented breadth/compute-quality tradeoff. If no improvement, keep opt-in and investigate.

### v0.19 — Reliable selection and ensembles

- Implement common finalist confirmation, repeat-aware OOF, nested audit and safe ensemble confirmation. Add paired uncertainty reports and preference/accuracy audits. Evaluate whether selection regret actually decreases relative to v0.18 at equal compute (diagnose on development-only or predeclared locked studies). Gate: leakage tests; unchanged hard constraints; measured score/uncertainty tradeoff. Keep explicit fallback for small budget/data.

### v0.20 — Pretrained meta-learning

- Curate public development corpus, resumable seeding, fit candidate-conditioned quality/runtime/completion predictors, lineage-aware validation and snapshot lifecycle. Benchmark learned vs neighbors vs heuristic, including negative transfer and OOD fallback. Gate: held-out development lineage evidence supports activation; otherwise keep neighbor/heuristic default. Report seeding cost and reproducible manifest.

### v0.21 — Compositional pipeline discovery

- Add missing high-value methods only after coverage diagnosis, typed composition and guarded mutations; optional dependencies remain optional. Gate: compatible compile/fit/export and leakage-safe fold scope; improvement versus fixed registry under matched budgets. Avoid unrelated UI overhaul.

### v0.22 — Full scientific benchmark and release assessment

- Freeze fresh evaluation corpus and references; register matched arms/budgets/seeds, snapshot and source hashes. Train → seal → evaluate; publish per-dataset metrics, uncertainty, regret decomposition, coverage, ablation, failures, resource use and reproducible commands. Compare against §12.4; report unmet targets. Do not optimize against locked test outputs. Future revisions use development diagnostics and a new untouched evaluation set.

## 16. Initial Codex execution checklist / expected return

Start at v0.17, not at the most glamorous meta-neural-network or evolutionary-search stage. In the first implementation session:

- Inspect actual repository and environment. Run `python -m pytest -q tests/test_automl_routing.py tests/test_automl_engine.py tests/test_v16_search_protocol.py tests/test_v16_selection.py tests/test_v16_intake.py tests/test_v16_update.py` (adjust only for actual dependency/setup requirements, report skips/errors), then broader tests where feasible. Capture baseline report and representative development run. Read current CLI help rather than guessing command flags.
- Write short implementation plan with concrete files, old API compatibility and test strategy. Implement the first vertical slice: real engine trial events → SQLite → next run queries valid experience → compatible recipe warm-start → new verified model/report. Implement required negative tests concurrently. Add exact resume only when identity/checkpoint checks are proven. Do not let end-of-run success be prerequisite for retaining completed trial metadata.
- Demonstrate two real bounded searches on the same development data, plus a different task with transfer disabled/enabled, using predeclared budgets. Measure actual reuse/proposals, score provenance, runtime and failures. For the different task, no expectation that a tiny corpus improves accuracy; demonstrate correctness and report observations. Include separate evaluation-path DB immutability test.
- Return code changes in repository, actual test receipts, short technical summary, observed performance compared with baseline, unresolved issues and precise next milestone. If artifact packaging is requested, provide a full runnable release and safe source updater with checksums, not merely modified snippets. Do not alter historical ZIP in place unless asked.

**Required closing report format for each implementation milestone:**

```text
Version / source revision:
Implemented (concrete paths and behavior):
Not implemented / disabled / known limitations:
Migration and backwards compatibility:
Commands actually executed:
Tests (passed / failed / skipped, with reasons):
Measured development outcomes (data, splits, seeds, budgets, elapsed, scores):
Independent evaluation status (sealed / not run / development-only):
Experience privacy and leakage checks:
Observed regressions and fallback behavior:
Next milestone and exact reproducible commands:
```

## 17. Final scientific objective

CeSR should become a system that uses experience to guide **model discovery**, not a system that accumulates a catalogue of impressive scores. The important test is whether its thousandth encounter with a genuinely new dataset is more informed, efficient and reliable than its first, while maintaining reproducible and leakage-free evaluation. Persistent memory is useful only if it improves transfer and/or compute allocation; a bigger database, more pipelines, or a larger claimed accuracy number is not in itself success. Preserve the distinction between best found on available evidence and best possible. Establish the former honestly; pursue the latter experimentally.

### Source basis and limitations of this specification

Grounded in inspection of the supplied v0.16 ZIP, particularly the files listed in §1 and the existing `CODEX_HANDOFF.md` (which concerns an older research prototype). This document supersedes that handoff only for the new adaptive-intelligence workstream; existing scientific integrity obligations remain. New names, SQL schema, algorithms, defaults, budget fractions, corpus sizes and quantitative gates are proposed engineering decisions. They are not code already present, benchmark results, independently verified publication references, or guaranteed performance. No fresh training, tests, dependency installation, external corpus download or code modification was performed while authoring this specification. Codex must verify implementation and results on the actual working repository.
