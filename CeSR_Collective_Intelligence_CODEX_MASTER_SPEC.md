# CeSR Collective Intelligence — master implementation contract for Codex

**Starting point:** CeSR v0.16 Model Studio (or the actual latest working branch).  
**Target:** a working, deployable, local-first collective-learning scientific model discovery ecosystem, suitable for an invitation-only pilot of 5–12 simultaneous users.  
**Budget:** zero additional paid services; existing computers and existing developer subscriptions only.  
**Deliverable:** working source, runnable release, deployment instructions, real end-to-end demonstration, tests, and transparent scientific results.  
**Status of this document:** proposed implementation requirements, not an implemented release or a demonstrated performance result.

## Part I — Product, priorities and execution contract

### 1. Read this before coding

You are the implementation agent for CeSR, not a consultant writing a second proposal. Continue the real application. Read this whole document, including Part III (the earlier repository-specific adaptive-intelligence specification), and inspect the current repository, tests, packaging and any existing AGENTS.md before changing code. If local adaptive work already exists, audit and reuse it; do not reset to v0.16 or duplicate modules. Work in a branch; preserve uncommitted user work, use small coherent commits, keep a milestone checklist in `docs/IMPLEMENTATION_STATUS.md`, and maintain a runnable product at each checkpoint. Never destructively modify existing workspaces, results, datasets, or release archives. Do not commit credentials, private data, or generated local databases.

**Precedence:** Part I and Part II supersede the former phase/version order and the former blanket prohibition on global networking in Part III. Part III remains normative for local training evidence, identity, search, validation, audits, backwards compatibility, and eventual research goals. Networking is allowed ONLY in the explicitly authorized modes and transports described here. For the pilot, the newer limited scope and acceptance gates override any requirement to finish advanced search, exact resume, or large-scale studies before the ecosystem works. Do not delete the long-term roadmap. Version names are planning labels; inspect the existing version conventions and increment sensibly.

Implement until the working pilot exit gate in §18 is satisfied, subject to actual environment limitations. Do not stop after making the database, a UI mockup, or a theoretical design. Progress is defined by real functional vertical slices, not number of files. If an external account or permission is unavailable, finish the full local emulated stack, deployment scripts and explicit remaining steps; mark remote verification NOT RUN. Do not invent a live URL, credentials, benchmark result, or deployment. Ask for only necessary authorization; never purchase services or enable billing. If a single Codex session cannot complete all milestones, leave a tested checkpoint, exact continuation command/prompt, and update the implementation status file; the next session must resume the checklist, not redesign.

### 2. What CeSR must become

The system has three nested sources of intelligence:

1. **Same-dataset continuation:** compatible previous recipes and, eventually, exact checkpoints make repeat searches more useful. Preserve a better comparable incumbent when a challenger is worse. Never imply monotonic test accuracy.
2. **Local cross-dataset experience:** the installation learns from previous training searches across unrelated datasets. It must work without the internet.
3. **Collective cross-installation intelligence:** developers and authorized academics contribute approved training-search evidence to one shared service. A developer builds a new global search-policy package using evidence from multiple installations. Other installations obtain that validated package and actually use it to prioritize/configure their own candidate search. A brand-new installation with no local history can benefit.

The expensive activity (fitting predictive models to actual datasets) stays on each user's machine. CeSR does not upload data to train a shared universal predictor. Global intelligence learns how to search, not how to predict an individual's target directly. This is distributed experience collection with centralized meta-learning, not classic federated learning. No background model training on ordinary users' computers beyond the searches they requested. Forge runs only on developer-authorized hardware. No LLM or paid API is required at runtime.

**Scientific objective:** ultimately find the best supported predictive model in a finite search budget, preferably matching/exceeding comparable literature and ideally no worse than 5% relative degradation. Part III defines published-reference regret (PRR), selection regret, comparability, and independent evaluation. This is an experimental target, not a pilot engineering guarantee. Never use literature/test performance as training labels, never optimize against the final test set, never claim global optimality. When no credible reference exists, report validation and limitations. The pilot must demonstrate the learning pathway and measure its effects honestly, even if performance is initially mixed.

### 3. Define success for the first release

A real user installs CeSR on Windows using the existing distribution workflow, runs the usual Studio search, and receives a verified predictive model. With explicit opt-in and an authorized invitation token, approved training observations are queued and uploaded to Nexus. A second independent installation does the same. Forge retrieves both sets of accepted contributions, trains an empirical Cortex policy, builds and signs a candidate intelligence package, evaluates it, and makes an explicitly approved release available. A third installation with empty local history downloads and verifies that package and uses it to change the order or warm-start parameters of real compatible candidate evaluations. The predictive model is still selected by local validation. Disconnecting Nexus must not break any search, export, prediction or local learning. Withdrawal, corruption, duplicate uploads and rejected updates must behave correctly.

The first pilot does NOT require hundreds of algorithms beyond those already available, 1,000 benchmark datasets, a browser-hosted compute service, a new GUI framework, federated gradients, GPU servers, multi-tenant enterprise identity, Kubernetes, distributed job scheduling across academic clients, a self-modifying codebase, or an autonomous production publisher. Do not let any of these delay the full working loop. Implement explicit extension interfaces now, not speculative infrastructure. Once the loop works, continue into the adaptive-search improvements and larger experiments in Part III.

### 4. Architecture and free-tier deployment

```mermaid
flowchart LR
  subgraph A[Installation A: developer]
    SA[Studio / Core] --> LA[(Local SQLite)]
    LA --> QA[Privacy projection / outbox]
  end
  subgraph B[Installation B: consenting researcher]
    SB[Studio / Core] --> LB[(Local SQLite)]
    LB --> QB[Privacy projection / outbox]
  end
  QA -->|HTTPS, scoped token, small batches| N[Nexus Worker]
  QB -->|HTTPS, scoped token, small batches| N
  N --> D[(Private D1)]
  D -->|Authorized snapshot export| F[Forge on developer PC]
  F --> C[Cortex fit + offline validation]
  C --> S[Signed intelligence package]
  S -->|Explicit release approval| G[Public GitHub Releases]
  G -->|Signed declarative package| SA
  G -->|Signed declarative package| SB
  G --> SC[Fresh installation C]
```

| Component | Initial implementation | Extension point |
|---|---|---|
| Studio | Existing Python server and static web UI | Settings, status, reports, optional new panels |
| Core | Existing `paretosignal.automl`, local SQLite experience, verified exports | Search policy, candidate registry, scheduler, validation interfaces |
| Cortex | Python empirical neighbor/ranking model + small learned runtime/quality model when data support it | Replaceable fit/predict/export backend and schema |
| Nexus | TypeScript Cloudflare Worker + D1 SQLite-compatible SQL, HTTPS workers.dev | `ExperienceRepository` and versioned HTTP boundary; PostgreSQL/FastAPI possible later |
| Forge | Python CLI, SQLite experiment queue, local developer hardware | Replaceable dataset providers, scheduler, training and evaluation backends |
| Release channel | Public GitHub Releases with signed JSON manifests and immutable assets | Alternative HTTPS/object store or local mirror |
| Test infrastructure | Local pytest, Node tests, Wrangler emulator; optional standard free CI | More extensive benchmarks on approved developer machines |

No paid cloud inference, hosted GPU, paid domain, paid Worker plan, R2 subscription, or always-on developer PC is required. Use Workers Free and D1 Free only. The official documentation consulted lists a 10 ms free Worker CPU budget, 50 D1 queries per free invocation, 500 MB per D1 database, and daily row quotas. Check actual account limits and current official documentation at deployment; free-plan terms can change. Keep the cloud service an intentionally small ingestion/readout service. Design for roughly 12 concurrent active installations; actual capacity must be tested. Free quota exhaustion must defer optional sync, not upgrade billing. Developer electricity, hardware and Codex subscription usage are not free in the absolute sense.

Keep separate version axes: app version, registry digest, local DB schema, contribution protocol/schema, feature schema, Cortex package format and monotonic release sequence. Compatibility is checked explicitly, not assumed from semantic version strings alone. A release of intelligence must not replace executable code or user workspaces.

### 5. Repository shape and interfaces

Adapt to existing files; do not move working modules for cosmetic reasons. Suggested organization:

```text
CeSR/
  paretosignal/automl/           # existing Core, experience and search adapters
  paretosignal/studio/           # existing Studio integration
  paretosignal/collective/       # consent, projection, outbox, HTTP, updater
    contracts.py
    privacy.py
    outbox.py
    client.py
    packages.py
    cli.py
  paretosignal/cortex/          # features, ranking, model fit/inference, package codec
  nexus/                        # TypeScript Worker, D1 migrations, tests
    src/{index,auth,contracts,repository,limits}.ts
    migrations/
    wrangler.jsonc.example
    package.json
    package-lock.json
  forge/                        # local-only Python CLI and job orchestration
    benchmarks/
    scheduler.py
    training.py
    release.py
    cli.py
  schemas/                      # versioned cross-language JSON Schema and fixtures
  docs/                         # architecture, operations, privacy, validation
  scripts/                      # reproducible setup, demo, packaging
  tests/
```

Use interfaces instead of hard dependencies: `ExperienceStore`, `ContributionProjector`, `NexusTransport`, `ExperienceRepository`, `PolicyProvider`, `IntelligencePackageStore`, `BenchmarkProvider`, `ExperimentRunner`, `ReleasePublisher`. Inject clock, filesystem, transport, data store and runner in tests. The core prediction API must not import the cloud provider SDK or require Node to run. The only cross-installation boundary is a versioned JSON protocol. Registry identifiers/parameter definitions are taken from actual `registry.py`; generate a small versioned public catalogue descriptor with allowable parameters and value bounds used for Nexus validation, never allow clients to submit Python code or arbitrary commands. Build shared valid/invalid fixture corpus consumed by Python and TypeScript validators. Use lockfiles and pinned tested dependencies, avoiding new libraries unless justified. Do not add future interfaces as empty classes that masquerade as implemented capabilities.

## Part II — Detailed collective-learning implementation

### 6. Local evidence, permissions and isolation

Use Part III §§3–6 to implement the training-only SQLite ledger first. Record trial-level effective recipe, fidelity, statuses, validation provenance, elapsed time and bounded fold summaries. Reuse existing worker, registry, metric, split and audit abstractions. Keep exact dataset/content/evaluation hashes local. Do not project private checkpoints, OOF arrays, local filenames, target names, user labels, groups or trained prediction models. Warm start revalidates parameters; exact resume is optional until identity/checkpoint safety is established and must be labeled accurately.

**Settings independent of each other:**

- `local_experience`: off / read / read_write; new Studio workspace may offer disclosed read_write, CLI and audit defaults stay off.
- `network_mode`: offline / receive_only / contribute. Default offline until the user chooses network access; receive_only downloads global intelligence without telemetry or contribution. An offline installation may manually import a verified package from disk. Ordinary update checks unrelated to intelligence must respect existing controls; strict offline disables all new network paths.
- `auto_intelligence_updates`: off by default until chosen; allow manual check and optionally daily checks on Studio start, only in online modes.
- `contribution_scope`: public_development_only (default for invited pilot) or reviewed_private_aggregate (explicitly enabled per project, only if owner/institution permits). Never automatically share historical runs created before consent; require deliberate preview and approval for any backfill. No restricted or regulated data contribution in the pilot; do not promise HIPAA/GDPR compliance or anonymous data. Private derived features can still be confidential. The user must be able to use receive_only without any contribution.
- `network_endpoint`: trusted config default from actual deployment, absent by default in development; no arbitrary URLs accepted from dataset files/browser. HTTPS only, except explicit local-test loopback HTTP. Never send token to a redirected host. Do not include auth headers in logs or error responses.

Consent record: schema/policy version, UTC timestamp, project/workspace scope, allowed projection tier, authorization confirmed, revoked flag. Store locally. An opt-in control shows precisely what will be shared, sample projected record, destination, purpose, retention, deletion limits, and whether network calls are made. Changing policy/schema materially requires renewed consent. A per-run reviewed plan includes local policy, frozen intelligence version, consent snapshot; immediately re-check live consent at projection and send time. Revocation cancels pending uploads and removes unsent records; offer deletion of existing remote data using authenticated deletion request, with status visible. Revocation doesn't silently delete local research outputs. Keep user-facing privacy policy versioned.

**Hard exclusion:** evaluation/benchmark test endpoints never write experience, create outbox events or submit telemetry. Registered audit runs use an immutable approved snapshot and no network, no local/global writes (or a permanently isolated scratch store). No public or private holdout data or externally evaluated result in contribution payloads. Protected lineages are excluded even if a researcher consents. For unknown private provenance, cannot guarantee dataset-family deduplication against external tasks: quarantine by default and never use private pilot contributions for claims of strict blind public-benchmark performance unless lineage disjointness can be established. Maintain public-only benchmark snapshots for such claims.

### 7. Contribution protocol v1 (the data contract)

The global database is **not** a mirror of the local ledger. It contains bounded, explicitly approved training-search observations. Implement a pure projection function from typed local training events; never serialize a report dictionary, model object, exception, or raw dataframe. Reject unknown keys at every nested level; reject duplicate JSON keys where the parser permits or use strict parser/fixtures, nonfinite floats, unexpected nulls, unknown enums, oversized strings and invalid ranges. Treat every client as untrusted. Feature values and identifiers use fixed formats rather than unrestricted text. Retain richer evidence locally.

A contribution is a small immutable batch of trials for one task and run. Choose at most 8 trials per request initially; use up to 16 only after CPU tests. Start with request cap 32 KiB UTF-8 uncompressed, reject compressed uploads and unsupported media types. Use bounded streaming read or validated actual bytes; do not trust Content-Length alone. Bound JSON depth, object counts, and validation work. No arbitrary nested configuration trees in v1. One event ID is stable across retries, created once at enqueue. One opaque random `task_token` persists for compatible tasks within an installation and never equals a raw content hash; one `run_token` per local run. Private IDs are scoped to the authenticated installation on server. Public lineage can be represented by a server-approved catalogue ID for approved public development data. No names or IDs chosen freely by contributors. Server derives source tier from credential role and catalogue policy, not a self-declared `trusted` flag.

Example (synthetic fixture only; real candidate IDs, metric names and feature values MUST be taken from inspected registry/schema; this illustrates format, not a current registry assertion):

```json
{
  "schema": 1,
  "batch_id": "7ff3a7a1-3014-4ddf-8cf5-80c6d187c920",
  "run_token": "f991d2c6-bd22-4f68-8e13-192f664364fb",
  "task_token": "68d82bd9-40c8-49c0-9513-5f9c30f49d15",
  "app_version": "0.17.0",
  "registry_digest": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "feature_schema": 1,
  "consent_policy": 1,
  "data_scope": "public_development",
  "public_catalogue_id": "dev.synthetic.001",
  "task": "classification",
  "input_kind": "tabular",
  "metric": "accuracy",
  "split_strategy": "iid",
  "fold_count": 3,
  "profile": {"rows_log2_bin": 10, "features_log2_bin": 5, "missing_bin": 0, "imbalance_bin": 2},
  "budget_s_bin": 120,
  "hardware_class": "cpu_medium",
  "intelligence_seq": 0,
  "trials": [
    {"event_id": "596521c3-9a44-427e-813a-ea79faed06bd", "pipeline_id": "registry_example", "params": {"example_depth": 4}, "fidelity": "full_cv", "status": "complete", "evidence_kind": "full_training_cv", "folds_done": 3, "relative_quality_bin": 80, "runtime_s_bin": 20, "censored": false}
  ]
}
```

Contract details:

| Field group | v1 constraints |
|---|---|
| Identifiers | UUIDv4 opaque batch/run/task/event tokens; ASCII digest of public registry descriptor; bounded semver; registered enums/catalogue IDs |
| Profile | Explicit keys, coarse count/log2 bins, missingness/imbalance fractions in fixed bins, modality-specific bounded features with missing masks; no raw extrema, target scale, sampling time, patient/group labels, rare categorical values, feature names or exact fingerprint. Private tier stricter and requires minimum dataset size/cohort thresholds chosen/documented with privacy review (threshold is risk reduction, not anonymity). |
| Recipe | Existing registry pipeline ID; canonical validated effective hyperparams from public bounded allowlist; no filenames, estimator objects, arrays of arbitrary values, user-supplied code, embeddings or free text. No symbolic expressions fitted to private data. For unsupported parameter types omit trial from global quality evidence rather than leak/truncate into a different recipe. |
| Fidelity | `screening_cv`, `full_cv`, `confirmation_cv`, `resource_only` mapped from actual ledger; explicit resource-level bins, folds completed/expected, CV protocol identifier/version. Distinguish full from low fidelity. |
| Outcome | Complete/pruned/timeout/memory/failed/incompatible/unavailable/cancelled/interrupted; bounded normalized training-CV quality only for eligible completed observations. No fabricated zero for failure. Runtime bin, censoring, optional coarse memory bin. Reused exact evidence is not a fresh event. |
| Quality | Prefer within-run ordinal quality or normalized improvement over a common completed baseline, computed only from eligible comparable full CV. Define versioned transform and quantization; e.g. percentile ranks 0–100, higher is better, midranks for ties, minimum 3 comparable distinct candidates and explicit common portfolio size. Mark unavailable if baseline/portfolio insufficient. Keep raw accuracy/errors local for private data. Do not combine ranks computed on different fidelity/metric protocols as if exact. Store separate normalization strategy and anchor metadata. |

Record the training attempt immediately locally; create global quality summaries after enough comparable candidates finish (or emit resource-only records if interrupted). No retroactive mutation of acknowledged immutable batch. If later refinement is needed, define supersession with a new ID and explicit provenance; simplest pilot: freeze at run close and project once, while completed events remain local after crash and can be deliberately finalized on recovery. Deduplicate by source event within authenticated installation. Include learning-policy version to measure routing bias; untried candidates are missing, not poor. Do not include individual fold predictions, individual fold membership, actual target/labels, timestamps with precise user behavior beyond server receipt, IP address or hardware serial. No per-user name/email in the evidence tables. Server may retain minimal authentication/access metadata necessary to operate; disclose provider logs and limits of de-identification. No raw logs in packages.

### 8. Nexus API — lightweight, invitation-only

Use Cloudflare Workers with D1 binding `DB`. TypeScript strict mode. Simple standard Fetch handler with route table and schema validation; prepared SQL, no dynamic SQL from requests. Local development via Wrangler with separate local D1 and fixture tokens. No public anonymous enrollment or arbitrary querying of other researchers' records. Never embed admin/API/provider credentials in Studio, JS frontend, public repo or packages.

**Authentication:** For pilot, operator provisions a unique random 256-bit bearer credential per installation via a local admin CLI or trusted D1 migration/tool command. Display token once, hash SHA-256 of high-entropy token (or HMAC server-side pepper, documented key rotation), store only hash, role and opaque installation ID server-side. Use constant-time comparison if comparing digests in code; query by indexed hash; no token in URL, logs, or query strings. Roles: `contributor`, `forge_reader`, `operator`; scoped read/write/delete rules. Provision developer contribution credential separately from Forge admin credentials. Use trusted OS credential storage when available; otherwise a restrictive user-local file with explicit warning, never workspace export/backup, never browser localStorage. Token rotates/revokes without reinstall. Token expires optionally. No OAuth/account system required for initial 5–12 people. All writes require auth, no cookie auth or wildcard CORS. Studio browser talks to its local Python service only. Reject remote access to local Studio by default (loopback, existing CSRF/security protections); never expose it publicly through a tunnel.

| Endpoint | Auth | Contract |
|---|---|---|
| `GET /v1/health` | public | Small static protocol availability, no DB counts, secret, or user info. |
| `GET /v1/capabilities` | public | Supported schema versions, maximum batch sizes, public registry/catalogue policy versions, contribution open/closed, no sensitive data. Cache briefly. |
| `POST /v1/contributions` | contributor | Validate payload, consent/version and source role. Idempotently accept one immutable batch, assign server sequence, return receipt. Queue/quarantine until vetted; no automatic public release. |
| `GET /v1/contributions/{batch_id}` | same contributor | Receipt and moderation state for own batch only; no other data. |
| `POST /v1/withdrawals` | same contributor | Request deletion of own selected task/run/batch scope or all own contributions; idempotent request ID, tombstone and status. No arbitrary client ID in body. |
| `GET /v1/withdrawals/{id}` | same contributor | Status of own request. |
| `GET /v1/forge/export?after_seq=...&through_seq=...&limit=...` | forge_reader | Keyset pages of accepted batches only plus provenance IDs and change sequence. Stable bounded high-water mark; withdrawal change handling below. Never public. |
| `GET /v1/forge/watermark` | forge_reader | Max change seq and privacy epoch; export snapshots use these values. |
| `POST /v1/operator/moderate` | operator | Explicit accept/quarantine/reject for eligible batches; audited sanitized reason enum, bounded IDs. May instead implement using a trusted CLI with direct D1 access and identical semantics, not both unless needed. |

Do not put intelligence model bytes in D1. Manifest and package download go directly to configured public GitHub release channel. No public global experience download endpoint. `/health` does not require D1 query; use optional authenticated diagnostics for DB availability.

Example receipt: `{"batch_id":"...","receipt_id":"...","status":"quarantined","seq":42,"schema":1}`. Replaying identical ID and canonical digest under same installation returns same receipt (or current moderation status with original receipt ID); same ID with different content returns `409`. If a batch is withdrawn, replay must never resurrect it. A successful HTTP response is not proof of accepted learning eligibility. State vocabulary: `quarantined`, `accepted`, `rejected`, `withdrawn`; receipt only after durable commit.

HTTP errors stable JSON codes, no stack traces: `400 invalid_request`, `401 unauthenticated`, `403 forbidden`, `404 not_found` (including inaccessible other clients), `409 id_conflict`, `413 too_large`, `415 unsupported_media_type`, `422 invalid_schema`, `429 rate_limited` with Retry-After, `503 temporarily_unavailable` with bounded retry hints. Authentication failures must not distinguish revoked vs nonexistent credentials. Reject unsupported method/version explicitly. Validate actual D1 return values and report failures, never issue a receipt for a failed transaction. No public endpoint revealing existence of a private task.

### 9. D1 schema and operational limits

Use migrations (`0001_init.sql`, etc.) and a repository interface. Design for a small database; storing each bounded batch as a JSON text payload avoids one write/index per trial. An auxiliary ID table is only needed if robust cross-batch trial dedupe is implemented via DB; otherwise Forge MUST dedupe by authenticated installation and event ID before training and quarantine conflicting duplicates. Do not count duplicate trial data twice in aggregates. Example logical SQL (adapt and validate in actual D1 emulator):

```sql
CREATE TABLE installations (
  installation_id TEXT PRIMARY KEY,
  token_hash TEXT NOT NULL UNIQUE,
  role TEXT NOT NULL CHECK(role IN ('contributor','forge_reader','operator')),
  tier TEXT NOT NULL CHECK(tier IN ('public_dev','academic','operator')),
  active INTEGER NOT NULL CHECK(active IN (0,1)),
  expires_at TEXT,
  created_at TEXT NOT NULL
);
CREATE TABLE batches (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  installation_id TEXT NOT NULL REFERENCES installations(installation_id),
  batch_id TEXT NOT NULL,
  task_token TEXT NOT NULL,
  run_token TEXT NOT NULL,
  receipt_id TEXT NOT NULL UNIQUE,
  digest TEXT NOT NULL,
  schema_version INTEGER NOT NULL,
  status TEXT NOT NULL CHECK(status IN ('quarantined','accepted','rejected','withdrawn')),
  source_tier TEXT NOT NULL,
  trial_count INTEGER NOT NULL CHECK(trial_count BETWEEN 1 AND 16),
  payload_json TEXT,
  received_at TEXT NOT NULL,
  UNIQUE(installation_id,batch_id)
);
CREATE INDEX batches_owner_task ON batches(installation_id,task_token,seq);
CREATE INDEX batches_state_seq ON batches(status,seq);
CREATE TABLE changes (
  change_seq INTEGER PRIMARY KEY AUTOINCREMENT,
  batch_seq INTEGER,
  action TEXT NOT NULL CHECK(action IN ('receive','accept','reject','withdraw')),
  changed_at TEXT NOT NULL
);
CREATE TABLE withdrawals (
  installation_id TEXT NOT NULL REFERENCES installations(installation_id),
  request_id TEXT NOT NULL,
  scope_json TEXT NOT NULL,
  status TEXT NOT NULL,
  created_at TEXT NOT NULL,
  PRIMARY KEY(installation_id,request_id)
);
CREATE TABLE daily_quota (
  installation_id TEXT NOT NULL,
  utc_day TEXT NOT NULL,
  accepted_batches INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY(installation_id,utc_day)
);
CREATE TABLE service_state (
  singleton INTEGER PRIMARY KEY CHECK(singleton=1),
  privacy_epoch INTEGER NOT NULL DEFAULT 0,
  accepting INTEGER NOT NULL DEFAULT 1
);
```

Add scope tombstones for task/run/all withdrawals or use credential revocation for all: deletion request must block queued delayed submissions for that scope. Store minimal opaque receipt/dedupe tombstone after clearing payload; disclose retention. For entire-installation withdrawal revoke upload credential, allow safe authenticated status/deletion through separate mechanism or operator. Do not permanently retain identifying payload in tombstones or logs. Scope rows and receipt IDs by owner. Use D1 transactional batch/SQL triggers for conditional atomic acceptance, quota increment, change log and moderation; do not rely on a read-then-write race or unsupported interactive `BEGIN` across requests. Test transaction rollback and concurrency in emulator and remote pilot. Use bounded pages; indexes for auth, owner, status and change sequence. For export, stable high-water mark uses change sequence, not received timestamp. A simple pilot can export current accepted snapshot via bounded keyset pages restricted to original batch seq, plus `privacy_epoch` verification before and after; abort and retry if any moderation/withdrawal changes eligibility mid-export (maintain an eligibility epoch for all moderation actions). New received quarantined batches need not invalidate accepted snapshot. Never accidentally include later-accepted older rows mid-export. Forge rebuilds accepted snapshot each time at pilot scale; no complex incremental ETL needed. Preserve immutable export manifest/hash and membership internally. Do not publish accepted row payloads.

**Capacity guardrails (proposed pilot defaults, configure and measure):** 12 concurrent contributors, initially max 100 new batches/client/UTC day, one in-flight upload/client, max 8 trials/batch, 32 KiB request, 100 accepted export batches/page only if response size and CPU permit (start 20), 3 MiB/day/client soft byte budget, bounded queue on disk. Rate-limit attempts with client jitter and per-token server limits; use platform free controls where available, operator can pause ingestion. Keep headroom well below provider quotas. 12 clients × 100 batches = 1,200 new batch rows/day before indexes, changes, auth, moderation and reads; this is a design workload, not a measured capacity. Enforce caps atomically for new writes and make identical retry cheap. Export pagination and quota cleanup bounded; track D1 rows read/written from available query metadata and provider dashboard. Avoid full-table scans on hot endpoints. Configure conservative global storage threshold (e.g. 250 MB including indexes) and review weekly at pilot; pause new ingestion at threshold rather than paying, archive/purge according to consent and policy. D1 backups/point-in-time retention controlled by provider; document residual retention and deletion limits. Limit accepted payload retention initially 90 days unless explicit policy permits longer; vetted aggregate package may persist until revoked/rebuilt. Do not use retention as a reason to promise permanent deletion from already downloaded packages. Archive only to authorized encrypted developer storage if consent allows and track deletion there; otherwise purge. No raw contribution backup to GitHub. Separate free-tier development and production databases/configs; never test destructive migrations on production.

### 10. Synchronization client and offline behavior

Implement `ContributionProjector` and transactional local outbox. The Core records training evidence in local SQLite, commits, and hands only typed safe projection to outbox. Network worker runs outside training worker/process deadline, with bounded queue and lifecycle. No blocking network calls in `AutoML.fit`, no mandatory internet during startup, no user searches waiting for Nexus. Studio can manually sync; if authorized, background sync on startup/run completion or every few minutes with jitter. Do not create unattended scheduled services on users' systems without their permission. User can pause. An intelligence package is frozen before review/run and not swapped during a search.

Outbox fields: batch_id, immutable canonical payload bytes/digest, scope, consent version, state, attempts, next_attempt_at, last sanitized error, receipt, timestamps. Store in private workspace/application-data SQLite; one atomic enqueue, one worker lease, recovery after crash. Acknowledgement only after validated matching receipt. States `pending`, `sending`, `acknowledged`, `retry_wait`, `blocked_auth`, `rejected`, `withdrawn`. Recover stale sending only after lease expiry; retry with same bytes and ID. A network timeout after server commit is normal; idempotent retry must yield one batch. Retry transient network/5xx/429 respecting Retry-After, exponential backoff with jitter starting 5s up to 6h, no busy loop; 401/403 requires user action, 409 blocks conflicting item and logs code, 413 split only before any attempt or after explicit server rejection with new batch IDs, 422 permanent reject. Do not silently modify accepted payloads. Max 1 in-flight, short connect/read timeouts, limit response bytes, TLS validation on. Do not retry indefinitely without visibility; pause after repeated failures and allow manual resume. Pending data stay local; bound disk usage (e.g. 100 MB or 5,000 batches), then suspend projection and report skipped contribution, never delete silently or stop training. Unsent private payload expires according to local policy. Turning off sharing stops upload even for old queued items; user chooses delete or retain locally with no send. No credential in receipt. Expose counts, last successful sync, reason for blocked state, manual retry, preview, deletion, and no fabricated successful sync. Add explicit no-network spy tests for offline, audit, and receive_only contributions.

### 11. Nexus quality control and scientific provenance

Invite-only does not mean trusted evidence. Ingest valid payloads into quarantine. For public development records from provisioned Forge/developer credentials, allow deterministic acceptance after catalogue ID, task/split, registry, full CV and duplicate validation. A public catalogue ID is not proof that client used the named data; trusted developer runs should also have local execution receipts. Academic submissions require operator review in pilot; verify source authorization, sane metadata, expected trial portfolio and compatibility. A human may approve a batch for learning, not certify its raw dataset (not uploaded). Rejected or unsupported data must not influence policy. Keep moderation reason enum, timestamp, operator role and change log; do not retain arbitrary sensitive comments. Only accepted quality-eligible trials go to Cortex quality fit; resource-only trials go to runtime/feasibility where appropriate. One contributor cannot assign their own role or mark their contribution accepted.

Deduplicate exact source event, batch, repeated same recipe/fidelity within task, and known public lineage variants. Private tokens do not establish cross-installation independence; use conservative grouping and weight caps, never claim true deduplication. On import collision with conflicting payload, quarantine both versions from fit pending review. Cap one private source's influence (e.g. 20% of effective weight when five or more independent sources exist; with fewer sources shrink empirical prior toward baseline rather than pretend cap feasible), per-task/lineage sample weight, oversampled runs and correlated duplicates. Distinguish selection bias (only tried configs observed); keep protected exploration. Identify outliers in score normalization, runtime and trial counts; no automatic acceptance based on impressive accuracy. Keep source roles, protocol, version, time, declared lineage, eligibility and filtering reasons. Never overwrite old raw evidence with predicted scores. Do not send failure log content to cloud.

Withdrawal: Forge checks privacy epoch/eligibility revision before export, after export, before fit and before publishing. An in-flight candidate package built from now-withdrawn data becomes ineligible. Remove purged contributions from working export caches and rebuild derived policy from remaining eligible evidence; do not merely delete source rows while still training from stale export. Keep private lineage of package membership (opaque IDs/digests), allow identifying affected releases. Mark affected release revoked in next signed index; provide a replacement or baseline. Clients that previously downloaded a package offline cannot be guaranteed to unlearn it immediately; disclose this clearly before consent. Keep archive/access backups retention bounded and follow deletion process. Never claim individual contribution influence can be algebraically removed from arbitrary trained model. For an initial public-development-only release, avoid private-derived policy artifacts entirely until reviewed mode and deletion workflow are verified.

### 12. Cortex — actual trainable search intelligence

Cortex must be a replaceable component with a small initial implementation, not an enormous neural architecture. Its responsibility is to improve candidate selection and resource allocation, not to estimate the final accuracy of a dataset without evaluating it. Implement two policy families and an explicit baseline:

1. **Heuristic:** existing registry compatibility and routing; no historical evidence. Keep as fallback and ablation control.
2. **Empirical Cortex v1 (required pilot):** fit a grouped, regularized nearest-profile/rank table and hyperparameter priors from accepted training evidence, with local overlay. It is a learned statistical policy whose exported aggregates change as contributions change. Use Part III §6 for robust feature scaling, missingness, compatible task/metric/split/fidelity and distinct lineage support. Do not train on identical task/lineage for blind transfer. Use coarse global features only; a local private policy may separately use richer local features.
3. **Predictive Cortex v2 (implement when data support it):** candidate-conditioned quality/rank, runtime and feasibility estimators. Begin with regularized linear/ridge or shallow gradient-boosted trees and simple calibrated intervals, exported as safe declarative JSON. Compare to empirical Cortex with grouped held-out development lineages. Do not activate weakly supported v2 simply because fit succeeds. No paid APIs, mandatory GPU or unsafe serialized Python estimator downloads.

**Training inputs:** accepted immutable export snapshot, catalogue and schema versions, explicit exclusion manifest, provenance and support counts. Deduplicate before grouping. Aggregate comparable full-CV quality by task/lineage and recipe/pipeline; separately retain runtime observations by fidelity/hardware class. Unknown quality is missing, not zero. Timeouts give a lower bound on runtime; do not label timeout as a completed runtime. Use balanced grouped weighting, robust means/medians, shrinkage toward neutral rank and count of distinct supporting task lineages rather than raw trials. Limit contribution of repeated tasks. For public evidence, compare only compatible metric and protocol; for private use grouped tokens and mark unknown cross-source lineage. Do not compare raw errors across different scales. Fit preprocessing exclusively on meta-training split. Persist missingness/default behavior and OOD thresholds derived from training/validation, not external held-out test scores.

Example empirical fit algorithm (must implement and unit test):

```text
for each compatible task / input / metric / split / fidelity group:
    partition accepted evidence by independent-known lineage or scoped task token
    dedupe source events and canonical recipes within each task
    compute per-task pipeline median normalized rank and support
    retain bounded representative profiles and approved recipe candidates
    estimate robust global profile scales on training tasks
    aggregate within profile neighborhoods; shrink toward neutral with low support
    estimate runtime quantiles by pipeline, fidelity and coarse hardware class
    store only aggregate priors and bounded public-development exemplars
    select only recipe parameters from validated registry bounds
export versioned group tables + support/calibration metadata
```

For private-derived packages do not export per-task exemplars, rare profiles or a single contributor's exact best configurations; use aggregates with at least five separately authorized contributing task groups and multiple installations, suppress small cells, and assess inference/memorization risks. These thresholds are policy defaults, not formal differential privacy. Public-development-only packages may include approved public recipe exemplars. If private data cannot be adequately protected, use it only locally or exclude it from global package training. Pilot success may use public data from all three installations.

**Policy prediction** receives frozen global package, local snapshot, profile, task/split/metric, compatible registry IDs, budget and hard resource constraints. It returns ordered proposals with validated hyperparameter priors, expected rank (not claimed accuracy), uncertainty/support, estimated runtime/feasibility, and source tag (`heuristic`, `global`, `local`, `same_task`, `exploration`). Combine priors conservatively: start from existing heuristic rank, blend toward global learned prior by effective independent support, blend a compatible local prior with its own support, and preserve cold fallback. Same-task recipe candidates are a separately protected warm-start lane; never treat previous score as current independent validation. An example initial rule is `weight = min(0.6, n_eff/(n_eff+10))` for global, and a separately bounded weight for local. Tune these on development tasks only. Reserve at least 20% of non-anchor search slots for seeded exploration; retain protected specialist families, default recipes and explicit user restrictions. Slow expensive models are not rejected solely due to inaccurate predictions. New/out-of-distribution tasks shrink to baseline. Registry/feature-schema mismatch leads to compatible subset or explicit fallback, not arbitrary inference. Do not add predictions of algorithms not installed.

Integrate at the real `rank_pipelines`/shortlist/discovery parameter/Optuna enqueue paths, not as a dashboard-only score. Ensure the global package demonstrably affects real evaluated candidate order or effective warm-start params. Preserve actual fit/evaluation and verified delivery, existing metric direction, group/time constraints and user accuracy/resource objectives. Freeze global and local prior snapshots before Studio plan approval; record hashes, sequence, provider and reason codes in every run report. No remote lookup per trial. Evaluation and fixed portfolio arms ignore learned recommendations when specified. If support is too weak, report fallback and reason instead of pretending intelligence was used.

**Safe portable inference format:** `policy.json` (bounded JSON schema) with algorithm enum `empirical_v1` or supported declarative model type, group keys, feature transforms, capped aggregate profile/recipe rows, finite coefficients/trees only if supported, weights, uncertainty/support and fallback. No pickle, Joblib, executable scripts, import paths, dynamic Python expressions, arbitrary URLs, arbitrary model weights with unsafe loader, or arbitrary deserialization hooks. Implement exact feature ordering and numerical parity tests between training-side predictions and client interpreter. Model format version independently from package version. New algorithms require an app update before use; knowledge parameter updates do not. Keep small package (target <5 MB, max 20 MB compressed and 50 MB expanded), bounded inference cost, and startup without optional training libraries where practical.

Proposed interfaces (concrete names may adapt):

```python
class PolicyProvider:
    def rank(self, profile, task, candidates, budget, snapshot): ...
    def warm_recipes(self, pipeline_id, profile, task, snapshot): ...
class CortexTrainer:
    def fit(self, accepted_snapshot, exclusions, config): ...
    def evaluate(self, candidate_policy, dev_manifest, config): ...
    def export_declarative(self, candidate_policy, output_dir): ...
```

Measure paired cold vs local vs global vs local+global with identical registry/selection/budget and seeds. Demonstrate exact source attribution and changed candidate search, then measure actual validation/independent quality, compute, coverage and negative transfer. A tiny corpus can demonstrate dataflow but cannot establish statistical general superiority. Keep pilot experimental release channel separate from validated stable. If no positive transfer demonstrated yet, still deliver the functioning experimental loop, keep adaptive global policy opt-in, and show baseline fallback. Never label candidate package stable or proven merely because signature validates.

### 13. Forge — developer research and continuous improvement

Forge is a real local CLI and resumable experiment queue. It does not require Nexus to operate and can target a local emulator or real endpoint. Initially no separate desktop app or elaborate dashboard is needed. Provide readable `status` and JSON/CSV reports; integrate a lightweight developer-only status page later if helpful. Developer credentials and controls must not be exposed in end-user builds. Do not use other users' compute outside their own consented searches.

**Public data manifest:** explicit source URL/provider, dataset ID/version, license/terms, declared lineage and role (`meta_train`, `development`, `locked_evaluation`), task/input kind, label mapping, metric, split/group/time metadata, checksum of authorized TRAIN, allowed evaluation protocol and reference provenance if applicable. Cache approved public data locally. No arbitrary automatic downloads or execution of third-party scripts; dataset provider is allowlisted, bounded downloads, validate paths/checksums and archive extraction. Use existing registered benchmark tooling where present. Start with deterministic synthetic and a few accessible licensed public development tasks that cover actual supported modalities. Expand toward 10–20 diverse development lineages after the loop works. Do not reuse prior locked reference tasks as new blind evaluation. A test file is available only to evaluator, not training worker, planner, meta-router or uploader.

**Queue schema:** job_id, manifest digest, lineage, task role, arm, seed, budget, registry/source/policy digest, expected artifact paths (local), priority, status, attempts, lease owner/expiry, actual wall time, receipt digest, completion/failure reason. Unique job fingerprint over intended experiment; keep append-only attempt history. States pending/running/succeeded/failed/cancelled/interrupted. Claim atomically, heartbeat, recover stale leases only when ownership verified, resume completed tasks without rerunning unless explicit replicate. Use bounded subprocess engine and terminate process tree on stop/timeouts. Use one job at a time by default, configurable CPU threads, memory cap, max jobs/day, max total hours, sleep/battery policy and disk cap; default explicit manual run, optional developer-enabled idle/overnight mode. CPU percentage is best-effort unless enforced by tested OS limits; don't pretend thread caps equal exact percentage. No hidden always-on process. Show real running jobs, not simulated progress; actual deadline and cancellation respect existing resource logic.

**Scheduling:** deterministic priority based on gaps in coverage, weak development-only PRR, uncertainty/support of current policy, unexplored compatible families, budget. Hold out locked lineages completely from adaptive priority. Preserve some randomized exploration and balanced tasks. A failed trial is still useful resource evidence, not a reason to invent a score. Forge uses the same Core as Studio; no parallel simplified AutoML implementation. Contribute eligible training data through same projector and client, with developer source credential and public catalogue receipt. Ensure actual dataset licensing and developer authorization before adding it. Do not publish raw benchmark datasets unless license explicitly permits; public intelligence contains only appropriate derived aggregates.

**Workflow:** (1) build/import reviewed manifest; (2) enqueue bounded jobs; (3) run local engine with fixed policies/seeds/budgets; (4) retain receipts and sync eligible records; (5) retrieve vetted global snapshot with separate reader credential; (6) combine explicitly eligible local public developer evidence and global snapshot, dedup by origin; (7) train Cortex candidate; (8) run grouped meta-validation and bounded matched-budget development searches; (9) build package and internal provenance report; (10) operator approves signed release; (11) clients verify/download. Keep release step separate from training; no unattended production publication. Scheduled developer retraining may be optional via Task Scheduler/cron only with permission and documented resource cap. Do not rely on free CI to run unlimited science experiments.

Proposed CLI (implement actual help, examples and smoke scripts, adapt module names):

```bash
python -m forge.cli init --workspace ./forge-work
python -m forge.cli manifest validate --manifest ./benchmarks/dev.json
python -m forge.cli enqueue --manifest ./benchmarks/dev.json --budget 120 --seeds 2 --max-datasets 5
python -m forge.cli run --max-hours 2 --threads 2 --resume
python -m forge.cli status --json
python -m forge.cli sync --once
python -m forge.cli snapshot --out ./forge-work/snapshots/pilot
python -m forge.cli train-cortex --snapshot ./forge-work/snapshots/pilot --out ./forge-work/candidates/pilot
python -m forge.cli validate-cortex --candidate ./forge-work/candidates/pilot --manifest ./benchmarks/development.json --budget 120
python -m forge.cli package --candidate ./forge-work/candidates/pilot --channel pilot --sequence 1
python -m forge.cli publish --candidate ./forge-work/candidates/pilot --dry-run
```

CLI design: print actual status/exit codes, separate stdout JSON from stderr logs, no secrets in command arguments or output, read credentials from protected file/OS store/env configured outside git; do not log full environment. `publish` must require explicit operator approval, verify provenance/validation and privacy epoch, show destination and digest, only then use configured GitHub release token/CLI. Keep dry-run no mutation. `--max-hours` and per-dataset budgets enforced, not decorative. Provide Windows PowerShell or BAT equivalents. Add a one-command local synthetic demo that does not need a network or secrets, using Wrangler local HTTP emulator only when explicitly chosen.

### 14. Intelligence package and safe distribution

Separate releases of software and knowledge. Public GitHub release repository contains **only** signed declarative package assets, public release notes, schemas and public-safe validation summaries. The private development repository may remain private. No contribution exports, model bundles trained on private data, secrets, or operator provenance IDs in public assets. The GitHub repository name, owner and endpoint are not known until operator configures them; never hardcode fake production URL.

Use versioned immutable assets `cesr-intelligence-<channel>-<seq>.zip`, `manifest.json`, `manifest.sig` and a signed channel index `index.json` / `index.sig` (or equivalent detached signatures). Package may be a single JSON file instead of ZIP if simple. Sign exact UTF-8 manifest/index bytes using Ed25519 from a vetted library (e.g. `cryptography`); hash assets SHA-256. No custom crypto. Offline developer private signing key generated locally, passphrase/protected storage where supported, never committed, never in Worker, never shipped. Embed only trusted public key(s) in client app/config installed through trusted software path. Test key and production key separate. Require operator backup and key rotation plan; rotation trusted by existing key or trusted app update, not arbitrary downloaded public keys. HTTPS alone does not authorize a model update. Never load a pickle or execute code from release assets.

Manifest example (illustrative):

```json
{
  "format_version": 1,
  "release_sequence": 1,
  "channel": "pilot",
  "created_at": "2026-11-30T00:00:00Z",
  "expires_at": "2027-02-28T00:00:00Z",
  "min_app_version": "0.17.0",
  "max_app_version_exclusive": "0.30.0",
  "feature_schema": 1,
  "registry_digests": ["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"],
  "policy_type": "empirical_v1",
  "key_id": "operator-key-1",
  "asset": {"name": "cesr-intelligence-pilot-1.zip", "sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", "bytes": 10000},
  "validation_status": "experimental",
  "privacy_policy": 1,
  "release_notes": "Experimental empirical policy; see public validation summary."
}
```

Manifest compatibility determined by real tested app ranges, registry and schema; example values are placeholders. Signed index includes monotonic index revision, active per-channel sequence, exact manifest name/hash, revoked sequences, timestamp/expiry, key ID. Versioned release names with verified manifest hash; client retrieves signed index from configured GitHub releases channel using conditional fetch/ETag if practical. Pin permitted source host/repository; allow HTTPS redirects only to expected release asset delivery hosts, no tokens to those hosts. Validate signed index first, signature/known key/expiry/channel/version/revocations; then signed manifest and expected asset hash/size, schema and safe contents. Reject downgrade/replay (persist highest trusted index/sequence) except operator-signed rollback instruction referencing a previously trusted package; preserve high-water mark. Reject unknown keys, incompatible registry, malformed values, duplicate archive members, path traversal, symlinks, zip bombs, unbounded allocations. Download to temp, validate before activation, atomic replace active pointer, retain last two verified compatible packages with explicit rollback; running searches retain immutable old snapshot. If package expired while offline, retain last verified package only under documented offline policy and show stale status; revocation when known overrides expiry and falls back to safe prior/bundled baseline. Never disable local prediction because updates failed. Do not auto-activate pilot releases for users who did not choose pilot channel. No silent downgrade from stable to experimental.

**Release acceptance:** pilot package has real evidence and correctness/security tests, explicit experimental label and operator sign-off. Stable requires predeclared paired development validation and independent evaluation appropriate to claims, plus regression/security checks. If performance degrades, do not promote; investigate or keep baseline. If withdrawal affects release, mark revoked in signed index and issue replacement baseline or rebuilt package with fresh sequence. Package provenance ledger is private: snapshot digest, source event membership, training config/seed, software revision, evaluation receipts, approver and revocations. Publish only aggregate counts compatible with privacy policy. A signed package proves origin/integrity, not accuracy, privacy or scientific validity.

### 15. Studio integration and product experience

Preserve the existing v0.16 Studio upload/review/train/leaderboard/export experience. Add a simple `Intelligence & Privacy` panel; no redesign. Display active app/intelligence version, channel (baseline/pilot/stable), installed package date, local learning mode, global connection/consent mode, explicit join/leave and token setup, manual update, manual sync, pending/acknowledged/quarantined counts, sanitized errors, reviewable contribution preview, and deletion/withdrawal controls. Default network offline, no hidden telemetry. Label global recommendation as predicted priority, not measured score. Avoid secret token display after enrollment. Browser must call local trusted endpoints; validate settings against server allowlist; resolve file paths server side, protect immutable plan and CSRF/loopback. Do not put credentials in run plan, report or static assets. Consent and snapshot changes require new review or use frozen approved config; revocation always supersedes pending uploads.

Training report must include: local experience mode, snapshot hashes, global package sequence/type/channel, local/global support, reason/source of recommendations, planned and evaluated candidate order, actual effective parameters, counts of warm starts/reused/new, baseline/protected exploration, confirmation evidence, runtime/budget, chosen model and export verification. No raw contribution payload in shared report. Show sync outside training progress and no claims like “learned from 50 users” unless supported by distinct accepted contributor counts and safe aggregate disclosure. Evaluation workflow explicitly says evaluation doesn't contribute learning. If user has no token/network, all local capabilities work. If no compatible global prior, show heuristic fallback, not an error preventing search. Existing offline installers and update scripts must continue working. Package local dependency for signature verification with a pinned tested version or document optional safe baseline behavior; no downloading executable dependencies at runtime without normal app install procedure.

CLI equivalent for headless labs: `collective status`, `configure`, `join`, `preview`, `sync --once`, `check-update`, `install-package`, `rollback`, `withdraw`, `leave`, `local-experience inspect/purge` (adapt to existing CLI). CLI network access only on explicit command or configured mode; library calls default off. Provide help, documented exit codes, and examples. No mandatory user sign-up for local CeSR.

### 16. Setup and zero-cost deployment runbook

Codex must produce working scripts and exact tested commands, not assume operator accounts exist. Local-first proof before remote deployment. Use official Worker/D1 docs for current CLI syntax and limits; proposed commands below need verification with pinned tooling. No paid services, no automatic billing enrollment, no domain purchase. Do not ask the operator to paste any private token into chat or commit it. Operator performs login/authorization directly in terminal/browser. Use least-privilege token for deployment; Cloudflare account token distinct from runtime invitation credentials. Create secrets outside repo; `.gitignore` `.dev.vars`, credentials, local DB/export caches, signing keys, `forge-work`, user workspaces and private config. Commit sanitized templates only. Do not run production destructive commands unless operator explicitly approves and backup verified.

**Local environment:** inspect Python version/requirements, preserve existing launcher, create isolated venv and install existing tested requirements. Install Node LTS and pinned Wrangler in `nexus/`, `npm ci` (create lockfile once), `npm test`. `wrangler` development local D1, seed test-only catalogue/credentials, run real Python HTTP client against it. Use test signing key, local package directory or loopback test fixture server. One demo script starts worker subprocess, waits for bounded health, creates A/B/C temporary workspaces, runs real engine, syncs, accepts, exports, trains, signs, installs, verifies use, cleans up or retains receipts. No remote network required beyond installing dependencies. If dependencies cannot be installed, report exact blocker; do not call mocked demo full end-to-end.

**Remote operator checklist:**

1. Create free Cloudflare account and choose Workers Free, verify D1 Free/current quotas and billing settings; create a free workers.dev subdomain. Create private development GitHub repository if desired and separate public release-only repository. User supplies names/endpoints, not secrets in chat.
2. In `nexus/`, authenticate using `npx wrangler login` or scoped environment credentials. Create D1 database `npx wrangler d1 create cesr-nexus-pilot` (verify syntax), copy actual binding database ID into local deployment config; development and production IDs distinct. Apply migrations with `npx wrangler d1 migrations apply cesr-nexus-pilot --local` for testing, and `--remote` only after authorized review. Use `npx wrangler deploy` with explicit production config, verify actual deployment output and HTTPS health. Cloudflare examples in official docs; don't fabricate URL. Confirm free plan after deploy, no paid add-ons.
3. Provision per-installation invite token through operator tool, separate reader and operator credentials. Initial test accounts A/B/C and admin only; add up to 12 as needed. Revoke test/unused remote tokens. Distribute individual tokens privately; no public registration. Configure client endpoint, consent mode and release repo via local trusted settings.
4. Generate Ed25519 production key offline, backup safely, pin public key into app build/trusted config. Build pilot package from actual accepted snapshot, approve, publish signed manifest/index/assets with GitHub CLI or API using scoped authorization. Verify public download without GitHub token and signature on fresh client. Document manual publishing path if GitHub CLI unavailable. Never publish private evidence. Sign before publish, verify uploaded bytes/hash; update channel index last so clients see complete releases only.
5. Execute remote smoke with two distinct approved public development contributions, Forge export/train, signed package fetch on third fresh client. Verify exact durable receipts, accepted source counts, actual global prior use, no raw dataset transfer and graceful offline behavior. Run modest 12-client concurrency test only on owned deployment with permission and bounded traffic; capture response codes/latency, duplicates, row quota consumption and CPU-limit failures. If no remote credentials, mark these steps pending, provide precise setup instructions and local demo results.
6. Document operations: quota monitoring, pause ingestion, token rotation/revocation, consent withdrawal, moderation, accepted snapshot export, backup/restore with authorized retention, schema migration, health checks, manual release, rollback, incident response and safe shutdown. Provide `docs/DEPLOYMENT_FREE.md`, `docs/OPERATOR_RUNBOOK.md`, `docs/PRIVACY_AND_CONSENT.md`, and actual configuration examples. Include a 5-minute user join guide and developer install guide. No assumption of permanent free service or uptime; if free provider changes, offline clients and transport/repository interfaces allow migration.

**Free hosting references (consulted when writing, recheck at deployment):**

- Workers limits: https://developers.cloudflare.com/workers/platform/limits/
- Workers and D1 pricing: https://developers.cloudflare.com/workers/platform/pricing/
- D1 limits: https://developers.cloudflare.com/d1/platform/limits/
- D1 setup: https://developers.cloudflare.com/d1/get-started/
- D1 Wrangler commands: https://developers.cloudflare.com/d1/wrangler-commands/
- GitHub Releases: https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases

### 17. Test strategy and real acceptance evidence

Run existing tests before edits, preserve results and exact environment. Add tests incrementally. Do not change old assertions to hide a regression. Tests may use fake clock/transport for deterministic edge cases; final demo must use actual worker, SQLite, D1 emulator, real model evaluations and signed package. Record failed/skipped/not run independently. Use synthetic and licensed public development data with known task manifests. Never use external holdout scores to train policy.

| Area | Required tests |
|---|---|
| Core/local ledger | Part III identity, lifecycle, failure, CV-only isolation, repeat warm starts, incumbent policy, exports, old CLI/UI/update behavior |
| Projection | Unknown/nested keys, PHI-like names in input columns/exception, raw rows/path/labels/OOF leakage canary, unsafe params, nonfinite numbers, invalid fidelity, normalization ties, too few comparable candidates, protected lineage, consent revoke mid-run, pre-consent history excluded |
| Nexus contracts | Cross-language shared fixtures, body limit and parser bounds, revoked/expired/wrong role tokens, tenant isolation, immutable id conflict, identical retry after commit, concurrent writes/quota, invalid registry/catalogue, prepared SQL injection tests, receipt transaction rollback, moderation and accepted-only export |
| Sync | No network offline/receive-only upload/audit, timeout after commit, 429/503 Retry-After, restart/lease, queue cap, 401 pause, reject not infinite retry, revocation cancels, consent changes, stale scope replay blocked, training continues on cloud failure |
| Privacy | Own scope withdrawal only, delete payload and tombstone, export abort on eligibility change, Forge stale snapshot invalidation, deletion from caches, affected release revocation, no secret in git/log/report/package, no claim of perfect anonymity |
| Cortex | Fit on accepted actual data, grouped task/lineage splitting, same-task and locked lineage exclusion, duplicate suppression, private minimum support, shrinkage and OOD fallback, ranking/param effect, cold fallback, declarative inference parity, unsupported schema and malicious package rejection |
| Forge | Resumable jobs/leases, duplicate job key, cancellation/resource limits, manifest/license/role checks, TRAIN-only fit, locked test inaccessible, source dedupe, snapshot and package provenance, no automatic publish, dry-run no mutation |
| Package | Signature tamper, digest mismatch, wrong key, stale/replay, explicit signed rollback, known revocation, invalid schema, archive traversal/size, atomic install/interruption, old package remains usable, pin snapshot per run, no arbitrary code execution |
| Studio | Existing UI flow, mode/consent defaults, no browser credential leak, immutable plan, status/preview/sync/update/withdrawal, working offline and no token, real exported bundle inference |
| Load | Local 12 isolated clients submit realistic small batches with concurrent duplicate retries, no lost/double receipts, within caps; remote bounded confirmation only with permission; measure actual error rate, p50/p95 latency, D1 reads/writes and CPU-limit errors; no untested performance claims |

**Pilot end-to-end test (mandatory):**

- Create three separate temporary app workspaces and distinct credentials, A developer and B authorized researcher using approved public-development tasks. C has empty local DB and no contribution token (receive-only). Create a fourth offline control if useful. All tasks are lineage-disjoint for transfer claim; design A/B tasks with related structure and enough comparable candidates for actual quality priors. Use actual registry models and modest deterministic budgets, not fake scores. A/B real bounded engine fits produce verified exports and eligible local trial events. A separate test may exercise private projection with synthetic data only.
- Project and upload approved metadata from A and B into the actual Wrangler-emulated Nexus API. Verify server sees two distinct installation IDs and approved batches, no raw rows/names/paths or prediction artifacts, idempotent replay, moderation. Use Forge to export accepted snapshot and fit a real empirical Cortex policy from those observations. Show concrete source-support counts, actual model parameters or aggregates and reproducible digests; no manually authored policy masquerading as trained one.
- Use local package signing/release fixture to make candidate sequence 1 available. C downloads or imports through same verifier (HTTP fixture for update path), checks signature and activates authorized pilot. Run C's real Core on distinct unseen development task with global enabled and again cold with identical budget, task splits, seeds and registry. Record actual candidate order, warm parameters, evaluated trials, scores, wall time, fallback, exported model inference. Assert at least one traceable decision changes due to accepted global evidence in a suitable fixture; no assertion that test accuracy magically increases. Also verify a deliberately unrelated/OOD task falls back. If supported fixture never changes routing, investigate implementation, support thresholds and data choice, do not fake trace.
- Revoke/withdraw B, verify stale snapshot can't publish, rebuild policy with new sequence from remaining eligible sources, sign updated index and verify C honors revocation/fallback. Simulate network outage and quota 429; C and A can still train/export and A queues eligible contributions. Corrupt package and prove existing trusted package stays active. Restart client and emulator and prove queue/idempotency durability.
- Run a bounded separate locked train/seal/evaluate experiment or equivalent leakage test using existing audit harness. Confirm no new local/global learning records or mutable prior changes. For scientific claim of literature parity, use fresh registered independent tasks and Part III protocol; pilot development comparison alone is not proof.
- Produce `reports/collective_pilot/` containing environment and commit, commands, A/B/C run receipts, sanitized wire fixtures, schema/version/digest evidence, moderation/export counts, package manifest/signature verification receipt, C policy decision diffs, real timings and scores, test results and explicit blockers. Do not store real secrets or private payloads in report. For remote run include actual endpoint only if configured and permission granted, and no live tokens. Include a concise demonstration script and manual user walkthrough.

### 18. Milestones and exit gates — updated implementation order

Prioritize the **complete working loop** over advanced optimization. These are sequential checkpoints, not six independent projects. Keep each tested. Do not skip the integrated proof to add more model families.

| Gate | Required working outcome | Must not block on |
|---|---|---|
| M0 Baseline | Repo inspection, test results, real bounded v0.16/current baseline, existing audit/packaging conventions recorded | Large literature study |
| M1 Local Core | SQLite trial evidence, compatible neighbor prior and warm recipes, Studio/CLI integration, exports, consent-safe projection; preserve incumbent where comparable | Full exact optimizer state / multi-fidelity |
| M2 Nexus | Local D1 Worker service, invite auth, schema validation, outbox, offline/retry, moderation/export/deletion, 2 independent clients | Production cloud credentials |
| M3 Cortex + Forge | Real Forge queue, accepted snapshot import, empirical fit, actual routing hook, safe signed package, fresh installation use | Large neural model or large benchmark corpus |
| M4 Integrated pilot | Real A/B/C proof, withdrawal/revocation/offline/load tests, existing Studio and Windows packaging, operator docs, experimental package channel | Stable scientific superiority claim |
| M5 Remote pilot | Free Worker/D1 deploy and GitHub release after user authorization; live client/Forge demonstration; 5–12 user invitation procedure | Paid infrastructure; remote steps may remain explicitly pending only if credentials/approval unavailable |
| M6 Performance improvements | Part III adaptive multi-fidelity search, selection confirmation and ensembles, learned v2 and evidence seeding, reference regret diagnosis | Premature expansion of cloud service |
| M7 Scientific release | Matched-budget ablations, fresh independent evaluation, report PRR and failures, stable promotion only if supported | Marketing deadline or desired claim |

M0–M4 are the minimum working product Codex should implement now; M5 deploy when operator authorizes. M6 is part of intended product evolution and should be pursued after the pilot works, not forgotten. Aim to implement the highest-value selection/search fixes as soon as the vertical slice is stable, measure equal budgets, keep flags. Full exact resume, learned regression models, compositional evolution and larger corpus are explicitly later unless already implemented. Do not falsely label them working. A pilot may use the existing coverage-first engine with actual Cortex-guided ranking and warm starts. If incumbent preservation requires compatible checkpoints not yet supported, implement safe warm-remeasurement and report limits. The final research objective remains performance within 5% of credible comparable literature, ideally better, with proposed long-term targets of Part III; no arbitrary guarantee. The MVP can be operational while scientific objectives are unmet, provided claims and channel are honest.

**Minimum pilot engineering acceptance checklist:**

- Existing supported training/export/prediction flow works offline without account or token; older bundle/update migration remains functional.
- Real eligible trial evidence persists locally, survives interruption, and is usable in later runs; no evaluation/test writes.
- A/B distinct installations upload authorized training-only records, receive real receipts, duplicates not counted, forbidden fields rejected, quota/outage cannot prevent normal search.
- Forge consumes accepted evidence from both, not local mocks, generates actual fitted empirical policy and signed safe artifact. Fresh C verifies and uses its global prior in real search; cold control differs in at least one traceable decision on designed compatible task, with both actual outcomes recorded.
- Opt-out/withdrawal, stale snapshot checks, package revocation, malformed signature/schema and offline fallback are tested. No raw dataset, model, predictions or identifiable metadata leaves client via contribution protocol; privacy limitations disclosed.
- 12-client bounded local concurrency workload has no duplicate accepted batch or silent failure, all retryable failures surfaced, measured actual latency/resource/rows; remote separately if authorized. No guaranteed concurrency/uptime claim from emulator alone.
- No paid service or billing configuration enabled; free account setup and exact deploy steps documented; local pilot available without accounts.
- Deliver runnable release following existing package/updater conventions plus tests/reports and honest unfinished items. If Windows artifact is built on Linux only, state platform testing limitation. Do not call local demo remote deployment.

### 19. Final handoff and ongoing developer operations

Deliver source branch/commits, full runnable application release and updater where existing packaging permits; `nexus` source and migrations, `forge` CLI, Cortex safe package builder/reader, sample test package and nonsecret fixtures, demo scripts, docs, dependency locks and license notices. Include `docs/ARCHITECTURE_COLLECTIVE.md`, `docs/IMPLEMENTATION_STATUS.md`, `docs/DEPLOYMENT_FREE.md`, `docs/OPERATOR_RUNBOOK.md`, `docs/PRIVACY_AND_CONSENT.md`, `docs/USER_QUICKSTART.md`, validation report and benchmark manifest. Public vs private artifacts clearly marked. Do not package test private signing key as trusted production key. Keep existing launcher, no mandatory Node for normal client. Provide clean checkout commands and expected environment. Record actual tests and receipts, no fake numbers. Do not expose actual credentials in output. Provide release checklist and precise commands for rerunning demo and updating global intelligence.

Once deployed, normal routine: invite user → user explicitly chooses public data contribution or receive only → local searches → asynchronous sync → operator periodically reviews batches → Forge exports accepted snapshot → trains/validates candidate → explicit approval → signed release → other clients obtain updated knowledge. If no new accepted evidence, avoid wasteful retraining; periodic retrain trigger based on new independent support and development coverage, not raw event count. A daily/weekly local run is optional and authorized. Roll back on negative transfer or privacy issue. Archive only consent-permitted evidence; don't assume D1 is permanent storage. At 5–12 people, a manual moderation and release process is intentional, easily changed later. The core boundaries allow larger databases, authentication, more Forge workers or a different release provider without altering user predictive model APIs.

**Required final report format:**

```text
Source revision / app and protocol versions:
Milestones complete / partial / blocked:
Runnable commands and artifact paths (verified):
Actual tests: passed / failed / skipped / not run:
Actual A/B/C receipt counts and distinct contributors:
Cortex fit evidence, package hashes and client verification:
Real cold/global decision traces, validation results, runtime, exports:
Leakage, privacy, opt-out/withdrawal and package-security tests:
12-client load results and actual limits observed:
Remote deployment status, authorized endpoint if deployed:
Free-plan confirmation / paid services (none expected):
Compatibility and migration results:
Remaining performance/regret targets and negative transfer:
Known limitations, failed tests and precise next steps:
```

Do not substitute a long explanation for the working implementation. The product is considered operational only when training evidence can flow from independent installations into accepted central experience, back out as verified intelligence, and into real local candidate discovery, with privacy and offline safeguards intact. Scientific improvement must then be established by evidence.

---

## Part III — Repository-specific adaptive search implementation (incorporated prior specification)

The following earlier specification is included in full so this master document is self-contained. Its local technical requirements remain applicable, subject to the updated scope, privacy modes, milestone order, and precedence in Part I §1. References to future global sharing and blanket no-network rules in the embedded document are superseded by the explicit opt-in protocol in Part II. Its numerical targets are research objectives, not pilot release guarantees. Its old version schedule is historical planning, not a conflicting instruction to delay the global pilot. Use its verified v0.16 anchors as a starting point and re-inspect the actual working branch.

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
