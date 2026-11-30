# CeSR v0.15 audit guide

This guide explains what the backend audits measure, how to run them, and how to interpret the release evidence. It is documentation of the registered methods, not a statement that the pending experiments have passed their accuracy targets.

## The three questions

CeSR's accuracy requirement is that its TRAIN-only choice should match or exceed the published reference on the declared evaluation protocol. A catalogue containing the reference architecture does not establish that requirement. The audits separate three questions:

1. **Candidate capability:** Did any completely trained pipeline in the tested portfolio reach the reference?
2. **Search opportunity:** Did the ordinary search actually attempt and complete that competitive recipe?
3. **Selection:** Did the TRAIN-CV decision choose a competitive candidate from the models that completed?

An unsuccessful search can fail at more than one stage. A timeout does not prove that the interrupted model would have won. An untried method has unknown predictive performance.

## Release studies and their scope

The authoritative settings, data hashes, source hashes, environment, and run identities are in each study's `protocol.json`. The v0.15 release registered these studies before training:

| Study directory | Registered work | Main comparison |
|---|---|---|
| `reports/v15_validation/primary` | Seven public datasets, one coverage-first run per task, seed 42 | Seven-task strict reference match-or-beat rate |
| `reports/v15_validation/diagnostics` | CricketX, WindTurbinePower, and NaturalGasPricesSentiment; four variants per task, seed 42 | Legacy allocation versus coverage-first allocation; bounded fixed portfolio; isolated reference architecture |
| `reports/v15_validation/wind_budget` | WindTurbinePower at 120 and 600 seconds, seed 42 | A longer shared time allowance with the other declared trial settings held fixed |

There are 21 registered fits in total. This is **not 21 independent benchmark datasets**.

### Actual registered limits

| Variant | Shared search time | Per-trial timeout | Maximum configurations | Folds |
|---|---:|---:|---:|---:|
| Primary coverage-first | 120 s | 60 s | 40 | 3 |
| Diagnostic legacy allocation | 120 s | 60 s | 40 | 3 |
| Diagnostic coverage-first | 120 s | 60 s | 40 | 3 |
| Diagnostic fixed portfolio | 360 s | 350 s | 30 | 3 |
| Diagnostic reference architecture | 360 s | 350 s | 30 | 3 |
| Wind short budget | 120 s | 180 s | 200 | 3 |
| Wind extended budget | 600 s | 180 s | 200 | 3 |

The per-trial timeout is always bounded by the remaining shared budget. In particular, a 180-second configured trial limit does not let a trial exceed a 120-second shared search allowance.

The diagnostic fixed portfolio has a 350-second per-trial ceiling in the actual frozen protocol. Its 360-second total allowance cannot guarantee that every requested model will complete. The correct description is a **bounded fixed-portfolio audit**, with completion and failure counts reported, rather than an exhaustive evaluation.

All studies declare at most two simultaneous runs. Each numerical trial requests one worker thread and a 3,072 MiB process-tree memory allowance. The global orchestration protocol requires every study to seal before any study begins TEST evaluation. That global barrier is an additional coordination rule; the audit module also enforces the barrier within each individual study.

### Evidence classification

The seven public datasets and their official TEST outcomes were already exposed during earlier CeSR development. All current results therefore remain **development re-evaluations**. The model-selection code receives TRAIN data only, but that does not make the datasets new, blind research evidence.

The primary and diagnostic coverage-first runs for CricketX, Wind, and Gas reuse the same data, seed, and declared search settings. They are repeated executions under operational time limits. They are not independent tasks, new training-sample replications, or additional seed repetitions.

The diagnostic `legacy` variant uses the v0.15 implementation and registry with the legacy allocation policy. It is **not a reconstruction of the complete v0.14 software, environment, tolerance policy, or historical runtime conditions**. It supports a same-version policy comparison. Historical v0.13/v0.14 scores can still be displayed as context, with their differing compute and model policies made explicit.

## Frozen evaluation boundary

The workflow is:

1. **Register.** Freeze every dataset, variant, seed, candidate restriction, metric, resource setting, source identity, and environment. TEST SHA-256 values come from existing provenance. Registration does not open TEST files.
2. **Train.** Load only the registered TRAIN file. Use one declared validation strategy and metric. Fit, validate, serialize, and retain completed candidates. Record successful and failed outcomes.
3. **Seal.** Require a terminal outcome for every registered run. Hash the training receipts and their saved artifacts.
4. **Evaluate.** Verify the source, environment, seal, and model artifacts before opening TEST. Score the frozen selected model and retained candidates. Do not retrain, retune, retry a failed fit, or replace the selected model after observing TEST.
5. **Report.** Keep the selected model's outcome separate from the best retrospectively observed candidate. Preserve failed attempts in the declared denominator.

The source freeze covers training/import dependencies and the runner. It deliberately excludes the `paretosignal/studio/` UI package, which the benchmark training path does not import. Styling or interface fixes therefore do not invalidate the training-source identity. Changes to frozen backend code, its dependency versions, or the registered plan do invalidate it.

These checks prevent accidental protocol changes. They are not an operating-system security boundary against deliberately reading files from another program.

## Running an audit

Run commands from the project folder using the existing CeSR Python environment. Use a new output directory for a new registered experiment. The release study directories contain frozen evidence and should not be overwritten.

### Public task preset

```bash
python scripts/audit_v15.py public-plan --output reports/my_audit --datasets CricketX WindTurbinePower NaturalGasPricesSentiment --budgets 120 --policies legacy coverage_first --with-portfolio --with-reference --portfolio-budget 600
python scripts/audit_v15.py train --output reports/my_audit
python scripts/audit_v15.py seal --output reports/my_audit
python scripts/audit_v15.py evaluate --output reports/my_audit
```

This example registers a **new experiment with its own default limits**. It does not recreate every custom setting in the release studies. For exact release settings, start from the corresponding protocol's documented configuration and register a new output directory in the intended environment.

The ordinary `train` command is serial. An external coordinator can call `train_registered(output, run_ids=[unique_run_id])` in separate processes. Declare `max_concurrent_runs` before registration and obey that limit. Every concurrent process must receive a different registered run ID. Wait for all processes to finish before sealing.

A run that was started but interrupted cannot silently restart. After verifying that its worker has stopped, record it as a failed attempt:

```bash
python scripts/audit_v15.py close-interrupted --output reports/my_audit --run-id THE_REGISTERED_RUN_ID
```

This does not train a replacement. The failure remains part of the study.

### Custom labelled data and references

Use `register --config CONFIG.json --output NEW_DIRECTORY` for a custom predeclared study. A configuration contains:

- Dataset names, task types, input types, metric, and validation strategy.
- TRAIN and TEST paths with provenance hashes.
- Target, feature, group, time, and gap information where relevant.
- The dataset's evidence class and the declared independent evaluation unit.
- Optional publication score, method names, source, and explicit reference recipes.
- Variants with search settings and any fixed candidate portfolio.
- Training seeds, randomized run-order seed, and concurrency ceiling.

A fixed recipe may supply `candidate_parameters` keyed by its exact registry pipeline ID. The registry rejects unknown parameter names. Missing optional implementations are recorded; they are never replaced by another algorithm while keeping the reference name.

For a scriptable workflow, the functions are in `paretosignal.automl.audit_protocol`: `register`, `train_registered`, `seal`, `evaluate_registered`, and `public_config`.

### Inspect an ordinary saved run

```bash
python scripts/audit_v15.py inspect --bundle PATH_TO_MODEL_BUNDLE --output reports/run_audit.json
```

This uses the existing report, search trace, and routing information. It does not fit models or create independent TEST evidence.

## What the run audit fields mean

| Field | Meaning |
|---|---|
| `coverage.registered` | Pipeline templates for this task/input type; not distinct inventions |
| `coverage.available` | Installed and compatible candidates for the run |
| `coverage.attempted` | Distinct pipeline IDs appearing in the trace, including an explicitly recorded unavailable request |
| `coverage.full_cv_unique` | Distinct pipelines with full-fidelity CV and successful export evidence |
| `coverage.full_cv_configurations` | Full evaluations including repeated parameter settings of the same pipeline |
| `coverage.shortlist_never_attempted` | Shortlisted IDs with no trial record |
| `budget.stopping_reason` | Recorded reason for stopping, or a clearly marked inference for older reports |
| `budget.unused_s` | Unused engine search allowance, not an exact end-to-end deadline guarantee |
| `selection.loss_gap_to_best_completed_cv` | Difference from the best completed feasible CV score under the declared objective |
| `selection.fold_score_range` | Observed range across CV folds; explicitly **not a confidence interval** |
| `reference_coverage` | Adapter/dependency/recipe evidence; availability is distinct from reproduction |

An unavailable candidate can have a trace record without any fitting. When reporting actual fits, exclude `status="unavailable"` entries. Use completed counts and the candidate manifest when describing trained models.

Engine elapsed time and the complete harness fit/export wall time have different scopes. The training receipt's `wall_s` includes work surrounding the engine, such as report and bundle writing. Summed run wall times are not the same as total elapsed orchestration time when two runs overlap.

## Model delivery versus reference reproduction

A run can produce a usable baseline even if the requested reference architecture times out. That is a successful model export and an unsuccessful reference experiment.

| Situation | Model delivery | Reference completion | Main reproduction score |
|---|---|---|---|
| Training fails entirely | Failed | False | `null` |
| Only a baseline finishes | Complete | False | `null`; reference target not reached |
| Requested reference finishes, baseline wins ordinary CV selection | Complete | True | Score of the separate, TRAIN-CV-frozen reference candidate |
| Requested reference finishes and is delivered | Complete | True | Score of that frozen reference candidate |

Use these fields together:

- `model_delivery_status`: whether a fitted model was exported.
- `reference_completed`: whether an explicitly requested reference recipe completed training.
- `reference_status`: training/evaluation status of that reference experiment.
- `delivered_pipeline`: the unchanged ordinary TRAIN-CV model choice.
- `evaluated_pipeline`: the model associated with the reported score.
- `score_source`: either `frozen_delivered_model` or `frozen_requested_reference_candidate`.

For a reference variant, the candidate is chosen among completed requested reference recipes using TRAIN CV and frozen in the training receipt. TEST never determines that choice. Reference variants are reference-informed and must be reported separately from blind search variants.

### Publication recipe fidelity

The supplied public reference configurations use **`reference_architecture_defaults`**. For example, the FreshPRINCE adapter supplies the TSFresh-plus-Rotation-Forest architecture, but its existence alone does not verify every preprocessing detail, hyperparameter, seed procedure, and software version in the original publication.

Accordingly, the release audit does not claim exact reproduction of a publication recipe merely because the architecture runs or reaches its point score. `published_recipe_reproduced` remains false for these experiments. A future verified recipe study should document the original configuration and its source before registering the experiment.

## Strict reference results and denominators

The point comparison uses the declared metric's direction. Higher accuracy is better; lower RMSE is better. A numerical roundoff allowance of `1e-12` is used, not a practical accuracy-equivalence margin.

A target is counted as reached only when a finite, eligible evaluation score matches or improves on it. A training failure, evaluation failure, or incomplete reference remains a miss in the predeclared target denominator.

For example, seven declared tasks remain a seven-task denominator even if only six produce successful evaluations. Do not report "four out of six" after dropping a failed task. Reference-reproduction variants have their own denominator and cannot increase the blind search success count.

A publication point is not a distribution of outcomes. Without paired published predictions or repeated training outcomes, reaching a point does not establish statistical equivalence or superiority. The archived targets also identify the best published method retrospectively across many candidates; that comparator has an information advantage over a model chosen using TRAIN CV alone.

## Selector regret and the retrospective best candidate

For a fixed dataset and metric, convert the score to loss so smaller is always better. Loss is RMSE for RMSE, and negative accuracy for accuracy. Let:

- `m` be the model selected using TRAIN CV.
- `S` be the successfully evaluated, frozen candidates from that search, including `m`.
- `C` be a larger, fixed audit pool containing `S`.
- `R` be the published reference loss.

The selected model's loss gap can be written as:

```text
L(m) - R = [min(C) - R] + [min(S) - min(C)] + [L(m) - min(S)]
```

The terms describe, respectively:

1. The best tested pool's remaining gap to the reference.
2. The smaller search pool's gap to the larger tested pool.
3. The delivered choice's gap to its best completed candidate.

This is an accounting identity over the same frozen evaluation examples. It is **not a causal proof** that a missing architecture, a scheduler change, or extra compute alone caused each gap. The first term can be negative if the audit pool contains a model better than the reference. The other terms are nonnegative only when the stated pool inclusion and common feasibility rules hold.

The implemented `selector_regret` reports the third term within the retained finite pool. It is retrospective: choosing the best TEST candidate would use information unavailable to the original selector. Never deploy that diagnostic winner as though CeSR selected it blindly.

The score list includes the selected model and retained candidate entries; the retained copy of the selected configuration can therefore appear twice. `evaluated_candidates` counts score entries, not distinct trained algorithms. Use manifest records or distinct pipeline/configuration identities for those counts. Duplication does not change the minimum score or the regret value.

Use `feasible_selector_regret` when latency, model-size, or other feasibility constraints matter. An accurate but inadmissible model is not an available deployment alternative under those constraints.

### How to read the diagnosis labels

- **Selected model reached reference:** a point target was met by the frozen TRAIN-only choice.
- **Completed candidate reached reference but selection missed:** a competitive model existed among completed candidates, but TRAIN CV selected another.
- **Competitive candidate found in another registered run:** a different policy, budget, or prescribed recipe found a competitive candidate. This supports further allocation/training investigation; it does not isolate one cause.
- **Tested portfolio has not demonstrated reference parity:** no scored candidate in this finite audit pool reached the point. This does not establish that parity is impossible or that the entire model family lacks capability.

Failures or unfinished candidates restrict the pool. A bounded portfolio cannot be described as an oracle over all possible models or hyperparameters.

## Error analysis and uncertainty

Classification diagnostics include correct/error totals, confusion matrices, per-class recall and precision, and example row indices. Regression diagnostics include RMSE, MAE, R², signed bias, absolute errors, worst-decile squared-error concentration, and targets outside the training target range.

A large residual or an out-of-range target localizes an error. It does not by itself explain the failure mechanism. Exact TRAIN/TEST overlap is a concern about independence; zero exact matches cannot rule out related subjects, near duplicates, or temporal leakage.

The public release protocols set `evaluation_unit="unspecified"`. They therefore do not receive an IID-row bootstrap confidence interval. This avoids silently treating correlated signal examples as independent observations.

The audit supports a Wilson accuracy interval and a paired row bootstrap only when the caller explicitly declares independent evaluation rows. These intervals are conditional on the frozen models and evaluation examples. They do not quantify uncertainty across model-training samples, dataset families, or publication procedures.

## Cold starts, warm caches, and concurrency

The registered protocol does not reset backend compilation or import caches between runs. Each bounded training worker still has startup costs. A later run can benefit from compiled code or warmed caches established earlier. Job order is randomized and recorded, but this does not make cold and warm conditions equivalent.

Two simultaneous runs can also compete for CPU, memory bandwidth, and filesystem resources. The recorded thread limits and wall times help describe these conditions; they do not eliminate resource contention.

Consequently:

- Treat a deadline miss as an observed runtime outcome under these conditions.
- Do not interpret one warm-versus-cold difference as a general algorithmic speedup.
- Do not infer that a fixed-seed time-limited search must produce identical candidate coverage in separate executions.
- Interpret the Wind 120/600-second comparison as one registered operational budget comparison. It does not establish a monotonic accuracy curve or a universal sufficient budget.
- Separate training success, search coverage, selection accuracy, and runtime evidence in the final conclusions.

The next stronger predictive study should withhold new dataset families from development, predeclare suitable repetitions and resource conditions, and preserve the same TRAIN-only selection boundary.

## Evidence files

| File | Purpose |
|---|---|
| `protocol.json` | Registered task, variant, seed, metric, source, environment, and data identities |
| `runs/<run_id>/training_started.json` | Exclusive start receipt |
| `runs/<run_id>/training_receipt.json` | Terminal fit outcome, model/reference status, timing, and artifact hashes |
| `runs/<run_id>/events.jsonl` | Actual progress events from training |
| `runs/<run_id>/search_audit.json` | Coverage, stopping, validation, and reference diagnostics |
| `runs/<run_id>/bundle/candidates/manifest.json` | Retained full-CV candidate identities, parameters, model hashes, and OOF artifacts |
| `seal.json` | Frozen identities for every terminal training outcome |
| `evaluation_started.json` | Boundary marker tied to the training seal |
| `runs/<run_id>/evaluation.json` | Frozen selected/reference and retained-candidate scores and errors |
| `runs/<run_id>/selected_predictions.csv` | Predictions corresponding to `score_source`; for reproduction runs this may be the frozen reference candidate |
| `runs/<run_id>/candidate-<trial>-predictions.csv` | Individual retained candidate predictions |
| `summary.json` | Failure-inclusive point results and retrospective diagnoses |
| `SUMMARY.md` | Readable summary of the same evidence |

Use the original dataset/reference provenance archived under `reports/v13_fresh/sources/` when checking publication point targets and official split identities. These reference values are reporting inputs and do not enter the training objective.
