# Local Cortex research on real datasets

Forge can fit an explicitly local empirical Cortex policy from full training-CV
evidence on tabular classification and regression tasks, including group-aware tasks. This
is a development experiment, not the learned Cortex activation path or a Nexus
release. It cannot replace or publish the signed pilot. The local package uses a
fresh ephemeral signing key; the public key and policy remain in the output
folder. Deleting that folder or losing it means repeating the experiment, not
recovering a production key.

## Prepare training evidence

Create a separate training-only NPZ per declared dataset lineage, containing
numeric `X`, labels `y`, and, for group validation, a one-dimensional `groups`
array aligned to the rows. Object arrays are not accepted. Train CeSR with
`experience_mode='read_write'`, the intended metric, split, fold count and a
declared `lineage_id`. Record successful full-CV candidates in the local ledger;
failed, partial-fidelity and test outcomes are not eligible. Use independent
lineages where possible; repeating a search does not create new source support.

Prepare a UTF-8 manifest with the following shape (use absolute paths and actual
SHA-256 values). The `frame_columns` flag tells the verifier whether the
original training input was a DataFrame with `feature_names` saved in the NPZ.
For regression, set `task` to `regression` and the metric to `rmse`, `mae`,
or `r2`. Symbolic trial evidence is accepted only for bounded, recognized
local recipes that completed all folds and a verified export. It is not a
license to trust arbitrary equation strings or to ingest TEST outcomes.

```json
{"format":1,"sources":[{
  "lineage":"example.family",
  "dataset_path":"C:/data/train.npz","dataset_sha256":"<SHA256>",
  "ledger_path":"C:/data/experience.sqlite3","ledger_sha256":"<SHA256>",
  "task":"classification","metric":"balanced_accuracy","split":"group","folds":3,
  "source_url":"https://example.org/dataset","license_url":"https://example.org/license",
  "frame_columns":false
}]}
```

Run `python -m forge.cli train-local-cortex --manifest PATH --out NEW_DIRECTORY`.
`--exclude-lineage` can be repeated. In the local dashboard, use **Build a local
Cortex research policy** with the same manifest and a new name; **Check policy**
shows the output folder. Forge checks file hashes, the dataset
fingerprint and declared lineage against the ledger, the metric and fold count,
and recomputes group-aware CV splits using each run's recorded seed. It fits
relative candidate ranks from complete full-resource training-CV portfolios. It
does not read or use independent test results. Paths, full evidence and resulting
policy remain local; source and license URLs are declarations, not proof of
permission or absence of dataset relationships.

## Run a sealed comparison

The existing study protocol accepts `local_research_policy` with `package` and
`keys` paths and a `use_cortex: true` blind-search variant. The benchmark CLI
also accepts `--research-cortex-package` and `--research-cortex-keys`, mutually
exclusive with the published pilot options. In the local dashboard, provide the
package and keys and select **Use a local research Cortex package**. Registration freezes both files and
excludes evaluation lineages from the policy. It rejects a policy containing an
exact evaluation-training fingerprint under a different declared lineage. Check
each receipt's `global_intelligence` field: an incompatible metric, split, fold
count or profile may mean that no prior was applied. Hold test data until all
models and results of failed fits have been sealed.

## Compare the source-validated router

Forge's **Compare source-validated Cortex** option, or
`--validated-research-cortex`, adds a separate experimental arm when a verified
local research package is provided. For each candidate, it requires at least
five compatible declared source lineages, a nearby dataset profile, and
leave-one-lineage-out rank predictions whose mean squared error is at least
10% below a leave-one-out mean baseline. It retains up to six protected
anchors and uses a bounded priority adjustment. The prior abstains when these
checks fail; the receipt records accepted candidates and their gate scores.
Lineage independence is declared, not proven, and passing this gate is not
evidence that the policy improves unseen tasks. Failed and untried model
evidence is still not modeled. Older policies remain available for comparison.

## Compare the experimental learned router

The local dashboard's **Compare experimental learned Cortex** option adds a
fourth arm to the cold, neighbor, and current empirical Cortex arms. Supply a
local research package and its trusted keys, and select **Use a local research
Cortex package** first. The equivalent `benchmark-register` option is
`--learned-research-cortex`. Existing studies and the empirical policy remain
unchanged when it is not selected. Results and support appear in **Check study**
after evaluation. Each arm uses the same declared limits and folds, though
runtime and the number of finished trials can differ.

The research arm fits a regularized per-pipeline rank predictor from the signed
training-CV evidence after excluding the evaluation lineages. It uses binned
dataset size, feature count, missingness and imbalance. It requires at least
three compatible independent declared lineages per pipeline; otherwise it
abstains. When evidence is available, two protected starting models and an
exploration reserve remain, while more search slots can follow the learned
ranking. The predictor does not transfer hyperparameters, is retrained from
the frozen local package for each query, and is not a production promotion.
The version 2 local research policy supports grouped and IID tabular regression,
including bounded sparse-equation, equation-network and PySR recipe evidence.
Version 3 additionally accepts exact, reviewed local defaults for histogram
gradient boosting, RBF SVM/SVR, and gradient boosting where the public
catalogue has a different parameter schema. Versions 1 and 2 remain loadable.
These local recipe rules do not expand the public Nexus catalogue. A learned policy still
requires three compatible source lineages per candidate before it can guide a
search, and deliberately does not transfer historical parameter values.

Regression studies now compare a compatible sparse equation with other model
families when symbolic search is enabled. `symbolic='auto'` is bounded and may
exclude expensive equation backends or high-dimensional tasks; `symbolic='on'`
permits the optional backends subject to installation and compatibility. A
trial can still time out and no equation is guaranteed to win. Equation and ML
models are selected on the same training folds; use held-out data to evaluate.
Classification (including apnea detection) does not currently have a symbolic
classifier. Equations should also be checked for domain validity and behavior
outside the training range.

The current ranker inherits the existing evidence's candidate-selection bias:
untried and failed models are not negative examples. Future improvements should
add randomized, cost-aware exploration and honest timeout handling; more diverse
real regression and equation provenance; stronger model families; appropriate
ensembles; more diverse source families; and held-out family promotion gates
with versioned rollback. Avoid training on a held-out evaluation set or
reporting repeated experiments on it as a fresh independent test.

These checks do not establish that labels, subjects, data collection, licenses
or related lineages were declared correctly. Do not use protected test outcomes
to fit a policy, infer independent-patient generalization from recording IDs, or
share private artifacts without authorization. A local experiment does not
provide a promotion workflow or approval to publish. Existing pilot signatures,
keyrings and activation gates are separate and remain in force.

## Grouped ECG development sources

The local ECG expansion uses [MIT-BIH AF](https://physionet.org/content/afdb/1.0.0/),
the [Long-Term AF Database](https://physionet.org/content/ltafdb/1.0.0/), and
previously acquired [normal-sinus](https://physionet.org/content/nsr2db/1.0.0/)
and [heart-failure](https://physionet.org/content/chf2db/1.0.0/) RR annotations.
PhysioNet identifies the open-data license and citations on each dataset page;
the Long-Term AF reference annotations were contributed by MEDICALgorithmics
Ltd. The MIT-BIH AF beat detections are unaudited.

The expansion uses record groups, stable rhythm labels, trailing RR features,
and a separate future-minute heart-rate target. AF and future-heart-rate tasks
from one cohort share subjects and must never be counted as independent source
cohorts. Cross-database subject overlap cannot be ruled out, and these tasks do
not provide apnea labels. The scripts `acquire_grouped_ecg_sources.py`,
`prepare_grouped_ecg_expansion.py`, `train_grouped_ecg_cortex.py`, and
`run_ecg_cortex_expansion_study.py` record hashes and explicit training/sealing
phases. Their generated files are local and ignored by Git. The completed
experiment's report and machine-readable receipts are under
`.local-validation/cortex-ecg-expansion-20261203/`; they are development
evidence, not an independent clinical evaluation or a production promotion.

The later sleep-ECG extension adds the
[MIT-BIH Polysomnographic Database](https://physionet.org/content/slpdb/1.0.0/)
and eight selected records from the [UCD Sleep Apnea Database](https://physionet.org/content/ucddb/1.0.0/).
SLP recordings `01a`/`01b` and `02a`/`02b` are grouped by subject; SLP 41 and
45 are excluded because apnea annotations are unavailable. UCD ECG beat
detections are machine-generated and not independently validated. Their event
definitions differ from each other and from Apnea-ECG. An RR duplicate screen
is only an exact-sequence check and cannot establish subject independence.
The local `cortex-sleep-ecg-20261203` workspace records source hashes, labels,
portfolio receipts, and a two-seed comparison; it is not a clinical study.

The follow-up `cortex-fresh-ucd-20261203` study compares the previous and newer
evidence packages using the same learned scheduler. It fits task models on the
first eight UCD patients and evaluates on 17 different UCD patient records.
For this evaluation the newer research policy is rebuilt with the UCD lineage
excluded, so the full policy is not being tested on its own source lineage.
The patient holdout is from the same UCD dataset and hospital, not a new site.
Labels and XQRS-detected beats have limitations recorded in the local report.
The study preregisters its splits and seals every run before test scoring;
scripts `acquire_fresh_ucd_cohort.py`, `prepare_fresh_ucd_test.py`,
`build_ucd_excluded_policy.py`, `run_matched_fresh_study.py`, and
`report_matched_fresh_study.py` preserve the local procedure and receipts.

For training-only data collection, `record_fixed_portfolio_training=True` lets
a developer write a full-CV fixed portfolio to a new local experience ledger.
It requires `read_write`, a declared lineage, heuristic routing, and no resume,
history or checkpoint reuse. Registered benchmark audits reject this write mode.
Review inputs and source identity before using a ledger to build a local policy.
# Experimental tabular models and coverage

For explicitly experimental searches, Forge's **Include experimental model
families** option adds elastic-net and additive spline logistic classifiers,
and optional XGBoost, LightGBM and CatBoost classifiers and regressors. Install
the optional CPU backends with `.venv\Scripts\python -m pip install -r
requirements-boosting.txt` from the project directory. Missing libraries are
reported as unavailable, while core models remain usable. The ordinary search
remains available as a control. Local research policies can learn from verified
full-fold default recipes for these families; this does not alter the public
Nexus policy catalogue.
With coverage-first scheduling and enough protected anchor slots, an enabled
experimental search reserves one early anchor for an eligible family; the seed
affects which one is chosen. It can replace a non-symbolic anchor, shares
the same time and trial budgets, and may still time out or fail. The first
anchor and any protected equation anchors are retained; if no replaceable
slot is available, no experimental anchor is reserved. The option
does not guarantee a better model or activate a new Cortex policy. Fixed
portfolios and adaptive-multifidelity scheduling retain their own rules.

The local equation-recovery probe can be run with
`python -m scripts.benchmark_equation_recovery`. It compares two equation
backends with ordinary regressors on six bundled synthetic functions and
reports interpolation error, extrapolation error, and backend-specific
complexity. It is a small diagnostic, not the SRBench suite or a leaderboard.
Use `--output` to choose a new directory for a repeat run; existing results
are not overwritten.

`scripts.benchmark_pmlb_equations` can separately acquire four pinned PMLB
Feynman datasets and run a small fixed-model evaluation. It verifies Git LFS
object hashes and stores source records locally. Those tasks appear in
SRBench, but this subset and protocol are not an official SRBench result.
Confirm the underlying dataset's reuse terms before redistributing data or
incorporating its outputs into a published model.

For a separately installed SRBench, `forge.srbench_adapter.CeSRRegressor` is a
scikit-learn-style regressor with `fit`, `predict`, `random_state` and
`time_limit`. `symbolic_only=True` limits the search to symbolic candidates.
The `equation()` method returns a raw-input expression only for finite numeric
inputs with supported preprocessing; otherwise it returns `None`. A selected
non-symbolic model has no equation. SRBench is a separate GPL-licensed project;
this adapter does not install its Linux/Docker harness, reproduce its full
protocol or submit results. Review its current requirements and licenses before
running or distributing it.

For ECG, select thresholds only using grouped training predictions and report
both sensitivity and specificity on held-out patients. A single patient's
results cannot support generalization or clinical claims.

# Conservative routing and threshold research

Forge can add a **conservative Cortex** study arm when a verified local
research package is supplied. Its experimental router uses a learned prior
only when at least four compatible, non-excluded source lineages support it,
at least three quarters agree on the direction, and the learned direction
agrees with that vote. It retains more protected search anchors than the
earlier learned router. Abstention and routing do not guarantee better scores.
The earlier learned router and its packages remain available for comparison.

The training-only `paretosignal.automl.threshold_constraints.select_threshold`
helper selects among supplied binary out-of-fold probabilities subject to
explicit specificity and sensitivity floors. The caller must establish that
probabilities come from properly grouped training folds; the helper cannot
verify their provenance. If no cutoff meets both floors it returns
`infeasible` rather than silently selecting a violating threshold. Training
constraints are not guarantees on new patients. This research helper does not
automatically replace the delivered model's decision threshold.
