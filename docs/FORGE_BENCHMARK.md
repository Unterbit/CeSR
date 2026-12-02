# Forge benchmark: cold, history and Cortex

This local experimental benchmark compares matched cold and neighbor-history searches, with an optional third arm for an explicitly supplied **signed experimental empirical Cortex policy**. This is not the disabled learned research policy and does not activate or publish any policy. Each arm uses the same declared task, seed, folds, search allowance, trial ceiling and thread limit. Randomized run order reduces but does not eliminate order effects. Search allowances do not guarantee identical physical compute.

## Prepare a manifest

The manifest is a UTF-8 JSON object with `format: 1`, a `datasets` array, and optionally `excluded_lineages` for any known related dataset families. Each dataset declares independent TRAIN and TEST files and their existing SHA-256 hashes, as well as its task, metric, lineage and evaluation unit. The registered audit verifies TRAIN and records the provided TEST hash but does not open TEST during registration or training. Obtain the TEST hash in advance as a provenance step; hashing a file reads its bytes even though it does not parse labels. Example (replace all paths, hashes and names):

```json
{
  "format": 1,
  "excluded_lineages": ["related-family-identifier"],
  "datasets": [{
    "name": "example",
    "task": "classification",
    "metric": "balanced_accuracy",
    "input_kind": "tabular",
    "split": "iid",
    "target": "outcome",
    "lineage_id": "example.family",
    "evidence_class": "independence_unverified",
    "evaluation_unit": "unspecified",
    "train": {"path": "C:/data/train.csv", "sha256": "REPLACE_WITH_64_HEX_DIGEST"},
    "test": {"path": "C:/data/test.csv", "sha256": "REPLACE_WITH_64_HEX_DIGEST"}
  }]
}
```

For CSV inputs declare the target and, where appropriate, `group_column`, `time_column` and `gap` consistent with the intended deployment question. Use hashes from a trusted provenance record or calculate them locally with `Get-FileHash -Algorithm SHA256 -LiteralPath PATH`. Do not claim independent evaluation when subject, time, collection or lineage relationships are unknown. Never use the same file or identical bytes for TRAIN and TEST. Review rights and data handling before starting. Paths and detailed artifacts stay local; do not upload private datasets, predictions, snapshots, credentials, or benchmark results without authorization.

The experience snapshot must be a compatible local CeSR SQLite experience ledger. The study copies it, binds its SHA-256, and excludes every declared evaluation lineage, every TRAIN fingerprint, and the optional related-lineage list. Unknown relationships and test fingerprints cannot automatically be detected. The optional Cortex arm requires a verified signed package and explicitly pinned public-key JSON. It excludes declared evaluation and related lineages; private aggregate policies are rejected because their lineage overlap cannot be independently checked. A signed policy may be incompatible, expired, or have no eligible prior; the report records whether it actually supplied a prior. No authority to activate, sign, distribute or publish is implied.

## Dashboard workflow

Start `START_FORGE_WINDOWS.bat`, open http://127.0.0.1:8768/, and use **Compare history with cold search**. Choose a new study name, provide the manifest and frozen experience file, and optionally the signed Cortex package and trusted-key file. Register, run training, seal all outcomes, and then explicitly confirm before evaluation opens TEST. Check the study after each stage; the log is stored under the dashboard workspace `studies/`. The report includes per-dataset, per-seed scores and wall times and preserves failures. An interruption must be explicitly closed with the existing `study-close-interrupted` CLI; do not silently rerun a sealed study. The dashboard is local and single-user, not a remote service or developer-access boundary.

## CLI workflow

```powershell
.\.venv\Scripts\python.exe -m forge.cli benchmark-register --manifest PATH_TO_MANIFEST.json --experience PATH_TO_SNAPSHOT.sqlite3 --out .local-validation/NEW_STUDY --budget 30 --max-trials 10 --folds 3 --threads 1 --seed 42 --seed 43
.\.venv\Scripts\python.exe -m forge.cli study-train --out .local-validation/NEW_STUDY
.\.venv\Scripts\python.exe -m forge.cli study-seal --out .local-validation/NEW_STUDY
.\.venv\Scripts\python.exe -m forge.cli study-evaluate --out .local-validation/NEW_STUDY
.\.venv\Scripts\python.exe -m forge.cli benchmark-summary --out .local-validation/NEW_STUDY
```

Add `--cortex-package PATH --cortex-keys PATH` together for the signed experimental policy arm. Add `--experimental-models` to include the new Bernoulli naive Bayes and ridge-classifier families in **all** arms. This adds four tabular templates, with the usual bounded worker and export checks. It is opt-in and does not alter ordinary default portfolios. Experimental families are not approved in the pilot contribution catalogue; contribution projection omits unsupported recipes. The registry change changes its environment digest, so old experience can be filtered as incompatible and authenticated checkpoints can require fresh verification. Re-seed under the current source when necessary; never silently relabel old evidence.

A comparison row shows absolute gain in the metric's natural units, oriented so positive favors the guided arm. It keeps failed arms visible, does not pool different metrics, and does not claim causality from an unmatched or unindependent study. The generated evaluation summary is a local mutable report, not a signed attestation. The seal protects the frozen training artifacts and identifies the plan, not the truth of a claimed lineage or privacy of the data.

`scripts/check_forge_benchmark.py --out .local-validation/NEW_SMOKE` runs a bounded synthetic workflow and constructs an ephemeral test-only signing key and policy. The synthetic data share a generator; its result validates plumbing, not generalization or real-world Cortex benefit.
