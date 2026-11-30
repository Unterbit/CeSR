# CeSR Collective Intelligence — implementation and validation status

## Source, baseline and milestone checklist

The authoritative specification is `docs/COLLECTIVE_MASTER_SPEC.md`, SHA-256 `18526c7f4272297cd59043f95beeb080cd6e25e578f49ec60357677dbed140a4`. This branch continues the existing application, not a replacement. App version is 0.17.1, local experience schema is 3, contribution protocol is v1, and signed intelligence packages use their own versions and sequences. The collective features remain experimental.

| Milestone | Status | Evidence and remaining boundary |
|---|---|---|
| M0 Baseline | Complete | Before this continuation, 459 passed, 28 skipped, 14 deselected. Prior v0.16/v0.17 bounded development comparison is recorded below. |
| M1 Core | Working local pilot | Existing training-only ledger, local reuse, comparable incumbent fallback and Studio/CLI projection work. Exact optimizer-state resume remains unsupported. Public collective data currently means the three approved synthetic catalogue datasets; private aggregates are limited as described below. |
| M2 Nexus | Working local pilot | Actual local Worker/D1, role-separated invitations, schema validation, quarantine, export, quotas, manual purge, withdrawal and recovery have been exercised. Provider resource accounting and independent security review are outstanding. |
| M3 Cortex and Forge | Working local pilot | Actual queue and accepted snapshots, empirical fit, grouped training-CV diagnostics, signed packages, runtime routing and fresh-client use exist. Private aggregate release requires separate explicit review. There is no automated remote publisher or stable promotion. |
| M4 Integrated pilot | Partially complete | Real public A/B/C and private 2-source/third-client demonstrations, offline, 12-client local concurrency, deletion/revocation and a source updater are exercised. Native Windows/macOS testing, actual Worker CPU/D1 row measurements and independent privacy/security review remain. Studio shows a representative disclosure and can display the exact next ready payload before sync; that informational preview does not lock the queue against other local actions. |
| M5 Remote pilot | Blocked / not run | No authorized Cloudflare or GitHub session, real endpoint, remote D1, signed production key, GitHub release or live multi-client run. No paid service was enabled. The deployment files and operator guidance are included. |
| M6/M7 | Not complete | Broader advanced search, confirmation and scientific validation await a stable pilot and independently controlled studies. No 5% published-performance claim is established. |

## Actual real training experiments

The retained bounded v0.16/v0.17 comparison used synthetic classification generator seed 125, 180 training and 60 previously inspected development holdout rows, two-fold training CV, seed 42 and eight trials/20 seconds per arm. v0.16, v0.17 cold and v0.17 neighbor each selected logistic regression and scored 0.8333 CV and 0.8333 on that development holdout. Observed search times were 4.132, 3.339 and 3.142 seconds; this is neither an independent test nor evidence of a speedup or scientific superiority.

The new public demonstration uses A and B, separately generated approved public synthetic datasets, 130 training rows each and seven full search trials. Actual training CV accuracy was 0.8615 for A (logistic regression) and 0.8923 for B (Gaussian naive Bayes). Two accepted batches from two installations contributed 14 trial events. Forge fitted and signed a policy from the actual accepted service export. Fresh C, with no previous local experience, fetched and verified a signed package and used the collective prior in real discovery. C cold and guided both scored 0.9000 training CV across seven trials. Its first Gaussian naive Bayes setting changed from `var_smoothing=1e-9` to approximately `1.5257841421919568e-10`. Both exported models passed inference round-trip. This establishes use of collective knowledge, not a performance gain. See `reports/collective_continuation/public_demo.json` for traces and actual runtime measurements.

The separate private-aggregate workflow was exercised using synthetic data only: five actual training runs from two academic-tier installations, each with 300 rows, eight features and seven trials, were accepted after review. The fitted policy contained only coarse suppressed ranks, with five tasks and two sources per displayed cell, and no individual private profile or recipe. A third fresh client used the signed policy in real training; both cold and guided training CV accuracy were 0.69. Full withdrawal of the second contributor invalidated the old snapshot and the three remaining tasks were below the release threshold. See `reports/collective_continuation/private_demo.json`. No real sensitive data or regulatory compliance is implied.

The 12-client local Wrangler test made 24 concurrent submission/retry requests with 12 unique receipts and zero HTTP errors; this run measured median 82.4 ms and p95 101.9 ms. CPU time and D1 row counts were not available, and remote capacity was not measured. Actual tests also covered request/batch/byte quotas, service pause and capacity threshold, bounded retention purge, full-withdrawal lost-response retry, stale snapshots, revoked and corrupt packages, and local training/export while the Worker was stopped, and restart on the same D1 state followed by a successful queued retry.

## Executed tests and compatibility

- Before modifications: `PYTHONPATH=../supported_deps python -m pytest -q` → 459 passed, 28 skipped, 14 deselected, 21 warnings, 89.81 seconds.
- Continuation source: same command → 465 passed, 28 skipped, 14 deselected, 21 warnings, 94.40 seconds. Standard slow/optional-backend tests remain deselected.
- `cd nexus && npm test && npx tsc --noEmit` → two Node fixture/parser tests passed and strict TypeScript checking passed.
- `CESR_JSDOM_PATH=<jsdom>/node_modules/jsdom node tests/ui/check_v16_frontend.mjs` → 40 checks passed, no frontend runtime errors. This uses recorded API receipts and is not a live-browser layout or Windows test.
- Studio targeted tests exercised real public/private fits and local queueing, verified policy use and plan invalidation, secure credential storage and retrying one pending withdrawal. `tests/test_v17_release.py` includes source update path safety checks.
- A quick-update test against an actual v0.17 source copy on Linux preserved an existing dataset, model and checkpoint; all 120 model predictions were byte-identical, an older experience database migrated 2→3 with backup and preserved rows, and rollback restored source while retaining migrated data. Native Windows/macOS execution has not been performed.

See `reports/collective_continuation/` for sanitized receipts; no test keys, datasets or private databases are packaged as evidence. Source package/update checksums are in the separately generated receipt.

## Reproduce and continue

Use a clean environment with CeSR dependencies, optional `cryptography==50.0.0`, Node 24 and locked Nexus dependencies. From the source root:

```sh
python -m pip install -e '.[collective,test]'
cd nexus && npm ci && npm test && npx tsc --noEmit && cd ..
python -m pytest -q
python scripts/check_nexus_local.py --out ../fresh-public-demo
python scripts/check_private_collective_local.py --out ../fresh-private-demo
```

Use new output folders. Demo output includes test-only credentials and model/data artifacts; protect or remove it, and never treat its keys as production keys. The local emulator in this environment uses `scripts/local_node_network_fix.cjs` only to work around denied network-interface enumeration; actual Worker, HTTP, D1, model training and signing were used.

Next: (1) complete live browser behavior and native Windows installer/updater checks, further lease-race tests, and Worker CPU/D1 row metering; (2) obtain independent privacy/security review, account/log/backup and abuse policies, and test real invitations; (3) when free Cloudflare and GitHub accounts are authorized, follow `DEPLOYMENT_FREE.md` to deploy, publish signed experimental intelligence, and record a real remote A/B/C plus concurrency demonstration; (4) only after that pursue M6/M7 with locked, lineage-disjoint matched-budget development ablations and an untouched independent study. Never use independent test outcomes to guide discovery. Retention currently requires explicit operator execution; physical D1 usage and provider logs are separate from tracked payload size. Unknown dataset relationships, malicious clients, derived metadata sensitivity and delayed offline revocation remain limitations.
