# CeSR Collective Intelligence: experimental local pilot

This source continues the existing CeSR v0.17 application as version 0.17.1. It contains a real local collective-learning loop, not a deployed service or a stable scientific release. Read `docs/IMPLEMENTATION_STATUS.md`, `docs/PRIVACY_AND_CONSENT.md`, and `docs/USER_QUICKSTART.md`. The network is off by default; the normal offline Studio and CLI remain available.

Reproduce from a clean environment with Python 3.11+ and the existing CeSR dependencies, plus the optional signing and test dependencies. Node and Nexus packages are only needed to run the local service or Forge operator tooling:

```sh
python -m pip install -e '.[collective,test]'
cd nexus
npm ci
npm test
npx tsc --noEmit
cd ..
python -m pytest -q
python scripts/check_nexus_local.py --out ../fresh-public-demo
python scripts/check_private_collective_local.py --out ../fresh-private-demo
```

Both demos run real bounded fits, an actual local Wrangler/D1 service, moderation, an empirical policy and a signed package. The output directories contain test credentials, locally fitted models and databases: protect or delete them; never use their test keys or tokens in deployment. Synthetic data in the private demonstration are used only to exercise the restricted workflow. There is no claim of clinical or anonymized data handling. The Node network-interface fallback used by local demos addresses this environment's restriction and does not simulate server behavior.

Use `python -m forge.cli --help` for developer jobs, accepted snapshots, candidate fitting, grouped validation and signing, and `python -m forge.operator --help` for controlled invitation credentials. `docs/OPERATOR_RUNBOOK.md` covers operational limits and approval. A source-only quick update preserves existing saved data and dependencies; signed collective intelligence requires the optional `collective` dependency. A remote endpoint, public release and real remote pilot are not yet available.
