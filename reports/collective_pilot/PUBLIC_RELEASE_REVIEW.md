# Proposed public experimental release — review only

No publication or source push has been authorized. The proposed destination is the existing public `Unterbit/CeSR-Intelligence` repository, which was empty at preflight. Initialize its `main` branch with the reviewed README and public key, then create a GitHub release tagged `pilot-v1` with the reviewed release notes and two signed JSON assets. This proposal does not include pushing application source to either repository.

The exact files are staged locally in `.local-validation/public-release-review` and must be rechecked before publication:

| File | SHA-256 |
|---|---|
| `README.md` | `baf93c872a3f19d4567ced2853170db6a39a45781aceccb1d3620759882f3c1a` |
| `public_keys.json` | `9e0c398c67ff39d5f436de6a1853ba2b399bf16721633f4b433b4ddf5afaaad8` |
| `RELEASE_NOTES.md` | `0a8a1cddf2869a1975cfba666820c2e487494e84e3a63b9aff9c4ec31fdb442b` |
| `assets/index.json` | `9a1e4bf0f89ac531b8c7dd782da2f44b3a30939561aa27749cd63148ff8f9e7c` |
| `assets/cesr-intelligence-pilot-1.json` | `741b09e43c4c825e58d70b8c5c289b853864a23938f4ac83db1a41cfcc613dfa` |

The candidate is experimental and reflects 14 events from two synthetic lineages; grouped validation needs at least three. The local fresh-client check established that the signed policy was used, not that it improves performance. The manifest expires 2026-12-30 20:12:54 UTC. Publication requires rechecking the live snapshot and eligibility immediately beforehand; if changed, the candidate must be rebuilt and reviewed again. A temporary reader credential may be needed for that check and must be revoked after use.

The public verification key must be authenticated through an independent trusted channel, not trusted merely because it accompanies the release. The encrypted signing key and portable recovery password currently exist only on this computer; place copies on separate secure offline media and verify recovery before relying on the key. Independent privacy/security review, a genuine prior-version Windows update and rollback test, and the real public release-channel fresh-client check remain outstanding. The authorized live tests used synthetic data; they do not establish readiness for real research users.

The local `validation.json` reports `published: false` and is not a proposed release asset. No snapshots, contributor credentials, private signing keys, models, research data or application source are included in this proposal. Prior scans for test credentials, installation IDs and private-key markers passed, but are not an independent security audit.
