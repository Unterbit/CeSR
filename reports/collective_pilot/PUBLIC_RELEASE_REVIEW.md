# Experimental release review and publication record

The owner separately approved and the operator published release `pilot-v1` in the public `Unterbit/CeSR-Intelligence` repository. Its previously empty `main` branch contains only the reviewed README and public key; the release contains the reviewed notes and two signed assets. No application source was pushed to the public repository. The live snapshot and all file checksums matched immediately before publication; the temporary reader was revoked afterwards. See `M5_DEPLOYMENT_VALIDATION.md` for the actual public-channel check and remaining gates.

The exact reviewed files remain staged locally in `.local-validation/public-release-review`:

| File | SHA-256 |
|---|---|
| `README.md` | `baf93c872a3f19d4567ced2853170db6a39a45781aceccb1d3620759882f3c1a` |
| `public_keys.json` | `9e0c398c67ff39d5f436de6a1853ba2b399bf16721633f4b433b4ddf5afaaad8` |
| `RELEASE_NOTES.md` | `0a8a1cddf2869a1975cfba666820c2e487494e84e3a63b9aff9c4ec31fdb442b` |
| `assets/index.json` | `9a1e4bf0f89ac531b8c7dd782da2f44b3a30939561aa27749cd63148ff8f9e7c` |
| `assets/cesr-intelligence-pilot-1.json` | `741b09e43c4c825e58d70b8c5c289b853864a23938f4ac83db1a41cfcc613dfa` |

The candidate is experimental and reflects 14 events from two synthetic lineages; grouped validation needs at least three. Both local and public-channel fresh-client checks established that the signed policy was used, not that it improves performance. The manifest expires 2026-12-30 20:12:54 UTC. Future releases require a fresh eligibility check and separate authorization.

The public verification key must be authenticated through an independent trusted channel, not trusted merely because it accompanies the release. The encrypted signing key and portable recovery password currently exist only on this computer; place copies on separate secure offline media and verify recovery before relying on the key. Independent privacy/security review and a genuine prior-version Windows update and rollback test remain outstanding. The authorized live tests used synthetic data; they do not establish readiness for real research users.

The pre-publication local `validation.json` reports `published: false` and was not a release asset. No snapshots, contributor credentials, private signing keys, models, research data or application source were included in this release. Prior scans for test credentials, installation IDs and private-key markers passed, but are not an independent security audit.
