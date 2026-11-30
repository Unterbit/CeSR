# Free infrastructure deployment: pending authorization

## Windows preflight observations — 2026-11-30

The GitHub CLI authenticated as `Unterbit`; `Unterbit/CeSR` is private and `Unterbit/CeSR-Intelligence` is public, with no releases listed. The former is configured as the local `origin`; neither repository was modified. On 2026-11-30 the signed-in Cloudflare dashboard showed **Free** as the current Workers plan, no Worker/Pages projects or D1 databases, and the configured subdomain `wyntonvaughn.workers.dev`. It displayed 0 of 100,000 Worker requests that day and 0 of 5 million D1 rows read / 0 of 100,000 written. Wrangler 4.169.1 also listed no D1 databases. Earlier direct API queries using the stored OAuth token returned HTTP 401; they are not evidence of successful API access. Recheck the account and quotas at execution time.

Cloudflare's published Free limits at this checkpoint include 100,000 Worker requests/day and 10 ms CPU per invocation; D1 includes 5 million rows read/day, 100,000 rows written/day, 10 databases, 500 MB per database and 5 GB total storage. Quotas are shared account limits and may change; confirm the [Worker limits](https://developers.cloudflare.com/workers/platform/limits/), [D1 limits](https://developers.cloudflare.com/d1/platform/limits/) and [D1 pricing](https://developers.cloudflare.com/d1/platform/pricing/) before deployment. The target cost is $0 on the Free plan; authentication alone does not verify that plan or authorize any upgrade.

No cloud resource, GitHub release or account setup has been created or modified by this continuation. This source includes the Worker, additive D1 migrations, a local Wrangler configuration, a placeholder remote configuration and a locked Node toolchain. Local tests are not evidence of remote capacity, cost or provider behavior. The worker targets an invitation-only pilot; do not enroll real research users before the open privacy, security, operations and client-platform checks in `IMPLEMENTATION_STATUS.md` are resolved.

## Concrete proposed preflight for review

This is a proposal, not authorization or evidence of deployment. The precise source revision must be recorded after the current local changes are committed.

- **Account and resources:** Cloudflare account `13740b63efeda94e15ce8da155917a04`, Workers Free. Create one Worker named `cesr-nexus-pilot` and one private D1 database named `cesr-nexus-pilot` if a fresh inventory confirms neither exists. The anticipated URL is `https://cesr-nexus-pilot.wyntonvaughn.workers.dev`; it is unverified and must not be treated as live. No paid products, billing upgrade or domain purchase.
- **Configuration and schema:** keep the committed `nexus/wrangler.jsonc` local-only; create an ignored `nexus/wrangler.production.jsonc` with the actual database ID, `DB` binding and account, then review and apply migrations `0001_init.sql` through `0004_retention_and_storage.sql` to the new database only. Deploy the pinned Wrangler 4.169.1 Worker using that explicit config. No existing remote database is to be overwritten.
- **Access and data:** provision separate operator, Forge reader and two synthetic contributor credentials through the existing operator CLI. The Worker stores only token hashes in D1. Local operator handoff files are plaintext with a protected Windows DACL and must be outside the repository; Studio stores contributor credentials using current-user DPAPI. Test only generated development data; no real research data, models or predictions are uploaded. Quarantine precedes moderation and accepted-only export.
- **Verification and traffic:** health and capability calls alone are insufficient. Exercise authentication/role isolation, valid database-backed contributions, idempotent retries, conflicting requests, moderation, accepted-only export, withdrawal and durable receipts. If separately included in the operator's approval, run a bounded 12-client synthetic smoke test with retries, record request/latency/error/receipt counts and available dashboard usage, and stop on quota or service errors. No uncontrolled stress testing.
- **Release boundary:** the private `Unterbit/CeSR` source repository is not the release channel. The public `Unterbit/CeSR-Intelligence` repository is currently empty; publication requires a separate approval of the actual learned package and its signed `index.json`, `cesr-intelligence-pilot-<sequence>.json` and any selected public metadata. Never publish accepted-evidence snapshots, credentials, keys, research data or fitted user models. The signing key must be freshly generated, encrypted, stored and backed up outside the repository; the matching public key must be pinned through trusted configuration. Recheck snapshot eligibility immediately before signing and publication. A release is not yet prepared and no production key has been generated.
- **Recovery and stop:** stop new contributions through authenticated maintenance `pause`; retain receipts and database until an explicitly reviewed retention/deletion action. Back up authorized D1 data before changing existing schema or restoring, protect exports, and document provider logs/backups and manual 90-day purge. Roll back a Worker deployment using Cloudflare deployment history after checking compatibility; do not delete D1 or overwrite an existing database without a separate review and approval. Revoke test credentials after testing, and issue signed revocations when a released policy is affected by withdrawal.
- **Cost and remaining gates:** expected incremental cloud cost is $0 only while the account remains on Workers Free and within its hard quotas. Do not enable billing or upgrade. The Windows local A/B/C and 12-client tests passed, but the real remote demonstration, real quota/CPU measurements, independently reviewed privacy/security posture, and update from a genuine v0.17.0 Windows installation remain unverified. There is no current claim that M4 or M5 is complete.

Before any remote action, record the exact commit and approved scope, repeat the source/secret and public-asset audit, and obtain explicit approval. Approval of deployment does not itself authorize publication.

When authorized, an operator should verify the current free-plan terms and account billing state from the official links below, obtain separate development and production D1 resources without enabling paid services, copy `nexus/wrangler.jsonc.example` to an operator-controlled configuration, fill in the actual free resources, review and apply all numbered migrations, and deploy the Worker with the configured D1 binding. Then provision separate operator, reader and contributor credentials; establish log/backup retention and manual purge procedures; create an encrypted signing key and independently pin its public key in the clients; review and sign a candidate; and publish immutable package/index assets to an authorized public GitHub release. Configure the real HTTPS URLs locally in each client. Conduct a real multi-installation upload, moderation, Forge fit, signed download, local discovery, withdrawal and 5–12 client load smoke test, keeping remote receipts. None of these remote steps have been run, and no production endpoint or release key is included.

Use `npx wrangler d1 migrations apply --help`, `npx wrangler deploy --help`, `python -m forge.operator --help`, and `python -m forge.cli --help` to check commands against installed tool versions. Keep the live configuration and secrets outside packaged source. Confirm authorization immediately before any external mutation. Never upgrade a service, attach billing, buy a domain or enable a paid plan.

Official terms and documentation can change:

- https://developers.cloudflare.com/workers/platform/limits/
- https://developers.cloudflare.com/workers/platform/pricing/
- https://developers.cloudflare.com/d1/platform/limits/
- https://developers.cloudflare.com/d1/wrangler-commands/
- https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases

## Operator command sequence after the gates are cleared

These commands make remote changes only after a separately authenticated and authorized operator runs them. The ignored `wrangler.provisioning.jsonc` identifies the reviewed account and Worker but has no database binding. Check the account's free-only billing state and inventory again before `d1 create`, and do not proceed if the provider would enable a paid plan. Create the separate production config from the example only after the actual D1 ID is known.

```sh
cd nexus
npm ci
npx wrangler login
npx wrangler whoami
npx wrangler d1 create cesr-nexus-pilot --config wrangler.provisioning.jsonc
# Copy wrangler.jsonc.example to ignored wrangler.production.jsonc. Fill in
# name, account_id, database_name, and the ID from the actual create receipt.
# Leave the committed local-only wrangler.jsonc unchanged.
npx wrangler d1 migrations apply cesr-nexus-pilot --remote --config wrangler.production.jsonc
npx wrangler deploy --config wrangler.production.jsonc
cd ..
# Create distinct scoped credentials in a protected directory, for example:
python -m forge.operator provision --database cesr-nexus-pilot --role operator --tier operator --credential-out /SECURE/PATH/operator.token --remote --confirm-remote --config nexus/wrangler.production.jsonc
python -m forge.operator provision --database cesr-nexus-pilot --role forge_reader --tier operator --credential-out /SECURE/PATH/reader.token --remote --confirm-remote --config nexus/wrangler.production.jsonc
python -m forge.operator provision --database cesr-nexus-pilot --role contributor --tier public_dev --credential-out /SECURE/PATH/contributor.token --remote --confirm-remote --config nexus/wrangler.production.jsonc
```

Record the real deployment receipt, configure TLS endpoint and independently trusted signing key in each client, and use the separate workflow in `OPERATOR_RUNBOOK.md` to moderate, build and review signed release assets. An authorized operator must choose or create the GitHub repository and use GitHub's release interface or `gh release create` to upload the reviewed index and package; the exact tag, repository, endpoint and assets cannot be invented before they exist. A hosted index URL must match the client's configured source and the filenames expected by `paretosignal.cortex.update`. Then run the real remote pilot with consenting participants and save sanitized receipts. These instructions have not been remotely tested in this session.
