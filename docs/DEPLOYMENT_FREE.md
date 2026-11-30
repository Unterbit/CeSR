# Free infrastructure deployment: pending authorization

No cloud service, GitHub release or account setup has been performed. This source includes the Worker, additive D1 migrations, a local Wrangler configuration, a placeholder remote configuration and a locked Node toolchain. Local tests are not evidence of remote capacity, cost or provider behavior. The worker targets an invitation-only pilot; do not deploy for real users before the open privacy, security, operations and client-platform checks in `IMPLEMENTATION_STATUS.md` are resolved.

When authorized, an operator should verify the current free-plan terms and account billing state from the official links below, obtain separate development and production D1 resources without enabling paid services, copy `nexus/wrangler.jsonc.example` to an operator-controlled configuration, fill in the actual free resources, review and apply all numbered migrations, and deploy the Worker with the configured D1 binding. Then provision separate operator, reader and contributor credentials; establish log/backup retention and manual purge procedures; create an encrypted signing key and independently pin its public key in the clients; review and sign a candidate; and publish immutable package/index assets to an authorized public GitHub release. Configure the real HTTPS URLs locally in each client. Conduct a real multi-installation upload, moderation, Forge fit, signed download, local discovery, withdrawal and 5–12 client load smoke test, keeping remote receipts. None of these remote steps have been run, and no production endpoint or release key is included.

Use `npx wrangler d1 migrations apply --help`, `npx wrangler deploy --help`, `python -m forge.operator --help`, and `python -m forge.cli --help` to check commands against installed tool versions. Keep the live configuration and secrets outside packaged source. Confirm authorization immediately before any external mutation. Never upgrade a service, attach billing, buy a domain or enable a paid plan.

Official terms and documentation can change:

- https://developers.cloudflare.com/workers/platform/limits/
- https://developers.cloudflare.com/workers/platform/pricing/
- https://developers.cloudflare.com/d1/platform/limits/
- https://developers.cloudflare.com/d1/wrangler-commands/
- https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases

## Operator command sequence after the gates are cleared

These commands make remote changes only after a separately authenticated and authorized operator runs them. Names below are examples; choose a unique Workers name and database name. Check the account's free-only billing state before `d1 create`, and do not proceed if the provider would enable a paid plan.

```sh
cd nexus
npm ci
npx wrangler login
npx wrangler whoami
npx wrangler d1 create cesr-nexus-pilot
# Back up your existing local wrangler.jsonc. Copy wrangler.jsonc.example to
# wrangler.jsonc and edit the Worker name, D1 database_name, and database_id
# from the actual create receipt. Keep that mutable config out of releases.
npx wrangler d1 migrations apply cesr-nexus-pilot --remote
npx wrangler deploy
cd ..
# Create distinct scoped credentials in a protected directory, for example:
python -m forge.operator provision --database cesr-nexus-pilot --role operator --tier operator --credential-out /SECURE/PATH/operator.token --remote --confirm-remote
python -m forge.operator provision --database cesr-nexus-pilot --role forge_reader --tier operator --credential-out /SECURE/PATH/reader.token --remote --confirm-remote
python -m forge.operator provision --database cesr-nexus-pilot --role contributor --tier public_dev --credential-out /SECURE/PATH/contributor.token --remote --confirm-remote
```

Record the real deployment receipt, configure TLS endpoint and independently trusted signing key in each client, and use the separate workflow in `OPERATOR_RUNBOOK.md` to moderate, build and review signed release assets. An authorized operator must choose or create the GitHub repository and use GitHub's release interface or `gh release create` to upload the reviewed index and package; the exact tag, repository, endpoint and assets cannot be invented before they exist. A hosted index URL must match the client's configured source and the filenames expected by `paretosignal.cortex.update`. Then run the real remote pilot with consenting participants and save sanitized receipts. These instructions have not been remotely tested in this session.
