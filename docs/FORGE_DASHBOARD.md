# Forge dashboard: local developer preview

Open `START_FORGE_WINDOWS.bat` from the CeSR source folder, or run:

```powershell
.\.venv\Scripts\python.exe -m forge.dashboard
```

Visit http://127.0.0.1:8768/ and keep the terminal open. The default workspace is `workspace/forge-dashboard/`; it is ignored by Git. Use `--workspace PATH` to use a different private workspace or `--port NUMBER` if the port is in use. The dashboard listens only on IPv4 loopback and is designed for one trusted local user, not a shared server. Origin, host and per-process request-token checks limit accidental cross-site requests; these are not user authentication or a security boundary against other local processes or people who can access the same computer account.

1. Select built-in synthetic data, or reviewed OpenML data already staged in a local folder. For synthetic IDs use the full names `dev.synthetic.001`, `dev.synthetic.002`, or `dev.synthetic.003`. For OpenML choose IDs 61, 187, 1499, 11, 41, 59, 1462 or 1494 and provide the corresponding local folder. The worker checks the fixed file hashes and schemas. The dashboard does not download data.
2. Set the allowance, seeds and per-job threads. Select **Review plan**, then **Add reviewed jobs**. The review displays the intended count and allowance, not a promise about total wall time. Identical jobs are deduplicated.
3. Set the total queue hours and job cap, then select **Start local worker**. Jobs run serially with the existing process and resource controls. Select recovery only when interrupted jobs should be retried. Closing the browser or dashboard does not cancel a running worker; inspect the workspace and queue status afterward. This preview does not offer a stop button or reliable tracking of workers started by a previous dashboard process.
4. Review status and training-CV evidence. Receipt hashes are checked before evidence is shown. A failed or interrupted job remains visible. For detailed logs and model artifacts inspect the private workspace. Training-CV evidence is not independent validation or a release approval.

The dashboard exposes development queueing and registered benchmark stages. It does not provide dataset acquisition, general arbitrary-dataset ingestion, distributed workers, user accounts, approval roles, model promotion, policy activation, signing or publication. The three bundled synthetic catalogue entries come from variants of one generator; multiple seeds do not make them independent datasets. The learned policy remains subject to its existing validation and activation gates.

## Working with other developers

Do not give an untrusted developer access to the current full private repository, privileged machine account, local workspaces, signing vault, credentials, unreleased snapshots, or private datasets if those are intended to remain confidential. A private repository is private from the public, but authorized repository readers can inspect the files it contains. A local dashboard cannot prevent the same local user from reading files and code available to that account. Model weights or policy outputs sent to another party may also reveal information, so review the intended disclosure.

For a future shared system, separate the developer-facing worker and experiment interface from a controlled service that holds proprietary Cortex assets and release keys. Use individually scoped access, isolated workers, reviewed dataset manifests, job quotas, append-only audit records and independent evaluation. Keep promotion and signing under maintainer control, with an explicit approval step and revocable access. This architecture needs actual implementation and security review; the local preview does not provide these protections.

CeSR today learns from recorded search evidence and can route future searches using compatible history. More datasets and trials do not guarantee better outcomes. Track dataset lineages and evaluation coverage, compare against cold starts and matched compute, and activate a candidate only after it passes the existing gates. The current developer pipeline is bounded and does not yet support millions of datasets or distributed training.

## Benchmark comparisons

Use **Compare history with cold search** to register a sealed, matched-budget local study. An optional signed experimental Cortex arm can be included. See `docs/FORGE_BENCHMARK.md` for manifest, provenance, test-boundary, and activation restrictions. The disabled learned research model remains disabled.
