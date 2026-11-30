# Codex handoff: ParetoSignal research application

You are continuing an existing Python/Streamlit research prototype, not starting a new project. Open the repository, inspect `README.md`, `COMPARISON_PROTOCOL.md`, `paretosignal/engine.py`, `paretosignal/workbench.py`, `paretosignal/comparison.py`, `paretosignal/advanced_benchmarks.py`, `paretosignal/published_import.py`, and `tests/` before editing.

**Objective:** produce a robust, directly runnable experiment comparing (1) FLAML AutoML alone, (2) PySR symbolic regression alone, (3) fixed sklearn baselines, and (4) ParetoSignal joint model + signal-representation + resource selection, using harder equation-grounded datasets and real-world signal datasets when appropriately licensed. Do NOT claim comparative wins without actually running both FLAML and PySR; do NOT present missing dependencies as zero scores.

## First, make the existing system run reliably

1. Create a reproducible Python 3.11/3.12 environment; install FLAML, PySR and its Julia backend, Streamlit, tslearn, PyWavelets, and existing requirements. Document platform-specific steps. Test a short PySR run and a short FLAML run on `advanced_benchmarks/fitzhugh_nagumo_dv.csv`. Fix real API and serialization incompatibilities.
2. Run `python -m pytest -q tests`, then add integration tests marked `slow`/`requires_pysr`/`requires_flaml` so the baseline CI can skip them.
3. Confirm the dashboard's **Competitor comparison** view correctly displays runs and exports results. Verify all downloaded joblib models can infer on a separate CSV. Never deserialize untrusted model files.
4. Verify every source of leakage: complete preprocessing fit on train only, external validation used for selection, test used exactly once per selected candidate, grouped split fidelity, chronological gap where appropriate, no noiseless truth fed to training.

## Fair benchmarking (most important)

5. The current comparison module uses per-search nominal budgets, and its sklearn candidate fits add extra wall time. **Upgrade to strict matched total per-arm wall-clock and/or controlled CPU-time limits**, including startup/preprocessing/selection, with reliable subprocess timeouts and child process cleanup. Set OMP/MKL/thread count, stable CPU affinity where possible. Keep measured actual wall time and profile overhead distinct. Document startup overhead and any timeouts.
6. Compare native PySR built-in equation selection to the shared held-out validation selector as separate arms; likewise record FLAML's native model choice. Use identical external test partitions and trials; shared search budgets across arms, NOT a full budget granted independently to each backend in ParetoSignal.
7. Add realistic Pareto-front comparison: normalized prediction error, p95 latency, peak inference RAM (not just serialized size), approximate operation count, training time, memory, and confidence intervals from 10–30 seeds. Do not numerically equate tree node count, symbolic term count and neural parameters. Measure platform-specific latency and cache variance.
8. Make benchmark runs resumable with per-run configs, failure logs, environment capture, and a unique output directory; support add/remove datasets easily from `advanced_manifest.json`.

## Data and scientific validation

9. Run the bundled published-equation *simulations* (Lorenz, Rössler, FitzHugh–Nagumo, Van der Pol, Selkov). Validate analytically with `ground_truth_target` and distinguish function recovery from exact SymPy equation recovery. Check proper state-space coverage and class balance.
10. Add actual published Feynman equations through `symbolic-regression-toolkit`, precomputed dysts trajectories, and PMLB/SRBench problems with known ground-truth metadata, respecting licensing. Use noise stress and out-of-distribution tests; do not equate one-step prediction of chaotic dynamics with long-horizon equation discovery.
11. Include a realistic ECGSYN generator from official PhysioNet source if feasible, properly preserving attribution/licensing. **Never label a hand-designed Gaussian waveform as a validated ECGSYN simulation.** Add subject/session held-out tests with actual biosignal datasets when supported.
12. Evaluate repeatability (selection agreement and functional recovery) and calibration of constraint choices against a predefined set of reference pipelines. A `99%` goal is an aspiration, not an observed result.

## Deliverables / acceptance

- Run a small real head-to-head experiment with all available competitors using **measured** data; provide machine- and seed-specific CSV metrics and comparison plots. If a dependency fails, report the exact failure and leave scores missing.
- Include setup and one-click Windows scripts; keep Linux support.
- Ensure code tests pass, record commands executed, failures resolved and not resolved, and documentation of accuracy vs complexity vs actual wall time.
- Preserve existing functionality and avoid large refactors unless necessary.
