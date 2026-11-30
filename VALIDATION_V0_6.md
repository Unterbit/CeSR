# Backend validation (v0.6)

Environment: Linux, Python 3.12, scikit-learn 1.8, Optuna 4.9. Tests use fixed random seeds where applicable. Results are development checks, not clinical performance claims.

- Core suite: 42 passed, 2 skipped, 3 deselected. Includes the initial five new backend tests. The optional PySR and FLAML integration markers were not run in this suite.
- Updated focused backend tests: 6 passed, including comparison of exported regression and binary-classification equations to the fitted pipelines, patient-group and temporal-embargo split checks, target parsing and a saved classifier round trip.
- Goal CLI smoke test: scikit-learn's bundled breast-cancer dataset, 30 numeric features, 5 Optuna trials, fixed baselines and symbolic backend. Symbolic backend skipped due to the 8-feature limit. A feasible extra-trees candidate was selected on validation, then scored 0.9649 accuracy on 114 test rows. This is one random held-out split; the dataset's labels are benign/malignant tumor categories, not evidence of clinical suitability. Actual future results may differ.
- Synthetic waveform smoke test: grouped train/validation/test split; adaptive search completed two trials each for raw, statistical, FFT and wavelet representations; all four representations completed. Synthetic waveforms are not real physiological signals.
- DTW: tslearn-backed classifier completed a synthetic waveform test; not clinically validated.
- FLAML: a five-second classification smoke run completed independently on the bundled breast-cancer dataset, scoring 0.9123 test accuracy on that split. FLAML is deliberately skipped when a group-aware or chronological internal split would be required.
- PySR: Python package installed but import/Julia initialization did not complete within 35 seconds in this environment, so no real PySR/Julia run is claimed. The preexisting mocked integration tests do not substitute for real engine verification. Julia installation/connectivity and a real search must be checked on the target machine.

The Streamlit GUI and Windows installer were not run in this Linux environment. Test timing is machine dependent. See `BACKEND_V0_6_README.md` for requirements, split caveats, and unsupported functionality.
