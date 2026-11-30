# Biosignal analyzer

A command-line exploratory tool for WFDB and CSV recordings. It summarizes quality, time and frequency features in each channel and time window, optionally applies causal filters, and compares simple one-sample-ahead forecasting baselines. It is not a diagnostic device.

## Setup

In a terminal in this folder:

    python -m pip install -r requirements.txt

## Test using the included real PTB-XL ECG

Keep ptbxl_sample.hea and ptbxl_sample.dat in the same folder. Run:

    python biosignal_analyzer.py ptbxl_sample.hea --type ecg --output my_report

This is record 00001_lr from PTB-XL 1.0.2: one 10-second, 12-lead, 100-Hz recording. The included sample was downloaded and rewritten using WFDB. To regenerate it (requires internet):

    python make_sample.py

PTB-XL is distributed under the Creative Commons Attribution 4.0 International license as specified on the dataset page; consult its terms and citations before reuse: https://physionet.org/content/ptb-xl/1.0.2/

## Analyze your own data

For a local PTB-XL record, specify the path to its .hea file (the .dat must remain alongside it):

    python biosignal_analyzer.py path/to/00001_lr.hea --type ecg --channels II,V1 --context "resting, 12-lead ECG" --output ecg_report

For a CSV, use one column per channel and a header row. Supply the sampling rate and units; optionally identify a regularly spaced time column in seconds:

    python biosignal_analyzer.py recording.csv --type eeg --fs 256 --units uV --time-column time --channels Fp1,Fp2 --context "resting, linked-ears reference" --window 4 --output eeg_report

Options --highpass, --lowpass and --notch take frequencies in Hz. They are disabled by default because appropriate cutoffs depend on the recording and purpose. Example: add --highpass 0.5 --lowpass 40. Filters are causal and may alter morphology and phase; these example cutoffs are not universal clinical settings. --line-frequency 50 or 60 reports power around that frequency if resolvable and below Nyquist; it does not apply a notch. See --help for all options.

## Outputs and interpretation

- report.json: acquisition information, whole-channel summaries, exploratory ECG detections, and comparison of mean, persistence and autoregression.
- window_features.csv: descriptive features by channel and window.
- processed_signal.csv: processed channels (gaps retained; output timing uses the given sample rate).
- signals.png: raw and processed signals.

The model comparison fits on the first 70% and ranks candidates by RMSE on the remaining 30%, using observed preceding samples for one-sample-ahead prediction. It is a model-selection holdout, not a final independent test; apply the selected model to another untouched recording or time block for an unbiased evaluation. It does not compare models for diagnosis, classification, long-horizon forecasting, or physiological explanation. A high sample rate can make persistence hard to beat and makes a one-sample horizon very short. Skips modeling on gaps or nearly constant data.

WFDB QRS detection and short-record heart-rate variability are exploratory and do not correct missed or abnormal beats. Filtering, quality checks, window lengths and features must be validated for the particular acquisition and question. Gaps are not interpolated; filters restart at each finite segment and create transients. The program does not automatically identify clipping, remove EEG eye artifacts, re-reference EEG, detect EMG bursts, or validate patient-level generalization. Some window sizes or sampling rates cannot resolve a given frequency band. Input must be uniformly sampled. This software is for research and education, not clinical decisions.

