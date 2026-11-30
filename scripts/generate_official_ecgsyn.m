% Run in Matlab or Octave from the project root.
% Uses official, unmodified PhysioNet ECGSYN rather than a waveform surrogate.
addpath(fullfile('third_party','ecgsyn'));
rng(42);
[signal, peak_labels] = ecgsyn(256, 64, 0, 60, 1, 0.5, 256);
if ~exist('ecgsyn_output','dir'), mkdir('ecgsyn_output'); end
output = [(0:length(signal)-1)'/256, signal(:), peak_labels(:)];
csvwrite(fullfile('ecgsyn_output','official_ecgsyn.csv'), output);
% Columns: time_seconds, voltage_mV, PQRST_peak_label. This is simulated ECG.
