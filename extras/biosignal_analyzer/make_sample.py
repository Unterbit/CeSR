import wfdb
from pathlib import Path
out = Path(__file__).resolve().parent
# A single real, de-identified 12-lead 10-second PTB-XL record, 100 Hz.
record = wfdb.rdrecord('00001_lr', pn_dir='ptb-xl/1.0.2/records100/00000')
wfdb.wrsamp('ptbxl_sample', fs=record.fs, units=record.units, sig_name=record.sig_name,
            p_signal=record.p_signal, fmt=['16'] * record.n_sig,
            adc_gain=record.adc_gain, baseline=record.baseline, write_dir=str(out))
print('Created ptbxl_sample.hea and ptbxl_sample.dat in', out)
