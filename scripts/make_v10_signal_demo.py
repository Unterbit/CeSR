"""Create a reproducible, fully synthetic grouped signal-window dataset."""
from pathlib import Path
import numpy as np
import pandas as pd
rng=np.random.default_rng(202);fs=128;t=np.arange(128)/fs;rows=[]
for group in range(36):
    label=group%2;freq=(5 if label==0 else 11)+rng.normal(0,.5)
    for window in range(3):
        x=np.sin(2*np.pi*freq*t+rng.uniform(0,2*np.pi))+rng.normal(0,.3,len(t))
        row={'group':f'p{group:03}','target':label};row.update({f's_{j:03}':v for j,v in enumerate(x)});rows.append(row)
out=Path('benchmarks/v10_synthetic_groups.csv');pd.DataFrame(rows).to_csv(out,index=False)
print(f'Created {out}: 36 synthetic subjects, 3 windows each, sampling rate 128 Hz. No clinical measurements.')
