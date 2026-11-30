"""Reproducible synthetic ground-truth datasets, not physiological measurements."""
from pathlib import Path
import json
import numpy as np
import pandas as pd


def generate(root: str | Path, n: int = 480, seed: int = 42) -> dict:
    out = Path(root)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    manifest = {}

    def save(name, df, task, truth, description, features, signal=False):
        filename = name + '.csv'
        df.to_csv(out / filename, index=False, float_format='%.9g')
        manifest[name] = dict(path=filename, task=task,
            ground_truth=truth, description=description,
            target='target', features=features,
            is_windowed_signal=signal, n_rows=len(df))

    t = rng.uniform(-np.pi, np.pi, n)
    y = np.sin(t) + rng.normal(0, 0.02, n)
    save('sine', pd.DataFrame({'t':t,'target':y}), 'regression',
         'sin(t)', 'Periodic regression; noise SD=0.02.', ['t'])

    x = rng.uniform(-2, 2, n)
    y = 0.5*x**2 - 1.2*x + 2.0 + rng.normal(0, .025, n)
    save('polynomial', pd.DataFrame({'x':x,'target':y}), 'regression',
         '0.5*x**2 - 1.2*x + 2.0', 'Quadratic regression; noise SD=0.025.', ['x'])

    t = rng.uniform(0, 7, n)
    y = np.exp(-0.3*t)*np.sin(2*t) + rng.normal(0,.02,n)
    save('damped_oscillator', pd.DataFrame({'t':t,'target':y}), 'regression',
         'exp(-0.3*t)*sin(2*t)', 'Damped nonlinear oscillator; noise SD=0.02.', ['t'])

    x = rng.uniform(-2,2,n)
    y = np.where(x<0, x**2, x) + rng.normal(0,.025,n)
    save('piecewise',pd.DataFrame({'x':x,'target':y}),'regression',
         'x**2 if x<0 else x', 'Piecewise function; noise SD=0.025.', ['x'])

    # Vary radius across examples: fixed-radius ring with constant target is
    # DEGENERATE supervised regression (a constant predictor would be optimal).
    theta = rng.uniform(0,2*np.pi,n)
    radius = rng.uniform(.55,2.0,n)
    xx=radius*np.cos(theta); yy=radius*np.sin(theta)
    target=radius**2 + rng.normal(0,.01,n)
    save('circle_radius',pd.DataFrame({'x':xx,'y':yy,'target':target}),
         'regression','x**2 + y**2',
         'Varied radii; regress squared radius to avoid constant-target leakage.',
         ['x','y'])

    # Fixed radius is for IMPLICIT geometry discovery; intentionally no target.
    theta = np.linspace(0,2*np.pi,n,endpoint=False)
    rad = 1.5
    ring = pd.DataFrame({'x':rad*np.cos(theta)+rng.normal(0,.008,n),
                         'y':rad*np.sin(theta)+rng.normal(0,.008,n)})
    ring.to_csv(out/'circle_fixed_points_geometry_only.csv',index=False,float_format='%.9g')
    manifest['circle_fixed_points_geometry_only'] = {
        'path':'circle_fixed_points_geometry_only.csv',
        'task':'implicit_geometry_NOT_supervised', 'ground_truth':'x**2+y**2=2.25',
        'description':'A fixed-radius point cloud; requires implicit equation discovery (not part of MVP model search).',
        'features':['x','y'], 'target':None, 'n_rows':len(ring)}

    # Windowed synthetic EMG-style signals: no actual human biosignal data.
    # 3 classes with different dominant oscillations, burst timing and amplitude.
    rows=[]; y=[]; signals=[]
    length=128
    time=np.arange(length)/128.0
    for i in range(n):
        cl=i%3
        f=[9,19,35][cl] + rng.normal(0,1.1)
        burst_loc=[.28,.5,.7][cl] + rng.normal(0,.035)
        envelope=.2+np.exp(-.5*((time-burst_loc)/.17)**2)
        phase=rng.uniform(0,2*np.pi)
        s=(envelope*np.sin(2*np.pi*f*time+phase)
           +.12*np.sin(2*np.pi*(f*2)*time+phase/2)
           +rng.normal(0,.22,length))
        signals.append(s)
        y.append(cl)
    cols=[f's_{j:03d}' for j in range(length)]
    df=pd.DataFrame(np.asarray(signals),columns=cols)
    df['target']=y
    save('synthetic_emg_gestures',df,'classification',
         '3 waveform classes: center frequencies approximately 9/19/35 Hz, burst centers 0.28/0.5/0.7 s',
         'Synthetic EMG-like waveforms, 128 samples at 128 Hz. NOT human EMG.', cols,True)

    with (out/'ground_truth_manifest.json').open('w') as f:
        json.dump({'seed':seed,'n':n,'datasets':manifest},f,indent=2)
    return manifest
