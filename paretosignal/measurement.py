"""Verify own newly exported model in a clean process using a separate input CSV."""
from pathlib import Path
import json
import os
import subprocess
import sys
import numpy as np
import pandas as pd

def profile_saved(folder, X, expected):
    folder=Path(folder)
    cols=json.loads((folder/'feature_columns.json').read_text())
    pd.DataFrame(X[:64],columns=cols).to_csv(folder/'verification_inputs.csv',index=False)
    pd.DataFrame({'prediction':expected}).to_csv(folder/'verification_expected.csv',index=False)
    command=[sys.executable,'-m','paretosignal.measurement',str(folder.resolve())]
    # This child remains inside the supervisor's process group and deadline.
    completed=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    (folder/'export_verification.log').write_text(completed.stdout+'\n'+completed.stderr,encoding='utf-8')
    completed.check_returncode()
    return json.loads((folder/'inference_profile.json').read_text())

def main():
    import psutil
    from joblib import load
    from .benchmarks import inference_latency,observed_process_memory
    folder=Path(sys.argv[1]);model_path=folder/'selected_model.joblib'
    cols=json.loads((folder/'feature_columns.json').read_text())
    X=pd.read_csv(folder/'verification_inputs.csv')[cols].to_numpy(dtype=float)
    baseline=psutil.Process().memory_info().rss/(1024**2)
    with observed_process_memory(.001) as mem:
        model=load(model_path)  # Only the export produced in this same trusted run.
        pred=model.predict(X)
        latency=inference_latency(model,X,repeats=101)
    expected=pd.read_csv(folder/'verification_expected.csv').prediction.to_numpy()
    if np.issubdtype(np.asarray(pred).dtype,np.number):np.testing.assert_allclose(pred,expected,rtol=1e-7,atol=1e-9)
    else:np.testing.assert_array_equal(np.asarray(pred).astype(str),expected.astype(str))
    if len(pred)!=len(X):raise ValueError('Exported prediction shape mismatch')
    pd.DataFrame({'prediction':pred}).to_csv(folder/'verification_predictions.csv',index=False)
    profile=dict(inference_peak_rss_mb=mem.peak_mb,inference_rss_increment_mb=mem.peak_increment_mb,
                 inference_baseline_rss_mb=baseline,inference_memory_samples=mem.samples,
                 export_predict_verified=True,isolated_single_p95_ms=latency['single_p95_ms'],
                 isolated_single_p50_ms=latency['single_p50_ms'],latency_cache_policy='Warm after two predictions')
    (folder/'inference_profile.json').write_text(json.dumps(profile,indent=2))
if __name__=='__main__':main()
