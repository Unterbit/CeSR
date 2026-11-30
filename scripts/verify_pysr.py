"""Real, end-to-end PySR/Julia search and portable export smoke check."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from joblib import load

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paretosignal.workbench import Workbench,WorkbenchSettings


def main():
    p=argparse.ArgumentParser(description='Run a real Julia/PySR search, validation, and portable model export.')
    p.add_argument('--out',default='reports/pysr_verify');p.add_argument('--seconds',type=int,default=30)
    p.add_argument('--iterations',type=int,default=20);p.add_argument('--seeds',type=int,default=2);args=p.parse_args()
    rng=np.random.default_rng(17); X=rng.uniform(-2,2,(180,1));y=0.5*X[:,0]**2-1.2*X[:,0]+2
    st=WorkbenchSettings(backend_names=('pysr',),views=('raw',),strict_backends=True,
        pysr_iterations=args.iterations,pysr_timeout_seconds=args.seconds,pysr_seed_count=args.seeds,profile_repeats=3,
        selection_policy='best_accuracy',seed=17)
    e=Workbench(st).fit(X,y,feature_columns=['x']); dest=e.save(args.out)
    model=load(dest/'best_pysr_model.joblib')
    if not np.allclose(model.predict(e.X_test_),e.test_predictions_,rtol=1e-8,atol=1e-8):
        raise RuntimeError('Exported predictor disagrees with selected PySR model')
    result={'status':'PASS','backend':e.selected_.backend,'validation_rmse':e.selected_.val_error,
            'test_rmse':e.test_error_,'equation':e.selected_.equation,'candidate_count':len(e.candidates),'search_seeds':[r['seed'] for r in e.symbolic_runs_ if r['status']=='COMPLETED'],
            'note':'A successful integration run does not guarantee exact recovery; increase budgets for harder problems.'}
    (dest/'verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
