"""Execute real optional adapters under explicit deadlines.

These generated examples check integration, serialization and prediction only.
They are not accuracy benchmarks and never establish publication superiority.
Julia/PySR initialization is attempted only with --pysr (or --all).
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pysr",action="store_true",help="Explicitly initialize and test the real Julia-backed PySR adapter.")
    parser.add_argument("--all",action="store_true",help="Test signal backends and explicitly initialize PySR.")
    parser.add_argument("--timeout",type=float,default=60,help="Maximum wall seconds per signal adapter, including startup/export.")
    parser.add_argument("--pysr-timeout",type=float,default=240,help="Maximum wall seconds including Julia initialization.")
    parser.add_argument("--out",default=str(ROOT/"reports/v14_validation/optional_backend_checks.json"))
    args=parser.parse_args(argv)
    import joblib
    import numpy as np
    from paretosignal.automl.registry import get_pipeline,availability,default_parameters,registry_summary
    from paretosignal.automl.resources import BoundedWorker
    from paretosignal.automl.validation import make_splits
    import sklearn
    rng=np.random.default_rng(940)
    t=np.linspace(0,1,48)
    X=np.sin(2*np.pi*(np.arange(36)%2+2)[:,None]*t)+rng.normal(0,.1,(36,48))
    yclass=np.arange(36)%2
    yreg=X[:,3]**2+.5*X[:,12]
    cases=[]
    if not args.pysr or args.all:
        cases += [f"classification.signal_window.raw.{f}" for f in ("minirocket","multirocket","weasel2","rdst","stc","drcif","dtw")]
        cases += [f"regression.signal_window.raw.{f}" for f in ("rocket","minirocket","multirocket","drcif","rotation_forest")]
        cases += ["classification.signal_window.wavelet.logistic","regression.signal_window.catch24.extra_trees",
                  "regression.signal_window.catch24.rotation_forest"]
    if args.pysr or args.all:
        cases += ["regression.tabular.raw.pysr"]
    rows=[]
    for identifier in cases:
        spec=get_pipeline(identifier)
        ok,reason=availability(spec)
        if not ok:
            rows.append({"id":identifier,"status":"unavailable","reason":reason})
            continue
        with tempfile.TemporaryDirectory(prefix="cesr-adapter-check-") as temporary:
            directory=Path(temporary)
            target=yclass if spec.task=="classification" else yreg
            features=X
            if spec.family=="pysr":
                features=rng.uniform(-1,1,(36,1));target=features[:,0]**2
            profile={"n_rows":36,"n_samples":36,"n_features":features.shape[1],"task":spec.task,"input_kind":spec.input_kind}
            splits,_=make_splits(target,spec.task,folds=2,seed=42,split="iid")
            data={"X":features,"y":target,"task":spec.task,"metric":"accuracy" if spec.task=="classification" else "rmse",
                  "n_classes":2 if spec.task=="classification" else None,"positive_index":1,
                  "profile":profile,"split":"iid","splits":splits}
            data_path=directory/"data.joblib";joblib.dump(data,data_path)
            params=default_parameters(spec,profile)
            if spec.family=="pysr":params.update(niterations=2,timeout_s=3,maxsize=10,operators="polynomial")
            started=time.monotonic()
            with BoundedWorker(data_path,memory_limit_mb=4096,threads=1) as worker:
                result=worker.run({"op":"evaluate","spec":spec.to_dict(),"params":params,"seed":42,
                                   "resource":.1,"fold_count":1,"cache_dir":None,"refit":True,
                                   "model_path":str(directory/"model.joblib")},
                                  timeout_s=args.pysr_timeout if spec.family=="pysr" else args.timeout)
                peak=worker.peak_rss_mb
            row={k:v for k,v in result.items() if k not in {"oof","oof_mask","oof_proba","oof_decision","model_path","traceback"}}
            row.update(id=identifier,elapsed_s=time.monotonic()-started,peak_worker_tree_rss_mb=peak)
            if result.get("status")=="complete":
                model=joblib.load(directory/"model.joblib")
                prediction=np.asarray(model.predict(features[:5]))
                row["portable_predictions_finite"]=bool(np.isfinite(prediction).all())
                if not row["portable_predictions_finite"]:
                    row["status"]="failed"
            rows.append(row)
            print(json.dumps({"id":identifier,"status":row["status"],"elapsed_s":row["elapsed_s"]}),flush=True)
    versions={"scikit-learn":sklearn.__version__}
    for package in ("numpy","scipy","aeon","sktime","pycatch22","pysr","juliacall","PyWavelets"):
        try:versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:pass
    report={"scope":"Generated-data execution/serialization checks. Not accuracy or publication benchmarks.",
            "registry":registry_summary(),"versions":versions,"cases":rows,
            "complete":sum(r["status"]=="complete" for r in rows),
            "unavailable":sum(r["status"]=="unavailable" for r in rows),
            "failed":sum(r["status"] not in {"complete","unavailable"} for r in rows)}
    output=Path(args.out);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(str(output))
    return 1 if report["failed"] else 0


if __name__=="__main__":raise SystemExit(main())
