"""Numerical worker; imported libraries are initialized once per worker lifetime."""
from __future__ import annotations

import os
from pathlib import Path
import time
import traceback


def worker_main(connection, dataset_path, threads):
    for secret in ('CESR_CONTRIBUTOR_TOKEN','CESR_FORGE_READER_TOKEN','CESR_SIGNING_PASSPHRASE'):
        os.environ.pop(secret,None)
    if os.name == "posix":
        try:
            os.setsid()
        except OSError:
            pass
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "JULIA_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
        os.environ[key] = str(threads)
    try:
        import joblib
        from threadpoolctl import threadpool_limits
        data = joblib.load(dataset_path)
        with threadpool_limits(limits=threads):
            connection.send({"event": "worker_ready"})
            while True:
                try:
                    request = connection.recv()
                except EOFError:
                    break
                try:
                    if request.get("op") == "sleep":
                        time.sleep(float(request["seconds"]))
                        result = {"status": "complete"}
                    elif request.get("op") == "ensemble":
                        result = _ensemble(request, data)
                    elif request.get("op") == "confirm_frozen_ensemble":
                        from .nested_ensemble import confirm_frozen_ensemble
                        result = confirm_frozen_ensemble(request, data, connection)
                    elif request.get("op") == "refit_frozen_ensemble":
                        from .nested_ensemble import refit_frozen_ensemble
                        result = refit_frozen_ensemble(request, data, connection)
                    elif request.get("op") == "verify_checkpoint":
                        # The parent authenticated the private receipt and bytes.
                        model = joblib.load(request["checkpoint_path"])
                        result = {"status": "complete", **_save_model(model, data["X"], request["model_path"])}
                    else:
                        result = _evaluate(request, data, connection)
                    connection.send(result)
                except Exception as exc:
                    connection.send({"status": "failed", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(limit=8)})
    except BaseException as exc:
        try:
            connection.send({"status": "failed", "error": f"Worker initialization: {type(exc).__name__}: {exc}"})
        except (OSError, EOFError):
            pass
    finally:
        connection.close()


def _equation(model):
    nodes = [model]
    if hasattr(model, "named_steps"):
        nodes += list(model.named_steps.values())
    for node in nodes:
        if hasattr(node, "equation_text"):
            try:
                return str(node.equation_text())
            except (AttributeError, ValueError, TypeError):
                pass
        if hasattr(node, "regressor_"):
            text = _equation(node.regressor_)
            if text:
                return text
    return None


def _save_model(model, X, path):
    import joblib
    import numpy as np
    from .validation import take_rows
    from .registry import pipeline_equation
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=0)
    sample = take_rows(X, np.arange(min(64, len(X))))
    model.predict(sample)
    durations = []
    for _ in range(3):
        start = time.perf_counter()
        model.predict(sample)
        durations.append((time.perf_counter() - start) * 1000 / len(sample))
    restored = joblib.load(path)
    expected = np.asarray(model.predict(sample))
    actual = np.asarray(restored.predict(sample))
    if expected.dtype.kind in "fc":
        if not np.allclose(expected, actual, rtol=1e-9, atol=1e-10, equal_nan=False):
            raise ValueError("Saved model failed prediction round-trip verification.")
    elif not np.array_equal(expected, actual):
        raise ValueError("Saved model failed prediction round-trip verification.")
    return {"model_path": str(path), "model_bytes": path.stat().st_size,
            "latency_ms_per_row": float(np.median(durations)), "latency_batch_rows": len(sample),
            "equation": _equation(model), "equation_details": pipeline_equation(model), "export_verified": True}


def _evaluate(request, data, connection):
    import numpy as np
    import warnings
    from .contracts import PipelineSpec
    from .registry import build_pipeline
    from .validation import take_rows
    from .metrics import score_predictions, loss_from_score, prediction_outputs
    spec = PipelineSpec(**request["spec"])
    X, y = data["X"], data["y"]
    task = data["task"]
    n_classes = data.get("n_classes")
    metric = data["metric"]
    positive = data.get("positive_index", 1)
    pairs = data["splits"][:request.get("fold_count", len(data["splits"]))]
    oof = np.full(len(y), np.nan)
    probabilities = np.full((len(y), n_classes), np.nan) if n_classes else None
    decisions = None
    used = np.zeros(len(y), dtype=bool)
    scores, messages = [], []
    has_proba = True
    fit_seconds = 0.0
    build = dict(profile=data["profile"], seed=request["seed"], resource=request.get("resource", 1.0),
                 cache_dir=request.get("cache_dir"), split=data["split"])
    for i, (train, valid) in enumerate(pairs):
        connection.send({"event": "build", "fold": i})
        model = build_pipeline(spec, request["params"], **build)
        connection.send({"event": "fit", "fold": i})
        start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(take_rows(X, train), y[train])
        fit_seconds += time.perf_counter() - start
        messages.extend(f"{w.category.__name__}: {w.message}" for w in caught)
        connection.send({"event": "validation_prediction", "fold": i})
        pred, proba, decision = prediction_outputs(model, take_rows(X, valid), task=task, n_classes=n_classes)
        value = score_predictions(y[valid], pred, metric, proba=proba, decision=decision, positive_index=positive)
        if not np.isfinite(value):
            raise ValueError("Validation score was not finite.")
        scores.append(value)
        oof[valid] = pred
        used[valid] = True
        if probabilities is not None and proba is not None:
            probabilities[valid] = proba
        else:
            has_proba = False
        if decision is not None:
            if decisions is None:
                decisions = np.full((len(y),) + decision.shape[1:], np.nan)
            decisions[valid] = decision
        connection.send({"event": "fold", "fold": i, "score": value,
                         "intermediate_loss": loss_from_score(float(np.mean(scores)), metric)})
    score = float(np.mean(scores))
    result = {"status": "complete", "score": score, "loss": loss_from_score(score, metric),
              "fold_scores": scores, "fold_count": len(scores), "fit_seconds": fit_seconds,
              "oof": oof, "oof_mask": used, "oof_proba": probabilities if has_proba else None,
              "oof_decision": decisions, "warnings": list(dict.fromkeys(messages))[:20]}
    if request.get("refit"):
        connection.send({"event": "refit", "message": "Training this candidate on all supplied training examples."})
        model = build_pipeline(spec, request["params"], **build)
        start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(X, y)
        result["refit_seconds"] = time.perf_counter() - start
        result["warnings"] = list(dict.fromkeys(result["warnings"] + [f"{w.category.__name__}: {w.message}" for w in caught]))[:20]
        connection.send({"event": "export"})
        result.update(_save_model(model, X, request["model_path"]))
    return result


def _ensemble(request, data):
    import joblib
    from .models import EqualWeightEnsemble
    estimators = [joblib.load(path) for path in request["model_paths"]]
    if request.get("weights") is not None:
        from .ensembles import WeightedEnsemble
        ensemble = WeightedEnsemble(estimators, data["task"], data.get("n_classes"), request["weights"])
    else:
        ensemble = EqualWeightEnsemble(estimators, data["task"], data.get("n_classes"))
    return {"status": "complete", **_save_model(ensemble, data["X"], request["model_path"])}
