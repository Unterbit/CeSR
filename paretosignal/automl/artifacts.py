"""Deployment bundles with schema, source, environment and integrity records."""
from __future__ import annotations

from dataclasses import fields
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import shutil
import sys
import zipfile

import joblib
import numpy as np
import pandas as pd

from .contracts import TaskSpec
from .metrics import metric_report


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(json_safe(value), indent=2, allow_nan=False), encoding="utf-8")


def _versions():
    result = {}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "sympy", "optuna", "streamlit", "Pillow", "PyWavelets", "aeon", "sktime", "pycatch22", "pysr", "psutil", "tsfresh", "torch", "tensorflow", "tensorflow-cpu", "keras", "xgboost", "lightgbm", "catboost"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return result


def evaluate_model(model, X, y, *, positive_index=1):
    predictions = model.predict(X)
    actual = np.asarray(y)
    if actual.ndim != 1 or len(actual) != len(predictions) or pd.isna(actual).any():
        raise ValueError("Evaluation needs one non-missing label per prediction.")
    probabilities = decisions = None
    if model.task == "classification":
        keys = {str(label): i for i, label in enumerate(model.classes_)}
        unknown = sorted({str(v) for v in actual} - set(keys))
        if unknown:
            raise ValueError("Evaluation contains labels absent from training: " + ", ".join(unknown))
        encoded_y = np.asarray([keys[str(v)] for v in actual])
        encoded_pred = np.asarray([keys[str(v)] for v in predictions])
        try:
            probabilities = model.predict_proba(X)
        except AttributeError:
            try:
                decisions = model.decision_function(X)
            except AttributeError:
                pass
    else:
        encoded_y, encoded_pred = actual.astype(float), predictions.astype(float)
        if not np.isfinite(encoded_y).all():
            raise ValueError("Evaluation targets must be finite.")
    metrics = metric_report(encoded_y, encoded_pred, model.task, proba=probabilities, decision=decisions,
                            positive_index=positive_index, class_names=model.classes_)
    return json_safe({"metrics": metrics, "n_rows": len(actual), "evidence": "supplied_file_frozen_model_evaluation",
                      "model_refitted": False, "held_out_status": "The caller must verify that these examples were excluded from training and development."})


class ModelBundle:
    def __init__(self, model, report, *, path=None):
        self.model = model
        self.report = report
        self.report_ = report
        allowed = {f.name for f in fields(TaskSpec)}
        self.task = TaskSpec(**{k: v for k, v in report["task"].items() if k in allowed})
        self.feature_names = list(model.feature_names)
        self.feature_names_ = self.feature_names
        self.classes_ = model.classes_
        self.input_kind = model.input_kind
        self.path = path

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def evaluate(self, X, y):
        label = self.report.get("positive_label")
        positive = 1
        if self.classes_ is not None and label is not None:
            positive = next(i for i, v in enumerate(self.classes_) if str(v) == str(label))
        return evaluate_model(self.model, X, y, positive_index=positive)


def _filesystem_path(path):
    """Use Windows extended-length paths for deep bundle contents."""
    path = Path(path)
    value = str(path)
    if os.name != 'nt' or len(value) < 180 or value.startswith('\\\\?\\'):
        return path
    if value.startswith('\\\\'):
        return Path('\\\\?\\UNC\\' + value[2:])
    return Path('\\\\?\\' + value)


def save_bundle(engine, path):
    logical_destination = Path(path).expanduser().resolve()
    destination = _filesystem_path(logical_destination)
    if destination.suffix.lower() == ".zip":
        import tempfile
        with tempfile.TemporaryDirectory(prefix="cesr-export-") as temp:
            folder = save_bundle(engine, Path(temp) / "bundle")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for file in sorted(folder.rglob("*")):
                    if file.is_file():
                        archive.write(file, file.relative_to(folder).as_posix())
        return logical_destination
    destination.mkdir(parents=True, exist_ok=True)
    report = json_safe(engine.report_)
    model_path = destination / "model.joblib"
    joblib.dump(engine.model_, model_path, compress=3)
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    report["model_sha256"] = model_hash
    report["saved_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["environment"] = {"python": sys.version, "packages": _versions()}
    write_json(destination / "report.json", report)
    write_json(destination / "task.json", engine.task.to_dict())
    write_json(destination / "schema.json", {"feature_names": engine.feature_names_, "input_kind": engine.task.input_kind,
                                             "target": engine.task.target, "classes": report.get("classes"),
                                             "extra_columns": "Ignored; required columns must be present."})
    write_json(destination / "routing.json", engine.routing_)
    write_json(destination / "optuna_trials.json", engine.optuna_history_)
    write_json(destination / "search_trace.json", engine.leaderboard_)
    table = pd.DataFrame(json_safe(engine.leaderboard_))
    for column in ("params", "fold_scores", "warnings"):
        if column in table:
            table[column] = table[column].map(lambda v: json.dumps(v) if isinstance(v, (list, dict)) else v)
    table.to_csv(destination / "leaderboard.csv", index=False)
    # Include source required to unpickle custom transformations and exported
    # symbolic models, without copying data, historical results, or a search cache.
    package = Path(__file__).resolve().parents[1]
    runtime = destination / "runtime" / "paretosignal"
    runtime.mkdir(parents=True, exist_ok=True)
    for source in package.glob("*.py"):
        shutil.copy2(source, runtime / source.name)
    (runtime / "automl").mkdir(exist_ok=True)
    for source in (package / "automl").glob("*.py"):
        shutil.copy2(source, runtime / "automl" / source.name)
    versions = _versions()
    needed = ["numpy", "pandas", "scipy", "scikit-learn", "joblib", "sympy"]
    if engine.feature_names_ and str(engine.feature_names_[0]).startswith('image_rgb32_'):
        needed.append('Pillow')
    selected = report["selected_pipeline"]
    selected_json = json.dumps(selected)
    for dependency in ('xgboost','lightgbm','catboost'):
        if selected.get('family')==dependency or selected.get('backend')==dependency or ('.'+dependency) in selected_json:
            needed.append(dependency)
    if "wavelet" in selected_json:
        needed += ["PyWavelets"]
    if "catch24" in selected_json:
        needed += ["pycatch22"]
    if selected.get("backend") == "aeon" or any(name in selected_json for name in ("drcif", "rotation_forest", "weasel2", "rdst", "stc", ".dtw", "freshprince", ".tsf", "hydra", "resnet", "inceptiontime")):
        needed += ["aeon"]
    if selected.get("backend") == "sktime" or "rocket" in selected_json:
        needed += ["sktime"]
    if "freshprince" in selected_json:
        needed += ["tsfresh"]
    if "hydra" in selected_json:
        needed += ["torch"]
    if "resnet" in selected_json or "inceptiontime" in selected_json:
        needed += ["tensorflow" if "tensorflow" in versions else "tensorflow-cpu", "keras"]
    requirements = [f"{name}=={versions[name]}" for name in dict.fromkeys(needed) if name in versions]
    if "torch" in needed and "+cpu" in versions.get("torch", ""):
        requirements.insert(0, "--extra-index-url https://download.pytorch.org/whl/cpu")
    (destination / "requirements-predict.txt").write_text("\n".join(requirements) + "\n", encoding="utf-8")
    (destination / "predict.py").write_text(_PREDICT_SCRIPT, encoding="utf-8")
    (destination / "README.txt").write_text(
        "CeSR trained model\n\n"
        "1. Use an environment containing the versions in requirements-predict.txt.\n"
        "2. Run: python predict.py --data new_data.csv --out predictions.csv\n"
        "The input needs the feature columns listed in schema.json. Extra columns are ignored. Image models also accept PNG/JPEG files or a ZIP of images.\n"
        "A fitted preprocessing pipeline is included; do not refit it on new data.\n"
        "The report distinguishes selection cross-validation from a separately supplied evaluation.\n"
        "Training data files are not copied into this bundle. Some fitted estimators retain training examples or support vectors.\n"
        "Custom runtime source is in runtime/.\n"
        "This model uses Python pickle serialization. Load model bundles only from sources you trust.\n",
        encoding="utf-8")
    if report.get("equation"):
        details = report.get("equation_details") or {}
        explanation = "\n\n" + json.dumps(json_safe(details), indent=2) if details else ""
        (destination / "equation.txt").write_text(str(report["equation"]) + explanation + "\n", encoding="utf-8")
        write_json(destination / "equation_details.json", details)
    else:
        (destination / "equation.txt").unlink(missing_ok=True)
        (destination / "equation_details.json").unlink(missing_ok=True)
    manifest = {p.relative_to(destination).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(destination.rglob("*")) if p.is_file() and p.name != "manifest.json"}
    write_json(destination / "manifest.json", {"format": "cesr-model-1", "model_sha256": model_hash, "files": manifest})
    engine.report_["model_sha256"] = model_hash
    engine.saved_path_ = str(logical_destination)
    return logical_destination


def load_bundle(path):
    """Load a trusted CeSR bundle and verify its model hash before unpickling."""
    logical_path = Path(path).expanduser().resolve()
    path = _filesystem_path(logical_path)
    if path.is_file() and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            if not {"model.joblib", "report.json", "manifest.json"}.issubset(names):
                raise ValueError("This ZIP is not a CeSR trained-model bundle.")
            if archive.getinfo("model.joblib").file_size > 2 * 1024**3:
                raise ValueError("Model bundle exceeds the 2 GiB load limit.")
            report = json.loads(archive.read("report.json"))
            manifest = json.loads(archive.read("manifest.json"))
            for name, expected in manifest["files"].items():
                if name not in names or hashlib.sha256(archive.read(name)).hexdigest() != expected:
                    raise ValueError(f"Bundle integrity check failed for {name}.")
            blob = archive.read("model.joblib")
        if hashlib.sha256(blob).hexdigest() != manifest["model_sha256"]:
            raise ValueError("Model hash does not match its saved manifest.")
        model = joblib.load(io.BytesIO(blob))
    else:
        directory = path.parent if path.is_file() else path
        report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        for name, expected in manifest["files"].items():
            file = (directory / name).resolve()
            if not file.is_relative_to(directory.resolve()) or not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Bundle integrity check failed for {name}.")
        model_path = directory / "model.joblib"
        if hashlib.sha256(model_path.read_bytes()).hexdigest() != manifest["model_sha256"]:
            raise ValueError("Model hash does not match its saved manifest.")
        model = joblib.load(model_path)
    return ModelBundle(model, report, path=str(logical_path))


_PREDICT_SCRIPT = '''"""Predict using this trusted, frozen CeSR model bundle."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "runtime"))
from paretosignal.automl.artifacts import load_bundle
from paretosignal.automl.cli import read_prediction_input
import pandas as pd

def main():
    p = argparse.ArgumentParser(description="Predict using a trained CeSR pipeline")
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="predictions.csv")
    p.add_argument("--probabilities", action="store_true")
    args = p.parse_args()
    model = load_bundle(Path(__file__).resolve().parent)
    data, input_frame = read_prediction_input(Path(args.data), model)
    predictions = pd.DataFrame({"prediction": model.predict(data)})
    if input_frame is not None and 'image_file' in input_frame:
        predictions.insert(0, 'image_file', input_frame['image_file'].to_numpy())
    if args.probabilities:
        values = model.predict_proba(data)
        for i, label in enumerate(model.classes_):
            predictions[f"probability_{label}"] = values[:, i]
    predictions.to_csv(args.out, index=False)
    print(f"Saved {len(predictions)} predictions to {args.out}")

if __name__ == "__main__":
    main()
'''
