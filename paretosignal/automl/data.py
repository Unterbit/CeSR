"""Input loading and training-only metadata for the budgeted AutoML engine.

The loader never guesses that arbitrary columns are ordered time samples. Files
with time-series metadata, explicit user choices, or the intake specification
establish that meaning. No fitted transform is applied by this module.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import io
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd


TARGET_ALIASES = ("target", "label", "class", "outcome", "diagnosis", "y")
GROUP_ALIASES = ("patient_id", "subject_id", "participant_id", "machine_id", "device_id",
                 "recording_id", "group_id", "patient", "subject", "participant", "group")
TIME_ALIASES = ("timestamp", "datetime", "date", "time", "recorded_at")
TRUTH_ALIASES = ("ground_truth", "ground_truth_target", "noiseless_target", "truth_noiseless", "true_target")


@dataclass
class Dataset:
    X: Any
    y: np.ndarray
    groups: np.ndarray | None = None
    times: np.ndarray | None = None
    feature_names: list[str] = field(default_factory=list)
    name: str = "dataset"
    input_kind: str = "tabular"
    target: str | None = None
    excluded_columns: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    task_hint: str | None = None


def protected_role(name: str) -> bool:
    """Conservatively protect obvious identifiers and diagnostic truth columns."""
    key = str(name).strip().lower()
    return (key in GROUP_ALIASES or key in TIME_ALIASES or key in TRUTH_ALIASES
            or key in {"id", "index", "row_id", "row_index", "unnamed: 0"}
            or key.endswith("_id") or key.startswith("ground_truth_"))


def _matching_column(columns, name):
    if name in columns:
        return name
    matches = [c for c in columns if str(c).casefold() == str(name).casefold()]
    return matches[0] if len(matches) == 1 else None


def resolve_target(columns, target=None) -> str:
    if target is not None:
        found = _matching_column(columns, target)
        if found is None:
            raise ValueError(f"Target column {target!r} is not in the data.")
        return found
    aliases = [c for c in columns if str(c).casefold() in TARGET_ALIASES]
    if len(aliases) == 1:
        return aliases[0]
    if not aliases:
        raise ValueError("Choose the column you want to predict; no unambiguous target column was found.")
    raise ValueError("Choose one target column; several possible targets were found: " + ", ".join(map(str, aliases)))


def _read_source(source):
    if isinstance(source, pd.DataFrame):
        return source.copy(), "dataset", ".csv"
    if isinstance(source, (str, Path)):
        path = Path(source)
        return path.read_bytes(), path.stem, path.suffix.lower()
    if hasattr(source, "read"):
        if hasattr(source, "seek"):
            source.seek(0)
        content = source.read()
        name = Path(str(getattr(source, "name", "dataset.csv")))
        return content, name.stem, name.suffix.lower() or ".csv"
    raise TypeError("Supply a CSV/TSV, UCR .ts, NPZ, labelled image ZIP, or pandas DataFrame.")


def unsupported_format(suffix):
    """Explain the supported conversion without guessing how unknown data is labelled."""
    if suffix in {'.xlsx', '.xls', '.ods'}:
        return 'Excel workbooks are not supported directly. Export one worksheet as CSV with one labelled example per row and unique column names.'
    if suffix in {'.parquet', '.feather', '.json', '.jsonl'}:
        return 'This structured format is not supported directly. Flatten it to CSV with one labelled example per row and choose the target column.'
    if suffix in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}:
        return 'Training needs multiple labelled images. Convert them to PNG/JPEG and place them in a ZIP with one class-name folder per label.'
    if suffix in {'.dcm', '.dicom', '.nii', '.gz'}:
        return 'Raw medical image volumes are not supported. For an exploratory image-classification baseline, export appropriate de-identified still images as PNG/JPEG in a class-folder ZIP; preserve patient separation independently.'
    if suffix in {'.wav', '.mp3', '.flac', '.edf'}:
        return 'Raw audio or physiological recordings are not supported. Export labelled fixed-length univariate windows as .ts or numeric features as CSV, and keep recordings or patients separated during validation.'
    if suffix in {'.mp4', '.mov', '.avi'}:
        return 'Video is not supported directly. Extract and label still PNG/JPEG images for an exploratory image baseline, keeping frames from the same recording separate during evaluation.'
    return f"Unsupported file type {suffix or '(no extension)'}. Use labelled CSV/TSV, fixed-length univariate .ts, numeric X/y NPZ, or a class-folder ZIP of PNG/JPEG images."


def _check_target(y):
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError("A single target column is required.")
    if len(y) < 4:
        raise ValueError("At least four labelled examples are required.")
    if pd.isna(y).any():
        raise ValueError("Target labels contain missing values. Supply labels for every training example.")
    if pd.api.types.is_numeric_dtype(y.dtype) and not np.isfinite(y.astype(float)).all():
        raise ValueError("Target labels must be finite.")
    return y


def normalize_times(times):
    """Return finite numeric times or UTC-normalized datetime64 values.

    Never order date strings lexicographically. Mixed accepted calendar formats
    use pandas' month-first default; ISO 8601 is recommended for unambiguous
    interchange. Invalid/missing times or mixed numeric/calendar values fail.
    """
    values = np.asarray(times)
    if values.ndim != 1:
        raise ValueError("The time array must be one-dimensional.")
    if pd.isna(values).any():
        raise ValueError("Prediction times cannot contain missing values.")
    if np.issubdtype(values.dtype, np.number):
        if np.iscomplexobj(values):
            raise ValueError("Prediction times must be real numbers or calendar timestamps.")
        numeric = values.copy()
        if not np.isfinite(numeric).all():
            raise ValueError("Numeric prediction times must be finite.")
        return numeric
    if values.dtype.kind != "M":
        numeric = pd.to_numeric(pd.Series(values), errors="coerce")
        if numeric.notna().all():
            numeric = numeric.to_numpy()
            if not np.isfinite(numeric).all():
                raise ValueError("Numeric prediction times must be finite.")
            return numeric
        if numeric.notna().any():
            raise ValueError("Time values mix numeric offsets with calendar dates; use one consistent time representation.")
    try:
        parsed = pd.to_datetime(values, format="mixed", errors="raise", utc=True)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("Time values must be numeric or valid calendar timestamps; use ISO 8601 dates for clarity.") from exc
    if pd.isna(parsed).any():
        raise ValueError("Prediction times cannot contain missing values.")
    return parsed.to_numpy(dtype="datetime64[ns]")


def _parse_ts(content, name):
    text = content.decode("utf-8-sig") if isinstance(content, bytes) else content
    metadata = {}
    rows, labels = [], []
    reading_data = False
    for line_number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if not reading_data:
            if line.casefold() == "@data":
                reading_data = True
                continue
            if line.startswith("@"):
                parts = line[1:].split(None, 1)
                metadata[parts[0].casefold()] = parts[1].strip() if len(parts) > 1 else ""
            continue
        if ":" not in line:
            raise ValueError(f"Missing target after ':' on .ts line {line_number}.")
        values, label = line.rsplit(":", 1)
        if ":" in values or "(" in values:
            raise ValueError("This loader supports fixed-length univariate .ts records without timestamp tuples.")
        try:
            row = [float(v) if v.strip() != "?" else float("nan") for v in values.split(",")]
        except ValueError as exc:
            raise ValueError(f"Non-numeric signal on .ts line {line_number}.") from exc
        if not label.strip():
            raise ValueError(f"Missing label on .ts line {line_number}.")
        rows.append(row)
        labels.append(label.strip())
    if metadata.get("timestamps", "false").casefold() != "false":
        raise ValueError("Timestamped .ts tuples are not supported. Export aligned fixed-length windows first.")
    if metadata.get("univariate", "true").casefold() != "true":
        raise ValueError("Multichannel .ts data is not supported by this loader; supply supported fixed-length univariate windows.")
    if not reading_data or not rows:
        raise ValueError("The .ts file has no labelled data section.")
    if len({len(row) for row in rows}) != 1 or len(rows[0]) < 2:
        raise ValueError("Signals must have the same length and at least two samples.")
    is_regression = (metadata.get("targetlabel") or "false").split()[0].casefold() == "true"
    is_classification = (metadata.get("classlabel") or "false").split()[0].casefold() == "true"
    if not is_regression and not is_classification:
        raise ValueError("The .ts file must declare @classLabel true or @targetLabel true.")
    X = np.asarray(rows, dtype=float)
    if np.isinf(X).any():
        raise ValueError("Signal values contain infinity; use finite values or missing values.")
    y = _check_target(np.asarray(labels, dtype=float if is_regression else str))
    return Dataset(X, y, feature_names=[f"sample_{i}" for i in range(X.shape[1])],
                   name=name, input_kind="signal_window", target="target",
                   task_hint="regression" if is_regression else "classification")


def load_dataset(path_or_file, target=None, input_kind="auto", group_column=None,
                 time_column=None, features=None) -> Dataset:
    """Load labelled data and exclude metadata roles before model fitting.

    NPZ input must contain X and y. Object/pickle arrays are not accepted. This
    function preserves row order; validation code is responsible for time splits.
    """
    if input_kind not in {"auto", "tabular", "signal_window"}:
        raise ValueError("Input kind must be tabular or signal_window.")
    content, name, suffix = _read_source(path_or_file)
    if suffix == '.zip':
        from .image_data import read_images
        if input_kind == 'signal_window' or any(v is not None for v in (group_column, time_column, features)):
            raise ValueError('Image ZIPs use tabular image features and do not accept group/time columns or feature selection. For grouped image validation, prepare numeric image features and a group column as CSV instead.')
        if target not in (None, 'image_label', 'target'):
            raise ValueError('Image ZIP labels come from class folder names; do not specify a different target column.')
        X, labels, _ = read_images(content, suffix, labelled=True)
        return Dataset(X, _check_target(labels), feature_names=list(X.columns), name=name,
                       input_kind='tabular', target='image_label', task_hint='classification',
                       warnings=['Images are resized to 32×32 RGB for a basic classification baseline; detail is lost. This loader cannot enforce patient, subject or recording separation. Use numeric image features and a group column as CSV when observations are related.'])
    if suffix == ".ts":
        if any(v is not None for v in (group_column, time_column, features)):
            raise ValueError("Group/time columns and feature selection require a tabular file or structured NPZ.")
        result = _parse_ts(content, name)
        if input_kind == "tabular":
            result.input_kind = "tabular"
            result.X = pd.DataFrame(result.X, columns=result.feature_names)
        return result
    if suffix == ".npz":
        with np.load(io.BytesIO(content), allow_pickle=False) as archive:
            if not {"X", "y"} <= set(archive.files):
                raise ValueError("NPZ files must include X and y arrays.")
            X, y = np.asarray(archive["X"]), _check_target(archive["y"])
            if X.ndim == 3 and X.shape[1] == 1:
                X = X[:, 0, :]
                if input_kind == "auto":
                    input_kind = "signal_window"
            if X.ndim != 2 or len(X) != len(y):
                raise ValueError("NPZ X must be an examples-by-features matrix aligned with y. Image tensors and variable-length examples are unsupported; use a labelled image ZIP or prepare numeric feature rows.")
            names = [str(v) for v in archive["feature_names"]] if "feature_names" in archive else [f"x{i}" for i in range(X.shape[1])]
            if len(names) != X.shape[1] or len(set(names)) != len(names):
                raise ValueError("NPZ feature_names must be unique and match X's columns.")
            groups = np.asarray(archive["groups"]) if "groups" in archive else None
            times = normalize_times(archive["times"]) if "times" in archive else None
            for role, array in (("groups", groups), ("times", times)):
                if array is not None and (array.ndim != 1 or len(array) != len(y) or pd.isna(array).any()):
                    raise ValueError(f"NPZ {role} must be a nonmissing vector aligned with y.")
        if features is not None:
            if any(c not in names for c in features):
                raise ValueError("A requested feature is absent from the NPZ feature_names.")
            indices = [names.index(c) for c in features]
            X, names = X[:, indices], list(features)
        forbidden = [c for c in names if protected_role(c) or c.casefold() in TARGET_ALIASES]
        if forbidden:
            raise ValueError("NPZ predictors include metadata/target column names: " + ", ".join(forbidden))
        copies = [names[i] for i in range(X.shape[1]) if np.array_equal(X[:, i], y)]
        if copies:
            raise ValueError("An input exactly duplicates the target; remove or review it before training: " + ", ".join(copies))
        kind = "tabular" if input_kind == "auto" else input_kind
        X = pd.DataFrame(X, columns=names) if kind == "tabular" else np.asarray(X, dtype=float)
        numeric = X.select_dtypes(include=["number"]).to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else X
        if np.isinf(numeric).any():
            raise ValueError("Numerical predictors cannot contain infinity.")
        if np.asarray(X).size == 0:
            raise ValueError("At least one input feature is required.")
        return Dataset(X, y, groups, times, names, name, kind, target or "target")
    if suffix not in {".csv", ".tsv", ".txt"} and not isinstance(content, pd.DataFrame):
        raise ValueError(unsupported_format(suffix))
    if isinstance(content, pd.DataFrame):
        frame = content
    else:
        text = content.decode("utf-8-sig") if isinstance(content, bytes) else content
        delimiter = "\t" if suffix == ".tsv" else ","
        # pandas otherwise silently renames duplicate headers, hiding ambiguity.
        import csv
        header = next(csv.reader(io.StringIO(text), delimiter=delimiter), [])
        if len(header) != len(set(header)):
            raise ValueError("Column names must be unique.")
        frame = pd.read_csv(io.StringIO(text), sep=delimiter)
    frame.columns = [str(c) for c in frame.columns]
    if frame.columns.duplicated().any():
        raise ValueError("Column names must be unique.")
    target = resolve_target(frame.columns, target)
    y = _check_target(frame[target].to_numpy())
    role_names = {}
    for role, value in (("group", group_column), ("time", time_column)):
        if value is not None:
            found = _matching_column(frame.columns, value)
            if found is None:
                raise ValueError(f"The {role} column {value!r} is not in the data.")
            if found == target:
                raise ValueError(f"The target cannot also be the {role} column.")
            if frame[found].isna().any():
                raise ValueError(f"The {role} column contains missing values.")
            role_names[role] = found
    if len(set(role_names.values())) != len(role_names):
        raise ValueError("The group and time columns must be distinct.")
    excluded = {target, *role_names.values()}
    excluded.update(c for c in frame.columns if protected_role(c))
    if features is None:
        selected = [c for c in frame.columns if c not in excluded]
        # Other target-alias columns are also protected against accidental labels.
        selected = [c for c in selected if c.casefold() not in TARGET_ALIASES]
    else:
        selected = list(features)
        if len(selected) != len(set(selected)):
            raise ValueError("Each input feature must be listed once.")
        unknown = set(selected) - set(frame.columns)
        if unknown:
            raise ValueError("Unknown input features: " + ", ".join(sorted(unknown)))
        forbidden = set(selected) & excluded
        if forbidden:
            raise ValueError("Metadata/target columns cannot be predictors: " + ", ".join(sorted(forbidden)))
    if not selected:
        raise ValueError("No predictor columns remain after excluding labels and metadata.")
    copies = [c for c in selected if np.array_equal(frame[c].to_numpy(), y)]
    if copies:
        raise ValueError("An input exactly duplicates the target; remove or review it before training: " + ", ".join(copies))
    warnings = []
    repeated = [c for c in frame.columns if c.casefold() in GROUP_ALIASES and frame[c].duplicated().any()]
    if repeated and "group" not in role_names:
        raise ValueError("Repeated identifiers require a group column for isolated validation: " + ", ".join(repeated))
    kind = "tabular" if input_kind == "auto" else input_kind
    X = frame[selected].copy()
    if kind == "signal_window":
        try:
            X = X.to_numpy(dtype=float)
        except (ValueError, TypeError) as exc:
            raise ValueError("Signal samples must be numeric and ordered across columns.") from exc
        if X.shape[1] < 2:
            raise ValueError("A signal window needs at least two ordered samples.")
        if np.isinf(X).any():
            raise ValueError("Signal samples cannot contain infinity.")
    else:
        numeric = X.select_dtypes(include=["number"]).to_numpy(dtype=float)
        if np.isinf(numeric).any():
            raise ValueError("Numerical predictors cannot contain infinity.")
        wide_text = [c for c in X if not pd.api.types.is_numeric_dtype(X[c]) and X[c].nunique() > max(100, len(X) // 2)]
        if wide_text:
            warnings.append("High-cardinality text will be treated as categories, not natural-language documents: " + ", ".join(wide_text))
        file_columns = []
        for c in X:
            if pd.api.types.is_numeric_dtype(X[c]):
                continue
            values = X[c].dropna().astype(str).str.strip()
            if len(values) and values.str.match(r'(?i)^.*\.(?:png|jpe?g|webp|tiff?|dcm|wav|mp3|flac|edf|mp4|mov|avi)(?:[?#].*)?$').mean() >= .8:
                file_columns.append(c)
        if file_columns:
            warnings.append("These columns contain file names or paths. CeSR treats them as categories and does not read the files: " +
                            ", ".join(file_columns) + ". For images use a labelled class-folder ZIP; for audio or video prepare numeric features or labelled windows.")
    return Dataset(X=X, y=y,
                   groups=frame[role_names["group"]].to_numpy() if "group" in role_names else None,
                   times=normalize_times(frame[role_names["time"]].to_numpy()) if "time" in role_names else None,
                   feature_names=selected, name=name, input_kind=kind, target=target,
                   excluded_columns=[c for c in frame if c not in selected], warnings=warnings)


def dataset_fingerprint(X, y) -> str:
    """Content identity independent of row order/index, excluding dataset names.

    Identical reordered tasks may not teach the router about their own answer.
    This does not identify all possible semantic duplicates across public data.
    """
    frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
    frame = frame.reset_index(drop=True)
    # Normalize the schema so equivalent DataFrame/array input has one identity.
    frame.columns = [f"x{i}" for i in range(frame.shape[1])]
    frame["__target__"] = np.asarray(y)
    rows = pd.util.hash_pandas_object(frame, index=False, categorize=True).to_numpy(dtype="uint64")
    # pandas Copy-on-Write may expose a read-only NumPy view. Sort an owned
    # copy without changing the Series, its flags, or the caller's data.
    rows = np.sort(rows)
    digest = hashlib.sha256()
    digest.update(np.asarray(frame.shape, dtype="int64").tobytes())
    digest.update(json.dumps([str(dtype) for dtype in frame.dtypes]).encode())
    digest.update(rows.tobytes())
    return digest.hexdigest()


def profile_data(X, y, task, input_kind) -> dict[str, Any]:
    """Describe only supplied training examples; no names or paper scores enter."""
    frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
    y = _check_target(y)
    if len(frame) != len(y) or frame.shape[1] < 1:
        raise ValueError("Predictors and targets must be aligned and nonempty.")
    numeric = frame.select_dtypes(include=["number", "bool"])
    profile = {
        "fingerprint": dataset_fingerprint(frame, y), "n_rows": int(len(frame)),
        "n_samples": int(len(frame)), "n_features": int(frame.shape[1]),
        "n_numeric": int(numeric.shape[1]), "n_categorical": int(frame.shape[1] - numeric.shape[1]),
        "numeric_feature_names": [str(c) for c in numeric.columns],
        "categorical_feature_names": [str(c) for c in frame.columns if c not in numeric.columns],
        "numeric_fraction": float(numeric.shape[1] / frame.shape[1]),
        "missing_fraction": float(frame.isna().to_numpy().mean()),
        "task": str(task), "input_kind": str(input_kind),
        "feature_sample_ratio": float(frame.shape[1] / len(frame)),
        "constant_feature_fraction": float(np.mean(frame.nunique(dropna=False).to_numpy() <= 1)),
        "n_classes": None, "class_imbalance": 1.0, "minority_fraction": None,
        "mean_lag1_correlation": None, "spectral_peak_ratio": None,
        "target_std": None, "meta_features_source": "training_data_only",
    }
    if task == "classification":
        counts = pd.Series(y).value_counts(dropna=False).to_numpy()
        profile.update(n_classes=int(len(counts)), class_imbalance=float(counts.max() / counts.min()),
                       minority_fraction=float(counts.min() / counts.sum()))
    elif task == "regression":
        yy = np.asarray(y, dtype=float)
        profile["target_std"] = float(np.std(yy))
    if input_kind == "signal_window":
        values = np.asarray(X, dtype=float)
        if values.ndim != 2 or values.shape[1] < 2:
            raise ValueError("Signal metadata requires an examples-by-samples matrix.")
        sampled = values[np.linspace(0, len(values) - 1, min(256, len(values))).astype(int)].copy()
        if np.isinf(sampled).any():
            raise ValueError("Signal samples cannot contain infinity.")
        valid = np.isfinite(sampled)
        means = np.divide(np.nansum(sampled, axis=1), valid.sum(axis=1),
                          out=np.zeros(len(sampled)), where=valid.sum(axis=1) > 0)
        sampled = np.where(valid, sampled, means[:, None])
        centered = sampled - sampled.mean(axis=1, keepdims=True)
        variance = np.mean(centered ** 2, axis=1)
        lag = np.divide(np.mean(centered[:, :-1] * centered[:, 1:], axis=1), variance,
                        out=np.zeros(len(centered)), where=variance > 1e-20)
        spectral = np.abs(np.fft.rfft(centered, axis=1))[:, 1:] ** 2
        energy = spectral.sum(axis=1)
        concentration = np.divide(spectral.max(axis=1), energy,
                                  out=np.zeros(len(centered)), where=energy > 1e-20)
        profile.update(mean_lag1_correlation=float(np.median(lag)),
                       spectral_peak_ratio=float(np.median(concentration)),
                       sequence_length=int(values.shape[1]), n_channels=1)
    # Prevent NaN/inf from leaking into JSON reports or meta-model inputs.
    json.dumps(profile, allow_nan=False)
    return profile
