"""Private, deterministic training contract digests for cautious recipe reuse."""
from __future__ import annotations
import hashlib
import importlib.metadata
from pathlib import Path
import numpy as np
import pandas as pd
from .experience import digest


def ordered_digest(values):
    if values is None:
        return None
    frame = values if isinstance(values, pd.DataFrame) else pd.DataFrame(np.asarray(values))
    # pandas hashes typed rows with explicit null handling; schema and dimensions
    # are separately bound. This digest does not claim anonymization.
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(frame, index=False, categorize=True).to_numpy(dtype='<u8').tobytes())
    return digest({'rows_sha256': h.hexdigest(), 'shape': list(frame.shape), 'dtypes': [str(t) for t in frame.dtypes], 'columns': [str(c) for c in frame.columns]})


def environment_identity():
    here = Path(__file__).parent
    versions = {}
    for name in ('numpy', 'pandas', 'scikit-learn', 'scipy', 'optuna', 'joblib'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    code = {name: hashlib.sha256((here / name).read_bytes()).hexdigest() for name in ('registry.py','representations.py','validation.py','worker.py','scheduling.py')}
    return digest({'versions': versions, 'code': code}), digest(code)


def evaluation_identity(X, y, groups, times, task, positive_index, split_report, seed):
    return digest({'version': 1, 'X': ordered_digest(X), 'y': ordered_digest(y), 'groups': ordered_digest(groups), 'times': ordered_digest(times), 'task': task.task, 'input_kind': task.input_kind, 'metric': task.metric, 'split': task.split, 'gap': task.gap, 'sampling_rate': task.sampling_rate, 'positive_index': positive_index, 'split_membership': split_report['membership'], 'seed': seed})
