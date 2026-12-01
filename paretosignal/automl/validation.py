"""Explicit validation boundaries shared by every candidate in a search."""
from __future__ import annotations

import hashlib
import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold, GroupKFold, StratifiedGroupKFold, TimeSeriesSplit


def take_rows(X, indices):
    return X.iloc[indices] if hasattr(X, "iloc") else np.asarray(X)[indices]


def make_splits(y, task, *, folds=3, seed=42, split="iid", groups=None, times=None, gap=0,
                shuffle_regression_groups=False, time_test_size=None):
    y = np.asarray(y)
    n = len(y)
    if n < 8:
        raise ValueError("At least eight labelled examples are needed for this search.")
    if split == "auto":
        split = "group" if groups is not None else "time" if times is not None else "iid"
    if split == "random":
        split = "iid"
    if split not in {"iid", "group", "time"}:
        raise ValueError("Split must be iid, group, or time.")
    if not isinstance(shuffle_regression_groups, bool) or (shuffle_regression_groups and (split != 'group' or task != 'regression')):
        raise ValueError('Group shuffling is available only for grouped regression.')
    if time_test_size is not None and (split != 'time' or isinstance(time_test_size,bool) or not isinstance(time_test_size,int) or time_test_size < 2):
        raise ValueError('A chronological validation block must contain at least two rows.')
    if split == "time" and groups is not None:
        raise ValueError("Combined new-group and chronological prediction needs a dedicated split; choose one deployment question explicitly.")
    if split == "iid" and groups is not None:
        raise ValueError("Group identifiers were supplied; IID validation would mix groups. Use split='group'.")
    if gap < 0:
        raise ValueError("The chronological gap cannot be negative.")
    warnings = []
    effective = int(folds)
    if task == "classification" and split == "iid":
        smallest = int(np.unique(y, return_counts=True)[1].min())
        effective = min(effective, smallest)
    if split == "group":
        if groups is None:
            raise ValueError("Group validation requires a group column.")
        groups = np.asarray(groups)
        effective = min(effective, len(np.unique(groups)))
    effective = min(effective, n - 1)
    if effective < 2:
        raise ValueError("There are too few independent examples per class/group for validation.")
    if effective != folds:
        warnings.append(f"Validation uses {effective} folds because the requested {folds} are unsupported by these labels/groups.")
    if split == "group":
        splitter = (StratifiedGroupKFold(n_splits=effective, shuffle=True, random_state=seed) if task == "classification"
                    else GroupKFold(n_splits=effective, shuffle=shuffle_regression_groups,
                                    random_state=seed if shuffle_regression_groups else None))
        pairs = list(splitter.split(np.zeros((n, 1)), y, groups))
    elif split == "time":
        if times is not None:
            times = np.asarray(times)
            if np.any(times[1:] < times[:-1]):
                raise ValueError("Chronological data must be sorted by prediction time.")
        pairs = list(TimeSeriesSplit(n_splits=effective, gap=int(gap), test_size=time_test_size).split(np.arange(n)))
        if times is not None:
            pairs = [(a[times[a] < times[b].min()], b) for a, b in pairs]
    else:
        splitter = StratifiedKFold(n_splits=effective, shuffle=True, random_state=seed) if task == "classification" else KFold(n_splits=effective, shuffle=True, random_state=seed)
        pairs = list(splitter.split(np.zeros((n, 1)), y))
    classes = set(y.tolist()) if task == "classification" else None
    for i, (train, valid) in enumerate(pairs):
        if len(train) < 2 or len(valid) < 2:
            raise ValueError(f"Validation fold {i+1} is too small after applying the split/gap.")
        if np.intersect1d(train, valid).size:
            raise RuntimeError("Training and validation rows overlap.")
        if groups is not None and set(groups[train]).intersection(groups[valid]):
            raise RuntimeError("Training and validation groups overlap.")
        if split == "time" and (train.max() + gap >= valid.min()):
            raise RuntimeError("Chronological gap was not respected.")
        if classes is not None and (set(y[train]) != classes or set(y[valid]) != classes):
            raise ValueError(f"Validation fold {i+1} lacks a class. Reduce folds or provide more independent labelled groups/examples; the engine will not relax group/time boundaries.")
    manifest = [{"fold": i, "train": a.tolist(), "validation": b.tolist()} for i, (a,b) in enumerate(pairs)]
    digest = hashlib.sha256(repr(manifest).encode()).hexdigest()
    return pairs, {"strategy": split, "folds": effective, "gap": int(gap), "split_sha256": digest, "membership": manifest, "warnings": warnings}
