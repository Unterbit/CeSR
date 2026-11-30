"""Cloneable representations. Every learned statistic belongs to ``fit``.

Signal input is a matrix of independent, fixed-length, univariate windows.
No sampling frequency is invented: spectral frequencies use cycles/sample.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted


class TabularPreparation(TransformerMixin, BaseEstimator):
    """Stable numeric/categorical schema, training-only imputation and encoding.

    Categories are capped to bound dense one-hot memory. Unknown values map to
    the fitted infrequent category where present, otherwise to all zeros.
    """
    def __init__(self, max_categories=64):
        self.max_categories = max_categories

    def _frame(self, X, fitting=False):
        if isinstance(X, pd.DataFrame):
            frame = X.copy()
            if frame.columns.duplicated().any():
                raise ValueError("Input column names must be unique.")
            if not fitting and list(frame.columns) != self.columns_:
                if set(frame.columns) != set(self.columns_):
                    raise ValueError("Input columns differ from the fitted schema.")
                frame = frame[self.columns_]
        else:
            a = np.asarray(X)
            if a.ndim != 2:
                raise ValueError("Tabular inputs must have two dimensions.")
            columns = list(range(a.shape[1])) if fitting else self.columns_
            if not fitting and a.shape[1] != len(columns):
                raise ValueError("Input feature count differs from training.")
            frame = pd.DataFrame(a, columns=columns)
        if frame.shape[1] == 0 or len(frame) == 0:
            raise ValueError("At least one row and feature are required.")
        return frame

    def _clean(self, frame):
        frame = frame.copy()
        for column in self.numeric_columns_:
            value = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float, na_value=np.nan)
            if np.isinf(value).any():
                raise ValueError(f"Column {column!r} contains infinity.")
            frame[column] = value
        for column in self.categorical_columns_:
            # A uniform string type avoids sklearn comparisons between numbers
            # and strings; missing is preserved for the fitted imputer.
            frame[column] = frame[column].map(lambda v: np.nan if pd.isna(v) else str(v)).astype(object)
        return frame

    def fit(self, X, y=None):
        frame = self._frame(X, fitting=True)
        self.columns_ = list(frame.columns)
        self.n_features_in_ = len(self.columns_)
        self.numeric_columns_ = [c for c in self.columns_ if pd.api.types.is_numeric_dtype(frame[c])]
        self.categorical_columns_ = [c for c in self.columns_ if c not in self.numeric_columns_]
        blocks = []
        if self.numeric_columns_:
            blocks.append(("numeric", SimpleImputer(strategy="median", keep_empty_features=True), self.numeric_columns_))
        if self.categorical_columns_:
            categorical = Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="<missing>", keep_empty_features=True)),
                ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=self.max_categories,
                                           sparse_output=False, dtype=np.float64)),
            ])
            blocks.append(("categorical", categorical, self.categorical_columns_))
        self.transformer_ = ColumnTransformer(blocks, remainder="drop", sparse_threshold=0)
        self.transformer_.fit(self._clean(frame), y)
        return self

    def transform(self, X):
        check_is_fitted(self, "transformer_")
        out = np.asarray(self.transformer_.transform(self._clean(self._frame(X))), dtype=float)
        if not np.isfinite(out).all():
            raise ValueError("Tabular preprocessing produced nonfinite values.")
        return out

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "transformer_")
        return self.transformer_.get_feature_names_out()


class AdaptivePCA(TransformerMixin, BaseEstimator):
    """Scale and reduce using only the rows supplied to fit."""
    def __init__(self, variance=0.95):
        self.variance = variance

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        self.scaler_ = StandardScaler().fit(X)
        transformed = self.scaler_.transform(X)
        self.pca_ = None
        if min(transformed.shape) > 1 and np.any(np.std(transformed, axis=0) > 0):
            self.pca_ = PCA(n_components=self.variance, svd_solver="full").fit(transformed)
        return self

    def transform(self, X):
        check_is_fitted(self, "scaler_")
        transformed = self.scaler_.transform(np.asarray(X, dtype=float))
        return self.pca_.transform(transformed) if self.pca_ is not None else transformed


class SignalRepresentation(TransformerMixin, BaseEstimator):
    """Deterministic per-window views after training-column median imputation.

    Imputation is explicit and train-fitted. Different missing-data assumptions
    may be preferable in specific domains; no interpolation across cases occurs.
    """
    VIEWS = ("raw", "znorm", "diff", "stats", "autocorr", "fft", "welch",
             "timefreq", "raw_stats", "raw_fft", "wavelet")

    def __init__(self, view="raw", max_lags=12, fft_bins=128, wavelet="db4"):
        self.view = view
        self.max_lags = max_lags
        self.fft_bins = fft_bins
        self.wavelet = wavelet

    def _matrix(self, X, fitting=False):
        a = np.asarray(X, dtype=float)
        if a.ndim != 2 or not a.shape[0] or not a.shape[1]:
            raise ValueError("Signal input must be a nonempty cases-by-samples matrix.")
        if np.isinf(a).any():
            raise ValueError("Signal input contains infinity.")
        if not fitting and hasattr(self, "n_features_in_") and a.shape[1] != self.n_features_in_:
            raise ValueError("Window length differs from the fitted representation.")
        return a

    def fit(self, X, y=None):
        if self.view not in self.VIEWS:
            raise ValueError(f"Unknown signal view {self.view!r}.")
        a = self._matrix(X, fitting=True)
        if self.view != "raw" and a.shape[1] < 2:
            raise ValueError("This signal representation needs at least two samples.")
        self.n_features_in_ = a.shape[1]
        self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True).fit(a)
        clean = self.imputer_.transform(a)
        if self.view in {"stats", "raw_stats"}:
            from paretosignal.strong_regression import SignalSummary
            self.summary_ = SignalSummary(catch24=False).fit(clean)
        if self.view in {"welch", "timefreq"}:
            from paretosignal.features import FeatureView
            self.delegate_ = FeatureView(self.view).fit(clean)
        if self.view == "wavelet":
            import pywt
            pywt.Wavelet(self.wavelet)
        return self

    def transform(self, X):
        check_is_fitted(self, "imputer_")
        a = self.imputer_.transform(self._matrix(X))
        if self.view == "raw":
            out = a
        elif self.view == "znorm":
            out = (a-a.mean(axis=1, keepdims=True)) / np.maximum(a.std(axis=1, keepdims=True), 1e-12)
        elif self.view == "diff":
            out = np.diff(a, axis=1)
        elif self.view in {"stats", "raw_stats"}:
            stats = self.summary_.transform(a)
            out = stats if self.view == "stats" else np.column_stack([a, stats])
        elif self.view == "autocorr":
            z = a-a.mean(axis=1, keepdims=True)
            energy = np.maximum(np.sum(z*z, axis=1), 1e-30)
            out = np.column_stack([np.sum(z[:, :-lag]*z[:, lag:], axis=1)/energy
                                   for lag in range(1, min(int(self.max_lags), a.shape[1]-1)+1)])
        elif self.view in {"fft", "raw_fft"}:
            fft = np.log1p(np.abs(np.fft.rfft(a, axis=1)[:, 1:1+int(self.fft_bins)]))
            # Retain the DC/scale information alongside spectrum; raw_fft also
            # retains every original time sample.
            freq = np.column_stack([a.mean(axis=1), a.std(axis=1), fft])
            out = freq if self.view == "fft" else np.column_stack([a, freq])
        elif self.view in {"welch", "timefreq"}:
            out = self.delegate_.transform(a)
        else:
            import pywt
            wave = pywt.Wavelet(self.wavelet)
            level = min(4, pywt.dwt_max_level(a.shape[1], wave.dec_len))
            coefficients = pywt.wavedec(a, wave, axis=1, level=level)
            out = np.column_stack([stat(c, axis=1) for c in coefficients for stat in
                                   (np.mean, np.std, lambda x, axis: np.sqrt(np.mean(x*x, axis=axis)))])
        out = np.asarray(out, dtype=float)
        if not np.isfinite(out).all():
            raise ValueError("Signal representation produced nonfinite features.")
        return out


class BoundedFeatureSelection(TransformerMixin, BaseEstimator):
    """Training-only feature reduction for equation search and bounded kernels."""
    def __init__(self, max_features=8):
        self.max_features = max_features

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        if X.shape[1] <= int(self.max_features):
            self.indices_ = np.arange(X.shape[1])
        else:
            z = X-X.mean(axis=0)
            target = np.asarray(y, dtype=float)-np.mean(y)
            denom = np.sqrt(np.sum(z*z, axis=0)*np.sum(target*target))
            score = np.divide(np.abs(z.T@target), denom, out=np.zeros(X.shape[1]), where=denom>1e-30)
            self.indices_ = np.sort(np.argsort(-score, kind="stable")[:int(self.max_features)])
        return self

    def transform(self, X):
        check_is_fitted(self, "indices_")
        a = np.asarray(X, dtype=float)
        if a.ndim != 2 or a.shape[1] != self.n_features_in_:
            raise ValueError("Equation feature schema differs from training.")
        return a[:, self.indices_]
