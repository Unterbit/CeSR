"""Three honest equation-search backends with portable fitted predictors.

``SparseEquationRegressor`` searches a bounded function dictionary.
``EquationNetworkRegressor`` is CeSR's compact EQL-style analytic network,
not an exact reproduction of Sahoo et al. (2018).
``PySRAdapter`` invokes the real PySR/SymbolicRegression.jl search and retains
only the selected expression, never a Julia runtime in the exported artifact.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Lasso, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted


def _xy(X, y=None, expected=None):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not X.size or not np.isfinite(X).all():
        raise ValueError("Equation search requires a finite numeric feature matrix.")
    if expected is not None and X.shape[1] != expected:
        raise ValueError("Equation feature count differs from training.")
    if y is None:
        return X
    y = np.asarray(y, dtype=float)
    if y.shape != (len(X),) or not np.isfinite(y).all():
        raise ValueError("Equation search requires one finite numeric target per row.")
    return X, y


class PortableEquation(RegressorMixin, BaseEstimator):
    """Numeric predictor for an expression created by a trusted search backend."""
    def __init__(self, expression, n_features):
        self.expression = expression
        self.n_features = n_features

    def fit(self, X, y=None):
        _xy(X, expected=self.n_features)
        self.n_features_in_ = self.n_features
        return self

    def predict(self, X):
        import sympy as sp
        X = _xy(X, expected=self.n_features)
        if not hasattr(self, "_function") or self._function is None:
            symbols = sp.symbols(f"x0:{self.n_features}")
            self._function = sp.lambdify(symbols, self.expression, modules="numpy")
        with np.errstate(all="ignore"):
            prediction = np.asarray(self._function(*X.T), dtype=float)
        if prediction.ndim == 0:
            prediction = np.full(len(X), float(prediction))
        prediction = prediction.reshape(-1)
        if prediction.shape != (len(X),) or not np.isfinite(prediction).all():
            raise ValueError("The learned expression is undefined on these inputs.")
        return prediction

    def equation_text(self):
        return str(self.expression)

    get_equation = equation_text

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_function", None)
        return state


class SparseEquationRegressor(RegressorMixin, BaseEstimator):
    """Sparse selection among linear, quadratic, interaction and optional terms."""
    def __init__(self, alpha=0.001, max_terms=12, nonlinear=True, max_features=8):
        self.alpha = alpha
        self.max_terms = max_terms
        self.nonlinear = nonlinear
        self.max_features = max_features

    def _dictionary(self, X):
        Z = (X-self.mean_)/self.scale_
        values = []
        for kind, i, j in self.terms_:
            if kind == "linear": v = Z[:, i]
            elif kind == "square": v = Z[:, i]**2
            elif kind == "product": v = Z[:, i]*Z[:, j]
            elif kind == "sin": v = np.sin(Z[:, i])
            elif kind == "cos": v = np.cos(Z[:, i])
            elif kind == "signed_log": v = np.sign(Z[:, i])*np.log1p(np.abs(Z[:, i]))
            elif kind == "ratio":
                denominator = X[:, j]
                epsilon = self.ratio_epsilon_[j]
                safe = np.where(np.abs(denominator) >= epsilon, denominator,
                                np.where(denominator < 0, -epsilon, epsilon))
                v = X[:, i] / safe
            else: raise ValueError("Unknown equation dictionary term.")
            values.append(v)
        return np.column_stack(values)

    def _make_terms(self, width):
        terms = [(kind, i, None) for kind in ("linear", "square") for i in range(width)]
        terms += [("product", i, j) for i in range(width) for j in range(i+1, width)]
        if self.nonlinear:
            terms += [(kind, i, None) for kind in ("sin", "cos", "signed_log") for i in range(width)]
        return terms

    def fit(self, X, y):
        X, y = _xy(X, y)
        if X.shape[1] > self.max_features:
            raise ValueError(f"Sparse equation search supports at most {self.max_features} selected features.")
        self.n_features_in_ = X.shape[1]
        self.mean_, self.scale_ = X.mean(axis=0), np.maximum(X.std(axis=0), 1e-12)
        self.target_mean_, self.target_scale_ = float(y.mean()), max(float(y.std()), 1e-12)
        self.terms_ = self._make_terms(X.shape[1])
        D = self._dictionary(X)
        self.dictionary_scale_ = StandardScaler().fit(D)
        Ds = self.dictionary_scale_.transform(D)
        ys = (y-self.target_mean_)/self.target_scale_
        selector = Lasso(alpha=self.alpha, max_iter=10000).fit(Ds, ys)
        nonzero = np.flatnonzero(np.abs(selector.coef_) > 1e-8)
        order = nonzero[np.argsort(-np.abs(selector.coef_[nonzero]), kind="stable")]
        self.selected_ = np.sort(order[:int(self.max_terms)])
        self.coefficients_ = np.zeros(D.shape[1])
        if len(self.selected_):
            # Debias only terms selected on these same training rows. No
            # validation labels enter structure selection or coefficient fitting.
            head = Ridge(alpha=1e-6).fit(Ds[:, self.selected_], ys)
            self.coefficients_[self.selected_] = head.coef_ / self.dictionary_scale_.scale_[self.selected_]
            self.intercept_ = float(head.intercept_ - self.coefficients_@self.dictionary_scale_.mean_)
        else:
            self.intercept_ = float(ys.mean())
        self.complexity_ = int(len(self.selected_))
        self.backend_ = "bounded sparse function dictionary"
        return self

    def predict(self, X):
        check_is_fitted(self, "coefficients_")
        X = _xy(X, expected=self.n_features_in_)
        out = self.target_mean_ + self.target_scale_*(self._dictionary(X)@self.coefficients_ + self.intercept_)
        if not np.isfinite(out).all():
            raise ValueError("Sparse equation prediction is nonfinite.")
        return out

    def equation_text(self):
        import sympy as sp
        check_is_fitted(self, "coefficients_")
        x = sp.symbols(f"x0:{self.n_features_in_}")
        z = [(x[i]-float(self.mean_[i]))/float(self.scale_[i]) for i in range(len(x))]
        expr = sp.Float(self.intercept_)
        for index in self.selected_:
            kind, i, j = self.terms_[index]
            if kind == "linear": term = z[i]
            elif kind == "square": term = z[i]**2
            elif kind == "product": term = z[i]*z[j]
            elif kind == "sin": term = sp.sin(z[i])
            elif kind == "cos": term = sp.cos(z[i])
            elif kind == "signed_log": term = sp.sign(z[i])*sp.log(1+sp.Abs(z[i]))
            elif kind == "ratio":
                epsilon = float(self.ratio_epsilon_[j])
                safe = sp.Piecewise((x[j], sp.Abs(x[j]) >= epsilon),
                                    (epsilon, x[j] >= 0), (-epsilon, True))
                term = x[i] / safe
            else: raise ValueError("Unknown equation dictionary term.")
            expr += float(self.coefficients_[index])*term
        return str(sp.Float(self.target_mean_)+sp.Float(self.target_scale_)*expr)

    get_equation = equation_text


class RationalEquationRegressor(SparseEquationRegressor):
    """Opt-in sparse dictionary with bounded, explicitly protected ratios.

    Near-zero denominators are clipped to a training-derived floor. The saved
    expression includes the same piecewise rule and is not an unprotected law.
    """
    def fit(self, X, y):
        X, y = _xy(X, y)
        self.ratio_epsilon_ = np.maximum(np.mean(np.abs(X), axis=0), 1.0) * 1e-6
        result = super().fit(X, y)
        self.backend_ = "bounded sparse dictionary with protected ratios"
        return result

    def _make_terms(self, width):
        return super()._make_terms(width) + [('ratio', i, j) for i in range(width) for j in range(width) if i != j]


class EquationNetworkRegressor(RegressorMixin, BaseEstimator):
    """Compact differentiable equation network (CeSR EQL-style adaptation).

    A learned affine layer feeds identity, sine, square, and pair-product units;
    a linear output combines them. Smooth L1 regularization and magnitude
    pruning are followed by optimization of retained parameters. No TensorFlow
    or Torch runtime is needed. The bounded architecture is not arbitrary
    program synthesis and does not guarantee extrapolation.
    """
    def __init__(self, units=2, alpha=0.001, max_iter=200, restarts=2, prune_threshold=0.01,
                 random_state=42, max_features=8):
        self.units = units
        self.alpha = alpha
        self.max_iter = max_iter
        self.restarts = restarts
        self.prune_threshold = prune_threshold
        self.random_state = random_state
        self.max_features = max_features

    def _unpack(self, p):
        d, u = self.n_features_in_, int(self.units)
        m = 5*u
        cut = d*m
        return p[:cut].reshape(d, m), p[cut:cut+m], p[cut+m:cut+m+4*u], p[-1]

    def _forward(self, X, p):
        W, b, v, c = self._unpack(p)
        u = int(self.units)
        z = X@W+b
        features = np.column_stack([z[:, :u], np.sin(z[:, u:2*u]), z[:, 2*u:3*u]**2,
                                    z[:, 3*u:4*u]*z[:, 4*u:5*u]])
        return features@v+c, (z, features, v)

    def _objective(self, p, X, y, alpha):
        prediction, (z, features, v) = self._forward(X, p)
        residual = prediction-y
        n, u = len(X), int(self.units)
        r = 2*residual/n
        dz = np.zeros_like(z)
        dz[:, :u] = r[:, None]*v[:u]
        dz[:, u:2*u] = r[:, None]*v[u:2*u]*np.cos(z[:, u:2*u])
        dz[:, 2*u:3*u] = r[:, None]*v[2*u:3*u]*2*z[:, 2*u:3*u]
        dz[:, 3*u:4*u] = r[:, None]*v[3*u:4*u]*z[:, 4*u:5*u]
        dz[:, 4*u:5*u] = r[:, None]*v[3*u:4*u]*z[:, 3*u:4*u]
        gradient = np.concatenate([(X.T@dz).ravel(), dz.sum(axis=0), features.T@r, [r.sum()]])
        smooth = np.sqrt(p[:-1]**2+1e-8)
        loss = float(np.mean(residual**2)+alpha*np.sum(smooth))
        gradient[:-1] += alpha*p[:-1]/smooth
        return loss, gradient

    def fit(self, X, y):
        from scipy.optimize import minimize
        X, y = _xy(X, y)
        if X.shape[1] > self.max_features:
            raise ValueError(f"Equation network supports at most {self.max_features} selected inputs.")
        self.n_features_in_ = X.shape[1]
        self.mean_, self.scale_ = X.mean(axis=0), np.maximum(X.std(axis=0), 1e-12)
        self.target_mean_, self.target_scale_ = float(y.mean()), max(float(y.std()), 1e-12)
        Z, ys = (X-self.mean_)/self.scale_, (y-self.target_mean_)/self.target_scale_
        count = self.n_features_in_*5*int(self.units)+9*int(self.units)+1
        rng = np.random.default_rng(self.random_state)
        best = None
        self.optimization_ = []
        for restart in range(int(self.restarts)):
            p = rng.normal(0, .25, count)
            p[-1] = 0
            result = minimize(self._objective, p, args=(Z, ys, self.alpha), jac=True,
                              method="L-BFGS-B", bounds=[(-6, 6)]*count,
                              options={"maxiter":int(self.max_iter), "maxls":30, "ftol":1e-10})
            if np.isfinite(result.fun) and np.isfinite(result.x).all() and (best is None or result.fun < best.fun):
                best = result
            self.optimization_.append({"restart":restart, "success":bool(result.success),
                                       "message":str(result.message), "iterations":int(result.nit)})
        if best is None:
            raise ValueError("Equation network optimization produced no finite model.")
        p = best.x.copy()
        active = np.abs(p) >= float(self.prune_threshold)
        active[-1] = True
        p[~active] = 0
        def reduced(q):
            full = p.copy()
            full[active] = q
            loss, grad = self._objective(full, Z, ys, 0.0)
            return loss, grad[active]
        polish = minimize(reduced, p[active], jac=True, method="L-BFGS-B",
                          bounds=[(-8, 8)]*int(active.sum()), options={"maxiter":max(20, int(self.max_iter)//2)})
        if np.isfinite(polish.fun) and np.isfinite(polish.x).all():
            p[active] = polish.x
        self.parameters_ = p
        self.complexity_ = int(np.count_nonzero(p))
        self.backend_ = "CeSR EQL-style analytic network (not reference EQL implementation)"
        return self

    def predict(self, X):
        check_is_fitted(self, "parameters_")
        X = _xy(X, expected=self.n_features_in_)
        out = self.target_mean_+self.target_scale_*self._forward((X-self.mean_)/self.scale_, self.parameters_)[0]
        if not np.isfinite(out).all():
            raise ValueError("Equation network prediction is nonfinite.")
        return out

    def equation_text(self):
        import sympy as sp
        check_is_fitted(self, "parameters_")
        x = sp.symbols(f"x0:{self.n_features_in_}")
        X = [(x[i]-float(self.mean_[i]))/float(self.scale_[i]) for i in range(len(x))]
        W, b, v, c = self._unpack(self.parameters_)
        z = [sum(float(W[i,j])*X[i] for i in range(len(x)))+float(b[j]) for j in range(len(b))]
        u = int(self.units)
        f = z[:u]+[sp.sin(a) for a in z[u:2*u]]+[a**2 for a in z[2*u:3*u]]
        f += [z[3*u+i]*z[4*u+i] for i in range(u)]
        expression = float(self.target_mean_)+float(self.target_scale_)*(float(c)+sum(float(a)*b for a,b in zip(v,f)))
        return str(expression)

    get_equation = equation_text


class PySRAdapter(RegressorMixin, BaseEstimator):
    """Actual Julia-backed search with a standalone symbolic prediction artifact."""
    def __init__(self, niterations=30, timeout_s=20, maxsize=20, operators="general",
                 random_state=42, max_features=8):
        self.niterations = niterations
        self.timeout_s = timeout_s
        self.maxsize = maxsize
        self.operators = operators
        self.random_state = random_state
        self.max_features = max_features

    def fit(self, X, y):
        from pysr import PySRRegressor
        X, y = _xy(X, y)
        if X.shape[1] > self.max_features:
            raise ValueError(f"PySR supports at most {self.max_features} selected features in this search policy.")
        if self.operators not in {"general", "polynomial"}:
            raise ValueError("Unknown symbolic operator preset.")
        self.n_features_in_ = X.shape[1]
        model = PySRRegressor(niterations=int(self.niterations), timeout_in_seconds=float(self.timeout_s),
            maxsize=int(self.maxsize), binary_operators=["+", "-", "*", "/"] if self.operators=="general" else ["+", "-", "*"],
            unary_operators=["sin", "cos"] if self.operators=="general" else [],
            populations=4, population_size=20, model_selection="best", random_state=int(self.random_state),
            deterministic=True, parallelism="serial", progress=False, verbosity=0,
            temp_equation_file=True, delete_tempfiles=True)
        model.fit(X, y)
        expression = model.sympy()
        self.predictor_ = PortableEquation(expression, X.shape[1]).fit(X)
        native = np.asarray(model.predict(X), dtype=float).reshape(-1)
        portable = self.predictor_.predict(X)
        if not np.allclose(native, portable, rtol=1e-5, atol=1e-7):
            raise ValueError("Exported equation does not reproduce PySR's predictions.")
        self.expression_ = str(expression)
        self.search_frontier_ = [{"equation":str(row["equation"]), "loss":float(row["loss"]),
                                  "complexity":int(row["complexity"])} for _,row in model.equations_.iterrows()]
        self.backend_ = "PySR / SymbolicRegression.jl"
        # model is intentionally not retained: prediction and serialization do
        # not require Julia or the original search session.
        return self

    def predict(self, X):
        check_is_fitted(self, "predictor_")
        return self.predictor_.predict(X)

    def equation_text(self):
        check_is_fitted(self, "expression_")
        return self.expression_

    get_equation = equation_text
