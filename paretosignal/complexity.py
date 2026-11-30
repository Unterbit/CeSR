"""Transparent, conditional Big-O labels. THESE ARE NOT measured running times.

n = training rows, d = transformed feature dimension, L = signal-window length,
T = number of trees, H = average/max tree depth, k = nonzero model terms,
R = stored reference sequences, e = symbolic expression node count.
Only known algorithm families receive analytic labels. Others say unknown.
"""
from __future__ import annotations
import json
from typing import Any
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge, LinearRegression, Lasso, LogisticRegression, ElasticNet
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neural_network import MLPClassifier,MLPRegressor
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingRegressor, HistGradientBoostingClassifier, GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.naive_bayes import GaussianNB


def _base_estimator(est):
    while isinstance(est,Pipeline):
        est = est.steps[-1][1]
    if est.__class__.__name__=='LabelEncodedClassifier' and hasattr(est,'estimator_'):
        est=est.estimator_
    if hasattr(est, 'model') and est.__class__.__name__ == 'AutoML':
        try: est = est.model.estimator
        except Exception: pass
    if hasattr(est, 'estimator') and est.__class__.__module__.startswith('flaml'):
        try: est = est.estimator
        except Exception: pass
    return est


def feature_big_o(view: str, width: int) -> tuple[str, str, int | None]:
    if view == 'raw': return 'O(d)', 'Pass through d input values; no frequency transform.', width
    if view == 'stats': return 'O(L log L)', 'Statistics O(L), with FFT O(L log L) for spectral statistics.', 10
    if view == 'fft': return 'O(L log L)', 'Real FFT and up to 32 log-magnitude bins.', min(32,max(0,width//2))
    if view == 'raw_fft': return 'O(L log L)', 'Raw values plus FFT feature extraction.', width + min(32,max(0,width//2))
    if view == 'wavelet': return 'O(L)', 'Fixed-filter, fixed-level wavelet decomposition.', 8
    return 'unknown', 'Unknown feature transform.', None


def describe(estimator: Any, view: str, input_dim: int, train_rows: int) -> dict:
    """Returns unambiguous structural descriptors; complexity cases are conditional estimates.

    Importantly, Big-O is symbolic asymptotic growth, not a calibrated operation count.
    Unknown models and general AutoML search budgets are not assigned bogus Big-O.
    """
    feature_o, feature_note, d_est = feature_big_o(view,input_dim)
    est = _base_estimator(estimator)
    name = type(est).__name__
    details: dict[str, Any] = {'model_type':name, 'n_train':train_rows,'n_raw_features':input_dim,
        'estimated_transformed_features':d_est, 'feature_time_big_o':feature_o,
        'feature_assumptions':feature_note,
        'model_predict_big_o_per_sample':'unknown', 'model_train_big_o':'unknown',
        'predict_total_big_o_per_sample': f'{feature_o} + unknown',
        'auxiliary_space_big_o':'unknown',
        'units':'Big-O is a conditional theoretical growth class, not milliseconds or FLOPs',
        'caveat':'Training and prediction costs depend on implementation, hardware, vectorization and caching.'}
    if isinstance(estimator,Pipeline):
        child = estimator.named_steps.get('model')
        poly = None
        if isinstance(child,Pipeline):
            poly = next((p for p in child.steps if isinstance(p[1],PolynomialFeatures)),None)
        if poly is not None:
            out_features = int(poly[1].n_output_features_)
            details['polynomial_features'] = out_features
            details['feature_time_big_o'] = 'O(d^2) for degree 2' if poly[1].degree==2 else 'O(d^p)'
            details['feature_assumptions'] = 'Polynomial feature expansion; p = degree.'
            details['estimated_transformed_features'] = out_features
            d_est = out_features
            if len(child.steps): est=child.steps[-1][1]
            name=type(est).__name__
            details['model_type']=name
    if name == 'SympyEquation' or hasattr(est,'expression'):
        try:
            import sympy as sp
            ops=int(sp.count_ops(est.expression,visual=False))
            details.update(expression=str(est.expression),symbolic_ops=ops,
                           model_predict_big_o_per_sample='O(e)',model_train_big_o='heuristic / budget-dependent',
                           auxiliary_space_big_o='O(e) (upper bound for expression evaluation)',
                           assumptions='e = expression operation count; transcendental functions have unequal constant costs.')
        except Exception: pass
    elif isinstance(est, (Ridge,LinearRegression,Lasso,LogisticRegression,ElasticNet)):
        nz=int(np.count_nonzero(getattr(est,'coef_',[])))
        details.update(nonzero_coefficients=nz,model_predict_big_o_per_sample='O(d)',
             model_train_big_o='solver-dependent (not claimed)', auxiliary_space_big_o='O(d)',
             assumptions='Dense dot product over d transformed features; sparse coefficients could help.')
    elif isinstance(est,(MLPRegressor,MLPClassifier)):
        layer_shapes=[tuple(w.shape) for w in est.coefs_]
        nweights=int(sum(w.size for w in est.coefs_)+sum(v.size for v in est.intercepts_))
        details.update(layer_shapes=layer_shapes,trainable_parameters=nweights,
            model_predict_big_o_per_sample='O(W)',
            model_train_big_o='O(E · n · W) approximate for dense SGD-style epochs',
            auxiliary_space_big_o='O(W) including parameters; activations add layer-dependent memory',
            assumptions='W = number of dense layer multiply-accumulates/parameters; E = epochs. Optimizer and batch size change actual cost.')
    elif isinstance(est,(DecisionTreeRegressor,DecisionTreeClassifier)):
        depth=int(est.tree_.max_depth)
        nodes=int(est.tree_.node_count)
        details.update(tree_count=1,tree_nodes=nodes,max_depth=depth,
            model_predict_big_o_per_sample='O(H)',model_train_big_o='implementation-dependent; commonly ~O(n d log n)',
            auxiliary_space_big_o='O(1) per sample (excluding stored tree)',
            assumptions='H is traversed tree depth; unbalanced trees can have H=O(n).')
    elif isinstance(est,(RandomForestRegressor,RandomForestClassifier,ExtraTreesClassifier,ExtraTreesRegressor)):
        trees=list(est.estimators_)
        details.update(tree_count=len(trees),total_tree_nodes=int(sum(x.tree_.node_count for x in trees)),
            max_depth=int(max(x.tree_.max_depth for x in trees)),
            model_predict_big_o_per_sample='O(T · H)',
            model_train_big_o='~O(T · n · d · log n) (implementation-dependent)',
            auxiliary_space_big_o='O(T · H) upper bound if paths allocated; usually less',
            assumptions='T trees; H traversal depth; training estimate assumes near-balanced trees.')
    elif isinstance(est,(KNeighborsClassifier,KNeighborsRegressor)):
        refs=len(getattr(est,'_fit_X',[])) or train_rows
        details.update(reference_count=refs,model_predict_big_o_per_sample='O(n · d)',
            model_train_big_o='O(n · d) data storage; tree indexing depends on algorithm',
            auxiliary_space_big_o='O(n · d) for reference data',
            assumptions='Brute-force nearest neighbors; indexing structures can change the cost.')
    elif isinstance(est,(SVC,SVR)):
        nsv=int(np.sum(getattr(est,'n_support_',[]))) if hasattr(est,'n_support_') else len(getattr(est,'support_',[]))
        details.update(n_support_vectors=nsv,model_predict_big_o_per_sample='O(nSV · d) for RBF kernel',
            model_train_big_o='solver dependent; typically between O(n²d) and O(n³d)',
            assumptions='Kernel support vectors; nSV is number of support vectors.')
    elif isinstance(est,GaussianNB):
        details.update(model_predict_big_o_per_sample='O(C · d)',model_train_big_o='O(n · d)',
            auxiliary_space_big_o='O(C · d)',assumptions='Gaussian Naive Bayes stores per-class mean/variance.')
    elif isinstance(est,(HistGradientBoostingRegressor,HistGradientBoostingClassifier,GradientBoostingRegressor,GradientBoostingClassifier)):
        ntrees=int(getattr(est,'n_iter_',getattr(est,'n_estimators_',getattr(est,'n_estimators',0))))
        details.update(tree_count=ntrees,model_predict_big_o_per_sample='O(T · H)',
            model_train_big_o='implementation dependent; boosting with T trees',
            assumptions='T estimated boosting iterations, H decision-tree depth; histograms reduce training cost.')
    elif name == 'KNeighborsTimeSeriesClassifier':
        refs=len(getattr(est,'_X_fit',[])) or train_rows
        details.update(reference_count=refs, model_predict_big_o_per_sample='O(R · L²)',
            model_train_big_o='O(n · L) (storage, absent fit-time index)',
            auxiliary_space_big_o='O(L²) naive DTW; implementations can reduce memory',
            assumptions='Unconstrained DTW distance to R reference series, length L. Sakoe-Chiba bands reduce computation.')
    elif hasattr(est,'get_booster') or name.startswith(('LGBM','XGB','CatBoost')):
        details.update(model_predict_big_o_per_sample='O(T · H) approximate',
             model_train_big_o='implementation-dependent boosted-tree fitting',
             assumptions='Boosted trees; T and H depend on the tuned model configuration.')
    # Typed model-only work estimates; not interchangeable FLOPs or energy.
    if 'symbolic_ops' in details:
        details.update(operation_estimate=details['symbolic_ops'],operation_unit='symbolic operations (unequal cost)')
    elif isinstance(est,(Ridge,LinearRegression,Lasso,LogisticRegression,ElasticNet)):
        details.update(operation_estimate=int(np.size(est.coef_)),operation_unit='dense multiply-accumulates; excludes activation and transforms')
    elif isinstance(est,(MLPRegressor,MLPClassifier)):
        details.update(operation_estimate=int(sum(w.size for w in est.coefs_)),operation_unit='dense multiply-accumulates; excludes activations and transforms')
    elif 'tree_count' in details:
        trees=list(est.estimators_) if hasattr(est,'estimators_') else [est]
        details.update(operation_estimate=sum(t.tree_.max_depth for t in trees),operation_unit='upper-bound branch comparisons; excludes aggregation and transforms')
    details['predict_total_big_o_per_sample'] = details['feature_time_big_o']+' + '+details['model_predict_big_o_per_sample']
    return details


def safe_params(estimator: Any) -> str:
    """Short non-executable model configuration summary."""
    model=_base_estimator(estimator)
    if isinstance(estimator,Pipeline):
        inner=estimator.named_steps.get('model')
        if isinstance(inner,Pipeline): model=inner.steps[-1][1]
    try:
        params=model.get_params(deep=False)
        preferred=('alpha','n_estimators','min_samples_leaf','max_depth','n_neighbors','degree','hidden_layer_sizes','activation',
                   'max_iter','C','metric','random_state')
        small={key:repr(params[key])[:80] for key in preferred if key in params}
        return json.dumps(small)[:500] if small else str(model)[:350]
    except Exception:
        return str(model)[:350]
