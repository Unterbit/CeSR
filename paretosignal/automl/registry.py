"""Composable, inspectable pipeline templates and conditional search spaces.

Counts describe task/representation/learner templates, not distinct base
algorithms or hyperparameter trials. Optional implementations are listed
separately and never silently replaced by another method.
"""
from __future__ import annotations

import importlib.util
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier,
    RandomForestRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor, AdaBoostClassifier, AdaBoostRegressor)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import (LogisticRegression, Ridge, ElasticNet, HuberRegressor,
    BayesianRidge, SGDClassifier, RidgeClassifier)
from sklearn.naive_bayes import GaussianNB, BernoulliNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler, SplineTransformer
from sklearn.svm import LinearSVC, SVC, LinearSVR, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.utils.validation import check_is_fitted

from .contracts import PipelineSpec
from .representations import TabularPreparation, AdaptivePCA, SignalRepresentation, BoundedFeatureSelection
from .symbolic import SparseEquationRegressor, RationalEquationRegressor, EquationNetworkRegressor, PySRAdapter


CLASSIFIERS = ("logistic", "linear_svm", "rbf_svm", "knn", "random_forest", "extra_trees",
    "hist_gradient_boosting", "gradient_boosting", "gaussian_nb", "lda", "sgd", "mlp",
    "decision_tree", "adaboost", "qda", "random_features")
REGRESSORS = ("ridge", "elastic_net", "huber", "bayesian_ridge", "linear_svr", "rbf_svr",
    "knn", "random_forest", "extra_trees", "hist_gradient_boosting", "gradient_boosting",
    "mlp", "kernel_ridge", "gaussian_process", "decision_tree", "adaboost", "pls", "random_features", "spline_ridge")
SYMBOLIC_FAMILIES = {"sparse_equation", "rational_equation", "equation_network", "pysr"}
SCALED_FAMILIES = {"logistic","elastic_logistic","spline_logistic","linear_svm","rbf_svm","knn","sgd","mlp","ridge","ridge_classifier","elastic_net","huber","bayesian_ridge","linear_svr","rbf_svr","kernel_ridge","gaussian_process","qda","pls","random_features","spline_ridge"}
SIGNAL_VIEWS = (*SignalRepresentation.VIEWS, "catch24")
NAMES = {
    "raw":"Original inputs", "znorm":"Normalized shape", "diff":"First differences",
    "stats":"Signal summaries", "autocorr":"Autocorrelation", "fft":"Frequency spectrum",
    "welch":"Welch spectrum summaries", "timefreq":"Time-frequency summaries",
    "raw_stats":"Original + summaries", "raw_fft":"Original + spectrum",
    "wavelet":"Wavelet summaries", "catch24":"Canonical catch24 + summaries", "pca":"Principal components",
    "logistic":"Logistic regression", "linear_svm":"Linear support vector classifier",
    "rbf_svm":"RBF support vector classifier", "knn":"Nearest neighbors", "random_forest":"Random forest",
    "extra_trees":"Extra trees", "hist_gradient_boosting":"Histogram gradient boosting",
    "gradient_boosting":"Gradient boosting", "gaussian_nb":"Gaussian naive Bayes", "lda":"Regularized discriminant analysis",
    "sgd":"Stochastic logistic regression", "mlp":"Neural network", "ridge":"Ridge regression",
    "bernoulli_nb":"Bernoulli naive Bayes", "ridge_classifier":"Ridge classifier",
    "elastic_logistic":"Elastic-net logistic regression", "spline_logistic":"Additive spline logistic regression",
    "xgboost":"XGBoost", "lightgbm":"LightGBM", "catboost":"CatBoost",
    "elastic_net":"Elastic net", "huber":"Robust Huber regression", "bayesian_ridge":"Bayesian ridge",
    "linear_svr":"Linear support vector regression", "rbf_svr":"RBF support vector regression",
    "kernel_ridge":"Kernel ridge", "gaussian_process":"Gaussian process",
    "sparse_equation":"Sparse equation dictionary", "rational_equation":"Sparse protected-ratio equations", "equation_network":"Equation network (EQL-style)",
    "pysr":"PySR symbolic search", "baseline":"Simple baseline",
    "freshprince":"FreshPRINCE (TSFresh + Rotation Forest)", "tsf":"Time Series Forest",
    "hydra":"Hydra", "mr_hydra":"MultiRocket–Hydra",
    "resnet":"Residual convolutional network", "inceptiontime":"InceptionTime ensemble",
    "decision_tree":"Pruned decision tree", "adaboost":"AdaBoost",
    "qda":"Regularized quadratic discriminant analysis", "pls":"Partial least squares",
    "random_features":"Random Fourier features + linear model", "spline_ridge":"Additive spline ridge",
}


def _cost(family):
    return {"baseline":.05,"logistic":.2,"ridge":.15,"gaussian_nb":.1,"linear_svm":.25,
        "sgd":.2,"elastic_net":.3,"bayesian_ridge":.4,"huber":.5,"lda":.4,
        "knn":.35,"random_forest":1.2,"extra_trees":.8,"hist_gradient_boosting":.8,
        "gradient_boosting":1.5,"rbf_svm":1.,"rbf_svr":1.,"linear_svr":.4,
        "kernel_ridge":1.2,"gaussian_process":3.,"mlp":2.,"sparse_equation":.5,"rational_equation":.9,
        "equation_network":3.,"pysr":8., "freshprince":6., "tsf":2.,
        "hydra":3., "mr_hydra":4., "resnet":12., "inceptiontime":20.,
        "decision_tree":.15,"adaboost":.7,"qda":.5,"pls":.4,"random_features":.6,"spline_ridge":.6,
        "elastic_logistic":.5,"spline_logistic":.6,"xgboost":1.0,"lightgbm":.8,"catboost":1.2}.get(family, 3.)


def _make_spec(task, kind, representation, family, backend="sklearn", dependency=None, probability=None):
    proba = task=="classification" and family not in {"linear_svm","rbf_svm","minirocket","multirocket","weasel2","rdst","hydra","mr_hydra"}
    if probability is not None:
        proba = probability
    return PipelineSpec(
        id=f"{task}.{kind}.{representation}.{family}",
        name=f"{NAMES.get(representation, representation)} → {NAMES.get(family, family)}",
        task=task,input_kind=kind,representation=representation,family=family,backend=backend,
        cost=_cost(family)*(1.2 if representation in {"raw_stats","raw_fft","pca"} else 1.),
        complexity=1 if family in {"baseline","logistic","ridge","linear_svm","sgd","elastic_net","huber","bayesian_ridge","pls"} else 3,
        supports_proba=proba, optional_dependency=dependency,
        description="All learned preprocessing and fitting use only the supplied training partition.",
    )


def list_pipelines(task=None, input_kind=None, include_optional=True, include_experimental=False, include_experimental_equations=False):
    """Return real templates, with stable identifiers independent of datasets."""
    result=[]
    for which, families in (("classification",CLASSIFIERS),("regression",REGRESSORS)):
        for kind, representations in (("tabular",("raw","pca")),("signal_window",SIGNAL_VIEWS)):
            result.append(_make_spec(which,kind,"raw","baseline"))
            for representation in representations:
                dependency={"wavelet":"pywt","catch24":"pycatch22"}.get(representation)
                for family in families:
                    result.append(_make_spec(which,kind,representation,family,dependency=dependency))
    for kind, representations in (("tabular",("raw",)),("signal_window",("stats","autocorr","raw"))):
        for representation in representations:
            for family in ("sparse_equation","equation_network","pysr"):
                result.append(_make_spec("regression",kind,representation,family,
                    backend="julia" if family=="pysr" else "equation",
                    dependency="pysr" if family=="pysr" else None))
    for family in ("minirocket","multirocket","weasel2","rdst","stc","drcif","dtw"):
        result.append(_make_spec("classification","signal_window","raw",family,
            backend="sktime" if family in {"minirocket","multirocket"} else "aeon",
            dependency="sktime" if family in {"minirocket","multirocket"} else "aeon"))
    for family in ("rocket","minirocket","multirocket","drcif","rotation_forest"):
        result.append(_make_spec("regression","signal_window","raw",family,
            backend="sktime" if "rocket" in family else "aeon",
            dependency="sktime" if "rocket" in family else "aeon"))
    result.append(_make_spec("regression","signal_window","catch24","rotation_forest",
                            backend="aeon",dependency="aeon,pycatch22"))
    for family, dependency in (("freshprince", "aeon,tsfresh"), ("tsf", "aeon")):
        result.append(_make_spec("regression", "signal_window", "raw", family,
                                 backend="aeon", dependency=dependency))
    for family, dependency in (("hydra", "aeon,torch"), ("mr_hydra", "aeon,torch"),
                               ("resnet", "aeon,tensorflow"), ("inceptiontime", "aeon,tensorflow")):
        result.append(_make_spec("classification", "signal_window", "raw", family,
                                 backend="aeon", dependency=dependency))
    if include_experimental:
        for representation in ('raw', 'pca'):
            for family in ('bernoulli_nb', 'ridge_classifier', 'elastic_logistic', 'spline_logistic'):
                result.append(_make_spec('classification', 'tabular', representation, family,
                                         probability=(family != 'ridge_classifier')))
        for which in ('classification','regression'):
            for family in ('xgboost','lightgbm','catboost'):
                result.append(_make_spec(which,'tabular','raw',family,backend=family,dependency=family))
    if include_experimental_equations:
        result.append(_make_spec('regression','tabular','raw','rational_equation',backend='equation'))
    if task not in (None,"classification","regression"):
        raise ValueError("Registry task must be classification or regression.")
    if input_kind not in (None,"tabular","signal_window"):
        raise ValueError("Registry inputs must be tabular or signal_window.")
    return [s for s in result if (task is None or s.task==task) and
        (input_kind is None or s.input_kind==input_kind) and (include_optional or s.optional_dependency is None)]


def get_pipeline(pipeline_id):
    for spec in list_pipelines(include_experimental=True, include_experimental_equations=True):
        if spec.id==pipeline_id:
            return spec
    raise ValueError(f"Unknown pipeline {pipeline_id!r}.")


def availability(spec):
    missing=[]
    for dependency in (spec.optional_dependency or "").split(","):
        if dependency and importlib.util.find_spec(dependency) is None:
            missing.append(dependency)
    if missing:
        return False, "Optional package not installed: "+", ".join(missing)
    if spec.family=="pysr":
        return True, "PySR is installed; Julia initialization is verified only when a trial runs."
    return True, "Available"


def _rows(profile):
    return int(profile.get("n_samples", profile.get("n_rows", 100)))


def compatible(spec, profile, task=None):
    """Capability/size gates, never a prediction of which method will win."""
    n, d = _rows(profile), int(profile.get("n_features", 1))
    kind = getattr(task,"input_kind",profile.get("input_kind",spec.input_kind))
    which = getattr(task,"task",profile.get("task",spec.task))
    if spec.input_kind!=kind or spec.task!=which:
        return False,"Task or input type differs."
    if kind=="signal_window" and spec.representation!="raw" and d<2:
        return False,"This representation needs at least two ordered samples."
    if spec.representation=="catch24" and d<20:
        return False,"Catch24 summaries require at least twenty samples."
    if spec.family in {"minirocket","multirocket","rocket","weasel2","rdst","stc","drcif","hydra","mr_hydra","tsf"} and d<9:
        return False,"This signal backend requires at least nine samples under the current policy."
    if spec.family in {"gaussian_process","kernel_ridge"} and n>2500:
        return False,"Dense kernel fits are limited to 2,500 cases to bound memory."
    if spec.family in {"rbf_svm","rbf_svr","dtw"} and n>12000:
        return False,"Pairwise methods are limited to 12,000 cases under the current resource policy."
    split=getattr(task,"split",profile.get("split","iid"))
    if split in {"group","time","chronological","grouped"} and spec.family in {"weasel2","rdst","hydra","mr_hydra"}:
        return False,"This backend's internal ridge CV assumes exchangeable rows."
    if spec.family in {"hydra", "mr_hydra"} and getattr(task, "metric", "accuracy") in {"log_loss", "roc_auc", "average_precision"}:
        return False,"This adapter exports labels, not native probabilities or continuous decision scores."
    if spec.representation=="pca" and d>2000:
        return False,"Full PCA is limited to 2,000 original input columns."
    if spec.family=="qda" and d>1000:
        return False,"Quadratic discriminant covariance fits are limited to 1,000 input columns."
    if spec.family in {"spline_ridge","spline_logistic"} and d>512:
        return False,"Additive spline expansion is limited to 512 input columns under this memory policy."
    return availability(spec)


def default_parameters(spec, profile=None):
    profile = profile or {}
    f=spec.family
    p={"scaler":"standard"}
    if spec.representation=="autocorr": p["max_lags"]=12
    if spec.representation in {"fft","raw_fft"}: p["fft_bins"]=128
    if spec.representation=="pca": p["pca_variance"]=.95
    if f in {"logistic","linear_svm","rbf_svm","linear_svr","rbf_svr"}: p["C"]=1.0
    if f in {"ridge","kernel_ridge"}: p["alpha"]=1.0
    if f=="elastic_net": p.update(alpha=.001,l1_ratio=.5)
    if f=="huber": p.update(alpha=.0001,epsilon=1.35)
    if f=="sgd": p.update(alpha=.0001,l1_ratio=.15,penalty="l2")
    if f=="knn": p.update(n_neighbors=3,weights="distance",p=2)
    if f in {"random_forest","extra_trees","gradient_boosting","drcif","rotation_forest","stc"}:
        p.update(n_estimators=128,max_depth=None,min_samples_leaf=1,max_features=1.)
    if f in {"hist_gradient_boosting","gradient_boosting"}:
        p.update(learning_rate=.08,max_leaf_nodes=31,l2_regularization=.01,max_iter=160)
    if f in {"rbf_svm","rbf_svr"}: p["gamma"]="scale"
    if f in {"linear_svr","rbf_svr"}: p["epsilon"]=.05
    if f=="kernel_ridge": p["gamma"]=.1
    if f=="gaussian_process": p.update(length_scale=1.,noise=.01)
    if f=="gaussian_nb": p["var_smoothing"]=1e-9
    if f=="bernoulli_nb": p.update(alpha=1., binarize=0.)
    if f=="ridge_classifier": p.update(alpha=1., class_weight=None)
    if f=="elastic_logistic": p.update(C=1.,l1_ratio=.5,class_weight=None)
    if f=="spline_logistic": p.update(C=1.,n_knots=5,degree=3,class_weight=None)
    if f in {'xgboost','lightgbm','catboost'}:
        p.update(n_estimators=128,learning_rate=.08,max_depth=5,regularization=1.)
    if f=='lightgbm':p.update(num_leaves=31,min_child_samples=20)
    if f=='xgboost':p.update(min_child_weight=1.,subsample=1.,colsample_bytree=1.)
    if f=="decision_tree": p.update(max_depth=6,min_samples_leaf=2,ccp_alpha=0.)
    if f=="adaboost":
        p.update(n_estimators=64,learning_rate=.5,max_depth=1 if spec.task=="classification" else 3)
        if spec.task=="regression": p["loss"]="linear"
    if f=="qda": p["reg_param"]=.1
    if f=="pls": p["n_components"]=4
    if f=="random_features":
        p.update(n_components=256,gamma=.1)
        p["C" if spec.task=="classification" else "alpha"]=1.
    if f=="spline_ridge": p.update(n_knots=5,degree=3,alpha=1.)
    if f=="mlp": p.update(width=64,depth=1,alpha=.001,learning_rate_init=.001,max_iter=250)
    if f in SYMBOLIC_FAMILIES: p["max_features"]=min(8,max(1,int(profile.get("n_features",8))))
    if f in {"sparse_equation","rational_equation"}: p.update(alpha=.001,max_terms=12,nonlinear=True)
    if f=="equation_network": p.update(units=2,alpha=.001,max_iter=160,restarts=2,prune_threshold=.01)
    if f=="pysr": p.update(niterations=30,timeout_s=20,maxsize=20,operators="general")
    if f in {"minirocket","multirocket","rocket"}: p.update(num_kernels=10000,alpha=1.)
    if f=="weasel2": p["max_feature_count"]=15000
    if f in {"rdst","stc"}: p.update(max_shapelets=1000,n_shapelet_samples=2000)
    if f=="dtw": p["window"]=.1
    if f in {"freshprince", "tsf"}: p["n_estimators"] = 200
    if f=="freshprince": p["freshprince_features"] = "comprehensive"
    if f=="tsf": p.update(n_intervals="sqrt", min_interval_length=3)
    if f in {"hydra", "mr_hydra"}: p.update(n_kernels=8, n_groups=64, class_weight=None)
    if f in {"resnet", "inceptiontime"}: p.update(n_epochs=1500, batch_size=64)
    if f=="inceptiontime": p["n_classifiers"] = 5
    if spec.task=="classification" and f in {"logistic","linear_svm","rbf_svm","random_forest","extra_trees","hist_gradient_boosting","sgd","decision_tree","random_features"}:
        p["class_weight"] = None
    return p


def suggest_parameters(spec, trial, profile=None):
    """Each template owns its parameter names: Optuna distributions stay fixed."""
    profile=profile or {}
    f=spec.family
    p=default_parameters(spec,profile)
    prefix=spec.id+":"
    cat=lambda name, choices: trial.suggest_categorical(prefix+name, choices)
    log=lambda name, low, high: trial.suggest_float(prefix+name,low,high,log=True)
    integer=lambda name, low, high: trial.suggest_int(prefix+name,low,high)
    if f in SCALED_FAMILIES: p["scaler"]=cat("scaler",["standard","robust"])
    if spec.representation=="autocorr": p["max_lags"]=cat("max_lags",[4,8,12,24,48])
    if spec.representation in {"fft","raw_fft"}: p["fft_bins"]=cat("fft_bins",[16,32,64,128,512])
    if spec.representation=="wavelet": p["wavelet"]=cat("wavelet",["db2","db4","haar"])
    if spec.representation=="pca": p["pca_variance"]=cat("pca_variance",[.8,.9,.95,.99])
    if f in {"logistic","linear_svm","rbf_svm","linear_svr","rbf_svr"}: p["C"]=log("C",1e-3,1e3)
    if f in {"ridge","kernel_ridge"}: p["alpha"]=log("alpha",1e-5,1e3)
    if f=="elastic_net": p.update(alpha=log("alpha",1e-5,1),l1_ratio=trial.suggest_float(prefix+"l1_ratio",.05,1.))
    if f=="huber": p.update(alpha=log("alpha",1e-6,1.),epsilon=trial.suggest_float(prefix+"epsilon",1.1,2.))
    if f=="sgd": p.update(alpha=log("alpha",1e-6,.1),penalty=cat("penalty",["l2","elasticnet"]),l1_ratio=trial.suggest_float(prefix+"l1_ratio",.05,.9))
    if f=="knn": p.update(n_neighbors=cat("n_neighbors",[1,3,5,9,15]),weights=cat("weights",["uniform","distance"]),p=cat("p",[1,2]))
    if f in {"random_forest","extra_trees"}:
        p.update(n_estimators=cat("n_estimators",[64,128,256]),max_depth=cat("max_depth",[None,4,8,16]),
            min_samples_leaf=cat("min_samples_leaf",[1,2,4,8]),max_features=cat("max_features",[.5,.75,1.]))
    if f in {"hist_gradient_boosting","gradient_boosting"}:
        p.update(learning_rate=log("learning_rate",.02,.3),min_samples_leaf=cat("min_samples_leaf",[2,5,10,20]))
    if f=="hist_gradient_boosting":
        p.update(max_iter=cat("max_iter",[80,160,320]),max_leaf_nodes=cat("max_leaf_nodes",[7,15,31,63]),
                 l2_regularization=log("l2_regularization",1e-6,10))
    if f=="gradient_boosting":
        p.update(n_estimators=cat("n_estimators",[64,128,256]),max_depth=cat("max_depth",[2,3,5]))
    if f in {"rbf_svm","rbf_svr"}: p["gamma"]=log("gamma",1e-5,10.)
    if f in {"linear_svr","rbf_svr"}: p["epsilon"]=log("epsilon",1e-4,.5)
    if f=="kernel_ridge": p["gamma"]=log("gamma",1e-5,10.)
    if f=="gaussian_process": p.update(length_scale=log("length_scale",.05,20),noise=log("noise",1e-5,.5))
    if f=="gaussian_nb": p["var_smoothing"]=log("var_smoothing",1e-12,1e-5)
    if f=="bernoulli_nb": p.update(alpha=log("alpha",1e-3,100.),binarize=cat("binarize",[-1.,0.,1.]))
    if f=="ridge_classifier": p.update(alpha=log("alpha",1e-5,1e3),class_weight=cat("class_weight",[None,"balanced"]))
    if f=="elastic_logistic": p.update(C=log("C",1e-3,1e3),l1_ratio=trial.suggest_float(prefix+"l1_ratio",0.,1.),class_weight=cat("class_weight",[None,"balanced"]))
    if f=="spline_logistic": p.update(C=log("C",1e-3,1e3),n_knots=cat("n_knots",[3,5,8]),degree=cat("degree",[1,2,3]),class_weight=cat("class_weight",[None,"balanced"]))
    if f in {'xgboost','lightgbm','catboost'}:
        p.update(n_estimators=cat('n_estimators',[64,128,256]),learning_rate=log('learning_rate',.02,.3),
                 max_depth=cat('max_depth',[3,5,7]),regularization=log('regularization',.01,10.))
    if f=='lightgbm':p.update(num_leaves=cat('num_leaves',[7,15,31]),min_child_samples=cat('min_child_samples',[5,10,20]))
    if f=='xgboost':p.update(min_child_weight=cat('min_child_weight',[1.,3.,5.]),subsample=cat('subsample',[.7,1.]),colsample_bytree=cat('colsample_bytree',[.7,1.]))
    if f=="decision_tree": p.update(max_depth=cat("max_depth",[2,4,6,10,None]),min_samples_leaf=cat("min_samples_leaf",[1,2,4,8]),ccp_alpha=cat("ccp_alpha",[0.,.0001,.001,.01]))
    if f=="adaboost":
        p.update(n_estimators=cat("n_estimators",[32,64,128,256]),learning_rate=log("learning_rate",.02,1.5),max_depth=cat("max_depth",[1,2,3,5]))
        if spec.task=="regression": p["loss"]=cat("loss",["linear","square","exponential"])
    if f=="qda": p["reg_param"]=trial.suggest_float(prefix+"reg_param",.01,1.)
    if f=="pls": p["n_components"]=cat("n_components",[1,2,4,8,16])
    if f=="random_features":
        p.update(n_components=cat("n_components",[64,128,256,512]),gamma=log("gamma",1e-4,10.))
        if spec.task=="classification": p["C"]=log("C",1e-3,1e3)
        else: p["alpha"]=log("alpha",1e-5,1e3)
    if f=="spline_ridge": p.update(n_knots=cat("n_knots",[3,5,8,12]),degree=cat("degree",[1,2,3]),alpha=log("alpha",1e-5,1e3))
    if f=="mlp": p.update(width=cat("width",[16,32,64,128]),depth=cat("depth",[1,2]),alpha=log("alpha",1e-6,1),learning_rate_init=log("learning_rate_init",.0002,.01))
    if spec.task=="classification" and f in {"logistic","linear_svm","rbf_svm","random_forest","extra_trees","hist_gradient_boosting","sgd","decision_tree","random_features"}:
        p["class_weight"]=cat("class_weight",[None,"balanced"])
    if f in {"sparse_equation","rational_equation"}: p.update(alpha=log("alpha",1e-5,.05),max_terms=cat("max_terms",[4,8,12,20]),nonlinear=cat("nonlinear",[True,False]))
    if f=="equation_network": p.update(units=cat("units",[1,2,3]),alpha=log("alpha",1e-5,.01),prune_threshold=log("prune_threshold",.001,.05))
    if f=="pysr": p.update(maxsize=cat("maxsize",[12,20,30]),operators=cat("operators",["polynomial","general"]))
    if f in {"minirocket","multirocket","rocket"}: p.update(num_kernels=cat("num_kernels",[2000,5000,10000]),alpha=log("alpha",1e-4,1e3))
    if f in {"drcif","rotation_forest","stc"}: p["n_estimators"]=cat("n_estimators",[32,64,128])
    if f=="weasel2": p["max_feature_count"]=cat("max_feature_count",[5000,15000,30000])
    if f in {"rdst","stc"}: p["max_shapelets"]=cat("max_shapelets",[256,1000,2000])
    if f=="dtw": p["window"]=cat("window",[.05,.1,.2,1.])
    if f in {"freshprince", "tsf"}: p["n_estimators"] = cat("n_estimators", [64, 128, 200, 300])
    if f=="freshprince": p["freshprince_features"] = cat("freshprince_features", ["efficient", "comprehensive"])
    if f=="tsf": p["n_intervals"] = cat("n_intervals", ["sqrt", 8, 16, 32])
    if f in {"hydra", "mr_hydra"}:
        p.update(n_kernels=cat("n_kernels", [4, 8, 16]), n_groups=cat("n_groups", [32, 64, 128]),
                 class_weight=cat("class_weight", [None, "balanced"]))
    if f in {"resnet", "inceptiontime"}:
        p.update(n_epochs=cat("n_epochs", [25, 50, 100, 300, 750, 1500]), batch_size=cat("batch_size", [16, 32, 64]))
    if f=="inceptiontime": p["n_classifiers"] = cat("n_classifiers", [1, 3, 5])
    return p


class RocketClassifierAdapter(ClassifierMixin, BaseEstimator):
    """A real ROCKET transform plus fixed ridge; no hidden IID-only ridge CV."""
    def __init__(self, method="minirocket", num_kernels=10000, alpha=1., random_state=42):
        self.method=method
        self.num_kernels=num_kernels
        self.alpha=alpha
        self.random_state=random_state

    def fit(self,X,y):
        from sktime.transformations.panel.rocket import MiniRocket,MultiRocket
        X=np.asarray(X,dtype=float)
        self.n_features_in_=X.shape[1]
        cls=MiniRocket if self.method=="minirocket" else MultiRocket
        self.transformer_=cls(num_kernels=self.num_kernels,n_jobs=1,random_state=self.random_state)
        features=self.transformer_.fit_transform(X[:,None,:])
        self.head_=Pipeline([("scale",StandardScaler(with_mean=False)),("ridge",RidgeClassifier(alpha=self.alpha))]).fit(features,y)
        self.classes_=self.head_.classes_
        return self

    def _features(self,X):
        check_is_fitted(self,"head_")
        X=np.asarray(X,dtype=float)
        if X.ndim!=2 or X.shape[1]!=self.n_features_in_:
            raise ValueError("Window shape differs from training.")
        return self.transformer_.transform(X[:,None,:])

    def predict(self,X): return self.head_.predict(self._features(X))
    def decision_function(self,X): return self.head_.decision_function(self._features(X))


def _learner(spec,p,profile,seed,resource):
    f,c=spec.family,spec.task=="classification"
    r=max(.05,min(1.,float(resource)))
    count=lambda name,default: max(8,int(round(p.get(name,default)*r)))
    cw=p.get("class_weight")
    if f=="baseline": return DummyClassifier(strategy="prior") if c else DummyRegressor(strategy="mean")
    if f=="logistic": return LogisticRegression(C=p["C"],max_iter=2000,class_weight=cw,random_state=seed)
    if f=="elastic_logistic": return LogisticRegression(C=p["C"],penalty="elasticnet",solver="saga",l1_ratio=p["l1_ratio"],max_iter=2000,class_weight=cw,random_state=seed)
    if f=="spline_logistic":
        return Pipeline([("splines",SplineTransformer(n_knots=p["n_knots"],degree=p["degree"],include_bias=False,extrapolation="linear")),
                         ("head",LogisticRegression(C=p["C"],max_iter=2000,class_weight=cw,random_state=seed))])
    if f=='xgboost':
        from xgboost import XGBClassifier,XGBRegressor
        cls=XGBClassifier if c else XGBRegressor
        return cls(n_estimators=count('n_estimators',128),learning_rate=p['learning_rate'],max_depth=p['max_depth'],
                   reg_lambda=p['regularization'],min_child_weight=p['min_child_weight'],subsample=p['subsample'],
                   colsample_bytree=p['colsample_bytree'],n_jobs=1,random_state=seed,tree_method='hist',verbosity=0)
    if f=='lightgbm':
        from lightgbm import LGBMClassifier,LGBMRegressor
        cls=LGBMClassifier if c else LGBMRegressor
        return cls(n_estimators=count('n_estimators',128),learning_rate=p['learning_rate'],max_depth=p['max_depth'],
                   num_leaves=p['num_leaves'],min_child_samples=p['min_child_samples'],reg_lambda=p['regularization'],
                   n_jobs=1,random_state=seed,verbosity=-1)
    if f=='catboost':
        from catboost import CatBoostClassifier,CatBoostRegressor
        cls=CatBoostClassifier if c else CatBoostRegressor
        return cls(iterations=count('n_estimators',128),learning_rate=p['learning_rate'],depth=p['max_depth'],
                   l2_leaf_reg=p['regularization'],thread_count=1,random_seed=seed,verbose=False,
                   allow_writing_files=False,task_type='CPU')
    if f=="linear_svm": return LinearSVC(C=p["C"],dual="auto",max_iter=5000,class_weight=cw,random_state=seed)
    if f=="rbf_svm": return SVC(C=p["C"],gamma=p["gamma"],class_weight=cw,cache_size=128,probability=False,random_state=seed)
    if f=="gaussian_nb": return GaussianNB(var_smoothing=p["var_smoothing"])
    if f=="bernoulli_nb": return BernoulliNB(alpha=p["alpha"],binarize=p["binarize"])
    if f=="ridge_classifier": return RidgeClassifier(alpha=p["alpha"],class_weight=cw)
    if f=="lda": return LinearDiscriminantAnalysis(solver="lsqr",shrinkage="auto")
    if f=="qda": return QuadraticDiscriminantAnalysis(reg_param=p["reg_param"])
    if f=="pls":
        from .efficient_models import AdaptivePLSRegressor
        return AdaptivePLSRegressor(n_components=p["n_components"])
    if f=="decision_tree":
        cls=DecisionTreeClassifier if c else DecisionTreeRegressor
        options=dict(max_depth=p["max_depth"],min_samples_leaf=p["min_samples_leaf"],ccp_alpha=p["ccp_alpha"],random_state=seed)
        if c: options["class_weight"]=cw
        return cls(**options)
    if f=="adaboost":
        cls=AdaBoostClassifier if c else AdaBoostRegressor
        base=(DecisionTreeClassifier if c else DecisionTreeRegressor)(max_depth=p["max_depth"],random_state=seed)
        options=dict(estimator=base,n_estimators=count("n_estimators",64),learning_rate=p["learning_rate"],random_state=seed)
        if not c: options["loss"]=p["loss"]
        return cls(**options)
    if f=="random_features":
        head=LogisticRegression(C=p["C"],max_iter=2000,class_weight=cw,random_state=seed) if c else Ridge(alpha=p["alpha"])
        return Pipeline([("kernel_features",RBFSampler(gamma=p["gamma"],n_components=count("n_components",256),random_state=seed)),("head",head)])
    if f=="spline_ridge":
        return Pipeline([("splines",SplineTransformer(n_knots=p["n_knots"],degree=p["degree"],include_bias=False,extrapolation="linear")),("ridge",Ridge(alpha=p["alpha"]))])
    if f=="sgd": return SGDClassifier(loss="log_loss",alpha=p["alpha"],penalty=p["penalty"],l1_ratio=p["l1_ratio"],max_iter=2000,class_weight=cw,random_state=seed)
    if f=="ridge": return Ridge(alpha=p["alpha"])
    if f=="elastic_net": return ElasticNet(alpha=p["alpha"],l1_ratio=p["l1_ratio"],max_iter=5000,random_state=seed)
    if f=="huber": return HuberRegressor(alpha=p["alpha"],epsilon=p["epsilon"],max_iter=500)
    if f=="bayesian_ridge": return BayesianRidge()
    if f=="linear_svr": return LinearSVR(C=p["C"],epsilon=p["epsilon"],dual="auto",max_iter=5000,random_state=seed)
    if f=="rbf_svr": return SVR(C=p["C"],gamma=p["gamma"],epsilon=p["epsilon"],cache_size=128)
    if f=="kernel_ridge": return KernelRidge(alpha=p["alpha"],kernel="rbf",gamma=p["gamma"])
    if f=="gaussian_process": return GaussianProcessRegressor(kernel=RBF(p["length_scale"])+WhiteKernel(p["noise"]),optimizer=None,normalize_y=True,random_state=seed)
    if f=="knn":
        cls=KNeighborsClassifier if c else KNeighborsRegressor
        neighbors=max(1,min(int(p["n_neighbors"]),max(1,int(_rows(profile)*.3))))
        return cls(n_neighbors=neighbors,weights=p["weights"],p=p["p"],n_jobs=1)
    if f in {"random_forest","extra_trees"}:
        cls=(RandomForestClassifier if c else RandomForestRegressor) if f=="random_forest" else (ExtraTreesClassifier if c else ExtraTreesRegressor)
        options=dict(n_estimators=count("n_estimators",128),max_depth=p["max_depth"],min_samples_leaf=p["min_samples_leaf"],max_features=p["max_features"],n_jobs=1,random_state=seed)
        if c: options["class_weight"]=cw
        return cls(**options)
    if f=="hist_gradient_boosting":
        cls=HistGradientBoostingClassifier if c else HistGradientBoostingRegressor
        options=dict(max_iter=count("max_iter",160),learning_rate=p["learning_rate"],max_leaf_nodes=p["max_leaf_nodes"],
            min_samples_leaf=p.get("min_samples_leaf",min(20,max(2,int(_rows(profile)*.05)))),l2_regularization=p["l2_regularization"],early_stopping=False,random_state=seed)
        if c: options["class_weight"]=cw
        return cls(**options)
    if f=="gradient_boosting":
        cls=GradientBoostingClassifier if c else GradientBoostingRegressor
        return cls(n_estimators=count("n_estimators",128),max_depth=p.get("max_depth") or 3,
            learning_rate=p["learning_rate"],min_samples_leaf=p.get("min_samples_leaf",1),random_state=seed)
    if f=="mlp":
        cls=MLPClassifier if c else MLPRegressor
        return cls(hidden_layer_sizes=(p["width"],)*p["depth"],alpha=p["alpha"],learning_rate_init=p["learning_rate_init"],
            max_iter=count("max_iter",250),early_stopping=False,random_state=seed)
    if f=="sparse_equation": return SparseEquationRegressor(alpha=p["alpha"],max_terms=p["max_terms"],nonlinear=p["nonlinear"],max_features=p["max_features"])
    if f=="rational_equation": return RationalEquationRegressor(alpha=p["alpha"],max_terms=p["max_terms"],nonlinear=p["nonlinear"],max_features=p["max_features"])
    if f=="equation_network": return EquationNetworkRegressor(units=p["units"],alpha=p["alpha"],max_iter=count("max_iter",160),restarts=p["restarts"] if r>=1 else 1,prune_threshold=p["prune_threshold"],random_state=seed,max_features=p["max_features"])
    if f=="pysr": return PySRAdapter(niterations=count("niterations",30),timeout_s=max(1.,p["timeout_s"]*r),maxsize=p["maxsize"],operators=p["operators"],random_state=seed,max_features=p["max_features"])
    if spec.backend=="sktime":
        kernels=max(168,int(p["num_kernels"]*r))
        if c: return RocketClassifierAdapter(method=f,num_kernels=kernels,alpha=p["alpha"],random_state=seed)
        from paretosignal.strong_regression import ConvolutionRidgeRegressor
        return ConvolutionRidgeRegressor(transform=f,num_kernels=kernels,alpha=p["alpha"],ridge_cv=False,random_state=seed)
    if spec.backend=="aeon":
        if f in {"freshprince", "tsf"}:
            from .reference_adapters import ReferenceSignalRegressor
            return ReferenceSignalRegressor(method=f, n_estimators=count("n_estimators", 200),
                freshprince_features=p.get("freshprince_features", "comprehensive"),
                n_intervals=p.get("n_intervals", "sqrt"), min_interval_length=p.get("min_interval_length", 3),
                random_state=seed)
        if f in {"hydra", "mr_hydra", "resnet", "inceptiontime"}:
            from .reference_adapters import ReferenceSignalClassifier
            return ReferenceSignalClassifier(method=f, n_kernels=p.get("n_kernels", 8),
                n_groups=max(4, int(p.get("n_groups", 64)*r)),
                n_epochs=max(1, int(p.get("n_epochs", 1500)*r)), n_classifiers=p.get("n_classifiers", 5),
                batch_size=p.get("batch_size", 64), class_weight=p.get("class_weight"), random_state=seed)
        if c:
            from paretosignal.strong_classification import AeonWindowClassifier
            return AeonWindowClassifier(method=f,random_state=seed,n_estimators=count("n_estimators",64),
                max_shapelets=max(64,int(p.get("max_shapelets",1000)*r)),n_shapelet_samples=max(128,int(p.get("n_shapelet_samples",2000)*r)),
                max_feature_count=max(500,int(p.get("max_feature_count",15000)*r)),window=p.get("window",.1))
        from paretosignal.strong_regression import AeonForestRegressor
        return AeonForestRegressor(kind="rotation" if f=="rotation_forest" else "drcif",n_estimators=count("n_estimators",100),random_state=seed)
    raise ValueError(f"Unsupported learner {f!r}.")


def build_pipeline(spec,params=None,*,profile=None,seed=42,resource=1.0,cache_dir=None,split="iid"):
    profile=profile or {}
    ok,reason=availability(spec)
    if not ok: raise ImportError(reason)
    if split in {"group","time","grouped","chronological"} and spec.family in {"weasel2","rdst","hydra","mr_hydra"}:
        raise ValueError("This estimator's internal validation is incompatible with group/time isolation.")
    p=default_parameters(spec,profile)
    p.update(params or {})
    steps=[]
    if spec.input_kind=="tabular":
        steps.append(("input",TabularPreparation()))
        if spec.representation=="pca": steps.append(("representation",AdaptivePCA(variance=p.get("pca_variance",.95))))
    elif spec.representation=="catch24":
        from paretosignal.strong_regression import SignalSummary
        steps.extend([("input",SignalRepresentation("raw")),("representation",SignalSummary(catch24=True)),
                      ("impute",SimpleImputer(strategy="median",keep_empty_features=True))])
    else:
        steps.append(("representation",SignalRepresentation(spec.representation,max_lags=p.get("max_lags",12),
            fft_bins=p.get("fft_bins",128),wavelet=p.get("wavelet","db4"))))
    if spec.family in SYMBOLIC_FAMILIES:
        steps.append(("selected_inputs",BoundedFeatureSelection(max_features=p["max_features"])))
    if spec.family in SCALED_FAMILIES:
        steps.append(("scale",RobustScaler() if p.get("scaler")=="robust" else StandardScaler()))
    model=_learner(spec,p,profile,seed,resource)
    if spec.task=="regression" and spec.family in {"ridge","elastic_net","huber","bayesian_ridge","linear_svr","rbf_svr","mlp","kernel_ridge","pls","random_features","spline_ridge"}:
        model=TransformedTargetRegressor(regressor=model,transformer=StandardScaler())
    steps.append(("model",model))
    return Pipeline(steps,memory=cache_dir)


def registry_summary():
    specs=list_pipelines()
    return {"total_templates":len(specs),"core_templates":sum(s.optional_dependency is None for s in specs),
        "optional_templates":sum(s.optional_dependency is not None for s in specs),
        "available_templates":sum(availability(s)[0] for s in specs),
        "unique_learner_families":len({(s.task,s.family) for s in specs}),
        "by_task_kind":{f"{task}/{kind}":len(list_pipelines(task,kind)) for task in ("classification","regression") for kind in ("tabular","signal_window")},
        "count_definition":"A template is a task + representation + learner combination. Hyperparameter trials are not counted as templates."}


def pipeline_equation(pipeline):
    """Describe an equation in the exact coordinates received by its estimator.

    The sparse/network estimators already substitute their own input and target
    normalization into the exported expression. Earlier preprocessing remains
    necessary: an imputed value, indicator or signal statistic is not a raw CSV
    value. The fitted pipeline, rather than this descriptive metadata alone, is
    the authoritative implementation of those transformations.
    """
    if not hasattr(pipeline,"named_steps"):
        return None
    model=pipeline.named_steps.get("model")
    if not hasattr(model,"equation_text"):
        return None
    result={"expression":model.equation_text(),"backend":getattr(model,"backend_",type(model).__name__),
            "variables":"x0, x1, ... are the selected transformed inputs, not automatically the raw CSV columns.",
            "output_units":"Original target units.",
            "prediction_recipe":"Apply every fitted pipeline step before 'model' in order, then substitute the resulting columns into x0, x1, ... .",
            "preprocessing_required":True,
            "preprocessing_steps":[]}
    names=None
    for step_name,transform in pipeline.steps[:-1]:
        details={"step":step_name,"transformer":type(transform).__name__}
        if isinstance(transform,TabularPreparation):
            names=[str(v) for v in transform.get_feature_names_out()]
            details["description"]=("Numerical columns use fitted training medians for missing values, with all-missing columns retained as zero. "
                "Categorical columns are stringified, missing values use '<missing>', and fitted one-hot encoding handles unknown categories. "
                "A numeric__ name denotes an imputed numerical input; a categorical__ name denotes an encoded indicator.")
            details["numeric_columns"]=[str(v) for v in transform.numeric_columns_]
            details["categorical_columns"]=[str(v) for v in transform.categorical_columns_]
        elif isinstance(transform,SignalRepresentation):
            details.update(view=transform.view,description="Missing samples first use fitted training medians at each sample position; all-missing positions become zero.")
            width=transform.n_features_in_
            if transform.view=="raw":
                names=[f"imputed_sample[{j}]" for j in range(width)]
            elif transform.view=="autocorr":
                names=[f"autocorrelation_lag_{j}" for j in range(1,min(int(transform.max_lags),width-1)+1)]
                details["definition"]="For each centered window z, lag k is sum(z[:-k]*z[k:])/max(sum(z*z),1e-30)."
            elif transform.view=="stats":
                names=["mean","standard_deviation","minimum","maximum","root_mean_square","mean_absolute_value",
                    "linear_slope_on_minus_one_to_one_grid","difference_mean","difference_standard_deviation",
                    "difference_mean_absolute_value","difference_maximum_absolute_value","centered_zero_crossing_fraction"]
                names += [f"quantile_{q}" for q in ("0.10","0.25","0.50","0.75","0.90")]
                names += [f"autocorrelation_lag_{k}" for k in (1,2,4,8,16)]
                names += ["spectral_energy","spectral_centroid","spectral_spread","spectral_entropy","spectral_peak_frequency","spectral_peak_fraction"]
                names += [f"spectral_band_fraction_{j}" for j in range(8)]
                details["definition"]="The 36 ordered features from paretosignal.strong_regression.SignalSummary(catch24=False); spectral frequencies are cycles per sample."
            else:
                names=None
                details["definition"]="Use the fitted signal representation; its outputs are transformed features."
        elif isinstance(transform,AdaptivePCA):
            count=transform.pca_.n_components_ if transform.pca_ is not None else transform.n_features_in_
            names=[f"principal_component[{j}]" if transform.pca_ is not None else f"standardized_input[{j}]" for j in range(count)]
            details["description"]="Fitted standard scaling followed by fitted PCA, when nonconstant data permit PCA. Component values are not raw input columns."
        elif isinstance(transform,BoundedFeatureSelection):
            result["selected_representation_indices"]=transform.indices_.tolist()
            names=[names[j] for j in transform.indices_] if names is not None else [f"representation_feature[{j}]" for j in transform.indices_]
            details["description"]="Training-only absolute-correlation selection, preserving the selected representation coordinates."
            details["selected_indices"]=transform.indices_.tolist()
        elif isinstance(transform,(StandardScaler,RobustScaler)):
            center=getattr(transform,"mean_",None) if isinstance(transform,StandardScaler) else getattr(transform,"center_",None)
            scale=getattr(transform,"scale_",None)
            details.update(description="Fitted scaling is applied before substituting values into the equation.",
                           center=None if center is None else np.asarray(center).tolist(),
                           scale=None if scale is None else np.asarray(scale).tolist())
            if names is not None:
                names=[f"{type(transform).__name__}({name})" for name in names]
        else:
            names=None
            details["description"]="Apply this fitted transformer as stored in the model bundle."
        result["preprocessing_steps"].append(details)
    if names is None:
        names=[f"model_input[{j}]" for j in range(model.n_features_in_)]
    result["variable_mapping"]={f"x{j}":name for j,name in enumerate(names)}
    if all(hasattr(model,key) for key in ("mean_","scale_","target_mean_","target_scale_")):
        result["estimator_normalization"]={"included_in_expression":True,
            "description":"The expression already substitutes fitted input centering/scaling and inverse target scaling. Do not apply these operations again.",
            "input_mean":np.asarray(model.mean_).tolist(),"input_scale":np.asarray(model.scale_).tolist(),
            "target_mean":float(model.target_mean_),"target_scale":float(model.target_scale_)}
    else:
        result["estimator_normalization"]={"included_in_expression":False,"description":"This estimator receives the selected representation inputs directly, without additional internal standardization."}
    if hasattr(model,"search_frontier_"): result["training_search_frontier"]=model.search_frontier_
    return result
