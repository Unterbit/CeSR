import io
import importlib.util
import joblib
import numpy as np
import pytest
import sympy as sp
from sklearn.base import clone
from sklearn.metrics import mean_squared_error
from threadpoolctl import threadpool_limits

from paretosignal.automl.symbolic import SparseEquationRegressor,EquationNetworkRegressor,PortableEquation,PySRAdapter
from paretosignal.automl.registry import get_pipeline,build_pipeline,pipeline_equation


def test_sparse_equation_recovers_a_relationship_and_export_matches():
    rng=np.random.default_rng(11)
    X=rng.uniform(-2,2,(200,2))
    y=1.3+2.*X[:,0]**2-.7*X[:,1]
    train,test=np.arange(140),np.arange(140,200)
    model=clone(SparseEquationRegressor(alpha=.0001,max_terms=8,nonlinear=False)).fit(X[train],y[train])
    assert mean_squared_error(y[test],model.predict(X[test]))<1e-8
    portable=PortableEquation(sp.sympify(model.equation_text()),2).fit(X[train])
    np.testing.assert_allclose(portable.predict(X[test]),model.predict(X[test]),rtol=1e-10,atol=1e-10)
    memory=io.BytesIO();joblib.dump(portable,memory);memory.seek(0)
    np.testing.assert_allclose(joblib.load(memory).predict(X[test]),model.predict(X[test]),rtol=1e-10,atol=1e-10)


def test_equation_network_analytic_gradient_agrees_with_numeric_difference():
    rng=np.random.default_rng(3)
    model=EquationNetworkRegressor(units=1)
    model.n_features_in_=2
    X=rng.normal(size=(15,2));y=rng.normal(size=15)
    parameters=rng.normal(0,.2,20)
    loss,gradient=model._objective(parameters,X,y,.001)
    h=1e-6
    numeric=[]
    for i in range(len(parameters)):
        hi,lo=parameters.copy(),parameters.copy();hi[i]+=h;lo[i]-=h
        numeric.append((model._objective(hi,X,y,.001)[0]-model._objective(lo,X,y,.001)[0])/(2*h))
    np.testing.assert_allclose(gradient,numeric,rtol=2e-5,atol=2e-6)


def test_equation_network_predicts_and_equation_is_exact():
    rng=np.random.default_rng(12)
    X=rng.uniform(-1,1,(100,2));y=X[:,0]**2+.5*X[:,1]
    with threadpool_limits(limits=1):
        model=EquationNetworkRegressor(units=1,alpha=.0001,max_iter=150,restarts=1).fit(X[:75],y[:75])
        assert mean_squared_error(y[75:],model.predict(X[75:]))<.02
        portable=PortableEquation(sp.sympify(model.equation_text()),2).fit(X[:75])
        np.testing.assert_allclose(portable.predict(X[75:]),model.predict(X[75:]),rtol=1e-9,atol=1e-9)
        assert "not reference" in model.backend_


def test_constant_target_has_finite_equation_predictions():
    X=np.ones((30,2));y=np.full(30,7.)
    model=SparseEquationRegressor().fit(X,y)
    np.testing.assert_allclose(model.predict(X),y)
    with pytest.raises(ValueError,match="count"):
        model.predict(np.ones((2,3)))


def test_pipeline_equation_exports_transformed_input_mapping():
    import pandas as pd
    X=pd.DataFrame({"mass":np.arange(30,dtype=float),"type":["a","b"]*15})
    y=X.mass.to_numpy()*2
    pipeline=build_pipeline(get_pipeline("regression.tabular.raw.sparse_equation"),profile={"n_features":2}).fit(X,y)
    text=pipeline_equation(pipeline)
    assert "variable_mapping" in text and "expression" in text
    assert any("mass" in value for value in text["variable_mapping"].values())
    assert text["estimator_normalization"]["included_in_expression"] is True
    assert "Original target" in text["output_units"]
    assert "imputed" in text["preprocessing_steps"][0]["description"]
    prepared=pipeline[:-1].transform(X)
    expression=PortableEquation(sp.sympify(text["expression"]),prepared.shape[1]).fit(prepared)
    np.testing.assert_allclose(expression.predict(prepared),pipeline.predict(X),rtol=1e-9,atol=1e-9)


@pytest.mark.parametrize("family",["sparse_equation","equation_network"])
@pytest.mark.parametrize("view",["raw","stats","autocorr"])
def test_signal_equation_coordinates_include_preprocessing_and_normalization(family,view):
    import json
    rng=np.random.default_rng(44)
    X=rng.normal(3,2,(28,16));y=4+3*X[:,2]-X[:,7]**2
    X[0,3]=np.nan
    params={"max_features":4,"max_iter":30,"restarts":1,"units":1}
    with threadpool_limits(limits=1):
        pipeline=build_pipeline(get_pipeline(f"regression.signal_window.{view}.{family}"),params=params).fit(X,y)
        details=pipeline_equation(pipeline)
        prepared=pipeline[:-1].transform(X)
        exported=PortableEquation(sp.sympify(details["expression"]),prepared.shape[1]).fit(prepared)
        np.testing.assert_allclose(exported.predict(prepared),pipeline.predict(X),rtol=1e-9,atol=1e-9)
    assert details["preprocessing_steps"][0]["view"]==view
    assert "training medians" in details["preprocessing_steps"][0]["description"]
    assert details["estimator_normalization"]["included_in_expression"] is True
    assert len(details["variable_mapping"])==prepared.shape[1]
    assert "Do not apply" in details["estimator_normalization"]["description"]
    assert details["preprocessing_required"] is True
    json.dumps(details,allow_nan=False)


@pytest.mark.requires_pysr
def test_real_pysr_exports_without_search_state():
    if importlib.util.find_spec("pysr") is None:pytest.skip("PySR optional dependency absent")
    rng=np.random.default_rng(23)
    X=rng.uniform(-1,1,(40,1));y=X[:,0]**2
    model=PySRAdapter(niterations=2,timeout_s=3,maxsize=10,operators="polynomial").fit(X,y)
    assert hasattr(model,"predictor_") and not hasattr(model,"model_")
    expected=model.predict(X)
    b=io.BytesIO();joblib.dump(model,b);b.seek(0)
    np.testing.assert_allclose(joblib.load(b).predict(X),expected)
    assert model.search_frontier_
