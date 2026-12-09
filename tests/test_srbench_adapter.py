from types import SimpleNamespace
import numpy as np
from sklearn.base import clone

from forge.srbench_adapter import CeSRRegressor


def test_adapter_maps_selected_input_indices_and_rejects_unsafe_preprocessing():
    model=CeSRRegressor();model.n_features_in_=3;model._finite_numeric_=True
    prep=SimpleNamespace(categorical_columns_=[],numeric_columns_=['a','b','c'])
    select=SimpleNamespace(indices_=np.array([0,2]))
    pipeline=SimpleNamespace(named_steps={'input':prep,'selected_inputs':select,'model':object()})
    model.engine_=SimpleNamespace(report_={'equation':'x0 + 2*x1'},model_=SimpleNamespace(estimator=pipeline))
    assert model.equation()=='x0 + 2*x2'
    prep.categorical_columns_=['c']
    assert model.equation() is None
    assert clone(CeSRRegressor(time_limit=8,random_state=7)).random_state==7
