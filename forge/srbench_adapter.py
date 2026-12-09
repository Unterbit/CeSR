"""Scikit-learn interface for running CeSR inside an external SRBench install.

SRBench is a separate GPL-licensed project and is neither bundled nor invoked
here. Expression export is restricted to simple finite numeric tabular inputs;
when transformations cannot be expressed safely, prediction still works
but no raw-input expression is claimed.
"""
import numpy as np
from sklearn.base import BaseEstimator,RegressorMixin
from sklearn.utils.validation import check_is_fitted


class CeSRRegressor(RegressorMixin,BaseEstimator):
    def __init__(self,time_limit=120,random_state=42,max_trials=10,folds=3,
                 symbolic_only=False,experimental_models=True,experimental_equations=False):
        self.time_limit=time_limit
        self.random_state=random_state
        self.max_trials=max_trials
        self.folds=folds
        self.symbolic_only=symbolic_only
        self.experimental_models=experimental_models
        self.experimental_equations=experimental_equations

    def fit(self,X,y):
        from paretosignal.automl import AutoML,SearchSettings,TaskSpec
        self.n_features_in_=np.asarray(X).shape[1]
        self._finite_numeric_=np.isfinite(np.asarray(X,dtype=float)).all()
        candidates=['regression.tabular.raw.sparse_equation','regression.tabular.raw.equation_network',
                    'regression.tabular.raw.pysr'] if self.symbolic_only else None
        if candidates is not None and self.experimental_equations:
            candidates.append('regression.tabular.raw.rational_equation')
        settings=SearchSettings(time_budget_s=self.time_limit,trial_timeout_s=min(30.,self.time_limit),
            max_trials=self.max_trials,shortlist_size=max(4,self.max_trials),folds=self.folds,
            seed=self.random_state,threads_per_trial=1,ensemble=False,symbolic='on',
            signal_backends=False,experimental_models=self.experimental_models,experimental_equations=self.experimental_equations,
            search_policy='fixed_portfolio' if self.symbolic_only else 'coverage_first',candidate_ids=candidates)
        self.engine_=AutoML(TaskSpec(task='regression',input_kind='tabular',metric='rmse',split='iid',
                          prefer_equation=self.symbolic_only),settings).fit(X,y)
        self.selected_pipeline_=self.engine_.report_['selected_pipeline']
        return self

    def predict(self,X):
        check_is_fitted(self,'engine_')
        return self.engine_.predict(X)

    def equation(self):
        """Return an expression in input coordinates, or None if unsafe."""
        import sympy as sp
        check_is_fitted(self,'engine_')
        if not self._finite_numeric_:return None
        expression=self.engine_.report_.get('equation')
        pipeline=self.engine_.model_.estimator
        if not expression or not hasattr(pipeline,'named_steps'):return None
        if set(pipeline.named_steps)!={'input','selected_inputs','model'}:return None
        prep=pipeline.named_steps['input'];selection=pipeline.named_steps['selected_inputs']
        if prep.categorical_columns_ or len(prep.numeric_columns_)!=self.n_features_in_:return None
        x=sp.symbols(f'x0:{self.n_features_in_}')
        selected=sp.symbols(f'x0:{len(selection.indices_)}')
        substitutions={selected[i]:x[int(index)] for i,index in enumerate(selection.indices_)}
        return str(sp.sympify(expression).subs(substitutions,simultaneous=True))
