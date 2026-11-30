"""Bounded sparse polynomial equation discovery; no evaluation of arbitrary code."""
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Lasso, LogisticRegression


def polynomial_model(task, degree, strength, seed):
    model = (Lasso(alpha=strength, max_iter=10000, random_state=seed) if task=='regression'
             else LogisticRegression(penalty='l1',solver='liblinear',C=strength,max_iter=2000,random_state=seed))
    return Pipeline([('poly',PolynomialFeatures(degree=degree,include_bias=False)),
                     ('scale',StandardScaler()),('est',model)])


def equation_text(model, view, n_input):
    poly=model.named_steps['poly']; scale=model.named_steps['scale']; est=model.named_steps['est']
    names=[f'z{i}' for i in range(poly.n_features_in_)]
    terms=poly.get_feature_names_out(names)
    coef=np.asarray(est.coef_).reshape(-1)/scale.scale_
    intercept=float(np.ravel(est.intercept_)[0]-np.dot(coef,scale.mean_))
    pieces=[f'{intercept:.17g}']
    for weight,term in zip(coef,terms):
        if weight != 0: pieces.append(f'({weight:.17g})*({term.replace(" ", "*").replace("^", "**")})')
    expr=' + '.join(pieces)
    explanation=f'Input z0..z{len(names)-1} are the ordered outputs of FeatureView({view!r}); raw view corresponds to input columns in feature_columns.json.\n'
    if hasattr(est,'classes_'):
        explanation += f'Predict {est.classes_[1]!r} when score > 0, otherwise {est.classes_[0]!r}; ties follow sklearn binary decision rule.\nscore = '
    else: explanation+='prediction = '
    return explanation+expr+'\n'
