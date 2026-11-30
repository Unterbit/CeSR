import json
import numpy as np
from joblib import load
from paretosignal.datasets import generate
from paretosignal.features import FeatureView
from paretosignal.engine import SearchEngine, Settings, Candidate


def test_generation(tmp_path):
    manifest=generate(tmp_path,n=150,seed=3)
    assert len(manifest)>=6
    assert (tmp_path/'sine.csv').exists()
    assert (tmp_path/'circle_fixed_points_geometry_only.csv').exists()
    assert manifest['circle_fixed_points_geometry_only']['target'] is None
    assert 'x**2 + y**2' in manifest['circle_radius']['ground_truth']


def test_feature_views():
    X=np.sin(np.arange(64)[None,:]*.2 + np.arange(12)[:,None])
    for view in ('raw','fft','stats','raw_fft'):
        f=FeatureView(view).fit(X)
        out=f.transform(X)
        assert out.shape[0]==12 and np.isfinite(out).all()


def test_selection_meets_constraints():
    eng=SearchEngine(Settings(max_latency_ms=1,error_tolerance=.05))
    def c(name,error,latency):
        return Candidate(name,'mock','raw',None,error,0,latency,1.,10.,.01)
    eng.candidates=[c('accurate_but_slow',.1,10),c('good_fast',.11,.5),c('slightly_worse_fastest',.112,.2)]
    sel,pareto,feasible=eng._select()
    # Feasible best is 0.11; 5% relative slack admits 0.112.
    assert sel.label=='slightly_worse_fastest'
    assert len(feasible)==2


def test_train_validation_test_and_serialization(tmp_path):
    rng=np.random.default_rng(7)
    x=rng.uniform(-2,2,200)
    X=x.reshape(-1,1);y=.5*x*x-1.2*x+2+rng.normal(0,.02,len(x))
    e=SearchEngine(Settings(backend_names=('sklearn',),views=('raw',),seed=42)).fit(X,y)
    ids=e.split_indices_
    assert len(set(ids['train'])&set(ids['validation']))==0
    assert len(set(ids['train'])&set(ids['test']))==0
    assert len(set(ids['validation'])&set(ids['test']))==0
    assert len(ids['train'])+len(ids['validation'])+len(ids['test'])==len(y)
    assert e.test_error_<.15
    e.save(tmp_path)
    model=load(tmp_path/'selected_model.joblib')
    assert len(model.predict(X[:12]))==12
    assert (tmp_path/'candidate_scores.csv').exists()
    assert json.loads((tmp_path/'summary.json').read_text())['n_test']==len(ids['test'])


def test_group_independent_split():
    rng=np.random.default_rng(10)
    X=rng.normal(size=(120,2)); y=X[:,0]+X[:,1]
    g=np.repeat(np.arange(20),6)
    e=SearchEngine(Settings(backend_names=('sklearn',),views=('raw',))).fit(X,y,groups=g)
    ids=e.split_indices_
    assert set(g[ids['train']]).isdisjoint(set(g[ids['validation']]))
    assert set(g[ids['test']]).isdisjoint(set(g[ids['validation']]))
    assert set(g[ids['test']]).isdisjoint(set(g[ids['train']]))


def test_symbolic_predictor_standalone(tmp_path):
    import sympy as sp
    from joblib import dump,load
    from paretosignal.engine import SympyEquation
    x0,x1=sp.symbols('x0 x1')
    expr=x0**2+x1**2
    model=SympyEquation(expr,2)
    X=np.array([[0,1],[3,4],[.5,.5]])
    assert np.allclose(model.predict(X),[1,25,.5])
    dump(model,tmp_path/'symbolic.joblib')
    assert np.allclose(load(tmp_path/'symbolic.joblib').predict(X),[1,25,.5])


def test_skipped_backends_explicit(tmp_path):
    # This test is intentionally independent of which optional libraries happen
    # to exist in a developer's machine. A known invalid backend should be logged.
    x=np.arange(80).reshape(-1,1).astype(float)
    e=SearchEngine(Settings(backend_names=('not_a_backend','sklearn'),views=('raw',))).fit(x,np.arange(80).astype(float))
    assert any('Unknown backend' in s for s in e.errors)
