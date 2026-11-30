import json
import numpy as np
import pandas as pd
from paretosignal.advanced_benchmarks import generate_advanced, ODE_CASES
from paretosignal.comparison import run_suite, summarize, _config, _data


def test_generator_equations_and_no_label_leakage(tmp_path):
    manifest=generate_advanced(tmp_path/'data',n=180,seed=15,noise=.01)
    assert len(manifest)>=7
    for it in manifest:
        df=pd.read_csv(tmp_path/'data'/it['file'])
        assert len(df)>=180 and df.select_dtypes('number').notna().all().all()
        assert it['target'] not in it['features']
        if it['truth']:
            assert it['truth'] not in it['features']
    l=pd.read_csv(tmp_path/'data'/'lorenz_dz.csv')
    np.testing.assert_allclose(l.ground_truth_target,l.x*l.y-(8/3)*l.z,rtol=1e-11,atol=1e-11)
    f=pd.read_csv(tmp_path/'data'/'fitzhugh_nagumo_dv.csv')
    np.testing.assert_allclose(f.ground_truth_target,f.v-f.v**3/3-f.w+.5,rtol=1e-11,atol=1e-11)


def test_budget_splits_and_reproducible_external_splits(tmp_path):
    man=generate_advanced(tmp_path/'suite',n=180)
    it=next(x for x in man if x['name']=='lorenz_dz')
    full,planned=_config(it,'paretosignal_full',60,42,12,.05,{})
    assert planned<=60 and full.flaml_seconds<=30
    only,planned2=_config(it,'flaml_only',60,42,12,.05,{})
    assert only.flaml_seconds==33
    X,y,groups,truth,feat=_data(it,tmp_path/'suite')
    assert X.shape[1]==len(it['features']) and len(y)==len(truth)==len(groups)


def test_graceful_unavailable_backends_and_reports(tmp_path):
    generate_advanced(tmp_path/'suite',n=180)
    runs=run_suite(tmp_path/'suite',tmp_path/'out',dataset_names=['fitzhugh_nagumo_dv'],
                   arms=['sklearn_only'],seeds=[51],budget=30,save_full=False)
    assert runs.status.iloc[0]=='COMPLETED'
    assert runs.test_error.iloc[0]>=0
    assert (tmp_path/'out'/'comparison_runs.csv').exists()
    assert (tmp_path/'out'/'protocol.json').exists()
    assert runs.train_hash.iloc[0] and runs.validation_hash.iloc[0] and runs.test_hash.iloc[0]


def test_classification_pysr_inapplicable(tmp_path):
    from paretosignal.comparison import run_one
    data=generate_advanced(tmp_path/'suite',n=180)
    it=next(x for x in data if x['task']=='classification')
    row=run_one(it,tmp_path/'suite',tmp_path/'out','pysr_only',42,20)
    assert row['status']=='NOT_APPLICABLE'
