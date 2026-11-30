"""Audit known synthetic RHS, partition coverage, and locked-model OOD behavior.
No audit result is fed back into selection.
"""
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from joblib import load
from paretosignal.advanced_benchmarks import ODE_CASES
from paretosignal.comparison import _data,_config
from paretosignal.workbench import Workbench

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--suite',default='advanced_benchmarks');parser.add_argument('--runs',default='comparison_reports/head_to_head');parser.add_argument('--out',default='validation')
    args=parser.parse_args();suite=Path(args.suite);out=Path(args.out);out.mkdir(exist_ok=True,parents=True)
    manifest=json.loads((suite/'advanced_manifest.json').read_text());rows=[];coverage=[]
    for item in manifest:
        X,y,g,truth,cols=_data(item,suite)
        setting,_=_config(item,'sklearn_only',30,42,12,.05,{})
        engine=Workbench(setting);train,val,test=engine._split(X,y,g)
        row=dict(dataset=item['name'],rows=len(y),features=len(cols),groups=len(np.unique(g)) if g is not None else None)
        if item['name'] in ODE_CASES:
            case=ODE_CASES[item['name']]
            exact=np.array([case['f'](0,state)[case['target']] for state in X])
            row['max_analytic_truth_error']=float(np.max(np.abs(exact-truth)))
            np.testing.assert_allclose(exact,truth,rtol=1e-10,atol=1e-10)
        for name,ids in [('train',train),('validation',val),('test',test)]:
            row[name+'_rows']=len(ids)
            if item['task']=='classification':row[name+'_classes']=dict(zip(*[a.tolist() for a in np.unique(y[ids],return_counts=True)]))
        for i,col in enumerate(cols):
            coverage.append(dict(dataset=item['name'],feature=col,train_min=X[train,i].min(),train_max=X[train,i].max(),
                test_min=X[test,i].min(),test_max=X[test,i].max(),test_outside_train_range=float(np.mean((X[test,i]<X[train,i].min())|(X[test,i]>X[train,i].max())))))
        rows.append(row)
    (out/'data_audit.json').write_text(json.dumps(rows,indent=2))
    pd.DataFrame(coverage).to_csv(out/'state_space_coverage.csv',index=False)
    diagnostics=[];calibration=[];symbolic_checks=[]
    for result_path in Path(args.runs).glob('*/*/seed_*/result.json'):
        result=json.loads(result_path.read_text());folder=result_path.parent
        if result['status']!='COMPLETED' or not (folder/'selected_model.joblib').exists():continue
        item=next(i for i in manifest if i['name']==result['dataset'])
        table=pd.read_csv(folder/'candidate_comparison.csv')
        for slack in (0.,.05,.1,.2):
            near=table[table.validation_error<=table.validation_error.min()*(1+slack)+1e-8]
            choice=near.sort_values(['batch_ms_per_row','model_kib']).iloc[0]
            calibration.append(dict(dataset=result['dataset'],arm=result['arm'],seed=result['seed'],relative_slack=slack,
                selected=choice.label,validation_error=choice.validation_error,batch_ms_per_row=choice.batch_ms_per_row,model_kib=choice.model_kib))
        if item['name'] not in ODE_CASES:continue
        X,y,g,truth,cols=_data(item,suite);case=ODE_CASES[item['name']]
        setting,_=_config(item,'sklearn_only',30,result['seed'],12,.05,{})
        tr,va,te=Workbench(setting)._split(X,y,g)
        rng=np.random.default_rng(result['seed']+10101)
        lo=X[tr].min(0);hi=X[tr].max(0);span=hi-lo
        probes=rng.uniform(lo-.2*span,hi+.2*span,size=(500,X.shape[1]))
        targets=np.array([case['f'](0,state)[case['target']] for state in probes])
        model=load(folder/'selected_model.joblib') # Trusted exports from this project only.
        if result.get('backend')=='pysr' and result.get('view')=='raw':
            import sympy as sp
            equations={'lorenz_dx':'10*(x1-x0)','lorenz_dz':'x0*x1-8*x2/3',
                'rossler_dz':'1/5+x2*(x0-57/10)','fitzhugh_nagumo_dv':'x0-x0**3/3-x1+1/2',
                'van_der_pol_dw':'2*(1-x0**2)*x1-x0','selkov_du':'x0*(x0*x1-1)/10'}
            discovered=model.named_steps['model'].expression
            reference=sp.sympify(equations[item['name']],rational=True)
            exact=sp.simplify(discovered-reference)==0
            symbolic_checks.append(dict(dataset=item['name'],arm=result['arm'],seed=result['seed'],
                expression=str(discovered),reference=str(reference),exact_symbolic_equality=bool(exact),
                functional_nrmse=result.get('functional_nrmse')))

        for noise in (0.,.01,.05,.1):
            noisy=probes+rng.normal(size=probes.shape)*noise*X[tr].std(0)
            pred=model.predict(noisy)
            diagnostics.append(dict(dataset=result['dataset'],arm=result['arm'],seed=result['seed'],input_noise_relative_train_sd=noise,
                ode_state_box_rmse=float(np.sqrt(np.mean((pred-targets)**2))),n_probes=len(probes),
                outside_training_box_fraction=float(np.mean(np.any((probes<lo)|(probes>hi),axis=1)))))
    pd.DataFrame(symbolic_checks).to_csv(out/'exact_vs_functional_recovery.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(out/'locked_model_ood_noise.csv',index=False)
    pd.DataFrame(calibration).to_csv(out/'validation_constraint_sensitivity.csv',index=False)
    print('Audited',len(rows),'datasets; no truth column used in fitting or selection.')
if __name__=='__main__':main()
