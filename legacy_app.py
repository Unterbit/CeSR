"""CeSR research workbench. Launch: python -m streamlit run app.py"""
from __future__ import annotations
from datetime import datetime
from io import BytesIO
from pathlib import Path
import json
import zipfile
import importlib.util
import hashlib
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from paretosignal.synthetic import generate_reference
from paretosignal.advanced_benchmarks import generate_advanced
from paretosignal.geometry import fit_circle
from paretosignal.stress import stress_selected
from paretosignal.workbench import Workbench,WorkbenchSettings
from paretosignal.plots import result_plot

BASE=Path(__file__).resolve().parent
DATA=BASE/'benchmarks'
ADVANCED=BASE/'advanced_benchmarks'
PUBLISHED=BASE/'published_benchmarks'
REPORTS=BASE/'reports'
REPORTS.mkdir(exist_ok=True)
if not (DATA/'manifest.json').exists():generate_reference(DATA,n=500,seed=42)
if not (ADVANCED/'advanced_manifest.json').exists():generate_advanced(ADVANCED,n=500,seed=42)

st.set_page_config(page_title='CeSR | Model Error Workbench',page_icon='📈',layout='wide')
st.markdown('''<style>
.block-container{padding-top:1.5rem;max-width:1300px}
h1{letter-spacing:-.03em}h2{letter-spacing:-.02em}
[data-testid="stMetric"]{background:#f6f8fb;border:1px solid #e4e9f1;padding:12px;border-radius:8px}
</style>''',unsafe_allow_html=True)
st.title('CeSR')
st.caption('Computationally Efficient Signal Regression · AutoML + PySR · signal analysis · transparent model selection')

workspace=st.radio('Workspace',['Blind model selection','Single dataset workbench','Competitor comparison'],horizontal=True)
if workspace=='Blind model selection':
    from paretosignal.blind_dashboard import render
    render(BASE)
    st.stop()
if workspace=='Competitor comparison':
    from paretosignal.comparison import ARMS,run_suite
    st.subheader('Compare CeSR with standalone competitors')
    st.caption('Runs reproducible, paired external splits. No performance values are fabricated when a backend is not installed. '
               'Each arm runs in an isolated process with a strict total wall deadline, including startup and exports.')
    items=json.loads((ADVANCED/'advanced_manifest.json').read_text())
    names=[i['name'] for i in items]
    dset=st.multiselect('Scientific benchmark datasets',names,
                        default=[x for x in ['lorenz_dz','fitzhugh_nagumo_dv','emg_inspired_windows'] if x in names])
    selected_arms=st.multiselect('Comparison arms',list(ARMS),
                         default=['sklearn_only','flaml_only','pysr_only','paretosignal_full'])
    c1,c2,c3=st.columns(3)
    with c1:seeds_text=st.text_input('Random seeds (comma separated)','42,43,44')
    with c2:per_budget=st.number_input('Total wall deadline per arm (seconds)',min_value=5,value=60,step=10)
    with c3:tol=st.slider('Relative accuracy slack (%)',min_value=0,max_value=50,value=5)
    d1,d2=st.columns(2)
    with d1:max_runtime=st.number_input('Maximum batch latency ms/row (0 = no cap)',min_value=0.0,value=0.0)
    with d2:max_memory=st.number_input('Maximum saved model size (KiB; 0 = no cap)',min_value=0.0,value=0.0)
    from datetime import datetime
    import uuid
    if 'comparison_destination' not in st.session_state:
        st.session_state.comparison_destination=str(BASE/'comparison_reports'/'dashboard')
    destination=Path(st.session_state.comparison_destination)
    if st.button('Run side-by-side benchmark',type='primary'):
        try:
            seeds_list=[int(v.strip()) for v in seeds_text.split(',') if v.strip()]
            if not seeds_list or not selected_arms or not dset:raise ValueError('Choose at least one seed, dataset and arm')
            constr={}
            if max_runtime>0:constr['max_latency_ms']=float(max_runtime)
            if max_memory>0:constr['max_model_kb']=float(max_memory)
            destination=BASE/'comparison_reports'/('dashboard_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
            st.session_state.comparison_destination=str(destination)
            with st.spinner('Training each competitor separately; output CSVs are written after every run...'):
                run_suite(ADVANCED,destination,dset,selected_arms,seeds_list,int(per_budget),
                          tolerance=tol/100,constraints=constr,save_full=True)
        except Exception as exc:st.error(f'Comparison failed: {type(exc).__name__}: {exc}')
    report=destination/'comparison_runs.csv'
    if report.exists():
        results=pd.read_csv(report)
        st.subheader('Individual trial outcomes')
        st.dataframe(results,use_container_width=True,hide_index=True)
        st.download_button('Download individual trials',results.to_csv(index=False),file_name='comparison_runs.csv')
        summ=destination/'comparison_summary.csv'
        if summ.exists() and summ.stat().st_size>1:
            summdf=pd.read_csv(summ)
            st.subheader('Across-seed summary')
            st.dataframe(summdf,use_container_width=True,hide_index=True)
            st.download_button('Download summary',summdf.to_csv(index=False),file_name='comparison_summary.csv')
        import io, zipfile
        report_bytes=io.BytesIO()
        with zipfile.ZipFile(report_bytes,'w',zipfile.ZIP_DEFLATED) as z:
            for f in destination.rglob('*'):
                if f.is_file() and f.name!='.running.lock':z.write(f,f.relative_to(destination))
        st.download_button('Download complete comparison (ZIP)',report_bytes.getvalue(),file_name='comparison_report.zip',mime='application/zip')
        st.caption('An unavailable dependency is NOT a failed model score. Compare total measured wall time, including initialization and export overhead.')
        charts=list(destination.glob('*_error_vs_latency.png'))
        if charts:
            chart=st.selectbox('Accuracy–latency plot',[c.name for c in charts])
            st.image(str(destination/chart))
    else:
        st.info('No comparison report yet. Choose arms and datasets above, then launch the experiment.')
    st.stop()

manifest=json.loads((DATA/'manifest.json').read_text())['datasets']
choices=['Synthetic reference','Advanced ground-truth systems','Upload CSV']
if (PUBLISHED/'advanced_manifest.json').exists():
    choices.insert(2,'Imported published benchmarks')
mode=st.radio('Dataset source',choices,horizontal=True)
if mode=='Synthetic reference':
    dataset=st.selectbox('Known ground-truth problem',list(manifest),format_func=lambda s:s.replace('_',' ').title())
    m=manifest[dataset]
    df=pd.read_csv(DATA/m['path'])
    st.caption(m['notes']+'   |   Ground truth: '+m['formula'])
elif mode in ('Advanced ground-truth systems','Imported published benchmarks'):
    folder=ADVANCED if mode=='Advanced ground-truth systems' else PUBLISHED
    advanced=json.loads((folder/'advanced_manifest.json').read_text())
    ids={d['name']:d for d in advanced}
    dataset=st.selectbox('Advanced scientific benchmark',list(ids),format_func=lambda x:x.replace('_',' ').title())
    raw_m=ids[dataset]
    df=pd.read_csv(folder/raw_m['file'])
    m={'task':raw_m['task'],'target':raw_m['target'],'features':raw_m['features'],
       'ground_truth_column':raw_m.get('truth'),'group_column':raw_m.get('groups'),
       'formula':raw_m.get('equation') or '','notes':raw_m.get('notes',''),
       'views':raw_m.get('views',['raw']),'recommended_split':raw_m.get('recommended_split','random')}
    st.caption(m['notes']+'  |  '+str(raw_m.get('source') or 'Locally generated benchmark'))
else:
    upload=st.file_uploader('Upload a CSV with one row per example/window',type=['csv'])
    if upload is None:
        st.info('Choose a bundled or published reference dataset, or upload a CSV to start.')
        st.stop()
    try:df=pd.read_csv(upload)
    except Exception as exc:
        st.error(f'CSV could not be read: {exc}');st.stop()
    m=None
dataset_key=(mode, dataset if mode!='Upload CSV' else upload.name, len(df), tuple(df.columns),
             hashlib.sha256(upload.getvalue()).hexdigest() if mode=='Upload CSV' else None)
if st.session_state.get('last_dataset_key') != dataset_key:
    for key in ('engine','folder','stability','last_stress'):st.session_state.pop(key,None)
    st.session_state['last_dataset_key']=dataset_key
if len(df)<35:
    st.warning('Fewer than 35 rows is usually insufficient for a three-way holdout evaluation.')
if df.shape[0]>50000:
    st.error('This interactive workbench caps uploaded datasets at 50,000 rows. Use the CLI or reduce your data.');st.stop()

if m and m['task']=='implicit_geometry':
    st.subheader('Implicit geometry experiment — special-case circle fitting')
    st.warning('A fixed-radius ring has no supervised target. This is a **circle-specific fitting diagnostic**, not a PySR/AutoML search or universal implicit-equation discovery.')
    cols=st.columns(2)
    with cols[0]:
        fig,ax=plt.subplots(figsize=(5,4));ax.scatter(df.x,df.y,s=7,color='#1b69df')
        ax.set_aspect('equal');ax.set_xlabel('x');ax.set_ylabel('y');ax.set_title('Observed geometry');st.pyplot(fig);plt.close(fig)
    with cols[1]:
        res=fit_circle(df.x,df.y)
        st.metric('Estimated radius',f"{res['radius']:.5f}")
        st.metric('Radial RMSE',f"{res['radial_rmse']:.5f}")
        st.code(res['equation'],language='text')
        st.json(res)
    st.stop()

st.subheader('1. Dataset & objective')
col1,col2,col3=st.columns([1,1,1])
options=list(df.columns)
def default(label,value):return options.index(value) if value in options else 0
with col1:
    task=st.selectbox('Prediction task',['regression','classification'],index=['regression','classification'].index(m['task']) if m else 0)
    target=st.selectbox('Target column',options,index=default('target',m['target'] if m else 'target'))
with col2:
    ground_truth_opts=['(none)']+[c for c in options if c!=target]
    preset_gt=m.get('ground_truth_column') if m else next((c for c in ('ground_truth_target','noiseless_target','truth_noiseless') if c in ground_truth_opts),None)
    gt=st.selectbox('Noiseless ground-truth column (optional)',ground_truth_opts,
        index=ground_truth_opts.index(preset_gt) if preset_gt in ground_truth_opts else 0,
        help='Only used for diagnostic evaluation AFTER model selection. Never used for fitting.')
    group_opts=['(none)']+[c for c in options if c not in (target,gt)]
    preset_group=m.get('group_column') if m else None
    group=st.selectbox('Subject/group column (optional)',group_opts,
        index=group_opts.index(preset_group) if preset_group in group_opts else 0,
        help='Keeps all rows from a subject/group in one split to prevent leakage.')
with col3:
    forbidden={target,gt if gt!='(none)' else None,group if group!='(none)' else None}
    available=[c for c in options if c not in forbidden]
    default_features=[c for c in m['features'] if c in available] if m else available
    features=st.multiselect('Input feature columns',available,default=default_features)
    formula=st.text_input('Known equation / expected relationship (documentation only)',value=m['formula'] if m else '',
        help='Displayed in reports only. Never evaluated as code or passed to the model. Ground-truth values must be supplied as a separate column.')
with st.expander('Preview / data checks',expanded=False):
    st.dataframe(df.head(12),use_container_width=True)
    st.write(f'{len(df):,} rows × {len(df.columns)} columns | Missing values: {int(df.isna().sum().sum())}')
    st.info('For windowed signals, each row is one window and each feature is an ordered time sample. For t→y equation fitting, use one numeric t feature and raw view.')

if not features:
    st.error('Select at least one numerical input feature.');st.stop()
try:
    X=df[features].to_numpy(dtype=float)
    y=df[target].to_numpy()
    if task=='regression': y=y.astype(float)
    truth=df[gt].to_numpy(dtype=float) if gt!='(none)' else None
    groups=df[group].to_numpy() if group!='(none)' else None
    if np.isinf(X).any():raise ValueError('Predictors contain infinite values')
    if pd.isna(y).any():raise ValueError('Target contains missing values')
    if truth is not None and not np.isfinite(truth).all():raise ValueError('Ground truth contains missing/nonfinite values')
    if groups is not None and pd.isna(groups).any():raise ValueError('Group ID contains missing values')
    if task=='classification' and len(np.unique(y))<2:raise ValueError('Classification needs at least two classes')
except Exception as exc:
    st.error(f'Dataset validation: {exc}');st.stop()

st.subheader('2. Search and user requirements')
with st.form('settings'):
    left,middle,right=st.columns(3)
    with left:
        st.markdown('**Search methods**')
        backend_choices=['adaptive','symbolic','oscillator','sklearn','flaml','pysr','dtw']
        usable=['adaptive','symbolic','sklearn','flaml']+(['pysr','oscillator'] if task=='regression' else [])+(['dtw'] if task=='classification' else [])
        backends=st.multiselect('Discovery engines (sklearn = fixed comparison baselines)',usable,default=[x for x in ['adaptive','symbolic','flaml','pysr'] if x in usable],
             help='Adaptive uses Optuna to tune sklearn families. FLAML/PySR are optional; sklearn is baseline-only.')
        applicable=['raw']+(['stats','fft','raw_fft','wavelet','welch','autocorr','timefreq','catch22'] if len(features)>=16 else [])
        automatic_views=st.checkbox('Automatically discover signal representations',value=True,
            help='Tests representations suggested from training data; for tabular datasets uses raw features.')
        manual_views=st.multiselect('Manual signal views (advanced override)',applicable,
            default=[v for v in (m.get('views',['raw']) if m else ['raw']) if v in applicable],
            disabled=automatic_views,help='Only use FFT/wavelets when columns are ordered samples from a signal.')
        views=['auto'] if automatic_views else manual_views
        impute_missing=st.checkbox('Fill missing tabular values with training-fold medians',value=False,help='For tabular raw features only. Signal gaps require separate handling.')
        if np.isnan(X).any():st.warning('Missing values found: choose tabular input and enable median imputation, or clean the data first.')
        input_kind=st.selectbox('Input structure',('auto','tabular','signal_window'),
            help='Auto tests signal-window representations only when the feature structure suggests a waveform.')
        adaptive_seconds=st.number_input('Adaptive model tuning budget per representation (sec)',min_value=5,max_value=3600,value=45,step=5)
        inner_folds=st.number_input('Training cross-validation folds',min_value=2,max_value=10,value=3,step=1)
        adaptive_trials=st.number_input('Maximum tuning trials per representation',min_value=5,max_value=1000,value=35,step=5)
        adaptive_top_k=st.number_input('Distinct tuned finalists per representation',min_value=1,max_value=20,value=5)
        flaml_seconds=st.number_input('FLAML time budget per view (seconds)',min_value=2,max_value=3600,value=20,step=5)
        pysr_seeds=st.number_input('Independent PySR searches per view',min_value=1,max_value=20,value=1,help='The PySR time limit applies to each search.')
        pysr_maxsize=st.number_input('Maximum equation size',min_value=5,max_value=50,value=22)
        pysr_preset=st.selectbox('PySR operator preset',('general','polynomial'))
        pysr_iter=st.number_input('PySR iterations per seed',min_value=2,max_value=10000,value=40,step=10)
        pysr_timeout=st.number_input('PySR search timeout per seed (sec)',min_value=10,max_value=7200,value=120,step=10)
        max_symbolic_features=st.number_input('Maximum input features for PySR and symbolic',min_value=1,max_value=100,value=8)
    with middle:
        st.markdown('**Accuracy and efficiency**')
        maxrmse=st.number_input('Max validation RMSE (0 = no limit)',min_value=0.0,value=0.0,format='%.5f',disabled=task!='regression')
        score_metric=st.selectbox('Classification objective',('balanced_accuracy','accuracy','f1_macro','sensitivity','specificity'),disabled=task!='classification')
        label_options=['(none)']+([str(v) for v in np.unique(y)] if task=='classification' else [])
        positive_label=st.selectbox('Positive class for sensitivity / specificity',label_options,disabled=task!='classification')
        min_sensitivity=st.number_input('Minimum sensitivity (0 = no limit)',min_value=0.0,max_value=1.0,value=0.0,format='%.3f',disabled=task!='classification')
        min_specificity=st.number_input('Minimum specificity (0 = no limit)',min_value=0.0,max_value=1.0,value=0.0,format='%.3f',disabled=task!='classification')
        minplain=st.number_input('Minimum accuracy (0 = no limit)',min_value=0.0,max_value=1.0,value=0.0,format='%.3f',disabled=task!='classification')
        minacc=st.number_input('Minimum balanced accuracy (0 = no limit)',min_value=0.0,max_value=1.0,value=0.0,format='%.3f',disabled=task!='classification')
        maxlat=st.number_input('Max batched latency (ms/row; 0 = none)',min_value=0.0,value=0.0,format='%.4f')
        maxsize=st.number_input('Max serialized model size (KiB; 0 = none)',min_value=0.0,value=0.0)
        maxtrain=st.number_input('Max fitting time per model (sec; 0 = none)',min_value=0.0,value=0.0)
        slack=st.slider('Allowed relative validation error increase',min_value=0,max_value=50,value=5,step=1,format='%d%%')
        policy=st.selectbox('Recommendation priority',['fastest_near_best','smallest_near_best','best_accuracy'],
                 format_func=lambda x:{'fastest_near_best':'Fastest within accuracy tolerance','smallest_near_best':'Smallest within accuracy tolerance',
                     'best_accuracy':'Best validation accuracy among feasible'}[x])
    with right:
        st.markdown('**Validation design**')
        split_strategy=st.selectbox('Split method',['random','chronological'],
            index=1 if m and m.get('recommended_split')=='chronological' else 0,
            help='Chronological uses file row order; sort your CSV by timestamp first. Random splits may leak future temporal information.')
        embargo_rows=st.number_input('Gap between temporal splits (rows)',min_value=0,max_value=10000,value=0,
            disabled=split_strategy!='chronological' or group!='(none)',help='Drops rows at each boundary to reduce leakage from overlapping windows.')
        validation_fraction=st.slider('Validation fraction',.10,.35,.20,.05)
        test_fraction=st.slider('Untouched test fraction',.10,.35,.20,.05)
        seed=st.number_input('Random seed',min_value=0,max_value=100000,value=42)
        reps=st.slider('Repeated inference timing calls',min_value=5,max_value=51,value=11,step=2)
        strict=st.checkbox('Require all selected backends (fail if unavailable)',value=False)
        audit=st.checkbox('Audit every candidate on test (diagnostic only)',value=False,
            help='This is a post-selection diagnostic, never used to choose a model. Repeatedly tuning on it destroys the untouched-test guarantee.')
        st.caption('Test data are held out from model fitting, hyperparameter search, preprocessing fit, and selection.')
    submitted=st.form_submit_button('Run benchmark and model selection',type='primary',use_container_width=True)

if submitted:
    if not backends or not views:
        st.error('Choose at least one model backend and one signal representation.')
    elif task=='classification' and len(np.unique(y))<2:
        st.error('Need two or more classes.')
    else:
        settings=WorkbenchSettings(task=task,backend_names=tuple(backends),views=tuple(views),seed=int(seed),
             validation_fraction=validation_fraction,test_fraction=test_fraction,
             adaptive_seconds=float(adaptive_seconds),adaptive_trials=int(adaptive_trials),adaptive_top_k=int(adaptive_top_k),input_kind=input_kind,inner_folds=int(inner_folds),
             classification_metric=score_metric,positive_label=None if positive_label=='(none)' else positive_label,impute_missing=impute_missing,
             flaml_seconds=int(flaml_seconds),pysr_iterations=int(pysr_iter),pysr_timeout_seconds=int(pysr_timeout),pysr_seed_count=int(pysr_seeds),pysr_maxsize=int(pysr_maxsize),pysr_operator_preset=pysr_preset,max_pysr_features=int(max_symbolic_features),
             max_validation_error=maxrmse or None,min_balanced_accuracy=minacc or None,min_accuracy=minplain or None,min_sensitivity=min_sensitivity or None,min_specificity=min_specificity or None,
             max_latency_ms=maxlat or None,max_model_kb=maxsize or None,max_training_seconds=maxtrain or None,
             error_tolerance=slack/100,selection_policy=policy,profile_repeats=int(reps),
             audit_all_test_models=audit,strict_backends=strict,max_rows=50000,
             split_strategy=split_strategy,embargo_rows=int(embargo_rows))
        with st.spinner('Training candidate pipelines, profiling predictions, evaluating validation data...'):
            try:
                engine=Workbench(settings).fit(X,y,groups=groups,ground_truth=truth,
                                               feature_columns=features,formula=formula)
                folder=REPORTS/('run_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
                engine.save(folder)
                try:result_plot(engine,folder/'pareto_plot.png')
                except Exception:pass
                (folder/'run_settings.json').write_text(json.dumps({**vars(settings),
                    'feature_columns':features,'target_column':target,'ground_truth_column':gt,
                    'group_column':group},indent=2,default=str))
                st.session_state['engine']=engine
                st.session_state['folder']=str(folder)
            except Exception as exc:
                st.error(f'Run failed: {type(exc).__name__}: {exc}')
                st.info('If you are using PySR, try only the sklearn backend first. The detailed exception will also appear in your terminal.')
                st.exception(exc)

if 'engine' not in st.session_state:
    st.info('Select model families, define your requirements, and click **Run benchmark and model selection**.')
    st.stop()
eng=st.session_state['engine']; folder=Path(st.session_state['folder'])
res=eng.summary();tbl=eng.candidate_table()
st.subheader('3. Error analysis and findings')
if eng.selection_status=='NO_FEASIBLE_MODEL':
    st.error('NO FEASIBLE MODEL: none satisfied every requested requirement. The shown candidate is a diagnostic reference, NOT an acceptable recommendation.')
else:
    st.success('A feasible model was selected using VALIDATION data only.')
metrics=st.columns(5)
metrics[0].metric('Selected model',eng.selected_.label[:24])
metrics[1].metric('Validation error',f'{eng.selected_.val_error:.5f}')
metrics[2].metric('Test error',f'{eng.test_error_:.5f}')
metrics[3].metric('Batch ms / row',f'{eng.selected_.latency_ms:.4g}')
metrics[4].metric('Model size (KiB)',f'{eng.selected_.serialized_kb:.3g}')
st.caption('Regression error = RMSE; classification error = 1 − selected objective. Test error is not used to choose the model. Hardware-specific latency is measured locally.')

summary_tab,table_tab,complex_tab,pred_tab,stress_tab,inference_tab,repro_tab=st.tabs(['Overview','All candidate scores','Complexity / hardware','Predictions and ground truth','Signal stress / bandwidth','Predict new data','Export / reproducibility'])
with summary_tab:
    a,b=st.columns([1.3,1])
    with a:
        fig,ax=plt.subplots(figsize=(8,4.5))
        for backend_name,part in tbl.groupby('backend'):
            ax.scatter(part.batch_ms_per_row,part.validation_error,label=backend_name,alpha=.80,s=48)
        selected=tbl[tbl.selected].iloc[0]
        ax.scatter([selected.batch_ms_per_row],[selected.validation_error],s=180,marker='*',color='black',label='Selected')
        ax.set_xlabel('Median batched inference latency / row (ms)')
        ax.set_ylabel('Validation RMSE' if task=='regression' else '1 − '+eng.s.classification_metric)
        ax.set_title('Accuracy–latency trade-off (lower = better)')
        ax.legend(loc='best');ax.grid(alpha=.2)
        st.pyplot(fig);plt.close(fig)
    with b:
        st.markdown('**Model-selection rationale**')
        st.write(f'**Policy:** {eng.s.selection_policy.replace("_"," ")}')
        st.write(f'**Model:** {eng.selected_.label} ({eng.selected_.backend}, {eng.selected_.view})')
        st.write(f'**Feasible:** {len(eng.feasible_)} / {len(eng.candidates)} candidate models')
        st.write(f'**Pareto-efficient:** {len(eng.pareto_)} candidates')
        st.write(f'**Splits:** {eng.splits}')
        if eng.selected_.equation:st.code(eng.selected_.equation,language='text')
        if eng.errors:
            with st.expander(f'Backend failures or skips ({len(eng.errors)})'):
                for err in eng.errors:st.write('• '+err)
    equation_candidates=[c for c in eng.candidates if c.equation is not None and np.isfinite(c.val_error)]
    if equation_candidates:
        with st.expander('Best equation from each search method'):
            st.caption('Each formula is ranked by validation error. It may differ from the overall winner or fail your requirements. Only the overall winner was tested.')
            for backend in ('pysr','oscillator','symbolic'):
                candidates=[c for c in equation_candidates if c.backend==backend]
                if not candidates: continue
                best=min(candidates,key=lambda c:c.val_error)
                feasible=any(c is best for c in eng.feasible_)
                st.markdown(f'**{backend}** — validation error {best.val_error:.5g}; '+('feasible' if feasible else 'does not meet all requirements'))
                if backend=='oscillator':st.caption('Predefined damped-sinusoid template, with coefficients fitted on training data.')
                st.code(best.equation,language='text')
    st.markdown('**Final held-out test metrics**')
    st.dataframe(pd.DataFrame([eng.test_metrics_]),use_container_width=True,hide_index=True)
    if eng.truth_test_ is not None:
        st.info('Ground-truth diagnostics compare predictions to **noiseless values**. They do not establish exact symbolic-equation recovery.')
with table_tab:
    with st.expander('Separate validation, latency and size rankings'):
        from paretosignal.rankings import candidate_rankings
        rank_table=candidate_rankings(tbl)
        st.caption('Independent rankings, not a combined winner. Error and timing use validation only. Size is serialized joblib pipeline size, not RAM or operation count.')
        st.dataframe(rank_table,use_container_width=True,hide_index=True)
    st.dataframe(tbl,use_container_width=True,hide_index=True)
    st.download_button('Download all candidate measurements (CSV)',tbl.to_csv(index=False),file_name='candidate_comparison.csv',mime='text/csv')
    st.caption('Structural complexity proxy units differ across model families. Compare measured latency, error, and model size.')
    if eng.symbolic_runs_:
        with st.expander('PySR search results by seed'):
            st.dataframe(pd.DataFrame(eng.symbolic_runs_),use_container_width=True,hide_index=True)
            st.caption('Seeds are independent searches, not independent test datasets; time and iteration limits apply per seed and per view.')
    if eng.adaptive_trials_:
        with st.expander(f'Automatic hyperparameter-search history ({len(eng.adaptive_trials_)} trials)'):
            history=pd.DataFrame(eng.adaptive_trials_)
            st.dataframe(history,use_container_width=True,hide_index=True)
            st.download_button('Download tuning history',history.to_csv(index=False),file_name='adaptive_tuning_trials.csv',mime='text/csv')
            st.json(eng.adaptive_runs_)
            st.caption('Optimization uses only cross-validation folds within training data. Outer validation ranks finalists; test stays held out.')
    if eng.test_audit is not None:
        st.warning('Post-selection ALL-candidate test audit: diagnostic only. Do not iterate on model choices using these values as a second validation set.')
        st.dataframe(eng.test_audit,use_container_width=True,hide_index=True)
with complex_tab:
    st.markdown('**Selected model Big-O / structural complexity**')
    st.json(res['selected_complexity'])
    st.markdown('**Selected model measured inference and fitting**')
    d=eng.details[id(eng.selected_)]
    st.dataframe(pd.DataFrame([{**d['latency'],
         'training_seconds':eng.selected_.train_s,
         'train_peak_process_RSS_MiB':d['train_peak_rss_mb'],
         'train_peak_increment_RSS_MiB':d['train_rss_increase_mb']}]),use_container_width=True,hide_index=True)
    st.markdown('**Measured latency scaling with batch size**')
    try:
        sweep=pd.read_csv(folder/'selected_latency_scaling.csv')
        st.line_chart(sweep.set_index('batch_rows')['median_total_ms'])
    except Exception:pass
    st.caption('Big-O = asymptotic theoretical growth under explicit assumptions. p50/p95 are local timing samples; serialized model size ≠ runtime RAM. RSS polling is approximate and may miss short spikes.')
    st.markdown('**All model family complexity descriptions**')
    comp_rows=[{'candidate':d['label'],'backend':d['backend'],
      'feature_O':d['complexity'].get('feature_time_big_o'),
      'model_prediction_O':d['complexity'].get('model_predict_big_o_per_sample'),
      'training_O':d['complexity'].get('model_train_big_o'),
      'assumptions':d['complexity'].get('assumptions','')}
      for d in eng.model_details()]
    st.dataframe(pd.DataFrame(comp_rows),use_container_width=True,hide_index=True)
with pred_tab:
    vals=pd.DataFrame({'target':eng.y_test_,'prediction':eng.test_predictions_})
    if eng.truth_test_ is not None:vals['noiseless_truth']=eng.truth_test_
    st.dataframe(vals.head(70),use_container_width=True,hide_index=True)
    st.download_button('Download held-out test predictions',vals.to_csv(index=False),file_name='test_predictions.csv',mime='text/csv')
    a,b=st.columns(2)
    if task=='regression':
        with a:
            fig,ax=plt.subplots(figsize=(6,4));ax.scatter(eng.y_test_,eng.test_predictions_,alpha=.65,s=18)
            low=min(np.min(eng.y_test_),np.min(eng.test_predictions_));high=max(np.max(eng.y_test_),np.max(eng.test_predictions_))
            ax.plot([low,high],[low,high],'k--');ax.set(xlabel='Observed target',ylabel='Predicted target',title='Held-out prediction agreement');st.pyplot(fig);plt.close(fig)
        with b:
            fig,ax=plt.subplots(figsize=(6,4));ax.scatter(eng.test_predictions_,eng.y_test_-eng.test_predictions_,alpha=.65,s=18)
            ax.axhline(0,color='black',ls='--');ax.set(xlabel='Prediction',ylabel='Residual (target − prediction)',title='Held-out residuals');st.pyplot(fig);plt.close(fig)
    else:
        from sklearn.metrics import ConfusionMatrixDisplay
        with a:
            fig,ax=plt.subplots(figsize=(6,4));ConfusionMatrixDisplay.from_predictions(eng.y_test_,eng.test_predictions_,ax=ax,cmap='Blues',colorbar=False)
            st.pyplot(fig);plt.close(fig)
with stress_tab:
    st.markdown('**Operating conditions — post-selection diagnostic**')
    st.caption('For rows containing an ordered waveform with evenly-spaced time samples. The target must remain meaningful after added noise or filtering; otherwise, do not interpret this as model robustness.')
    if eng.X_test_.shape[1]<16:
        st.info('Signal stress tests require at least 16 time samples per window. The selected dataset has too few features.')
    else:
        frequency=st.number_input('Window sampling frequency (Hz)',min_value=1.0,max_value=100000.0,value=128.0,step=1.0)
        tolerance_increase=st.number_input('Max allowed increase in test error (absolute)',min_value=0.0,value=0.05,step=0.01,
            help='Used to estimate tolerable input noise and minimum low-pass cutoff for these synthetic perturbations. This is not a clinical acceptability threshold.')
        if st.button('Evaluate noise and low-pass robustness'):
            try:
                stress,band=stress_selected(eng,sampling_hz=frequency)
                stress.to_csv(folder/'stress_test.csv',index=False)
                (folder/'spectral_description.json').write_text(json.dumps(band,indent=2))
                st.session_state['last_stress']=(stress,band,str(folder))
            except Exception as exc:st.error(f'Stress test failed: {exc}')
        saved=st.session_state.get('last_stress')
        if saved and saved[2]==str(folder):
            data,band,_=saved
            st.markdown('**Spectral description (empirical, not a safe-use guarantee)**')
            st.json(band)
            base=float(eng.test_error_)
            data=data.copy()
            data['within_error_tolerance']=data.error <= base+tolerance_increase
            st.dataframe(data,use_container_width=True,hide_index=True)
            selectedband=data[(data.test=='lowpass')&(data.within_error_tolerance)&data.cutoff_hz.notna()]
            if len(selectedband):st.metric('Lowest tested cutoff meeting error tolerance',f'{selectedband.cutoff_hz.min():.2f} Hz')
            st.caption('This cutoff is only a result of these specific perturbations and targets; it is not a physiological bandwidth requirement or deployment guarantee.')
            for typ in ('noise','lowpass'):
                part=data[data.test==typ].copy()
                if len(part):
                    xcol='input_noise_fraction' if typ=='noise' else 'cutoff_hz'
                    if xcol in part:st.line_chart(part.set_index(xcol)['error'])
            st.download_button('Download stress-test measurements',data.to_csv(index=False),file_name='stress_test.csv',mime='text/csv')
with inference_tab:
    st.markdown('**Apply the selected full pipeline to previously unseen CSV data**')
    st.caption('Every new CSV must contain the same input feature columns in the same logical units as training. Preprocessing is included in the saved pipeline.')
    if eng.selection_status=='NO_FEASIBLE_MODEL':
        st.warning('Your candidate violates at least one requirement. Predictions are for diagnostics, not a deployment recommendation.')
    newdata=st.file_uploader('New CSV',type=['csv'],key='new_predictions_csv')
    if newdata is not None:
        try:
            new_df=pd.read_csv(newdata)
            missing=[col for col in eng.columns if col not in new_df]
            if missing:st.error(f'Missing feature columns: {missing}')
            elif len(new_df)>50000:st.error('Prediction upload limited to 50,000 rows')
            else:
                predictions=eng.selected_.estimator.predict(new_df[eng.columns].to_numpy(dtype=float))
                new_df['prediction']=predictions
                st.dataframe(new_df.head(20),use_container_width=True,hide_index=True)
                st.download_button('Download predictions',new_df.to_csv(index=False),file_name='new_predictions.csv',mime='text/csv')
        except Exception as exc:st.error(f'New data prediction failed: {exc}')
with repro_tab:
    st.markdown('**Files available from this run**')
    st.write(folder)
    for p in sorted(folder.iterdir()):st.write(f'• `{p.name}` ({p.stat().st_size/1024:.1f} KiB)')
    binary=BytesIO()
    with zipfile.ZipFile(binary,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in folder.iterdir():
            if p.is_file():z.write(p,arcname=p.name)
    st.download_button('Download FULL run report (ZIP)',binary.getvalue(),file_name=folder.name+'.zip',mime='application/zip',type='primary')
    st.caption('Contains a joblib model: only open serialized model files that YOU created and trust. No files are transmitted to an external service by this app.')
    with st.expander('Evaluate the complete search on outer folds'):
        st.caption('This re-runs the selected search on each outer training fold. Budgets apply per view, seed and fold, so it can take much longer. Outer folds estimate the selection procedure, not a single final model. If you already inspected this dataset during development, use genuinely new data for final verification.')
        outer_folds=st.number_input('Outer folds',min_value=2,max_value=10,value=3,key='v10_outer_folds')
        outer_repeats=st.number_input('Outer repeats (random splits only)',min_value=1,max_value=10,value=1,key='v10_outer_repeats')
        group_vote=st.checkbox('Also report group-majority metrics',value=False,disabled=(groups is None or eng.s.task!='classification'),key='v10_group_vote')
        if st.button('Run outer-fold evaluation',key='v10_run_evaluation'):
            try:
                run_settings=json.loads((folder/'run_settings.json').read_text())
                if (features!=eng.columns or target!=run_settings['target_column'] or group!=run_settings['group_column'] or task!=eng.s.task):
                    raise ValueError('The data configuration has changed. Run the main search again before evaluating it.')
                from paretosignal.evaluation import evaluate_search,write_evaluation
                from paretosignal.output_paths import fresh_run_directory
                with st.spinner('Re-running the full search within each outer fold...'):
                    result=evaluate_search(X,y,eng.s,groups=groups,outer_folds=int(outer_folds),outer_repeats=int(outer_repeats),seed=eng.s.seed,group_metric=group_vote)
                    path=write_evaluation(fresh_run_directory(folder/'outer_evidence'),result)
                st.session_state['outer_evidence']=(str(folder),str(path))
            except Exception as exc:st.error(f'Outer evaluation failed: {exc}')
        saved=st.session_state.get('outer_evidence')
        if saved and saved[0]==str(folder):
            evidence=Path(saved[1]);summary=json.loads((evidence/'evaluation_summary.json').read_text())
            if summary['status']!='COMPLETED':st.warning('Outer evaluation status: '+summary['status']+'; inspect fold failures or warnings.')
            else:st.success('All outer folds completed. This is not an external final test.')
            if summary.get('outer_folds_missing_point_estimate_requirements',0):
                st.warning(f"{summary['outer_folds_missing_point_estimate_requirements']} outer folds missed at least one requested performance target.")
            st.json(summary)
            st.dataframe(pd.read_csv(evidence/'outer_fold_results.csv'),use_container_width=True,hide_index=True)
            archive=BytesIO()
            with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
                for item in evidence.iterdir():
                    if item.is_file():z.write(item,arcname=item.name)
            st.download_button('Download outer-fold evidence',archive.getvalue(),file_name='outer_evidence.zip',mime='application/zip')

st.divider()
st.subheader('4. Repeatability study (optional)')
st.caption('Runs additional randomized train/validation/test splits on the current dataset. Each iteration re-trains the models; PySR and AutoML runs can be computationally expensive. Success is defined using an explicit empirical criterion, NOT assumed to be 99%.')
c1,c2,c3=st.columns(3)
with c1:n_trials=st.number_input('Number of seeds',min_value=2,max_value=30,value=3,step=1)
with c2:desired_rmse=st.number_input('Maximum noiseless test RMSE for functional recovery',min_value=0.0,value=.08,format='%.4f',disabled=truth is None or task!='regression')
with c3:study_fast=st.checkbox('Use sklearn-only for a quick repeatability check',value=True)
if st.button('Run repeatability study'):
    studies=[]
    btuple=('sklearn',) if study_fast else tuple(backends)
    with st.spinner('Running repeated seeds...'):
        for i in range(int(n_trials)):
            s=WorkbenchSettings(task=task,backend_names=btuple,views=tuple(views),seed=int(seed)+i,
                 validation_fraction=validation_fraction,test_fraction=test_fraction,
                 adaptive_seconds=float(adaptive_seconds),adaptive_trials=int(adaptive_trials),adaptive_top_k=int(adaptive_top_k),input_kind=input_kind,inner_folds=int(inner_folds),
             classification_metric=score_metric,positive_label=None if positive_label=='(none)' else positive_label,impute_missing=impute_missing,
             flaml_seconds=int(flaml_seconds),pysr_iterations=int(pysr_iter),pysr_timeout_seconds=int(pysr_timeout),pysr_seed_count=int(pysr_seeds),pysr_maxsize=int(pysr_maxsize),pysr_operator_preset=pysr_preset,max_pysr_features=int(max_symbolic_features),
                 max_validation_error=maxrmse or None,min_balanced_accuracy=minacc or None,min_accuracy=minplain or None,min_sensitivity=min_sensitivity or None,min_specificity=min_specificity or None,
                 max_latency_ms=maxlat or None,max_model_kb=maxsize or None,max_training_seconds=maxtrain or None,
                 error_tolerance=slack/100,selection_policy=policy,profile_repeats=5,max_rows=50000,
                 split_strategy=split_strategy,embargo_rows=int(embargo_rows))
            try:
                one=Workbench(s).fit(X,y,groups=groups,ground_truth=truth,feature_columns=features,formula=formula)
                row={'seed':s.seed,'selected':one.selected_.label,'backend':one.selected_.backend,
                     'view':one.selected_.view,'status':one.selection_status,
                     'validation_error':one.selected_.val_error,'test_error':one.test_error_,
                     'latency_ms_per_row':one.selected_.latency_ms}
                if truth is not None and task=='regression':
                    row['noiseless_rmse']=one.test_metrics_['rmse_vs_noiseless_truth']
                    row['functional_recovery']=bool(one.test_metrics_['rmse_vs_noiseless_truth']<=desired_rmse)
                studies.append(row)
            except Exception as exc:studies.append({'seed':s.seed,'status':'FAILED','error':str(exc)})
    sdf=pd.DataFrame(studies)
    st.session_state['stability']=sdf
if 'stability' in st.session_state:
    sdf=st.session_state['stability'];st.dataframe(sdf,use_container_width=True,hide_index=True)
    if 'functional_recovery' in sdf:
        valid=sdf['functional_recovery'].dropna()
        st.metric('Functional recovery success',f'{100*valid.mean():.1f}%',help='Proportion meeting your selected noiseless RMSE threshold. This is NOT proof of exact symbolic equation discovery.')
    st.download_button('Download repeatability runs',sdf.to_csv(index=False),file_name='repeatability_study.csv',mime='text/csv')
