'use strict';

const $ = (id) => document.getElementById(id);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const el = (tag, className = '', text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
};
const number = new Intl.NumberFormat(undefined, {maximumFractionDigits: 3});
const precise = new Intl.NumberFormat(undefined, {maximumSignificantDigits: 5});
const metricNames = {accuracy: 'Accuracy', balanced_accuracy: 'Balanced accuracy', f1_macro: 'Macro F1', roc_auc: 'ROC AUC', average_precision: 'Average precision', log_loss: 'Log loss', recall: 'Recall', precision: 'Precision', f2: 'F2 score', rmse: 'RMSE', mae: 'Mean absolute error', r2: 'R²'};
const metricDescriptions = {accuracy: 'The fraction of correct category predictions.', balanced_accuracy: 'Average recall across classes, giving each class equal weight.', f1_macro: 'Balances precision and recall, with equal weight for each class.', roc_auc: 'How well the model ranks positive examples above negative ones.', average_precision: 'A ranking measure useful when the important outcome is uncommon.', log_loss: 'Rewards confident correct probabilities and penalizes confident mistakes.', recall: 'How many examples of the important outcome are detected.', precision: 'How often a prediction of the important outcome is correct.', f2: 'Balances precision and recall, with more emphasis on recall.', rmse: 'Prediction error in the target’s units; larger errors count more.', mae: 'Typical absolute error in the target’s units.', r2: 'Improvement over predicting the target average; higher is better.'};
const routes = {build: 'Build a model', runs: 'My experiments', predict: 'Make predictions', audits: 'Model audits', guide: 'Getting started'};
const presets = {quick: {time_budget_s:120, trial_timeout_s:60, max_trials:40,search_depth:'quick'}, thorough:{time_budget_s:600, trial_timeout_s:180, max_trials:160,search_depth:'standard'}, extended:{time_budget_s:1800, trial_timeout_s:300, max_trials:400,search_depth:'deep'}};
const priorityPresets = {accuracy:{mode:'accuracy',weights:[100,0,0],label:'Accuracy first'},balanced:{mode:'preferences',weights:[70,20,10],label:'Balanced'},fast:{mode:'preferences',weights:[60,30,10],label:'Fast predictions'},compact:{mode:'preferences',weights:[60,10,30],label:'Compact model'}};
const depthDescriptions = {quick:'Scout protects a compact set of starting families, then gives remaining time to useful alternatives.',standard:'Explore balances broader family coverage with parameter tuning and eligible ensemble comparisons.',deep:'Deep search protects more starting candidates, expands representation coverage, and gives tuning a larger allowance.'};
const state = {route:'build', step:1, file:null, datasetId:null, plan:null, overrides:{}, revision:0, interpreting:false, loading:false, run:null, runId:null, running:false, runs:[], samples:[], poll:null, timer:null, interpretTimer:null, predictionFile:null, evaluationFile:null, reportURLs:[], lastPollTime:0, lastElapsed:0, lastEvents:[], health:null, priorityMode:'accuracy',priorityPreset:'accuracy',inspectionError:null,scoreSignature:'',lastBest:null};

async function api(path, options = {}) {
  let response;
  try { response = await fetch(path, options); }
  catch { throw new Error('The local app could not be reached. Check that CeSR is still running, then try again.'); }
  let body;
  try { body = await response.json(); }
  catch { throw new Error(response.ok ? 'The app returned an unreadable response. Please try again.' : `The app could not complete this request (${response.status}).`); }
  if (!response.ok) {
    const detail = typeof body.detail === 'string' ? body.detail : Array.isArray(body.detail) ? body.detail.map(x => x.msg || '').filter(Boolean).join(' ') : body.error;
    const error=new Error(detail || 'The request could not finish. Check your inputs and try again.');error.code=body.code||body.error_code;error.status=response.status;throw error;
  }
  return body;
}
function postJSON(path, body) { return api(path, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)}); }
function setStatus(id, message = '', kind = '') { const node=$(id);const changed=node.textContent!==message; node.textContent=message; node.className=`inline-status ${kind}`.trim();if(changed&&kind==='error')feedback(node,'nudge'); }
function toast(message) { $('toast').textContent=message; $('toast').hidden=false;feedback($('toast'),'shine'); clearTimeout(state.toastTimer); state.toastTimer=setTimeout(() => {$('toast').hidden=true;}, 5000); }
function globalError(message) { $('global-message').textContent=message; $('global-message').hidden=!message; }
function finite(value) { return value !== null && value !== undefined && value !== '' && Number.isFinite(Number(value)); }
function formatScore(value, metric) {
  if (!finite(value)) return '—';
  return ['accuracy','balanced_accuracy','f1_macro','recall','precision','f2'].includes(metric) ? `${number.format(Number(value)*100)}%` : precise.format(Number(value));
}
function duration(seconds) { if (!finite(seconds)) return '—'; const value=Math.max(0,Math.floor(Number(seconds))); return value>=3600 ? `${Math.floor(value/3600)}:${String(Math.floor(value%3600/60)).padStart(2,'0')}:${String(value%60).padStart(2,'0')}` : `${Math.floor(value/60)}:${String(value%60).padStart(2,'0')}`; }
function prettySeconds(seconds) { if (!finite(seconds)) return '—'; if (seconds<1) return `${precise.format(seconds*1000)} ms`; return seconds<60 ? `${number.format(seconds)} s` : duration(seconds); }
function formatBytes(bytes) { if(!finite(bytes))return '—'; if(bytes>=1048576)return `${number.format(bytes/1048576)} MB`; return `${number.format(bytes/1024)} KB`; }
function human(value) { return String(value ?? '').replace(/[_-]/g,' ').replace(/\b\w/g, (x) => x.toUpperCase()); }
function safeURL(path) { if(!path)return null; try {const url=new URL(path,location.href);return url.origin===location.origin && ['http:','https:'].includes(url.protocol)?url.href:null;}catch{return null;} }
function downloadLink(node, path) {const href=safeURL(path);if(href){node.href=href;node.removeAttribute('aria-disabled');node.hidden=false;}else{node.removeAttribute('href');node.setAttribute('aria-disabled','true');node.hidden=true;}}
function dateLabel(value) { if(!value)return '';const d=new Date(value);return Number.isNaN(d.getTime())?'':d.toLocaleString(undefined,{month:'short',day:'numeric',hour:'numeric',minute:'2-digit'}); }
function first(...values) { return values.find(v=>v!==null&&v!==undefined); }

function route(name, {focus=false} = {}) {
  if(!(name in routes))name='build';state.route=name;
  $$('.page').forEach(node=>{node.hidden=node.id!==`page-${name}`;node.classList.toggle('active',!node.hidden);});
  $$('[data-route]').forEach(node=>{const on=node.dataset.route===name;node.classList.toggle('active',node.classList.contains('nav-item')&&on);if(node.classList.contains('nav-item')){if(on)node.setAttribute('aria-current','page');else node.removeAttribute('aria-current');}});
  $('page-label').textContent=routes[name];document.title=`${routes[name]} · CeSR Model Studio`;
  if(location.hash!==`#${name}`)history.replaceState(null,'',`#${name}`);
  if(name==='runs')loadRuns();if(name==='predict')loadRuns().then(populateRunSelectors);if(name==='audits'){loadRuns().then(populateRunSelectors);loadAudits();}
  if(focus){$('main').focus({preventScroll:true});window.scrollTo({top:0,behavior:'smooth'});}
}
function setStep(step, focus=false) {
  if(step===2&&!state.datasetId)return;
  if(step>=3&&!state.run)return;
  if(step===4&&state.run?.status!=='complete')return;
  state.step=step;$('build-grid').dataset.step=String(step);
  $$('.step-view').forEach(node=>node.hidden=node.id!==`step-${step}`);
  $$('[data-step-item]').forEach(node=>{const n=Number(node.dataset.stepItem);node.classList.toggle('active',n===step);node.classList.toggle('done',n<step);const btn=node.querySelector('button');btn.disabled=(n===2&&!state.datasetId)||(n>=3&&!state.run)||(n===4&&state.run?.status!=='complete')||(state.running&&n<3);if(n===step)btn.setAttribute('aria-current','step');else btn.removeAttribute('aria-current');});
  if(step<3){renderPriorityControls();renderUnderstanding(state.plan);}else if(state.run)renderRunUnderstanding(state.run);
  $('build-title').innerHTML = step===3?'Comparing models.<br><em>Following the evidence.</em>':step===4?'Your selected model.<br><em>The evidence behind it.</em>':'Build a model.<br><em>Set what matters.</em>'; 
  if(focus){const heading=$(`step-${step}`).querySelector('h2');heading.setAttribute('tabindex','-1');heading.focus({preventScroll:true});window.scrollTo({top:Math.max(0,document.querySelector('.stepper')?.offsetTop||0),behavior:'smooth'});}
}
function configureFieldsDisabled(disabled) {
  for(const id of ['dataset-file','goal','target','task','input-kind','metric','split','group-column','time-column','positive-label','time-budget','folds','memory','seed','symbolic','gap','trial-timeout','max-trials','max-latency','max-size','priority-accuracy','priority-latency','priority-size','accuracy-guardrail','experience-mode','resume-mode','backup-experience','clear-experience','meta-routing','lineage-id','retain-checkpoints','use-global-policy','public-catalogue-id','private-authorization','unrestricted-data','sync-collective','leave-collective','preview-collective','collective-consent-scope','collective-token','collective-join-authorized','collective-join-unrestricted','collective-join','collective-receive','collective-update','collective-withdraw','search-policy','confirmation-mode','confirmation-repeats','confirmation-ensemble'])$(id).disabled=disabled;
  renderExperimentalControls(disabled);
  $$('[data-sample],input[name="budget"],[data-priority-preset]').forEach(node=>node.disabled=disabled);$('edit-priorities').disabled=disabled||!state.datasetId;
  $('review-plan').disabled=disabled||!state.datasetId||state.interpreting;
  $('start-training').disabled=disabled||!state.plan?.ready||state.interpreting||!prioritiesValid()||!$('confirm-understanding').checked;
  $('edit-input').disabled=disabled;$('back-data').disabled=disabled;
}
function getOptions() {
  const values={...state.overrides,preset:document.querySelector('input[name="budget"]:checked')?.value||'thorough',time_budget_s:Number($('time-budget').value),trial_timeout_s:Number($('trial-timeout').value),max_trials:Number($('max-trials').value),folds:Number($('folds').value),memory_limit_mb:Number($('memory').value),seed:Number($('seed').value),gap:Number($('gap').value),symbolic:$('symbolic').value};
  if($('max-latency').value!=='')values.max_latency_ms=Number($('max-latency').value);
  if($('max-size').value!=='')values.max_model_mb=Number($('max-size').value);
  values.experience_mode=$('experience-mode').value;values.resume_mode=values.experience_mode==='off'?'off':$('resume-mode').value;values.meta_routing=values.experience_mode==='off'?'heuristic':$('meta-routing').value;values.lineage_id=$('lineage-id').value.trim()||null;values.retain_checkpoints=values.experience_mode!=='off'&&$('retain-checkpoints').checked;
  values.use_global_policy=$('use-global-policy').checked;
  const chosen=$('public-catalogue-id').value;values.public_catalogue_id=chosen&&chosen!=='private'?chosen:null;values.contribute_run=Boolean(chosen);values.contribution_scope=chosen==='private'?'reviewed_private_aggregate':'public_development';values.private_authorized=$('private-authorization').checked;values.unrestricted_confirmed=$('unrestricted-data').checked;
  values.selection_mode=state.priorityMode;values.objective_weights=priorityWeights();values.accuracy_guardrail=Number($('accuracy-guardrail').value)/100;values.search_depth=presets[values.preset]?.search_depth||'standard';
  values.search_policy=$('search-policy').value;values.confirmation_mode=$('confirmation-mode').value;values.confirmation_repeats=Number($('confirmation-repeats').value);values.confirmation_ensemble=values.confirmation_mode==='common_cv'&&$('confirmation-ensemble').value==='on';if(values.confirmation_mode==='off')values.ensemble=$('search-ensemble').value==='on';
  return values;
}
function setSelect(node, choices, value, placeholder) {
  const options=[];if(placeholder!==undefined)options.push(new Option(placeholder,''));
  for(const choice of choices){const item=typeof choice==='string'?{value:choice,label:choice}:choice;options.push(new Option(item.label,String(item.value)));}
  node.replaceChildren(...options);if(value!==null&&value!==undefined&&[...node.options].some(x=>x.value===String(value)))node.value=String(value);else if(node.options.length)node.selectedIndex=0;
}
function fillTable(node, columns, rows, target=null) {
  const head=el('thead'),headRow=el('tr');columns.forEach(c=>{const th=el('th',c===target?'target-cell':'',c);th.scope='col';headRow.append(th);});head.append(headRow);
  const body=el('tbody');rows.forEach(values=>{const row=el('tr');columns.forEach((c,i)=>{let value=Array.isArray(values)?values[i]:values[c];if(value===null||value===undefined)value='—';else if(typeof value==='object')value=JSON.stringify(value);const td=el('td',c===target?'target-cell':'',value);td.title=String(value);row.append(td);});body.append(row);});node.replaceChildren(head,body);
}
function renderData(data) {
  if(!data)return;$('data-overview').hidden=false;
  const columns=data.columns||[];
  const stats=[['Labelled examples',data.rows],['Input columns',data.features?.length??columns.length],['Missing cells',data.missing_cells]];
  $('data-stats').replaceChildren(...stats.filter(([,v])=>v!==undefined).map(([label,value])=>{const div=el('div','data-stat');div.append(el('strong','',number.format(value)),el('span','',label));return div;}));
  const preview=data.preview||{columns:[],rows:[]};const count=Math.min(8,preview.columns?.length||0);const shownCols=(preview.columns||[]).slice(0,count);const shownRows=(preview.rows||[]).slice(0,5).map(r=>Array.isArray(r)?r.slice(0,count):r);
  fillTable($('data-preview'),shownCols,shownRows,state.plan?.interpretation?.target);
  $('preview-note').textContent=shownRows.length?`First ${shownRows.length} rows${(preview.columns?.length||0)>count?` · first ${count} columns`:''}`:'Preview unavailable for this format';
  $('data-overview').querySelector('details').hidden=!shownCols.length;
  if(data.generated_sample){$('file-meta').textContent=`${number.format(data.rows||0)} examples · generated practice data`;$('upload-limit').textContent='Practice data illustrates the workflow; it is not benchmark evidence.';}
  else {$('file-meta').textContent=`${number.format(data.rows||0)} examples · ${human(data.input_kind||'dataset')}`;$('upload-limit').textContent='Original values stay unchanged until fold-specific preprocessing.';}
}
function renderUnderstanding(plan) {
  const it=plan?.interpretation;const data=plan?.dataset;document.querySelector('.understanding-panel').classList.toggle('has-data',Boolean(it));
  if(!it){$('understanding-summary').textContent=state.inspectionError?'CeSR could not finish inspecting this file. Your input is still available; retry the inspection.':'Add your examples and describe your goal. We’ll show you exactly how your request becomes a modelling task.';if(state.inspectionError){$('understanding-status').className='understanding-status inspection-error';$('understanding-status').replaceChildren(el('span','status-icon','!'),el('span','','Inspection interrupted'));$('understanding-reason').replaceChildren(el('strong','','An application error, not a missing answer.'),el('p','',state.inspectionError));}return;}
  $('understanding-summary').textContent=it.summary||'Review the details below. Explicit choices take precedence over suggestions.';
  $('understand-target').textContent=it.target?`${it.target}${it.task==='regression'?' · a number':it.task==='classification'?' · a category':''}`:'Choose the outcome column';
  const inputCount=it.features?.length??data?.features?.length;
  $('understand-input').textContent=[finite(data?.rows)?`${number.format(data.rows)} examples`:null,finite(inputCount)?`${inputCount} inputs`:null,it.input_kind==='signal_window'?'ordered signal windows':it.input_kind==='tabular'?'tabular measurements':null].filter(Boolean).join(' · ')||'Your labelled examples';
  $('understand-metric').textContent=metricNames[it.metric]||plan.plan?.metric_label||'A measure that fits your goal';
  $('understand-validation').textContent=plan.plan?.validation_label||{iid:'Independent held-out folds',group:`Unseen groups${it.group_column?` · ${it.group_column}`:''}`,time:`Later observations${it.time_column?` · ${it.time_column}`:''}`}[it.split]||'Review the validation boundary';
  const questions=[...new Set([...(plan.questions||[]),...(it.questions||[])])];const ready=plan.ready&&!state.interpreting&&!state.inspectionError&&prioritiesValid();
  $('understanding-dot').classList.toggle('ready',ready);
  $('understanding-status').className=`understanding-status ${ready?'ready':'needs-input'}`;
  $('understanding-status').replaceChildren(el('span','status-icon',ready?'✓':'○'),el('span','',state.interpreting?'Updating our understanding…':ready?'Ready for your review':questions.length?`${questions.length} ${questions.length===1?'detail needs':'details need'} your input`:'Add your prediction goal'));
  const reason=$('understanding-reason');reason.replaceChildren(el('strong','',ready?'A plan you can inspect.':'Let’s clarify the essentials.'),el('p','',questions[0]||'The comparison uses your declared metric and validation boundary. Training starts only when you choose it.'));
  if(state.inspectionError){$('understanding-status').className='understanding-status inspection-error';$('understanding-status').replaceChildren(el('span','status-icon','!'),el('span','','Inspection interrupted'));reason.replaceChildren(el('strong','','An application error, not a missing answer.'),el('p','',state.inspectionError));}else if(!prioritiesValid()){$('understanding-status').replaceChildren(el('span','status-icon','!'),el('span','','Choose at least one priority'));reason.replaceChildren(el('strong','','Your priorities need a positive weight.'),el('p','','Raise one of the importance sliders or choose a preset.'));}
}
function renderRunUnderstanding(run) {
  const interpretation=run.interpretation||{};
  renderUnderstanding({ready:true,interpretation,dataset:{name:run.dataset_name}});
  const priorities=run.priorities||run.result?.selection;
  const mode=priorities?.mode,weights=priorities?.weights_normalized;
  $('priority-preview-label').textContent=mode==='preferences'?'Weighted priorities · this run':mode==='accuracy'?'Accuracy first · this run':'Recorded priorities';
  $('priority-preview-detail').textContent=priorities?.summary||priorities?.rule||(mode==='accuracy'?'Best eligible validation score, with resource limits respected.':'This older run has no saved priority policy. Read its report for the selection settings.');
  const total=weights?['accuracy','latency','size'].reduce((sum,key)=>sum+(Number(weights[key])||0),0):0;
  ['accuracy','latency','size'].forEach((key,i)=>{$('priority-preview-mix').children[i].style.width=total>0?`${Math.max(0,Number(weights[key])||0)/total*100}%`:'0%';});
  const running=run.status==='running'||run.status==='queued',complete=run.status==='complete';
  $('understanding-status').className=`understanding-status ${running||complete?'ready':'needs-input'}`;
  $('understanding-status').replaceChildren(el('span','status-icon',complete?'✓':running?'◌':'○'),el('span','',complete?'Completed experiment':running?'Searching with reviewed inputs':human(run.status||'Recorded experiment')));
  $('understanding-reason').replaceChildren(el('strong','',complete?'These inputs and priorities shaped this run.':'Training follows the reviewed plan.'),el('p','',complete?'The delivered model and its recorded evidence are shown here. Change the next search from the review step.':'The current comparison uses the saved objective, validation boundary and resource limits.'));
}
function renderPlan(plan) {
  if(state.plan?.plan_token!==plan.plan_token){$('confirm-understanding').checked=false;feedback(document.querySelector('.understanding-panel'),'shine');}state.inspectionError=null;$('retry-inspection').hidden=true;$('retry-plan').hidden=true;state.plan=plan;state.datasetId=plan.dataset_id;const it=plan.interpretation||{};const data=plan.dataset||{};const p=plan.plan||{};renderData(data);renderUnderstanding(plan);
  $('brief-statement').textContent=it.summary||'Choose the outcome and prediction type to complete your training brief.';
  $('review-request').textContent=$('goal').value.trim()?`Your request: ${$('goal').value.trim()}`:'Your request: No description provided yet.';
  $('review-prediction').textContent=it.target?`Prediction: ${it.target} (${it.task==='classification'?'a category':it.task==='regression'?'a number':'review the output type'}).`:'Prediction: Choose the outcome column.';
  const reviewFeatures=it.features||data.features||[];$('review-inputs').textContent=reviewFeatures.length?`Inputs: ${reviewFeatures.join(', ')}`:'Inputs: Review the data fields below.';
  $('review-validation').textContent=`How results are checked: ${p.validation_label||({iid:'Independent examples; change this if rows share a person, machine or timeline.',group:'Keep related groups separate.',time:'Use earlier observations to check later ones.'}[it.split]||'Review the validation settings below.')}`;
  if(it.split==='time'&&!it.time_column)$('review-validation').textContent+=' The current row order is treated as time order; check that it goes from earlier to later.';
  $('review-objective').textContent=`What makes a result better: ${metricDescriptions[it.metric]||p.metric_label||metricNames[it.metric]||'Review the selected measure.'}`;
  $('review-budget').textContent=finite(p.budget_s)?`Recommended training time: up to ${number.format(Number(p.budget_s))} seconds, plus saving time.`:'Review the training time in settings.';
  const cautions=[...new Set([...(it.warnings||[]),...(plan.warnings||[])])];$('review-cautions').textContent=cautions.length?`Things to check: ${cautions.join(' ')}`:'';
  const cols=(data.columns||[]).map(c=>typeof c==='string'?c:c.name);
  setSelect($('target'),cols,it.target,'Choose a column');
  $('target').disabled=state.running||!cols.length;
  if(!cols.length&&it.target)setSelect($('target'),[it.target],it.target);
  $('task').value=it.task||'auto';$('input-kind').value=it.input_kind||'auto';$('split').value=it.split||'auto';
  const supported=it.task==='classification'?['accuracy','balanced_accuracy','f1_macro','roc_auc','average_precision','log_loss','recall','precision','f2']:it.task==='regression'?['rmse','mae','r2']:[];
  setSelect($('metric'),[{value:'auto',label:'Recommend a measure'},...supported.map(x=>({value:x,label:metricNames[x]}))],it.metric);
  $('metric-explanation').textContent=metricDescriptions[it.metric]||'The score used to compare candidates.';
  setSelect($('group-column'),cols.filter(c=>c!==it.target),it.group_column,'No grouping column');setSelect($('time-column'),cols.filter(c=>c!==it.target),it.time_column,'Use the current row order');
  $('time-control').hidden=it.split!=='time';$('group-control').hidden=it.split==='time'&&!it.group_column;
  const important=['recall','precision','f2','average_precision'].includes(it.metric);$('positive-control').hidden=!important;
  setSelect($('positive-label'),(data.target_distribution||[]).map(x=>({value:x.label,label:`${x.label} · ${number.format(x.count)} examples`})),it.positive_label,'Choose the important outcome');
  const features=it.features||data.features||[];const excluded=data.excluded_columns||[];
  const featureNode=$('feature-summary');featureNode.replaceChildren(el('strong','',`${features.length} predictor${features.length===1?'':'s'} will be used.`));
  if(features.length)featureNode.append(document.createTextNode(` ${features.slice(0,9).join(', ')}${features.length>9?`, and ${features.length-9} more`:''}.`));
  if(excluded.length)featureNode.append(el('div','',`Excluded from predictors: ${excluded.join(', ')}.`));
  const evidence=it.evidence||[];$('interpretation-evidence').replaceChildren(...evidence.map(item=>{const row=el('div','evidence-row');const header=el('div');header.append(el('strong','',human(item.field)),el('span','',item.source||'Goal and data checks'));row.append(header,el('p','',item.explanation||''));return row;}));const questions=[...new Set([...(plan.questions||[]),...(it.questions||[])])];if(questions.length)$('custom-settings').open=true;$('questions').hidden=!questions.length;$('questions').replaceChildren(el('h3','','A few details need your input.'));const list=el('ul');questions.forEach(q=>list.append(el('li','',q)));$('questions').append(list);
  const assumptions=[...(it.assumptions||[])];const warnings=[...new Set([...(it.warnings||[]),...(plan.warnings||[])])];$('check-count').textContent=`${assumptions.length+warnings.length} notes`;
  $('assumptions').replaceChildren(...assumptions.map(t=>{const row=el('div','check-line');row.append(el('span','check-mark','✓'),el('span','',t));return row;}),...warnings.map(t=>{const row=el('div','check-line');row.append(el('span','check-mark','!'),el('span','',t));return row;}));
  if(!assumptions.length&&!warnings.length)$('assumptions').append(el('p','small muted','No additional interpretation notes.'));
  const exp=p.experience||{};$('experience-summary').textContent=exp.mode==='off'?'No experience is read or saved.':exp.mode?`Reviewed local history: ${exp.datasets??0} datasets, ${exp.configurations??0} configurations, ${exp.trials??0} attempts. Prior settings are rechecked on your data.`:'The plan freezes available local history. Prior settings are rechecked on your data.';
  if(p.collective_contribution?.enabled)$('experience-summary').textContent+=` ${p.collective_contribution.scope==='reviewed_private_aggregate'?'Reviewed private aggregate':`Approved public training summaries for ${p.collective_contribution.catalogue_id}`} will be queued for ${p.collective_contribution.destination}. No data rows, labels, predictions or test results are included.`;
  if(p.global_intelligence?.enabled)$('experience-summary').textContent+=` Experimental collective policy ${p.global_intelligence.sequence} is frozen for this run.`;
  const families=p.families||[];const pc=$('plan-candidates');pc.replaceChildren();
  if(finite(p.available_count)||finite(p.candidate_count)){pc.append(el('strong','',`${number.format(p.available_count??p.candidate_count)} compatible pipeline${(p.available_count??p.candidate_count)===1?'':'s'} available.`),document.createTextNode(p.settings?.search_policy==='adaptive_multifidelity'?' The experimental search screens and promotes candidates within the budget.':' The search prioritizes diverse strong starting points, then compares and tunes promising alternatives.'));if(families.length){const chips=el('div','family-chips');families.slice(0,10).forEach(x=>chips.append(el('span','',human(x))));if(families.length>10)chips.append(el('span','',`+${families.length-10} families`));pc.append(chips);}if(p.unavailable?.length)pc.append(el('p','small',`${p.unavailable.length} optional or incompatible entries are excluded with recorded reasons.`));}
  if(p.search_explanation)pc.append(el('p','small muted',p.search_explanation));if(p.confirmation_explanation)pc.append(el('p','small muted',p.confirmation_explanation));
  $('review-plan').disabled=state.running||state.interpreting||!state.datasetId;
  $('start-training').disabled=state.running||state.interpreting||!plan.ready||!prioritiesValid()||!$('confirm-understanding').checked;$('edit-priorities').disabled=state.running||!state.datasetId;renderPriorityControls();renderDepth();
  if(state.step===2)setStatus('plan-status',questions.length?'Resolve the questions above to enable training.':'');
}

async function chooseFile(file) {
  if(state.running||state.loading){toast('Finish or stop the current run before changing its data.');return;}
  state.inspectionError=null;$('retry-inspection').hidden=true;clearTimeout(state.interpretTimer);const revision=++state.revision;state.file=file;state.datasetId=null;state.plan=null;state.overrides={};state.interpreting=true;state.run=null;state.runId=null;
  $('review-plan').disabled=true;$('data-overview').hidden=true;$('file-name').textContent=file?.name||'Drop your dataset here';$('file-label').textContent='Replace file';$('dropzone').classList.toggle('loaded',Boolean(file));setStatus('input-status','Reading the file and checking its structure…','loading');setStep(1);globalError('');
  if(!file){state.interpreting=false;return;}
  const limit=(state.health?.limits?.upload_mb||32)*1048576;
  if(!/\.(csv|tsv|ts|npz|zip)$/i.test(file.name)||file.size===0||file.size>limit){state.interpreting=false;setStatus('input-status',`Choose a nonempty CSV, TSV, .ts, .npz or image ZIP no larger than ${Math.round(limit/1048576)} MB.`,'error');return;}
  try {const form=new FormData();form.set('dataset',file);form.set('goal',$('goal').value);form.set('options',JSON.stringify(getOptions()));const plan=await api('/api/inspect',{method:'POST',body:form});if(revision!==state.revision)return;state.interpreting=false;renderPlan(plan);setStatus('input-status',plan.ready?'Dataset understood. Review the plan before training.':'Dataset loaded. Review the plan to resolve any questions.');}
  catch(error){if(revision===state.revision){state.interpreting=false;const internal=error.status>=500;state.inspectionError=internal?error.message:null;setStatus('input-status',error.message,'error');$('file-meta').textContent=internal?'Inspection interrupted — your file is still selected':'This file needs attention';$('retry-inspection').hidden=!internal;renderUnderstanding(state.plan);}}
}
async function reinterpret({notify=false} = {}) {
  $('confirm-understanding').checked=false;
  if(!state.datasetId||state.running)return state.plan;if(!prioritiesValid()){setStatus('plan-status','Raise at least one importance slider, or choose a priority preset.','error');return null;}state.inspectionError=null;$('retry-plan').hidden=true;
  clearTimeout(state.interpretTimer);const revision=++state.revision;state.interpreting=true;configureFieldsDisabled(false);$('review-plan').disabled=true;$('start-training').disabled=true;renderUnderstanding(state.plan);if(notify)setStatus(state.step===2?'plan-status':'input-status','Updating the training brief…','loading');
  try{const plan=await postJSON('/api/interpret',{dataset_id:state.datasetId,goal:$('goal').value,options:getOptions()});if(revision!==state.revision)return null;state.interpreting=false;renderPlan(plan);setStatus(state.step===2?'plan-status':'input-status',plan.ready?'Your training brief is up to date.':'Review the questions before training.');return plan;}
  catch(error){if(revision===state.revision){state.interpreting=false;state.inspectionError=error.status>=500?error.message:null;$('retry-plan').hidden=!state.inspectionError;state.plan={...state.plan,ready:false};$('plan-candidates').replaceChildren(el('p','small muted','The latest settings have not produced a reviewed plan. Resolve the message above to continue.'));$('review-plan').disabled=false;$('start-training').disabled=true;renderUnderstanding(state.plan);setStatus(state.step===2?'plan-status':'input-status',error.message,'error');}return null;}
}
function scheduleInterpret() {
  $('confirm-understanding').checked=false;
  if(state.running)return;clearTimeout(state.interpretTimer);$('goal-count').textContent=`${number.format($('goal').value.length)} / 4,000`;if(!state.datasetId)return;
  state.interpreting=true;$('start-training').disabled=true;$('review-plan').disabled=true;renderUnderstanding(state.plan);state.interpretTimer=setTimeout(()=>reinterpret(),500);
}
async function useSample(id) {
  if(state.running)return;const button=document.querySelector(`[data-sample="${id}"]`);button.disabled=true;setStatus('input-status','Loading generated practice data…','loading');
  try{if(!state.samples.length)state.samples=(await api('/api/samples')).samples||[];const sample=state.samples.find(x=>x.id===id);if(!sample)throw new Error('This sample is not available in this installation.');const response=await fetch(`/api/samples/${encodeURIComponent(id)}`);if(!response.ok)throw new Error('The sample could not be loaded.');const file=new File([await response.blob()],sample.filename||`${id}.csv`,{type:'text/csv'});$('goal').value=sample.goal||'';$('goal-count').textContent=`${number.format($('goal').value.length)} / 4,000`;await chooseFile(file);if(sample.options){state.overrides={...sample.options};await reinterpret();}toast('Generated practice data loaded. Choose Scout if you want a shorter first run.');}
  catch(error){setStatus('input-status',error.message,'error');}finally{button.disabled=state.running;}
}
function emptyState(title, text, action) {
  const wrap=el('div','empty-state');const sym=el('div','empty-symbol');sym.innerHTML='<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 5h16v14H4zM4 10h16M9 10v9"/></svg>';wrap.append(sym,el('h3','',title),el('p','',text));if(action){const btn=el('button','button secondary',action.label);btn.type='button';btn.addEventListener('click',action.fn);wrap.append(btn);}return wrap;
}

async function startTraining() {
  if(state.running)return;if(!prioritiesValid()){setStatus('plan-status','Choose at least one positive priority before training.','error');return;}$('start-training').disabled=true;setStatus('plan-status','Finalizing your training plan…','loading');
  const plan=await reinterpret();if(!plan?.ready){$('start-training').disabled=!state.plan?.ready;return;}
  $('start-training').disabled=true;state.loading=true;configureFieldsDisabled(true);
  try{const reply=await postJSON('/api/runs',{dataset_id:plan.dataset_id,plan_token:plan.plan_token});state.loading=false;state.runId=reply.run_id;localStorage.setItem('cesr.activeRun',state.runId);state.run={id:state.runId,status:'running',budget_s:plan.plan?.budget_s,elapsed_s:0,events:[],interpretation:plan.interpretation};state.running=true;state.lastPollTime=Date.now();state.lastElapsed=0;state.lastEvents=[];setStatus('plan-status','');configureFieldsDisabled(true);route('build');setStep(3,true);renderRun(state.run);await pollRun();startPolling();loadRuns();}
  catch(error){state.loading=false;setStatus('plan-status',error.message,'error');configureFieldsDisabled(false);}
}
function startPolling() {clearInterval(state.poll);clearInterval(state.timer);if(!state.running)return;state.poll=setInterval(pollRun,1200);state.timer=setInterval(updateElapsed,1000);}
async function pollRun() {
  if(!state.runId||state.polling)return;state.polling=true;const requestedId=state.runId;
  try{const run=await api(`/api/runs/${encodeURIComponent(requestedId)}`);if(requestedId!==state.runId)return;state.lastPollTime=Date.now();state.lastElapsed=Number(run.elapsed_s)||0;$('poll-state').textContent='Updates automatically';renderRun(run);}
  catch(error){$('poll-state').textContent='Connection interrupted — retrying';setStatus('plan-status',error.message,'error');}
  finally{state.polling=false;}
}
function updateElapsed() {
  if(!state.run)return;const elapsed=state.running?state.lastElapsed+Math.max(0,Date.now()-state.lastPollTime)/1000:state.run.elapsed_s||0;const budget=Number(state.run.budget_s||state.plan?.plan?.budget_s||$('time-budget').value);
  $('elapsed-time').textContent=duration(elapsed);$('budget-progress').style.width=`${budget?Math.min(100,elapsed/budget*100):0}%`;$('budget-remaining').textContent=elapsed>=budget?'Finishing or saving the current result':`${duration(Math.max(0,budget-elapsed))} of search budget remaining`;
}
function candidateComplete(c) { return ['complete','completed','ok','success'].includes(String(c.status||'').toLowerCase())&&c.stage!=='screen'&&c.stage!=='screening'; }
function eventScoreText(event,defaultMetric) {
  const metric=event.metric||defaultMetric,label=metricNames[metric]||'Score';
  if(finite(event.fold_score)){
    const fold=finite(event.fold)?`Fold ${event.fold}${finite(event.folds)?` of ${event.folds}`:''}`:'Fold';
    return `${fold} · ${label}: ${formatScore(event.fold_score,metric)}`;
  }
  const score=first(event.validation_score,event.score);if(!finite(score))return '';
  const screening=['screen','screening'].includes(event.trial_stage||event.stage);
  const boundary=screening?'preliminary screen':event.status==='complete'?'selection CV':'trial observation';
  return `${label}: ${formatScore(score,metric)} · ${boundary}`;
}
function renderRun(run) {
  const wasRunning=state.running;state.run=run;state.runId=run.run_id||run.id||state.runId;state.running=run.status==='running'||run.status==='queued';
  if(run.interpretation)renderRunUnderstanding(run);
  $('current-activity').textContent=human(run.stage||'Preparing the search');$('activity-detail').textContent=run.message||'Setting up candidates and the agreed validation split.';
  const candidates=run.candidates||[];const attempted=new Set(candidates.map(x=>x.pipeline_id||x.name).filter(Boolean)).size;const completed=new Set(candidates.filter(candidateComplete).map(x=>x.pipeline_id||x.name)).size;
  $('attempted-count').textContent=number.format(attempted);$('completed-count').textContent=number.format(completed);
  const metric=run.interpretation?.metric||state.plan?.interpretation?.metric;const scores=candidates.filter(c=>candidateComplete(c)&&c.feasible!==false).map(c=>c.score).filter(finite).map(Number);const lower=['rmse','mae','log_loss'].includes(metric);const best=scores.length?(lower?Math.min(...scores):Math.max(...scores)):null;
  $('best-score').textContent=formatScore(best,metric);$('best-score-label').textContent=`Best eligible CV · ${metricNames[metric]||'score'}`;if(best!==null&&best!==state.lastBest){feedback($('best-score'),'value');state.lastBest=best;}renderSearchProgress(run,candidates,metric);
  $('training-state').className=`pill ${state.running?'active-pill':run.status==='complete'?'success':'warn'}`;$('training-state').replaceChildren(el('span','status-dot'),document.createTextNode(human(run.status||'running')));$('cancel-training').disabled=!state.running;
  const events=(run.events||[]).slice(-60);if(JSON.stringify(events)!==JSON.stringify(state.lastEvents)){const log=$('event-log');const atBottom=log.scrollTop+log.clientHeight>=log.scrollHeight-35;log.replaceChildren(...events.map(event=>{const row=el('li');const status=String(event.status||event.stage||'');row.append(el('span',`event-dot ${status}`));const content=el('div');content.append(el('strong','',event.message||human(event.stage||'Search update')));const detail=event.pipeline||event.pipeline_name||event.name||event.pipeline_id;if(detail)content.append(el('p','',detail));const scoreText=eventScoreText(event,metric);if(scoreText)content.append(el('p','',scoreText));row.append(content,el('time','',duration(event.elapsed_s||0)));return row;}));if(!events.length){const row=el('li');row.append(el('span','event-dot'),el('strong','','Waiting for the first training event'),el('time','','0:00'));log.append(row);}if(atBottom)log.scrollTop=log.scrollHeight;state.lastEvents=events;}
  updateElapsed();
  if(!state.running){clearInterval(state.poll);clearInterval(state.timer);configureFieldsDisabled(false);if(run.status==='complete'&&run.result){renderResult(run.result);if(wasRunning||state.step===3)setStep(4,state.route==='build');if(wasRunning){toast('Your fitted model is ready. Review its evidence and download it.');loadRuns();}}else if(['failed','cancelled','interrupted'].includes(run.status)){const message=run.error||run.message||`This run was ${run.status}.`; $('current-activity').textContent=run.status==='cancelled'?'Run stopped':run.status==='interrupted'?'Run interrupted':'The run could not finish';$('activity-detail').textContent=message;$('training-state').className='pill warn';$('training-close-note').textContent='Your inputs remain available. Review the plan before starting another run.';if(wasRunning){toast(message);loadRuns();}$$('[data-step="1"],[data-step="2"]').forEach(n=>n.disabled=false);}}
}
async function cancelTraining() {
  if(!state.runId||!state.running)return;$('cancel-training').disabled=true;$('cancel-training').textContent='Stopping…';
  try{const run=await postJSON(`/api/runs/${encodeURIComponent(state.runId)}/cancel`,{});renderRun(run);toast('The run was stopped. You can adjust the plan and try again.');}
  catch(error){toast(error.message);$('cancel-training').disabled=false;}
  finally{$('cancel-training').textContent='Stop this run';}
}
function metricCard(label,value,detail) {const div=el('div','winner-metric');div.append(el('span','',label),el('strong','',value));if(detail)div.append(el('small','',detail));return div;}
function renderResult(result) {
  state.displayedResult=result;const selected=result.selected||{};const metric=result.metric||state.run?.interpretation?.metric;const metricLabel=result.metric_label||metricNames[metric]||human(metric);
  const confirmed=result.score_kind==='confirmation_cv';
  $('result-heading').textContent=selected.name||human(selected.family)||'Your model is ready.';$('winner-description').textContent=[selected.representation?`${human(selected.representation)} representation`:null,state.run?.dataset_name].filter(Boolean).join(' · ');
  $('winner-metrics').replaceChildren(metricCard(`${confirmed?'Confirmation CV':'Selection CV'} · ${metricLabel}`,formatScore(result.score,metric),['rmse','mae','log_loss'].includes(metric)?'Lower is better':'Higher is better'),metricCard('Prediction time',finite(result.latency_ms_per_row)?`${precise.format(result.latency_ms_per_row)} ms`:'—','Per row · measured here'),metricCard('Fitted model size',formatBytes(result.model_size_bytes),'Saved estimator bytes'));
  $('winner-why').textContent=result.explanation||'This candidate was selected from completed validation results under your declared objective.';
  const root=`/api/runs/${encodeURIComponent(state.runId)}/download/`;downloadLink($('download-model'),result.downloads?.model||`${root}model`);downloadLink($('download-report'),result.downloads?.report||`${root}report`);$('download-readable-report').hidden=!result.downloads?.readable_report;if(result.downloads?.readable_report)downloadLink($('download-readable-report'),result.downloads.readable_report);
  const rows=result.leaderboard||[];$('result-candidate-count').textContent=`${rows.filter(candidateComplete).length} complete configurations`;$('score-column').textContent=confirmed?`Discovery CV · ${metricLabel}`:metricLabel;
  renderCandidateRows(result);renderSelectionSummary(result);
  const interp=state.run?.interpretation||{};const validation=result.validation||{};const settings=result.search?.settings||state.plan?.plan?.settings||{};
  const details=[['Outcome',interp.target],['Prediction type',human(interp.task)],['Objective',metricLabel],['Selection priorities',result.selection?.mode==='preferences'?'Your weighted preferences':'Best eligible validation score'],['Search depth',human(state.run?.search_depth||settings.search_depth||'')],['Validation',human(interp.split||validation.strategy)],['Group column',interp.group_column||'None'],['Time column',interp.time_column||'None'],['Training budget',`${number.format(state.run?.budget_s||settings.time_budget_s||0)} seconds`],['Training duration',duration(state.run?.elapsed_s)],['Representation',human(selected.representation)],['Model family',human(selected.family)],['Equation',result.equation]];
  $('training-details').replaceChildren(...details.filter(([,v])=>v!==undefined&&v!==null&&v!=='').map(([k,v])=>{const div=el('div');div.append(el('dt','',k),el('dd','',v));return div;}));
  renderAudit($('run-audit'),result.audit||{},result);
  $('reference-score').value='';const pct=['accuracy','balanced_accuracy','f1_macro','recall','precision','f2'].includes(metric);$('reference-score-label').textContent=`Reference ${metricLabel}${pct?' (%)':''} — optional`;$('reference-score-help').textContent=`${pct?'Enter a percentage from 0 to 100. ':''}The reference is used only to report the comparison; it never affects training or selection.`;$('reference-score').removeAttribute('min');$('reference-score').removeAttribute('max');if(pct){$('reference-score').min='0';$('reference-score').max='100';}else if(['rmse','mae','log_loss'].includes(metric))$('reference-score').min='0';else if(['roc_auc','average_precision'].includes(metric)){$('reference-score').min='0';$('reference-score').max='1';}$('evaluation-results').hidden=true;$('evaluation-file').value='';state.evaluationFile=null;$('evaluation-filename').textContent='No file chosen';$('evaluate-model').disabled=true;setStatus('evaluation-status','');
  $('score-boundary').textContent=confirmed?'Confirmation CV selected the model using training data. The candidate table shows discovery CV, which uses different folds. Neither is an independent test score.':result.confirmation?.status==='fallback'?'Confirmation was incomplete, so the original discovery CV selected the model. Use a separate labelled file for an independent check.':'Selection CV helped choose and tune this model. It is not an independent test score. Use a separate labelled file below to measure new-data performance.';
}

async function loadRuns() {
  try{const reply=await api('/api/runs');state.runs=reply.runs||[];$('run-count').textContent=state.runs.length;$('run-count').hidden=!state.runs.length;renderRuns();populateRunSelectors();return state.runs;}
  catch(error){if(state.route==='runs')$('runs-list').replaceChildren(emptyState('Experiments could not load.',error.message,{label:'Try again',fn:loadRuns}));return [];}
}
function renderRuns() {
  const node=$('runs-list');if(!state.runs.length){node.replaceChildren(emptyState('Your first experiment starts here.','Build a model from labelled examples. Completed runs and their evidence will appear in this workspace.',{label:'Build a model →',fn:()=>route('build',{focus:true})}));return;}
  node.replaceChildren(...state.runs.map(run=>{const row=el('article','run-row');const info=el('div');info.append(el('h3','',run.name||run.dataset_name||'Model experiment'),el('p','',`${dateLabel(run.created_at)}${run.goal?` · ${run.goal.slice(0,105)}${run.goal.length>105?'…':''}`:''}`));const summary=run.result||run;const score=el('div','run-score',formatScore(first(summary.score,run.score),summary.metric||run.metric));score.append(el('small','',summary.score_kind==='confirmation_cv'?'Confirmation CV':'Selection CV'));const status=el('span',`pill ${run.status==='complete'?'success':run.status==='running'?'neutral':'warn'}`,human(run.status));const button=el('button','button secondary compact',run.status==='running'?'View progress →':'Open →');button.addEventListener('click',()=>openRun(run.run_id||run.id));row.append(info,score,status,button);return row;}));
}
function populateRunSelectors() {
  const runs=state.runs.filter(r=>r.status==='complete');const choices=runs.map(r=>({value:r.run_id||r.id,label:`${r.name||r.dataset_name||'Experiment'} · ${dateLabel(r.created_at)}`}));
  for(const id of ['prediction-run','audit-run']){const old=$(id).value;setSelect($(id),choices,old,'Choose a completed experiment');}
  if(!runs.length){$('prediction-model-detail').textContent='Complete a training run first. Its fitted model will be available here.';$('audit-workspace').replaceChildren(emptyState('Evidence appears after training.','A completed experiment includes a search coverage audit, stopping reasons and recorded candidate failures.',{label:'Build a model →',fn:()=>route('build',{focus:true})}));}
  updatePredictButton();
}
async function openRun(id) {
  try{const run=await api(`/api/runs/${encodeURIComponent(id)}`);state.runId=id;state.run=run;state.running=run.status==='running';state.lastPollTime=Date.now();state.lastElapsed=run.elapsed_s||0;state.lastEvents=[];localStorage.setItem('cesr.activeRun',id);route('build',{focus:true});renderRun(run);setStep(run.status==='complete'?4:3);configureFieldsDisabled(state.running);if(state.running)startPolling();}
  catch(error){globalError(error.message);}
}
function newExperiment() {
  if(state.running||state.loading){toast('Finish or stop the current run before starting another experiment.');route('build');setStep(3);return;}
  state.run=null;state.runId=null;state.plan=null;state.datasetId=null;state.file=null;state.overrides={};state.inspectionError=null;state.revision++;clearTimeout(state.interpretTimer);localStorage.removeItem('cesr.activeRun');$('dataset-file').value='';$('goal').value='';$('goal-count').textContent='0 / 4,000';$('file-name').textContent='Drop your dataset here';$('file-meta').textContent='CSV, TSV, signal .ts / .npz, or image ZIP';$('file-label').textContent='Choose a file';$('dropzone').classList.remove('loaded');$('data-overview').hidden=true;setStatus('input-status','');renderUnderstanding(null);$('understand-target').textContent='Your outcome';$('understand-input').textContent='Your labelled examples';$('understand-metric').textContent='A measure that fits your goal';$('understand-validation').textContent='Examples the model hasn’t seen';$('understanding-status').className='understanding-status';$('understanding-status').replaceChildren(el('span','status-icon','○'),el('span','','Waiting for your dataset'));$('understanding-dot').classList.remove('ready');$('understanding-reason').replaceChildren(el('strong','','You stay in control.'),el('p','','Review the outcome, validation strategy and search depth before any training starts.'));configureFieldsDisabled(false);renderPriorityControls();$('retry-inspection').hidden=true;$('retry-plan').hidden=true;setStep(1);route('build',{focus:true});
}

function auditCounts(audit) {
  const c=audit.coverage||audit.search_coverage||audit;
  return {available:first(c.compatible,c.available_distinct,c.available_pipelines,c.available_count,c.compatible_count,c.compatible_pipelines,c.available),attempted:first(c.attempted_unique,c.attempted_distinct,c.attempted_pipelines,c.attempted_count,c.attempted),completed:first(c.full_cv_unique,c.completed_distinct,c.completed_pipelines,c.full_cv_pipelines,c.completed_count,c.full_cv_count,c.completed),failed:first(c.failed_configurations,c.failure_count,c.failed_count,c.failed),screened:first(c.screened_distinct,c.screened_pipelines,c.screened_count,c.screened)};
}
function renderAudit(node,audit,result) {
  node.replaceChildren();if(!audit||!Object.keys(audit).length){node.append(el('p','small muted','A detailed search audit is not available in this run. Use the report to inspect completed candidates and settings.'));return;}
  const counts=auditCounts(audit);const grid=el('div','audit-card-grid');for(const [key,label]of[['available','Available pipelines'],['attempted','Pipelines attempted'],['completed','Full evaluations complete']]){const c=el('div','audit-card');c.append(el('strong','',finite(counts[key])?number.format(counts[key]):'—'),el('span','',label));grid.append(c);}node.append(grid);
  if(finite(counts.available)&&counts.available>0&&finite(counts.completed)){const bar=el('div','coverage-bar');const done=Math.min(Number(counts.available),Number(counts.completed));const attempted=Math.max(done,Math.min(Number(counts.available),Number(counts.attempted)||0));const part=el('span','complete');part.style.width=`${done/counts.available*100}%`;bar.append(part);const other=el('span','screened');other.style.width=`${(attempted-done)/counts.available*100}%`;bar.append(other);node.append(bar);const legend=el('div','coverage-legend');for(const label of ['Fully evaluated','Attempted, not complete','Not attempted']){const item=el('span');item.append(el('i'),document.createTextNode(label));legend.append(item);}legend.lastChild.querySelector('i').style.background='#27394f';node.append(legend);}
  const stopping=audit.stopping||audit.budget||audit.search||{};const reason=first(audit.stopping_reason,audit.stop_reason,stopping.reason,stopping.stopping_reason);const unused=first(audit.unused_budget_s,stopping.unused_s,stopping.unused_budget_s,stopping.remaining_s);if(reason||finite(unused)){const text=el('p','audit-explanation');text.textContent=`${reason?`Search stopped: ${human(reason)}.`:''}${finite(unused)?` ${number.format(unused)} seconds of the allocated budget were unused.`:''}`;node.append(text);}
  const findings=audit.findings||audit.diagnostics||audit.recommendations||[];
  for(const finding of findings){const data=typeof finding==='string'?{title:'Search observation',message:finding}:finding;const item=el('article',`audit-finding ${(data.severity==='attention'?'warning':data.severity)||data.level||''}`),content=el('div');content.append(el('h4','',data.title||human(data.code)||'Search observation'),el('p','',data.message||data.detail||data.explanation||data.recommendation||''));if(data.action)content.append(el('p','finding-action',data.action));item.append(content);node.append(item);}
  const refs=audit.reference_coverage||audit.references;if(Array.isArray(refs)&&refs.length){node.append(el('h4','subheading','Reference method coverage'));const table=el('table','reference-table'),thead=el('thead'),hr=el('tr');['Method','Availability','Notes'].forEach(t=>hr.append(el('th','',t)));thead.append(hr);const tbody=el('tbody');refs.forEach(r=>{const tr=el('tr');tr.append(el('td','',r.name||r.method||r.reference||''),el('td','',human(r.status|| (r.available?'Available':'Unavailable'))),el('td','',r.explanation||r.reason||r.note||''));tbody.append(tr);});table.append(thead,tbody);node.append(el('div','table-scroll'));node.lastChild.append(table);}
  if(audit.warnings?.length){const notes=el('details','quiet-details');notes.append(el('summary','',`Training notes (${audit.warnings.length})`));const list=el('ul');audit.warnings.forEach(text=>list.append(el('li','',text)));notes.append(list);node.append(notes);}const regret=first(audit.selector_regret,audit.selection_regret,audit.selection?.test_selector_regret);if(finite(regret)){node.append(el('p','audit-explanation',`Retrospective selector regret: ${precise.format(regret)}. This audit comparison is not used to choose the delivered model.`));}else{node.append(el('p','result-uncertainty','Selection regret needs an independent audit of a frozen candidate portfolio. A completed search audit alone does not establish that the chosen model matches a published reference.'));}
  if(!findings.length&&!reason)node.append(el('p','small muted',audit.summary||'Inspect the completed candidates, search coverage and recorded limits together. Unfinished or unavailable methods have no measured performance in this run.'));
}
async function loadAuditRun() {
  const id=$('audit-run').value;if(!id)return;$('audit-workspace').replaceChildren(el('div','loading-block','Loading the search audit…'));
  try{const audit=await api(`/api/runs/${encodeURIComponent(id)}/audit`);if($('audit-run').value!==id)return;renderAudit($('audit-workspace'),audit);const link=el('a','text-link','Download complete audit ↓');downloadLink(link,`/api/runs/${encodeURIComponent(id)}/download/audit`);$('audit-workspace').append(link);}
  catch(error){$('audit-workspace').replaceChildren(el('p','warning-inline',error.message));}
}
function renderStudy(study) {
  const row=el('article','audit-study'),summary=study.summary||{};
  row.append(el('h3','',summary.name||study.name||'Reference study'));
  if(study.historical){const note=el('div','historical-study');note.append(el('strong','',`ARCHIVED · ${study.version?'v'+String(study.version).replace(/^v/,''):'EARLIER RELEASE'}`),el('span','',study.scope||'Historical development evaluation; these are not results for the current release.'));row.append(note);}
  else if(study.scope)row.append(el('p','study-scope',study.scope));
  if(typeof summary==='string'){row.append(el('p','small muted',summary));}
  else {
    row.append(el('p','study-scope','Development re-evaluation · one seed. These recorded studies use previously exposed public tasks; they do not establish consistent parity on new datasets.'));
    if(finite(summary.registered_runs)&&finite(summary.completed_outcomes))row.append(el('p','small muted',`${number.format(summary.completed_outcomes)} of ${number.format(summary.registered_runs)} registered outcomes recorded. Failed attempts remain in the declared denominators.`));
    const variants=summary.variants||[];
    if(variants.length){
      const holder=el('div','table-scroll'),table=el('table','reference-table study-variants');
      const caption=el('caption','visually-hidden','Measured outcomes by registered study variant. Scored models are completed evaluations; reference completion counts only requested reference recipes.');table.append(caption);
      const head=el('thead'),heading=el('tr');['Variant','Registered fits','Scored models','Reference targets','Reference completed','Training wall time'].forEach(t=>heading.append(el('th','',t)));head.append(heading);const body=el('tbody');
      const count=value=>finite(value)?number.format(value):'—';const ratio=(a,b)=>finite(a)&&finite(b)?`${count(a)} / ${count(b)}`:'—';
      const roles={blind_search:'Search',fixed_portfolio:'Fixed-portfolio diagnostic',reference_reproduction:'Requested reference architecture'};
      variants.forEach(variant=>{const tr=el('tr');tr.dataset.variant=variant.variant||'';const name=el('td');name.append(el('strong','study-variant-name',human(variant.variant||'Variant')),el('span','study-variant-role',roles[variant.role]||human(variant.role||'Registered variant')));tr.append(name,el('td','study-number',count(variant.registered_runs)),el('td','study-number',ratio(variant.successful_models,variant.registered_runs)),el('td','study-number',ratio(variant.reference_reached,variant.reference_denominator)),el('td','study-number',variant.role==='reference_reproduction'?ratio(variant.reference_completed_runs,variant.registered_runs):'Not a reference run'),el('td','study-number',finite(variant.summed_training_wall_s)?prettySeconds(variant.summed_training_wall_s):'—'));body.append(tr);});
      table.append(head,body);holder.append(table);row.append(holder);
      row.append(el('p','small muted','Scored models are completed frozen evaluations. Reference completion requires the requested architecture to finish; exporting a baseline does not count. Training wall time is summed across runs and may exceed elapsed study time when runs overlap.'));
    }else{
      const statement=summary.description||summary.summary||summary.evaluation_label;if(typeof statement==='string')row.append(el('p','small muted',statement));
      const measured=first(summary.reference_met_count,summary.targets_met,summary.parity_count),total=first(summary.task_count,summary.total_tasks,summary.total);if(finite(measured)&&finite(total))row.append(el('p','small',`${measured} of ${total} reference targets reached in this recorded study.`));
    }
    if(Array.isArray(summary.limitations)&&summary.limitations.length){const details=el('details','quiet-details study-limitations');details.append(el('summary','','How to interpret this study'));const list=el('ul');summary.limitations.forEach(text=>list.append(el('li','',text)));details.append(list);row.append(details);}
  }
  if(study.download_url){const link=el('a','text-link','Download study report ↓');downloadLink(link,study.download_url);row.append(link);}return row;
}
async function loadAudits() {
  try{const reply=await api('/api/audits');const node=$('public-audit-content');const studies=reply.studies||[];
    if(!studies.length){node.replaceChildren(el('p','muted','Reference studies can compare a declared portfolio, routing policies and compute budgets. All training outcomes must be frozen before evaluating the held-out labels.'),el('p','small muted','No completed reference-study report is available in this workspace yet. Run-level search diagnostics are available above.'));return;}
    node.replaceChildren(...studies.map(renderStudy));
  }catch(error){$('public-audit-content').replaceChildren(el('p','warning-inline',error.message));}
}

function updatePredictButton() {$('predict-button').disabled=Boolean(state.predicting)||!state.predictionFile||!$('prediction-run').value;}
function choosePredictionFile(file) {if(state.predicting){toast('Wait for this prediction request to finish before replacing its data.');return;}state.predictionFile=file;$('prediction-file-name').textContent=file?.name||'Choose your new examples';$('prediction-dropzone').classList.toggle('loaded',Boolean(file));$('prediction-results').hidden=true;setStatus('prediction-status','');updatePredictButton();}
async function loadPredictionModel() {
  const id=$('prediction-run').value;updatePredictButton();$('prediction-results').hidden=true;if(!id){$('prediction-model-detail').textContent='';return;}
  try{const run=await api(`/api/runs/${encodeURIComponent(id)}`);if($('prediction-run').value!==id)return;const features=run.result?.prediction_features||[];$('prediction-model-detail').textContent=`${run.result?.selected?.name||'Fitted model'}${features.length?` · Expected inputs: ${features.slice(0,12).join(', ')}${features.length>12?`, and ${features.length-12} more`:''}.`:''}`;}catch(error){setStatus('prediction-status',error.message,'error');}
}
async function predict() {
  const id=$('prediction-run').value;if(!id||!state.predictionFile||state.predicting)return;state.predicting=true;$('prediction-run').disabled=true;$('prediction-file').disabled=true;$('predict-button').disabled=true;setStatus('prediction-status','Applying the fitted model…','loading');$('prediction-results').hidden=true;
  try{const form=new FormData();form.set('dataset',state.predictionFile);const reply=await api(`/api/runs/${encodeURIComponent(id)}/predict`,{method:'POST',body:form});fillTable($('prediction-table'),reply.columns||[],reply.rows||[]);$('prediction-output-heading').textContent=`${number.format(reply.total_rows||reply.rows?.length||0)} predictions, ready to use.`;$('prediction-preview-note').textContent=`Showing ${number.format(reply.rows?.length||0)} of ${number.format(reply.total_rows||0)} rows. The download contains all predictions.`;downloadLink($('download-predictions'),reply.download_url);$('prediction-results').hidden=false;setStatus('prediction-status',(reply.warnings||[]).join(' ')||'Predictions complete. The model was not retrained.');}
  catch(error){setStatus('prediction-status',error.message,'error');}
  finally{state.predicting=false;$('prediction-run').disabled=false;$('prediction-file').disabled=false;updatePredictButton();}
}
async function evaluate() {
  if(!state.runId||!state.evaluationFile||state.evaluating)return;if(!$('reference-score').checkValidity()){setStatus('evaluation-status','Enter a reference score in the range shown for this measure.','error');$('reference-score').focus();return;}const requestedRun=state.runId;state.evaluating=true;$('evaluation-file').disabled=true;$('evaluate-model').disabled=true;setStatus('evaluation-status','Scoring the frozen model on these labelled examples…','loading');$('evaluation-results').hidden=true;
  try{const form=new FormData();form.set('dataset',state.evaluationFile);if($('reference-score').value!==''){const metric=state.run?.result?.metric;const value=Number($('reference-score').value);form.set('reference_score',['accuracy','balanced_accuracy','f1_macro','recall','precision','f2'].includes(metric)?String(value/100):String(value));}const reply=await api(`/api/runs/${encodeURIComponent(requestedRun)}/evaluate`,{method:'POST',body:form});if(state.runId!==requestedRun)return;const node=$('evaluation-results');node.replaceChildren(el('h4','subheading','Frozen model evaluation'));const metrics=reply.metrics||{};const keys=[...new Set([reply.metric,...Object.keys(metrics)])].filter(k=>k&&finite(metrics[k]??(k===reply.metric?reply.score:null))).slice(0,6);const grid=el('div','evaluation-grid');keys.forEach(k=>{const div=el('div');div.append(el('strong','',formatScore(metrics[k]??reply.score,k)),el('span','',metricNames[k]||human(k)));grid.append(div);});node.append(grid);const analysis=reply.error_analysis||{};const desc=analysis.summary||analysis.description;if(typeof desc==='string')node.append(el('p','small muted',desc));if(finite(analysis.n_samples)||finite(analysis.n_rows))node.append(el('p','small muted',`${number.format(analysis.n_samples??analysis.n_rows)} labelled examples evaluated.`));
    renderErrorDetails(node,analysis);const perClass=analysis.per_class||analysis.per_class_metrics;if(Array.isArray(perClass)&&perClass.length){node.append(el('h4','subheading','Recall by class'));const bars=el('div','chart-bars');perClass.slice(0,12).forEach(c=>{if(!finite(c.recall))return;const row=el('div','chart-bar-row');row.append(el('span','',c.label??c.class??c.name??''));const track=el('div','track'),fill=el('div','fill');fill.style.width=`${Math.min(100,Math.max(0,c.recall*100))}%`;track.append(fill);row.append(track,el('span','value',formatScore(c.recall,'recall')));bars.append(row);});node.append(bars);}
    if(reply.reference_met!==null&&reply.reference_met!==undefined)node.append(el('p','audit-explanation',reply.reference_met?'This frozen model reached the supplied reference score on this file.':'This frozen model did not reach the supplied reference score on this file.'));
    if(reply.download_url){const a=el('a','text-link','Download evaluation details ↓');downloadLink(a,reply.download_url);node.append(a);}node.hidden=false;setStatus('evaluation-status',(reply.warnings||[]).join(' ')||'Evaluation complete. The selected model is unchanged.',(reply.training_input_overlap||0)>0?'warning':'');}
  catch(error){setStatus('evaluation-status',error.message,'error');}
  finally{state.evaluating=false;$('evaluation-file').disabled=false;$('evaluate-model').disabled=!state.evaluationFile;}
}


function renderErrorDetails(node,analysis) {
  if(finite(analysis.errors))node.append(el('p','small muted',`${number.format(analysis.errors)} incorrect predictions out of ${number.format(analysis.n_rows)} labelled examples.`));
  if(finite(analysis.worst_decile_squared_error_share)){
    const block=el('div','error-tail');const share=Number(analysis.worst_decile_squared_error_share);block.append(el('strong','',`${number.format(share*100)}%`),el('span','','of total squared error comes from the worst 10% of examples.'));
    const bar=el('div','error-tail-track'),fill=el('span');fill.style.width=`${Math.max(0,Math.min(100,share*100))}%`;bar.append(fill);block.append(bar);node.append(block);
    const details=el('dl','detail-list');for(const [key,label]of[['bias','Average signed error'],['median_absolute_error','Median absolute error'],['p90_absolute_error','90th percentile absolute error']]){if(finite(analysis[key])){const div=el('div');div.append(el('dt','',label),el('dd','',precise.format(analysis[key])));details.append(div);}}node.append(details);
  }
  const largest=analysis.largest_errors||analysis.largest_confusions||[];
  if(largest.length){const details=el('details','quiet-details');details.append(el('summary','','Inspect the largest errors'));const holder=el('div','table-scroll'),table=el('table','data-table');const regression=Boolean(analysis.largest_errors);const cols=regression?['Row index','Actual','Predicted','Absolute error']:['Actual class','Predicted class','Count'];const rows=largest.map(item=>regression?[item.row,precise.format(item.actual),precise.format(item.predicted),precise.format(item.absolute_error)]:[item.actual,item.predicted,item.count]);fillTable(table,cols,rows);holder.append(table);details.append(holder);if(regression)details.append(el('p','small muted','Row indices start at zero in the uploaded data, excluding the header. These examples localize errors; they do not establish a failure mechanism.'));node.append(details);}
}

function wireDropzone(node,onFile) {
  for(const event of ['dragenter','dragover'])node.addEventListener(event,e=>{if(state.running&&node.id==='dropzone')return;e.preventDefault();e.dataTransfer.dropEffect='copy';node.classList.add('dragover');});
  for(const event of ['dragleave','drop'])node.addEventListener(event,e=>{e.preventDefault();node.classList.remove('dragover');});
  node.addEventListener('drop',e=>{const files=e.dataTransfer.files;if(files.length>1){toast('Choose one dataset file at a time.');return;}if(files[0])onFile(files[0]);});
}
// v0.16: user priorities are serialized into the reviewed backend plan.
function priorityWeights() {return {accuracy:Number($('priority-accuracy').value),latency:Number($('priority-latency').value),size:Number($('priority-size').value)};}
function prioritiesValid() {const weights=priorityWeights();return Object.values(weights).every(v=>Number.isFinite(v)&&v>=0)&&Object.values(weights).reduce((a,b)=>a+b,0)>0;}
function guardrailDescription(metric,amount) {
  const value=Number(amount),display=new Intl.NumberFormat(undefined,{maximumFractionDigits:2});
  if(['rmse','mae','log_loss'].includes(metric))return {value:`${display.format(value)}% relative error`,text:`Allow at most ${display.format(value)}% more validation ${metricNames[metric]||'error'} than the best eligible completed candidate. If the best error is zero, no increase is allowed.`};
  if(metric==='r2')return {value:`${display.format(value/100)} R²`,text:`Allow at most a ${display.format(value/100)} drop in validation R² from the best eligible completed candidate.`};
  return {value:`${display.format(value)} percentage points`,text:`Allow at most ${display.format(value)} percentage points below the best eligible validation ${metricNames[metric]||'quality score'}. This is a validation-score guardrail, not a guarantee on new data.`};
}
function renderPriorityControls() {
  const weights=priorityWeights(),total=Object.values(weights).reduce((a,b)=>a+b,0),valid=prioritiesValid();
  const normalized=Object.fromEntries(Object.entries(weights).map(([k,v])=>[k,valid?v/total*100:0]));
  const mode=state.priorityMode==='accuracy'?'accuracy':'preferences';
  const label=mode==='accuracy'?'Accuracy first':state.priorityPreset?priorityPresets[state.priorityPreset]?.label||'Your mix':'Your mix';
  for(const key of ['accuracy','latency','size']){const input=$(`priority-${key}`);input.style.setProperty('--fill',`${Number(input.value)}%`);$(`priority-${key}-value`).textContent=valid?`${new Intl.NumberFormat(undefined,{maximumFractionDigits:1}).format(normalized[key])}%`:'—';input.setAttribute('aria-valuetext',`${input.value} relative weight${valid?`, ${new Intl.NumberFormat(undefined,{maximumFractionDigits:1}).format(normalized[key])} percent of the normalized mix`:''}`);}
  for(const container of [$('priority-mix'),$('priority-preview-mix')]){['accuracy','latency','size'].forEach((key,i)=>{container.children[i].style.width=`${normalized[key]}%`;});}
  $$('[data-priority-preset]').forEach(button=>{const active=button.dataset.priorityPreset===state.priorityPreset;button.classList.toggle('active',active);button.setAttribute('aria-pressed',String(active));});
  $('priority-mode-label').textContent=label;$('priority-preview-label').textContent=label;
  $('guardrail-control').hidden=mode==='accuracy';$('priority-panel').classList.toggle('zero-weights',!valid);
  const summary=!valid?'Choose at least one positive priority. Raise a slider or select a preset.':mode==='accuracy'?'The best eligible validation score wins. Simpler models break exact ties; resource limits still apply.':`Your normalized mix compares eligible completed candidates within the quality guardrail. ${Math.round(normalized.accuracy)}% quality · ${Math.round(normalized.latency)}% speed · ${Math.round(normalized.size)}% compactness.`;
  $('priority-explanation').textContent=summary;$('priority-preview-detail').textContent=mode==='accuracy'&&valid?'Best eligible validation score, with resource limits respected.':summary;
  const guard=guardrailDescription(state.plan?.interpretation?.metric||$('metric').value,Number($('accuracy-guardrail').value));
  $('accuracy-guardrail-value').textContent=guard.value;$('accuracy-guardrail-help').textContent=guard.text;
  $('accuracy-guardrail').style.setProperty('--fill',`${Number($('accuracy-guardrail').value)*10}%`);$('accuracy-guardrail').setAttribute('aria-valuetext',guard.value);
  renderExperimentalControls();
  if(!valid){$('start-training').disabled=true;$('review-plan').disabled=true;}
}
function changePriorities({preset=null}={}) {
  if(state.running||state.loading)return;
  clearTimeout(state.interpretTimer);state.revision++;
  if(preset){const choice=priorityPresets[preset];state.priorityMode=choice.mode;state.priorityPreset=preset;['accuracy','latency','size'].forEach((key,i)=>{$(`priority-${key}`).value=choice.weights[i];});feedback($('priority-panel'),'shine');}
  else{state.priorityMode='preferences';state.priorityPreset=null;}
  renderPriorityControls();
  if(!prioritiesValid()){state.interpreting=false;setStatus('plan-status','Choose at least one positive priority, or select a preset.','error');renderUnderstanding(state.plan);return;}
  if(state.datasetId){state.interpreting=true;$('start-training').disabled=true;$('review-plan').disabled=true;renderUnderstanding(state.plan);state.interpretTimer=setTimeout(()=>reinterpret({notify:true}),350);}
}
function renderDepth() {
  const preset=document.querySelector('input[name="budget"]:checked')?.value||'thorough';
  const depth=presets[preset]?.search_depth||'standard';
  const caps={quick:[16,4,3],standard:[32,8,5],deep:[64,12,8]}[depth];$('depth-explanation').textContent=$('search-policy').value==='adaptive_multifidelity'?`Experimental multi-fidelity search uses up to ${caps[0]} shortlisted pipelines and two protected starting candidates, then screens and promotes recipes. Budget and trial limits may prevent planned stages from finishing.`:`${depthDescriptions[depth]} Up to ${caps[0]} shortlisted pipelines, ${caps[1]} protected starting candidates, and ${caps[2]} tuning finalists. These are search opportunities, not guaranteed completions; installed methods and budget limit what can finish.`;
}
function renderExperimentalControls(disabled=state.running) {
  const mode=$('confirmation-mode').value,policy=$('search-policy').value;
  const experienceOff=$('experience-mode').value==='off';for(const id of ['resume-mode','meta-routing','retain-checkpoints'])$(id).disabled=disabled||experienceOff;
  $('confirmation-repeats').disabled=disabled||mode!=='common_cv';
  $('confirmation-ensemble').disabled=disabled||mode!=='common_cv';
  $('search-ensemble').disabled=disabled||mode==='common_cv';
  if(mode!=='common_cv'){$('experimental-search-note').textContent=policy==='adaptive_multifidelity'?'Experimental screening is enabled; finalist confirmation is off.':'Standard search and selection are active.';return;}
  const ensemble=$('confirmation-ensemble').value==='on',experience=$('experience-mode').value;const needs=[];if(policy!=='adaptive_multifidelity')needs.push('choose experimental multi-fidelity');if(ensemble&&experience!=='off')needs.push('set local experience to Off for ensemble comparison');else if(experience!=='off'&&$('retain-checkpoints').checked&&$('resume-mode').value!=='warm_start')needs.push('choose Warm start or turn off checkpoints');if(ensemble&&state.priorityMode!=='accuracy')needs.push('choose Accuracy first for ensemble comparison');if($('public-catalogue-id').value)needs.push('turn off contribution for this run');
  const prior=($('meta-routing').value==='neighbors'?' Compatible unrelated local experience may guide discovery.':'')+(experience!=='off'&&$('resume-mode').value==='warm_start'?' Prior recipes are re-evaluated; confirmation falls back if required finalists do not fit.':'')+(experience!=='off'&&$('resume-mode').value==='warm_start'&&$('retain-checkpoints').checked?' A compatible existing checkpoint may be reused; no new checkpoint is saved.':'');
  $('experimental-search-note').textContent=needs.length?`To use confirmation, ${needs.join(', ')}. Existing local history is kept.`:ensemble?'Ensemble comparison uses nested training folds and extra fits. Confirmation falls back to discovery CV if incomplete; local experience is off.':experience==='read_write'?`Confirmation uses training data and falls back to discovery CV if incomplete.${prior} Only discovery-CV observations are saved locally; confirmation scores and the selected incumbent are not saved as experience.`:experience==='read'?`Confirmation uses training data and falls back to discovery CV if incomplete.${prior} Local experience is read only; this run writes no experience.`:'Confirmation reserves budget, uses training data, and falls back to discovery CV if incomplete. This mode does not use ensembles or local experience.';
}
function feedback(node,kind='shine') {
  if(!node||document.body.classList.contains('reduce-motion')||window.matchMedia?.('(prefers-reduced-motion: reduce)').matches)return;
  const name=`feedback-${kind}`;node.classList.remove(name);void node.offsetWidth;node.classList.add(name);node.addEventListener('animationend',()=>node.classList.remove(name),{once:true});
}
function svgElement(tag,attrs={},text) {const node=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [key,value]of Object.entries(attrs))node.setAttribute(key,String(value));if(text!==undefined)node.textContent=text;return node;}
function renderSearchProgress(run,candidates,metric) {
  const phases={baseline:'cover',anchor:'cover',portfolio:'cover',screen:'cover',challenge:'refine',expand:'refine',expansion:'refine',tune:'refine',optimization:'refine',confirmation:'combine',ensemble:'combine',export:'combine',save:'combine',complete:'combine'};
  const seen=new Set((run.events||[]).map(event=>phases[event.trial_stage||event.stage]).filter(Boolean));const current=phases[run.stage];
  $$('#search-stage-rail [data-phase]').forEach(node=>{node.classList.toggle('observed',seen.has(node.dataset.phase));node.classList.toggle('active',node.dataset.phase===current&&state.running);if(node.dataset.phase===current&&state.running)node.setAttribute('aria-current','step');else node.removeAttribute('aria-current');});
  const preferred=[...(run.events||[])].reverse().find(event=>event.selection_mode==='preferences'&&event.preferred_pipeline&&finite(event.preferred_validation_score));$('priority-leader').hidden=!preferred;if(preferred){$('priority-leader-name').textContent=preferred.preferred_pipeline;$('priority-leader-score').textContent=`${metricNames[metric]||'Score'} ${formatScore(preferred.preferred_validation_score,metric)} · provisional choice under your priorities`; }
  const completed=candidates.filter(c=>candidateComplete(c)&&c.feasible!==false&&finite(c.score));
  const signature=JSON.stringify(completed.map(c=>[c.trial,c.pipeline_id,c.score]));if(signature===state.scoreSignature)return;state.scoreSignature=signature;
  const holder=$('live-score-chart');holder.replaceChildren();
  if(!completed.length){holder.append(el('p','small muted','Measured scores will appear as candidates complete full validation.'));$('live-chart-label').textContent='Waiting for completed comparisons';return;}
  const lower=['rmse','mae','log_loss'].includes(metric);let best=Number(completed[0].score);const values=completed.map(c=>{best=lower?Math.min(best,Number(c.score)):Math.max(best,Number(c.score));return best;});
  $('live-chart-label').textContent=`${completed.length} completed · best eligible CV`;
  const width=600,height=135,left=62,right=16,top=13,bottom=24,min=Math.min(...values),max=Math.max(...values),span=max-min||Math.max(Math.abs(max)*.05,.01);
  const low=min===max?min-span/2:min,high=min===max?max+span/2:max;
  const x=i=>left+(width-left-right)*(values.length===1?.5:i/(values.length-1));const y=value=>top+(height-top-bottom)*(lower?(value-low)/(high-low):(high-value)/(high-low));
  const svg=svgElement('svg',{viewBox:`0 0 ${width} ${height}`,role:'img','aria-label':`Best eligible ${metricNames[metric]||'validation score'} after each of ${completed.length} completed comparisons. This is selection validation, not an independent test.`});
  [0,.5,1].forEach(f=>{const yy=top+(height-top-bottom)*f;svg.append(svgElement('line',{x1:left,y1:yy,x2:width-right,y2:yy,class:'chart-grid'}));});
  const edge=values.length===1?best:lower?low:high;svg.append(svgElement('text',{x:left-8,y:top+5,'text-anchor':'end',class:'chart-axis-label'},formatScore(edge,metric)));
  if(min!==max)svg.append(svgElement('text',{x:left-8,y:height-bottom+4,'text-anchor':'end',class:'chart-axis-label'},formatScore(lower?high:low,metric)));
  svg.append(svgElement('polyline',{points:values.map((v,i)=>`${x(i)},${y(v)}`).join(' '),class:'chart-line'}));
  const dot=svgElement('circle',{cx:x(values.length-1),cy:y(values.at(-1)),r:4,class:'chart-point'});dot.append(svgElement('title',{},`${completed.length} comparisons · ${metricNames[metric]} ${formatScore(values.at(-1),metric)}`));svg.append(dot);
  svg.append(svgElement('text',{x:left,y:height-3,class:'chart-axis-label'},'Completed comparisons'),svgElement('text',{x:width-right,y:height-3,'text-anchor':'end',class:'chart-axis-label'},String(completed.length)));holder.append(svg);
  holder.append(el('div','chart-caption','Best validation score so far. Final selection also applies your declared priorities and constraints.'));
}
function candidateResources(candidate) {return {latency:first(candidate.latency_ms_per_row,candidate.latency_ms),size:first(candidate.model_bytes,candidate.model_size_bytes)};}
function renderCandidateRows(result) {
  const metric=result.metric||state.run?.interpretation?.metric,lower=['rmse','mae','log_loss'].includes(metric),mode=result.selection?.mode||'accuracy';
  const rows=result.leaderboard||[],hasPareto=rows.some(c=>typeof c.pareto_optimal==='boolean');$('pareto-only').disabled=!hasPareto;if(!hasPareto)$('pareto-only').checked=false;
  const visible=$('pareto-only').checked?rows.filter(c=>c.pareto_optimal===true):rows;
  const sorted=[...visible].sort((a,b)=>{
    const selected=Number(Boolean(b.selected))-Number(Boolean(a.selected));if(selected)return selected;
    const eligible=Number(candidateComplete(b)&&b.feasible!==false)-Number(candidateComplete(a)&&a.feasible!==false);if(eligible)return eligible;
    if(mode==='preferences'){const ar=finite(a.preference_rank)?Number(a.preference_rank):Infinity,br=finite(b.preference_rank)?Number(b.preference_rank):Infinity;if(ar!==br)return ar-br;}
    const av=finite(a.score)?Number(a.score):(lower?Infinity:-Infinity),bv=finite(b.score)?Number(b.score):(lower?Infinity:-Infinity);return(lower?1:-1)*(av-bv);
  });
  const values=rows.filter(c=>candidateComplete(c)&&c.feasible!==false).map(c=>Number(c.score)).filter(Number.isFinite);const min=values.length?Math.min(...values):0,max=values.length?Math.max(...values):1;
  $('candidate-table').replaceChildren(...sorted.slice(0,100).map(c=>{
    const tr=el('tr',c.selected?'selected':'');const name=el('td');name.append(el('span','candidate-name',c.name||human(c.family)||c.pipeline_id||'Candidate'));
    const sub=el('span','candidate-sub',`${c.selected?'SELECTED · ':''}${human(c.representation||'')}${c.stage==='screen'?' · screening only':''}${c.resource_measurement==='delivered_refit'?' · delivered model measurements':''}`);
    if(c.pareto_optimal===true){const tag=el('span','pareto-label','PARETO');tag.title='No other measured resource-feasible candidate is as good or better on all three objectives and better on at least one.';sub.append(tag);}name.append(sub);
    const score=el('td');score.append(el('span','candidate-score',formatScore(c.score,metric)));if(result.score_kind==='confirmation_cv'&&finite(c.confirmation_score))score.append(el('div','small muted',`Confirmation CV: ${formatScore(c.confirmation_score,metric)}`));if(candidateComplete(c)&&finite(c.score)&&max>min){const track=el('div','score-bar'),fill=el('span');fill.style.width=`${Math.max(0,Math.min(100,15+85*(lower?(max-c.score)/(max-min):(c.score-min)/(max-min))))}%`;track.append(fill);score.append(track);}
    const status=el('td'),guardExcluded=mode==='preferences'&&c.within_accuracy_guardrail===false,isScreen=c.stage==='screen';status.append(el('span',`pill ${isScreen?(c.status==='complete'?'neutral':'warn'):c.feasible===false||guardExcluded?'warn':candidateComplete(c)?'success':'warn'}`,isScreen?(c.status==='complete'?'Screen':`Screen · ${human(c.status||'unfinished')}`):c.feasible===false?'Limit exceeded':guardExcluded?'Quality guardrail':candidateComplete(c)?'Full CV':human(c.status||'Unfinished')));
    const resource=candidateResources(c);tr.append(name,score,el('td','resource-value',finite(resource.latency)?`${precise.format(resource.latency)} ms`:'—'),el('td','resource-value',formatBytes(resource.size)),status,el('td','small muted',prettySeconds(c.elapsed_s)));return tr;
  }));
  if(!sorted.length){const tr=el('tr'),td=el('td','small muted',rows.length?'No measured candidates match this filter.':'Candidate details are available in the downloadable report.');td.colSpan=6;tr.append(td);$('candidate-table').append(tr);}
  renderTradeoffChart(result,visible);
}
function renderSelectionSummary(result) {
  const selection=result.selection,node=$('selection-summary');node.replaceChildren();node.hidden=!selection;if(!selection)return;
  const strict=selection.mode!=='preferences';node.append(el('strong','',strict?'Accuracy first. ':'Your priorities were applied. '));
  const w=selection.weights_normalized||{};if(!strict)node.append(document.createTextNode(`${Math.round((w.accuracy||0)*100)}% predictive quality · ${Math.round((w.latency||0)*100)}% prediction speed · ${Math.round((w.size||0)*100)}% compactness. `));
  const guard=selection.guardrail||{};
  if(!strict&&finite(guard.best_cv_score)&&finite(guard.score_limit))node.append(document.createTextNode(`Best ${result.score_kind==='confirmation_cv'?'confirmation':'eligible'} CV: ${formatScore(guard.best_cv_score,result.metric)}. Quality boundary: ${formatScore(guard.score_limit,result.metric)}. `));
  if(typeof selection.selected_within_guardrail==='boolean'&&!strict)node.append(document.createTextNode(selection.selected_within_guardrail?'The selected model is inside that boundary. ':'No eligible choice met the requested quality boundary. '));
  if(selection.rule)node.append(el('div','small muted',selection.rule));
  if(result.confirmation?.status==='complete')node.append(el('div','small muted',`Common-fold confirmation completed ${result.confirmation.effective_repeats} repeat(s). Candidate table scores use discovery CV, with confirmation CV shown for finalists.`));
  else if(result.confirmation?.status==='fallback')node.append(el('div','small muted','Confirmation did not complete. The original discovery CV was used for selection.'));
  if(result.confirmation?.ensemble_candidate_status==='unavailable')node.append(el('div','small muted','A suitable ensemble was not available for the requested comparison.'));
}
function renderTradeoffChart(result,rows) {
  if(result.score_kind==='confirmation_cv'){const holder=$('tradeoff-chart');holder.hidden=true;holder.replaceChildren();return;}
  const points=rows.filter(c=>candidateComplete(c)&&c.feasible!==false&&finite(c.score)&&finite(candidateResources(c).latency)&&finite(candidateResources(c).size));
  const holder=$('tradeoff-chart');holder.hidden=points.length<2;holder.replaceChildren();if(points.length<2)return;
  const metric=result.metric,lower=['rmse','mae','log_loss'].includes(metric),width=600,height=205,left=70,right=21,top=20,bottom=40;
  const latencies=points.map(c=>Number(candidateResources(c).latency)),scores=points.map(c=>Number(c.score)),sizes=points.map(c=>Number(candidateResources(c).size));
  const maxX=Math.max(...latencies)||1,minY=Math.min(...scores),maxY=Math.max(...scores),spanY=maxY-minY||Math.max(Math.abs(maxY)*.05,.01),low=minY===maxY?minY-spanY/2:minY,high=minY===maxY?maxY+spanY/2:maxY,maxSize=Math.max(...sizes)||1;
  const x=v=>left+(width-left-right)*v/maxX,y=v=>top+(height-top-bottom)*(lower?(v-low)/(high-low):(high-v)/(high-low));
  holder.append(el('h4','','Quality × prediction speed'));
  const svg=svgElement('svg',{viewBox:`0 0 ${width} ${height}`,role:'img','aria-label':`Tradeoffs for ${points.length} fully validated, resource-feasible candidates. Better validation performance is higher; faster predictions are to the left; larger bubbles indicate larger saved models. Exact values are in the table.`});
  [0,.5,1].forEach(f=>{const yy=top+(height-top-bottom)*f;svg.append(svgElement('line',{x1:left,y1:yy,x2:width-right,y2:yy,class:'chart-grid'}));const xx=left+(width-left-right)*f;svg.append(svgElement('line',{x1:xx,y1:top,x2:xx,y2:height-bottom,class:'chart-grid'}));svg.append(svgElement('text',{x:xx,y:height-bottom+17,'text-anchor':'middle',class:'chart-axis-label'},precise.format(maxX*f)));});
  svg.append(svgElement('text',{x:left-8,y:top+4,'text-anchor':'end',class:'chart-axis-label'},formatScore(lower?low:high,metric)),svgElement('text',{x:left-8,y:height-bottom+4,'text-anchor':'end',class:'chart-axis-label'},formatScore(lower?high:low,metric)),svgElement('text',{x:left+(width-left-right)/2,y:height-4,'text-anchor':'middle',class:'chart-axis-label'},'Prediction time (ms / row) →'));
  [...points].sort((a,b)=>Number(Boolean(a.selected))-Number(Boolean(b.selected))).forEach(c=>{const resource=candidateResources(c);const dot=svgElement('circle',{cx:x(Number(resource.latency)),cy:y(Number(c.score)),r:4+6*Math.sqrt(Math.max(0,Number(resource.size))/maxSize),class:`scatter-point${c.pareto_optimal?' pareto':''}${c.selected?' selected':''}`});dot.append(svgElement('title',{},`${c.name||c.pipeline_id}${c.selected?' · selected':''} | ${metricNames[metric]}: ${formatScore(c.score,metric)} | ${precise.format(resource.latency)} ms per row | ${formatBytes(resource.size)}`));svg.append(dot);});holder.append(svg);
  const legend=el('div','tradeoff-legend');for(const label of ['Completed','Pareto choice','Selected']){const item=el('span');item.append(el('i'),document.createTextNode(label));legend.append(item);}holder.append(legend,el('p','chart-caption','Better validation performance is higher. Larger bubbles mean larger saved models. Pareto choices and quality-guardrail eligibility are distinct; inspect the table for exclusions.'));
}
function openCommand() {
  const dialog=$('command-dialog');$('command-filter').value='';renderCommands('');if(typeof dialog.showModal==='function')dialog.showModal();else dialog.setAttribute('open','');$('command-filter').focus();
}
function closeCommand() {const dialog=$('command-dialog');if(typeof dialog.close==='function')dialog.close();else dialog.removeAttribute('open');$('open-command').focus();}
function renderCommands(query) {
  const filtered=Object.entries(routes).filter(([key,label])=>`${key} ${label}`.toLowerCase().includes(String(query).toLowerCase()));
  $('command-list').replaceChildren(...filtered.map(([key,label])=>{const button=el('button','',label);button.type='button';button.append(el('span','','↗'));button.addEventListener('click',()=>{closeCommand();route(key,{focus:true});});return button;}));if(!filtered.length)$('command-list').append(el('p','small muted','No matching workspace section.'));
}
function wireExperience() {
  let reduced=false;try{reduced=localStorage.getItem('cesr.reduceMotion')==='true';}catch{}
  document.body.classList.toggle('reduce-motion',reduced);$('motion-toggle').setAttribute('aria-pressed',String(reduced));
  $('motion-toggle').addEventListener('click',()=>{const next=!document.body.classList.contains('reduce-motion');document.body.classList.toggle('reduce-motion',next);$('motion-toggle').setAttribute('aria-pressed',String(next));$('motion-toggle').title=next?'Motion reduced; click to restore':'Reduce motion';try{localStorage.setItem('cesr.reduceMotion',String(next));}catch{}toast(next?'Motion reduced. Your system motion preference is also respected.':'Interface motion restored where your system preference allows it.');});
  $$('[data-priority-preset]').forEach(button=>button.addEventListener('click',()=>changePriorities({preset:button.dataset.priorityPreset})));
  for(const key of ['accuracy','latency','size'])$(`priority-${key}`).addEventListener('input',()=>changePriorities());
  $('accuracy-guardrail').addEventListener('input',()=>{renderPriorityControls();if(state.datasetId&&!state.running){clearTimeout(state.interpretTimer);state.revision++;state.interpreting=true;$('start-training').disabled=true;$('review-plan').disabled=true;state.interpretTimer=setTimeout(()=>reinterpret({notify:true}),350);}});
  $('edit-priorities').addEventListener('click',()=>{if(!state.datasetId||state.running)return;route('build');setStep(2);$('custom-settings').open=true;$('priority-panel').scrollIntoView({behavior:document.body.classList.contains('reduce-motion')?'auto':'smooth',block:'center'});$('priority-accuracy').focus({preventScroll:true});feedback($('priority-panel'),'shine');});
  $('pareto-only').addEventListener('change',()=>{if(state.displayedResult)renderCandidateRows(state.displayedResult);});
  $('retry-inspection').addEventListener('click',()=>{if(state.file)chooseFile(state.file);});$('retry-plan').addEventListener('click',()=>reinterpret({notify:true}));
  $('open-command').addEventListener('click',openCommand);$('close-command').addEventListener('click',closeCommand);$('command-filter').addEventListener('input',e=>renderCommands(e.target.value));
  $('command-dialog').addEventListener('click',event=>{if(event.target===$('command-dialog')){const rect=event.target.getBoundingClientRect();if(event.clientX<rect.left||event.clientX>rect.right||event.clientY<rect.top||event.clientY>rect.bottom)closeCommand();}});
  document.addEventListener('keydown',event=>{if((event.ctrlKey||event.metaKey)&&event.key.toLowerCase()==='k'){event.preventDefault();if($('command-dialog').open)closeCommand();else openCommand();}if(event.key==='Escape'&&$('command-dialog').hasAttribute('open')&&typeof $('command-dialog').close!=='function')closeCommand();});
}

function wireEvents() {
  $$('label.file-label').forEach(label=>{label.setAttribute('role','button');label.tabIndex=0;const input=document.getElementById(label.htmlFor);if(input)input.tabIndex=-1;label.addEventListener('keydown',event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();input?.click();}});});
  $$('[data-route]').forEach(node=>node.addEventListener('click',()=>route(node.dataset.route,{focus:true})));$('brand')?.addEventListener('click',()=>route('build'));
  window.addEventListener('hashchange',()=>route(location.hash.slice(1)||'build'));
  $$('[data-step]').forEach(node=>node.addEventListener('click',()=>setStep(Number(node.dataset.step),true)));
  $('dataset-file').addEventListener('change',e=>chooseFile(e.target.files[0]));wireDropzone($('dropzone'),chooseFile);$('goal').addEventListener('input',scheduleInterpret);
  $$('[data-sample]').forEach(node=>node.addEventListener('click',()=>useSample(node.dataset.sample)));
  $('review-plan').addEventListener('click',async()=>{if(state.datasetId){const plan=await reinterpret({notify:true});if(plan)setStep(2,true);}});
  for(const id of ['edit-input','back-data'])$(id).addEventListener('click',()=>setStep(1,true));
  const maps={target:'target',task:'task','input-kind':'input_kind',metric:'metric',split:'split','group-column':'group_column','time-column':'time_column','positive-label':'positive_label'};
  for(const [id,key]of Object.entries(maps))$(id).addEventListener('change',()=>{state.overrides[key]=$(id).value;if(key==='task')delete state.overrides.metric;reinterpret({notify:true});});
  $('task-settings').addEventListener('submit',e=>e.preventDefault());
  $$('input[name="budget"]').forEach(node=>node.addEventListener('change',()=>{$$('.budget-option').forEach(p=>p.classList.toggle('selected',p.querySelector('input').checked));const p=presets[node.value];$('time-budget').value=p.time_budget_s;$('trial-timeout').value=p.trial_timeout_s;$('max-trials').value=p.max_trials;renderDepth();feedback(node.closest('.budget-option'),'shine');reinterpret({notify:true});}));
  for(const id of ['time-budget','trial-timeout','max-trials','folds','memory','seed','gap','symbolic','max-latency','max-size','experience-mode','resume-mode','meta-routing','lineage-id','retain-checkpoints','use-global-policy','public-catalogue-id','private-authorization','unrestricted-data','search-policy','search-ensemble','confirmation-mode','confirmation-repeats','confirmation-ensemble'])$(id).addEventListener('change',()=>{renderExperimentalControls();renderDepth();reinterpret({notify:true});});
  $('collective-join').addEventListener('click',async()=>{try{await postJSON('/api/collective/join',{token:$('collective-token').value,scope:$('collective-consent-scope').value,authorized:$('collective-join-authorized').checked,unrestricted_confirmed:$('collective-join-unrestricted').checked});$('collective-status').textContent='Sharing enabled. Review each dataset before contributing.';if(state.datasetId)await reinterpret({notify:true});}catch(error){$('collective-status').textContent=error.message;}finally{$('collective-token').value='';}});
  $('collective-receive').addEventListener('click',async()=>{if(!window.confirm('Receive intelligence without sharing? Unsent contributions will be removed.'))return;try{await postJSON('/api/collective/receive-only',{confirm:true});$('collective-status').textContent='Receive-only mode enabled; unsent contributions removed.';if(state.datasetId)await reinterpret({notify:true});}catch(error){$('collective-status').textContent=error.message;}});
  $('collective-update').addEventListener('click',async()=>{try{const r=await postJSON('/api/collective/update',{});$('collective-status').textContent=`Intelligence update: ${r.status||'checked'}.`;if(state.datasetId)await reinterpret({notify:true});}catch(error){$('collective-status').textContent=error.message;}});
  $('collective-withdraw').addEventListener('click',async()=>{if(!window.confirm('Request deletion of all submitted contributions? Already downloaded intelligence and copies cannot be recalled.'))return;try{const r=await postJSON('/api/collective/withdraw-all',{confirm:true});$('collective-status').textContent=r.status==='complete'?'Deletion acknowledged; sharing is off.':'Deletion is pending. Click again to retry the same request.';if(state.datasetId)await reinterpret({notify:true});}catch(error){$('collective-status').textContent=error.message;}});
  $('leave-collective').addEventListener('click',async()=>{if(!window.confirm('Stop sharing and remove unsent contributions? Previously submitted data are not deleted by this action.'))return;try{await postJSON('/api/collective/leave',{confirm:true});$('public-catalogue-id').value='';$('collective-status').textContent='Sharing is off. Unsent records were removed; previously submitted data require a separate deletion request.';if(state.datasetId)await reinterpret({notify:true});}catch(error){$('collective-status').textContent=error.message;}});
  $('sync-collective').addEventListener('click',async()=>{try{const r=await postJSON('/api/collective/sync',{});$('collective-status').textContent=r.status==='acknowledged'?`Sent; server review status: ${r.moderation}.`:r.status==='empty'?'No pending contribution is ready.':`Sync status: ${r.status}. ${r.reason||''}`;}catch(error){$('collective-status').textContent=error.message;}});
  $('preview-collective').addEventListener('click',async()=>{try{const r=await api('/api/collective/preview-next');$('collective-preview').hidden=false;$('collective-preview').textContent=r.status==='ready'?JSON.stringify(r,null,2):'No queued batch is ready.';}catch(error){$('collective-status').textContent=error.message;}});
  $('backup-experience').addEventListener('click',()=>{window.location.href='/api/experience/backup';});
  $('clear-experience').addEventListener('click',async()=>{if(!window.confirm('Clear local experience and invalidate reviewed learning plans? Exported models and backups saved elsewhere are kept.'))return;try{await api('/api/experience/clear',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({confirm:true})});$('experience-action-status').textContent='Local experience cleared. Review your training plan again.';if(state.datasetId)await reinterpret({notify:true});}catch(error){$('experience-action-status').textContent=error.message;}});
  $('confirm-understanding').addEventListener('change',()=>configureFieldsDisabled(state.running));$('start-training').addEventListener('click',startTraining);$('cancel-training').addEventListener('click',cancelTraining);
  $$('[data-result-tab]').forEach(node=>{node.addEventListener('keydown',event=>{if(['ArrowLeft','ArrowRight','Home','End'].includes(event.key)){event.preventDefault();const tabs=$$('[data-result-tab]');const i=tabs.indexOf(node);const next=event.key==='Home'?0:event.key==='End'?tabs.length-1:(i+(event.key==='ArrowRight'?1:-1)+tabs.length)%tabs.length;tabs[next].focus();tabs[next].click();}});node.addEventListener('click',()=>{$$('[data-result-tab]').forEach(n=>{const on=n===node;n.classList.toggle('active',on);n.setAttribute('aria-selected',String(on));$(`${n.dataset.resultTab}-pane`).hidden=!on;n.tabIndex=on?0:-1;});});});
  $('new-experiment').addEventListener('click',newExperiment);$('view-all-runs').addEventListener('click',()=>route('runs',{focus:true}));$('refresh-runs').addEventListener('click',loadRuns);
  $('use-selected').addEventListener('click',async()=>{const id=state.runId;await loadRuns();route('predict',{focus:true});$('prediction-run').value=id;loadPredictionModel();});
  $('prediction-run').addEventListener('change',loadPredictionModel);$('prediction-file').addEventListener('change',e=>choosePredictionFile(e.target.files[0]));wireDropzone($('prediction-dropzone'),choosePredictionFile);$('predict-button').addEventListener('click',predict);
  $('evaluation-file').addEventListener('change',e=>{state.evaluationFile=e.target.files[0];$('evaluation-filename').textContent=state.evaluationFile?.name||'No file chosen';$('evaluate-model').disabled=!state.evaluationFile;$('evaluation-results').hidden=true;setStatus('evaluation-status','');});$('evaluate-model').addEventListener('click',evaluate);$('audit-run').addEventListener('change',loadAuditRun);
  window.addEventListener('beforeunload',()=>{state.reportURLs.forEach(URL.revokeObjectURL);});
}
async function init() {
  wireEvents();wireExperience();renderPriorityControls();renderDepth();route(location.hash.slice(1)||'build');
  try{state.health=await api('/api/health');$('server-label').textContent='Local engine ready';$('server-dot').classList.remove('offline');$('upload-limit').textContent=`Up to ${state.health.limits?.upload_mb||32} MB · one known answer per example.`;
    state.samples=(await api('/api/samples')).samples||[];await loadRuns();
    try{const collective=await api('/api/collective/status');$('collective-status').textContent=collective.mode==='contribute'?`Sharing is enabled for ${collective.scope==='reviewed_private_aggregate'?'reviewed private aggregate summaries':'approved public development data'}. Destination: ${collective.endpoint}. Review the selected dataset before training.`:'Sharing is off. Your training stays local.';}catch{$('collective-status').textContent='Sharing status is unavailable; training stays local.';}
    const id=state.health.active_run;if(id){await openRun(id);toast('Reconnected to your running experiment.');}
  }catch(error){$('server-label').textContent='App unavailable';$('server-dot').classList.add('offline');globalError(error.message);}
}
init();
