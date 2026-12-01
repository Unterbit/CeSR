/**
 * Exercise real frontend JavaScript against recorded API receipts in a DOM.
 * This is not a browser layout test and does not train or benchmark a model.
 * Dependencies are developer-only: point CESR_JSDOM_PATH at a jsdom installation.
 * API receipts are shipped recorded functional-run evidence; unit API workflow
 * checks are in tests/test_v15_studio.py.
 */
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {createRequire} from 'node:module';
import {fileURLToPath} from 'node:url';
const require = createRequire(import.meta.url);
const {JSDOM,VirtualConsole} = require(process.env.CESR_JSDOM_PATH || 'jsdom');
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const receipts = process.env.CESR_UI_RECEIPTS_DIR || path.join(root,'reports/v16_validation/api_workflow');
const privateOutput = process.env.CESR_UI_CAPTURE_DIR;
const healthPath=path.join(receipts,'health.json');
const health=fs.existsSync(healthPath)?JSON.parse(fs.readFileSync(healthPath,'utf8')):{version:'0.15.0',status:'ready',active_run:null,limits:{upload_mb:32}};
// Opt in only after the release coordinator confirms all studies have evaluated.
// Read completed summary JSON only; never open arrays or fitted model artifacts.
const studyDir=process.env.CESR_UI_STUDIES_DIR;
const studies=studyDir?['primary','diagnostics','wind_budget'].map(name=>{const summary=JSON.parse(fs.readFileSync(path.join(studyDir,name,'summary.json'),'utf8'));assert.equal(summary.completed_outcomes,summary.registered_runs,'Study summaries must contain every terminal outcome.');return {name,summary,version:'0.15.0',historical:true,scope:'Historical v0.15 development evaluation; not a v0.16 accuracy result.',download_url:`/api/studies/${name}`};}):[];
const read = name => JSON.parse(fs.readFileSync(path.join(receipts,name),'utf8'));
const originalPlan = read('inspect.json');
const completedRun = read('run.json');
const prediction = read('predictions_response.json');
const evaluation = read('evaluation_response.json');
const classificationAnalysis=JSON.parse(execFileSync(process.env.CESR_PYTHON||'python3',[path.join(root,'tests/ui/classification_error_fixture.py')],{cwd:root,encoding:'utf8'}));
assert.equal(classificationAnalysis.model_refitted,false,'Classification fixture must use frozen predictions without training.');
let evaluationReply=evaluation;
assert.equal(completedRun.status,'complete','A real completed product workflow receipt is required.');
const errors=[];const calls=[];const tests=[];let finishRun=false;let plan=structuredClone(originalPlan);let planVersion=0;let failInterpret=false;let failServer=false;
const vconsole = new VirtualConsole();vconsole.on('jsdomError',e=>errors.push(String(e.message||e)));
const dom = new JSDOM(fs.readFileSync(path.join(root,'static/index.html'),'utf8'),{url:'http://localhost:8765/',runScripts:'outside-only',pretendToBeVisual:true,virtualConsole:vconsole});
const w=dom.window,d=w.document;
w.scrollTo=()=>{};w.HTMLElement.prototype.scrollIntoView=()=>{};
const id=completedRun.id||completedRun.run_id;
function reply(body,status=200){return {ok:status>=200&&status<300,status,json:async()=>structuredClone(body),blob:async()=>new w.Blob(['area_sqft,age_years,bedrooms,neighbourhood,sale_price\n1,2,3,a,4'],{type:'text/csv'})};}
w.fetch=async(url,options={})=>{
  const target=new URL(url,w.location.href).pathname;
  const body=options.body&&typeof options.body==='string'?JSON.parse(options.body):options.body;
  calls.push({target,method:options.method||'GET',body});
  if(target==='/api/health')return reply(health);
  if(target==='/api/samples')return reply({samples:[{id:'homes',name:'Homes',goal:originalPlan.interpretation.goal,filename:'cesr_example_homes.csv',options:{}}]});
  if(target==='/api/samples/homes')return reply({});
  if(target==='/api/inspect'){plan=structuredClone(originalPlan);return reply(plan);}
  if(target==='/api/interpret'){
    if(failServer)return reply({detail:'CeSR could not finish checking this file. Retry the data review.',error_code:'internal_inspection_error'},500);
    if(failInterpret)return reply({detail:'The supplied target is missing from this dataset.'},422);
    plan=structuredClone(originalPlan);plan.plan_token=`reviewed-fixture-plan-${++planVersion}`;
    plan.interpretation.goal=body.goal;
    for(const key of ['target','task','input_kind','metric','split','group_column','time_column','positive_label'])if(body.options[key]&&body.options[key]!=='auto')plan.interpretation[key]=body.options[key];
    plan.plan.budget_s=body.options.time_budget_s;plan.plan.settings={...plan.plan.settings,...body.options};
    return reply(plan);
  }
  if(target==='/api/runs'&&options.method==='POST'){assert.equal(body.plan_token,plan.plan_token);assert.deepEqual(Object.keys(body).sort(),['dataset_id','plan_token']);return reply({run_id:id,status:'running'});}
  if(target==='/api/runs')return reply({runs:finishRun?[completedRun]:[]});
  if(target===`/api/runs/${id}/cancel`)return reply({...completedRun,status:'cancelled',result:null,message:'Run stopped by the user.'});
  if(target===`/api/runs/${id}/audit`)return reply(completedRun.result.audit);
  if(target===`/api/runs/${id}/predict`)return reply(prediction);
  if(target===`/api/runs/${id}/evaluate`)return reply(evaluationReply);
  if(target===`/api/runs/${id}`)return reply(finishRun?completedRun:{...completedRun,status:'running',elapsed_s:1,stage:'anchor',message:'Evaluating a strong starting pipeline',candidates:[],events:[{stage:'anchor',message:'Validating starting pipeline',elapsed_s:1}],result:null});
  if(target==='/api/audits')return reply({runs:[],studies});
  return reply({detail:`Unimplemented test fixture path: ${target}`},404);
};
const delay=ms=>new Promise(r=>setTimeout(r,ms));
async function ready(fn,message){for(let i=0;i<100;i++){if(fn())return;await delay(15);}throw Error(message);}
function assertCase(name,fn){fn();tests.push(name);}
function capture(name){if(privateOutput){fs.mkdirSync(privateOutput,{recursive:true});const copy=d.documentElement.cloneNode(true);for(const select of d.querySelectorAll('select[id]')){const target=copy.querySelector('#'+select.id);[...target.options].forEach((option,i)=>{if(select.options[i].selected)option.setAttribute('selected','');else option.removeAttribute('selected');});}for(const input of d.querySelectorAll('input[id],textarea[id]')){const target=copy.querySelector('#'+input.id);if(input.tagName==='TEXTAREA')target.textContent=input.value;else if(input.type!=='file')target.setAttribute('value',input.value);}fs.writeFileSync(path.join(privateOutput,`${name}.html`),'<!doctype html>'+copy.outerHTML);}}
try {
  w.eval(fs.readFileSync(path.join(root,'static/app.js'),'utf8')+'\nwindow.__cesrTest={pollRun,renderRun,renderResult,state,downloadLink,getOptions,guardrailDescription,renderCandidateRows,renderSelectionSummary,renderSearchProgress};');
  await ready(()=>d.getElementById('server-label').textContent==='Local engine ready','Initialization did not finish');
  assertCase('Initial actions require a dataset',()=>{assert.equal(d.getElementById('review-plan').disabled,true);assert.equal(d.getElementById('start-training').disabled,true);assert.equal(d.getElementById('predict-button').disabled,true);});
  assertCase('Accuracy first is the initial policy and all priorities are visible in review',()=>{assert.equal(d.getElementById('priority-mode-label').textContent,'Accuracy first');assert.equal(w.__cesrTest.getOptions().selection_mode,'accuracy');assert.deepEqual(JSON.parse(JSON.stringify(w.__cesrTest.getOptions().objective_weights)),{accuracy:100,latency:0,size:0});assert.equal(d.querySelectorAll('.priority-control input[type="range"]').length,3);assert.equal(d.getElementById('guardrail-control').hidden,true);});
  assertCase('Experimental search defaults to standard without confirmation',()=>{const o=w.__cesrTest.getOptions();assert.equal(o.search_policy,'coverage_first');assert.equal(o.confirmation_mode,'off');assert.equal(o.confirmation_ensemble,false);assert.equal(d.getElementById('confirmation-repeats').disabled,true);assert.equal(d.getElementById('confirmation-ensemble').disabled,true);});
  d.getElementById('motion-toggle').click();
  assertCase('Motion preference is persistent and accessible',()=>{assert.equal(d.body.classList.contains('reduce-motion'),true);assert.equal(d.getElementById('motion-toggle').getAttribute('aria-pressed'),'true');assert.equal(w.localStorage.getItem('cesr.reduceMotion'),'true');});
  d.getElementById('motion-toggle').click();
  d.dispatchEvent(new w.KeyboardEvent('keydown',{key:'k',ctrlKey:true,bubbles:true}));
  assertCase('Workspace keyboard shortcut opens real navigation',()=>{assert.equal(d.getElementById('command-dialog').hasAttribute('open'),true);assert.equal(d.getElementById('command-list').children.length,5);});
  d.getElementById('command-filter').value='audit';d.getElementById('command-filter').dispatchEvent(new w.Event('input',{bubbles:true}));d.querySelector('#command-list button').click();
  assertCase('Command search navigates to its matching workspace',()=>{assert.equal(d.getElementById('page-audits').hidden,false);assert.equal(d.getElementById('command-dialog').hasAttribute('open'),false);});
  d.querySelector('.nav-item[data-route="build"]').click();capture('initial');
  d.querySelector('[data-sample="homes"]').click();
  await ready(()=>!d.getElementById('review-plan').disabled,'Sample inspection did not enable review');
  assertCase('Real inspection receipt populates interpretation',()=>{assert.equal(d.getElementById('target').value,originalPlan.interpretation.target);assert.equal(d.getElementById('task').value,originalPlan.interpretation.task);assert.match(d.getElementById('file-meta').textContent,/generated practice data/);assert.equal(d.getElementById('understand-target').textContent.includes(originalPlan.interpretation.target),true);});
  d.getElementById('review-plan').click();await ready(()=>!d.getElementById('step-2').hidden,'Plan did not open');
  assertCase('Review exposes interpretation evidence and full controls',()=>{assert.equal(d.getElementById('interpretation-evidence').children.length,originalPlan.interpretation.evidence.length);assert.equal(d.getElementById('start-training').disabled,false);assert.equal(d.getElementById('step-1').hidden,true);});
  capture('review_plan');
  d.querySelector('[data-priority-preset="balanced"]').click();await ready(()=>!d.getElementById('start-training').disabled,'Priority reinterpretation did not finish');
  assertCase('Balanced priorities are sent to the reviewed plan',()=>{const req=calls.filter(x=>x.target==='/api/interpret').at(-1);assert.equal(req.body.options.selection_mode,'preferences');assert.deepEqual(req.body.options.objective_weights,{accuracy:70,latency:20,size:10});assert.equal(req.body.options.accuracy_guardrail,.02);assert.equal(req.body.options.search_depth,'standard');assert.equal(d.getElementById('guardrail-control').hidden,false);assert.match(d.getElementById('accuracy-guardrail-value').textContent,/2% relative error/);});
  const quality=d.getElementById('priority-accuracy');quality.value='80';quality.dispatchEvent(new w.Event('input',{bubbles:true}));
  assertCase('Slider changes invalidate the old training plan immediately',()=>{assert.equal(d.getElementById('start-training').disabled,true);assert.equal(d.getElementById('priority-mode-label').textContent,'Your mix');assert.match(d.getElementById('priority-accuracy-value').textContent,/72.7/);});
  await ready(()=>!d.getElementById('start-training').disabled,'Custom importance weights did not finish review');
  for(const key of ['accuracy','latency','size']){const input=d.getElementById('priority-'+key);input.value='0';input.dispatchEvent(new w.Event('input',{bubbles:true}));}
  const zeroCalls=calls.filter(x=>x.target==='/api/interpret').length;await delay(500);
  assertCase('All-zero priorities are blocked without NaN or silent normalization',()=>{assert.equal(d.getElementById('start-training').disabled,true);assert.equal(d.getElementById('priority-panel').classList.contains('zero-weights'),true);assert.match(d.getElementById('priority-explanation').textContent,/at least one/);assert.doesNotMatch(d.getElementById('priority-panel').textContent,/NaN|Infinity/);assert.equal(calls.filter(x=>x.target==='/api/interpret').length,zeroCalls);});
  d.querySelector('[data-priority-preset="fast"]').click();await ready(()=>!d.getElementById('start-training').disabled,'Positive priority preset did not recover');
  d.getElementById('accuracy-guardrail').value='3';d.getElementById('accuracy-guardrail').dispatchEvent(new w.Event('input',{bubbles:true}));await ready(()=>!d.getElementById('start-training').disabled,'Guardrail change did not finish');
  assertCase('Guardrail is serialized as a fraction with metric-specific meaning',()=>{const req=calls.filter(x=>x.target==='/api/interpret').at(-1);assert.equal(req.body.options.accuracy_guardrail,.03);assert.match(w.__cesrTest.guardrailDescription('rmse',3).text,/3% more/);assert.match(w.__cesrTest.guardrailDescription('accuracy',3).text,/3 percentage points/);assert.match(w.__cesrTest.guardrailDescription('r2',3).text,/0.03 drop/);});
  capture('priorities');
  d.querySelector('[data-priority-preset="accuracy"]').click();await ready(()=>!d.getElementById('start-training').disabled,'Accuracy preset did not restore strict mode');
  assertCase('Accuracy-first preset restores strict mode',()=>{assert.equal(calls.filter(x=>x.target==='/api/interpret').at(-1).body.options.selection_mode,'accuracy');assert.equal(d.getElementById('guardrail-control').hidden,true);});
  const searchPolicy=d.getElementById('search-policy'),confirmation=d.getElementById('confirmation-mode'),experience=d.getElementById('experience-mode'),repeats=d.getElementById('confirmation-repeats');
  searchPolicy.value='adaptive_multifidelity';searchPolicy.dispatchEvent(new w.Event('change',{bubbles:true}));await ready(()=>!d.getElementById('start-training').disabled,'Experimental policy review did not finish');
  const ordinaryEnsemble=d.getElementById('search-ensemble');ordinaryEnsemble.value='off';ordinaryEnsemble.dispatchEvent(new w.Event('change',{bubbles:true}));await ready(()=>!d.getElementById('start-training').disabled,'Single-model search review did not finish');
  assertCase('Single-model search is explicitly reviewed',()=>{const o=calls.filter(x=>x.target==='/api/interpret').at(-1).body.options;assert.equal(o.ensemble,false);});
  confirmation.value='common_cv';confirmation.dispatchEvent(new w.Event('change',{bubbles:true}));await ready(()=>!d.getElementById('start-training').disabled,'Confirmation fixture review did not finish');
  assertCase('Confirmation retains the separate ordinary ensemble choice',()=>{assert.equal(ordinaryEnsemble.disabled,true);assert.equal(ordinaryEnsemble.value,'off');const o=calls.filter(x=>x.target==='/api/interpret').at(-1).body.options;assert.equal('ensemble' in o,false);});
  assertCase('Warm confirmation discloses prior re-evaluation',()=>{assert.equal(experience.value,'read_write');assert.match(d.getElementById('experimental-search-note').textContent,/Prior recipes are re-evaluated/);assert.equal(repeats.disabled,false);});
  const retainCheckpoints=d.getElementById('retain-checkpoints');retainCheckpoints.checked=true;retainCheckpoints.dispatchEvent(new w.Event('change',{bubbles:true}));await ready(()=>!d.getElementById('start-training').disabled,'Checkpoint confirmation review did not finish');
  assertCase('Checkpoint confirmation discloses reuse without saving',()=>{assert.match(d.getElementById('experimental-search-note').textContent,/no new checkpoint is saved/);});
  retainCheckpoints.checked=false;retainCheckpoints.dispatchEvent(new w.Event('change',{bubbles:true}));await ready(()=>!d.getElementById('start-training').disabled,'Checkpoint setting reset did not finish');
  const resume=d.getElementById('resume-mode');resume.value='off';resume.dispatchEvent(new w.Event('change',{bubbles:true}));await ready(()=>!d.getElementById('start-training').disabled,'Discovery experience review did not finish');
  assertCase('Fresh confirmation can save discovery evidence only',()=>{const o=calls.filter(x=>x.target==='/api/interpret').at(-1).body.options;assert.equal(o.experience_mode,'read_write');assert.equal(o.resume_mode,'off');assert.match(d.getElementById('experimental-search-note').textContent,/Only discovery-CV observations are saved/);});
  const meta=d.getElementById('meta-routing');meta.value='neighbors';meta.dispatchEvent(new w.Event('change',{bubbles:true}));await ready(()=>!d.getElementById('start-training').disabled,'Neighbor confirmation review did not finish');
  assertCase('Neighbor-guided confirmation is explicit',()=>{const o=calls.filter(x=>x.target==='/api/interpret').at(-1).body.options;assert.equal(o.meta_routing,'neighbors');assert.match(d.getElementById('experimental-search-note').textContent,/experience may guide discovery/);});
  experience.value='read';experience.dispatchEvent(new w.Event('change',{bubbles:true}));await ready(()=>!d.getElementById('start-training').disabled,'Read-only confirmation review did not finish');
  assertCase('Read-only confirmation discloses no writes',()=>{const o=calls.filter(x=>x.target==='/api/interpret').at(-1).body.options;assert.equal(o.experience_mode,'read');assert.equal(o.meta_routing,'neighbors');assert.match(d.getElementById('experimental-search-note').textContent,/writes no experience/);});
  meta.value='heuristic';meta.dispatchEvent(new w.Event('change',{bubbles:true}));await ready(()=>!d.getElementById('start-training').disabled,'Standard priorities review did not finish');
  resume.value='warm_start';resume.dispatchEvent(new w.Event('change',{bubbles:true}));
  experience.value='off';experience.dispatchEvent(new w.Event('change',{bubbles:true}));await ready(()=>!d.getElementById('start-training').disabled,'Experience-off review did not finish');
  repeats.value='2';repeats.dispatchEvent(new w.Event('change',{bubbles:true}));await ready(()=>!d.getElementById('start-training').disabled,'Confirmation repeat review did not finish');
  assertCase('Reviewed confirmation options are sent explicitly',()=>{const o=calls.filter(x=>x.target==='/api/interpret').at(-1).body.options;assert.equal(o.search_policy,'adaptive_multifidelity');assert.equal(o.confirmation_mode,'common_cv');assert.equal(o.confirmation_repeats,2);assert.equal(o.experience_mode,'off');assert.equal(d.getElementById('resume-mode').disabled,true);assert.match(d.getElementById('experimental-search-note').textContent,/does not use ensembles/);});
  const confirmedEnsemble=d.getElementById('confirmation-ensemble');confirmedEnsemble.value='on';confirmedEnsemble.dispatchEvent(new w.Event('change',{bubbles:true}));await ready(()=>!d.getElementById('start-training').disabled,'Ensemble confirmation review did not finish');
  assertCase('Nested ensemble comparison is explicit in the reviewed options',()=>{const o=calls.filter(x=>x.target==='/api/interpret').at(-1).body.options;assert.equal(o.confirmation_ensemble,true);assert.equal(o.selection_mode,'accuracy');assert.match(d.getElementById('experimental-search-note').textContent,/nested training folds/);});
  d.querySelector('[data-priority-preset="balanced"]').click();await ready(()=>!d.getElementById('start-training').disabled,'Preference confirmation review did not finish');
  assertCase('Ensemble priority conflict is explained without changing preferences',()=>{assert.match(d.getElementById('experimental-search-note').textContent,/choose Accuracy first/);assert.equal(w.__cesrTest.getOptions().selection_mode,'preferences');assert.equal(w.__cesrTest.getOptions().confirmation_ensemble,true);});
  confirmedEnsemble.value='off';confirmedEnsemble.dispatchEvent(new w.Event('change',{bubbles:true}));await ready(()=>!d.getElementById('start-training').disabled,'Ensemble confirmation reset did not finish');
  assertCase('Weighted priorities remain explicit with confirmation',()=>{const o=calls.filter(x=>x.target==='/api/interpret').at(-1).body.options;assert.equal(o.selection_mode,'preferences');assert.equal(o.confirmation_mode,'common_cv');assert.deepEqual(o.objective_weights,{accuracy:70,latency:20,size:10});assert.doesNotMatch(d.getElementById('experimental-search-note').textContent,/choose Accuracy first/);});
  confirmation.value='off';confirmation.dispatchEvent(new w.Event('change',{bubbles:true}));await ready(()=>!d.getElementById('start-training').disabled,'Confirmation reset did not finish');
  searchPolicy.value='coverage_first';searchPolicy.dispatchEvent(new w.Event('change',{bubbles:true}));await ready(()=>!d.getElementById('start-training').disabled,'Search reset did not finish');
  experience.value='read_write';experience.dispatchEvent(new w.Event('change',{bubbles:true}));await ready(()=>!d.getElementById('start-training').disabled,'Experience restoration did not finish');assertCase('Experience choices return without being overwritten',()=>{assert.equal(d.getElementById('resume-mode').disabled,false);assert.equal(d.getElementById('resume-mode').value,'warm_start');});
  const quick=d.querySelector('input[name="budget"][value="quick"]');quick.checked=true;quick.dispatchEvent(new w.Event('change',{bubbles:true}));await ready(()=>!d.getElementById('start-training').disabled,'Budget reinterpretation did not finish');
  assertCase('Quick preset changes coherent limits',()=>{const req=calls.filter(x=>x.target==='/api/interpret').at(-1);assert.equal(req.body.options.time_budget_s,120);assert.equal(req.body.options.trial_timeout_s,60);assert.equal(req.body.options.max_trials,40);assert.equal(req.body.options.symbolic,'auto');assert.equal(req.body.options.search_depth,'quick');assert.match(d.getElementById('depth-explanation').textContent,/16 shortlisted/);});
  const deep=d.querySelector('input[name="budget"][value="extended"]');deep.checked=true;deep.dispatchEvent(new w.Event('change',{bubbles:true}));await ready(()=>!d.getElementById('start-training').disabled,'Deep review did not finish');
  assertCase('Deep tier changes backend depth and candidate allowances',()=>{const opts=calls.filter(x=>x.target==='/api/interpret').at(-1).body.options;assert.equal(opts.search_depth,'deep');assert.equal(opts.time_budget_s,1800);assert.equal(opts.max_trials,400);assert.match(d.getElementById('depth-explanation').textContent,/64 shortlisted/);});
  failServer=true;d.getElementById('target').dispatchEvent(new w.Event('change',{bubbles:true}));await ready(()=>!d.getElementById('retry-plan').hidden,'Internal inspection failure did not show retry');
  assertCase('Internal inspection error is separate from missing-input questions',()=>{assert.equal(d.getElementById('start-training').disabled,true);assert.match(d.getElementById('understanding-status').textContent,/Inspection interrupted/);assert.match(d.getElementById('understanding-reason').textContent,/application error/);assert.doesNotMatch(d.getElementById('questions').textContent,/sort array|Retry the data/);});
  capture('inspection_error');failServer=false;d.getElementById('retry-plan').click();await ready(()=>!d.getElementById('start-training').disabled,'Retry did not recover the reviewed plan');
  assertCase('Successful inspection retry restores the plan',()=>{assert.equal(d.getElementById('retry-plan').hidden,true);assert.equal(d.getElementById('understanding-status').classList.contains('inspection-error'),false);});
  failInterpret=true;d.getElementById('target').dispatchEvent(new w.Event('change',{bubbles:true}));await ready(()=>d.getElementById('plan-status').classList.contains('error'),'Interpretation error was not displayed');
  assertCase('Invalid reinterpretation blocks training',()=>{assert.equal(d.getElementById('start-training').disabled,true);assert.match(d.getElementById('plan-candidates').textContent,/not produced a reviewed plan/);});
  failInterpret=false;d.getElementById('target').dispatchEvent(new w.Event('change',{bubbles:true}));await ready(()=>!d.getElementById('start-training').disabled,'Valid interpretation did not recover');
  d.getElementById('start-training').click();await ready(()=>!d.getElementById('step-3').hidden,'Training view did not open');
  assertCase('Real status drives training view and locks input',()=>{assert.equal(d.getElementById('goal').disabled,true);assert.equal(d.getElementById('attempted-count').textContent,'0');assert.equal(d.getElementById('completed-count').textContent,'0');assert.equal(d.getElementById('best-score').textContent,'—');assert.equal(d.getElementById('cancel-training').disabled,false);assert.ok(d.getElementById('budget-progress').style.width==='0%'||parseFloat(d.getElementById('budget-progress').style.width)<10);});
  const realCandidates=completedRun.candidates.filter(c=>c.status==='complete'&&c.stage!=='screen'&&Number.isFinite(c.score)).sort((a,b)=>a.score-b.score);
  assert.ok(realCandidates.length>=2&&realCandidates[0].score!==realCandidates.at(-1).score,'Score eligibility checks require distinct recorded regression candidates.');
  const eligible={...realCandidates.at(-1),feasible:true},ineligible={...realCandidates[0],feasible:false};
  const foldEvent=completedRun.events.find(e=>Number.isFinite(e.fold_score));
  const trialEvent=completedRun.events.find(e=>e.status==='complete'&&e.trial_stage!=='screen'&&Number.isFinite(e.validation_score));
  assert.ok(foldEvent&&trialEvent,'Recorded engine fold and trial events are required.');
  const runningEdgeCase={...completedRun,status:'running',result:null,candidates:[eligible,ineligible],events:[foldEvent,trialEvent]};
  w.__cesrTest.renderRun(runningEdgeCase);capture('training');
  assertCase('Live best score excludes completed infeasible candidates',()=>{assert.equal(d.getElementById('best-score').textContent,new Intl.NumberFormat(undefined,{maximumSignificantDigits:5}).format(eligible.score));assert.match(d.getElementById('best-score-label').textContent,/eligible/);});
  assertCase('Actual engine fold and trial fields are displayed',()=>{const rows=[...d.querySelectorAll('#event-log li')];assert.ok([...rows[0].querySelectorAll('p')].some(p=>p.textContent===foldEvent.pipeline));assert.ok(rows[0].textContent.includes(`Fold ${foldEvent.fold} of ${foldEvent.folds}`));assert.ok(rows[0].textContent.includes(new Intl.NumberFormat(undefined,{maximumSignificantDigits:5}).format(foldEvent.fold_score)));assert.ok([...rows[1].querySelectorAll('p')].some(p=>p.textContent===trialEvent.pipeline));assert.ok(rows[1].textContent.includes(new Intl.NumberFormat(undefined,{maximumSignificantDigits:5}).format(trialEvent.validation_score)));assert.match(rows[1].textContent,/selection CV/);});
  w.__cesrTest.renderRun({...runningEdgeCase,candidates:[ineligible],events:[{...trialEvent,trial_stage:'screen'}]});
  assertCase('Live validation chart excludes infeasible and incomplete candidates',()=>{assert.match(d.getElementById('live-score-chart').textContent,/Measured scores will appear/);assert.equal(d.querySelector('#live-score-chart svg'),null);});
  const prefEvent={...trialEvent,selection_mode:'preferences',preferred_pipeline:eligible.name,preferred_validation_score:eligible.score};
  w.__cesrTest.renderRun({...runningEdgeCase,events:[prefEvent]});
  capture('training_preferences');
  assertCase('Recorded preference leader is distinct from the best-CV label',()=>{assert.equal(d.getElementById('priority-leader').hidden,false);assert.equal(d.getElementById('priority-leader-name').textContent,eligible.name);assert.match(d.getElementById('best-score-label').textContent,/Best eligible CV/);assert.match(d.getElementById('priority-leader-score').textContent,/provisional choice/);});
  w.__cesrTest.renderRun({...runningEdgeCase,candidates:[ineligible],events:[{...trialEvent,trial_stage:'screen'}]});
  assertCase('No eligible score is shown until an eligible trial completes' ,()=>assert.equal(d.getElementById('best-score').textContent,'—'));
  assertCase('Screening events cannot appear as selection CV',()=>{assert.match(d.getElementById('event-log').textContent,/preliminary screen/);assert.doesNotMatch(d.getElementById('event-log').textContent,/selection CV/);});
  finishRun=true;await w.__cesrTest.pollRun();await ready(()=>!d.getElementById('step-4').hidden,'Completed result was not displayed');
  assertCase('Completed real receipt remains labelled selection CV',()=>{assert.equal(d.getElementById('result-heading').textContent,completedRun.result.selected.name);assert.match(d.getElementById('winner-metrics').textContent,/Selection CV/);assert.match(d.getElementById('score-boundary').textContent,/not an independent test score/);assert.ok(d.getElementById('download-model').href.endsWith('/download/model'));assert.equal(d.getElementById('cancel-training').disabled,true);});
  const confirmedDisplay=structuredClone(completedRun.result);confirmedDisplay.score_kind='confirmation_cv';confirmedDisplay.confirmation={status:'complete',effective_repeats:2};confirmedDisplay.leaderboard[0].confirmation_score=.81;confirmedDisplay.leaderboard[0].resource_measurement='delivered_refit';confirmedDisplay.leaderboard.push({trial:999,name:'Screen fixture',stage:'screen',status:'complete',score:.5,feasible:false});w.__cesrTest.renderResult(confirmedDisplay);
  assertCase('Confirmation and discovery scores remain distinctly labeled',()=>{assert.match(d.getElementById('winner-metrics').textContent,/Confirmation CV/);assert.match(d.getElementById('score-column').textContent,/Discovery CV/);assert.match(d.getElementById('candidate-table').textContent,/Confirmation CV:/);assert.match(d.getElementById('candidate-table').textContent,/delivered model measurements/);assert.equal(d.getElementById('tradeoff-chart').hidden,true);assert.match(d.getElementById('score-boundary').textContent,/different folds/);const row=[...d.querySelectorAll('#candidate-table tr')].find(x=>x.textContent.includes('Screen fixture'));assert.match(row.textContent,/Screen/);assert.doesNotMatch(row.textContent,/Limit exceeded/);});
  confirmedDisplay.score_kind='selection_cv';confirmedDisplay.confirmation={status:'fallback'};w.__cesrTest.renderResult(confirmedDisplay);
  assertCase('Confirmation fallback is visible',()=>assert.match(d.getElementById('score-boundary').textContent,/Confirmation was incomplete/));
  w.__cesrTest.renderResult(completedRun.result);
  if(completedRun.result.selection){
    assertCase('Real recorded selection policy is displayed without replacing saved-run priorities with current controls',()=>{const selection=completedRun.result.selection;assert.equal(d.getElementById('selection-summary').hidden,false);assert.ok(d.getElementById('selection-summary').textContent.includes(selection.rule));if(selection.mode==='preferences'){assert.match(d.getElementById('priority-preview-label').textContent,/Weighted priorities · this run/);['accuracy','latency','size'].forEach((key,i)=>assert.ok(Math.abs(parseFloat(d.getElementById('priority-preview-mix').children[i].style.width)-selection.weights_normalized[key]*100)<.001));assert.equal(d.querySelector('#candidate-table tr').classList.contains('selected'),true);assert.equal(d.querySelector('#candidate-table .candidate-name').textContent,completedRun.result.selected.name);}assert.match(d.getElementById('understanding-status').textContent,/Completed experiment/);});
  }
  capture('completed_result');
  const resourceRows=completedRun.result.leaderboard.filter(c=>c.status==='complete'&&c.stage!=='screen'&&c.feasible!==false&&Number.isFinite(c.score)&&Number.isFinite(c.latency_ms_per_row)&&Number.isFinite(c.model_bytes)).sort((a,b)=>a.score-b.score);
  assert.ok(resourceRows.length>=2,'Tradeoff display needs real recorded resource measurements.');
  const bestRow={...resourceRows[0],selected:false,preference_rank:2,preference_score:.4,within_accuracy_guardrail:true,pareto_optimal:true};const otherRow={...resourceRows.at(-1),selected:false,preference_rank:1,preference_score:.8,within_accuracy_guardrail:false,pareto_optimal:false};
  const annotated={...completedRun.result,leaderboard:[otherRow,bestRow],selection:{mode:'accuracy',weights_normalized:{accuracy:1,latency:0,size:0},rule:'Controlled display fixture, actual recorded model measurements.'}};
  w.__cesrTest.renderResult(annotated);
  assertCase('Strict ranking uses CV rather than preference ranks',()=>{assert.equal(d.querySelector('#candidate-table .candidate-name').textContent,bestRow.name);assert.equal(d.querySelector('#candidate-table tr').children.length,6);assert.equal(d.getElementById('tradeoff-chart').hidden,false);assert.equal(d.querySelectorAll('#tradeoff-chart circle').length,2);});
  annotated.selection.mode='preferences';annotated.selection.weights_normalized={accuracy:.7,latency:.2,size:.1};annotated.selection.guardrail={best_cv_score:bestRow.score,score_limit:bestRow.score*1.02};annotated.selection.selected_within_guardrail=true;w.__cesrTest.renderResult(annotated);
  assertCase('Preferences ranking and guardrail exclusions are rendered explicitly',()=>{assert.equal(d.querySelector('#candidate-table .candidate-name').textContent,otherRow.name);assert.match(d.querySelector('#candidate-table tr').textContent,/Quality guardrail/);assert.match(d.getElementById('selection-summary').textContent,/70% predictive quality/);assert.match(d.getElementById('selection-summary').textContent,/Quality boundary/);});
  d.getElementById('pareto-only').checked=true;d.getElementById('pareto-only').dispatchEvent(new w.Event('change',{bubbles:true}));
  assertCase('Pareto filter uses backend annotations and leaves exact measurements visible',()=>{assert.equal(d.querySelectorAll('#candidate-table tr').length,1);assert.equal(d.querySelector('#candidate-table .candidate-name').textContent,bestRow.name);assert.ok(d.querySelector('#candidate-table tr').textContent.includes(new Intl.NumberFormat(undefined,{maximumSignificantDigits:5}).format(bestRow.latency_ms_per_row)));});
  d.getElementById('pareto-only').checked=false;w.__cesrTest.renderResult(completedRun.result);
  d.getElementById('audit-tab').click();
  assertCase('Audit uses distinct pipeline counts',()=>{assert.equal(d.getElementById('audit-pane').hidden,false);const counts=[...d.querySelectorAll('#run-audit .audit-card strong')].map(n=>n.textContent);assert.equal(counts[2],String(completedRun.result.audit.coverage.full_cv_unique));assert.ok(d.getElementById('run-audit').textContent.includes('Selection regret needs an independent audit'));});
  capture('search_audit');
  assertCase('Tab keyboard navigation is supported',()=>{d.getElementById('audit-tab').dispatchEvent(new w.KeyboardEvent('keydown',{key:'ArrowRight',bubbles:true}));assert.equal(d.getElementById('details-pane').hidden,false);});
  capture('training_details');
  const evalFile=new w.File(['x,y\n1,2'],'evaluation.csv',{type:'text/csv'});Object.defineProperty(d.getElementById('evaluation-file'),'files',{value:[evalFile],configurable:true});d.getElementById('evaluation-file').dispatchEvent(new w.Event('change',{bubbles:true}));d.getElementById('reference-score').value='0';d.getElementById('evaluate-model').click();await ready(()=>!d.getElementById('evaluation-results').hidden,'Evaluation did not render');
  assertCase('Reference score is supplied only to evaluation',()=>{const req=calls.filter(x=>x.target.endsWith('/evaluate')).at(-1);assert.equal(req.body.get('reference_score'),'0');assert.equal(calls.filter(x=>x.target==='/api/runs'&&x.method==='POST').some(x=>'reference_score' in x.body),false);});
  assertCase('Regression error evidence is rendered',()=>{if(evaluation.error_analysis?.largest_errors){assert.ok(d.querySelector('#evaluation-results .error-tail'));assert.ok(d.getElementById('evaluation-results').textContent.includes('Inspect the largest errors'));}});
  assertCase('Independent evaluation preserves overlap warning',()=>{assert.equal(d.getElementById('result-heading').textContent,completedRun.result.selected.name);if(evaluation.warnings?.length)assert.ok(d.getElementById('evaluation-status').textContent.includes(evaluation.warnings[0]));if(evaluation.training_input_overlap>0)assert.equal(d.getElementById('evaluation-status').classList.contains('warning'),true);assert.ok(d.getElementById('evaluation-results').textContent.includes('Frozen model evaluation'));});
  capture('evaluation');
  evaluationReply={metric:'accuracy',score:classificationAnalysis.accuracy,metrics:{accuracy:classificationAnalysis.accuracy},error_analysis:classificationAnalysis,reference_met:null,warnings:[],training_input_overlap:0};
  w.__cesrTest.state.run.result.metric='accuracy';w.__cesrTest.renderResult(w.__cesrTest.state.run.result);
  Object.defineProperty(d.getElementById('evaluation-file'),'files',{value:[evalFile],configurable:true});d.getElementById('evaluation-file').dispatchEvent(new w.Event('change',{bubbles:true}));d.getElementById('reference-score').value='75';d.getElementById('evaluate-model').click();await ready(()=>!d.getElementById('evaluation-results').hidden,'Classification evaluation did not render');
  assertCase('Actual backend classification error analysis renders recalls and confusions',()=>{const node=d.getElementById('evaluation-results');assert.ok(node.textContent.includes(`${classificationAnalysis.errors} incorrect predictions out of ${classificationAnalysis.n_rows}`));const supported=classificationAnalysis.per_class.filter(c=>c.recall!==null);const bars=[...node.querySelectorAll('.chart-bar-row')];assert.equal(bars.length,supported.length);supported.forEach((c,i)=>{assert.equal(bars[i].firstChild.textContent,c.label);assert.ok(Math.abs(parseFloat(bars[i].querySelector('.fill').style.width)-c.recall*100)<1e-3);});const confusions=[...node.querySelectorAll('table tbody tr')].map(row=>[...row.children].map(cell=>cell.textContent));assert.deepEqual(confusions,classificationAnalysis.largest_confusions.map(c=>[c.actual,c.predicted,String(c.count)]));assert.equal(node.querySelector('.error-tail'),null);assert.equal(d.getElementById('evaluation-status').classList.contains('warning'),false);});
  assertCase('Classification reference percentages use backend score scale',()=>assert.equal(calls.filter(x=>x.target.endsWith('/evaluate')).at(-1).body.get('reference_score'),'0.75'));
  evaluationReply=evaluation;w.__cesrTest.state.run.result.metric=completedRun.result.metric;
  d.getElementById('use-selected').click();await ready(()=>!d.getElementById('page-predict').hidden,'Prediction route did not open');await ready(()=>d.getElementById('prediction-run').value===id,'Selected model did not carry through');
  const pFile=new w.File(['area_sqft,age_years,bedrooms,neighbourhood\n1000,10,2,A'],'new_examples.csv',{type:'text/csv'});Object.defineProperty(d.getElementById('prediction-file'),'files',{value:[pFile],configurable:true});d.getElementById('prediction-file').dispatchEvent(new w.Event('change',{bubbles:true}));d.getElementById('predict-button').click();await ready(()=>!d.getElementById('prediction-results').hidden,'Predictions did not render');
  assertCase('Prediction preview and complete download connected',()=>{assert.equal(d.querySelectorAll('#prediction-table tbody tr').length,prediction.rows.length);assert.ok(d.getElementById('download-predictions').href.includes(prediction.download_url));assert.equal(d.getElementById('predict-button').disabled,false);});
  capture('predictions');
  if(studies.length){
    d.querySelector('.nav-item[data-route="audits"]').click();await ready(()=>d.querySelectorAll('#public-audit-content .audit-study').length===studies.length,'Completed study summaries did not render');
    const cards=[...d.querySelectorAll('#public-audit-content .audit-study')];
    assertCase('Actual public study summaries show measured per-variant outcomes',()=>{studies.forEach((study,i)=>{assert.equal(cards[i].querySelector('h3').textContent,study.summary.name);const variants=[...cards[i].querySelectorAll('.study-variants tbody tr')];assert.equal(variants.length,study.summary.variants.length);study.summary.variants.forEach((v,j)=>{const cells=variants[j].children;assert.equal(variants[j].dataset.variant,v.variant);assert.equal(cells[1].textContent,String(v.registered_runs));assert.equal(cells[2].textContent,`${v.successful_models} / ${v.registered_runs}`);assert.equal(cells[3].textContent,`${v.reference_reached} / ${v.reference_denominator}`);});});});
    assertCase('Reference completion cannot be inferred from baseline delivery',()=>{let references=0;studies.forEach((study,i)=>study.summary.variants.forEach((v,j)=>{const cell=cards[i].querySelectorAll('.study-variants tbody tr')[j].children[4];if(v.role==='reference_reproduction'){references++;assert.equal(cell.textContent,`${v.reference_completed_runs} / ${v.registered_runs}`);}else assert.equal(cell.textContent,'Not a reference run');}));assert.ok(references>0);assert.match(d.getElementById('public-audit-content').textContent,/exporting a baseline does not count/);assert.match(d.getElementById('public-audit-content').textContent,/Scored models/);});
    assertCase('Study scope and source downloads remain explicit',()=>{studies.forEach((study,i)=>{assert.match(cards[i].querySelector('.study-scope').textContent,/Development re-evaluation · one seed/);assert.equal(new URL(cards[i].querySelector('a.text-link').href).pathname,study.download_url);assert.ok(cards[i].querySelector('.study-limitations'));});});
    assertCase('Archived v0.15 studies cannot be mistaken for current-release accuracy evidence',()=>{cards.forEach(card=>{assert.match(card.querySelector('.historical-study').textContent,/ARCHIVED · v0.15.0/);assert.match(card.querySelector('.historical-study').textContent,/not a v0.16 accuracy result/);});});
    capture('public_studies');
  }
  d.querySelector('.nav-item[data-route="runs"]').click();await ready(()=>d.querySelectorAll('#runs-list .run-row').length>0,'History did not load');capture('experiments');
  d.getElementById('open-command').click();d.getElementById('command-filter').value='getting';d.getElementById('command-filter').dispatchEvent(new w.Event('input',{bubbles:true}));d.querySelector('#command-list button').click();capture('guide');
  w.__cesrTest.state.run.result.selected.name='<img src=x onerror="window.__unsafe=true">';w.__cesrTest.renderResult(w.__cesrTest.state.run.result);
  assertCase('User-controlled names remain inert text',()=>{assert.equal(d.querySelector('#result-heading img'),null);assert.equal(w.__unsafe,undefined);assert.match(d.getElementById('result-heading').textContent,/<img/);});
  w.__cesrTest.downloadLink(d.getElementById('download-model'),'javascript:alert(1)');
  assertCase('Non-HTTP and foreign download URLs rejected',()=>{assert.equal(d.getElementById('download-model').hasAttribute('href'),false);assert.equal(d.getElementById('download-model').hidden,true);});
  assertCase('No frontend runtime errors',()=>assert.deepEqual(errors,[]));
  const report={kind:'v16_dom_workflow_validation',uses_controlled_preference_annotation_cases:true,recorded_api_version:health.version,browser_layout_test:false,uses_recorded_real_api_receipts:true,uses_actual_backend_classification_error_analysis:true,uses_completed_public_study_summaries:studies.length>0,checks:tests.length,passed:tests,errors,requests:calls.length};
  console.log(JSON.stringify(report,null,2));
  if(privateOutput)fs.writeFileSync(path.join(privateOutput,'dom_validation.json'),JSON.stringify(report,null,2));
} finally {dom.window.close();}
