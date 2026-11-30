import catalogue from './public_catalogue_v1.json';
export const registryDigest = '2daf7b180d021d61b6ccaae91e6a744303dcf1973dc1f0464978f9e53ed255b5';
const catalog: any = catalogue;
const isObj = (x:any) => x !== null && typeof x === 'object' && !Array.isArray(x);
const keys = (x:any, a:string[]) => isObj(x) && Object.keys(x).length === a.length && a.every(k => Object.hasOwn(x,k));
const integer = (n:any,a:number,b:number) => Number.isInteger(n) && n>=a && n<=b;
const uuid = (x:any) => typeof x==='string' && /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/.test(x);

// Scan the raw JSON first, detecting duplicate keys and bounding depth and
// element counts. JSON.parse alone silently accepts duplicate property names.
export function parseStrict(text:string):any {
  let i=0, count=0;
  const ws=()=>{ while(i<text.length && /[ \n\r\t]/.test(text[i])) i++; };
  const str=()=>{ if(text[i++]!=='"') throw Error('json'); let start=i-1;
    while(i<text.length){const ch=text[i++];if(ch==='"') return JSON.parse(text.slice(start,i)); if(ch==='\\'){if(i>=text.length)throw Error('json');i++;} else if(ch.charCodeAt(0)<32)throw Error('json');}throw Error('json'); };
  const value=(depth:number):void=>{
    if(depth>8 || ++count>400)throw Error('bounds'); ws(); const c=text[i];
    if(c==='"'){str();return;}
    if(c==='{'){ i++;ws();let seen=new Set<string>();if(text[i]==='}'){i++;return;}while(true){ws();const k=str();if(seen.has(k)||seen.size>=50)throw Error('duplicate');seen.add(k);ws();if(text[i++]!==':')throw Error('json');value(depth+1);ws();const sep=text[i++];if(sep==='}')break;if(sep!==',')throw Error('json');}return;}
    if(c==='['){i++;ws();if(text[i]===']'){i++;return;}let n=0;while(true){if(++n>100)throw Error('bounds');value(depth+1);ws();const sep=text[i++];if(sep===']')break;if(sep!==',')throw Error('json');}return;}
    const m=text.slice(i).match(/^(?:true|false|null|-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?)/);if(!m)throw Error('json');i+=m[0].length;
  }; value(0);ws();if(i!==text.length)throw Error('json');return JSON.parse(text);
}
function param(value:any, rule:any):boolean {
 if(rule.kind==='fixed')return typeof value===typeof rule.value && value===rule.value;
 if(rule.kind==='categorical')return rule.values.some((v:any)=>typeof v===typeof value && v===value);
 if(typeof value!=='number'||!Number.isFinite(value)||value<rule.values[0]||value>rule.values[1])return false;
 if(rule.kind==='int') return Number.isInteger(value) && (value-rule.values[0])%rule.step===0;
 if(rule.kind==='float' && rule.step!=null){const n=(value-rule.values[0])/rule.step;return Math.abs(n-Math.round(n))<=1e-8;}
 return rule.kind==='float';
}
export function validateBatch(b:any):boolean {
 if(!keys(b,['schema','batch_id','run_token','task_token','app_version','registry_digest','feature_schema','consent_policy','data_scope','public_catalogue_id','task','input_kind','metric','split_strategy','fold_count','profile','budget_s_bin','hardware_class','intelligence_seq','trials']))return false;
 if(b.schema!==1||b.feature_schema!==1||![b.batch_id,b.run_token,b.task_token].every(uuid)||typeof b.app_version!=='string'||!/^\d{1,3}\.\d{1,3}\.\d{1,3}$/.test(b.app_version)||b.registry_digest!==registryDigest)return false;
 const pub=b.data_scope==='public_development'&&b.consent_policy===1&&catalog.public_catalogue_ids.includes(b.public_catalogue_id);
 const priv=b.data_scope==='reviewed_private_aggregate'&&b.consent_policy===2&&b.public_catalogue_id===null;
 if(!(pub||priv)||!['classification','regression'].includes(b.task)||b.input_kind!=='tabular'||!['iid','group','time'].includes(b.split_strategy))return false;
 const metrics=b.task==='classification'?['accuracy','balanced_accuracy','f1_macro','roc_auc','average_precision','log_loss','recall','precision','f2']:['rmse','mae','r2']; if(!metrics.includes(b.metric))return false;
 if(!integer(b.fold_count,2,20)||!integer(b.budget_s_bin,1,86400)||!integer(b.intelligence_seq,0,2147483647)||b.hardware_class!=='cpu_unspecified')return false;
 const p=b.profile;if(!keys(p,['rows_log2_bin','features_log2_bin','missing_bin','imbalance_bin'])||!integer(p.rows_log2_bin,0,30)||!integer(p.features_log2_bin,0,24))return false;
 if(![p.missing_bin,p.imbalance_bin].every(v=>v===null||integer(v,0,10)))return false;
 if(priv&&(b.split_strategy!=='iid'||p.rows_log2_bin<8||p.features_log2_bin<3||(b.task==='classification'&&(p.imbalance_bin===null||p.imbalance_bin<1))))return false;
 if(!Array.isArray(b.trials)||b.trials.length<1||b.trials.length>8)return false;
 const seen=new Set();for(const t of b.trials){
  if(!keys(t,['event_id','pipeline_id','params','fidelity','status','evidence_kind','folds_done','relative_quality_bin','portfolio_size','runtime_s_bin','censored'])||!uuid(t.event_id)||seen.has(t.event_id))return false;seen.add(t.event_id);
  const spec=catalog.pipelines[t.pipeline_id];if(!spec||spec.task!==b.task||spec.input_kind!==b.input_kind||!isObj(t.params)||!keys(t.params,Object.keys(spec.parameters)))return false;
  if(!Object.entries(t.params).every(([k,v])=>param(v,spec.parameters[k])))return false;
  const evidence:any={screening_cv:'screening_cv',full_cv:'full_training_cv',resource_only:'resource_only'};
  if(!Object.hasOwn(evidence,t.fidelity)||evidence[t.fidelity]!==t.evidence_kind||!['complete','pruned','timeout','memory_limit','failed','unavailable','incompatible','cancelled','interrupted'].includes(t.status)||!integer(t.folds_done,0,b.fold_count)||typeof t.censored!=='boolean')return false;
  if(t.runtime_s_bin!==null&&!integer(t.runtime_s_bin,0,86400))return false;
  if(t.relative_quality_bin!==null){if(!integer(t.relative_quality_bin,0,100)||!integer(t.portfolio_size,3,10000)||t.status!=='complete'||t.fidelity!=='full_cv'||t.folds_done!==b.fold_count)return false;}else if(t.portfolio_size!==null)return false;
  if(t.censored!==['timeout','memory_limit'].includes(t.status))return false;
 }
 return true;
}
