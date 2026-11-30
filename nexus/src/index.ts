import {parseStrict, validateBatch, registryDigest} from './contracts';

type Env = {DB:any};
const respond = (code:number,body:any,headers:Record<string,string>={}) => new Response(JSON.stringify(body),{status:code,headers:{'content-type':'application/json; charset=utf-8','cache-control':'no-store',...headers}});
const err=(code:number,name:string,headers:Record<string,string>={})=>respond(code,{error:name},headers);
const id=(v:any)=>typeof v==='string'&&/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/.test(v);
const sameKeys=(o:any,keys:string[])=>o!==null&&typeof o==='object'&&!Array.isArray(o)&&Object.keys(o).length===keys.length&&keys.every(x=>Object.hasOwn(o,x));
async function sha(bytes:Uint8Array){return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new Uint8Array(bytes).buffer))).map(v=>v.toString(16).padStart(2,'0')).join('');}
function canonical(v:any):string {if(Array.isArray(v))return '['+v.map(canonical).join(',')+']'; if(v!==null&&typeof v==='object')return '{'+Object.keys(v).sort().map(k=>JSON.stringify(k)+':'+canonical(v[k])).join(',')+'}';return JSON.stringify(v);}
async function body(req:Request, withSize=false){
 if(!(req.headers.get('content-type')||'').toLowerCase().match(/^application\/json(?:\s*;\s*charset=utf-8)?$/))throw [415,'unsupported_media_type'];
 if(req.headers.has('content-encoding'))throw [415,'unsupported_media_type'];
 const reader=req.body?.getReader();if(!reader)throw [400,'invalid_request'];
 let length=0;const chunks:Uint8Array[]=[];while(true){const {done,value}=await reader.read();if(done)break;length+=value.length;if(length>32768){await reader.cancel();throw [413,'too_large'];}chunks.push(value);}
 const data=new Uint8Array(length);let n=0;for(const c of chunks){data.set(c,n);n+=c.length;}
 try {const parsed=parseStrict(new TextDecoder('utf-8',{fatal:true}).decode(data));return withSize?{value:parsed,bytes:length}:parsed;}catch{throw [400,'invalid_request'];}
}
async function auth(req:Request,env:Env){
 const match=(req.headers.get('authorization')||'').match(/^Bearer ([A-Za-z0-9_-]{43})$/);if(!match)return null;
 const hash=await sha(new TextEncoder().encode(match[1]));
 return await env.DB.prepare("SELECT installation_id,role,tier,active,withdrawal_only FROM installations WHERE token_hash=? AND (active=1 OR withdrawal_only=1) AND (expires_at IS NULL OR expires_at > ?)").bind(hash,new Date().toISOString()).first();
}
async function watermark(env:Env){
 const state=await env.DB.prepare('SELECT privacy_epoch,eligibility_epoch,accepting FROM service_state WHERE singleton=1').first();
 const w=await env.DB.prepare('SELECT coalesce(max(change_seq),0) AS change_seq FROM changes').first();
 const b=await env.DB.prepare('SELECT coalesce(max(seq),0) AS batch_seq FROM batches').first();
 if(!state||!w||!b)throw Error('db');return {...state,...w,...b};
}
async function dispatch(req:Request,env:Env):Promise<Response>{
 const url=new URL(req.url),path=url.pathname,method=req.method;
 if(path==='/v1/health' && method==='GET')return respond(200,{schema:1,status:'ok'});
 if(path==='/v1/capabilities' && method==='GET')return respond(200,{protocol:1,max_bytes:32768,max_trials:8,registry_digest:registryDigest});
 const user=await auth(req,env);if(!user)return err(401,'unauthenticated');
 const uid=user.installation_id,now=new Date().toISOString();
 if(!user.active && !(user.withdrawal_only && ((path==='/v1/withdrawals'&&method==='POST') || (path.startsWith('/v1/withdrawals/')&&method==='GET'))))return err(401,'unauthenticated');
 if(path==='/v1/contributions' && method==='POST'){
   if(user.role!=='contributor')return err(403,'forbidden');
   // Charge authenticated attempts atomically, including malformed bodies.
   const attempt=await env.DB.prepare(`INSERT INTO daily_quota(installation_id,utc_day,accepted_batches,used_bytes,request_attempts) VALUES(?,?,0,0,1)
     ON CONFLICT(installation_id,utc_day) DO UPDATE SET request_attempts=request_attempts+1 WHERE request_attempts<500 RETURNING request_attempts`).bind(uid,now.slice(0,10)).first();
   if(!attempt)return err(429,'rate_limited',{'Retry-After':'3600'});
   const parsed=await body(req,true),data=parsed.value,bodyBytes=parsed.bytes;if(!validateBatch(data))return err(422,'invalid_schema');
   if(!['public_dev','academic'].includes(user.tier) || (data.data_scope==='reviewed_private_aggregate' && user.tier!=='academic'))return err(403,'forbidden');
   const digest=await sha(new TextEncoder().encode(canonical(data)));
   let existing=await env.DB.prepare('SELECT receipt_id,digest,status,seq FROM batches WHERE installation_id=? AND batch_id=?').bind(uid,data.batch_id).first();
   if(existing){if(existing.digest!==digest)return err(409,'id_conflict');return respond(200,{batch_id:data.batch_id,receipt_id:existing.receipt_id,status:existing.status,seq:existing.seq,schema:1});}
   const receipt=crypto.randomUUID();
   await env.DB.prepare(`INSERT OR IGNORE INTO batches(installation_id,batch_id,task_token,run_token,receipt_id,digest,schema_version,status,source_tier,trial_count,payload_json,received_at,payload_bytes)
   SELECT ?,?,?,?,?,?,1,'quarantined',?,?,?,?,? WHERE (SELECT accepting FROM service_state WHERE singleton=1)=1
   AND coalesce((SELECT accepted_batches FROM daily_quota WHERE installation_id=? AND utc_day=?),0)<100
   AND coalesce((SELECT used_bytes FROM daily_quota WHERE installation_id=? AND utc_day=?),0)+?<=3145728
   AND (SELECT live_payload_bytes+?<=payload_limit_bytes FROM service_state WHERE singleton=1)
   AND NOT EXISTS(SELECT 1 FROM tombstones WHERE installation_id=? AND ((kind='all') OR (kind='task' AND token=?) OR (kind='run' AND token=?) OR (kind='batch' AND token=?)))`).bind(uid,data.batch_id,data.task_token,data.run_token,receipt,digest,user.tier,data.trials.length,canonical(data),now,bodyBytes,uid,now.slice(0,10),uid,now.slice(0,10),bodyBytes,bodyBytes,uid,data.task_token,data.run_token,data.batch_id).run();
   existing=await env.DB.prepare('SELECT receipt_id,digest,status,seq FROM batches WHERE installation_id=? AND batch_id=?').bind(uid,data.batch_id).first();
   if(!existing){
     const blocked=await env.DB.prepare("SELECT 1 FROM tombstones WHERE installation_id=? AND (kind='all' OR (kind='task' AND token=?) OR (kind='run' AND token=?) OR (kind='batch' AND token=?)) LIMIT 1").bind(uid,data.task_token,data.run_token,data.batch_id).first();
     if(blocked)return err(403,'forbidden');
     const state=await env.DB.prepare('SELECT accepting,live_payload_bytes,payload_limit_bytes FROM service_state WHERE singleton=1').first();return state?.accepting && state.live_payload_bytes+bodyBytes<=state.payload_limit_bytes?err(429,'rate_limited',{'Retry-After':'3600'}):err(503,'temporarily_unavailable',{'Retry-After':'300'});}

   if(existing.digest!==digest)return err(409,'id_conflict');
   return respond(200,{batch_id:data.batch_id,receipt_id:existing.receipt_id,status:existing.status,seq:existing.seq,schema:1});
 }
 if(path.startsWith('/v1/contributions/') && method==='GET'){
   if(user.role!=='contributor')return err(403,'forbidden');const bid=path.split('/').pop();if(!id(bid))return err(404,'not_found');
   const item=await env.DB.prepare('SELECT batch_id,receipt_id,status,seq FROM batches WHERE installation_id=? AND batch_id=?').bind(uid,bid).first();return item?respond(200,{...item,schema:1}):err(404,'not_found');
 }
 if(path==='/v1/operator/moderate' && method==='POST'){
   if(user.role!=='operator')return err(403,'forbidden');const d=await body(req);
   if(!sameKeys(d,['installation_id','batch_id','status','reason'])||!id(d.installation_id)||!id(d.batch_id)||!['accepted','rejected'].includes(d.status)||!['reviewed','invalid','duplicate'].includes(d.reason))return err(422,'invalid_schema');
   const eventId=crypto.randomUUID();
   const result=await env.DB.batch([
     env.DB.prepare("INSERT INTO moderation_events SELECT ?,?,?,?,?,?,? WHERE EXISTS (SELECT 1 FROM batches WHERE installation_id=? AND batch_id=? AND status='quarantined')").bind(eventId,uid,d.installation_id,d.batch_id,d.status,d.reason,now,d.installation_id,d.batch_id),
     env.DB.prepare("UPDATE batches SET status=? WHERE installation_id=? AND batch_id=? AND status='quarantined' AND EXISTS (SELECT 1 FROM moderation_events WHERE event_id=?)").bind(d.status,d.installation_id,d.batch_id,eventId)
   ]);
   return result[0].meta.changes>0?respond(200,{status:d.status}):err(404,'not_found');
 }
 if(path==='/v1/operator/maintenance' && method==='POST'){
   if(user.role!=='operator')return err(403,'forbidden');const d=await body(req);
   if(!sameKeys(d,['action','limit'])||!['pause','resume','purge_expired'].includes(d.action)||!Number.isInteger(d.limit)||d.limit<1||d.limit>20)return err(422,'invalid_schema');
   const eventId=crypto.randomUUID();let action;
   if(d.action==='purge_expired'){
     const cutoff=new Date(Date.now()-90*86400*1000).toISOString();
     action=env.DB.prepare("UPDATE batches SET status='withdrawn',payload_json=NULL WHERE seq IN (SELECT seq FROM batches WHERE status IN ('accepted','rejected','quarantined') AND received_at<? ORDER BY received_at,seq LIMIT ?) RETURNING seq").bind(cutoff,d.limit);
   }else action=env.DB.prepare('UPDATE service_state SET accepting=? WHERE singleton=1 RETURNING singleton').bind(d.action==='resume'?1:0);
   const result=await env.DB.batch([action,env.DB.prepare('INSERT INTO maintenance_events VALUES(?,?,?,changes(),?)').bind(eventId,uid,d.action,now)]);
   if(!result[0].success||!result[1].success)throw Error('maintenance');
   return respond(200,{action:d.action,affected:result[0].results.length});
 }
 if(path==='/v1/operator/status'&&method==='GET'){
   if(user.role!=='operator')return err(403,'forbidden');
   const state=await env.DB.prepare('SELECT accepting,live_payload_bytes,payload_limit_bytes,privacy_epoch,eligibility_epoch FROM service_state WHERE singleton=1').first();
   return state?respond(200,state):err(503,'temporarily_unavailable');
 }
 if(path==='/v1/withdrawals' && method==='POST'){
   if(user.role!=='contributor')return err(403,'forbidden');const d=await body(req);
   if(!sameKeys(d,['request_id','scope','token'])||!id(d.request_id)||!['batch','run','task','all'].includes(d.scope)||(d.scope==='all'?d.token!=='all':!id(d.token)))return err(422,'invalid_schema');
   const scope=canonical({scope:d.scope,token:d.token});const prior=await env.DB.prepare('SELECT scope_json,status FROM withdrawals WHERE installation_id=? AND request_id=?').bind(uid,d.request_id).first();
   if(prior)return prior.scope_json===scope?respond(200,{request_id:d.request_id,status:prior.status}):err(409,'id_conflict');
   if(!user.active)return err(403,'forbidden');
   const stmt=[env.DB.prepare("INSERT INTO withdrawals VALUES(?,?,?,'complete',?)").bind(uid,d.request_id,scope,now),
     env.DB.prepare('INSERT OR IGNORE INTO tombstones VALUES(?,?,?)').bind(uid,d.scope,d.token),
     env.DB.prepare("UPDATE batches SET status='withdrawn',payload_json=NULL WHERE installation_id=? AND status!='withdrawn' AND (?='all' OR (?='task' AND task_token=?) OR (?='run' AND run_token=?) OR (?='batch' AND batch_id=?))").bind(uid,d.scope,d.scope,d.token,d.scope,d.token,d.scope,d.token)];
   if(d.scope==='all')stmt.push(env.DB.prepare('UPDATE installations SET active=0,withdrawal_only=1 WHERE installation_id=?').bind(uid));
   await env.DB.batch(stmt);return respond(200,{request_id:d.request_id,status:'complete'});
 }
 if(path.startsWith('/v1/withdrawals/') && method==='GET'){
   if(user.role!=='contributor')return err(403,'forbidden');const rid=path.split('/').pop();if(!id(rid))return err(404,'not_found');
   const item=await env.DB.prepare('SELECT request_id,status FROM withdrawals WHERE installation_id=? AND request_id=?').bind(uid,rid).first();return item?respond(200,item):err(404,'not_found');
 }
 if(path==='/v1/forge/watermark'&&method==='GET'){if(user.role!=='forge_reader')return err(403,'forbidden');return respond(200,await watermark(env));}
 if(path==='/v1/forge/export'&&method==='GET'){
   if(user.role!=='forge_reader')return err(403,'forbidden');const before=await watermark(env);
   const digits=(x:string|null)=>x!==null&&/^\d{1,15}$/.test(x)?Number(x):NaN;
   const through=digits(url.searchParams.get('through_seq')),after=digits(url.searchParams.get('after_seq')),epoch=digits(url.searchParams.get('eligibility_epoch')),limit=digits(url.searchParams.get('limit'));
   if(!Number.isSafeInteger(through)||!Number.isSafeInteger(after)||!Number.isSafeInteger(epoch)||!Number.isSafeInteger(limit)||limit<1||limit>20||after>through||through>before.batch_seq)return err(400,'invalid_request');
   if(epoch!==before.eligibility_epoch)return err(409,'snapshot_changed');
   const records=await env.DB.prepare("SELECT seq,installation_id,batch_id,source_tier,payload_json FROM batches WHERE status='accepted' AND seq>? AND seq<=? ORDER BY seq LIMIT ?").bind(after,through,limit).all();
   const afterState=await watermark(env);if(afterState.eligibility_epoch!==epoch)return err(409,'snapshot_changed');
   return respond(200,{eligibility_epoch:epoch,through_seq:through,records:records.results.map((x:any)=>({seq:x.seq,installation_id:x.installation_id,batch_id:x.batch_id,source_tier:x.source_tier,payload:JSON.parse(x.payload_json)}))});
 }
 return err(404,'not_found');
}
export default {async fetch(req:Request,env:Env){try{return await dispatch(req,env);}catch(e:any){if(Array.isArray(e))return err(e[0],e[1]);return err(503,'temporarily_unavailable',{'Retry-After':'30'});}}};
