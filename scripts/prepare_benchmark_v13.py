"""Materialize a prespecified fresh suite from the exact publication archives.

Only TRAIN files go into benchmark_data/v13_fresh_train. TEST files are kept in
benchmark_holdout/v13_fresh and are never parsed by this acquisition program.
Archive-member CRC and SHA256 are recorded; no resplitting or relabeling occurs.
"""
from pathlib import Path
import concurrent.futures,hashlib,io,json,struct,subprocess,time,zipfile,zlib
import pandas as pd
import requests
ROOT=Path(__file__).resolve().parents[1]
SOURCES=ROOT/'reports/v13_fresh/sources'
CLASSIFICATION=['ECGFiveDays','SwedishLeaf','CricketX','SonyAIBORobotSurface2','Meat']
REGRESSION=['WindTurbinePower','NaturalGasPricesSentiment']
KEY='CeSR-v0.13-fresh-suite-2026-11-17'
EXCLUDED=['ECG200','GunPoint','TwoLeadECG','ItalyPowerDemand','Earthquakes','Coffee','Trace','Ham','Herring','Beef','Wine','FloodModeling1','FloodModeling2','Covid3Month']
ARCHIVES={
 'classification':{'doi':'10.5281/zenodo.11198697','url':'https://zenodo.org/api/records/11198697/files/UCR%20Archive%202018.zip/content','size':304078648},
 'regression':{'doi':'10.5281/zenodo.11236865','url':'https://zenodo.org/api/records/11236865/files/TSER%20Archive%20Datasets%202024.zip/content','size':898987542},
}


class RemoteRangeFile(io.RawIOBase):
 def __init__(self,url,size):self.url=url;self.size=size;self.pos=0;self.downloaded=0
 def readable(self):return True
 def seekable(self):return True
 def tell(self):return self.pos
 def seek(self,off,whence=0):self.pos=off if whence==0 else self.pos+off if whence==1 else self.size+off;return self.pos
 def read(self,n=-1):
  n=min(self.size-self.pos,self.size-self.pos if n<0 else n)
  if not n:return b''
  if n>20_000_000:raise ValueError('Archive member/range exceeds preset transfer bound')
  for attempt in range(5):
   try:
    r=requests.get(self.url,headers={'Range':f'bytes={self.pos}-{self.pos+n-1}'},timeout=60)
    if r.status_code==206:break
   except requests.RequestException:
    if attempt==4:raise
   if attempt<4:time.sleep(2*(attempt+1))
  if r.status_code!=206:raise RuntimeError(f'Archive range transfer failed: {r.status_code}')
  b=r.content
  if len(b)!=n:raise ValueError('Archive range byte count mismatch')
  self.pos+=n;self.downloaded+=n;return b


def acquire(task,names):
 spec=ARCHIVES[task];remote=RemoteRangeFile(spec['url'],spec['size'])
 with zipfile.ZipFile(remote) as z:
  infos=[i for i in z.infolist() if Path(i.filename).parent.name in names and Path(i.filename).name in [f'{Path(i.filename).parent.name}_TRAIN.ts',f'{Path(i.filename).parent.name}_TEST.ts']]
 if len(infos)!=2*len(names):raise ValueError(('Expected exactly two archive members per dataset',len(infos)))
 original_offsets={i.filename:i.header_offset for i in infos}
 def get(info):
  rf=RemoteRangeFile(spec['url'],spec['size']);rf.seek(info.header_offset);header=rf.read(30)
  name_length,extra_length=struct.unpack_from('<HH',header,26);rf.seek(info.header_offset)
  body=rf.read(30+name_length+extra_length+info.compress_size+(24 if info.flag_bits&8 else 0))
  return info,body
 mini=SOURCES/f'{task}_original_archive_members.zip'
 if not mini.exists():
  with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:records=list(pool.map(get,infos))
  with zipfile.ZipFile(mini,'w') as z:
   for info,body in records:
    info.header_offset=z.fp.tell();z.fp.write(body);z.filelist.append(info);z.NameToInfo[info.filename]=info
   z.start_dir=z.fp.tell()
 temporary=SOURCES/f'{task}_extracted'
 subprocess.run(['unzip','-o','-q',str(mini),'-d',str(temporary)],check=True)
 out=[]
 for info in infos:
  n=Path(info.filename).parent.name;filename=Path(info.filename).name;split='TRAIN' if filename.endswith('_TRAIN.ts') else 'TEST'
  blob=(temporary/info.filename).read_bytes()
  if len(blob)!=info.file_size or zlib.crc32(blob)!=info.CRC:raise ValueError('Original archive member size/CRC mismatch: '+info.filename)
  target=ROOT/('benchmark_data/v13_fresh_train' if split=='TRAIN' else 'benchmark_holdout/v13_fresh')/n/filename
  target.parent.mkdir(parents=True,exist_ok=True)
  if target.exists() and target.read_bytes()!=blob:raise ValueError(f'Existing source bytes differ: {target}')
  target.write_bytes(blob)
  out.append({'dataset':n,'task':task,'split':split,'path':str(target.relative_to(ROOT)),'archive_doi':spec['doi'],'archive_url':spec['url'],
   'archive_member':info.filename,'original_archive_header_offset':original_offsets[info.filename],
   'archive_member_crc32':f'{info.CRC:08x}','crc_verified':True,'bytes':len(blob),'sha256':hashlib.sha256(blob).hexdigest(),
   'exact_publication_source':'Extracted directly from the publication-linked original archive; no mirror or conversion used.'})
 # Remove extracted duplicates, especially TEST files, so only the explicit
 # holdout path contains readable test examples outside the source mini ZIP.
 import shutil
 shutil.rmtree(temporary)
 return out


def main():
 SOURCES.mkdir(parents=True,exist_ok=True)
 rows=[]
 for task,names in [('classification',CLASSIFICATION),('regression',REGRESSION)]:
  cache=SOURCES/f'{task}_data_provenance.json'
  acquired=json.loads(cache.read_text()) if cache.exists() else acquire(task,names)
  cache.write_text(json.dumps(acquired,indent=2)+'\n')
  rows.extend(acquired);print(json.dumps({'acquired':task,'datasets':names,'test_examples_parsed':False}),flush=True)
 (SOURCES/'data_provenance.json').write_text(json.dumps({'acquired_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'files':rows,'test_policy':'TEST bytes only copied/hashed; not parsed or scored during acquisition.'},indent=2)+'\n')
 sys_path=str(ROOT)
 import sys
 sys.path.insert(0,sys_path)
 from paretosignal.blind_search import read_data
 import numpy as np
 ucr=pd.read_csv(ROOT/'reports/v12_analysis/sources/ucr_summary.csv');ucr.columns=ucr.columns.str.strip()
 datasets=[]
 for task,names in [('classification',CLASSIFICATION),('regression',REGRESSION)]:
  for name in names:
   source={r['split']:r for r in rows if r['dataset']==name};X,y,_,features=read_data(ROOT/source['TRAIN']['path'])
   if not np.isfinite(X).all():raise ValueError('Nonfinite training features violate the predeclared eligibility rule')
   rec={'name':name,'task':task,'role':'fresh_public_benchmark_for_v13','n_train':len(y),'n_features':X.shape[1],'train':source['TRAIN'],'test':source['TEST']}
   if task=='classification':
    meta=ucr[ucr.Name==name].iloc[0];rec.update(domain=meta.Type,n_test=int(meta.Test),n_classes=int(meta.Class),train_classes={str(k):int(v) for k,v in zip(*np.unique(y,return_counts=True))},selection_hash=hashlib.sha256((KEY+'|'+name).encode()).hexdigest())
   else:
    y=y.astype(float);rec.update(n_test=256 if name=='WindTurbinePower' else 28,domain='Energy monitoring' if name=='WindTurbinePower' else 'Sentiment analysis',target_min_train=float(y.min()),target_max_train=float(y.max()))
   datasets.append(rec)
 plan={'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'datasets':datasets,'seed':42,'folds':5,'repeats':1,'v13_inner_folds':3,
  'classification_versions':['v11','v12','v13'],'regression_versions':['v12','v13'],
  'selection_rule':{'classification':'First SHA256-ranked eligible dataset per ECG/Image/Motion/Sensor/Spectro domain, using the fixed key below; all40 publication-method row availability required.','hash_key':KEY,'train_bounds':[20,650],'test_bounds':[50,1500],'length_bounds':[20,512],'class_bounds':[2,20],
   'regression':'Complete fixed-length univariate data in distinct domains; train<=650 and length<=512; exclude all Flood and Covid families; minimum test25. The two approved tasks cover energy monitoring and sentiment.',
   'excluded_names':EXCLUDED,'excluded_families':['GunPoint*','FloodModeling*','Covid*'],'no_selection_by_published_score_or_CeSR_test_score':True},
  'validation_policy':'Primary seed42 only on fresh data; five outer folds, one repeat, same baseline folds; v13 uses3 inner folds. Official test partitions retained. All model selection uses TRAIN only.',
  'evaluation_policy':'Evaluate frozen selected estimators only, after engine-code snapshots and explicit test gate. No post-test selection or score-based dataset substitution. No fresh candidate-oracle audit.',
  'independence_scope':'Locally unused datasets according to recorded artifacts; public globally. No claim of independent subjects/sites beyond the published split.'}
 p=ROOT/'reports/v13_fresh/study_plan.json'
 if p.exists():
  if json.loads(p.read_text())['datasets']!=datasets:raise ValueError('Refuse to replace an incompatible study plan')
 else:p.write_text(json.dumps(plan,indent=2)+'\n')
 print(json.dumps({'study_plan':str(p),'datasets':[{k:r[k] for k in ['name','task','n_train','n_test','n_features']} for r in datasets]},indent=2),flush=True)

if __name__=='__main__':main()
