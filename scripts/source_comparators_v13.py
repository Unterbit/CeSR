"""Attach prespecified published comparator values after the model roster freeze.

Only source CSV column 0 is used: the original fixed TRAIN/TEST split. The
highest classification accuracy / lowest regression RMSE among the archived
paper's methods is the strict primary comparator, not a claim of global SOTA.
"""
from pathlib import Path
import hashlib,json,time
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/v13_fresh'
SOURCE=ROOT/'reports/v12_analysis/sources'


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
 if not (OUT/'frozen_engines/v13.json').exists():raise RuntimeError('Do not expose fresh publication scores until v13 source is frozen')
 plan=json.loads((OUT/'study_plan.json').read_text());class_manifest=json.loads((SOURCE/'published_bakeoff2024_manifest.json').read_text());reg_manifest=json.loads((SOURCE/'published_tser2024_manifest.json').read_text())
 records=[]
 for rec in plan['datasets']:
  task=rec['task'];name=rec['name'];entries=[]
  manifest=[x for x in class_manifest if x['metric']=='accuracy'] if task=='classification' else reg_manifest
  for meta in manifest:
   p=SOURCE/meta['relative_path']
   if digest(p)!=meta['sha256']:raise ValueError('Published table changed: '+str(p))
   table=pd.read_csv(p,index_col=0)
   if name not in table.index:continue
   value=float(table.loc[name,'0'])
   entries.append({'model':meta['model'],'value':value,'metric':meta['metric'],'score_column':'0',
      'relative_path':str(p.relative_to(ROOT)),'sha256':meta['sha256'],'source_commit':meta['source_commit'],'url':meta['immutable_url'],
      'figure_priority':next((k for k in [8,7,6] if f'figure_{k}' in meta['relative_path']),0)})
  if task=='regression':
   chosen={}
   for e in sorted(entries,key=lambda r:r['figure_priority']):chosen[e['model']]=e
  else:chosen={e['model']:e for e in entries}
  expected=40 if task=='classification' else 21
  if len(chosen)!=expected:raise ValueError(f'{name}: expected {expected} published methods, got {len(chosen)}')
  values={m:r['value'] for m,r in chosen.items()};best=(max if task=='classification' else min)(values.values())
  records.append({'name':name,'task':task,'metric':'accuracy' if task=='classification' else 'rmse',
     'published_value':best,'published_models':sorted(m for m,v in values.items() if v==best),'published_method_count':len(chosen),
     'published_methods':values,'source_tables':entries,'exact_publication_archive_doi':rec['train']['archive_doi'],
     'train_sha256':rec['train']['sha256'],'test_sha256':rec['test']['sha256'],
     'paper_doi':'10.1007/s10618-024-01022-1' if task=='classification' else '10.1007/s10618-024-01027-w',
     'source_rule':'All40 classification methods, or all21 regression method families; for duplicated regression methods use figure8, then7, then6. Column0 only.',
     'comparison_limit':'Published point reference on exact same archive split; published per-row predictions/training repetitions are not available here, so no paired significance or equivalence claim against this point.'})
 result={'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'v13_engine_snapshot_sha256':digest(OUT/'frozen_engines/v13.json'),
   'datasets':records,'publication_selection_rule_fixed_before_scores':'Best across all archived2024 methods. Dataset identities were fixed by training-size/domain/hash eligibility before reading their scores.'}
 (OUT/'sources/published_comparators.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 print(json.dumps({'datasets':len(records),'classification_method_count':40,'regression_method_count':21,'output':str(OUT/'sources/published_comparators.json')}))

if __name__=='__main__':main()
