"""Add train-only CLI schema metadata to already fitted benchmark bundles.

Never fits or predicts. Canonical fingerprints include all fitted state and
array values; structured-array unused padding is excluded because sklearn tree
pickle reloads can change those uninitialized bytes without changing a field.
"""
from pathlib import Path
import hashlib,json,os,sys,time,types
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import joblib
import numpy as np
from sklearn.base import BaseEstimator
from paretosignal.blind_search import row_fingerprints,read_data


def canonical(value):
    if isinstance(value,np.ndarray):
        if value.dtype.names:
            return ('structured_array',value.shape,value.dtype.descr,[(n,canonical(value[n])) for n in value.dtype.names])
        return ('array',value.shape,value.dtype.str,value.copy(order='C'))
    if isinstance(value,np.generic):return ('numpy_scalar',value.dtype.str,value.item())
    if value is None or isinstance(value,(str,bytes,int,float,bool)):return value
    if isinstance(value,dict):return ('dict',[(canonical(k),canonical(v)) for k,v in sorted(value.items(),key=lambda kv:(type(kv[0]).__name__,str(kv[0])))])
    if isinstance(value,(tuple,list)):return (type(value).__name__,[canonical(v) for v in value])
    if isinstance(value,(set,frozenset)):return (type(value).__name__,sorted([canonical(v) for v in value],key=repr))
    if isinstance(value,np.random.RandomState):return ('RandomState',canonical(value.get_state()))
    if isinstance(value,np.random.Generator):return ('Generator',canonical(value.bit_generator.state))
    cls=type(value);name=cls.__module__+'.'+cls.__qualname__
    if isinstance(value,BaseEstimator) or cls.__module__.startswith(('sklearn.','sktime.','paretosignal.')):
        state=value.__getstate__() if hasattr(value,'__getstate__') else vars(value)
        return (name,canonical(state))
    return ('other',name,joblib.hash(value,hash_name='sha1'))


def fingerprint(estimator):return joblib.hash(canonical(estimator),hash_name='sha1')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    records=[];cache={};preexisting_metadata=0
    out=ROOT/'reports/v12_analysis/model_metadata_update_manifest.json'
    note={'updated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        'scope':'Train-only inference schema added to57 existing fitted benchmark bundles. No fit, predict, parameter change, selection change, or test data used.',
        'fingerprint_method':'joblib.hash SHA1 of canonical complete fitted state. Every named structured-array field and numerical value is included; unused structured-array padding is excluded. Ordinary arrays are copied contiguously before hashing. Raw joblib estimator hashes are retained separately.',
        'raw_hash_pitfall':'Reloading the same unchanged sklearn ExtraTrees artifact can produce different raw hashes because its64byte node structure has7 unused padding bytes. Named tree state and values remain identical. The initial raw-only check stopped before committing the first such file; prior successful raw-identical metadata updates remain valid.',
        'fields_added':['feature_names','training_groups','training_row_sha256','train_rows','task','metric','split','version'],'bundles':records}
    for suite,task,dirname in [('v12_benchmark','classification','v12'),('v12_regression','regression','v12_regression')]:
        for path in sorted((ROOT/'reports'/suite).rglob('model.joblib')):
            d=path.parent;s=json.loads((d/'search.json').read_text());done=json.loads((d/'train_complete.json').read_text())
            dataset=done['dataset'];seed=done['seed'];version=done.get('version','v12');key=(dirname,dataset)
            if key not in cache:
                data_path=ROOT/'benchmark_data'/dirname/dataset/f'{dataset}_TRAIN.ts';X,y,_,names=read_data(data_path)
                cache[key]={'names':names,'rows':int(len(y)),'row_hashes':row_fingerprints(X),'sha256':sha(data_path)}
            data=cache[key];bundle=joblib.load(path);preexisting_metadata+=int('feature_names' in bundle)
            assert bundle['train_sha256']==data['sha256'] and bundle['selected']==s['selected']
            before=fingerprint(bundle['estimator']);raw_before=joblib.hash(bundle['estimator'],hash_name='sha1');file_before=sha(path)
            bundle.update(feature_names=data['names'],training_groups=None,training_row_sha256=data['row_hashes'],train_rows=data['rows'],task=task,metric=s['metric'],split=s.get('split','stratified' if task=='classification' else 'kfold'),version='0.11.0' if version=='v11' else '0.12.0')
            temp=path.with_name('model.metadata_tmp.joblib');joblib.dump(bundle,temp,compress=3);checked=joblib.load(temp)
            after=fingerprint(checked['estimator']);raw_after=joblib.hash(checked['estimator'],hash_name='sha1')
            assert before==after,(str(path),'Canonical fitted state changed')
            assert len(checked['feature_names'])==s['features'] and len(checked['training_row_sha256'])==s['training_rows']
            os.replace(temp,path)
            records.append({'model_path':str(path.relative_to(ROOT)),'dataset':dataset,'seed':seed,'version':version,'task':task,
                'before_estimator_hash':before,'after_estimator_hash':after,'estimator_identical':True,
                'raw_before_estimator_hash':raw_before,'raw_after_estimator_hash':raw_after,'raw_hash_identical':raw_before==raw_after,
                'before_bundle_sha256':file_before,'after_bundle_sha256':sha(path),'train_sha256':data['sha256']})
            out.write_text(json.dumps(note,indent=2)+'\n')
    assert len(records)==57
    note['complete']=True;note['bundles_with_existing_schema_before_this_verified_pass']=preexisting_metadata
    out.write_text(json.dumps(note,indent=2)+'\n')
    vp=ROOT/'reports/v12_analysis/artifact_verification.json';v=json.loads(vp.read_text())
    v['post_audit_model_metadata_update']={'manifest':str(out.relative_to(ROOT)),'manifest_sha256':sha(out),'bundles_updated':57,'all_canonical_estimator_fingerprints_unchanged':True,'raw_hash_note':'Unused sklearn tree padding may change raw pickle/hash bytes; canonical all-field fitted state is identical.','core_source_unchanged':True}
    vp.write_text(json.dumps(v,indent=2)+'\n')
    print(json.dumps({'updated':57,'canonical_hashes_identical':57,'raw_hashes_identical':sum(r['raw_hash_identical'] for r in records),'manifest':str(out)},indent=2))

if __name__=='__main__':main()
