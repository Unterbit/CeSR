"""Acquire five additional reviewed OpenML development files; no remote code."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request,build_opener

from acquire_m6_openml import OpenMLRedirect,check_url,LIMIT

DATASETS=(
    dict(id=11,name='balance-scale',file_id=11,md5='76938608d472f620c170cef9c8c1fa65',
         target='class',lineage='uci.balance-scale',source='https://archive.ics.uci.edu/dataset/12/balance+scale',
         citation='Siegler, R. (1976). Balance Scale. UCI Machine Learning Repository. https://doi.org/10.24432/C5488X'),
    dict(id=41,name='glass',file_id=41,md5='d38f2d5484e30ec447bbd8b6d3354460',
         target='Type',lineage='uci.glass-identification',source='https://archive.ics.uci.edu/dataset/42/glass+identification',
         citation='German, B. (1987). Glass Identification. UCI Machine Learning Repository. https://doi.org/10.24432/C5WW2P'),
    dict(id=59,name='ionosphere',file_id=59,md5='23dd3c8b5693e2848901fd1a0248ef42',
         target='class',lineage='uci.ionosphere',source='https://archive.ics.uci.edu/dataset/52/ionosphere',
         citation='Sigillito, V. et al. (1989). Ionosphere. UCI Machine Learning Repository. https://doi.org/10.24432/C5W01B'),
    dict(id=1462,name='banknote-authentication',file_id=1586223,md5='baa2dc5b745775a943ebeb9c276401f8',
         target='Class',lineage='uci.banknote-authentication',source='https://archive.ics.uci.edu/dataset/267/banknote+authentication',
         citation='Lohweg, V. (2012). Banknote Authentication. UCI Machine Learning Repository. https://doi.org/10.24432/C55P57'),
    dict(id=1494,name='qsar-biodeg',file_id=1592286,md5='a2c189cd65511103fa540d7186155c24',
         target='Class',lineage='uci.qsar-biodegradation',source='https://archive.ics.uci.edu/dataset/254/qsar+biodegradation',
         citation='Mansouri, K. et al. (2013). QSAR biodegradation. UCI Machine Learning Repository. https://doi.org/10.24432/C5H60M'),
)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    opener=build_opener(OpenMLRedirect());records=[]
    for item in DATASETS:
        url=f"https://openml.org/data/v1/download/{item['file_id']}/{item['name']}.arff"
        check_url(url)
        with opener.open(Request(url,headers={'User-Agent':'CeSR-development-seed/1.0'}),timeout=30) as response:
            check_url(response.geturl());data=response.read(LIMIT+1);final_url=response.geturl()
        if len(data)>LIMIT or hashlib.md5(data).hexdigest()!=item['md5']:
            raise ValueError(f"OpenML download size or published checksum mismatch: {item['id']}")
        path=args.out/f"openml_{item['id']}.arff";path.write_bytes(data)
        records.append({**item,'version':1,'url':url,'final_url':final_url,'file':path.name,
            'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'openml_license':'Public',
            'original_license':'CC BY 4.0','license_url':'https://creativecommons.org/licenses/by/4.0/',
            'role':'meta_train','task':'classification','metric':'accuracy','split':'iid','input_kind':'tabular',
            'evaluation':'training CV only; related variants must be excluded from future independent evaluation'})
    manifest={'format':1,'purpose':'local M6 development only','datasets':records,
              'warning':'Declared lineages and row independence are not proven; no independent-performance claim.'}
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(json.dumps({'datasets':len(records),'bytes':sum(r['bytes'] for r in records),
                      'manifest':str(args.out/'manifest.json')}))


if __name__=='__main__':main()
