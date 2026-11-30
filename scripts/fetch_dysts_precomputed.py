"""Download an official trajectory for local analysis; raw data not bundled."""
from pathlib import Path
import argparse,hashlib,json
import requests
p=argparse.ArgumentParser();p.add_argument('--out',default='.data_cache/dysts/train_multivariate__pts_per_period_100__periods_12.json.gz');a=p.parse_args()
name='train_multivariate__pts_per_period_100__periods_12.json.gz'
url='https://raw.githubusercontent.com/GilpinLab/dysts_data/main/dysts_data/data/'+name
r=requests.get(url,timeout=60);r.raise_for_status();target=Path(a.out);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(r.content)
print(json.dumps(dict(path=str(target),source=url,sha256=hashlib.sha256(r.content).hexdigest()),indent=2))
