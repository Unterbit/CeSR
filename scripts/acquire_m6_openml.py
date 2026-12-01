"""Acquire three pre-reviewed OpenML development datasets; never execute remote code."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener


# The UCI citations and licenses describe the corresponding original datasets;
# OpenML labels these specific copies "Public". Variants share one lineage.
DATASETS = (
    dict(id=61, name='iris', file_id=61, md5='ad484452702105cbf3d30f8deaba39a9',
         target='class', lineage='uci.iris', source='https://archive.ics.uci.edu/dataset/53/iris',
         citation='Fisher, R. (1936). Iris. UCI Machine Learning Repository. https://doi.org/10.24432/C56C76'),
    dict(id=187, name='wine', file_id=3624, md5='08d4b124160b36215c9d0e3605598caa',
         target='class', lineage='uci.wine-recognition', source='https://archive.ics.uci.edu/dataset/109/wine',
         citation='Aeberhard, S. & Forina, M. (1992). Wine. UCI Machine Learning Repository. https://doi.org/10.24432/C5PC7J'),
    dict(id=1499, name='seeds', file_id=1592291, md5='e997c7fed8ca4ba9333e89b25ba8f695',
         target='Class', lineage='uci.wheat-seeds', source='https://archive.ics.uci.edu/dataset/236/seeds',
         citation='Charytanowicz, M. et al. (2010). Seeds. UCI Machine Learning Repository. https://doi.org/10.24432/C5H30K'),
)
LIMIT = 1024 * 1024
HOSTS = {'openml.org', 'www.openml.org'}


def check_url(url):
    parsed = urlparse(url)
    if parsed.scheme != 'https' or parsed.hostname not in HOSTS or parsed.username or parsed.password or parsed.port not in (None, 443):
        raise ValueError('Only HTTPS OpenML downloads are allowed')


class OpenMLRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def acquire(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    opener = build_opener(OpenMLRedirect())
    records = []
    for item in DATASETS:
        url = f"https://openml.org/data/v1/download/{item['file_id']}/{item['name']}.arff"
        check_url(url)
        with opener.open(Request(url, headers={'User-Agent': 'CeSR-development-seed/1.0'}), timeout=30) as response:
            check_url(response.geturl())
            data = response.read(LIMIT + 1)
        if len(data) > LIMIT or hashlib.md5(data).hexdigest() != item['md5']:
            raise ValueError(f"OpenML download size or published checksum mismatch: {item['id']}")
        path = out / f"openml_{item['id']}.arff"
        path.write_bytes(data)
        records.append({**item, 'version': 1, 'url': url, 'final_url': response.geturl(),
            'file': path.name, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(),
            'openml_license': 'Public', 'original_license': 'CC BY 4.0',
            'license_url': 'https://creativecommons.org/licenses/by/4.0/',
            'role': 'meta_train', 'task': 'classification', 'metric': 'accuracy',
            'split': 'iid', 'input_kind': 'tabular',
            'evaluation': 'training CV only; all related variants excluded from future independent evaluation'})
    manifest = {'format': 1, 'purpose': 'local M6 development only', 'datasets': records,
                'warning': 'Declared lineages cannot prove absence of related datasets or semantic duplicates.'}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path, help='New private local directory; no files are overwritten')
    args = parser.parse_args()
    manifest = acquire(args.out)
    print(json.dumps({'datasets': len(manifest['datasets']), 'bytes': sum(d['bytes'] for d in manifest['datasets']),
                      'manifest': str(args.out / 'manifest.json')}, indent=2))


if __name__ == '__main__':
    main()
