"""Write a specific, authorized synthetic pilot dataset; no download is used."""
import argparse
from pathlib import Path
from paretosignal.collective.public_data import SEEDS,csv_bytes
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--catalogue-id',required=True,choices=list(SEEDS));p.add_argument('--out',required=True,type=Path)
a=p.parse_args()
if a.out.exists():raise SystemExit('Refusing to overwrite existing data')
a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_bytes(csv_bytes(a.catalogue_id))
