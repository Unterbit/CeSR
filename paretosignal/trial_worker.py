"""Direct script entry: apply affinity before importing numerical libraries."""
import json
import os
from pathlib import Path
import sys
import time
import traceback

if __name__=='__main__':
    start=time.perf_counter()
    affinity_status='unsupported'
    if hasattr(os,'sched_setaffinity') and os.environ.get('PARETOSIGNAL_CPU'):
        try:
            os.sched_setaffinity(0,{int(os.environ['PARETOSIGNAL_CPU'])});affinity_status='applied'
        except OSError as exc:affinity_status=str(exc)
    request=json.loads(Path(sys.argv[1]).read_text())
    try:
        from paretosignal.comparison import _run_one_local
        imported=time.perf_counter()-start
        row=_run_one_local(**request)
        row['python_import_wall_s']=imported
        row['cpu_affinity_status']=affinity_status
    except Exception as exc:
        traceback.print_exc()
        row=dict(status='FAILED',error_message=f'{type(exc).__name__}: {exc}')
    target=Path(sys.argv[2]);temp=target.with_suffix('.tmp')
    temp.write_text(json.dumps(row,indent=2,default=str));os.replace(temp,target)
