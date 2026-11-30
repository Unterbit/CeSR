"""Evaluate registered datasets as all their training choices become frozen.

This is scheduling only: it does not change candidates, metrics, seeds, folds,
source files or training budgets. Both registered test gates must already exist.
Run after external evaluation batches finish to avoid overlapping audit jobs.
"""
from pathlib import Path
import argparse,json,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
CLASS=['ItalyPowerDemand','Earthquakes','Coffee','Trace','Ham','Herring','Beef','Wine']
REG=['FloodModeling1','FloodModeling2','Covid3Month']
SEEDS=[42,137,271]

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--workers',type=int,default=1);a=ap.parse_args()
 tasks=[('classification',n) for n in CLASS]+[('regression',n) for n in REG]
 started=time.time()
 for folder in ['v12_benchmark','v12_regression']:
  if not (ROOT/'reports'/folder/'TEST_EVALUATION_AUTHORIZED.json').exists():raise RuntimeError('Test gate closed')
 while tasks:
  progressed=False
  for typ,n in list(tasks):
   base=ROOT/'reports'/('v12_benchmark' if typ=='classification' else 'v12_regression')/n
   dirs=[base/f'seed_{s}'/v for s in SEEDS for v in ['v11','v12']] if typ=='classification' else [base/f'seed_{s}' for s in SEEDS]
   failures=[str(d) for d in dirs if (d/'train_failure.json').exists() or (d/'evaluation_failure.json').exists()]
   if failures:raise RuntimeError('A required run failed; inspect before continuing: '+str(failures))
   if all((d/'evaluation.json').exists() for d in dirs):tasks.remove((typ,n));progressed=True;continue
   if not all((d/'train_complete.json').exists() for d in dirs):continue
   script='benchmark_v12.py' if typ=='classification' else 'benchmark_regression_v12.py'
   print(json.dumps({'stage':'evaluate','task':typ,'dataset':n,'workers':a.workers}),flush=True)
   subprocess.run([sys.executable,str(ROOT/'scripts'/script),'evaluate','--datasets',n,'--workers',str(a.workers)],cwd=ROOT,check=True)
   if not all((d/'evaluation.json').exists() for d in dirs):raise RuntimeError(f'Evaluation incomplete: {typ}/{n}')
   tasks.remove((typ,n));progressed=True
  if tasks and not progressed:time.sleep(10)
 for script in ['benchmark_v12.py','benchmark_regression_v12.py']:
  subprocess.run([sys.executable,str(ROOT/'scripts'/script),'summarize'],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
 print(json.dumps({'stage':'complete','wall_seconds':time.time()-started,'classification_runs':48,'regression_runs':9}),flush=True)

if __name__=='__main__':main()
