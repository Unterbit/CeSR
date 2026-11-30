"""Finish the already authorized fresh study after every frozen choice exists.

This coordinator performs no fitting and never substitutes a failed training
job. Its explicit authorization was given before fresh TEST labels were opened.
"""
from pathlib import Path
import json,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import benchmark_v13 as b
OUT=ROOT/'reports/v13_fresh'


def run(*arguments):
 subprocess.run([sys.executable,str(ROOT/'scripts/benchmark_v13.py'),*arguments,'--out',str(OUT)],cwd=ROOT,check=True)


def main():
 p=b.plan(OUT);expected=[b.job_dir(OUT,d['name'],v) for d in p['datasets'] for v in p[d['task']+'_versions']];previous=None
 while True:
  failures=[str(q/'train_failure.json') for q in expected if (q/'train_failure.json').exists() and not (q/'train_complete.json').exists()]
  if failures:raise RuntimeError('Training failure blocks all test access: '+', '.join(failures))
  completed=sum((q/'train_complete.json').exists() for q in expected)
  if completed!=previous:print(json.dumps({'phase':'awaiting_global_training_completion','complete':completed,'required':len(expected)}),flush=True);previous=completed
  if completed==len(expected):break
  time.sleep(5)
 run('seal')
 manifest_path=OUT/'sealed_selections.json';manifest=json.loads(manifest_path.read_text())
 authorization={'authorized':True,'authorized_utc':b.utc(),'authorization_basis':'Root explicit instruction to finish all19 registered choices, verify/seal, create this bound scientific gate, then evaluate without further permission. This was authorized before any fresh TEST access.',
  'study_plan_sha256':manifest['study_plan_sha256'],'selection_manifest_sha256':b.sha(manifest_path),
  'engine_snapshot_sha256':manifest['engine_snapshot_sha256'],'analysis_source_sha256':manifest['analysis_source_sha256'],
  'constraint':'Frozen predictive sources, candidates, metrics, primary seed42, original splits and joint Holm10 family remain immutable. Evaluate selected artifacts only.'}
 gate=OUT/'TEST_EVALUATION_AUTHORIZED.json'
 if gate.exists():b.validate_test_gate(OUT)
 else:b.dump(gate,authorization)
 b.validate_test_gate(OUT);print(json.dumps({'phase':'bound_test_gate_open','sealed_choices':len(manifest['selections'])}),flush=True)
 run('evaluate','--workers','2')
 missing=[str(q/'evaluation.json') for q in expected if not (q/'evaluation.json').exists()]
 if missing:raise RuntimeError('Selected-model evaluation incomplete: '+', '.join(missing))
 run('summarize')
 subprocess.run([sys.executable,str(ROOT/'scripts/analyze_fresh_v13.py')],cwd=ROOT,check=True)
 print(json.dumps({'phase':'fresh_study_complete','unique_training_jobs':len(expected),'unique_test_evaluations':len(expected),'datasets':len(p['datasets'])}),flush=True)

if __name__=='__main__':main()
