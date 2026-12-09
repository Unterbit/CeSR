"""One isolated model-training job, launched by the local web application."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import traceback
import zipfile

import numpy as np
import pandas as pd

from paretosignal.automl.artifacts import json_safe
from paretosignal.automl.contracts import SearchSettings, TaskSpec
from paretosignal.automl.engine import AutoML
from .intake import atomic_json, prepare_data, sha256, METRIC_LABELS


def now():
    return datetime.now(timezone.utc).isoformat()


def compact_candidate(row):
    keep = ("trial", "pipeline_id", "name", "family", "representation", "stage", "status", "score", "fold_scores",
            "elapsed_s", "model_bytes", "latency_ms_per_row", "error", "feasible", "params", "validation_score_kind",
            "loss", "within_accuracy_guardrail", "preference_eligible", "pareto_optimal", "preference_score",
            "preference_components", "preference_rank", "selected")
    return json_safe({k: row.get(k) for k in keep if k in row})


def public_result(engine, run_id, audit):
    report = engine.report_
    selected = report["selected_pipeline"]
    rows = [compact_candidate(row) for row in engine.leaderboard_]
    if report.get('validation_score_kind') == 'confirmation_cv':
        confirmed = {row['trial']:row for row in report.get('confirmation',{}).get('candidates',[])}
        preferences = {row['trial']:row for row in report.get('selection',{}).get('candidates',[])}
        preference_keys = ('within_accuracy_guardrail','preference_eligible','pareto_optimal',
                           'preference_score','preference_components','preference_rank')
        for row in rows:
            for key in preference_keys:
                row.pop(key, None)
            if row.get('trial') in confirmed:
                row['confirmation_score'] = confirmed[row['trial']]['score']
            if row.get('trial') in preferences:
                row.update({key:preferences[row['trial']][key] for key in preference_keys
                            if key in preferences[row['trial']]})
    matched = False
    for row in rows:
        chosen = (not matched and row.get("status") == "complete" and row.get("stage") != "screen"
                  and row.get("pipeline_id") == selected.get("pipeline_id")
                  and row.get("trial") == selected.get("trial")
                  and (report.get("validation_score_kind") == "confirmation_cv" or row.get("score") == report.get("validation_score"))
                  and row.get("params") == selected.get("params"))
        row["selected"] = chosen
        if chosen and report.get('validation_score_kind') == 'confirmation_cv' and selected.get('family') == 'ensemble':
            row['model_bytes'] = report.get('model_bytes')
            row['latency_ms_per_row'] = report.get('latency_ms_per_row')
            row['resource_measurement'] = 'delivered_refit'
        matched |= chosen
    explanation = (f"{selected['name']} was selected from the eligible completed candidates using the configured selection rules for "
                   f"{METRIC_LABELS.get(report['metric'], report['metric']).lower()}. "
                   "Its preprocessing and model were refitted on all supplied training examples and saved together.")
    if report.get("validation_score_kind") == "confirmation_cv":
        explanation = (f"{selected['name']} was selected using completed common-fold confirmation results and the configured selection rules. "
                       "The model was refitted on all supplied training examples; confirmation still uses training data.")
        if selected.get('family') == 'ensemble':
            explanation = (f"{selected['name']} was confirmed on common folds with weights fitted inside each training fold. "
                           "The verified ensemble was refitted on all supplied training examples; confirmation still uses training data.")
    selection = report.get("selection", {})
    if selection.get("mode") == "preferences":
        explanation = (f"{selected['name']} was selected using your predictive-performance, prediction-speed, and compactness priorities "
                       "among eligible completed models inside your accuracy guardrail. Its preprocessing and model "
                       "were refitted on all supplied training examples and saved together. The tradeoff details show the CV gap and measured costs.")
        if report.get('validation_score_kind') == 'confirmation_cv':
            explanation = (f"{selected['name']} was selected using your priorities and quality guardrail on common confirmation folds. "
                           "Confirmation uses training data; the model was refitted on all supplied training examples.")
    if report.get('experience',{}).get('incumbent',{}).get('decision') == 'prior_checkpoint_retained':
        explanation = 'The prior model was restored from a verified private checkpoint after its recipe could not be revalidated. Its score is earlier training-CV selection evidence on the same task and folds.'
    if report.get("status") == "baseline_only":
        explanation = "The delivered model is the simple baseline. Review its selection details, completed alternatives, and failures to understand why a more capable candidate was not selected."
    if any(row.get('selected') and row.get('stage')=='incumbent_reuse' for row in rows):
        explanation = (f"{selected['name']} was restored from a verified private checkpoint trained on the same supplied data. " +
            ('Its recipe was evaluated on common confirmation folds; this remains training evidence.'
             if report.get('validation_score_kind')=='confirmation_cv' else
             'Its score is prior discovery-CV evidence on the same task and folds.'))
    confirmation = report.get('confirmation',{})
    public_confirmation = {k:confirmation.get(k) for k in ('status','requested_repeats','effective_repeats','ensemble_candidate_status') if k in confirmation}
    return json_safe({"selected": selected, "metric": report["metric"], "metric_label": METRIC_LABELS.get(report["metric"], report["metric"]),
        "score": report["validation_score"], "score_kind": report.get("validation_score_kind", "selection_cv"), "validation_metrics": report.get("validation_metrics", {}),
        "validation_metrics_note": report.get("validation_metrics_note"),
        "validation": {k: v for k, v in report.get("validation", {}).items() if k != "membership"},
        "leaderboard": rows, "explanation": explanation, "search": report["search"], "audit": audit, "selection": selection, "confirmation":public_confirmation, "experience": report.get("experience"), "global_intelligence": report.get("global_intelligence"),
        "warnings": report.get("warnings", []), "model_size_bytes": report.get("model_bytes"),
        "latency_ms_per_row": report.get("latency_ms_per_row"), "equation": report.get("equation"),
        "downloads": {**{name: f"/api/runs/{run_id}/download/{name}" for name in ("model", "report", "leaderboard", "audit")},
                      "readable_report": f"/api/runs/{run_id}/download/readable-report"},
        "prediction_features": engine.feature_names_})


def readable_report(result, interpretation):
    """Explain recorded selection evidence without presenting it as a test."""
    selected = result.get('selected') or {}
    metric = result.get('metric_label') or result.get('metric') or 'the chosen measure'
    kind = result.get('score_kind', 'selection_cv')
    lines = ['# CeSR model report', '', '## Your goal', '',
             str(interpretation.get('goal') or 'No description supplied.'), '',
             f"Outcome: {interpretation.get('target') or 'supplied labels'}", '',
             '## Selected model', '', f"Model: {selected.get('name', 'Selected model')}", '',
             str(result.get('explanation') or ''), '',
             f"Selection measure: {metric}; score: {result.get('score')}; evidence: {kind}.", '',
             f"Validation method: {(result.get('validation') or {}).get('strategy', 'see technical report')}; "
             f"folds: {(result.get('validation') or {}).get('folds', 'see technical report')}.", '',
             f"Search stopped because: {(result.get('search') or {}).get('stop_reason', 'see technical report')}. "
             f"Prediction time per row: {result.get('latency_ms_per_row', 'not measured')} ms; "
             f"model size: {result.get('model_size_bytes', 'not measured')} bytes.", '',
             'This score was used to select or confirm the model on training data. It is not an independent test score and does not prove the model is best outside the candidates and budget tried.', '',
             '## Candidate comparison', '',
             'Discovery cross-validation results below were recorded during search. They may differ from confirmation scores; comparisons use the chosen measure, not an external benchmark.', '',
             '| Candidate | Status | Discovery score |', '| --- | --- | ---: |']
    for row in result.get('leaderboard', []):
        name=str(row.get('name') or row.get('pipeline_id') or 'Candidate').replace('|','\\|').replace('\n',' ')
        status=str(row.get('status') or 'unknown').replace('|','\\|')
        score=row.get('score')
        lines.append(f"| {name} | {status} | {score if score is not None else 'not available'} |")
    metrics=result.get('validation_metrics') or {}
    if metrics:
        lines += ['', '## Other recorded validation measures', '', str(result.get('validation_metrics_note') or 'These measures use training data, not an independent test.'), '']
        lines += [f'- {key}: {value}' for key,value in metrics.items()]
    warnings=list(dict.fromkeys([*(result.get('warnings') or []), *(interpretation.get('warnings') or [])]))
    lines += ['', '## Limits and next steps', '',
              'Check whether the validation split represents where the model will be used and whether every input is available at prediction time.',
              'Evaluate on a separate, representative labelled dataset before relying on predictions. No external competitor results are implied by this report.']
    lines += ['- '+str(item).replace('\n',' ') for item in warnings]
    return '\n'.join(lines)+'\n'


IMAGE_PREDICT = '''"""Predict image categories with this CeSR bundle: python predict_images.py image1.jpg image2.png."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "runtime"))
from paretosignal.automl.artifacts import load_bundle
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("images", nargs="+")
parser.add_argument("--out", default="image_predictions.csv")
args = parser.parse_args()
values = []
for path in args.images:
    with Image.open(path) as image:
        if image.width * image.height > 20000000:
            raise ValueError("Images must be at most 20 megapixels.")
        image = ImageOps.exif_transpose(image).convert("RGB").resize((24,24),Image.Resampling.BILINEAR)
        values.append(np.asarray(image,dtype=np.float32).reshape(-1)/255.)
model = load_bundle(ROOT)
frame = pd.DataFrame(values, columns=model.feature_names)
pd.DataFrame({"image": args.images, "prediction": model.predict(frame)}).to_csv(args.out,index=False)
print(args.out)
'''


def run_job(run_dir):
    run_dir = Path(run_dir)
    request = json.loads((run_dir / "request.json").read_text())
    state = json.loads((run_dir / "state.json").read_text())
    plan = request["plan"]
    source = Path(request["source"])
    start = time.monotonic()
    engine = None
    try:
        if sha256(source) != plan["_source_sha256"]:
            raise ValueError("The uploaded data changed after the training plan was reviewed. Inspect it again.")
        task = TaskSpec(**plan["_task"])
        settings = SearchSettings(**plan["_settings"])
        data = prepare_data(source, task)
        policy_snapshot = None
        if '_global_snapshot' in plan:
            import base64, hashlib
            from paretosignal.cortex.activation import verify_index
            from paretosignal.cortex.packages import VerifiedPolicy
            frozen=plan['_global_snapshot']
            keys={k:base64.b64decode(v,validate=True) for k,v in frozen['keys'].items()}
            index_bytes=base64.b64decode(frozen['index'],validate=True)
            package_bytes=base64.b64decode(frozen['package'],validate=True)
            index=verify_index(index_bytes,keys)
            policy_snapshot=VerifiedPolicy(package_bytes,keys)
            if (hashlib.sha256(index_bytes).hexdigest()!=frozen['index_sha256'] or
                    policy_snapshot.sha256!=frozen['package_sha256'] or
                    index['package_sha256']!=policy_snapshot.sha256 or index['active_sequence']!=policy_snapshot.sequence):
                raise ValueError('The reviewed intelligence snapshot failed verification.')
        engine = AutoML(task, settings, policy_snapshot=policy_snapshot)

        def progress(event):
            state.update(stage=event.get("stage", "train"), message=event.get("message", "Training models."),
                         elapsed_s=time.monotonic() - start, progress=min(.99, event.get("progress", 0)), updated_at=now())
            state["candidates"] = [compact_candidate(r) for r in getattr(engine, "leaderboard_", [])]
            safe_event = json_safe(event)
            with (run_dir / "events.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(safe_event, allow_nan=False) + "\n")
            state["events"] = (state.get("events", []) + [safe_event])[-100:]
            atomic_json(run_dir / "state.json", state)

        engine.fit(data.X, data.y, groups=data.groups, times=data.times, feature_names=data.feature_names,
                   progress_callback=progress)
        engine.report_["request_understanding"] = plan["interpretation"]
        engine.report_["input_filename"] = state["dataset_name"]
        engine.report_["training_source_sha256"] = plan["_source_sha256"]
        from paretosignal.automl.audits import summarize_run
        audit = summarize_run(engine.report_, engine.leaderboard_, engine.routing_)
        atomic_json(run_dir / "audit.json", audit)
        bundle = engine.save(run_dir / "bundle")
        atomic_json(bundle / "audit.json", audit)
        atomic_json(bundle / "training_plan.json", {k: v for k, v in plan.items() if not k.startswith("_")})
        result = public_result(engine, state["id"], audit)
        (bundle / 'readable_report.md').write_text(readable_report(result, plan['interpretation']), encoding='utf-8')
        if source.suffix.lower() == ".zip":
            (bundle / "predict_images.py").write_text(IMAGE_PREDICT, encoding="utf-8")
            import PIL
            with (bundle / "requirements-predict.txt").open("a") as f:
                f.write(f"Pillow=={PIL.__version__}\n")
            with (bundle / "README.txt").open("a") as f:
                f.write("\nImage categories: python predict_images.py photo1.jpg photo2.png --out predictions.csv\n")
        manifest = json.loads((bundle / "manifest.json").read_text())
        manifest["files"] = {p.relative_to(bundle).as_posix(): sha256(p) for p in sorted(bundle.rglob("*"))
                             if p.is_file() and p.name != "manifest.json" and "__pycache__" not in p.parts}
        atomic_json(bundle / "manifest.json", manifest)
        with zipfile.ZipFile(run_dir / "trained_model.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for name in [*manifest["files"], "manifest.json"]:
                z.write(bundle / name, name)
        if '_contribution' in plan:
            result['collective_contribution']={'status':'not_queued'}
            try:
                from paretosignal.collective.outbox import Outbox
                from paretosignal.collective.privacy import project_run
                consented=plan['_contribution']
                outbox=Outbox(run_dir.parent.parent/'intelligence'/'outbox.sqlite3')
                try:
                    if not engine.experience_run_id_:
                        raise ValueError('Training experience was not recorded')
                    batches=project_run(settings.experience_path,engine.experience_run_id_,outbox,consented['catalogue_id'])
                    preview_id=outbox.save_preview(batches,expected_consent_at=consented['consent_at'])
                    queued=outbox.approve_preview(preview_id)
                    result['collective_contribution']={'status':'queued_locally','batches':queued}
                finally:outbox.close()
            except Exception:
                # Contribution is optional and never makes local model delivery fail.
                result['collective_contribution']={'status':'not_queued','reason':'consent_or_projection_unavailable'}
        atomic_json(run_dir / "result.json", result)
        state.update(status="complete", stage="complete", message="Your trained model and search audit are ready.",
                     progress=1.0, elapsed_s=time.monotonic()-start, updated_at=now(), error=None,
                     candidates=result["leaderboard"], result=result)
        atomic_json(run_dir / "state.json", state)
    except BaseException as exc:
        traceback.print_exc()
        if engine is not None and hasattr(engine, "leaderboard_"):
            state["candidates"] = [compact_candidate(r) for r in engine.leaderboard_]
            atomic_json(run_dir / "failed_trace.json", state["candidates"])
        state.update(status="failed", stage="failed", error=str(exc), message="Training could not finish. Your data and plan are preserved.",
                     elapsed_s=time.monotonic()-start, updated_at=now(), result=None)
        atomic_json(run_dir / "state.json", state)
        return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    raise SystemExit(run_job(parser.parse_args().run_dir))
