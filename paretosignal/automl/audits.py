"""Train-only search diagnostics and frozen post-selection model audits.

No function in this module uses an audit score to replace the delivered model.
The best frozen candidate on TEST is a retrospective diagnostic, not a selector.
See :mod:`paretosignal.automl.audit_protocol` for the phase-locked study runner.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .artifacts import json_safe
from .metrics import loss_from_score


FORMAT = "cesr-audit-1"
REFERENCE_FAMILIES = {
    "inceptiontime": ("inceptiontime", "inception_time"),
    "inception": ("inceptiontime", "inception_time"),
    "resnet": ("resnet",),
    "hydra": ("hydra",),
    "mrhydra": ("mr_hydra", "multirocket_hydra"),
    "multirockethydra": ("mr_hydra", "multirocket_hydra"),
    "freshprince": ("freshprince",),
    "tsf": ("tsf",),
    "timeseriesforest": ("tsf",),
    "weasel2": ("weasel2",),
    "minirocket": ("minirocket",),
    "multirocket": ("multirocket",),
    "mr": ("multirocket",),
    "rocket": ("rocket",),
    "drcif": ("drcif",),
    "rotf": ("rotation_forest",),
    "rotationforest": ("rotation_forest",),
    "stc": ("stc",),
}


def _finite(value):
    try:
        return value is not None and math.isfinite(float(value))
    except (ValueError, TypeError):
        return False


def _key(value):
    return "".join(c for c in str(value).lower() if c.isalnum())


def _pipeline_id(row):
    return row.get("pipeline_id", row.get("id"))


def _full(row, expected_folds=None):
    return (row.get("status") == "complete" and row.get("stage") != "screen"
            and row.get("validation_score_kind", "selection_cv") == "selection_cv"
            and float(row.get("resource", 1.0)) >= 1.0
            and row.get("export_verified") is not False
            and (expected_folds is None or row.get("fold_count") == expected_folds)
            and _finite(row.get("score")))


def candidate_signature(row):
    """Identity of a requested recipe, not a claim of fitted-model equivalence."""
    values = {"pipeline_id": _pipeline_id(row), "params": row.get("params", {}),
              "seed": row.get("seed"), "resource": row.get("resource", 1.0)}
    return hashlib.sha256(json.dumps(json_safe(values), sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def reference_coverage(methods, task="classification", input_kind="signal_window", *,
                       report=None, recipes=None):
    """Map named methods to actual adapters without inventing recipe fidelity.

    Registered architecture, installed dependencies, completed CV, and exact
    published recipe reproduction are separate fields. ``recipes`` must provide
    explicit provenance before exact recipe configuration can be recorded.
    """
    from .registry import list_pipelines, availability
    catalogue = list_pipelines(task=task, input_kind=input_kind, include_optional=True)
    excluded = {x.get("id"): x.get("reason") for x in (report or {}).get("catalogue", {}).get("excluded", [])}
    retained = (report or {}).get("candidate_artifacts", [])
    completed = {_pipeline_id(x) for x in retained}
    shortlist = set((report or {}).get("catalogue", {}).get("shortlist", []))
    output = []
    for name in methods:
        families = REFERENCE_FAMILIES.get(_key(name), ())
        specs = [s for s in catalogue if s.family in families and s.representation == "raw"]
        matches = []
        for spec in specs:
            installed, reason = availability(spec)
            recipe = next((r for r in recipes or [] if r.get("pipeline_id") == spec.id), None)
            verified = bool(recipe and recipe.get("fidelity") == "published_recipe_verified"
                            and recipe.get("source") and "params" in recipe)
            matches.append({"pipeline_id": spec.id, "name": spec.name, "family": spec.family,
                            "installed": bool(installed), "availability_reason": reason,
                            "run_exclusion": excluded.get(spec.id), "shortlisted": spec.id in shortlist,
                            "completed": spec.id in completed, "published_recipe_configured": verified,
                            "recipe_source": recipe.get("source") if recipe else None})
        status = "missing_architecture" if not specs else "available" if any(x["installed"] for x in matches) else "missing_dependency"
        output.append({"method": str(name), "status": status, "matches": matches,
                       "exact_reproduction": "not_established",
                       "explanation": "Architecture availability does not establish reproduction of the publication's training recipe or score."})
    return output


def audit_common_confirmation(report, eligible, *, discovery_trials):
    """Independently recompute paired confirmation scores from recorded folds."""
    from .confirmation import evaluate_confirmation, freeze_finalists, paired_loss_differences, partition_signature
    evidence = report.get('confirmation', {})
    if evidence.get('status') != 'complete':
        return {'status':'not_completed', 'reason':evidence.get('reason')}
    try:
        protocols = evidence['protocols']; ids = evidence['frozen_trials']
        if evidence.get('aggregation') not in (None,'unweighted_mean_of_all_recorded_fold_scores'):
            raise ValueError('Unsupported confirmation score aggregation.')
        if len(ids) < 2 or len(ids) != len(set(ids)) or not protocols:
            raise ValueError('Invalid frozen finalists or confirmation protocols.')
        # Discovery loss is derived from the recorded score, not trusted from
        # a mutable leaderboard annotation when reconstructing the freeze.
        eligible = [dict(row, loss=loss_from_score(row['score'], report['metric'])) for row in eligible]
        by_trial = {row['trial']:row for row in eligible}
        if any(trial not in by_trial for trial in ids):
            raise ValueError('A finalist lacks eligible full discovery CV.')
        settings = report.get('settings',{})
        available_slots = settings['max_trials'] - discovery_trials
        limit = min(settings['finalists'],available_slots)
        preference_mode = settings.get('selection_mode', 'accuracy') == 'preferences'
        preferred_trial = None
        incumbent_trial = evidence.get('incumbent_trial')
        marked_incumbents = [row['trial'] for row in eligible if row.get('revalidated_incumbent') is True]
        if incumbent_trial is not None:
            incumbent_info = report.get('experience',{}).get('incumbent',{})
            incumbent_row=by_trial.get(incumbent_trial,{})
            reuse=(incumbent_row.get('stage')=='incumbent_reuse' and incumbent_info.get('reused') and
                   incumbent_info.get('checkpoint_status')=='verified' and
                   incumbent_row.get('evidence_origin')=='prior_training_cv_reused' and
                   bool(incumbent_row.get('reused_from_trial_id')))
            if (settings.get('resume_mode') != 'warm_start' or marked_incumbents != [incumbent_trial] or
                    not incumbent_info.get('prior_found') or
                    not (reuse or (incumbent_info.get('revalidated') and incumbent_row.get('stage') in ('baseline','warm_start')))):
                raise ValueError('Revalidated incumbent metadata do not match discovery evidence.')
        elif marked_incumbents:
            raise ValueError('Revalidated incumbent is missing from confirmation metadata.')
        ensembles = [row for row in eligible if row.get('family') == 'ensemble'] if settings.get('confirmation_ensemble') else []
        if len(ensembles) > 1:
            raise ValueError('Multiple experimental ensembles are not supported.')
        ensemble_trial = ensembles[0]['trial'] if ensembles else None
        if settings.get('confirmation_ensemble') and evidence.get('ensemble_candidate_status') != ('frozen' if ensemble_trial is not None else 'unavailable'):
            raise ValueError('Recorded ensemble availability does not match discovery evidence.')
        if ensemble_trial is not None and evidence.get('freeze_rule') != 'ensemble_v1':
            raise ValueError('Missing or unsupported ensemble finalist rule.')
        if preference_mode:
            from .selection import candidate_preferences
            if evidence.get('freeze_rule') != ('preference_incumbent_v1' if incumbent_trial is not None else 'preference_v1'):
                raise ValueError('Missing or unsupported preference finalist rule.')
            discovery = candidate_preferences([{'row':row} for row in eligible], metric=report['metric'],
                weights=settings['objective_weights'], guardrail=settings['accuracy_guardrail'])
            if not discovery['ranked_indices']:
                raise ValueError('No eligible discovery preference winner.')
            preferred_trial = eligible[discovery['ranked_indices'][0]]['trial']
        if incumbent_trial is not None and not preference_mode and evidence.get('freeze_rule') != 'incumbent_v1':
            raise ValueError('Missing or unsupported incumbent finalist rule.')
        expected = freeze_finalists([{'spec':True,'row':row} for row in eligible],limit=limit,
                                    preferred_trial=preferred_trial,ensemble_trial=ensemble_trial,incumbent_trial=incumbent_trial)
        if ids != [item['row']['trial'] for item in expected]:
            raise ValueError('Recorded finalists differ from the frozen discovery-CV rule.')
        validation = report.get('validation', {})
        hashes = set()
        partitions = {partition_signature(validation.get('membership',[]))}
        for index, protocol in enumerate(protocols):
            if protocol['repeat'] != index or protocol['folds'] != len(protocol['membership']):
                raise ValueError('Invalid repeat or fold count.')
            strategy = validation.get('strategy')
            expected_rule = ('rolling_origin' if strategy == 'time' else
                             'shuffled_groups' if strategy == 'group' and report.get('task',{}).get('task') == 'regression' else 'seeded_folds')
            if 'rule' in protocol and (protocol['rule'] != expected_rule or
                    (strategy != 'time' and protocol.get('time_test_size') is not None)):
                raise ValueError('Confirmation split-rule metadata do not match the task.')
            checked = audit_split_membership({'strategy':validation.get('strategy'), 'gap':validation.get('gap',0),
                'split_sha256':protocol['split_sha256'], 'membership':protocol['membership']},
                n_rows=report.get('profile',{}).get('n_rows'))
            if validation.get('strategy') == 'time' and 'rule' in protocol:
                block = protocol.get('time_test_size')
                if (protocol['rule'] != 'rolling_origin' or isinstance(block,bool) or not isinstance(block,int) or block < 2 or
                        any(len(fold.get('validation',[])) != block for fold in protocol['membership'])):
                    raise ValueError('Chronological confirmation block metadata do not match its folds.')
                rows = report.get('profile',{}).get('n_rows')
                if isinstance(rows,bool) or not isinstance(rows,int) or rows < protocol['folds'] * block:
                    raise ValueError('Chronological confirmation has an invalid row count.')
                first = rows - protocol['folds'] * block
                for fold_index, fold in enumerate(protocol['membership']):
                    valid = fold.get('validation',[]); train = fold.get('train',[])
                    if (fold.get('fold') != fold_index or
                            any(value != first + fold_index * block + index for index,value in enumerate(valid)) or
                            any(value != index for index,value in enumerate(train))):
                        raise ValueError('Chronological confirmation is not the declared rolling-origin protocol.')
            partition = partition_signature(protocol['membership'])
            if checked['status'] != 'passed' or protocol['split_sha256'] in hashes or protocol['split_sha256'] == validation.get('split_sha256') or partition in partitions:
                raise ValueError('Invalid, duplicate, or discovery-identical confirmation split.')
            hashes.add(protocol['split_sha256'])
            partitions.add(partition)
        frozen = [{'row':by_trial[trial]} for trial in ids]
        if ensemble_trial is not None:
            from .nested_ensemble import audit_recorded_ensemble
            ensemble = by_trial[ensemble_trial]; recipes = ensemble['ensemble_member_recipes']
            member_ids = ensemble['params']['member_trials']
            if (len(member_ids) != len(recipes) or len(set(member_ids)) != len(member_ids)
                    or ensemble['params'].get('weight_rule') != 'nested_inner_oof'
                    or ensemble['params'].get('members') != [recipe['spec']['id'] for recipe in recipes]):
                raise ValueError('Frozen ensemble member identities are invalid.')
            for trial,recipe in zip(member_ids,recipes):
                member=by_trial.get(trial)
                if (member is None or recipe['spec']['id'] != member['pipeline_id'] or
                        any(recipe['spec'].get(key) != member.get(key) for key in ('family','representation','backend')) or
                        recipe['spec'].get('task') != report['task']['task'] or
                        recipe['spec'].get('input_kind') != report['task']['input_kind'] or
                        recipe['params'] != member['params'] or recipe['seed'] != member['seed']):
                    raise ValueError('Frozen ensemble recipe does not match discovery evidence.')
            classes=report.get('classes'); positive=1
            if classes is not None and report.get('positive_label') is not None:
                positive=next(index for index,value in enumerate(classes) if str(value)==str(report['positive_label']))
            nested_data={'task':report['task']['task'], 'metric':report['metric'], 'split':validation['strategy'],
                         'n_classes':None if classes is None else len(classes), 'positive_index':positive,
                         'n_rows':report.get('profile',{}).get('n_rows')}
            nested_request={'members':recipes,'inner_folds':min(3,validation['folds']),
                            'seed':settings['seed'],'gap':report['task'].get('gap',0)}
            for protocol in protocols:
                attempt=next((item for item in evidence['attempts'] if item.get('trial')==ensemble_trial and item.get('repeat')==protocol['repeat']),None)
                if attempt is None or 'nested_evidence' not in attempt:
                    raise ValueError('Missing nested ensemble confirmation evidence.')
                nested=attempt['nested_evidence']
                if (audit_recorded_ensemble(nested,nested_request,nested_data,outer_membership=protocol['membership'])['status'] != 'verified'
                        or attempt.get('fold_scores') != [row['score'] for row in nested['folds']]
                        or attempt.get('member_fit_starts') != {'inner':sum(row['inner_member_fits'] for row in nested['folds']),
                                                                'outer':sum(row['outer_member_refits'] for row in nested['folds'])}):
                    raise ValueError('Recorded nested ensemble evidence is invalid.')
        recomputed = evaluate_confirmation(frozen, protocols, evidence['attempts'], metric=report['metric'])
        if recomputed['status'] != 'complete':
            raise ValueError(recomputed['reason'])
        recorded = {row['trial']:row for row in evidence['candidates']}
        if set(recorded) != set(ids):
            raise ValueError('Recorded confirmation candidates differ from the frozen set.')
        for row in recomputed['candidates']:
            saved = recorded[row['trial']]
            if (saved.get('pipeline_id') != row['pipeline_id'] or saved.get('fold_scores') != row['fold_scores'] or
                    any(not _finite(saved.get(key)) or not math.isclose(row[key],float(saved[key]),rel_tol=0,abs_tol=1e-12)
                        for key in ('score','loss','discovery_score'))):
                raise ValueError('A recorded confirmation candidate does not match its fold scores or discovery evidence.')
        selected = report.get('selected_pipeline',{}).get('trial')
        if evidence.get('selected_trial') != selected:
            raise ValueError('Confirmation and model reports name different selected trials.')
        selected_pipeline = report.get('selected_pipeline',{})
        if selected not in by_trial or _pipeline_id(selected_pipeline) != _pipeline_id(by_trial[selected]) or selected_pipeline.get('params') != by_trial[selected].get('params'):
            raise ValueError('Selected recipe does not match the frozen discovery trial.')
        selected_row = next((row for row in recomputed['candidates'] if row['trial'] == selected), None)
        if selected_row is None or not _finite(report.get('validation_score')) or not math.isclose(selected_row['score'],float(report['validation_score']),rel_tol=0,abs_tol=1e-12):
            raise ValueError('Selected score does not match confirmation evidence.')
        if selected == ensemble_trial:
            refit=evidence.get('ensemble_refit',{})
            if (not refit.get('accepted') or audit_recorded_ensemble(refit,nested_request,nested_data)['status'] != 'verified'
                    or refit.get('member_fit_starts') != {'inner':refit.get('inner_member_fits'),'full':refit.get('full_member_refits')}):
                raise ValueError('The selected ensemble lacks a valid verified full-TRAIN refit.')
            size,latency=refit.get('model_bytes'),refit.get('latency_ms_per_row')
            if (not _finite(size) or float(size) <= 0 or not _finite(latency) or float(latency) < 0 or
                    not _finite(report.get('model_bytes')) or float(size) != float(report['model_bytes']) or
                    not _finite(report.get('latency_ms_per_row')) or
                    not math.isclose(float(latency),float(report['latency_ms_per_row']),rel_tol=0,abs_tol=1e-12)):
                raise ValueError('Selected ensemble resource measurements do not match its refit.')
            max_size=report['task'].get('max_model_mb');max_latency=report['task'].get('max_latency_ms')
            if ((max_size is not None and float(size) / 1024**2 > float(max_size)) or
                    (max_latency is not None and float(latency) > float(max_latency))):
                raise ValueError('Selected ensemble refit exceeds the declared resource limits.')
        preference = None
        if preference_mode:
            confirmed = [{'row':dict(by_trial[row['trial']], score=row['score'], loss=row['loss'])}
                         for row in recomputed['candidates']]
            preference = candidate_preferences(confirmed, metric=report['metric'],
                weights=settings['objective_weights'], guardrail=settings['accuracy_guardrail'])
            if not preference['ranked_indices'] or confirmed[preference['ranked_indices'][0]]['row']['trial'] != selected:
                raise ValueError('Selected candidate does not satisfy the confirmation preference policy.')
        else:
            best_loss = min(row['loss'] for row in recomputed['candidates'])
            if selected_row['loss'] != best_loss:
                raise ValueError('Selected candidate does not minimize common confirmation loss.')
            ties = [row for row in recomputed['candidates'] if row['loss'] == best_loss]
            prefer_equation = report.get('task',{}).get('prefer_equation',False)
            expected_winner = min(ties,key=lambda row:(
                0 if prefer_equation and by_trial[row['trial']].get('equation') else 1,
                by_trial[row['trial']].get('complexity',100), by_trial[row['trial']].get('model_bytes',10**12),
                row['loss'], row['pipeline_id']))
            if selected != expected_winner['trial']:
                raise ValueError('Selected candidate does not satisfy the declared deterministic tie rule.')
        paired = paired_loss_differences(recomputed['candidates'],selected,metric=report['metric'])
        if evidence.get('paired_loss_differences') != paired:
            raise ValueError('Paired confirmation differences do not match the recorded folds.')
        return {'status':'verified', 'candidates':recomputed['candidates'], 'selected_trial':selected,
                'preference_audit':preference,
                'scope':'Recomputed recorded TRAIN-CV scores and index boundaries; group/time identity requires separate source metadata.'}
    except (KeyError,TypeError,ValueError,OverflowError,StopIteration) as exc:
        return {'status':'failed', 'reason':str(exc)}


def summarize_run(report, trace=None, routing=None):
    """Return UI-ready, train-only evidence about a completed search.

    Reports from v14 through v16 are supported. Missing instrumentation remains
    unknown; a candidate's absence never implies that it would have won.
    """
    report = report or {}
    rows = list(trace or report.get("leaderboard", []))
    ranking = list(routing or report.get("routing", []))
    catalogue, search = report.get("catalogue", {}), report.get("search", {})
    settings = report.get("settings", {})
    expected_folds = report.get("validation", {}).get("folds")
    full = [r for r in rows if _full(r, expected_folds)]
    eligible = [r for r in full if r.get("feasible", True)]
    attempted_ids = {_pipeline_id(r) for r in rows if _pipeline_id(r)}
    completed_ids = {_pipeline_id(r) for r in full if _pipeline_id(r)}
    shortlisted = catalogue.get("shortlist", [])
    never_attempted = [p for p in shortlisted if p not in attempted_ids]
    not_completed = [p for p in shortlisted if p not in completed_ids]
    statuses = Counter(r.get("status", "unknown") for r in rows)
    failures = [r for r in rows if r.get("status") not in {"complete", "pruned", "running"}]
    elapsed = float(search.get("elapsed_s", 0) or 0)
    budget = float(search.get("budget_s", settings.get("time_budget_s", 0)) or 0)
    unused = max(0.0, budget - elapsed)
    n_trials = (sum(not r.get("reused_from_trial_id") for r in rows) + len(report.get('confirmation',{}).get('attempts',[])) + int('ensemble_refit' in report.get('confirmation',{}))) if rows else int(search.get("n_trials", 0))
    max_trials = search.get("effective_max_trials", settings.get("max_trials"))
    stop = search.get("stopping_reason", search.get("stop_reason"))
    inferred = not bool(stop)
    if not stop:
        if budget and elapsed >= budget * .98:
            stop = "time_budget"
        elif max_trials and n_trials >= int(max_trials) - int(bool(settings.get("ensemble"))):
            stop = "trial_limit"
        elif settings.get("search_policy") == "fixed_portfolio":
            stop = "portfolio_finished"
        else:
            stop = "not_recorded"
    metric = report.get("metric", "accuracy")
    selected_score = report.get("validation_score")
    best = min(eligible, key=lambda r: loss_from_score(r["score"], metric)) if eligible else None
    gap = (loss_from_score(selected_score, metric) - loss_from_score(best["score"], metric)
           if best and _finite(selected_score) else None)
    selection_mode = settings.get("selection_mode", report.get("selection", {}).get("mode", "accuracy"))
    policy_satisfied = None
    preference_audit = None
    preference_error = None
    if selection_mode == "preferences" and eligible:
        # Recompute from recorded measured rows; do not trust a claimed success
        # flag in the model report or a frontend preference badge.
        from .selection import candidate_preferences
        try:
            candidates = [{"row": dict(row, pipeline_id=_pipeline_id(row),
                                       loss=loss_from_score(row["score"], metric))} for row in eligible]
            preference_audit = candidate_preferences(candidates, metric=metric,
                weights=settings.get("objective_weights", report.get("selection", {}).get("weights_requested", {})),
                guardrail=settings.get("accuracy_guardrail", report.get("selection", {}).get("guardrail", {}).get("value", .02)))
            chosen = report.get("selected_pipeline", {})
            matched = [row for row in preference_audit["candidates"]
                       if row["pipeline_id"] == _pipeline_id(chosen)
                       and (chosen.get("trial") is None or row["trial"] == chosen["trial"])
                       and _finite(selected_score) and row["score"] == float(selected_score)]
            wanted = preference_audit["ranked_indices"][0] if preference_audit["ranked_indices"] else None
            policy_satisfied = wanted is not None and any(row["index"] == wanted for row in matched)
        except (KeyError, TypeError, ValueError) as exc:
            preference_error = str(exc)
            policy_satisfied = False
    elif gap is not None and ("selection_mode" in settings or "tie_tolerance" in report.get("selection", {})):
        allowed = float(report.get("selection", {}).get("tie_tolerance", 0) or 0)
        policy_satisfied = gap <= allowed + (1e-12 if allowed else 0)
    fold_scores = next((r.get("fold_scores", []) for r in eligible
                       if _pipeline_id(r) == _pipeline_id(report.get("selected_pipeline", {}))
                       and (report.get("selected_pipeline", {}).get("trial") is None or r.get("trial") == report["selected_pipeline"]["trial"])
                       and _finite(r.get("score")) and _finite(selected_score)
                       and abs(float(r["score"]) - float(selected_score)) < 1e-12), [])
    confirmation_audit = None
    if report.get('validation_score_kind') == 'confirmation_cv' or report.get('confirmation',{}).get('status') == 'complete':
        confirmation_audit = (audit_common_confirmation(report, eligible, discovery_trials=len(rows))
            if report.get('validation_score_kind') == 'confirmation_cv' else
            {'status':'failed','reason':'Completed confirmation has the wrong selected score type.'})
        if confirmation_audit['status'] == 'verified':
            confirmed = confirmation_audit['candidates']
            best = min(confirmed, key=lambda row:row['loss'])
            selected = next(row for row in confirmed if row['trial'] == confirmation_audit['selected_trial'])
            gap = selected['loss'] - best['loss']
            fold_scores = selected['fold_scores']
            policy_satisfied = True
            if selection_mode == 'preferences':
                preference_audit = confirmation_audit['preference_audit']
                preference_error = None
        else:
            best = None; gap = None; fold_scores = []; policy_satisfied = False
            if selection_mode == 'preferences':
                preference_audit = None
                preference_error = confirmation_audit.get('reason')
    findings = []
    def finding(code, severity, title, detail, action):
        findings.append(dict(code=code, severity=severity, title=title, detail=detail, action=action))
    if confirmation_audit and confirmation_audit['status'] != 'verified':
        finding('confirmation_audit_failed', 'attention', 'Confirmation evidence could not be verified',
                confirmation_audit.get('reason','Invalid confirmation evidence.'), 'Review the frozen folds and candidate scores.')
    if report.get('confirmation',{}).get('status') == 'fallback':
        finding('confirmation_fallback', 'attention', 'Confirmation did not complete',
                str(report['confirmation'].get('reason','Unknown reason.')), 'Selection used the original full discovery CV.')
    if never_attempted:
        finding("unattempted_shortlist", "attention", "Some shortlisted models were not tested",
                f"{len(never_attempted)} of {len(shortlisted)} shortlisted pipelines have no recorded trial.",
                "Increase protected coverage or the total/trial allowance; untried models have unknown accuracy.")
    timeouts = sum(n for s, n in statuses.items() if "timeout" in s or "deadline" in s)
    if timeouts:
        finding("timeouts", "attention", "Training deadlines removed alternatives",
                f"{timeouts} configurations reached a runtime limit.",
                "Inspect their per-trial allowance and full CV/refit cost before increasing only the overall budget.")
    if stop == "trial_limit" and budget and unused > max(5, .1 * budget):
        finding("unused_budget", "attention", "The trial limit stopped the search early",
                f"About {unused:.1f} seconds of the {budget:.1f}-second search allowance remained.",
                "Raise the trial cap or choose a time-driven allocation policy.")
    if len(completed_ids) < 5:
        finding("narrow_completed_coverage", "attention", "Few pipelines completed full validation",
                f"Only {len(completed_ids)} distinct pipelines completed all recorded validation and training steps.",
                "Complete more diverse strong starting pipelines before interpreting this as a broad model comparison.")
    n_rows = int(report.get("profile", {}).get("n_rows", report.get("profile", {}).get("n_samples", 0)) or 0)
    if 0 < n_rows < 100:
        finding("small_training_sample", "attention", "The model ranking may be unstable",
                f"Selection used {n_rows} labelled training examples.",
                "Assess ranking stability across appropriate splits or seeds; repeated splits do not add independent data.")
    if selection_mode == "preferences" and policy_satisfied:
        if gap is not None and gap > 1e-12:
            finding("preference_tradeoff", "info", "The selected model follows your priorities",
                    f"Its CV objective loss is {gap:.6g} above the accuracy leader, within the declared guardrail and with the highest measured preference score.",
                    "Review the accuracy, prediction-speed, and saved-model-size components; choose accuracy mode for strict CV-score selection.")
    elif selection_mode == "preferences":
        finding("selection_policy_violation", "attention", "The recorded choice does not satisfy its preference policy",
                preference_error or "The selected candidate is not the highest-scoring measured candidate inside the declared accuracy guardrail.",
                "Inspect the candidate-level preference evidence before relying on this model choice.")
    elif gap is not None and gap > 1e-12:
        finding("selection_tradeoff", "info", "The selected model traded a little validation score",
                f"Its objective loss was {gap:.6g} above the best completed feasible candidate.",
                "Review the declared simplicity or equation tolerance; use zero tolerance when strict validation quality is required.")
    if report.get("status") == "baseline_only":
        finding("baseline_only", "attention", "No stronger model was established",
                "The delivered model is the simple baseline.", "Inspect unsuccessful candidates and increase the meaningful training opportunity.")
    finding("independent_evaluation", "info", "The displayed score is selection evidence",
            ("Discovery folds informed the finalist set; separate confirmation folds also reuse training data and informed the final choice."
             if confirmation_audit and confirmation_audit.get('status') == 'verified' else
             "The same validation folds informed screening, tuning, and model choice."),
            "Evaluate the frozen model on separately supplied labelled examples before claiming performance on new data.")
    coverage = {
        "registered": catalogue.get("total_for_task"), "available": catalogue.get("available_compatible"),
        "compatible": catalogue.get("available_compatible"), "shortlisted": len(shortlisted) if shortlisted else catalogue.get("shortlisted", 0),
        "attempted": len(attempted_ids), "completed": len(completed_ids),
        "attempted_unique": len(attempted_ids), "full_cv_unique": len(completed_ids),
        "full_cv_configurations": len(full), "eligible_configurations": len(eligible),
        "full_cv_families": sorted({r.get("family") for r in full if r.get("family")}),
        "full_cv_representations": sorted({r.get("representation") for r in full if r.get("representation")}),
        "shortlist_never_attempted": never_attempted, "shortlist_not_completed": not_completed,
        "unavailable": catalogue.get("excluded", []),
    }
    result = {
        "format": FORMAT, "evidence": "training_only_search_audit", "test_used": False,
        "validation_integrity": audit_split_membership(report.get("validation", {}), n_rows=n_rows or None),
        "coverage": coverage,
        "budget": {"allowed_s": budget, "used_s": elapsed, "unused_s": unused,
                   "trials": n_trials, "trial_limit": max_trials, "stopping_reason": stop,
                   "stopping_reason_inferred": inferred,
                   "timing_scope": search.get("timing_scope", search.get("elapsed_scope", "Engine search timing; fit/export may take additional time."))},
        "failures": {"count": len(failures), "timeouts": timeouts, "statuses": dict(statuses),
                     "items": [{k: r.get(k) for k in ("trial", "pipeline_id", "name", "stage", "status", "error", "elapsed_s")} for r in failures]},
        "selection": {"metric": metric, "selected_score": selected_score,
                      "confirmation_audit": confirmation_audit,
                      "mode": selection_mode, "selection_policy_satisfied": policy_satisfied,
                      "weights_normalized": None if preference_audit is None else preference_audit["weights_normalized"],
                      "guardrail": None if preference_audit is None else preference_audit["guardrail"],
                      "preference_evidence_error": preference_error,
                      "best_completed_score": None if best is None else best["score"],
                      "loss_gap_to_best_completed_cv": gap,
                      "selected_is_cv_best": None if gap is None else abs(gap) <= 1e-12,
                      "fold_scores": fold_scores, "fold_score_range": [min(fold_scores), max(fold_scores)] if fold_scores else None,
                      "fold_range_is_confidence_interval": False, "test_selector_regret": None,
                      "selector_regret_status": "Requires a frozen candidate audit on independent evaluation data."},
        "findings": findings, "warnings": report.get("warnings", []),
        "reference_coverage": [], "routing_rows": len(ranking),
    }
    task = report.get("task", {})
    if task.get("input_kind") == "signal_window":
        methods = ["InceptionTime", "ResNet", "Hydra", "MR-Hydra", "WEASEL-2"] if task.get("task") == "classification" else ["FreshPRINCE", "TSF", "DrCIF"]
        result["reference_coverage"] = reference_coverage(methods, task=task.get("task", "classification"), report=report)
    return json_safe(result)


def compare_reference(score, reference_score, metric, *, roundoff=1e-12):
    """Strict point comparison. Roundoff is numerical, never an accuracy margin."""
    if not _finite(score) or not _finite(reference_score):
        return {"reference_met": False if reference_score is not None else None,
                "score": score if _finite(score) else None, "reference_score": reference_score,
                "metric": metric, "loss_gap": None, "status": "not_scored"}
    gap = loss_from_score(score, metric) - loss_from_score(reference_score, metric)
    return {"score": float(score), "reference_score": float(reference_score), "metric": metric,
            "loss_gap": gap, "reference_met": gap <= roundoff,
            "status": "reached" if gap <= roundoff else "below_reference",
            "comparison": "strict_point_score", "roundoff_tolerance": roundoff,
            "statistical_equivalence_established": False}


def published_reference_regret(score, reference_score, metric, *, comparability="unknown"):
    """Post-evaluation reference diagnostic, never an input to search or selection.

    Comparability is a registered declaration, not something this arithmetic can
    independently verify. Relative 5% results are meaningful only for a
    declared verified-comparable reference and positive reference values.
    """
    statuses = {"verified_comparable", "partially_comparable", "incomparable", "unknown", "unavailable"}
    bounded = {"accuracy", "balanced_accuracy", "f1_macro", "roc_auc", "average_precision", "recall", "precision", "f2"}
    errors = {"rmse", "mae", "log_loss"}
    if comparability not in statuses:
        raise ValueError("Invalid reference comparability status.")
    if metric not in bounded | errors | {"r2"}:
        raise ValueError("Unsupported reference regret metric.")
    result = {"metric": metric, "comparability": comparability, "status": "unavailable",
              "relative_regret": None, "loss_gap": None, "error_rate_gap": None,
              "within_five_percent": None, "use": "post_evaluation_diagnostic_only",
              "comparability_independently_verified": False}
    if not _finite(score) or not _finite(reference_score):
        result["reason"] = "Missing or nonfinite score or reference."
        return result
    score, reference_score = float(score), float(reference_score)
    if metric in bounded and not (0 <= score <= 1 and 0 <= reference_score <= 1):
        raise ValueError("Bounded reference scores must be between zero and one.")
    if metric in errors and (score < 0 or reference_score < 0):
        raise ValueError("Error metrics cannot be negative.")
    gap = loss_from_score(score, metric) - loss_from_score(reference_score, metric)
    if not math.isfinite(gap):
        result["reason"] = "The loss gap is outside the finite numeric range."
        return result
    result.update(score=score, reference_score=reference_score, loss_gap=gap, status="measured")
    if metric == "accuracy":
        result["error_rate_gap"] = gap
    if metric == "r2":
        result["reason"] = "R² uses an absolute loss gap; relative regret and the 5% rule are undefined."
        return result
    if reference_score == 0:
        result["reason"] = "Relative regret is undefined for a zero reference."
        if metric in errors and comparability == "verified_comparable":
            result["within_five_percent"] = score == 0
            result["reason"] += " A zero-error reference requires an exact zero."
        return result
    regret = gap / reference_score
    if not math.isfinite(regret):
        result["reason"] = "Relative regret is outside the finite numeric range."
        return result
    result["relative_regret"] = regret
    if comparability == "verified_comparable":
        result["within_five_percent"] = regret <= 0.05 or math.isclose(regret, 0.05, rel_tol=0, abs_tol=1e-12)
    else:
        result["reason"] = "A relative value is descriptive; comparability has not been declared verified."
    return result


def error_analysis(y_true, predictions, task, *, class_names=None, train_target_range=None,
                   max_cases=12, evaluation_unit="unspecified"):
    """Describe errors of frozen predictions; never select or refit a model."""
    y, pred = np.asarray(y_true), np.asarray(predictions)
    if y.ndim != 1 or pred.ndim != 1 or len(y) != len(pred) or not len(y):
        raise ValueError("Provide equally sized, nonempty vectors of labels and predictions.")
    if task not in {"classification", "regression"}:
        raise ValueError("Error analysis supports classification or regression.")
    n = len(y)
    result = {"evidence": "frozen_prediction_error_analysis", "n_rows": n,
              "model_refitted": False, "evaluation_unit": evaluation_unit}
    if task == "classification":
        from sklearn.metrics import confusion_matrix
        labels = list(class_names) if class_names is not None else list(dict.fromkeys([*y.tolist(), *pred.tolist()]))
        keys = {str(v): i for i, v in enumerate(labels)}
        if len(keys) != len(labels):
            raise ValueError("Class labels must have unique string representations.")
        if any(str(v) not in keys for v in [*y, *pred]):
            raise ValueError("Evaluation labels must be present in the declared class names.")
        yt = np.asarray([keys[str(v)] for v in y]); yp = np.asarray([keys[str(v)] for v in pred])
        matrix = confusion_matrix(yt, yp, labels=np.arange(len(labels)))
        bad = np.flatnonzero(yt != yp)
        per_class = []
        for i, label in enumerate(labels):
            support = int(matrix[i].sum()); tp = int(matrix[i, i]); predicted = int(matrix[:, i].sum())
            per_class.append({"label": str(label), "support": support, "correct": tp,
                              "recall": tp / support if support else None,
                              "precision": tp / predicted if predicted else None})
        confusions = [{"actual": str(labels[i]), "predicted": str(labels[j]), "count": int(matrix[i, j])}
                      for i in range(len(labels)) for j in range(len(labels)) if i != j and matrix[i, j]]
        result.update(accuracy=float(np.mean(yt == yp)), correct=int(n-len(bad)), errors=int(len(bad)),
                      labels=[str(x) for x in labels], confusion_matrix=matrix.tolist(), per_class=per_class,
                      largest_confusions=sorted(confusions, key=lambda x: -x["count"])[:max_cases],
                      error_examples=[{"row": int(i), "actual": str(y[i]), "predicted": str(pred[i])} for i in bad[:max_cases]])
        if evaluation_unit == "iid_rows":
            # Wilson interval for a fixed model's binomial accuracy only. No
            # claim about method equivalence or independent benchmark tasks.
            p = result["accuracy"]; z = 1.959963984540054
            center = (p + z*z/(2*n)) / (1+z*z/n)
            half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1+z*z/n)
            result["accuracy_interval"] = {"level": .95, "low": max(0, center-half), "high": min(1, center+half),
                "method": "Wilson", "assumption": "Independent, representative evaluation rows for this fixed model."}
        else:
            result["accuracy_interval"] = None
    else:
        from sklearn.metrics import r2_score
        y, pred = y.astype(float), pred.astype(float)
        if not np.isfinite(y).all() or not np.isfinite(pred).all():
            raise ValueError("Regression errors require finite targets and predictions.")
        residual = pred-y; absolute = np.abs(residual); squared = residual**2
        ordering = np.argsort(-absolute, kind="stable"); tail_n = max(1, math.ceil(.1*n))
        total = float(squared.sum())
        result.update(rmse=float(np.sqrt(np.mean(squared))), mae=float(np.mean(absolute)),
                      r2=float(r2_score(y, pred)) if n > 1 and np.var(y) > 0 else None,
                      bias=float(np.mean(residual)), median_absolute_error=float(np.median(absolute)),
                      p90_absolute_error=float(np.quantile(absolute, .9)),
                      worst_decile_rows=tail_n, worst_decile_squared_error_share=float(squared[ordering[:tail_n]].sum()/total) if total else 0,
                      largest_errors=[{"row": int(i), "actual": float(y[i]), "predicted": float(pred[i]),
                                       "residual": float(residual[i]), "absolute_error": float(absolute[i])} for i in ordering[:max_cases]])
        if train_target_range is not None:
            low, high = map(float, train_target_range)
            outside = (y < low) | (y > high)
            result["targets_outside_training_range"] = {"count": int(outside.sum()), "training_min": low, "training_max": high,
                "rmse": float(np.sqrt(np.mean(squared[outside]))) if outside.any() else None,
                "interpretation": "Descriptive target-range check; not proof of an extrapolation mechanism."}
    return json_safe(result)


def selector_regret(selected_score, candidate_scores, metric):
    """Retrospective loss gap within a frozen finite pool, never for deployment."""
    complete = [r for r in candidate_scores if r.get("status") == "complete" and _finite(r.get("score"))]
    if not complete or not _finite(selected_score):
        return {"value": None, "status": "not_measurable", "evaluated_candidates": len(complete),
                "use": "diagnostic_only"}
    best = min(complete, key=lambda r: (loss_from_score(r["score"], metric), str(r.get("candidate_id", ""))))
    gap = loss_from_score(selected_score, metric) - loss_from_score(best["score"], metric)
    # A selected-model evaluation is normally included in the pool. If it is
    # omitted, retain a negative result rather than silently altering the pool.
    return {"value": float(gap), "metric": metric, "status": "measured_retrospectively",
            "best_audit_score": float(best["score"]), "best_audit_candidate": best.get("candidate_id"),
            "evaluated_candidates": len(complete), "use": "diagnostic_only",
            "limitation": "The best audit-set candidate has a retrospective selection advantage; this is not an unbiased estimate of an achievable deployment selector."}


def paired_score_interval(y_true, prediction_a, prediction_b, task, *, seed=42, repeats=1000,
                          evaluation_unit="unspecified"):
    """Paired row bootstrap for accuracy/RMSE; requires explicit IID row claim.

    No bootstrap is offered for grouped or chronological data without a valid
    resampling-unit design. A scalar publication score cannot supply pairing.
    """
    if evaluation_unit != "iid_rows":
        return {"available": False, "reason": "Independent evaluation rows were not declared; a suitable group/block resampling design is required."}
    y, a, b = map(np.asarray, (y_true, prediction_a, prediction_b))
    if len(y) < 2 or len(y) != len(a) or len(y) != len(b) or repeats < 100:
        return {"available": False, "reason": "At least two paired examples and 100 resamples are required."}
    if task == "classification":
        d = (a == y).astype(float) - (b == y).astype(float)
        observed = float(d.mean())
        statistic = lambda ids: float(d[ids].mean())
        metric = "accuracy"
    elif task == "regression":
        ea = (a.astype(float)-y.astype(float))**2; eb = (b.astype(float)-y.astype(float))**2
        observed = float(np.sqrt(eb.mean())-np.sqrt(ea.mean()))
        statistic = lambda ids: float(np.sqrt(eb[ids].mean())-np.sqrt(ea[ids].mean()))
        metric = "rmse"
    else:
        raise ValueError("Choose classification or regression.")
    rng = np.random.default_rng(seed)
    samples = [statistic(rng.integers(0, len(y), size=len(y))) for _ in range(repeats)]
    low, high = np.quantile(samples, [.025, .975])
    return {"available": True, "metric": metric, "improvement_a_over_b": observed,
            "low": float(low), "high": float(high), "level": .95, "repeats": repeats,
            "method": "paired IID row percentile bootstrap", "seed": seed,
            "limitation": "Conditional on these frozen models and independent evaluation rows; not a confidence interval across training samples, tasks, or publication methods."}


def audit_split_membership(validation, *, n_rows=None, groups=None, times=None):
    """Verify recorded fold boundaries; missing metadata remains unverified."""
    membership = validation.get("membership", [])
    if not membership:
        return {"status": "not_recorded", "issues": [], "folds_checked": 0}
    issues = []; seen = []
    strategy = validation.get("strategy")
    for fold in membership:
        train = np.asarray(fold.get("train", []), dtype=int)
        valid = np.asarray(fold.get("validation", []), dtype=int)
        label = f"Fold {fold.get('fold', '?')}"
        if train.ndim != 1 or valid.ndim != 1 or not len(train) or not len(valid):
            issues.append(label + " has missing or non-vector membership."); continue
        if len(set(train)) != len(train) or len(set(valid)) != len(valid):
            issues.append(label + " repeats an index inside a partition.")
        if np.intersect1d(train, valid).size:
            issues.append(label + " overlaps TRAIN and validation rows.")
        if (train < 0).any() or (valid < 0).any() or (n_rows is not None and (train.max() >= n_rows or valid.max() >= n_rows)):
            issues.append(label + " contains an out-of-range row."); continue
        if groups is not None and set(np.asarray(groups)[train]).intersection(np.asarray(groups)[valid]):
            issues.append(label + " overlaps group identities.")
        if strategy == "time":
            if train.max() + int(validation.get("gap", 0)) >= valid.min():
                issues.append(label + " violates the chronological row gap.")
            if times is not None and np.asarray(times)[train].max() >= np.asarray(times)[valid].min():
                issues.append(label + " overlaps or reverses prediction times.")
        seen.extend(valid.tolist())
    if len(set(seen)) != len(seen):
        issues.append("A validation row appears in more than one recorded fold.")
    actual_hash = hashlib.sha256(repr(membership).encode()).hexdigest()
    if validation.get("split_sha256") and validation["split_sha256"] != actual_hash:
        issues.append("The recorded fold-membership hash does not match its indices.")
    return {"status": "passed" if not issues else "failed", "issues": issues,
            "folds_checked": len(membership), "validation_rows": len(set(seen)),
            "split_sha256": actual_hash,
            "group_values_checked": groups is not None,
            "time_values_checked": times is not None,
            "scope": "Recorded index boundaries and supplied metadata; this does not prove all examples are independent."}


def overlap_diagnostic(train_X, train_y, test_X, test_y, *, train_groups=None, test_groups=None):
    """Post-seal exact-row overlap check; no outcome is used for training."""
    import pandas as pd
    a = pd.DataFrame(train_X).reset_index(drop=True)
    b = pd.DataFrame(test_X).reset_index(drop=True)
    if a.shape[1] != b.shape[1]:
        raise ValueError("Overlap check requires matching predictor widths.")
    a.columns = b.columns = [f"x{i}" for i in range(a.shape[1])]
    # A shared dtype per column avoids falsely treating 1 and 1.0 as different.
    combined = pd.concat([a,b], ignore_index=True)
    features = pd.util.hash_pandas_object(combined, index=False, categorize=True).to_numpy(dtype="uint64")
    combined["__label__"] = np.concatenate([np.asarray(train_y), np.asarray(test_y)])
    labelled = pd.util.hash_pandas_object(combined, index=False, categorize=True).to_numpy(dtype="uint64")
    n = len(a); same_x = np.isin(features[n:], features[:n]); same_xy = np.isin(labelled[n:], labelled[:n])
    result = {"method": "Canonical-column pandas row hashes", "training_rows": n, "evaluation_rows": len(b),
              "matching_predictor_rows": int(same_x.sum()), "matching_labelled_rows": int(same_xy.sum()),
              "matching_evaluation_indices": np.flatnonzero(same_xy).tolist(),
              "train_duplicate_labelled_rows": int(n-len(np.unique(labelled[:n]))),
              "evaluation_duplicate_labelled_rows": int(len(b)-len(np.unique(labelled[n:]))),
              "group_overlap": None,
              "interpretation": "Exact overlap is a data-independence concern; zero matches cannot establish absence of related subjects, near duplicates, or temporal leakage."}
    if train_groups is not None and test_groups is not None:
        result["group_overlap"] = len(set(map(str,train_groups)).intersection(map(str,test_groups)))
    return result
