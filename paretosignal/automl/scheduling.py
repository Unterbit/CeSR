"""Training-only portfolio scheduling and explicit coverage accounting."""
from __future__ import annotations

from collections import Counter
import math


def promote_research_candidates(shortlist, available, anchors, candidate_ids, *, exploration_fraction=.2,
                                preserve_ids=(), limit=None, max_promotions=1):
    """Reserve a bounded candidate slot without discarding anchors or exploration."""
    original = list(shortlist)
    limit = len(original) if limit is None else int(limit)
    if limit < len(original) or max_promotions < 0:
        raise ValueError('Invalid candidate promotion bounds.')
    anchor_ids = {s.id for s in anchors}
    other = [s for s in original if s.id not in anchor_ids]
    exploration_count = min(len(other), math.ceil(len(original) * exploration_fraction))
    protected = anchor_ids | set(preserve_ids) | {s.id for s in other[-exploration_count:]} if exploration_count else anchor_ids | set(preserve_ids)
    by_id = {s.id:s for s in available}
    current = list(original)
    promoted = []
    for pid in candidate_ids:
        if len(promoted) >= max_promotions:
            break
        spec = by_id.get(pid)
        if spec is None or pid in anchor_ids:
            continue
        if pid not in {s.id for s in current}:
            if len(current) >= limit:
                victim = next((s for s in reversed(current) if s.id not in protected), None)
                if victim is None:
                    continue
                current.remove(victim)
            current.append(spec)
        remaining = [s for s in current if s.id not in anchor_ids and s.id != pid]
        current = [s for s in current if s.id in anchor_ids] + [spec] + remaining
        promoted.append(pid)
        protected.add(pid)
    return current, promoted


def reserve_experimental_anchor(ordered, anchors, *, seed):
    """Offer one opt-in experimental family early without growing the budget.

    It may replace a non-symbolic protected anchor and is not guaranteed to
    finish under a time limit. The first anchor and any equation anchors stay
    intact. Use only for explicitly enabled experimental coverage-first search.
    """
    families=('elastic_logistic','spline_logistic','xgboost','lightgbm','catboost')
    candidates=sorted((s for s in ordered if s.family in families and s.representation=='raw'),key=lambda s:s.family)
    if len(anchors)<2 or not candidates:return list(anchors),None
    chosen=candidates[seed % len(candidates)]
    if chosen in anchors:return list(anchors),chosen.id
    symbolic={'sparse_equation','rational_equation','equation_network','pysr'}
    replace=next((i for i in range(len(anchors)-1,0,-1) if anchors[i].family not in symbolic),None)
    if replace is None:return list(anchors),None
    result=list(anchors);result.pop(replace);result.insert(1,chosen)
    return result,chosen.id


def depth_policy(settings):
    """Real allocation differences; caller budgets remain hard ceilings."""
    profiles = {
        "quick": {"anchor_cap": 4, "breadth_target": 6, "breadth_fraction": .40,
                  "wave_size": 12, "tunes_per_challenge": 2, "tuning_families": 3,
                  "candidate_fraction": .20, "tpe_startup_trials": 3},
        "standard": {"anchor_cap": 8, "breadth_target": 10, "breadth_fraction": .50,
                     "wave_size": 20, "tunes_per_challenge": 1, "tuning_families": 5,
                     "candidate_fraction": .30, "tpe_startup_trials": 4},
        "deep": {"anchor_cap": 12, "breadth_target": 18, "breadth_fraction": .60,
                 "wave_size": 24, "tunes_per_challenge": 1, "tuning_families": 8,
                 "candidate_fraction": .35, "tpe_startup_trials": 6},
    }
    result = dict(profiles[settings.search_depth])
    result.update(depth=settings.search_depth,
        anchor_target=min(settings.anchor_count, result["anchor_cap"]),
        shortlist_limit=settings.shortlist_size,
        stage_order=["baseline", "protected coverage", "broader comparisons", "parameter tuning", "complementary ensemble"],
        fidelity="Every selectable candidate completes all declared folds and a verified full-data refit.",
        limitation="Stages share the declared budget; a deeper plan does not guarantee every candidate will finish.")
    return result


def discovery_parameters(spec, params, settings):
    """Bounded starting recipes; explicit portfolio recipes remain untouched.

The exact adjusted parameters are in each trial. 'Complete' means that this
recipe completed all folds and refitting, not reproduction of a publication.
"""
    p = dict(params)
    if settings.search_policy != "coverage_first":
        return p
    level = {"quick": 0, "standard": 1, "deep": 2}[settings.search_depth]
    family = spec.family
    if family in {"resnet", "inceptiontime"}:
        p["n_epochs"] = (25, 100, 300)[level]
        if family == "inceptiontime":
            p["n_classifiers"] = (1, 1, 3)[level]
    if family == "freshprince":
        p.update(n_estimators=(64, 128, 200)[level],
                 freshprince_features="comprehensive" if level == 2 else "efficient")
    if family in {"random_forest", "extra_trees", "gradient_boosting", "adaboost"}:
        p["n_estimators"] = (64, 128, 256)[level]
    if family == "tsf":
        p["n_estimators"] = (64, 128, 200)[level]
    if family in {"rocket", "minirocket", "multirocket"}:
        p["num_kernels"] = (2000, 5000, 10000)[level]
    if family in {"hydra", "mr_hydra"}:
        p.update(n_kernels=(4, 8, 8)[level], n_groups=(32, 64, 128)[level])
    if family == "random_features":
        p["n_components"] = (128, 256, 512)[level]
    return p


def protected_portfolio(available, task, limit=6):
    """Protect diverse useful starting points without dataset-name lookups.

This is an inspectable cold-start policy, not a learned claim about the best
model. Missing/incompatible methods are supplied separately by the registry.
"""
    if task.input_kind == "signal_window":
        if task.task == "classification":
            pairs = [("raw", "rbf_svm"), ("stats", "extra_trees"),
                     ("fft", "logistic"), ("raw", "minirocket"),
                     ("raw", "hydra"), ("raw", "multirocket"),
                     ("raw", "weasel2"), ("raw", "mr_hydra"),
                     ("raw", "inceptiontime"), ("raw", "resnet")]
        else:
            pairs = [("stats", "extra_trees"), ("stats", "kernel_ridge"),
                     ("raw", "rotation_forest"), ("raw", "minirocket"),
                     ("raw", "tsf"), ("raw", "freshprince"),
                     ("catch24", "rotation_forest"), ("raw", "drcif"),
                     ("raw", "multirocket")]
    elif task.task == "classification":
        pairs = [("raw", "logistic"), ("raw", "hist_gradient_boosting"),
                 ("raw", "extra_trees"), ("raw", "rbf_svm"),
                 ("pca", "logistic"), ("raw", "random_forest"),
                 ("raw", "qda"), ("raw", "random_features"),
                 ("raw", "decision_tree"), ("raw", "adaboost")]
    else:
        pairs = [("raw", "ridge"), ("raw", "hist_gradient_boosting"),
                 ("raw", "extra_trees"), ("raw", "rbf_svr"),
                 ("raw", "gradient_boosting"), ("raw", "kernel_ridge"),
                 ("raw", "spline_ridge"), ("raw", "pls"),
                 ("raw", "huber"), ("raw", "random_features"),
                 ("raw", "decision_tree"), ("raw", "adaboost")]
    # When a compatible symbolic model is available, give it a protected
    # comparison even without an explicit equation preference. The same CV
    # selection rules still decide whether it beats conventional models.
    if task.task == "regression":
        view = "stats" if task.input_kind == "signal_window" else "raw"
        pairs.insert(1, (view, "sparse_equation"))
    by_pair = {(s.representation, s.family): s for s in available}
    result = [by_pair[pair] for pair in pairs if pair in by_pair]
    for spec in available:
        if spec not in result:
            result.append(spec)
    return result[:limit]


def choose_tuning_candidate(successes, counts, *, limit=4, preferred_ids=None, exhausted_ids=None):
    """Round-robin distinct families, retaining accuracy challengers.

With explicit preferences, up to half the slots are promoted from the measured
preference ranking. The remaining slots protect high-accuracy alternatives.
"""
    preferred = {value: rank for rank, value in enumerate(preferred_ids or [])}
    exhausted = set(exhausted_ids or ())
    best_by_family = {}
    for item in successes:
        row = item["row"]
        if row.get("family") in {"baseline", "ensemble"} or not row.get("feasible") or item["spec"].id in exhausted:
            continue
        family = row["family"]
        key = (preferred.get(item["spec"].id, float("inf")), row["loss"])
        old = best_by_family.get(family)
        if old is None or key < (preferred.get(old["spec"].id, float("inf")), old["row"]["loss"]):
            best_by_family[family] = item
    accuracy_order = sorted(best_by_family.values(), key=lambda item: (item["row"]["loss"], item["spec"].id))
    promoted = sorted((item for item in accuracy_order if item["spec"].id in preferred),
                      key=lambda item: preferred[item["spec"].id])[:max(1, limit // 2)] if preferred else []
    promoted_objects = {id(item) for item in promoted}
    ranked = (promoted + [item for item in accuracy_order if id(item) not in promoted_objects])[:max(1, limit)]
    if not ranked:
        return None
    return min(enumerate(ranked), key=lambda pair: (
        counts.get(pair[1]["spec"].id, 0) / (2.0 if pair[0] == 0 else 1.0), pair[0]
    ))[1]["spec"]


def coverage_report(catalogue, available, shortlist, anchors, rows):
    """One status per real pipeline, separate from repeated parameter trials."""
    attempted = {r.get("pipeline_id") for r in rows}
    completed = {r.get("pipeline_id") for r in rows
                 if r.get("status") == "complete" and r.get("stage") != "screen"}
    screened = {r.get("pipeline_id") for r in rows if r.get("stage") == "screen"}
    enabled = {s.id for s in available}
    shortlisted = {s.id for s in shortlist}
    protected = {s.id for s in anchors}
    evidence = []
    for spec in catalogue:
        if spec.id in completed:
            status = "full_cv_complete"
        elif spec.id in attempted:
            status = "screened_only" if spec.id in screened and all(
                r.get("stage") == "screen" for r in rows if r.get("pipeline_id") == spec.id
            ) else "attempted_incomplete"
        elif spec.id in shortlisted:
            status = "shortlisted_not_attempted"
        elif spec.id in enabled:
            status = "compatible_not_shortlisted"
        else:
            status = "unavailable_or_incompatible"
        evidence.append({"pipeline_id": spec.id, "family": spec.family,
                         "representation": spec.representation, "status": status,
                         "protected_anchor": spec.id in protected})
    return {"distinct_attempted": len(attempted), "distinct_full_cv": len(completed),
            "protected_anchors": [s.id for s in anchors],
            "protected_completed": sorted(protected & completed),
            "protected_incomplete": sorted(protected - completed),
            "shortlisted_not_attempted": sorted(shortlisted - attempted),
            "status_counts": dict(Counter(row["status"] for row in evidence)),
            "pipelines": evidence}


def reserve_transfer_exploration(ordered, shortlist, protected, *, limit, fraction, seed):
    """Reserve deterministic unguided slots after protected starting methods."""
    import math
    import random
    protected = list(dict((item.id,item) for item in protected).values())[:limit]
    pool = [item for item in ordered if item not in protected]
    slots = min(max(0,limit-len(protected)),len(pool))
    reserve = min(slots,math.ceil(slots * max(.2,fraction)))
    exploration = random.Random(seed+89).sample(pool,reserve) if reserve else []
    priority = list(dict((item.id,item) for item in shortlist+pool if item not in protected and item not in exploration).values())[:slots-reserve]
    # Put the exploratory proposals before other unprotected items, while all
    # domain anchors retain their original positions.
    return protected + exploration + priority, [item.id for item in exploration]


def multifidelity_promotions(probes, *, limit, seed, rescue_time_limit=None, protected_families=()):
    """Rank complete common-fold probes and reserve a diverse challenger.

    All accepted probes must use the same full-recipe resource and the same
    single fold. Screening evidence is only used to decide what to remeasure;
    it is never itself a selectable candidate.
    """
    import math
    import random
    if limit <= 0:
        return []
    eligible = []
    seen = set()
    for result, spec in probes:
        loss = result.get("loss")
        if (result.get("status") != "complete" or result.get("fold_count") != 1 or
                isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(loss) or spec.id in seen):
            continue
        eligible.append((float(loss), spec)); seen.add(spec.id)
    ranked = [spec for _, spec in sorted(eligible, key=lambda item: (item[0], item[1].id))]
    # A screen may receive a shorter limit than a full trial. Preserve one
    # genuinely timed-out, otherwise unrepresented family only when another
    # slot still protects the completed-probe leader and a longer trial fits.
    if (limit >= 2 and ranked and isinstance(rescue_time_limit,(int,float)) and
            not isinstance(rescue_time_limit,bool) and math.isfinite(rescue_time_limit)):
        leaders = ranked[:min(len(ranked),limit-1)]
        families = {spec.family for spec in leaders} | set(protected_families)
        timeout_candidates = []
        for result,spec in probes:
            elapsed = result.get('elapsed_s')
            if (result.get('status') == 'timeout' and spec.id not in seen and spec.family not in families and
                    not isinstance(elapsed,bool) and isinstance(elapsed,(int,float)) and math.isfinite(elapsed) and
                    0 < elapsed and elapsed + .1 < rescue_time_limit):
                timeout_candidates.append(spec)
        if timeout_candidates:
            timeout_candidates.sort(key=lambda spec:spec.id)
            return leaders + [random.Random(seed+191).choice(timeout_candidates)]
    if len(ranked) <= limit:
        return ranked
    if limit == 1:
        return ranked[:1]
    selected = ranked[:limit-1]
    families = {spec.family for spec in selected}
    remaining = ranked[limit-1:]
    diverse = [spec for spec in remaining if spec.family not in families]
    challenger = random.Random(seed + 137).choice(diverse or remaining)
    return selected + [challenger]
