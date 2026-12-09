"""Experimental training-CV probes for a verified local research policy.

Probe outcomes are selection-CV evidence, not estimates of held-out quality.
The router cannot see test data and cannot change a protected anchor or recipe.
"""
from collections import defaultdict
import json
import math
import numpy as np

from .learned_research import LearnedResearchPolicy, _features
from .local_research import _profile


def prioritize_contenders(contenders, priors):
    """Move only supported contenders, preserving the cold order on abstention."""
    original = list(contenders)
    position = {spec.id: i for i, spec in enumerate(original)}
    return sorted(original, key=lambda spec: (
        position[spec.id] - 8.0 * priors.get(spec.id, {}).get('priority_delta', 0.0),
        position[spec.id]))


class ProbeResearchPolicy(LearnedResearchPolicy):
    channel = 'local_research_probe_v1'
    research_anchor_cap = None

    def recommend(self, profile, task, candidates, *, folds, excluded_lineages=()):
        # Wait until the ordinary protected anchors have actually completed.
        return {}

    def recommend_after_probes(self, task, candidates, probes, *, folds, excluded_lineages=()):
        if task.input_kind != 'tabular' or task.task not in ('classification', 'regression'):
            return {}, {'reason': 'unsupported_probe_task'}
        prefix = task.task + '.tabular.raw.'
        linear = prefix + ('logistic' if task.task == 'classification' else 'ridge')
        tree = prefix + 'extra_trees'
        valid = {}
        for row in probes:
            pid = row.get('pipeline_id')
            loss = row.get('loss')
            if (pid in (linear, tree) and row.get('stage') == 'anchor' and
                    row.get('status') == 'complete' and row.get('fold_count') == folds and
                    isinstance(loss, (int, float)) and math.isfinite(loss)):
                valid[pid] = float(loss)
        if set(valid) != {linear, tree}:
            return {}, {'reason': 'missing_complete_probe'}
        delta = valid[linear] - valid[tree]
        scale = max(abs(valid[linear]), abs(valid[tree]), 1e-8)
        if abs(delta) <= scale * .01:
            return {}, {'reason': 'probe_tie', 'probe_losses': valid}
        signal = 1 if delta > 0 else -1
        rows = defaultdict(dict)
        excluded = set(excluded_lineages)
        for entry in json.loads(self._bytes)['entries']:
            if entry['lineage'] in excluded or (entry['task'], entry['input_kind'], entry['metric'], entry['split'], entry['folds']) != (task.task, task.input_kind, task.metric, task.split, folds):
                continue
            ranks = {p['pipeline_id']: float(p['rank']) for p in entry['pipelines']}
            if linear not in ranks or tree not in ranks or ranks[linear] == ranks[tree]:
                continue
            source_signal = 1 if ranks[tree] > ranks[linear] else -1
            for pid in candidates:
                if pid in ranks and pid not in (linear, tree):
                    rows[pid][entry['lineage']] = (source_signal, ranks[pid])
        result = {}
        for pid, by_lineage in rows.items():
            values = list(by_lineage.values())
            if len(values) < 6 or sum(s == 1 for s, _ in values) < 3 or sum(s == -1 for s, _ in values) < 3:
                continue
            predicted, baseline = [], []
            for held, (s, _) in enumerate(values):
                train = [v for i, v in enumerate(values) if i != held]
                predicted.append(np.mean([v for t, v in train if t == s]))
                baseline.append(np.mean([v for _, v in train]))
            y = np.asarray([v for _, v in values])
            error = float(np.mean((np.asarray(predicted) - y) ** 2))
            base_error = float(np.mean((np.asarray(baseline) - y) ** 2))
            if base_error <= 1e-12 or error >= .9 * base_error:
                continue
            rank = float(np.mean([v for s, v in values if s == signal]))
            result[pid] = {'priority_delta': .4 * (rank - 50) / 100, 'rank': rank,
                           'support': len(values), 'recipe_support': 0, 'params': None,
                           'loo_mse': error, 'loo_baseline_mse': base_error}
        return result, {'reason': 'compatible_probe_prior' if result else 'no_validated_probe_prior',
                        'probe_losses': valid, 'tree_beats_linear': signal == 1,
                        'validation': 'leave_one_source_lineage_out'}


class ProfiledProbeResearchPolicy(ProbeResearchPolicy):
    """Opt-in probe policy with source-validated profile refinement.

    Profile refinement is only used if leave-one-lineage-out error improves
    on the original conditional-rank baseline. Otherwise the v1 prior remains.
    """
    channel = 'local_research_probe_v2'

    def recommend_after_probes(self, task, candidates, probes, *, folds, excluded_lineages=(), profile=None):
        from sklearn.linear_model import Ridge
        result, info = super().recommend_after_probes(task, candidates, probes, folds=folds,
                                                      excluded_lineages=excluded_lineages)
        if not result or profile is None:
            return result, info
        prefix = task.task + '.tabular.raw.'
        linear = prefix + ('logistic' if task.task == 'classification' else 'ridge')
        tree = prefix + 'extra_trees'
        excluded = set(excluded_lineages)
        query_profile = _profile(profile)
        signal = 1 if info['tree_beats_linear'] else -1
        entries = json.loads(self._bytes)['entries']
        for pid, prior in result.items():
            rows = {}
            for entry in entries:
                if entry['lineage'] in excluded or (entry['task'], entry['input_kind'], entry['metric'], entry['split'], entry['folds']) != (task.task, task.input_kind, task.metric, task.split, folds):
                    continue
                ranks = {p['pipeline_id']:float(p['rank']) for p in entry['pipelines']}
                if pid not in ranks or linear not in ranks or tree not in ranks or ranks[linear] == ranks[tree]:
                    continue
                source_signal = 1 if ranks[tree] > ranks[linear] else -1
                rows[entry['lineage']] = (entry['profile'], source_signal, ranks[pid])
            values = list(rows.values())
            if len(values) < 8:
                continue
            distance = min(abs(p['rows_log2_bin']-query_profile['rows_log2_bin']) +
                           abs(p['features_log2_bin']-query_profile['features_log2_bin']) for p, _, _ in values)
            if distance > 4:
                continue
            x = np.asarray([_features(p)+[float(s)] for p,s,_ in values], dtype=float)
            y = np.asarray([rank for _,_,rank in values], dtype=float)
            predictions, baseline = [], []
            for held, (_, source_signal, _) in enumerate(values):
                keep = np.arange(len(values)) != held
                group = [rank for i, (_, s, rank) in enumerate(values) if i != held and s == source_signal]
                if not group:
                    break
                predictions.append(float(Ridge(alpha=4.0).fit(x[keep], y[keep]).predict(x[held:held+1])[0]))
                baseline.append(float(np.mean(group)))
            if len(predictions) != len(values):
                continue
            error = float(np.mean((np.asarray(predictions)-y)**2))
            base_error = float(np.mean((np.asarray(baseline)-y)**2))
            if base_error <= 1e-12 or error >= .9*base_error:
                continue
            query = np.asarray([_features(query_profile)+[float(signal)]], dtype=float)
            rank = float(np.clip(Ridge(alpha=4.0).fit(x,y).predict(query)[0],0,100))
            prior.update(priority_delta=.4*(rank-50)/100,rank=rank,meta_model='profiled_probe',
                         profile_loo_mse=error,profile_loo_baseline_mse=base_error,nearest_profile_distance=distance)
        info['profile_refined_candidates'] = sum(p.get('meta_model') == 'profiled_probe' for p in result.values())
        return result, info


class GuardedProbeResearchPolicy(ProfiledProbeResearchPolicy):
    """Only route candidates with consistent same-regime source performance.

    The Wilson bound is a conservative descriptive filter, not a guarantee of
    independent tasks or a held-out improvement on the current dataset.
    """
    channel = 'local_research_probe_v3'

    def recommend_after_probes(self, task, candidates, probes, *, folds, excluded_lineages=(), profile=None):
        result, info = super().recommend_after_probes(task, candidates, probes, folds=folds,
                                                      excluded_lineages=excluded_lineages, profile=profile)
        if not result:
            return result, info
        prefix = task.task + '.tabular.raw.'
        linear = prefix + ('logistic' if task.task == 'classification' else 'ridge')
        tree = prefix + 'extra_trees'
        signal = 1 if info['tree_beats_linear'] else -1
        excluded = set(excluded_lineages)
        filtered = {}
        decisions = []
        for pid, prior in result.items():
            by_lineage = {}
            for entry in json.loads(self._bytes)['entries']:
                if entry['lineage'] in excluded or (entry['task'], entry['input_kind'], entry['metric'], entry['split'], entry['folds']) != (task.task, task.input_kind, task.metric, task.split, folds):
                    continue
                ranks = {p['pipeline_id']: float(p['rank']) for p in entry['pipelines']}
                if pid not in ranks or linear not in ranks or tree not in ranks or ranks[linear] == ranks[tree]:
                    continue
                if (1 if ranks[tree] > ranks[linear] else -1) == signal:
                    by_lineage[entry['lineage']] = ranks[pid]
            n = len(by_lineage)
            wins = sum(rank > 50 for rank in by_lineage.values())
            z = 1.96
            bound = ((wins / n + z*z / (2*n) - z * math.sqrt((wins/n)*(1-wins/n)/n + z*z/(4*n*n))) / (1 + z*z/n)) if n else 0.0
            accepted = bool(prior['priority_delta'] > 0 and n >= 8 and bound > .5)
            decisions.append({'pipeline_id': pid, 'source_count': n, 'above_median_count': wins,
                              'wilson_lower': bound, 'accepted': accepted})
            if accepted:
                filtered[pid] = {**prior, 'guard_source_count': n, 'guard_wilson_lower': bound}
        info['guard_decisions'] = decisions
        info['reason'] = 'guarded_source_prior' if filtered else 'insufficient_source_consistency'
        return filtered, info
