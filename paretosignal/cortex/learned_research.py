"""Opt-in learned routing over a verified, immutable local research policy.

This experimental policy is derived only from full-CV training ranks already
validated by local_research. It is not a production package or an auto-update.
"""
from collections import defaultdict
import json
import math

import numpy as np
from sklearn.linear_model import Ridge

from .local_research import VerifiedLocalResearchPolicy, _profile


def _features(profile):
    # Keep scales fixed and use indicators for missing profile values.
    missing = profile['missing_bin']
    imbalance = profile['imbalance_bin']
    return [profile['rows_log2_bin'] / 10, profile['features_log2_bin'] / 10,
            (missing if missing is not None else 0) / 10, float(missing is None),
            (imbalance if imbalance is not None else 0) / 10, float(imbalance is None)]


class LearnedResearchPolicy:
    """Fit a regularized per-pipeline rank predictor on other lineages.

    It deliberately abstains below three independent compatible lineages;
    insufficient data never changes the default scheduling behavior. Recipes
    remain disabled because this model predicts pipeline rank, not parameters.
    """
    channel = 'local_research_learned_v1'
    sequence = 0
    research_anchor_cap = 2

    def __init__(self, verified):
        if not isinstance(verified, VerifiedLocalResearchPolicy):
            raise TypeError('A verified local research policy is required')
        self._bytes = verified._bytes
        self.sha256 = verified.sha256

    def recommend(self, profile, task, candidates, *, folds, excluded_lineages=()):
        policy = json.loads(self._bytes)
        excluded = set(excluded_lineages)
        wanted = set(candidates)
        evidence = defaultdict(list)
        for entry in policy['entries']:
            if entry['lineage'] in excluded or (entry['task'], entry['input_kind'], entry['metric'], entry['split'], entry['folds']) != (task.task, task.input_kind, task.metric, task.split, folds):
                continue
            for item in entry['pipelines']:
                if item['pipeline_id'] in wanted:
                    evidence[item['pipeline_id']].append((entry['lineage'], entry['profile'], item))
        query = np.array([_features(_profile(profile))], dtype=float)
        result = {}
        for pid, rows in evidence.items():
            support = len({row[0] for row in rows})
            if support < 3:
                continue
            x = np.asarray([_features(row[1]) for row in rows], dtype=float)
            y = np.asarray([row[2]['rank'] for row in rows], dtype=float)
            prediction = float(Ridge(alpha=4.0).fit(x, y).predict(query)[0])
            prediction = float(np.clip(prediction, 0, 100))
            # Shrink weak evidence and keep this bounded; it is a routing score,
            # not an estimated percentage-point improvement in model accuracy.
            strength = min(1.0, support / 6.0)
            result[pid] = {'priority_delta': strength * (prediction - 50) / 100,
                           'rank': prediction, 'support': support,
                           'recipe_support': 0, 'params': None}
        return result


class ConservativeResearchPolicy(LearnedResearchPolicy):
    """Experimental rank prior that abstains on weak or conflicting evidence.

    A prior is used only when at least four compatible lineages agree in
    direction and the learned prediction agrees with their majority. It is an
    ablation candidate, not a guarantee that future search improves.
    """
    channel = 'local_research_conservative_v1'
    research_anchor_cap = 6

    def recommend(self, profile, task, candidates, *, folds, excluded_lineages=()):
        learned=super().recommend(profile,task,candidates,folds=folds,excluded_lineages=excluded_lineages)
        excluded=set(excluded_lineages);votes=defaultdict(dict)
        for entry in json.loads(self._bytes)['entries']:
            if entry['lineage'] in excluded or (entry['task'],entry['input_kind'],entry['metric'],entry['split'],entry['folds']) != (task.task,task.input_kind,task.metric,task.split,folds):
                continue
            for item in entry['pipelines']:
                if item['pipeline_id'] in learned:
                    votes[item['pipeline_id']][entry['lineage']]=float(item['rank'])
        result={}
        for pid,prior in learned.items():
            values=list(votes[pid].values());n=len(values)
            if n<4:continue
            above=sum(v>50 for v in values);below=sum(v<50 for v in values)
            direction=1 if above>below else -1 if below>above else 0
            agreement=max(above,below)/n
            if agreement<.75 or direction*prior['priority_delta']<=0:continue
            result[pid]={**prior,'priority_delta':prior['priority_delta']*agreement,
                         'agreement':agreement,'support':n}
        return result


class ValidatedResearchPolicy(LearnedResearchPolicy):
    """Use a prior only if it predicts held-out source lineages better.

    This is a prospective research ablation. The gate is trained exclusively
    on the verified source package, and it does not establish improvement on
    a new target. A weak or out-of-profile prior abstains entirely.
    """
    channel = 'local_research_validated_v1'
    research_anchor_cap = 6

    def recommend(self, profile, task, candidates, *, folds, excluded_lineages=()):
        policy = json.loads(self._bytes)
        excluded = set(excluded_lineages)
        wanted = set(candidates)
        evidence = defaultdict(dict)
        for entry in policy['entries']:
            if entry['lineage'] in excluded or (entry['task'], entry['input_kind'], entry['metric'], entry['split'], entry['folds']) != (task.task, task.input_kind, task.metric, task.split, folds):
                continue
            for item in entry['pipelines']:
                if item['pipeline_id'] in wanted:
                    evidence[item['pipeline_id']][entry['lineage']] = (entry['profile'], float(item['rank']))
        query_profile = _profile(profile)
        query = np.asarray([_features(query_profile)], dtype=float)
        result = {}
        for pid, by_lineage in evidence.items():
            rows = list(by_lineage.values())
            if len(rows) < 5:
                continue
            # No inference far outside the source sizes or feature dimensions.
            distances = [abs(row[0]['rows_log2_bin']-query_profile['rows_log2_bin']) +
                         abs(row[0]['features_log2_bin']-query_profile['features_log2_bin']) for row in rows]
            if min(distances) > 3:
                continue
            x = np.asarray([_features(row[0]) for row in rows], dtype=float)
            y = np.asarray([row[1] for row in rows], dtype=float)
            pred, baseline = [], []
            for held_out in range(len(rows)):
                keep = np.arange(len(rows)) != held_out
                pred.append(float(Ridge(alpha=4.0).fit(x[keep], y[keep]).predict(x[held_out:held_out+1])[0]))
                baseline.append(float(np.mean(y[keep])))
            error = float(np.mean((np.asarray(pred)-y)**2))
            baseline_error = float(np.mean((np.asarray(baseline)-y)**2))
            if baseline_error <= 1e-12 or error >= .9 * baseline_error:
                continue
            prediction = float(np.clip(Ridge(alpha=4.0).fit(x, y).predict(query)[0], 0, 100))
            strength = min(.5, len(rows)/12.0)
            result[pid] = {'priority_delta':strength*(prediction-50)/100, 'rank':prediction,
                           'support':len(rows), 'recipe_support':0, 'params':None,
                           'loo_mse':error, 'loo_baseline_mse':baseline_error,
                           'nearest_profile_distance':min(distances)}
        return result
