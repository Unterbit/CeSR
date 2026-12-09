"""Phase-locked, reproducible model-selection audits.

REGISTER -> TRAIN every declared run -> SEAL -> EVALUATE frozen candidates.
Published TEST targets enter reporting only. All trained models, configurations,
source identities and terminal failures are frozen before any TEST loader runs.
These checks detect accidental protocol violations; they are not an OS sandbox.
"""
from __future__ import annotations

from dataclasses import fields
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import time
import traceback

import numpy as np

from .artifacts import json_safe
from .audits import (REFERENCE_FAMILIES, _key, audit_split_membership, overlap_diagnostic, candidate_signature, compare_reference,
                     error_analysis, paired_score_interval, published_reference_regret, reference_coverage,
                     selector_regret, summarize_run)

FORMAT = "cesr-frozen-audit-1"
PUBLIC_DATASETS = ("ECGFiveDays", "SwedishLeaf", "CricketX", "SonyAIBORobotSurface2",
                   "Meat", "WindTurbinePower", "NaturalGasPricesSentiment")
PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "optuna", "joblib", "psutil",
            "aeon", "sktime", "numba", "pycatch22", "tsfresh", "tensorflow", "tensorflow-cpu",
            "torch", "keras", "pysr", "PyWavelets", "llvmlite", "threadpoolctl")


class AuditProtocolError(RuntimeError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(json_safe(value), sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value, *, exclusive=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(json_safe(value), indent=2, allow_nan=False) + "\n"
    if exclusive:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(text)
    else:
        temp = path.with_name(path.name + f".{os.getpid()}.tmp")
        temp.write_text(text, encoding="utf-8"); temp.replace(path)


def source_snapshot(repo):
    repo = Path(repo).resolve()
    # Freeze training/import dependencies and this runner. UI-only modules are
    # deliberately excluded: changing a label in the app cannot alter fitting.
    excluded = {"dashboard.py", "studio_api.py", "studio_service.py", "studio_intake.py", "api.py"}
    studio = repo / "paretosignal" / "studio"
    paths = [p for p in (repo / "paretosignal").rglob("*.py")
             if p.name not in excluded and not p.is_relative_to(studio)]
    paths += [repo / p for p in ("pyproject.toml", "scripts/audit_v15.py") if (repo / p).is_file()]
    if not paths:
        raise AuditProtocolError("No source files were found for the audit freeze.")
    return {p.relative_to(repo).as_posix(): file_hash(p) for p in sorted(paths)}


def environment_snapshot():
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": versions}


def _slug(value):
    text = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(value)).strip("_")
    if not text or len(text) > 120:
        raise ValueError("Use a short nonempty dataset/variant name.")
    return text


def _resolve(repo, path):
    result = Path(path).expanduser()
    return result.resolve() if result.is_absolute() else (Path(repo) / result).resolve()


def _inside(root, relative):
    value = (Path(root) / relative).resolve()
    if not value.is_relative_to(Path(root).resolve()):
        raise AuditProtocolError("An artifact path escapes its frozen run directory.")
    return value


def _source_matches(plan):
    current = source_snapshot(plan["repo"])
    if current != plan["source_files"]:
        changed = sorted(k for k in set(current) | set(plan["source_files"])
                         if current.get(k) != plan["source_files"].get(k))
        raise AuditProtocolError("Frozen backend source changed: " + ", ".join(changed[:20]))
    if environment_snapshot() != plan["environment"]:
        raise AuditProtocolError("The frozen Python/package environment changed.")


def _load_plan(output, *, verify_source=True):
    plan = read_json(Path(output) / "protocol.json")
    if plan.get("format") != FORMAT or plan.get("plan_sha256") != digest({k: v for k, v in plan.items() if k != "plan_sha256"}):
        raise AuditProtocolError("The registered protocol identity changed.")
    if verify_source:
        _source_matches(plan)
    snapshot = plan.get('experience_snapshot')
    if snapshot:
        path = _inside(output, snapshot['path'])
        if not path.is_file() or file_hash(path) != snapshot['sha256']:
            raise AuditProtocolError('The frozen experience snapshot changed or is missing.')
    cortex = plan.get('cortex_policy') or plan.get('local_research_policy')
    if cortex:
        for key in ('package','keys'):
            path = _inside(output, cortex[key]['path'])
            if not path.is_file() or file_hash(path) != cortex[key]['sha256']:
                raise AuditProtocolError('The frozen Cortex package or trusted keys changed or are missing.')
    return plan


def _resolve_candidates(variant, dataset):
    from .registry import list_pipelines
    if variant.get("role") == "reference_reproduction":
        recipes = dataset.get("reference", {}).get("recipes", [])
        return [r["pipeline_id"] for r in recipes], {r["pipeline_id"]: r.get("params", {}) for r in recipes}
    patterns = variant.get("portfolio", {}).get(dataset["task"], [])
    if not patterns:
        return None, None
    available = {s.id: s for s in list_pipelines(task=dataset["task"], input_kind=dataset.get("input_kind", "tabular"), include_optional=True)}
    ids = [f"{dataset['task']}.{dataset.get('input_kind', 'tabular')}.{p.get('representation', 'raw')}.{p['family']}" for p in patterns]
    # Keep absent identities in the registered plan: they must become explicit
    # failures rather than silently changing the intended reference portfolio.
    params = {identifier: p.get("params", {}) for identifier, p in zip(ids, patterns)}
    return ids, params


def register(config, output, *, repo):
    """Register all run identities without opening any TEST file.

    Dataset entries require a pre-existing TEST SHA-256 from provenance. Custom
    callers can hash their files separately before registration, but this phase
    never parses or opens the TEST path.
    """
    from .contracts import SearchSettings
    output = Path(output).resolve(); repo = Path(repo).resolve()
    if (output / "protocol.json").exists():
        raise AuditProtocolError("This study already has a protocol; use a new output directory for a new experiment.")
    datasets = json.loads(json.dumps(config.get("datasets", [])))
    variants = json.loads(json.dumps(config.get("variants", [])))
    seeds = config.get("seeds", [42])
    concurrency = config.get("max_concurrent_runs", 1)
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or not 1 <= concurrency <= 32:
        raise ValueError("max_concurrent_runs must be an integer from 1 to 32.")
    if not datasets or not variants or not seeds:
        raise ValueError("Declare datasets, variants, and seeds before fitting.")
    if len({_slug(d["name"]) for d in datasets}) != len(datasets) or len({_slug(v["name"]) for v in variants}) != len(variants):
        raise ValueError("Dataset and variant names must be unique after filename normalization.")
    if len(set(seeds)) != len(seeds) or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds):
        raise ValueError("Seeds must be distinct nonnegative integers.")
    for d in datasets:
        if d.get("task") not in {"classification", "regression"}:
            raise ValueError("Declare classification or regression for every benchmark task.")
        d.setdefault("input_kind", "tabular"); d.setdefault("split", "iid")
        d.setdefault("evidence_class", "independence_unverified")
        d.setdefault("evaluation_unit", "unspecified")
        metric = d.get("metric") or d.get("reference", {}).get("metric")
        if metric not in {"accuracy", "balanced_accuracy", "f1_macro", "rmse", "mae", "r2"}:
            raise ValueError("Audit plans require an explicit supported scalar metric.")
        if (d["task"] == "regression") != (metric in {"rmse", "mae", "r2"}):
            raise ValueError("The audit metric must match the declared task.")
        d["metric"] = metric
        for kind in ("train", "test"):
            item = d[kind]
            if not isinstance(item, dict) or not re.fullmatch(r"[a-fA-F0-9]{64}", item.get("sha256", "")):
                raise ValueError(f"Supply a provenance SHA-256 for {d['name']} {kind}; registration never opens TEST.")
            item["path"] = str(_resolve(repo, item["path"]))
            item["sha256"] = item["sha256"].lower()
        if d["train"]["path"] == d["test"]["path"] or d["train"]["sha256"] == d["test"]["sha256"]:
            raise ValueError("TRAIN and TEST must be different files with different content hashes.")
        if file_hash(d["train"]["path"]) != d["train"]["sha256"]:
            raise AuditProtocolError(f"TRAIN integrity failed for {d['name']}.")
        reference = d.get("reference", {})
        if reference and (reference.get("metric", metric) != metric or not math.isfinite(float(reference["score"]))):
            raise ValueError("The reference needs a finite score measured with the declared metric.")
        if reference:
            comparability = reference.get("comparability", "unknown")
            if comparability not in {"verified_comparable", "partially_comparable", "incomparable", "unknown", "unavailable"}:
                raise ValueError("Invalid reference comparability status.")
            if comparability == "verified_comparable" and not all(isinstance(reference.get(k), str) and reference[k].strip() for k in ("comparability_explanation", "provenance")):
                raise ValueError("A verified-comparable reference needs a provenance and comparability explanation.")
            published_reference_regret(reference["score"], reference["score"], metric, comparability=comparability)
    extra_exclusions = config.get('excluded_lineages', [])
    if not isinstance(extra_exclusions, list) or len(extra_exclusions) > 10000 or any(not isinstance(x,str) or not x.strip() or len(x)>256 for x in extra_exclusions):
        raise ValueError('Related lineage exclusions must be a list of nonempty lineage identifiers.')
    # A registered study may use only one immutable read-only local snapshot.
    # All evaluation lineages are excluded from its transfer queries.
    snapshot_config = config.get('experience_snapshot')
    frozen_experience = None
    snapshot_path = None
    if snapshot_config is not None:
        if not isinstance(snapshot_config,dict) or set(snapshot_config) != {'path'}:
            raise ValueError('Experience snapshot configuration must contain only a local path.')
        if any(not isinstance(d.get('lineage_id'),str) or not d['lineage_id'].strip() for d in datasets):
            raise ValueError('Each evaluation dataset needs a declared lineage for an experience audit.')
        from .experience import ExperienceStore
        from .data import load_dataset, dataset_fingerprint
        protected_fingerprints = []
        for dataset in datasets:
            train_data = load_dataset(dataset['train']['path'],target=dataset.get('target'),input_kind=dataset['input_kind'],
                                      group_column=dataset.get('group_column'),time_column=dataset.get('time_column'),features=dataset.get('features'))
            protected_fingerprints.append(dataset_fingerprint(train_data.X,train_data.y))
        source = _resolve(repo,snapshot_config['path'])
        output.mkdir(parents=True,exist_ok=True)
        snapshot_path = output / 'experience_snapshot.sqlite3'
        store = ExperienceStore(source,read_only=True)
        try:
            store.backup(snapshot_path)
        finally:
            store.close()
        frozen_experience = {'path':'experience_snapshot.sqlite3','sha256':file_hash(snapshot_path),
                             'excluded_lineages':sorted(set(d['lineage_id'] for d in datasets) | set(extra_exclusions)),
                             'excluded_fingerprints':sorted(set(protected_fingerprints)),
                             'mode':'read_only','same_task_resume':'disabled'}
    cortex_config = config.get('cortex_policy')
    research_config = config.get('local_research_policy')
    if cortex_config is not None and research_config is not None:
        raise ValueError('Choose either a pilot policy or an explicitly local research policy.')
    frozen_cortex = None
    if cortex_config is not None:
        if not isinstance(cortex_config,dict) or set(cortex_config)!={'package','keys'}:
            raise ValueError('Cortex policy needs a signed local package and trusted public-key file.')
        if any(not isinstance(d.get('lineage_id'),str) or not d['lineage_id'].strip() for d in datasets):
            raise ValueError('Cortex studies require a declared lineage for every evaluation dataset.')
        from paretosignal.cortex.packages import read_bounded_file, verify_package
        from paretosignal.cortex.trust import load_trusted_keys
        package_source = _resolve(repo,cortex_config['package']); key_source = _resolve(repo,cortex_config['keys'])
        raw = read_bounded_file(package_source); keys = load_trusted_keys(key_source)
        checked = verify_package(raw,keys)
        if any(g.get('private_aggregates') for g in checked['policy']['groups']):
            raise ValueError('A blinded Cortex audit cannot establish exclusions for private aggregate sources.')
        output.mkdir(parents=True,exist_ok=True)
        package_path=output/'cortex_package.json';key_path=output/'cortex_keys.json'
        with package_path.open('xb') as f: f.write(raw)
        with key_path.open('xb') as f: f.write(key_source.read_bytes())
        verify_package(read_bounded_file(package_path),load_trusted_keys(key_path))
        frozen_cortex={'package':{'path':package_path.name,'sha256':file_hash(package_path)},
                       'keys':{'path':key_path.name,'sha256':file_hash(key_path)},
                       'sequence':checked['manifest']['sequence'], 'validation_status':'experimental'}
    if research_config is not None:
        if not isinstance(research_config,dict) or set(research_config)!={'package','keys'}:
            raise ValueError('Local research policy needs a signed package and explicit local key file.')
        if any(not isinstance(d.get('lineage_id'),str) or not d['lineage_id'].strip() for d in datasets):
            raise ValueError('Research Cortex studies require a declared lineage for every evaluation dataset.')
        from paretosignal.cortex.packages import read_bounded_file
        from paretosignal.cortex.local_research import VerifiedLocalResearchPolicy
        from paretosignal.cortex.trust import load_trusted_keys
        package_source=_resolve(repo,research_config['package']);key_source=_resolve(repo,research_config['keys'])
        raw=read_bounded_file(package_source);checked=VerifiedLocalResearchPolicy(raw,load_trusted_keys(key_source))
        policy=json.loads(checked._bytes)
        if not frozen_experience:
            from .data import load_dataset, dataset_fingerprint
            protected_fingerprints=[]
            for dataset in datasets:
                train_data=load_dataset(dataset['train']['path'],target=dataset.get('target'),input_kind=dataset['input_kind'],
                    group_column=dataset.get('group_column'),time_column=dataset.get('time_column'),features=dataset.get('features'))
                protected_fingerprints.append(dataset_fingerprint(train_data.X,train_data.y))
        # A changed identity must not disguise the same known training corpus.
        for provenance in policy['provenance']:
            if provenance['training_fingerprint'] in protected_fingerprints:
                raise ValueError('Research policy contains an evaluation training fingerprint.')
        output.mkdir(parents=True,exist_ok=True)
        package_path=output/'local_research_package.json';key_path=output/'local_research_keys.json'
        with package_path.open('xb') as f:f.write(raw)
        with key_path.open('xb') as f:f.write(key_source.read_bytes())
        VerifiedLocalResearchPolicy(read_bounded_file(package_path),load_trusted_keys(key_path))
        frozen_cortex={'package':{'path':package_path.name,'sha256':file_hash(package_path)},
                       'keys':{'path':key_path.name,'sha256':file_hash(key_path)},
                       'sequence':0,'validation_status':'experimental'}
    jobs = []
    allowed = {f.name for f in fields(SearchSettings)}
    for d in datasets:
        for v in variants:
            role = v.get("role", "blind_search")
            if role not in {"blind_search", "fixed_portfolio", "reference_reproduction"}:
                raise ValueError("Use blind_search, fixed_portfolio, or reference_reproduction for variant role.")
            settings = dict(v.get("settings", {}))
            if settings.get('record_fixed_portfolio_training', False):
                raise ValueError('Registered audits cannot record fixed-portfolio training evidence.')
            use_cortex = v.get('use_cortex', False)
            if type(use_cortex) is not bool or (use_cortex and (frozen_cortex is None or role != 'blind_search')):
                raise ValueError('Cortex arms require a frozen signed policy and blind-search role.')
            cortex_mode = v.get('cortex_mode', 'empirical')
            if cortex_mode not in ('empirical', 'learned_research', 'conservative_research', 'validated_research', 'probe_research', 'profiled_probe_research', 'guarded_probe_research') or (cortex_mode != 'empirical' and (not use_cortex or research_config is None)):
                raise ValueError('Learned research routing requires a local research Cortex arm.')
            unknown = set(settings) - allowed
            if unknown:
                raise ValueError("Unknown search setting: " + ", ".join(sorted(unknown)))
            requested_mode = settings.get('experience_mode','off')
            if use_cortex:
                if requested_mode != 'off' or any(k in settings for k in ('lineage_id','excluded_lineages','excluded_fingerprints')):
                    raise ValueError('Cortex audit exclusions are controlled by the registered protocol.')
                settings.update(lineage_id=d['lineage_id'],excluded_lineages=sorted({x['lineage_id'] for x in datasets}|set(extra_exclusions)))
            if settings.get('resume_mode','off') != 'off' or settings.get('retain_checkpoints',False):
                raise ValueError('Registered audits do not allow same-task resume or checkpoint reuse.')
            if requested_mode != 'off':
                if requested_mode != 'read' or frozen_experience is None:
                    raise ValueError('Registered audits require experience off or a registered read-only snapshot.')
                if any(k in settings for k in ('experience_path','experience_snapshot_path','experience_snapshot_sha256','lineage_id','excluded_lineages','excluded_fingerprints')):
                    raise ValueError('Snapshot paths and lineage exclusions are controlled by the registered protocol.')
                if role != 'blind_search':
                    raise ValueError('Fixed-portfolio audit arms cannot use experience.')
                settings.update(experience_path=str(snapshot_path),experience_snapshot_path=str(snapshot_path),
                    experience_snapshot_sha256=frozen_experience['sha256'],lineage_id=d['lineage_id'],
                    excluded_lineages=frozen_experience['excluded_lineages'],excluded_fingerprints=frozen_experience['excluded_fingerprints'])
            # Common confirmation currently delivers one verified model and
            # deliberately cannot retain discovery candidates. Seal that model
            # for evaluation without pretending there is an audited pool.
            retain_candidates = settings.get('confirmation_mode', 'off') != 'common_cv'
            settings.update(history_path=None, retain_candidates=retain_candidates)
            candidates, parameters = _resolve_candidates(v, d)
            if candidates is not None:
                settings.update(candidate_ids=candidates, candidate_parameters=parameters,
                                search_policy="fixed_portfolio", ensemble=False)
            if role != "blind_search" and settings.get("search_policy") != "fixed_portfolio":
                raise ValueError("Portfolio and reproduction variants must use fixed_portfolio search.")
            if role == "blind_search" and settings.get("candidate_ids"):
                raise ValueError("An explicitly restricted portfolio must be labelled fixed_portfolio, not unrestricted blind_search.")
            for seed in seeds:
                current = SearchSettings(**{**settings, "seed": seed})
                # Empty/absent reference recipes are retained as unavailable
                # terminal outcomes. Other invalid settings are protocol errors.
                unavailable = role == "reference_reproduction" and not candidates
                if not unavailable:
                    current.validate()
                jobs.append({"run_id": f"{_slug(d['name'])}__{_slug(v['name'])}__s{seed}",
                             "dataset": d["name"], "variant": v["name"], "role": role,
                             "settings": current.to_dict(), "unavailable_reference": unavailable,
                             **({'use_cortex': True, 'cortex_mode': cortex_mode} if use_cortex else {})})
    random.Random(int(config.get("order_seed", 2026))).shuffle(jobs)
    plan = {"format": FORMAT, "created_at": now(), "name": config.get("name", "CeSR frozen model-selection audit"),
            "repo": str(repo), "datasets": datasets, "variants": variants, "seeds": seeds, "jobs": jobs,
            "source_files": source_snapshot(repo), "environment": environment_snapshot(),
            "order_seed": int(config.get("order_seed", 2026)), "max_concurrent_runs": concurrency,
            "experience_snapshot": frozen_experience,
            "rules": {"training_inputs": "TRAIN features/labels and predeclared task/settings only; reference scores are never supplied to AutoML.",
                      "test_boundary": "Every terminal training outcome and candidate model is sealed before TEST is opened.",
                      "selection": "The exported model is selected using TRAIN CV only and never replaced by the diagnostic TEST winner.",
                      "failures": "All declared fits remain in the denominator; no post-TEST retraining or substitution.",
                      "reference_fidelity": "Architecture availability and source-declared recipe configuration do not establish published-score reproduction.",
                      "compute": "Shared per-run wall budget and per-trial caps are recorded. max_concurrent_runs declares the orchestration ceiling; the coordinator must honor it when scheduling distinct run IDs. The built-in train command is serial. Backend compilation/cache state is not reset between runs; randomized job order does not eliminate warmup effects.",
                      "uncertainty": "No significance/equivalence against scalar publication scores. Paired IID bootstrap only when independent evaluation rows are explicitly declared.",
                      "reference_winner": "A best-of-published-methods point target has a retrospective selection advantage.",
                      "scope": "Protocol checks detect accidental changes, not malicious access to files in the same process."}}
    if frozen_cortex: plan['local_research_policy' if research_config is not None else 'cortex_policy'] = frozen_cortex
    plan["plan_sha256"] = digest(plan)
    write_json(output / "protocol.json", plan, exclusive=True)
    return plan


def _job_folder(output, job):
    return Path(output) / "runs" / job["run_id"]


def _reference_training_state(job, report):
    """Freeze a reference choice using TRAIN CV, separately from model delivery."""
    if job.get("role") != "reference_reproduction":
        return {"reference_completed": None, "reference_status": "not_applicable", "reference_candidate": None}
    from .metrics import loss_from_score
    requested = set(job.get("settings", {}).get("candidate_ids") or [])
    records = [r for r in report.get("candidate_artifacts", [])
               if r.get("pipeline_id") in requested and r.get("stage") != "screen"
               and r.get("model_path") and r.get("model_sha256")
               and r.get("score") is not None and math.isfinite(float(r["score"]))]
    selected = min(records, key=lambda r: (loss_from_score(r["score"], report["metric"]), int(r["trial"]))) if records else None
    return {"reference_completed": bool(records),
            "reference_status": "training_complete" if records else "reference_not_completed",
            "requested_reference_ids": sorted(requested),
            "completed_reference_ids": sorted({r["pipeline_id"] for r in records}),
            "reference_candidate": selected,
            "reference_choice_rule": "Lowest TRAIN-CV objective loss among completed requested reference recipes; frozen before TEST. The delivered model is unchanged."}


def _verify_artifacts(folder, receipt):
    for relative, expected in receipt.get("artifact_hashes", {}).items():
        path = _inside(folder, relative)
        if not path.is_file() or file_hash(path) != expected:
            raise AuditProtocolError("Frozen artifact changed: " + str(path))


def _require_verified_confirmation(report, audit):
    """A completed confirmation cannot enter a sealed study with invalid evidence."""
    confirmation = report.get("confirmation", {})
    if confirmation.get("status") == "complete" or report.get("validation_score_kind") == "confirmation_cv":
        result = audit.get("selection", {}).get("confirmation_audit") or {}
        if result.get("status") != "verified":
            raise AuditProtocolError("Completed confirmation failed its training evidence audit.")


def train_registered(output, *, run_ids=None, progress_callback=None):
    """Complete each requested predeclared fit once; never open TEST."""
    from .contracts import SearchSettings, TaskSpec
    from .data import load_dataset
    from .engine import AutoML
    output = Path(output).resolve(); plan = _load_plan(output)
    if (output / "seal.json").exists() or (output / "evaluation_started.json").exists():
        raise AuditProtocolError("Training is closed: this study has been sealed or evaluated.")
    wanted = set(run_ids) if run_ids else None
    known = {j["run_id"] for j in plan["jobs"]}
    if wanted and not wanted <= known:
        raise ValueError("Unknown registered run: " + ", ".join(sorted(wanted-known)))
    by_dataset = {d["name"]: d for d in plan["datasets"]}
    receipts = []
    for job in plan["jobs"]:
        if wanted and job["run_id"] not in wanted:
            continue
        folder = _job_folder(output, job); receipt_path = folder / "training_receipt.json"
        if receipt_path.exists():
            existing = read_json(receipt_path)
            if existing.get("plan_sha256") != plan["plan_sha256"]:
                raise AuditProtocolError("A training receipt belongs to another plan.")
            _verify_artifacts(folder, existing); receipts.append(existing); continue
        _load_plan(output)
        if (folder / "training_started.json").exists():
            raise AuditProtocolError(f"Interrupted or active run {job['run_id']}. Close it explicitly as failed; it cannot silently restart.")
        write_json(folder / "training_started.json", {"run_id": job["run_id"], "started_at": now(),
                   "plan_sha256": plan["plan_sha256"], "test_opened": False}, exclusive=True)
        d = by_dataset[job["dataset"]]; started = time.monotonic(); engine = None
        receipt = {"format": FORMAT, **job, "plan_sha256": plan["plan_sha256"],
                   "started_at": now(), "test_opened": False, "train_sha256": d["train"]["sha256"]}
        try:
            if job.get("unavailable_reference"):
                raise ValueError("No registry recipe maps to this reference; reproduction was not attempted.")
            if file_hash(d["train"]["path"]) != d["train"]["sha256"]:
                raise AuditProtocolError("Training data changed after registration.")
            ds = load_dataset(d["train"]["path"], target=d.get("target"), input_kind=d["input_kind"],
                              group_column=d.get("group_column"), time_column=d.get("time_column"), features=d.get("features"))
            if ds.task_hint and ds.task_hint != d["task"]:
                raise ValueError("File task metadata conflicts with the registered task.")
            task = TaskSpec(goal=d.get("goal", "Predict the labelled outcome from the supplied examples."), task=d["task"],
                            input_kind=ds.input_kind, target=ds.target, metric=d["metric"], split=d["split"],
                            group_column=d.get("group_column"), time_column=d.get("time_column"), gap=int(d.get("gap", 0)),
                            prefer_equation=d.get('prefer_equation', False))
            cortex_policy = None
            if job.get('use_cortex'):
                from paretosignal.cortex.packages import VerifiedPolicy, read_bounded_file
                from paretosignal.cortex.trust import load_trusted_keys
                frozen=plan.get('cortex_policy') or plan.get('local_research_policy')
                raw=read_bounded_file(_inside(output,frozen['package']['path']))
                keys=load_trusted_keys(_inside(output,frozen['keys']['path']))
                if plan.get('local_research_policy'):
                    from paretosignal.cortex.local_research import VerifiedLocalResearchPolicy
                    cortex_policy=VerifiedLocalResearchPolicy(raw,keys)
                    if job.get('cortex_mode', 'empirical') == 'learned_research':
                        from paretosignal.cortex.learned_research import LearnedResearchPolicy
                        cortex_policy=LearnedResearchPolicy(cortex_policy)
                    elif job.get('cortex_mode', 'empirical') == 'conservative_research':
                        from paretosignal.cortex.learned_research import ConservativeResearchPolicy
                        cortex_policy=ConservativeResearchPolicy(cortex_policy)
                    elif job.get('cortex_mode', 'empirical') == 'validated_research':
                        from paretosignal.cortex.learned_research import ValidatedResearchPolicy
                        cortex_policy=ValidatedResearchPolicy(cortex_policy)
                    elif job.get('cortex_mode', 'empirical') == 'probe_research':
                        from paretosignal.cortex.probe_research import ProbeResearchPolicy
                        cortex_policy=ProbeResearchPolicy(cortex_policy)
                    elif job.get('cortex_mode', 'empirical') == 'profiled_probe_research':
                        from paretosignal.cortex.probe_research import ProfiledProbeResearchPolicy
                        cortex_policy=ProfiledProbeResearchPolicy(cortex_policy)
                    elif job.get('cortex_mode', 'empirical') == 'guarded_probe_research':
                        from paretosignal.cortex.probe_research import GuardedProbeResearchPolicy
                        cortex_policy=GuardedProbeResearchPolicy(cortex_policy)
                else:
                    cortex_policy=VerifiedPolicy(raw,keys)
            engine = AutoML(task, SearchSettings(**job["settings"]), policy_snapshot=cortex_policy)
            def progress(event):
                value = {"at": now(), **json_safe(event)}
                with (folder / "events.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(value, allow_nan=False) + "\n")
                if progress_callback:
                    progress_callback({"run_id": job["run_id"], **value})
            engine.fit(ds.X, ds.y, groups=ds.groups, times=ds.times, feature_names=ds.feature_names,
                       output_dir=folder / "bundle", progress_callback=progress)
            audit = summarize_run(engine.report_, engine.leaderboard_, engine.routing_)
            _require_verified_confirmation(engine.report_, audit)
            order = getattr(engine, "_training_order", np.arange(len(ds.y)))
            audit["validation_integrity"] = audit_split_membership(engine.report_["validation"], n_rows=len(ds.y),
                groups=None if ds.groups is None else np.asarray(ds.groups)[order],
                times=None if ds.times is None else np.asarray(ds.times)[order])
            if audit["validation_integrity"]["status"] == "failed":
                raise AuditProtocolError("Recorded validation boundaries failed the independent audit.")
            audit["reference_coverage"] = reference_coverage(d.get("reference", {}).get("methods", []), d["task"],
                ds.input_kind, report=engine.report_, recipes=d.get("reference", {}).get("recipes", []))
            write_json(folder / "search_audit.json", audit)
            artifacts = {p.relative_to(folder).as_posix(): file_hash(p)
                         for p in sorted((folder / "bundle").rglob("*")) if p.is_file()}
            receipt.update(status="complete", model_delivery_status="complete",
                           **_reference_training_state(job, engine.report_),
                           selected_pipeline=engine.report_["selected_pipeline"],
                           global_intelligence=engine.report_.get('global_intelligence'),
                           experience=engine.report_.get('experience'),
                           selection_score=engine.report_["validation_score"], metric=d["metric"],
                           n_train=len(ds.y), feature_names=ds.feature_names, input_kind=ds.input_kind,
                           classes=None if engine.classes_ is None else engine.classes_.tolist(),
                           train_target_range=[float(np.min(ds.y)), float(np.max(ds.y))] if d["task"] == "regression" else None,
                           bundle="bundle", artifact_hashes=artifacts,
                           candidate_count=len(engine.report_.get("candidate_artifacts", [])), audit=audit,
                           reference_recipe_fidelity=[r.get("fidelity", "architecture_only") for r in d.get("reference", {}).get("recipes", [])]
                            )
        except Exception as exc:
            receipt.update(status="failed", model_delivery_status="failed",
                           reference_completed=False if job.get("role") == "reference_reproduction" else None,
                           reference_status="training_failed" if job.get("role") == "reference_reproduction" else "not_applicable",
                           error=f"{type(exc).__name__}: {exc}", artifact_hashes={},
                           failure_kind="reference_unavailable" if job.get("unavailable_reference") else "training_failure")
            (folder / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
            if engine is not None and hasattr(engine, "leaderboard_"):
                write_json(folder / "failed_search_trace.json", engine.leaderboard_)
        receipt.update(completed_at=now(), wall_s=time.monotonic()-started)
        write_json(receipt_path, receipt, exclusive=True); receipts.append(receipt)
    return receipts


def close_interrupted(output, run_id):
    """Record an interrupted fit as a terminal failure without retrying it."""
    output = Path(output).resolve(); plan = _load_plan(output)
    if (output / "seal.json").exists() or (output / "evaluation_started.json").exists():
        raise AuditProtocolError("Training outcomes cannot change after sealing.")
    job = next((j for j in plan["jobs"] if j["run_id"] == run_id), None)
    if job is None:
        raise ValueError("Unknown run.")
    folder = _job_folder(output, job)
    if not (folder / "training_started.json").exists() or (folder / "training_receipt.json").exists():
        raise AuditProtocolError("Only an interrupted run without a terminal receipt can be closed.")
    receipt = {"format": FORMAT, **job, "plan_sha256": plan["plan_sha256"], "status": "failed",
               "error": "Interrupted training was closed without retry.", "test_opened": False,
               "model_delivery_status": "failed",
               "reference_completed": False if job.get("role") == "reference_reproduction" else None,
               "reference_status": "training_failed" if job.get("role") == "reference_reproduction" else "not_applicable",
               "completed_at": now(), "wall_s": None, "artifact_hashes": {}}
    write_json(folder / "training_receipt.json", receipt, exclusive=True)
    return receipt


def seal(output):
    output = Path(output).resolve(); plan = _load_plan(output)
    if (output / "evaluation_started.json").exists():
        raise AuditProtocolError("Cannot change the training seal after TEST evaluation started.")
    entries = []
    for job in plan["jobs"]:
        folder = _job_folder(output, job); path = folder / "training_receipt.json"
        if not path.is_file():
            raise AuditProtocolError(f"Every registered training outcome must finish before sealing; missing {job['run_id']}.")
        receipt = read_json(path)
        if receipt.get("status") not in {"complete", "failed"} or receipt.get("plan_sha256") != plan["plan_sha256"] or receipt.get("test_opened") is not False:
            raise AuditProtocolError("A receipt violates the registered training boundary.")
        _verify_artifacts(folder, receipt)
        entries.append({"run_id": job["run_id"], "status": receipt["status"],
                        "receipt_sha256": file_hash(path), "artifact_hashes": receipt.get("artifact_hashes", {})})
    result = {"format": FORMAT, "plan_sha256": plan["plan_sha256"], "sealed_at": now(),
              "all_training_finished_before_test": True, "runs": entries}
    result["seal_sha256"] = digest(result)
    write_json(output / "seal.json", result, exclusive=True)
    return result


def verify_seal(output):
    output = Path(output).resolve(); plan = _load_plan(output)
    if not (output / "seal.json").is_file():
        raise AuditProtocolError("TEST evaluation requires a seal for every registered training outcome.")
    frozen = read_json(output / "seal.json")
    if frozen.get("seal_sha256") != digest({k: v for k, v in frozen.items() if k != "seal_sha256"}) or frozen.get("plan_sha256") != plan["plan_sha256"]:
        raise AuditProtocolError("The training seal changed or belongs to another protocol.")
    expected = {j["run_id"] for j in plan["jobs"]}
    if {r["run_id"] for r in frozen["runs"]} != expected:
        raise AuditProtocolError("The seal does not cover every registered run.")
    for row in frozen["runs"]:
        folder = output / "runs" / row["run_id"]; path = folder / "training_receipt.json"
        if file_hash(path) != row["receipt_sha256"]:
            raise AuditProtocolError("A sealed training receipt changed.")
        _verify_artifacts(folder, row)
    return plan, frozen


def _evaluate_frozen(model, X, y, task, metric, train_range, unit):
    from .artifacts import evaluate_model
    result = evaluate_model(model, X, y)
    score = result["metrics"].get(metric)
    if score is None or not math.isfinite(float(score)):
        raise ValueError("The frozen model did not produce a finite audit metric.")
    prediction = model.predict(X)
    analysis = error_analysis(y, prediction, task, class_names=model.classes_, train_target_range=train_range,
                              evaluation_unit=unit)
    return float(score), result, prediction, analysis


def evaluate_registered(output):
    """Open TEST only after verifying every frozen fit and candidate artifact."""
    import joblib
    import pandas as pd
    from .artifacts import load_bundle
    from .data import load_dataset
    output = Path(output).resolve(); plan, frozen = verify_seal(output)
    marker = output / "evaluation_started.json"
    if not marker.exists():
        write_json(marker, {"started_at": now(), "plan_sha256": plan["plan_sha256"],
                           "seal_sha256": frozen["seal_sha256"]}, exclusive=True)
    elif read_json(marker).get("seal_sha256") != frozen["seal_sha256"]:
        raise AuditProtocolError("Evaluation marker belongs to another seal.")
    datasets = {d["name"]: d for d in plan["datasets"]}; loaded = {}; outcomes = []
    for job in plan["jobs"]:
        folder = _job_folder(output, job); path = folder / "evaluation.json"
        if path.exists():
            prior = read_json(path)
            if prior.get("seal_sha256") != frozen["seal_sha256"]:
                raise AuditProtocolError("An evaluation belongs to another training seal.")
            outcomes.append(prior); continue
        receipt = read_json(folder / "training_receipt.json"); d = datasets[job["dataset"]]
        result = {"format": FORMAT, "run_id": job["run_id"], "dataset": d["name"], "variant": job["variant"],
                  "role": job["role"], "seed": job["settings"]["seed"], "metric": d["metric"],
                  "evidence_class": d["evidence_class"], "plan_sha256": plan["plan_sha256"],
                  "seal_sha256": frozen["seal_sha256"], "model_refitted": False,
                  "selection_changed": False, "training_wall_s": receipt.get("wall_s"), "started_at": now(),
                  "model_delivery_status": receipt.get("model_delivery_status", receipt["status"]),
                  "reference_completed": receipt.get("reference_completed"),
                  "reference_status": receipt.get("reference_status", "not_applicable"),
                  "delivered_pipeline": receipt.get("selected_pipeline")}
        if receipt["status"] != "complete":
            result.update(status="training_failed", error=receipt.get("error"), score=None,
                          comparison=compare_reference(None, d.get("reference", {}).get("score"), d["metric"]), candidates=[])
        elif job["role"] == "reference_reproduction" and not receipt.get("reference_completed"):
            # A successfully delivered baseline is not a reproduced reference.
            # No TEST read is needed when the required model never finished.
            result.update(status="reference_not_completed", score=None,
                          error="No requested reference recipe completed full validation and training; baseline delivery does not count as reference reproduction.",
                          comparison=compare_reference(None, d.get("reference", {}).get("score"), d["metric"]),
                          candidates=[], reference_recipe={"requested_ids": receipt.get("requested_reference_ids", []),
                              "completed_ids": [], "published_recipe_reproduced": False,
                              "architecture_candidate_reached_point": False})
        else:
            try:
                if d["name"] not in loaded:
                    # First opening of TEST by this runner occurs here, after
                    # verify_seal has validated all registered terminal fits.
                    if file_hash(d["test"]["path"]) != d["test"]["sha256"]:
                        raise AuditProtocolError("TEST bytes do not match registered provenance.")
                    loaded[d["name"]] = load_dataset(d["test"]["path"], target=d.get("target"), input_kind=d["input_kind"],
                        group_column=d.get("group_column"), time_column=d.get("time_column"), features=d.get("features"))
                ds = loaded[d["name"]]; bundle = load_bundle(folder / receipt["bundle"])
                primary_model = bundle.model
                primary_pipeline = receipt["selected_pipeline"]
                primary_cv_score = receipt["selection_score"]
                is_reference = job["role"] == "reference_reproduction"
                if is_reference:
                    candidate = receipt.get("reference_candidate")
                    if not candidate:
                        raise AuditProtocolError("Reference completion was recorded without a frozen reference candidate.")
                    reference_path = _inside(folder / receipt["bundle"], candidate["model_path"])
                    if file_hash(reference_path) != candidate["model_sha256"]:
                        raise AuditProtocolError("The frozen reference candidate changed.")
                    primary_model = joblib.load(reference_path)
                    primary_pipeline = {k: candidate.get(k) for k in ("trial", "pipeline_id", "name", "family", "representation", "params", "seed")}
                    primary_cv_score = candidate["score"]
                score, evidence, prediction, analysis = _evaluate_frozen(primary_model, ds.X, ds.y, d["task"], d["metric"], receipt.get("train_target_range"), d["evaluation_unit"])
                pd.DataFrame({"row": np.arange(len(ds.y)), "actual": ds.y, "prediction": prediction}).to_csv(folder / "selected_predictions.csv", index=False)
                if file_hash(d["train"]["path"]) != d["train"]["sha256"]:
                    raise AuditProtocolError("TRAIN bytes changed after fitting; overlap provenance cannot be checked.")
                train_ds = load_dataset(d["train"]["path"], target=d.get("target"), input_kind=d["input_kind"],
                    group_column=d.get("group_column"), time_column=d.get("time_column"), features=d.get("features"))
                overlap = overlap_diagnostic(train_ds.X, train_ds.y, ds.X, ds.y, train_groups=train_ds.groups, test_groups=ds.groups)
                result.update(status="complete", score=score, metrics=evidence["metrics"], errors=analysis, n_test=len(ds.y),
                              overlap=overlap,
                              selected_pipeline=receipt["selected_pipeline"], evaluated_pipeline=primary_pipeline,
                              score_source="frozen_requested_reference_candidate" if is_reference else "frozen_delivered_model",
                              reference_status="evaluated" if is_reference else "not_applicable",
                              selection_score=primary_cv_score, delivered_selection_score=receipt["selection_score"],
                              comparison=compare_reference(score, d.get("reference", {}).get("score"), d["metric"]))
                candidate_rows = [{"candidate_id": "reference_selected" if is_reference else "selected", "pipeline_id": primary_pipeline.get("pipeline_id"),
                                   "params": primary_pipeline.get("params", {}), "seed": job["settings"]["seed"],
                                   "status": "complete", "score": score, "deployed_choice": not is_reference,
                                   "reference_choice": is_reference}]
                for item in bundle.report.get("candidate_artifacts", []):
                    row = {"candidate_id": f"trial-{item['trial']}", **{k: item.get(k) for k in ("pipeline_id", "name", "params", "seed", "stage", "feasible")},
                           "selection_cv_score": item.get("score"), "deployed_choice": False}
                    try:
                        candidate_path = _inside(folder / receipt["bundle"], item["model_path"])
                        if file_hash(candidate_path) != item["model_sha256"]:
                            raise AuditProtocolError("Retained candidate hash mismatch.")
                        model = joblib.load(candidate_path)
                        candidate_score, _, candidate_prediction, _ = _evaluate_frozen(model, ds.X, ds.y, d["task"], d["metric"], receipt.get("train_target_range"), d["evaluation_unit"])
                        row.update(status="complete", score=candidate_score, recipe_signature=candidate_signature(row))
                        pd.DataFrame({"row": np.arange(len(ds.y)), "actual": ds.y, "prediction": candidate_prediction}).to_csv(folder / f"candidate-{item['trial']}-predictions.csv", index=False)
                    except Exception as exc:
                        row.update(status="evaluation_failed", score=None, error=f"{type(exc).__name__}: {exc}")
                    candidate_rows.append(row)
                result["candidates"] = candidate_rows
                regret_rows = ([r for r in candidate_rows if r.get("pipeline_id") in set(job["settings"].get("candidate_ids") or [])]
                               if is_reference else candidate_rows)
                if not job["settings"]["retain_candidates"]:
                    unavailable = {"value": None, "status": "not_measurable", "evaluated_candidates": 0,
                                   "use": "diagnostic_only", "pool": "not_retained",
                                   "reason": "This registered confirmation run sealed only the delivered model."}
                    result["selector_regret"] = dict(unavailable)
                    result["feasible_selector_regret"] = dict(unavailable)
                else:
                    result["selector_regret"] = selector_regret(score, regret_rows, d["metric"])
                    result["selector_regret"]["pool"] = "requested_reference_recipes" if is_reference else "retained_completed_candidates"
                    feasible_rows = [r for r in regret_rows if r.get("feasible", True)]
                    result["feasible_selector_regret"] = selector_regret(score, feasible_rows, d["metric"])
                result["reference_uncertainty"] = {"available": False,
                    "reason": "Only a scalar publication point is supplied; per-example published predictions and repeated training outcomes are unavailable."}
                if job["role"] == "reference_reproduction":
                    requested = set(job["settings"].get("candidate_ids") or [])
                    completed = {r.get("pipeline_id") for r in candidate_rows if r.get("status") == "complete"}
                    reference_rows = [r for r in candidate_rows if r.get("pipeline_id") in requested and r.get("status") == "complete"]
                    result["reference_recipe"] = {"requested_ids": sorted(requested), "completed_ids": sorted(requested & completed),
                         "configured_fidelity": receipt.get("reference_recipe_fidelity", []),
                         "published_recipe_reproduced": False,
                         "architecture_candidate_reached_point": any(compare_reference(r["score"], d["reference"]["score"], d["metric"])["reference_met"] for r in reference_rows),
                         "note": "A completed matching architecture or matching point does not verify every original publication training detail."}
            except Exception as exc:
                result.update(status="evaluation_failed", score=None,
                              reference_status="evaluation_failed" if job["role"] == "reference_reproduction" else "not_applicable",
                              error=f"{type(exc).__name__}: {exc}",
                              comparison=compare_reference(None, d.get("reference", {}).get("score"), d["metric"]), candidates=[])
        reference = d.get("reference", {})
        result["published_reference_regret"] = published_reference_regret(
            result.get("score"), reference.get("score"), d["metric"],
            comparability=reference.get("comparability", "unknown"))
        result["completed_at"] = now()
        write_json(path, result, exclusive=True); outcomes.append(result)
    summary = summarize_study(plan, outcomes, output)
    write_json(output / "summary.json", summary)
    (output / "SUMMARY.md").write_text(render_summary(summary), encoding="utf-8")
    return summary


def summarize_study(plan, outcomes, output=None):
    """Keep failed tasks in declared denominators; separate reference-informed runs."""
    grouped = []
    for variant in plan["variants"]:
        rows = [r for r in outcomes if r["variant"] == variant["name"]]
        registered = sum(j["variant"] == variant["name"] for j in plan["jobs"])
        with_target = [r for r in rows if r.get("comparison", {}).get("reference_score") is not None]
        expected_target = sum(bool(d.get("reference")) for d in plan["datasets"]) * len(plan["seeds"])
        reached = sum(r.get("comparison", {}).get("reference_met") is True for r in rows)
        grouped.append({"variant": variant["name"], "role": variant.get("role", "blind_search"),
                        "registered_runs": registered, "evaluated_runs": len(rows),
                        "successful_models": sum(r["status"] == "complete" for r in rows),
                        "delivered_models": sum(r.get("model_delivery_status") == "complete" for r in rows),
                        "reference_completed_runs": sum(r.get("reference_completed") is True for r in rows) if variant.get("role") == "reference_reproduction" else None,
                        "reference_denominator": expected_target, "reference_reached": reached,
                        "strict_match_or_beat_rate": reached/expected_target if expected_target else None,
                        "all_registered_outcomes_present": len(rows) == registered,
                        "summed_training_wall_s": sum(r.get("training_wall_s") or 0 for r in rows),
                        "mean_selector_regret": float(np.mean([r["selector_regret"]["value"] for r in rows if r.get("selector_regret", {}).get("value") is not None])) if any(r.get("selector_regret", {}).get("value") is not None for r in rows) and len({r["metric"] for r in rows}) == 1 and rows[0]["metric"] in {"accuracy", "balanced_accuracy", "f1_macro"} else None})
    diagnoses = []
    for d in plan["datasets"]:
        for seed in plan["seeds"]:
            rows = [r for r in outcomes if r["dataset"] == d["name"] and r["seed"] == seed]
            pool = [(r, c) for r in rows for c in r.get("candidates", []) if c.get("status") == "complete"]
            from .metrics import loss_from_score
            best = min(pool, key=lambda x: loss_from_score(x[1]["score"], d["metric"])) if pool else None
            found_parity = bool(best and d.get("reference") and compare_reference(best[1]["score"], d["reference"]["score"], d["metric"])["reference_met"])
            for row in rows:
                if row.get("role") == "reference_reproduction":
                    continue
                within = row.get("selector_regret", {})
                if row.get("comparison", {}).get("reference_met") is True:
                    finding = "selected_model_reached_reference"
                elif within.get("best_audit_score") is not None and d.get("reference") and compare_reference(within["best_audit_score"], d["reference"]["score"], d["metric"])["reference_met"]:
                    finding = "completed_candidate_reached_reference_but_selection_missed"
                elif found_parity:
                    finding = "competitive_candidate_found_in_other_registered_run"
                else:
                    finding = "tested_portfolio_has_not_demonstrated_reference_parity"
                diagnoses.append({"dataset": d["name"], "seed": seed, "variant": row["variant"], "finding": finding,
                                  "best_audited_score": best[1]["score"] if best else None,
                                  "best_audited_variant": best[0]["variant"] if best else None,
                                  "scope": "Retrospective finite-pool diagnosis. Cross-run differences may combine coverage, training recipes, budgets, and randomness; they do not establish a single cause."})
    concise = [{k: r.get(k) for k in ("run_id", "dataset", "variant", "role", "seed", "status", "score", "metric", "selection_score", "training_wall_s", "selected_pipeline", "evaluated_pipeline", "delivered_pipeline", "model_delivery_status", "reference_completed", "reference_status", "score_source", "comparison", "published_reference_regret", "selector_regret", "feasible_selector_regret", "reference_recipe", "error")}
               for r in outcomes]
    pairs = []
    if output is not None:
        import pandas as pd
        by_dataset = {d["name"]: d for d in plan["datasets"]}
        for a in outcomes:
            if a["status"] != "complete" or a["role"] != "blind_search":
                continue
            for b in outcomes:
                if b["status"] != "complete" or b["role"] != "blind_search" or (a["dataset"], a["seed"]) != (b["dataset"], b["seed"]) or a["variant"] >= b["variant"]:
                    continue
                d = by_dataset[a["dataset"]]
                csv_options = {"dtype": {"actual": str, "prediction": str}, "keep_default_na": False} if d["task"] == "classification" else {}
                pa = pd.read_csv(Path(output)/"runs"/a["run_id"]/"selected_predictions.csv", **csv_options)
                pb = pd.read_csv(Path(output)/"runs"/b["run_id"]/"selected_predictions.csv", **csv_options)
                if len(pa) != len(pb) or not np.array_equal(pa["actual"].to_numpy(), pb["actual"].to_numpy()):
                    raise AuditProtocolError("Paired evaluations do not contain the same labels in the same order.")
                interval = (paired_score_interval(pa["actual"], pa["prediction"], pb["prediction"], d["task"],
                                                seed=a["seed"], evaluation_unit=d["evaluation_unit"])
                            if d["metric"] in {"accuracy", "rmse"} else {"available": False, "reason": "This objective has no implemented paired resampling analysis."})
                pairs.append({"dataset": d["name"], "seed": a["seed"], "variant_a": a["variant"], "variant_b": b["variant"], "interval": interval})
    return {"format": FORMAT, "name": plan["name"], "completed_at": now(), "plan_sha256": plan["plan_sha256"],
            "evidence_classes": sorted({d["evidence_class"] for d in plan["datasets"]}),
            "registered_runs": len(plan["jobs"]), "completed_outcomes": len(outcomes),
            "variants": grouped, "runs": concise, "diagnoses": diagnoses, "paired_comparisons": pairs,
            "limitations": ["Published targets are scalar point references; no equivalence or significance against them is established.",
                            "The best audited candidate is retrospective diagnostic evidence, never the deployed selection.",
                            "Reference reproduction variants are reference-informed and excluded from blind-search claims. Their score comes from a TRAIN-CV-frozen requested reference candidate; successful baseline delivery never counts as reference completion.",
                            "RMSE magnitudes are not averaged across datasets with different target units.",
                            "Single-seed development re-evaluations do not establish consistency on unseen dataset families.",
                            "Backend caches are not reset between runs; compilation and process startup contribute to the measured budgets."]}


def render_summary(summary):
    lines = ["# CeSR frozen model-selection audit", "", summary["name"], "",
             "Evidence: " + ", ".join(summary["evidence_classes"]), "",
             "Every registered training outcome was frozen before TEST evaluation. The delivered model remains the TRAIN-CV choice.", "",
             "| Variant | Role | Targets reached | Successful models | Training seconds |", "|---|---|---:|---:|---:|"]
    for v in summary["variants"]:
        lines.append(f"| {v['variant']} | {v['role']} | {v['reference_reached']}/{v['reference_denominator']} | {v['successful_models']}/{v['registered_runs']} | {v['summed_training_wall_s']:.2f} |")
    lines += ["", "## Frozen outcomes", "", "| Dataset | Variant | Status | Metric | Score | Reference | Selector regret |", "|---|---|---|---|---:|---:|---:|"]
    for r in summary["runs"]:
        val = lambda x: "—" if x is None else f"{x:.7g}"
        lines.append(f"| {r['dataset']} | {r['variant']} | {r['status']} | {r['metric']} | {val(r.get('score'))} | {val((r.get('comparison') or {}).get('reference_score'))} | {val((r.get('selector_regret') or {}).get('value'))} |")
    lines += ["", "## Interpretation", ""]
    for d in summary["diagnoses"]:
        lines.append(f"- **{d['dataset']} / {d['variant']} / seed {d['seed']}**: {d['finding'].replace('_', ' ')}.")
    lines += ["", "## Limits", ""] + ["- " + s for s in summary["limitations"]]
    return "\n".join(lines) + "\n"


def public_config(repo, *, datasets=None, budgets=(120,), policies=("legacy", "coverage_first", "uniform"),
                  seeds=(42,), include_portfolio=False, include_reference=False, portfolio_budget=600,
                  trial_timeout_s=None):
    """Build a development protocol from archived original-split provenance."""
    repo = Path(repo)
    prior = read_json(repo / "reports/v13_fresh/study_plan.json")
    references = {d["name"]: d for d in read_json(repo / "reports/v13_fresh/sources/published_comparators.json")["datasets"]}
    wanted = set(datasets or PUBLIC_DATASETS)
    if not wanted <= set(PUBLIC_DATASETS):
        raise ValueError("Choose archived public datasets: " + ", ".join(PUBLIC_DATASETS))
    data = []
    for old in prior["datasets"]:
        if old["name"] not in wanted:
            continue
        ref = references[old["name"]]; recipes = []
        for method in ref["published_models"]:
            families = REFERENCE_FAMILIES.get(_key(method), ())
            if families:
                family = families[0]
                recipes.append({"pipeline_id": f"{old['task']}.signal_window.raw.{family}", "params": {},
                    "fidelity": "reference_architecture_defaults", "source": f"doi:{ref['paper_doi']}",
                    "note": "Current adapter defaults; original publication settings have not been fully reconstructed."})
        recipes = list({r["pipeline_id"]: r for r in recipes}.values())
        data.append({"name": old["name"], "task": old["task"], "metric": ref["metric"],
                     "input_kind": "signal_window", "split": "iid", "evaluation_unit": "unspecified",
                     "evidence_class": "development_re_evaluation",
                     "train": {"path": old["train"]["path"], "sha256": old["train"]["sha256"]},
                     "test": {"path": old["test"]["path"], "sha256": old["test"]["sha256"]},
                     "reference": {"score": ref["published_value"], "metric": ref["metric"], "methods": ref["published_models"],
                                   "source": f"doi:{ref['paper_doi']}", "recipes": recipes,
                                   "comparison": "Archived original-split best-of-methods point; compute is not matched."}})
    variants = []
    for budget in budgets:
        for policy in policies:
            if policy not in {"legacy", "coverage_first", "uniform"}:
                raise ValueError("Use legacy, coverage_first, or uniform policies.")
            variants.append({"name": f"{policy}_{float(budget):g}s", "role": "blind_search", "settings": {
                "time_budget_s": float(budget), "trial_timeout_s": float(trial_timeout_s or max(30, float(budget)/2)),
                "max_trials": max(40, int(float(budget)/3)), "shortlist_size": 24, "folds": 3, "finalists": 4,
                "selection_tolerance": 0, "memory_limit_mb": 3072, "threads_per_trial": 1,
                "symbolic": "off", "signal_backends": True, "search_policy": "legacy" if policy == "legacy" else "coverage_first",
                "routing": "uniform" if policy == "uniform" else "adaptive"}})
    portfolio = {
        "classification": [{"family": f, "representation": v} for f,v in (
            ("logistic","raw"),("logistic","fft"),("rbf_svm","raw"),("extra_trees","stats"),
            ("minirocket","raw"),("multirocket","raw"),("hydra","raw"),("mr_hydra","raw"),("weasel2","raw"),("drcif","raw"))],
        "regression": [{"family": f, "representation": v} for f,v in (
            ("ridge","raw"),("ridge","fft"),("extra_trees","stats"),("kernel_ridge","stats"),
            ("rotation_forest","raw"),("rotation_forest","catch24"),("minirocket","raw"),("drcif","raw"),("tsf","raw"),("freshprince","raw"))],
    }
    common = {"time_budget_s": float(portfolio_budget), "trial_timeout_s": max(60.0, float(portfolio_budget)/3),
              "max_trials": 30, "shortlist_size": 24, "folds": 3, "finalists": 4, "ensemble": False,
              "selection_tolerance": 0, "memory_limit_mb": 3072, "threads_per_trial": 1,
              "symbolic": "off", "signal_backends": True, "search_policy": "fixed_portfolio"}
    if include_portfolio:
        variants.append({"name": f"portfolio_{float(portfolio_budget):g}s", "role": "fixed_portfolio", "settings": common, "portfolio": portfolio})
    if include_reference:
        variants.append({"name": f"reference_architecture_{float(portfolio_budget):g}s", "role": "reference_reproduction", "settings": common})
    return {"name": "Archived public tasks: search, allocation, and candidate-capability audit",
            "datasets": data, "variants": variants, "seeds": list(seeds), "order_seed": 2026}
