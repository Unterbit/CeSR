"""Small, serializable contracts shared by the AutoML components."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any


@dataclass
class TaskSpec:
    goal: str = ""
    task: str = "auto"
    input_kind: str = "auto"
    target: str | None = None
    features: list[str] | None = None
    group_column: str | None = None
    time_column: str | None = None
    split: str = "auto"
    metric: str = "auto"
    positive_label: Any = None
    sampling_rate: float | None = None
    gap: int = 0
    prefer_equation: bool = False
    max_latency_ms: float | None = None
    max_model_mb: float | None = None
    parser: str = "rules"
    assumptions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SearchSettings:
    time_budget_s: float = 120.0
    max_trials: int = 120
    shortlist_size: int = 24
    finalists: int = 4
    folds: int = 3
    seed: int = 42
    trial_timeout_s: float = 90.0
    memory_limit_mb: int = 2048
    threads_per_trial: int = 1
    exploration_fraction: float = 0.20
    selection_tolerance: float = 0.0
    selection_mode: str = "accuracy"
    objective_weights: dict[str, float] = field(default_factory=lambda: {"accuracy": 70.0, "latency": 20.0, "size": 10.0})
    accuracy_guardrail: float = 0.02
    search_depth: str = "standard"
    ensemble: bool = True
    symbolic: str = "auto"
    signal_backends: bool = True
    history_path: str | None = None
    experience_mode: str = "off"
    experience_path: str | None = None
    experience_snapshot_path: str | None = None
    experience_snapshot_sha256: str | None = None
    resume_mode: str = "off"
    retain_checkpoints: bool = False
    meta_routing: str = "heuristic"
    lineage_id: str | None = None
    excluded_lineages: list[str] = field(default_factory=list)
    excluded_fingerprints: list[str] = field(default_factory=list)
    routing: str = "adaptive"
    cache_features: bool = True
    holdout_fraction: float = 0.0
    search_policy: str = "coverage_first"
    confirmation_mode: str = "off"
    confirmation_repeats: int = 1
    confirmation_ensemble: bool = False
    anchor_count: int = 6
    candidate_ids: list[str] | None = None
    candidate_parameters: dict[str, dict[str, Any]] | None = None
    retain_candidates: bool = False
    experimental_models: bool = False
    experimental_equations: bool = False
    record_fixed_portfolio_training: bool = False

    def validate(self) -> None:
        if not isinstance(self.experimental_models, bool):
            raise ValueError('Experimental model selection must be true or false.')
        if not isinstance(self.experimental_equations, bool):
            raise ValueError('Experimental equation selection must be true or false.')
        if not isinstance(self.record_fixed_portfolio_training, bool):
            raise ValueError('Fixed-portfolio training recording must be true or false.')
        if self.meta_routing not in {"heuristic", "neighbors"}:
            raise ValueError("Meta-routing must be heuristic or neighbors.")
        if self.meta_routing == "neighbors" and self.experience_mode == "off":
            raise ValueError("Neighbor routing requires an experience database.")
        if self.meta_routing == "neighbors" and self.exploration_fraction < .2:
            raise ValueError("Neighbor routing requires at least 20% exploration.")
        if self.lineage_id is not None and (not isinstance(self.lineage_id, str) or not self.lineage_id.strip() or len(self.lineage_id) > 256):
            raise ValueError("Lineage ID must be a nonempty string of up to 256 characters.")
        if not isinstance(self.excluded_lineages, list) or len(self.excluded_lineages) > 10000 or any(not isinstance(x,str) or not x.strip() or len(x)>256 for x in self.excluded_lineages):
            raise ValueError("Excluded lineages must be nonempty strings of at most 256 characters.")
        import re
        if not isinstance(self.excluded_fingerprints, list) or len(self.excluded_fingerprints) > 10000 or any(not isinstance(x,str) or not re.fullmatch(r'[0-9a-f]{64}',x) for x in self.excluded_fingerprints):
            raise ValueError("Excluded fingerprints must be SHA-256 hexadecimal strings.")
        if self.experience_mode not in {"off", "read", "read_write"}:
            raise ValueError("Experience mode must be off, read, or read_write.")
        if self.resume_mode not in {"off", "warm_start"}:
            raise ValueError("Only fresh and warm-start searches are supported; exact resume is not implemented.")
        if bool(self.experience_snapshot_path) != bool(self.experience_snapshot_sha256):
            raise ValueError("A frozen experience snapshot requires both its path and SHA-256.")
        if self.experience_snapshot_path and self.experience_mode == "off":
            raise ValueError("A frozen snapshot requires experience read or read_write mode.")
        if self.experience_mode != "off" and not self.experience_path:
            raise ValueError("Choose an experience database for the requested mode.")
        if not isinstance(self.retain_checkpoints, bool):
            raise ValueError("Checkpoint retention must be true or false.")
        if self.retain_checkpoints and self.experience_mode == "off":
            raise ValueError("Private checkpoints require an experience database.")
        if self.resume_mode != "off" and self.experience_mode == "off":
            raise ValueError("Warm start requires experience read or read_write mode.")
        if self.history_path and self.experience_mode != "off":
            raise ValueError("Use either legacy JSONL history or the experience database, not both.")
        if self.record_fixed_portfolio_training and (
                self.search_policy != 'fixed_portfolio' or self.experience_mode != 'read_write' or
                self.meta_routing != 'heuristic' or self.resume_mode != 'off' or self.history_path or
                self.experience_snapshot_path or self.retain_checkpoints or not self.lineage_id):
            raise ValueError('Portfolio training records require a fresh fixed portfolio and a declared local lineage, without history or resume.')
        if self.search_policy == "fixed_portfolio" and (self.experience_mode != "off" or self.resume_mode != "off") and not self.record_fixed_portfolio_training:
            raise ValueError("Fixed-portfolio audits require experience to be off.")
        for name in ("time_budget_s", "trial_timeout_s", "exploration_fraction", "selection_tolerance", "holdout_fraction", "accuracy_guardrail"):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite.")
        for name in ("max_trials", "shortlist_size", "finalists", "folds", "seed", "memory_limit_mb", "threads_per_trial", "anchor_count", "confirmation_repeats"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer.")
        if self.seed < 0 or self.threads_per_trial < 1:
            raise ValueError("Use a nonnegative seed and at least one worker thread.")
        if self.time_budget_s < 5:
            raise ValueError("Give training at least 5 seconds.")
        if self.max_trials < 2 or self.shortlist_size < 2 or self.finalists < 1:
            raise ValueError("Use at least two trials and candidates and one finalist.")
        if self.folds < 2:
            raise ValueError("Use at least two validation folds.")
        if self.trial_timeout_s <= 0 or self.memory_limit_mb < 128:
            raise ValueError("Trial time must be positive and memory at least 128 MB.")
        if not 0 <= self.exploration_fraction <= 1:
            raise ValueError("Exploration fraction must be between zero and one.")
        if not 0 <= self.selection_tolerance < 1:
            raise ValueError("Selection tolerance must be between zero and one.")
        if self.selection_mode not in {"accuracy", "preferences"}:
            raise ValueError("Selection mode must be accuracy or preferences.")
        if self.search_depth not in {"quick", "standard", "deep"}:
            raise ValueError("Search depth must be quick, standard, or deep.")
        if not 0 <= self.accuracy_guardrail <= 1:
            raise ValueError("Accuracy guardrail must be between zero and one.")
        if not isinstance(self.objective_weights, dict) or set(self.objective_weights) != {"accuracy", "latency", "size"}:
            raise ValueError("Objective weights must define accuracy, latency, and size.")
        for value in self.objective_weights.values():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 100:
                raise ValueError("Each objective weight must be a finite number between 0 and 100.")
        if sum(self.objective_weights.values()) <= 0:
            raise ValueError("At least one objective weight must be positive.")
        if self.symbolic not in {"auto", "off", "on"}:
            raise ValueError("Symbolic search must be auto, on, or off.")
        if self.routing not in {"adaptive", "uniform"}:
            raise ValueError("Routing must be adaptive or uniform.")
        if self.search_policy not in {"coverage_first", "legacy", "fixed_portfolio", "adaptive_multifidelity"}:
            raise ValueError("Search policy must be coverage_first, legacy, fixed_portfolio, or adaptive_multifidelity.")
        if self.confirmation_mode not in {"off", "common_cv"} or not 1 <= self.confirmation_repeats <= 3:
            raise ValueError("Confirmation must be off or common_cv with one to three repeats.")
        if not isinstance(self.confirmation_ensemble, bool):
            raise ValueError("confirmation_ensemble must be a boolean.")
        if self.confirmation_ensemble and (self.confirmation_mode != "common_cv" or not self.ensemble or self.selection_mode != "accuracy" or self.finalists < 2):
            raise ValueError("Experimental ensemble confirmation requires common_cv, ensemble enabled, accuracy-first selection and at least two finalists.")
        if self.confirmation_mode == "common_cv" and (
                self.search_policy != "adaptive_multifidelity" or (self.ensemble and not self.confirmation_ensemble) or
                self.selection_tolerance != 0 or
                self.history_path or self.retain_candidates):
            raise ValueError("Common confirmation requires adaptive_multifidelity, zero selection tolerance, supported ensemble settings, no legacy history and no candidate retention.")
        if self.confirmation_mode == "common_cv" and self.experience_mode != "off" and (
                (self.retain_checkpoints and self.resume_mode != "warm_start") or
                self.confirmation_ensemble):
            raise ValueError("Common confirmation checkpoint reuse requires warm-start single-model experience.")
        if self.anchor_count < 1:
            raise ValueError("At least one protected anchor is required.")
        if not isinstance(self.retain_candidates, bool):
            raise ValueError("retain_candidates must be a boolean.")
        if self.candidate_ids is not None:
            if (not isinstance(self.candidate_ids, list) or not self.candidate_ids or
                    any(not isinstance(v, str) or not v for v in self.candidate_ids) or
                    len(self.candidate_ids) != len(set(self.candidate_ids))):
                raise ValueError("candidate_ids must be a nonempty list of unique pipeline IDs.")
        if self.search_policy == "fixed_portfolio" and not self.candidate_ids:
            raise ValueError("Fixed-portfolio evaluation requires explicit candidate_ids.")
        if self.candidate_parameters is not None:
            if not isinstance(self.candidate_parameters, dict) or any(
                    not isinstance(k, str) or not isinstance(v, dict)
                    for k, v in self.candidate_parameters.items()):
                raise ValueError("candidate_parameters must map pipeline IDs to parameter dictionaries.")
            if self.candidate_ids is not None and set(self.candidate_parameters) - set(self.candidate_ids):
                raise ValueError("Candidate parameters must belong to the declared candidate_ids.")
        if not 0 <= self.holdout_fraction < .5:
            raise ValueError("Holdout fraction must be between zero and 0.5.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PipelineSpec:
    id: str
    name: str
    task: str
    input_kind: str
    representation: str
    family: str
    backend: str = "sklearn"
    cost: float = 1.0
    complexity: int = 1
    supports_proba: bool = False
    optional_dependency: str | None = None
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
