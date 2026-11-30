# CeSR v0.16 changes

## Product

- Dark, vivid styling across the full Studio, with responsive layout, event feedback, motion controls and keyboard-accessible inputs.
- Visible importance sliders, normalized weights, presets and a metric-specific quality guardrail.
- Measured Pareto and preference metadata, with a quality/speed/size comparison view.
- Search tiers configure time, breadth, protected anchors, tuning families and discovery recipes.
- Reviewed plans persist priorities; changed priorities invalidate the earlier plan token.

## Search

- Strict accuracy mode remains the default, with no implicit tolerance.
- Preference selection uses completed, export-verified, resource-feasible candidates and records its calculation.
- Preference-aware tuning promotion, comparison waves and reuse of duplicate proposals.
- Nine additional task/model combinations across six families, using existing mandatory dependencies.
- Bounded discovery recipes for expensive candidates; explicit fixed-portfolio recipes remain explicit.
- Audits independently recompute compliance with the requested selection policy.

## Repair and deployment

- Fixed the reported read-only array sort using an out-of-place operation.
- Internal data-profile failures are application errors rather than missing-input questions.
- Verified source updater with backups, conflict detection, runtime preflight, atomic replacements and rollback.
- Updates and normal launches do not invoke pip or recreate the environment.
- Native browser/platform limits and historical benchmark scope remain explicit.

Actual verification is recorded in `VALIDATION_CESR_V0_16.md` and `reports/v16_validation/`.
