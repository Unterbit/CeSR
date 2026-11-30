# Search and model priorities in v0.16

CeSR compares fitted prediction pipelines using TRAIN-only cross-validation. A
candidate becomes selectable after all declared folds, a refit on the supplied
training data, and a successful saved-model prediction check. The sliders change
the actual choice among those eligible candidates. They do not change the score
of a model or use an independent evaluation file to choose a winner.

## Accuracy first or explicit preferences

**Accuracy first** is the default. It selects the best eligible completed CV
score. The existing simplicity/equation preference and saved size break exact
ties. Any user-supplied latency or model-size limits remain hard constraints.
The default `selection_tolerance` is now zero in both the Python contract and
Studio. Explicit nonzero values remain available for older API workflows; the
report identifies this as legacy tolerance selection. No hidden one-observation
allowance expands that tolerance.

**Preferences** uses three measured criteria:

| Slider | Measurement | Interpretation |
| --- | --- | --- |
| Predictive quality | Mean score across the declared validation folds | The requested accuracy, RMSE, AUC, or other supported objective |
| Prediction speed | Median milliseconds per row from three warmed batches of up to 64 rows | Performance on this host, including fitted preprocessing; not guaranteed deployment latency |
| Model compactness | Bytes of the saved fitted estimator and its preprocessing | A size proxy, not mathematical complexity, interpretability, or peak training memory |

Training time is controlled separately by the search budget and per-trial limit.
Increasing the prediction-speed slider does not mean cutting off training early.
Weights are nonnegative numbers from 0 to 100, normalized to sum to one; they need
not already sum to 100. At least one must be positive.

## The accuracy guardrail

Only candidates within the allowed degradation from the **best completed
resource-feasible CV score** can win in preference mode.

| Objective | `accuracy_guardrail=0.02` means |
| --- | --- |
| Accuracy, balanced accuracy, F1, AUC, average precision, recall, precision, F2 | At most a 0.02 absolute score drop: two percentage points |
| RMSE, MAE, log loss | At most a 2% relative increase in the error/loss |
| R-squared | At most a 0.02 absolute R-squared drop, including when the best score is zero or negative |

A zero best error permits no positive error under a relative guardrail. There is
no artificial absolute epsilon allowance. The UI sends a fraction: a displayed
2% becomes `0.02`. Changing this setting does not establish statistical
equivalence between candidates.

Within that pool, the utility components are:

- Quality: `max(0, 1 - CV_loss_gap / allowed_loss_gap)`. If the allowance is zero,
  an exact best score has quality 1.
- Speed: fastest eligible measured latency divided by this candidate's latency.
- Compactness: smallest eligible saved-estimator size divided by this candidate's
  size.

The preference score is the weighted sum of these three components. A candidate
missing a positively weighted measurement cannot win. The exact components,
normalized weights, guardrail, and selected-versus-best gap are saved with the
model. This is a transparent decision rule, not a calibrated probability that a
method will generalize best.

The Pareto flag is computed separately over completed resource-feasible
candidates with all three measurements. A candidate is dominated when another is
no worse in CV loss, latency, and size and is better in at least one. A Pareto
candidate can still be outside the user's accuracy guardrail. Latency noise can
affect these measured comparisons; no confidence interval is implied.

## Search depth changes allocation

The Studio presets use the following settings. Advanced time, trial, and
shortlist limits remain caps; a stage is not guaranteed to complete.

| Studio preset | Depth | Shared time | Shortlist cap | Protected anchors | Tuning families |
| --- | --- | ---: | ---: | ---: | ---: |
| Quick | `quick` | 120 s | 16 | 4 | 3 |
| Thorough | `standard` | 600 s | 32 | 8 | 5 |
| Extended | `deep` | 1,800 s | 64 | 12 | 8 |

Every search starts with an explicit baseline and protected, diverse recipes.
The deeper plans protect broader comparisons before concentrating on tuning,
then open further waves from the declared shortlist. Quick alternates two tuning
turns per challenger after its protected breadth phase; the other depths alternate
one of each. Parameter optimization uses separate Optuna studies per pipeline.
In preference mode, measured preference leaders receive some tuning slots while
accuracy challengers retain the others.

Exact repeated parameter proposals reuse their previous TRAIN-CV evidence rather
than fitting the same recipe again. The report distinguishes optimization
proposals from actual training trials and records reused proposals. A repeatedly
exhausted configuration space stops taking tuning slots. Remaining time,
failures, and the stopping reason stay visible.

Costly specialists start with bounded, disclosed discovery recipes. For example,
InceptionTime starts with 25 epochs/one member in Quick, 100 epochs/one member in
Thorough, and 300 epochs/three members in Extended. These are starting recipes,
not claims of reproducing the original publication. The fixed-portfolio audit
mode preserves its explicitly specified recipes and does not apply those
discovery adjustments.

Complementary ensembles use aligned out-of-fold predictions. A completed
ensemble is compared under the same final selection policy, using its measured
export size and latency; it never automatically replaces the single-model choice.

## Additional methods without additional mandatory packages

Six additional family names provide nine task/model combinations:

- Pruned decision trees for classification and regression.
- AdaBoost for classification and regression.
- Regularized quadratic discriminant analysis for classification.
- Partial least squares for regression, with component count bounded within each
  training fold.
- Random Fourier features with a logistic or ridge head.
- Additive spline ridge regression.

The registry now has **525 task–representation–learner templates**, including
432 core templates and 93 requiring optional packages. It counts 58 task/family
pairs. These counts are not counts of independent scientific algorithms, and a
larger catalogue does not establish better generalization. Availability depends
on the installed optional backends.

## Evidence and limitations

`report.selection` and the eligible leaderboard rows carry the preference
components and Pareto flags. `report.search_plan` describes intended allocation;
`report.search.stages`, `coverage_waves`, `duplicate_proposals_reused`, coverage,
and recorded failures describe what actually happened. The audit recomputes
whether the saved choice follows the preference policy rather than trusting a
success badge.

Historical v0.15 benchmark files retain their original results and source
identities. They do not validate v0.16. Generated integration checks establish
execution and export, not published-model parity. Search depth, a larger
portfolio, and explicit preferences cannot guarantee that a finite search will
discover the best possible model for a new task.
