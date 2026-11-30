# CeSR Model Studio API v0.16

All routes are local and same-origin. JSON errors use `{detail: "plain-language message"}`.
The UI must use textContent for user data. Dates are ISO UTC. Scores are never fabricated.

## Health
`GET /api/health` → `{version:"0.16.0", status:"ready", active_run:null|id,
 limits:{upload_mb:32,max_rows:50000}, formats:["csv","tsv","ts","npz","zip"],
 catalogue:{total,available}, capabilities:{...}}`.

## Dataset and interpretation
`POST /api/inspect` multipart fields: `dataset` file, `goal` string (optional),
`options` JSON string (optional, `{}` by default).

`POST /api/interpret` JSON `{dataset_id, goal, options}` reuses the uploaded file.
Both return the same object:

```
{
 dataset_id, plan_token, ready: boolean,
 dataset: {name,rows,columns:[{name,type,missing,unique}],
   preview:{columns:[names],rows:[[values]]}, input_kind,
   missing_cells,duplicate_rows,features:[names],excluded_columns:[names],
   target_distribution:[{label,count}], target_summary:null|{min,max,mean},
   generated_sample:false},
 interpretation:{summary,task,input_kind,target,metric,split,
   group_column,time_column,positive_label,features:[names],
   assumptions:[strings],warnings:[strings],questions:[strings],
   evidence:[{field,value,source,explanation}], parser:"rules"},
 plan:{preset,budget_s,max_trials,trial_timeout_s,folds,
   steps:[{title,description}],candidate_count,available_count,
   families:[strings],unavailable:[{name,reason}],settings:{...},
   metric_label,validation_label,quality_policy},
 warnings:[strings],questions:[strings]
}
```

Options: target, task (`auto|classification|regression`), input_kind
(`auto|tabular|signal_window`), split (`auto|iid|group|time`), group_column,
time_column, metric, positive_label, gap, prefer_equation,
max_latency_ms, max_model_mb, features (list), preset (`quick|thorough|extended`),
time_budget_s, max_trials, folds, trial_timeout_s, seed, memory_limit_mb, threads_per_trial,
symbolic (`auto|off|on`), selection_mode (`accuracy|preferences`),
objective_weights (`{accuracy,latency,size}`), accuracy_guardrail (0–1),
search_depth (`quick|standard|deep`).
Empty strings mean automatic. Never silently infer a target as the last column.
For target-less initial previews ready=false and questions explain what to choose.
CSV/TSV category labels retain their original text, including `01`, `1`, and `NA`;
the UI may submit a string positive_label.

Plan presets: quick120s/60s trial/40 trials; thorough600s/180s/160;
extended1800s/300s/400. Default thorough. Folds3, strict quality selection
(selection_tolerance=0), signal backends on, symbolic auto, no pretrained router.
User can override advanced limits. Default selection_mode is accuracy. Preference mode uses the three weights only inside the metric-specific quality guardrail.

Preset shortlist/anchor/finalist caps are quick16/4/3, thorough32/8/5, extended64/12/8.
The plan includes priorities (plain-language interpretation and units), search_depth, and
search_strategy (actual depth allocation and stage plan).

`GET /api/samples` → `{samples:[{id,name,description,goal,options,filename}]}`.
`GET /api/samples/{id}` → CSV or TS file to pass to inspect (UI creates File).
Sample ids `homes`, `signals`, `groups`; all clearly described as generated practice data.

## Training
`POST /api/runs` JSON `{dataset_id,plan_token}` → `{run_id,status:"running"}`.
Only a ready current plan starts; changed goals/options require reinterpretation.
One run at a time per local app, conflict HTTP409.

`GET /api/runs` → `{runs:[runSummary]}` most recent first, persisted across restart.
`GET /api/runs/{id}` →
```
{id,run_id,status:"running|complete|failed|cancelled|interrupted",
 name,dataset_name,goal,created_at,updated_at,elapsed_s,budget_s,
 progress:0..1,stage,message,error:null|string,
 events:[{stage,message,elapsed_s,progress,...}],
 candidates:[{pipeline_id,name,stage,status,score,elapsed_s,...}],
 interpretation:{...}, result:null|{...}}
```
Progress is real elapsed time/stage, not a predicted completion percentage.
Polling every1s is sufficient; keep brief/data editable only when not running.
`POST /api/runs/{id}/cancel` → run state; stops child process tree.

Completed result:
```
{selected:{name,pipeline_id,family,representation,params},
 metric,metric_label,score,score_kind:"selection_cv",
 validation_metrics:{...},validation:{...},
 leaderboard:[{name,pipeline_id,family,representation,status,stage,score,fold_scores,
   elapsed_s,model_bytes,latency_ms_per_row,selected}],
 explanation, search:{...}, selection:{...}, audit:{...},warnings:[strings],
 model_size_bytes,latency_ms_per_row,equation:null|string,
 downloads:{model,report,leaderboard,audit},
 prediction_features:[names]}
```
Use result.score with direction/metric, not a universal accuracy label.
Only full CV candidates are eligible winners; screen scores must be marked.
Downloads are relative URLs. GET /api/runs/{id}/download/{model|report|leaderboard|audit}.

## Prediction and independent evaluation
`POST /api/runs/{id}/predict` multipart dataset →
`{columns:[names],rows:[[values]],total_rows,download_url,warnings:[strings]}`.
Preview at most100rows; download contains every prediction. No fitting occurs.
CSV/TSV feature names must match trained model. ZIP images only for image runs.

`POST /api/runs/{id}/evaluate` multipart dataset (labels required),
optional `reference_score` numeric → `{metrics,metric,score,reference_score,
reference_met:null|boolean,error_analysis:{...},warnings:[strings],download_url}`.
Independent evaluation never changes the selected model; supplied data independence
is not provable, exact overlap warnings are reported. Reference scores are reporting
only and never sent to training. Evaluation is distinct from selection CV.

## Audits
`GET /api/runs/{id}/audit` → run audit object (may be empty while running).
`GET /api/audits` → `{runs:[{run_id,name,status,audit}],studies:[{name,summary,download_url}]}`.
Summaries expose available/attempted/completed distinct pipelines, failures,
stopping reason, unused budget, reference coverage and actionable findings.
Separate published-study reports are development evaluations, not user scores.


## Priority and Pareto evidence

`result.selection` contains `mode`, `weights_requested`, `weights_normalized`,
`guardrail`, `best_cv_score`, `best_cv_pipeline_id`, `selected_cv_loss_gap`,
`selected_preference_score`, `selected_within_guardrail`, `selected_is_cv_best`,
`rule`, `measurement_note`, and `candidates`.

Completed candidate rows expose `within_accuracy_guardrail`, `preference_eligible`,
`pareto_optimal`, `preference_score`, `preference_components`, and `preference_rank`.
Absent measurements remain absent; clients must not manufacture a zero-cost value.
Strict-mode rankings use CV score. Preference-mode rankings use the recorded weighted
rank, with guardrail exclusions visible. Old saved results may lack these fields.

The guardrail `kind` is `relative_loss_increase` or `absolute_score_drop`.
`display_unit` is `relative_percent`, `percentage_points`, or `r2_points`.
`absolute_loss_allowance` and `score_limit` record the actual threshold once candidate
scores exist. See SEARCH_AND_PRIORITIES_V16.md for the utility equations.

Active events may include `preferred_pipeline` and `preferred_validation_score`.
These are distinct from `best_pipeline` and `best_validation_score`, which always
refer to predictive CV performance. Plans and states retain the chosen search depth
and priorities. Editing priorities invalidates the old reviewed plan token.

## Internal inspection failures

A profiling failure returns HTTP 500 with `error_code: "internal_inspection_error"`
and a plain recovery message. It is not a list of missing user answers. Valid data
questions and malformed settings remain HTTP 422 or a non-ready review plan.
The read-only fingerprint sorting failure is fixed in source; no pandas mode change
or package downgrade is required.

## Historical study labels

The archived public studies returned by `/api/audits` now explicitly include
`version: "0.15.0"`, `historical: true`, and a scope sentence. The client must not
present those previous measurements as a new v0.16 accuracy result.
