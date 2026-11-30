# Paired three-GW archetype backtest

Run from the project environment with the `modeling` dependencies installed:

```powershell
python -m fpl_assistant.testing.archetype_backtest --table historical_3gw.parquet --config experiment.json --splits artifacts/archetype_backtest/splits.json --output artifacts/archetype_backtest/run
```

The first run saves exact chronological train/test row IDs. Later runs require
the same input bytes, configuration and membership. Use a new split path for a
new experiment. Both arms use those saved memberships, identical base matrices,
targets, per-position estimator settings and seeds. Base median imputation is
fitted once per position on training rows; archetype fitting sees only training
features. The on arm adds archetype columns, the off arm omits them. Estimators
are freshly constructed for every position and arm. No production model or
configuration is modified. A failed gate selects the enabled baseline in the
report; a passed gate selects disabled only for further testing.

## Input contract

Supply one row per player and three-GW forecast window, including registered,
deadline-eligible players who later make no appearances or score zero. Start
from a deadline roster and left join complete outcomes; never build this table
from future appearances. Missing outcomes are errors, not implicit zeros. Sum
all fixtures in the three target GWs, including doubles and blank-GW zeros.
Pending/postponed matches delay `outcome_available_at` until the window's actual
outcomes are fully known. A missing provider feature can remain null.

Required columns:

| Columns | Meaning |
| --- | --- |
| `row_id`, `player_id`, `season` | Stable string identifiers; unique row ID |
| `gw_start`, `gw_end` | Consecutive three-GW horizon (`end = start + 2`) |
| `deadline` | Starting FPL deadline, timezone-aware |
| `window_end_at` | Actual completion of all outcomes in that horizon |
| `outcome_available_at` | Time all three-GW outcomes were observed |
| `features_available_at` | Latest availability timestamp across all feature inputs |
| `eligibility_available_at`, `eligible` | Timestamped roster eligibility, boolean or 0/1 |
| `position` | Starting-deadline position: GKP/GK, DEF, MID, FWD |
| `actual_points_3gw` | Complete actual three-GW total, including explicit zero |

Every timestamp must carry a timezone. All horizon inputs, including the Elo
fixture difficulty for later GWs, must come from the starting-deadline snapshot.
Do not substitute later GWs' refreshed form, revised schedules or Elo ratings.
Availability timestamps are provenance assertions from the table producer; the
evaluator cannot infer hidden leakage from numeric feature values. Training
requires `outcome_available_at < starting deadline`, strictly. A later fold can
train on an earlier holdout once its outcomes have become fully observed.
All four positions must have training and holdout coverage.

## Experiment configuration and adapters

```json
{
  "features": {
    "fpl": ["fpl_form"],
    "fbref": ["fbref_xg"],
    "elo": ["elo_difficulty_3gw"]
  },
  "windows": [
    {"season": "2025-2026", "gw_start": 26},
    {"season": "2025-2026", "gw_start": 29},
    {"season": "2025-2026", "gw_start": 32}
  ],
  "seed": 42,
  "model_factory": "your_experiment:make_estimator",
  "model_settings": {},
  "archetype_factory": "your_experiment:make_archetype_transformer",
  "archetype_settings": {}
}
```

The names, columns and holdouts above are illustrative, not a claimed historical
experiment. Factories are local Python `module:callable` references:

- The estimator factory accepts `random_state` and the fixed `model_settings`,
  returning a fresh unfitted estimator with `fit(X, y)` and `predict(X)`. It is
  used separately for each position to predict a direct three-GW points total.
- The archetype factory returns a fresh unfitted transformer with `fit(X)` and
  `transform(X)`. X contains only the declared features and `position`. The
  transformer must preserve row order and return a numeric 2D matrix with a
  stable, nonempty column schema. Fit any learned archetype thresholds,
  scaling, clusters or reference populations in `fit`; freeze them in
  `transform`. It must not read additional files, outcomes or global snapshots.
  Missing archetype values are imputed using training medians separately from
  the shared base features.

Use the exact prior experiment's estimator settings and archetype transformation
here. The repository's component forecasters currently do not consume archetype
scores, and its V1 archetype publisher is a history-to-snapshot calculation, not
this fitted feature-transformer API. There is deliberately no invented default
baseline or replacement clustering scheme. If the previous experiment used a
component-based points architecture, this direct-total adapter is insufficient:
that architecture needs a corresponding adapter before claiming reproduction.
The historical deadline-frozen table and experiment adapters must be supplied
before this can establish an empirical keep/revert result.

## Outputs and gate

`paired_predictions.csv` has one row per player/window, both predictions, actual
points, absolute errors and off-minus-on prediction/error deltas. `errors.csv`
reports row-weighted MAE overall, by position and by window. Relative improvement
is `(MAE_on - MAE_off) / MAE_on`; it is undefined for a perfect baseline that
regresses. `report.json` records configuration, input hashes, exact splits and:

- At least 2% lower overall three-GW MAE.
- Strictly lower MAE in at least two of three windows.
- At most 2% higher MAE in every position.

All three gates must pass. A perfect overall baseline cannot improve by 2%.
The saved result is a research selection; promotion into a production forecast
remains separate. Synthetic tests verify pairing and guards, not the hypothesis.
