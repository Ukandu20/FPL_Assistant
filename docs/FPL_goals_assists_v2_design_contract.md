# FPL Goals & Assists V2 design contract

Updated: 2026-10-10

Status: agreed design direction; implementation and performance are not verified.
This records decisions from this chat. Files under `sources/` remain read-only.

## 1. Purpose and boundaries

Forecast attacking outcomes per player-fixture, aggregate them to selectable
gameweek horizons, and pass expected-points contributions to a separate optimiser.
Count and probability are separate outputs and have separate evaluation metrics,
but initially share the same underlying event-rate process.

The default immediate horizon is the next selectable FPL gameweek. The default
spanning horizon is three gameweeks, with selectable length. Use scheduled
fixtures within those gameweeks: doubles include both matches; blanks contribute
zero. The optimiser initially maximises total expected points, without an extra
risk penalty. Other FPL scoring components remain necessary for total points.

All forecasts across a horizon use one information cutoff. Refresh after each
gameweek and permit a new run whenever new pre-deadline information is available.
Do not assume future observations are known when forecasting later fixtures.

## 2. Provider and label contract

- Understat owns provider-assist labels and match-level xA.
- WhoScored fills genuinely missing assist labels only; observed zero is valid.
- Never average conflicting assist counts or silently pool different definitions.
- Preserve both original counts, selected label, label source, fallback flag,
  disagreement flag, and provider versions when available.
- Canonical player and fixture IDs already align across providers, subject to
  uniqueness and coverage audits on each publication.
- Preserve official FPL assist labels separately wherever available.
- Understat xA is available per match for every intended training season,
  according to the user's data inventory; verify coverage before training.
- WhoScored supplies key-pass evidence, subject to schema verification.

Outputs must explicitly say **provider assists**. Three times expected provider
assists is an FPL assist-points proxy, not a verified estimate of official FPL
assist points. Evaluate the discrepancy against FPL labels where available.

Fallback labels may represent a different definition. Report performance by
label source and run an Understat-only sensitivity comparison if fallback is
material. Leave unavailable labels missing rather than inventing zeros.

## 3. Goal-side direction carried forward

Separate opportunity, persistent finishing evidence, context, and penalties.
Initial opportunity features: historical npxG, shots, and shots on target rates.
Use shrunk finishing ratios rather than raw Goals/xG ratios. For non-penalty
finishing features, align non-penalty goals with non-penalty xG so penalties are
not counted again in the separate penalty component.

The user selected learned historical contributions, a shrunk ratio, a binary
primary penalty-taker flag, and delayed recent realised goals. The proposed
history representation is two separate windows: decayed long-term history and
a two-season window. Exact window transition, decay, shrinkage strength, and
penalty-rate estimation remain implementation choices to validate chronologically.

Use both expected goal count and probability of at least one goal. Penalty
exposure must be conditional on the player being on the pitch, including in
starter/cameo states. A full-match penalty chance cannot be assigned unchanged
to a short cameo. Binary responsibility is a first approximation for shared duties.

## 4. Assist baseline and additions

Initial pooled-outfield baseline:

- Understat historical xA rate;
- historical key-pass rate;
- historical corner responsibility;
- team attack, opponent defence, venue, and categorical position;
- evidence counts, historical minutes, and missingness indicators.

Derive historical rates using exposure-aware aggregation. Avoid equally
weighting extreme per-90 observations from very short appearances.
Select rate-history windows using chronological validation.

Delay recent assists and Assists/xA ratios. Test them separately after the
baseline, since conversion depends on teammates as well as the creator.
Test BCC, SCA, and GCA incrementally; they overlap with existing creation
features. Verify provider definitions and coverage before each addition.
Historical GCA is permissible; target-match GCA is outcome leakage.

Use one underlying assist process initially. Compare an exposure-weighted rate
model with a count model that explicitly incorporates observed playing-time
exposure. Model-family selection is not yet locked. Goalkeeper attacking-output
treatment must be documented separately; pooled outfield does not imply true
goalkeeper outcomes are always zero.

## 5. Corner processing

Raw corner events, timestamps, and substitution times are available, but
on-pitch corner features have not yet been processed.

For each completed fixture derive:

    corner_share = player_corners / team_corners_while_player_on_pitch

Aggregate past numerator and denominator evidence with validated recency weights,
rather than averaging unstable single-match shares without exposure weights.
Preserve the number of opportunities and historical minutes.

- Within complete event coverage, absent corner events mean no corner occurred.
- Zero team corners during on-pitch exposure means undefined share, not zero share.
- A player taking zero of several observed on-pitch team corners has share zero.
- Missing/incomplete event files mean unavailable evidence, not zero events.
- Validate substitution boundaries, ordering, and event deduplication.
- Use only completed, available historical events before the forecast cutoff.

Corner role is a predictor of opportunity, not an additive assist count on top
of xA. Other set-piece features require their own event coverage checks.

## 6. Fixture forecast outputs

Let ps = P(start), pc = P(appearance | not starting), ms = expected starter
minutes, and mc = expected cameo minutes, supplied by compatible Minutes V2
artifacts. State probabilities are:

    start: ps
    cameo: (1 - ps) * pc
    zero: (1 - ps) * (1 - pc)

For outcome Y (goal or provider assist), define conditional count intensities
lambda_s and lambda_c. Initially rates are scaled by conditional minute exposure.

    expected_Y = ps * lambda_s + (1 - ps) * pc * lambda_c
    p_Y_ge1 = ps * (1 - exp(-lambda_s))
              + (1 - ps) * pc * (1 - exp(-lambda_c))

The probability formula uses an initial conditional Poisson assumption. Duration
means approximate a fuller minutes distribution; record that limitation.
Missing minutes inputs require a documented fallback, never silent zero filling.

Publish expected_goals, p_goal_ge1, expected_provider_assists,
p_provider_assist_ge1, identifiers, cutoff, model versions, and diagnostic flags.

For any attacking return, combine goal/assist probabilities within each minutes
state first, then mix states. Conditional goal/assist independence is an initial
approximation to test, not an established fact. Do not combine unconditional
marginals as though shared playing-time uncertainty creates no dependence.

## 7. Horizon aggregation

    expected_Y_horizon = sum(expected_Y_fixture)

Count expectations add without an independence assumption.

    p_Y_ge1_horizon = 1 - product(1 - p_Y_ge1_fixture)

The latter is an explicitly labelled independent-fixture approximation.
Persistent availability and role uncertainty can violate it. Retain fixture and
per-GW probabilities so users can inspect the aggregate.

## 8. Validation and first experiment

First publish and audit one row per canonical player-fixture with selected
labels and provenance, past-only creation features, corner exposures, context,
and the applicable cutoff. Check join uniqueness, coverage, source disagreement,
fallback frequency, and timestamp safety before fitting.

Use disjoint chronological training, calibration, and evaluation blocks. Rate
training uses observed historical minute exposure. End-to-end forecast evaluation
uses out-of-sample forecast minutes; oracle-minute diagnostics are separate.
Do not calibrate on rows already used to fit the rate model.

First comparison: simple historical assist-rate baseline versus the pooled,
exposure-aware assist baseline, evaluated on identical player-fixtures and folds.

Report count deviance, count bias and MAE; probability Brier score, log loss,
reliability and prevalence baselines; performance by position, season, history
depth, minutes state, and label source. Include zero-minute eligible players in
end-to-end evaluation, even though rate fitting requires positive exposure.

Evaluate downstream expected points separately, and decision performance using
the same horizon, candidate pool, squad constraints, and information cutoff.
Retain prediction-level outputs and fold uncertainty. Set numerical acceptance
tolerances before inspecting the final holdout. No numerical improvement has
been demonstrated by this design discussion.

Keep a more complex variant only when it delivers a meaningful, repeatable
improvement over the simpler baseline without material degradation in the other
required outputs. Later additions are isolated ablations, not one feature bundle.
