# Goals and provider assists V2

Implemented: 2026-10-10. Governing design:
[Goals and assists V2 contract](FPL_goals_assists_v2_design_contract.md).
The new package is independent of the legacy goals/assists builders. Publication
does not imply model acceptance or improved FPL decisions.

Install the repository's `modeling` and `dev` extras if needed. From the repository root:

```powershell
python -m fpl_assistant.goals_assists_v2.cli prepare --cutoff 2026-10-10T00:00:00Z
python -m fpl_assistant.goals_assists_v2.cli train --dataset data/models/goals_assists/v2.0/dataset/player_fixture.csv --calibration-start 2025-02-01T00:00:00Z --evaluation-start 2025-04-01T00:00:00Z --cutoff 2025-06-01T00:00:00Z --oracle-minutes --output data/models/goals_assists/v2.0/experiments/oracle_2024_2025
```

These example dates define a historical diagnostic, not the current forecast.
`prepare` publishes one canonical player-fixture row, an input SHA256 manifest,
coverage and source audits, provider labels and versions, separate official FPL
labels from FPL's merged gameweeks, and corner numerator/denominator evidence.
Unresolved provider identities are excluded and counted. Canonical duplicates
fail. Unreadable or incomplete event coverage is reported and left missing.
Missing provider-assist labels are never replaced by DNP zeros.

The historical João Pedro/Jota Silva identity collision was repaired on
2026-10-23: FPL code `510500` belongs to Jota Silva (`7f6a72dd`), while `475168`
belongs to João Pedro (`9ba7a3af`). Corrected provider bridges, full-name overrides,
FPL gameweek rows, and rebuilt historical eligibility calendars preserve their
separate player-fixture records. Local backups and the repair audit are under
`artifacts/repairs/jota_silva_20261023/`. Historical calendars with every fixture
finished are rebuilt from the observed FPL population, without expanding an
end-of-season live roster into earlier fixtures.

Default preparation still rejects conflicting canonical keys. A diagnostic run may explicitly use
`--quarantine-registry-conflicts`; this excludes every row of each conflicting
key and publishes `quarantined_registry_rows.csv`, without choosing a winner or
modifying the registry. Resolve any new conflicts upstream before production publication.

`train` creates disjoint chronological fitting, calibration and evaluation
blocks. Historical features use one cutoff per gameweek; later observations do
not enter that gameweek's feature rows. A 95% positive-minutes match-xA coverage
gate checks each intended fitting season. The output contains a trusted local
`model.joblib`, `model_card.json`, evaluation predictions, identical-row historical
assist baseline predictions, and Understat-only sensitivity predictions when
fallback occurs. Load only trusted local joblib artifacts.

For end-to-end evaluation, omit `--oracle-minutes` and supply `--minutes` with
out-of-sample Minutes V2 predictions covering every eligible calibration and
evaluation player-fixture. Each row must have compatible state fields, a cutoff,
and the registry's timestamp-safe eligibility evidence. Missing minutes and
post-cutoff eligibility information fail explicitly. Repeated forecast revisions
must be selected into a unique player-fixture artifact before use. The caller
must verify that the supplied minutes models were trained out of sample;
this package cannot infer model training history from forecast values.

For forward forecasting, use a Minutes V2 artifact at one cutoff:

```powershell
python -m fpl_assistant.goals_assists_v2.cli forecast --dataset data/models/goals_assists/v2.0/dataset/player_fixture.csv --minutes YOUR_MINUTES_V2.csv --model-dir YOUR_MODEL_DIRECTORY --cutoff YOUR_CUTOFF --gws 8,9,10 --output data/predictions/goals_assists/v2.0/run
```

Replace the input paths and cutoff deliberately. The default spanning horizon is
the next three scheduled gameweeks; `--next-k 1` selects the immediate horizon,
and `--gws` explicitly selects gameweeks including blanks. Fixture predictions
retain both matches in doubles; gameweek output includes zero-valued blanks for
the supplied candidate pool. Every scheduled fixture must have minutes inputs:
an absent future forecast is rejected rather than mistaken for a blank.
Horizon probabilities carry an independent-fixture
approximation flag. Candidate players absent from the entire minutes artifact
cannot be reconstructed; supply the intended eligible pool through Minutes V2.

Forward publication stages all output tables before replacing them. Each table
receives a shared `forecast_run_id`; `forecast_meta.json` includes that ID and
SHA256 hashes and is promoted last. The app rejects incomplete or mismatched
revisions, including different runs at the same cutoff. Older publications are
supported when their fixture and gameweek cutoff evidence agrees.

## Initial implementation choices

- Exposure-weighted Poisson rate regression, pooled across outfield players with
  categorical position. Weighting per-90 targets by observed minutes implements
  the same Poisson likelihood as a count model with a log-exposure offset, up to
  terms independent of model parameters. There is no separate model-family win.
- Decayed history has a 365-day half-life. The second window contains the current
  season and preceding season. Ratios use summed events and matched minute
  exposure, with feature-specific evidence counts and missingness indicators.
  These defaults are candidates for later chronological window selection.
- Non-penalty goals and Understat npxG are aligned using shot-level penalty xG
  and penalty goals. Finishing ratios shrink toward 1 with 10 xG of evidence.
  Recent realised goals, assist conversion ratios, BCC, SCA and GCA are delayed.
- The binary penalty primary is the team's largest decayed historical penalty
  attempt count. Team match penalty frequency uses a prior of two attempts over
  20 matches; player conversion shrinks toward 75% with 10 attempts. Both starter
  and cameo penalty intensity scale by time on the pitch. Shared duties and
  responsibility transfers require later validation.
- Goalkeepers use separate smoothed historical goal and provider-assist rates,
  with small positive priors. Outcomes and missing GK labels remain unchanged.
- Corners use event ordering and substitution intervals, including same-second
  boundaries and red-card exits. Duplicate conflicting events fail. A zero
  denominator yields undefined share; complete observed opportunities with no
  player corners yield zero share. Historical numerator and denominator use
  matched decay weights.
- Disjoint calibration fits a shrunk count-rate multiplier. Counts and
  probabilities continue to share the same underlying event process. Marginal
  probability calibration is not independently remapped.
- Conditional Poisson probabilities mix start/cameo states. Any-return
  probabilities combine goals and provider assists within each state before
  mixing. Confirmed absence overrides with final minutes zero are respected.

## Validation limits and acceptance

Provider publications are retrospective snapshots. Result availability uses
played date plus a configurable two-day delay as an explicit proxy; archived
provider revision timestamps are unavailable. This is not fully verified
point-in-time reconstruction. Historical eligibility reconstruction can also
be retrospective, so oracle diagnostics remain separate from timestamp-safe
end-to-end evaluation.

Reports include count deviance, bias and MAE; Brier, log loss, reliability and
training prevalence baselines; position, season, history-depth, observed minutes
state and label-source slices; missing-label counts; official FPL assist
discrepancy and assist-points-proxy error; and paired gameweek-block Brier
uncertainty. Eligible zero-minute rows remain in evaluation, although provider
labels may be unavailable for them.

Configuration predeclares a 1% relative assist count-deviance improvement and
maximum 0.002 Brier deterioration for the first-fold diagnostic gate. A passing
single fold is insufficient for production acceptance. The model card always
records `production_accepted: false`: repeated folds, window selection, a sealed
final holdout, downstream total-points evaluation and squad-decision validation
remain necessary before adoption. Only attacking points contributions are
published; provider assists times three remain an FPL assist-points proxy.
Saved first-experiment artifacts retain the historical assist process for
forecasts; the pooled candidate remains available in the comparison predictions
and fitted rate head. No complex assist variant is adopted on a single fold.

## Local diagnostic results, 2026-10-10

Preparation with the explicit registry quarantine published 109,900 canonical
player-fixture rows. Positive-minute xA coverage was 98.8%, 98.8%, 97.9% and
98.0% for 2023-2024 through 2026-2027. Eight conflicting registry rows were
quarantined. The 2025-2026 event parquet has an invalid footer; its corner
evidence remains unavailable. Current-season event coverage is marked incomplete,
so it also contributes no complete corner evidence.

Two chronological **oracle-minutes diagnostics** used February–March for
calibration and April–May for evaluation, following training before February.
The reported assist metrics use observed provider labels; eligible rows with
missing labels are counted separately.

| Evaluation season | Pooled count deviance | Historical count deviance | Pooled Brier | Historical Brier |
|---|---:|---:|---:|---:|
| 2024-2025 | 0.34679 | 0.33305 | 0.05890 | 0.05777 |
| 2025-2026 | 0.35783 | 0.33743 | 0.05620 | 0.05458 |

Both first-fold gates failed. These results support retaining the simpler assist
process; they do not establish end-to-end performance. Historical eligibility
rows for those seasons have no timestamp-safe evidence, so the normal
out-of-sample forecast-minutes validation gate cannot currently pass on that
inventory. Local model artifacts and prediction-level results are under
`data/models/goals_assists/v2.0/experiments/oracle_2024_2025` and
`oracle_2025_2026`. A historical GW5 integration check uses the existing Minutes
V2 artifact at `2026-09-17T23:59:59Z`; it is not a current forecast.

## View published forecasts in Streamlit

Run `streamlit run apps/fpl/app.py` and choose **Goals & Assists Forecast** under
Plan, then select the season and gameweek. The Gameweek Hub also previews the
published attacking forecasts. Gameweek totals combine doubles; fixture view
retains each match. Both views can be filtered and downloaded as CSV.

GW6 for 2026-2027 is published at
`data/predictions/goals_assists/v2.0/2026-2027/GW06`, using the matching Minutes V2
cutoff `2026-10-09T23:59:59Z`. The forecast retains the selected historical assist
process and remains experimental. The app reads these publication directories,
not the model-training experiment outputs.

Run the regression checks with:

```powershell
python -m pytest tests/test_goals_assists_v2.py -q -p no:cacheprovider
```
