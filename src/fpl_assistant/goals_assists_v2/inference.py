from __future__ import annotations

import numpy as np
import pandas as pd

from . import MODEL_VERSION
from .data import KEY, unique

MINUTE_FIELDS = ["p_start_cal", "p_cameo_cal", "pred_minutes_if_start", "pred_minutes_if_cameo"]


def validate_horizon_minutes(calendar: pd.DataFrame, candidates: pd.DataFrame, minutes: pd.DataFrame, gws: list[int]) -> None:
    unique(calendar, ["season", "match_id", "team_id"])
    unique(candidates, ["season", "player_id"])
    unique(minutes)
    scheduled = candidates.merge(calendar.loc[calendar.gw_orig.isin(gws)], on=["season", "team_id"], how="inner", validate="many_to_many")
    missing = scheduled[KEY].merge(minutes[KEY], on=KEY, how="left", indicator=True, validate="one_to_one")
    if missing._merge.eq("left_only").any():
        raise ValueError("Minutes artifact does not cover every scheduled candidate fixture in the horizon; missing forecasts are not blanks")


def forecast(rows: pd.DataFrame, models, minutes: pd.DataFrame, *, oracle: bool = False, baseline: bool = False) -> pd.DataFrame:
    unique(rows)
    out = rows.copy()
    if oracle:
        exposure = out.minutes.to_numpy(dtype=float)
        if (~np.isfinite(exposure) | (exposure < 0) | (exposure > 90)).any():
            raise ValueError("Invalid oracle minutes")
        ps, pc = (exposure > 0).astype(float), np.zeros(len(out))
        ms, mc = exposure, np.zeros(len(out))
        out["minutes_version"] = "oracle_observed_minutes_diagnostic"
    else:
        unique(minutes)
        required = [*MINUTE_FIELDS, "prediction_cutoff", "model_version"]
        if set(required) - set(minutes):
            raise ValueError("Missing compatible Minutes V2 inputs; no implicit fallback")
        out = out.drop(columns=[*MINUTE_FIELDS, "minutes_cutoff", "minutes_version"], errors="ignore").merge(
            minutes[[*KEY, *required]].rename(columns={"prediction_cutoff": "minutes_cutoff", "model_version": "minutes_version"}), on=KEY, how="left", validate="one_to_one")
        if out[required[:4]].isna().any().any():
            raise ValueError("Missing minutes for eligible player-fixtures; no implicit zero filling")
        if not out.minutes_version.eq("minutes/v2.0").all():
            raise ValueError("Requires compatible minutes/v2.0 artifacts")
        if not pd.to_datetime(out.minutes_cutoff, utc=True).eq(pd.to_datetime(out.prediction_cutoff, utc=True)).all():
            raise ValueError("Minutes and attack cutoffs differ")
        ps, pc, ms, mc = (out[col].to_numpy(dtype=float) for col in MINUTE_FIELDS)
        if any((~np.isfinite(x) | (x < 0) | (x > upper)).any() for x, upper in [(ps, 1), (pc, 1), (ms, 90), (mc, 90)]):
            raise ValueError("Invalid Minutes V2 probabilities or durations")
        # Minutes overrides set final exposure to zero; reflect confirmed absence.
        if "pred_exp_minutes_final" in minutes:
            overrides = minutes[[*KEY, "pred_exp_minutes_final"]]
            out = out.drop(columns=["pred_exp_minutes_final"], errors="ignore").merge(overrides, on=KEY, how="left", validate="one_to_one")
            absent = out.pred_exp_minutes_final.eq(0).to_numpy()
            ps, pc = ps.copy(), pc.copy()
            ps[absent], pc[absent] = 0, 0
    if (pd.to_datetime(out.date_sched, utc=True) < pd.to_datetime(out.prediction_cutoff, utc=True)).any():
        raise ValueError("Fixture precedes forecast cutoff")
    if models.calibration_end and (pd.to_datetime(out.prediction_cutoff, utc=True) < pd.Timestamp(models.calibration_end)).any():
        raise ValueError("Model calibration extends beyond prediction cutoff")
    if models.training_end and (pd.to_datetime(out.prediction_cutoff, utc=True) < pd.Timestamp(models.training_end)).any():
        raise ValueError("Model training extends beyond prediction cutoff")
    goal_rate, assist_rate = models.rates(out, baseline=baseline)
    if any((~np.isfinite(x) | (x < 0)).any() for x in (goal_rate, assist_rate)):
        raise ValueError("Invalid predicted rates")
    cameo = (1 - ps) * pc
    out["attack_expected_minutes"] = ps * ms + cameo * mc
    for name, rate in [("goals", goal_rate), ("provider_assists", assist_rate)]:
        ls, lc = rate * ms / 90, rate * mc / 90
        out[f"{name}_rate_p90"] = rate
        out[f"lambda_{name}_start"], out[f"lambda_{name}_cameo"] = ls, lc
        out[f"expected_{name}"] = ps * ls + cameo * lc
        probability = "p_goal_ge1" if name == "goals" else "p_provider_assist_ge1"
        out[probability] = ps * (-np.expm1(-ls)) + cameo * (-np.expm1(-lc))
    out["p_any_attacking_return"] = ps * (-np.expm1(-(goal_rate + assist_rate) * ms / 90)) + cameo * (-np.expm1(-(goal_rate + assist_rate) * mc / 90))
    out["provider_assist_points_proxy"] = 3 * out.expected_provider_assists
    goal_points = out.pos.map({"GK": 6, "DEF": 6, "MID": 5, "FWD": 4})
    if goal_points.isna().any():
        raise ValueError("Unknown FPL position")
    out["expected_attacking_points_proxy"] = out.expected_goals * goal_points + out.provider_assist_points_proxy
    out["model_version"] = MODEL_VERSION
    out["assist_model_family"] = "historical" if baseline or getattr(models, "selected_assist_family", "pooled") == "historical" else "pooled"
    out["evaluation_mode"] = "oracle_minutes_diagnostic" if oracle else "forecast_minutes"
    out["diagnostic_flags"] = "conditional_poisson;mean_duration_approximation;conditional_goal_assist_independence;provider_assist_points_proxy"
    out.loc[out.pos.eq("GK"), "diagnostic_flags"] += ";goalkeeper_smoothed_separate_rate"
    if "history_matches" in out:
        out.loc[out.history_matches.eq(0), "diagnostic_flags"] += ";cold_start"
    if "corner_share_history" in out:
        out.loc[out.corner_share_history.isna(), "diagnostic_flags"] += ";corner_history_unavailable_or_undefined"
    if "xa_minutes_long" in out:
        out.loc[out.xa_minutes_long.eq(0), "diagnostic_flags"] += ";xa_history_unavailable"
    if "penalty_role_unknown" in out:
        out.loc[out.penalty_role_unknown.eq(True), "diagnostic_flags"] += ";penalty_role_unknown"
    return out


def aggregate_horizon(predictions: pd.DataFrame, gws: list[int], candidates: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a dense player/GW grid including blanks, and horizon totals."""
    unique(predictions)
    if not gws or len(set(gws)) != len(gws):
        raise ValueError("Select distinct gameweeks")
    cuts = pd.to_datetime(predictions.prediction_cutoff, utc=True).unique()
    if len(cuts) != 1:
        raise ValueError("A horizon must share one information cutoff")
    selected = predictions.loc[predictions.gw_orig.isin(gws)]
    ids = ["season", "player_id"]
    pool = (candidates[ids] if candidates is not None else predictions[ids]).drop_duplicates()
    grid = pool.merge(pd.DataFrame({"gw_orig": gws}), how="cross")
    counts = ["expected_goals", "expected_provider_assists", "provider_assist_points_proxy", "expected_attacking_points_proxy"]
    probs = ["p_goal_ge1", "p_provider_assist_ge1", "p_any_attacking_return"]
    def reduce(frame, keys):
        grouped = frame.groupby(keys, as_index=False)
        summed = grouped[counts].sum()
        for col in probs:
            p = grouped[col].agg(lambda x: 1 - np.prod(1 - x))
            summed = summed.merge(p, on=keys, validate="one_to_one")
        return summed
    per_gw = grid.merge(reduce(selected, [*ids, "gw_orig"]), on=[*ids, "gw_orig"], how="left", validate="one_to_one")
    per_gw[counts + probs] = per_gw[counts + probs].fillna(0)
    horizon = reduce(per_gw, ids)
    for frame in (per_gw, horizon):
        frame["prediction_cutoff"] = pd.Timestamp(cuts[0]).isoformat()
        frame["probability_assumption"] = "independent_fixture_approximation"
        frame["model_version"] = MODEL_VERSION
    return per_gw, horizon
