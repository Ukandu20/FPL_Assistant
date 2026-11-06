from __future__ import annotations

import numpy as np
import pandas as pd

RATE_FIELDS = ["xa", "key_passes", "npxg", "historical_shots", "historical_sot"]
COMMON = ["corner_share_history", "corner_opportunities", "history_minutes", "history_matches",
          "team_attack_history", "opponent_defence_history", "was_home", "pos"]
ASSIST_FEATURES = [f"{field}_{stat}_{window}" for field in ["xa", "key_passes"] for window in ["long", "two_season"] for stat in ["p90", "minutes", "matches"]] + COMMON
GOAL_FEATURES = [f"{field}_p90_{window}" for field in ["npxg", "historical_shots", "historical_sot"] for window in ["long", "two_season"]] + ["finishing_ratio_long", "finishing_ratio_two_season"] + COMMON


def build_features(history: pd.DataFrame, targets: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Each target cutoff is independent; future horizon rows never enter history."""
    history = history.copy()
    targets = targets.copy().reset_index(drop=True)
    history["available_at"] = pd.to_datetime(history.available_at, utc=True)
    targets["prediction_cutoff"] = pd.to_datetime(targets.prediction_cutoff, utc=True)
    if targets.prediction_cutoff.isna().any():
        raise ValueError("Missing feature cutoff")
    numeric = ["minutes", *RATE_FIELDS, "np_goals", "provider_assists", "player_corners", "on_pitch_team_corners", "penalty_goals", "penalty_attempts"]
    for col in numeric:
        history[col] = pd.to_numeric(history.get(col, pd.Series(np.nan, index=history.index)), errors="coerce")
    groups = {}
    for player, h in history.groupby("player_id", sort=False):
        groups[player] = {
            "time": h.available_at.array.as_unit("ns").asi8,
            "available": h.available_at.notna().to_numpy(),
            "year": h.season.str[:4].astype(int).to_numpy(),
            "values": h[numeric].to_numpy(dtype=float),
            "team": h.team_id.to_numpy(),
        }
    # Canonical calendars repeat team statistics once per eligible player.
    team_cols = ["season", "match_id", "team_id", "available_at"]
    team = history[team_cols].drop_duplicates(team_cols[:3]).copy()
    attack_col = "team_xg" if "team_xg" in history else "xg"
    defence_col = "team_xga" if "team_xga" in history else "xga"
    source = history.drop_duplicates(team_cols[:3])
    team["attack"] = pd.to_numeric(source.get(attack_col, pd.Series(np.nan, index=source.index)), errors="coerce").to_numpy()
    team["defence"] = pd.to_numeric(source.get(defence_col, pd.Series(np.nan, index=source.index)), errors="coerce").to_numpy()
    teams = {tid: g for tid, g in team.groupby("team_id")}
    # Team penalty opportunity process has one exposure per completed match.
    penalties = history.groupby(["season", "match_id", "team_id", "available_at"], as_index=False)["penalty_attempts"].sum(min_count=1)
    pen_teams = {tid: g for tid, g in penalties.groupby("team_id")}
    team_players = {tid: g[["player_id", "available_at", "penalty_attempts"]] for tid, g in history.groupby("team_id")}
    feature_rows, context_cache = [], {}
    for row in targets.itertuples(index=False):
        cutoff = pd.Timestamp(row.prediction_cutoff)
        feat = {}
        g = groups.get(row.player_id)
        vals = np.empty((0, len(numeric)))
        weights = np.array([])
        years = np.array([])
        past_times = np.array([], dtype=np.int64)
        if g is not None:
            valid = g["available"] & (g["time"] < cutoff.value) & (g["values"][:, 0] > 0)
            vals = g["values"][valid]
            past_times = g["time"][valid]
            days = (cutoff.value - g["time"][valid]) / 86_400_000_000_000
            weights = np.exp2(-days / config["history_halflife_days"])
            years = g["year"][valid]
        for window in ("long", "two_season"):
            w = weights if window == "long" else (years >= int(row.season[:4]) - 1).astype(float)
            for field in [*RATE_FIELDS, "provider_assists"]:
                idx = numeric.index(field)
                observed = np.isfinite(vals[:, idx])
                exposure = np.dot(w[observed], vals[observed, 0])
                feat[f"{field}_p90_{window}"] = 90 * np.dot(w[observed], vals[observed, idx]) / exposure if exposure > 0 else np.nan
                feat[f"{field}_minutes_{window}"] = exposure
                feat[f"{field}_matches_{window}"] = int(observed.sum()) if window == "long" else int((observed & (w > 0)).sum())
            goals, xg = vals[:, numeric.index("np_goals")], vals[:, numeric.index("npxg")]
            both = np.isfinite(goals) & np.isfinite(xg)
            prior = config["finishing_prior_xg"]
            feat[f"finishing_ratio_{window}"] = (np.dot(w[both], goals[both]) + prior) / (np.dot(w[both], xg[both]) + prior)
        numerator = vals[:, numeric.index("player_corners")]
        denominator = vals[:, numeric.index("on_pitch_team_corners")]
        valid = np.isfinite(numerator) & np.isfinite(denominator)
        opportunities = np.dot(weights[valid], denominator[valid])
        feat["corner_share_history"] = np.dot(weights[valid], numerator[valid]) / opportunities if opportunities > 0 else np.nan
        feat["corner_opportunities"] = opportunities
        feat["history_minutes"] = np.dot(weights, vals[:, 0])
        feat["history_matches"] = len(vals)
        if g is not None and len(vals):
            feat["history_latest_available_at"] = pd.Timestamp(int(past_times.max()), tz="UTC").isoformat()
        else:
            feat["history_latest_available_at"] = None
        feat["history_depth"] = "cold" if len(vals) == 0 else "short" if len(vals) < 10 else "established"
        pg, pa = vals[:, numeric.index("penalty_goals")], vals[:, numeric.index("penalty_attempts")]
        valid = np.isfinite(pg) & np.isfinite(pa)
        prior = config["penalty_prior_attempts"]
        feat["penalty_conversion"] = (np.dot(weights[valid], pg[valid]) + .75 * prior) / (np.dot(weights[valid], pa[valid]) + prior)
        cache_key = (row.team_id, row.opponent_id, cutoff.value)
        if cache_key not in context_cache:
            context = {}
            for tid, field, result in [(row.team_id, "attack", "team_attack_history"), (row.opponent_id, "defence", "opponent_defence_history")]:
                h = teams.get(tid)
                past = h.loc[h.available_at.lt(cutoff)] if h is not None else pd.DataFrame()
                context[result] = float(past[field].mean()) if not past.empty else np.nan
            h = pen_teams.get(row.team_id)
            past = h.loc[h.available_at.lt(cutoff), "penalty_attempts"].dropna() if h is not None else pd.Series(dtype=float)
            context["team_penalty_rate"] = (float(past.sum()) + .1 * 20) / (len(past) + 20)
            # Binary responsibility: latest team's largest decayed past penalty count.
            player_history = team_players.get(row.team_id)
            candidates = player_history.loc[player_history.available_at.lt(cutoff) & player_history.penalty_attempts.gt(0)].copy() if player_history is not None else pd.DataFrame()
            if candidates.empty:
                context["primary"] = None
            else:
                w = np.exp2(-(cutoff - candidates.available_at).dt.total_seconds() / 86400 / config["history_halflife_days"])
                scores = (candidates.penalty_attempts * w).groupby(candidates.player_id).sum()
                context["primary"] = scores.sort_values(ascending=False, kind="stable").index[0]
            context_cache[cache_key] = context
        context = context_cache[cache_key]
        feat.update({k: v for k, v in context.items() if k != "primary"})
        feat["primary_penalty_taker"] = int(context["primary"] == row.player_id)
        feat["penalty_role_unknown"] = context["primary"] is None
        feature_rows.append(feat)
    features = pd.DataFrame(feature_rows, index=targets.index)
    # Explicit feature namespace overwrites stale upstream features.
    targets = targets.drop(columns=list(features.columns), errors="ignore")
    return pd.concat([targets, features], axis=1)
