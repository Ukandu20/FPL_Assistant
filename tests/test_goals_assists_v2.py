from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fpl_assistant.goals_assists_v2.corners import corner_exposures
from fpl_assistant.goals_assists_v2.data import load_config, prepare, select_labels, unique
from fpl_assistant.goals_assists_v2.features import ASSIST_FEATURES, GOAL_FEATURES, build_features
from fpl_assistant.goals_assists_v2.inference import aggregate_horizon, forecast, validate_horizon_minutes
from fpl_assistant.goals_assists_v2.models import train
from fpl_assistant.goals_assists_v2.evaluation import metrics


def rows():
    return select_labels(pd.DataFrame({
        "season": ["2024-2025"] * 4, "match_id": ["a", "b", "c", "d"],
        "player_id": ["p"] * 4, "team_id": ["t"] * 4, "opponent_id": ["o"] * 4,
        "date_sched": pd.to_datetime(["2024-08-01", "2024-08-08", "2024-08-15", "2024-08-22"], utc=True),
        "available_at": pd.to_datetime(["2024-08-03", "2024-08-10", "2024-08-17", "2024-08-24"], utc=True),
        "minutes": [90, 1, 90, 0], "is_starter": [1, 0, 1, 0], "pos": ["MID"] * 4,
        "was_home": [1] * 4, "gw_orig": [1, 2, 3, 4],
        "understat_assists": [0, 1, 0, np.nan], "whoscored_assists": [1, 0, 0, np.nan],
        "xa": [.3, .2, .4, np.nan], "key_passes": [2, 1, 2, np.nan],
        "npxg": [.5, .1, .2, np.nan], "np_goals": [1, 0, 0, np.nan],
        "goals": [1, 0, 0, np.nan], "historical_shots": [3, 1, 2, np.nan], "historical_sot": [1, 0, 1, np.nan],
        "player_corners": [0, 1, 0, np.nan], "on_pitch_team_corners": [3, 1, 0, np.nan],
        "penalty_goals": [0, 0, 0, np.nan], "penalty_attempts": [0, 0, 0, np.nan],
        "team_xg": [2., 2., 2., np.nan], "team_xga": [1., 1., 1., np.nan],
    }))


def config():
    return load_config("config/goals_assists_v2.json")


def test_label_zero_fallback_and_missing_are_distinct():
    d = select_labels(pd.DataFrame({"understat_assists": [0, np.nan, np.nan, 1], "whoscored_assists": [2, 1, np.nan, 0]}))
    assert d.provider_assists.iloc[0] == 0
    assert d.assist_disagreement.tolist() == [True, False, False, True]
    assert d.assist_fallback.tolist() == [False, True, False, False]
    assert pd.isna(d.provider_assists.iloc[2])
    with pytest.raises(ValueError):
        select_labels(pd.DataFrame({"understat_assists": [-1]}))


def test_duplicate_fixture_keys_rejected():
    with pytest.raises(ValueError):
        unique(pd.concat([rows(), rows().iloc[:1]]))


def test_missing_future_minutes_are_not_blanks_and_double_requires_both_matches():
    h = rows()
    calendar = h[["season", "match_id", "team_id", "gw_orig"]]
    pool = h[["season", "player_id", "team_id"]].drop_duplicates()
    validate_horizon_minutes(calendar, pool, h.iloc[:1], [1, 5])
    with pytest.raises(ValueError, match="not blanks"):
        validate_horizon_minutes(calendar, pool, h.iloc[:1], [1, 2])
    second = calendar.iloc[:1].copy()
    second["match_id"] = "extra"
    with pytest.raises(ValueError, match="not blanks"):
        validate_horizon_minutes(pd.concat([calendar, second]), pool, h.iloc[:1], [1])


def test_exposure_weighted_features_and_fixed_horizon_cutoff():
    h = rows()
    t = h.iloc[2:].copy()
    t["prediction_cutoff"] = pd.Timestamp("2024-08-12", tz="UTC")
    f = build_features(h, t, config())
    w = np.exp2(-np.array([9, 2]) / 365)
    expected = 90 * np.dot(w, [.3, .2]) / np.dot(w, [90, 1])
    assert np.allclose(f.xa_p90_long, expected)
    assert f.history_matches.tolist() == [2, 2]
    assert np.allclose(f.corner_share_history, w[1] / (3 * w[0] + w[1]))
    changed = h.copy()
    changed.loc[2:, ["xa", "np_goals"]] = 999
    f2 = build_features(changed, t, config())
    pd.testing.assert_frame_equal(f[ASSIST_FEATURES + GOAL_FEATURES], f2[ASSIST_FEATURES + GOAL_FEATURES])


def test_finishing_matches_nonpenalty_exposure_and_no_delayed_features():
    h = rows()
    t = h.iloc[2:3].copy()
    t["prediction_cutoff"] = pd.Timestamp("2024-08-12", tz="UTC")
    f = build_features(h, t, config())
    assert f.finishing_ratio_two_season.iloc[0] == pytest.approx(11 / 10.6)
    assert not any("provider_assists" in name for name in ASSIST_FEATURES)
    assert not any("recent" in name or "gca" in name for name in GOAL_FEATURES)


def test_missing_availability_cannot_enter_either_history_window():
    h = rows()
    h.loc[0, "available_at"] = pd.NaT
    t = h.iloc[2:3].copy()
    t["prediction_cutoff"] = pd.Timestamp("2024-08-12", tz="UTC")
    f = build_features(h, t, config())
    assert f.history_matches.iloc[0] == 1
    assert f.xa_p90_two_season.iloc[0] == pytest.approx(18)


def events():
    # Same-second provider ordering puts the corner after the substitution off.
    return pd.DataFrame({
        "match_id": ["a"] * 6, "event_id": [str(i) for i in range(6)],
        "team_id": ["t"] * 6, "player_id": [None, "p", "p", "q", "q", None],
        "type": ["Start", "Pass", "SubstitutionOff", "SubstitutionOn", "Pass", "End"],
        "minute": [0, 10, 60, 60, 60, 90], "second": [0] * 6,
        "qualifiers": ["", "CornerTaken", "", "", "CornerTaken", ""],
        "coverage_status": ["complete"] * 6,
    })


def test_corner_substitution_boundary_dedup_and_missing():
    p = pd.DataFrame({"match_id": ["a", "a", "a", "missing"], "player_id": ["p", "q", "r", "p"], "team_id": ["t"] * 4, "is_starter": [1, 0, 1, 1]})
    ev = events()
    f = corner_exposures(p, pd.concat([ev, ev.iloc[1:2]]))
    assert f.player_corners.tolist()[:3] == [1, 1, 0]
    assert f.on_pitch_team_corners.tolist()[:3] == [1, 1, 2]
    assert f.corner_share.tolist()[:3] == [1, 1, 0]
    assert pd.isna(f.corner_share.iloc[3])
    ev.loc[1, "qualifiers"] = ""
    f = corner_exposures(p.iloc[:1], ev)
    assert f.on_pitch_team_corners.iloc[0] == 0
    assert pd.isna(f.corner_share.iloc[0])
    ev.loc[0, "coverage_status"] = "partial"
    assert pd.isna(corner_exposures(p.iloc[:1], ev).player_corners.iloc[0])


def test_conflicting_event_duplicates_rejected():
    ev = events()
    duplicate = ev.iloc[1:2].copy()
    duplicate["minute"] = 11
    with pytest.raises(ValueError):
        corner_exposures(rows().iloc[:1], pd.concat([ev, duplicate]))


class FixedModel:
    training_end = ""
    calibration_end = ""

    def rates(self, frame, baseline=False):
        return np.ones(len(frame)), np.ones(len(frame))


def inputs():
    d = rows().iloc[2:3].copy()
    d["prediction_cutoff"] = pd.Timestamp("2024-08-12", tz="UTC")
    minutes = d[["season", "match_id", "player_id", "prediction_cutoff"]].copy()
    minutes["model_version"] = "minutes/v2.0"
    minutes["p_start_cal"] = .5
    minutes["p_cameo_cal"] = .5
    minutes["pred_minutes_if_start"] = 90
    minutes["pred_minutes_if_cameo"] = 18
    return d, minutes


def test_mixture_counts_any_return_and_penalty_cameo_exposure():
    d, m = inputs()
    f = forecast(d, FixedModel(), m)
    assert f.expected_goals.iloc[0] == pytest.approx(.55)
    assert f.p_goal_ge1.iloc[0] == pytest.approx(.5 * (1 - np.exp(-1)) + .25 * (1 - np.exp(-.2)))
    assert f.p_any_attacking_return.iloc[0] == pytest.approx(.5 * (1 - np.exp(-2)) + .25 * (1 - np.exp(-.4)))
    assert f.p_any_attacking_return.iloc[0] != pytest.approx(1 - (1 - f.p_goal_ge1.iloc[0]) ** 2)


@pytest.mark.parametrize("kind", ["missing", "cutoff", "range", "version"])
def test_minutes_validation(kind):
    d, m = inputs()
    if kind == "missing":
        m = m.iloc[:0]
    elif kind == "cutoff":
        m["prediction_cutoff"] = "2024-08-11"
    elif kind == "range":
        m["p_start_cal"] = 2
    else:
        m["model_version"] = "minutes/v1"
    with pytest.raises(ValueError):
        forecast(d, FixedModel(), m)


def test_confirmed_absence_override_zeroes_all_outputs():
    d, m = inputs()
    m["pred_exp_minutes_final"] = 0
    d["pred_exp_minutes_final"] = 0
    f = forecast(d, FixedModel(), m)
    assert f.expected_goals.iloc[0] == f.p_any_attacking_return.iloc[0] == 0


def test_double_blank_horizon_and_cutoff_guard():
    d, m = inputs()
    p = forecast(d, FixedModel(), m)
    second = p.copy()
    second["match_id"] = "double"
    p = pd.concat([p, second])
    gw, horizon = aggregate_horizon(p, [3, 4, 5])
    assert gw.expected_goals.tolist() == pytest.approx([1.1, 0, 0])
    assert horizon.p_goal_ge1.iloc[0] == pytest.approx(1 - (1 - p.p_goal_ge1.iloc[0]) ** 2)
    p.iloc[1, p.columns.get_loc("prediction_cutoff")] = pd.Timestamp("2024-08-13", tz="UTC")
    with pytest.raises(ValueError):
        aggregate_horizon(p, [3, 4])


def test_train_smoke_gk_and_artifact_roundtrip(tmp_path):
    import joblib
    h = rows()
    h["prediction_cutoff"] = h.date_sched
    f = build_features(h, h, config())
    model = train(f, config())
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    restored = joblib.load(path)
    d = f.iloc[2:3].copy()
    d["pos"] = "GK"
    g, a = restored.rates(d)
    assert g[0] > 0 and a[0] > 0


def test_evaluation_retains_and_reports_missing_zero_minute_labels():
    d, m = inputs()
    p = forecast(d, FixedModel(), m)
    missing = p.copy()
    missing[["provider_assists", "goals"]] = np.nan
    report = metrics(pd.concat([p, missing]), {"provider_assists": .1, "goals": .2})
    assert report["eligible_rows"] == 2
    assert report["outcomes"]["provider_assists"]["missing_labels"] == 1
    assert "prevalence_brier" in report["outcomes"]["provider_assists"]


def test_provider_preparation_preserves_official_labels_and_quarantines_conflicts(tmp_path):
    cfg = config()
    cfg["seasons"] = ["2024-2025"]
    for field in ["registry_root", "understat_root", "whoscored_root", "fpl_root"]:
        cfg[field] = str(tmp_path / field)
    def write(root, name, frame):
        path = tmp_path / root / "2024-2025" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    r = rows().iloc[:1].copy()
    r["date_played"] = r.date_sched
    r["fbref_id"] = r.match_id
    r["player"] = "Player"
    write("registry_root", "player_fixture_calendar.csv", r)
    us = r[["season", "match_id", "player_id"]].copy()
    us["assists"], us["xa"], us["goals"], us["xg"] = 0, .3, 1, .5
    write("understat_root", "player_match.csv", us)
    ws = r[["season", "match_id", "player_id"]].copy()
    ws["assists"], ws["key_passes"] = 1, 2
    write("whoscored_root", "player_match/summary.csv", ws)
    official = r[["match_id", "player_id", "team_id"]].copy()
    official["assists"] = 2
    write("fpl_root", "gws/merged_gws.csv", official)
    output, audit = prepare(cfg, "2024-09-01")
    assert output.provider_assists.iloc[0] == 0
    assert output.official_fpl_assists.iloc[0] == 2
    assert output.whoscored_assists.iloc[0] == 1
    assert output.corner_coverage.iloc[0] == "unavailable"
    conflict = r.copy()
    conflict["team_id"] = "other"
    write("registry_root", "player_fixture_calendar.csv", pd.concat([r, conflict]))
    with pytest.raises(ValueError, match="canonical keys"):
        prepare(cfg, "2024-09-01")
    # A diagnostic must reject both sides of a conflict, never choose a team.
    valid = r.copy()
    valid["player_id"] = "uncontested"
    write("registry_root", "player_fixture_calendar.csv", pd.concat([r, conflict, valid]))
    cfg["quarantine_registry_conflicts"] = True
    output, audit = prepare(cfg, "2024-09-01")
    assert output.player_id.tolist() == ["uncontested"]
    rejected = audit["quarantined_registry_rows"]
    assert len(rejected) == 2
    assert {row["team_id"] for row in rejected} == {r.team_id.iloc[0], "other"}
