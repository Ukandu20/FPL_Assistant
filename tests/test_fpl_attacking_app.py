from pathlib import Path
import json

import pandas as pd
import pytest

from apps.fpl.attacking import attacking_table, forecast_files, load_attacking, ForecastPublicationError


def test_discovery_requires_complete_publication_and_orders_gws(tmp_path):
    for name in ("GW02", "GW10", "GW10_audit", "GW11"):
        folder = tmp_path / "2026-2027" / name
        folder.mkdir(parents=True)
        (folder / "fixture_predictions.csv").touch()
        if name != "GW11":
            (folder / "gameweek_predictions.csv").touch()
    assert [p.parent.name for p in forecast_files("2026-2027", tmp_path)] == ["GW10", "GW02"]
    assert forecast_files("2025-2026", tmp_path) == []


def publication(tmp_path):
    folder = tmp_path / "2026-2027" / "GW06"
    folder.mkdir(parents=True)
    fixtures = pd.DataFrame({
        "season": ["2026-2027"] * 3 + ["2025-2026"],
        "player_id": ["a", "a", "b", "a"], "player": ["Alice", "Alice", "Bob", "Old Alice"],
        "team_id": ["t", "t", "o", "t"], "team": ["ARS", "ARS", "LIV", "OLD"],
        "opponent_id": ["o", "o", "t", "o"], "pos": ["MID"] * 4,
        "gw_orig": [6] * 4, "match_id": ["one", "two", "one", "old"],
        "attack_expected_minutes": [0, 80, 90, 90], "expected_goals": [0, .4, .1, 99],
        "expected_provider_assists": [0, .2, .1, 99], "p_provider_assist_ge1": [0, .15, .1, 1],
    })
    fixtures["prediction_cutoff"] = "2026-10-09T23:59:59Z"
    fixtures.to_csv(folder / "fixture_predictions.csv", index=False)
    pd.DataFrame({
        "season": ["2026-2027", "2026-2027", "2025-2026"], "player_id": ["a", "b", "a"],
        "gw_orig": [6] * 3, "expected_goals": [.4, .1, 99],
        "expected_provider_assists": [.2, .1, 99], "p_provider_assist_ge1": [.15, .1, 1],
        "prediction_cutoff": ["2026-10-09T23:59:59Z"] * 3,
    }).to_csv(folder / "gameweek_predictions.csv", index=False)
    return folder / "fixture_predictions.csv"


def test_totals_keep_published_probabilities_and_sum_double_minutes(tmp_path):
    path = publication(tmp_path)
    totals, _ = load_attacking("2026-2027", path)
    assert totals.player.tolist() == ["Alice", "Bob"]
    assert totals.fixtures.tolist() == [2, 1]
    assert totals.attack_expected_minutes.tolist() == [80, 90]
    assert totals.p_provider_assist_ge1.tolist() == [.15, .1]
    fixtures, _ = load_attacking("2026-2027", path, view="fixture")
    assert len(fixtures) == 3
    assert fixtures.opponent.tolist() == ["LIV", "LIV", "ARS"]
    assert attacking_table(fixtures)["Provider assist %"].tolist() == [0, 15, 10]
    assert fixtures.p_provider_assist_ge1.tolist() == [0, .15, .1]


def test_no_hidden_season_fallback(tmp_path):
    path = publication(tmp_path)
    empty, _ = load_attacking("2022-2023", path)
    assert empty.empty


def test_streamlit_page_filters_and_fixture_view(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import apps.fpl.attacking as attacking
    path = publication(tmp_path)
    # Add required display and ranking fields to both publication tables.
    for name in ("fixture_predictions.csv", "gameweek_predictions.csv"):
        file = path.with_name(name)
        data = pd.read_csv(file)
        data["expected_attacking_points_proxy"] = data.expected_goals * 5 + data.expected_provider_assists * 3
        data["p_goal_ge1"] = .2
        data["p_any_attacking_return"] = .3
        data["prediction_cutoff"] = "2026-10-09T23:59:59Z"
        data.to_csv(file, index=False)
    original = attacking.forecast_files
    monkeypatch.setattr(attacking, "ATTACKING_ROOT", tmp_path)
    monkeypatch.setattr(attacking, "forecast_files", lambda season: original(season, tmp_path))
    app = AppTest.from_file(str(Path("apps/fpl/pages/5_attacking.py").resolve()), default_timeout=20).run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 2
    app.selectbox[2].select("Fixture rows").run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 3
    app.multiselect[0].select("ARS").run()
    assert not app.exception
    assert app.dataframe[0].value.Opponent.tolist() == ["LIV", "LIV"]


@pytest.mark.parametrize("view", ["fixture", "gameweek"])
@pytest.mark.parametrize("mismatch", ["cutoff", "missing_cutoff", "run_id", "marker"])
def test_rejects_mixed_revisions_in_both_views(tmp_path, view, mismatch):
    path = publication(tmp_path)
    totals = pd.read_csv(path.with_name("gameweek_predictions.csv"))
    if mismatch == "cutoff":
        totals["prediction_cutoff"] = "2026-10-08T23:59:59Z"
    elif mismatch == "missing_cutoff":
        totals = totals.drop(columns="prediction_cutoff")
    elif mismatch == "run_id":
        totals["forecast_run_id"] = "other-run-at-same-cutoff"
    else:
        path.with_name("forecast_meta.json").write_text(json.dumps({"prediction_cutoff": "2026-10-08T23:59:59Z"}))
    totals.to_csv(path.with_name("gameweek_predictions.csv"), index=False)
    with pytest.raises(ForecastPublicationError, match="incomplete or mixes revisions"):
        load_attacking("2026-2027", path, view=view)


def test_publication_marker_protects_same_cutoff_revisions(tmp_path):
    from fpl_assistant.goals_assists_v2.cli import publish_forecast
    path = publication(tmp_path)
    fixtures = pd.read_csv(path)
    totals = pd.read_csv(path.with_name("gameweek_predictions.csv"))
    frames = [("fixture_predictions", fixtures), ("gameweek_predictions", totals)]
    publish_forecast(path.parent, frames, {"prediction_cutoff": "2026-10-09T23:59:59Z"})
    first = pd.read_csv(path.with_name("gameweek_predictions.csv"))
    assert len(load_attacking("2026-2027", path)[0]) == 2
    publish_forecast(path.parent, frames, {"prediction_cutoff": "2026-10-09T23:59:59Z"})
    first.to_csv(path.with_name("gameweek_predictions.csv"), index=False)
    with pytest.raises(ForecastPublicationError):
        load_attacking("2026-2027", path)


@pytest.mark.parametrize("marker_change", ["missing", "missing_run", "missing_hashes", "tampered_hash"])
def test_modern_publication_requires_committed_integrity_marker(tmp_path, marker_change):
    from fpl_assistant.goals_assists_v2.cli import publish_forecast
    path = publication(tmp_path)
    frames = [("fixture_predictions", pd.read_csv(path)),
              ("gameweek_predictions", pd.read_csv(path.with_name("gameweek_predictions.csv")))]
    publish_forecast(path.parent, frames, {"prediction_cutoff": "2026-10-09T23:59:59Z"})
    marker = path.with_name("forecast_meta.json")
    metadata = json.loads(marker.read_text())
    if marker_change == "missing":
        marker.unlink()
    else:
        if marker_change == "missing_run":
            metadata.pop("forecast_run_id")
        elif marker_change == "missing_hashes":
            metadata.pop("artifacts")
        else:
            metadata["artifacts"]["fixture_predictions.csv"] = "wrong"
        marker.write_text(json.dumps(metadata))
    with pytest.raises(ForecastPublicationError):
        load_attacking("2026-2027", path)


def test_multigameweek_publication_filters_target_and_preserves_doubles(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import apps.fpl.attacking as attacking
    path = publication(tmp_path)
    for name in ("fixture_predictions.csv", "gameweek_predictions.csv"):
        file = path.with_name(name)
        data = pd.read_csv(file)
        later = data.loc[data.season.eq("2026-2027")].copy()
        later["gw_orig"] = 7
        if "match_id" in later:
            later["match_id"] = later.match_id + "-later"
        data = pd.concat([data, later], ignore_index=True)
        data["expected_attacking_points_proxy"] = data.expected_goals * 5
        data["p_goal_ge1"], data["p_any_attacking_return"] = .2, .3
        data.to_csv(file, index=False)
    original = attacking.forecast_files
    monkeypatch.setattr(attacking, "ATTACKING_ROOT", tmp_path)
    monkeypatch.setattr(attacking, "forecast_files", lambda season: original(season, tmp_path))
    app = AppTest.from_file(str(Path("apps/fpl/pages/5_attacking.py").resolve()), default_timeout=20).run()
    assert not app.exception
    assert set(app.dataframe[0].value.GW) == {6}
    next(x for x in app.selectbox if x.label == "Gameweek").select(7).run()
    assert not app.exception
    assert set(app.dataframe[0].value.GW) == {7}
    next(x for x in app.selectbox if x.label == "View").select("Fixture rows").run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 3
    assert set(app.dataframe[0].value.GW) == {7}


def test_hub_limits_rows_after_selecting_gameweek(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    import apps.fpl.attacking as attacking
    import streamlit as st
    path = tmp_path / "2026-2027/GW06/fixture_predictions.csv"
    data = pd.DataFrame({"player": ["A", "A", "B"], "gw_orig": [6, 7, 6],
                         "expected_attacking_points_proxy": [3., 10., 2.]})
    monkeypatch.setattr(attacking, "forecast_files", lambda season: [path])
    monkeypatch.setattr(attacking, "load_attacking", lambda *a, **k: (data.copy(), path))
    monkeypatch.setattr(st, "page_link", lambda *a, **k: None)
    app = AppTest.from_string("from apps.fpl.attacking import render_hub_attacking\nrender_hub_attacking('2026-2027', 2)").run()
    assert not app.exception
    assert app.dataframe[0].value.GW.tolist() == [6, 6]
    assert app.dataframe[0].value.Player.tolist() == ["A", "B"]


def test_page_warns_instead_of_displaying_mixed_revision(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import apps.fpl.attacking as attacking
    path = publication(tmp_path)
    file = path.with_name("gameweek_predictions.csv")
    data = pd.read_csv(file)
    data["prediction_cutoff"] = "2026-10-08T23:59:59Z"
    data.to_csv(file, index=False)
    original = attacking.forecast_files
    monkeypatch.setattr(attacking, "ATTACKING_ROOT", tmp_path)
    monkeypatch.setattr(attacking, "forecast_files", lambda season: original(season, tmp_path))
    app = AppTest.from_file(str(Path("apps/fpl/pages/5_attacking.py").resolve()), default_timeout=20).run()
    assert not app.exception
    assert not app.dataframe
    assert len(app.warning) == 1
    assert "mixes revisions" in app.warning[0].value


def test_page_recovers_from_cached_module_without_publication_error(monkeypatch):
    from streamlit.testing.v1 import AppTest
    import apps.fpl.attacking as attacking
    # Reproduce a long-running server retaining the previous module API.
    monkeypatch.delattr(attacking, "ForecastPublicationError")
    app = AppTest.from_file(str(Path("apps/fpl/pages/5_attacking.py").resolve()), default_timeout=20).run()
    assert not app.exception
    assert hasattr(attacking, "ForecastPublicationError")
