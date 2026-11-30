from __future__ import annotations

import json
import os
from types import SimpleNamespace
from unittest.mock import Mock
from http.client import RemoteDisconnected
from pathlib import Path

import pandas as pd
import pytest

from fpl_assistant.providers.whoscored import whoscored_match_stats_scraper as ws
from fpl_assistant.providers.whoscored import whoscored_scraper as ws_legacy
from fpl_assistant.providers.whoscored import (
    CompetitionConfig,
    NativeWhoScoredBackend,
    extract_match_centre_payload,
    parse_calendar_mask,
    parse_embedded_tournament_fixtures,
    parse_missing_players_html,
    parse_schedule_month_payload,
    parse_season_options,
)
from fpl_assistant.testing.paths import get_test_soccerdata_dir


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "whoscored"
os.environ.setdefault("SOCCERDATA_DIR", str(get_test_soccerdata_dir().resolve()))


@pytest.mark.parametrize("schedule_score,expected", [(0, 0), (float("nan"), 2), (None, 2)])
def test_match_details_score_fallback_preserves_zero(schedule_score, expected):
    result = ws._extract_match_info_row(
        payload={"homeScore": 2, "awayScore": 3},
        schedule_row={"home_score": schedule_score, "away_score": 0},
        league="ENG-Premier League", season_int=2026, game_id=1,
    )
    assert result["home_score"] == expected
    assert result["away_score"] == 0


def _sample_payload() -> dict:
    return json.loads((FIXTURE_DIR / "sample_match_raw.json").read_text(encoding="utf-8"))


def _schedule_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "league": "ENG-Premier League",
                "season": 2025,
                "game": "2025-08-15 Home FC-Away FC",
                "game_id": 123456,
                "date": "2025-08-15",
                "start_time": "2025-08-15T19:00:00Z",
                "status": "FT",
                "stage": "Regular Season",
                "home_team_id": 10,
                "home_team": "Home FC",
                "away_team_id": 20,
                "away_team": "Away FC",
                "home_score": 2,
                "away_score": 1,
                "incidents": [
                    {
                        "minute": 11,
                        "type": {"displayName": "Goal"},
                        "subType": {"displayName": "OpenPlay"},
                        "teamId": 10,
                        "playerId": 101,
                        "playerName": "Home Starter",
                        "text": "Schedule incident"
                    }
                ],
            }
        ]
    )


def test_to_ws_season_int_formats():
    assert ws._to_ws_season_int("2025-2026") == 2025
    assert ws._to_ws_season_int("2024-25") == 2024
    assert ws._to_ws_season_int("25-26") == 2025
    assert ws._to_ws_season_int("2025") == 2025


def test_raw_season_folder_uses_compact_split_year_code():
    assert ws._raw_season_folder("2026-2027") == "2627"
    assert ws._raw_season_folder("2627") == "2627"
    assert ws._raw_season_folder(2026) == "2627"


def test_saved_schedule_falls_back_to_legacy_season_folder(tmp_path):
    legacy_dir = tmp_path / "WhoScored" / "ENG-Premier League" / "2026"
    legacy_dir.mkdir(parents=True)
    _schedule_df().to_csv(legacy_dir / "ws_schedule.csv", index=False)

    schedule = ws._read_saved_schedule(tmp_path, "ENG-Premier League", "2026-2027")

    assert schedule["game_id"].tolist() == [123456]
    assert schedule["season"].tolist() == [2025]
    assert not {"index", "level_0"}.intersection(schedule.columns)
    assert not any(str(column).startswith("Unnamed:") for column in schedule.columns)


def test_resolve_competitions_supports_explicit_and_groups():
    leagues = ws.resolve_competitions(
        explicit_leagues=["ENG-Premier League"],
        competition_groups=["major-international"],
        all_known_leagues=False,
        all_configured_competitions=False,
    )
    assert leagues[0] == "ENG-Premier League"
    assert "INT-World Cup" in leagues
    assert "INT-Copa America" in leagues


def test_resolve_competitions_rejects_unknown_group():
    with pytest.raises(ValueError):
        ws.resolve_competitions(
            explicit_leagues=None,
            competition_groups=["not-a-group"],
            all_known_leagues=False,
            all_configured_competitions=False,
        )


def test_normalize_events_from_raw_payload_fixture():
    payload = _sample_payload()
    schedule_row = _schedule_df().iloc[0].to_dict()

    df = ws._normalize_events_from_payload(
        payload=payload,
        schedule_row=schedule_row,
        league="ENG-Premier League",
        season_int=2025,
        game_id=123456,
    )

    assert {"game", "game_id", "type", "team", "player", "qualifiers"}.issubset(df.columns)
    assert df.shape[0] == 3
    assert set(df["type"].dropna()) >= {"FormationSet", "Start", "Pass"}
    pass_row = df.loc[df["type"] == "Pass"].iloc[0]
    assert pass_row["team"] == "Home FC"
    assert pass_row["player"] == "Home Starter"


def test_build_derived_tables_from_raw_payload_fixture():
    payloads = {123456: _sample_payload()}
    derived = ws.build_derived_tables(
        payloads=payloads,
        schedule_df=_schedule_df(),
        league="ENG-Premier League",
        season_int=2025,
        derived_tables=ws.DERIVED_TABLE_CHOICES,
    )

    assert derived["match_info"].iloc[0]["venue"] == "Example Stadium"
    assert derived["match_info"].iloc[0]["referee"] == "Jane Ref"
    assert derived["incidents"].shape[0] == 2
    assert set(derived["incidents"]["source"]) == {"raw", "schedule"}
    assert derived["player_dictionary"]["player_id"].nunique() == 4
    assert set(derived["lineups"]["lineup_status"]) >= {"starter", "bench"}
    assert set(derived["formations"]["source"]) >= {"payload_team", "raw_event"}


def test_build_derived_tables_empty_payloads_are_schema_only():
    derived = ws.build_derived_tables(
        payloads={},
        schedule_df=pd.DataFrame(),
        league="ENG-Premier League",
        season_int=2025,
        derived_tables=ws.DERIVED_TABLE_CHOICES,
    )

    assert list(derived["match_info"].columns) == ws.COLS_MATCH_INFO
    assert list(derived["lineups"].columns) == ws.COLS_LINEUPS
    assert derived["formations"].empty


def test_build_match_stats_tables_from_raw_payload_fixture():
    stats = ws.build_match_stats_tables(
        payloads={123456: _sample_payload()},
        report_blobs={123456: {"matchFacts": {"xg": {"home": 1.7, "away": 0.9}}}},
        schedule_df=_schedule_df(),
        league="ENG-Premier League",
        season_int=2025,
        stats_mode="all-visible",
    )

    assert set(stats) == {"team_match_stats", "player_match_stats", "match_fact_stats"}
    assert {"team", "stat_group", "stat_key", "source_tab"}.issubset(
        stats["team_match_stats"].columns
    )
    assert (stats["team_match_stats"]["team"] == "Home FC").any()
    assert (stats["player_match_stats"]["player"] == "Home Starter").any()
    assert (stats["match_fact_stats"]["source_tab"] == "report:matchFacts").any()


def test_build_match_stats_tables_collapses_minute_keyed_stat_mappings():
    payload = _sample_payload()
    payload["home"]["players"][0]["stats"] = {
        "possession": {"3": 1, "5": 1, "7": 2, "90": 7},
        "ratings": {"0": 6.5, "45": 7.1, "90": 7.8},
        "shotsTotal": {"90": 4},
    }

    stats = ws.build_match_stats_tables(
        payloads={123456: payload},
        report_blobs={},
        schedule_df=_schedule_df(),
        league="ENG-Premier League",
        season_int=2025,
        stats_mode="all-visible",
    )

    player_stats = stats["player_match_stats"]
    target = player_stats[player_stats["player"] == "Home Starter"]

    assert (target["stat_key"] == "possession").sum() == 1
    assert (target["stat_key"] == "ratings").sum() == 1
    assert (target["stat_key"] == "shots_total").sum() == 1
    assert target.loc[target["stat_key"] == "possession", "value_text"].iloc[0] == "7"
    assert target.loc[target["stat_key"] == "ratings", "value_text"].iloc[0] == "7.8"


def test_parse_native_season_options():
    html = """
    <html><body>
    <select id="seasons">
      <option value="/Regions/252/Tournaments/2/Seasons/9685">2025/2026</option>
      <option value="/Regions/252/Tournaments/2/Seasons/9314">2024/2025</option>
    </select>
    </body></html>
    """
    competition = CompetitionConfig(
        key="ENG-Premier League",
        source_name="England - Premier League",
        region_id=252,
        tournament_id=2,
        competition_type="club",
        season_mode="split-year",
    )

    records = parse_season_options(html, competition=competition)

    assert [record.season for record in records] == ["2025", "2024"]


def test_parse_native_schedule_month_payload():
    payload = {
        "tournaments": [
            {
                "matches": [
                    {
                        "id": 123456,
                        "startTimeUtc": "2025-08-15T19:00:00Z",
                        "status": "FT",
                        "homeTeamId": 10,
                        "homeTeamName": "Home FC",
                        "awayTeamId": 20,
                        "awayTeamName": "Away FC",
                        "homeScore": 2,
                        "awayScore": 1,
                    }
                ]
            }
        ]
    }

    df = parse_schedule_month_payload(
        payload,
        league="ENG-Premier League",
        season="2025",
        stage_id=1,
        stage_name="Regular Season",
    )

    assert df.iloc[0]["game_id"] == 123456
    assert df.iloc[0]["game"] == "2025-08-15 Home FC-Away FC"


def test_parse_native_missing_players_html():
    html = """
    <div id="missing-players">
      <div></div>
      <div>
        <table><tbody>
          <tr>
            <td class="pn"><a href="/Players/101/Home-Starter">Home Starter</a></td>
            <td class="reason"><span title="Hamstring">Hamstring</span></td>
            <td class="confirmed">Confirmed</td>
          </tr>
        </tbody></table>
      </div>
      <div>
        <table><tbody>
          <tr>
            <td class="pn"><a href="/Players/201/Away-Starter">Away Starter</a></td>
            <td class="reason"><span title="Suspension">Suspension</span></td>
            <td class="confirmed">Likely</td>
          </tr>
        </tbody></table>
      </div>
    </div>
    """

    df = parse_missing_players_html(
        html,
        schedule_row=_schedule_df().iloc[0].to_dict(),
        league="ENG-Premier League",
        season="2025",
    )

    assert set(df["team"]) == {"Home FC", "Away FC"}
    assert set(df["player_id"]) == {101, 201}


def test_extract_match_centre_payload():
    html = """
    <script>
      require.config.params['args'] = {"matchCentreData": {"matchId": 123456, "events": []}};
    </script>
    """

    payload = extract_match_centre_payload(html)

    assert payload == {"matchId": 123456, "events": []}


def test_extract_match_centre_payload_does_not_consume_event_type_dictionary():
    html = """
    <script>
      require.config.params['args'] = {
        matchId: 123456,
        matchCentreData: null,
        matchCentreEventTypeJson: {"shotSixYardBox": 0, "shotPenaltyArea": 1}
      };
    </script>
    """

    assert extract_match_centre_payload(html) is None


def test_parse_calendar_mask_from_js_object():
    html = """
    <script>
      var wsCalendar = {
        min: (new Date(2025, 7, 15)).toString(),
        max: (new Date(2026, 4, 24)).toString(),
        mask:{2025:{7:{15:1,16:1},8:{13:1}},2026:{0:{1:1},4:{24:1}}}
      };
    </script>
    """

    mask = parse_calendar_mask(html)

    assert mask == {"2025": ["7", "8"], "2026": ["0", "4"]}


def test_parse_embedded_tournament_fixtures():
    html = """
    <script type="application/json" data-hypernova-key="tournamentfixtures"><!--
    {"tournaments":[{"matches":[{"id":123456,"startTimeUtc":"2025-08-15T19:00:00Z","status":"FT","homeTeamId":10,"homeTeamName":"Home FC","awayTeamId":20,"awayTeamName":"Away FC","homeScore":2,"awayScore":1}]}]}
    --></script>
    """

    df = parse_embedded_tournament_fixtures(
        html,
        league="ENG-Premier League",
        season="2025",
        stage_id=1,
        stage_name="Regular Season",
    )

    assert df.iloc[0]["game_id"] == 123456
    assert df.iloc[0]["home_team"] == "Home FC"


def test_native_schedule_recovers_stage_after_blocked_season_page(tmp_path, monkeypatch):
    competition = CompetitionConfig(
        key="ENG-Premier League",
        source_name="England - Premier League",
        region_id=252,
        tournament_id=2,
        competition_type="club",
        season_mode="split-year",
    )
    backend = NativeWhoScoredBackend(
        competitions={competition.key: competition},
        cache_dir=tmp_path,
        browser_fallback=False,
    )
    stage_html = """
    <script>
      var wsCalendar = {mask:{2022:{7:{15:1}}}};
    </script>
    <script type="application/json" data-hypernova-key="tournamentfixtures"><!--
    {"tournaments":[{"matches":[{"id":123456,"startTimeUtc":"2022-08-15T19:00:00Z","status":"FT","homeTeamId":10,"homeTeamName":"Home FC","awayTeamId":20,"awayTeamName":"Away FC","homeScore":2,"awayScore":1}]}]}
    --></script>
    """

    def fake_fetch_text(url, _cache_path):
        if url.endswith("/Seasons/9075"):
            return "<title>Attention Required! | Cloudflare</title>"
        if url.endswith("/Stages/2"):
            return '<html><body><a href="/regions/252/tournaments/2/seasons/9075/stages/20934">Fixtures</a></body></html>'
        if url.endswith("/Stages/20934"):
            return stage_html
        raise AssertionError(url)

    def fake_fetch_json(url, _cache_path, marker=None):
        assert "/tournaments/20934/" in url
        return {"tournaments": []}

    monkeypatch.setattr(backend, "_fetch_text", fake_fetch_text)
    monkeypatch.setattr(backend, "_fetch_json", fake_fetch_json)

    schedule = backend.read_schedule(
        league="ENG-Premier League",
        season_record={
            "season": "2022",
            "season_id": 9075,
            "region_id": 252,
            "tournament_id": 2,
        },
    )

    assert schedule["game_id"].tolist() == [123456]
    assert schedule.loc[0, "stage_id"] == 20934


def test_native_fetch_text_uses_browser_after_remote_disconnect(tmp_path, monkeypatch):
    competition = CompetitionConfig(
        key="ENG-Premier League",
        source_name="England - Premier League",
        region_id=252,
        tournament_id=2,
        competition_type="club",
        season_mode="split-year",
    )
    backend = NativeWhoScoredBackend(
        competitions={competition.key: competition},
        cache_dir=tmp_path,
        browser_fallback=True,
        no_cache=True,
        no_store=True,
    )

    class DisconnectingOpener:
        def open(self, _request, *, timeout):
            assert timeout == 30
            raise RemoteDisconnected("remote closed the connection")

    backend._opener = DisconnectingOpener()
    monkeypatch.setattr(
        backend,
        "_fetch_text_with_browser",
        lambda url: f"<html>{url}</html>",
    )

    url = "https://www.whoscored.com/test"
    assert backend._fetch_text(url, tmp_path / "unused.html") == f"<html>{url}</html>"


@pytest.mark.parametrize("browser_path", [None, "C:/custom/chrome.exe"])
@pytest.mark.parametrize("navigation_fails", [False, True])
def test_native_browser_uses_managed_driver_and_always_quits(
    tmp_path, monkeypatch, browser_path, navigation_fails
):
    from fpl_assistant.providers.whoscored.scrape import whoscored_native_backend as native

    backend = NativeWhoScoredBackend(
        competitions={}, cache_dir=tmp_path, path_to_browser=browser_path
    )
    options = SimpleNamespace(add_argument=Mock(), binary_location="")
    manager = Mock()
    manager.binary_paths.return_value = {
        "driver_path": "C:/cache/chromedriver.exe",
        "browser_path": "C:/installed/chrome.exe",
    }
    service_factory = Mock()
    driver = Mock(page_source="<html>schedule</html>")
    if navigation_fails:
        driver.get.side_effect = RuntimeError("navigation failed")
    chrome = Mock(return_value=driver)
    monkeypatch.setattr(native, "ChromeOptions", lambda: options)
    monkeypatch.setattr(native, "SeleniumManager", lambda: manager)
    monkeypatch.setattr(native, "ChromeService", service_factory)
    monkeypatch.setattr(native, "webdriver", SimpleNamespace(Chrome=chrome))

    url = "https://www.whoscored.com/test"
    if navigation_fails:
        with pytest.raises(RuntimeError, match="navigation failed"):
            backend._fetch_text_with_browser(url)
    else:
        assert backend._fetch_text_with_browser(url) == "<html>schedule</html>"

    expected_args = ["--browser", "chrome", "--skip-driver-in-path"]
    if browser_path:
        expected_args.extend(["--browser-path", browser_path])
    manager.binary_paths.assert_called_once_with(expected_args)
    service_factory.assert_called_once_with(executable_path="C:/cache/chromedriver.exe")
    chrome.assert_called_once_with(service=service_factory.return_value, options=options)
    assert options.binary_location == (browser_path or "C:/installed/chrome.exe")
    driver.get.assert_called_once_with(url)
    driver.quit.assert_called_once_with()


def test_native_fetch_text_uses_browser_for_cloudflare_page(tmp_path, monkeypatch):
    competition = CompetitionConfig(
        key="ENG-Premier League",
        source_name="England - Premier League",
        region_id=252,
        tournament_id=2,
        competition_type="club",
        season_mode="split-year",
    )
    backend = NativeWhoScoredBackend(
        competitions={competition.key: competition},
        cache_dir=tmp_path,
        browser_fallback=True,
        no_cache=True,
        no_store=True,
    )

    class BlockedResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            return b"<title>Attention Required! | Cloudflare</title>"

    class BlockedOpener:
        def open(self, _request, *, timeout):
            assert timeout == 30
            return BlockedResponse()

    backend._opener = BlockedOpener()
    monkeypatch.setattr(backend, "_fetch_text_with_browser", lambda _url: "<html>usable</html>")

    assert backend._fetch_text("https://www.whoscored.com/test", tmp_path / "unused.html") == "<html>usable</html>"


def test_native_resolve_seasons_recovers_explicit_season_from_cache(tmp_path, monkeypatch):
    competition = CompetitionConfig(
        key="ENG-Premier League",
        source_name="England - Premier League",
        region_id=252,
        tournament_id=2,
        competition_type="club",
        season_mode="split-year",
    )
    backend = NativeWhoScoredBackend(
        competitions={competition.key: competition},
        cache_dir=tmp_path,
        browser_fallback=False,
        no_cache=True,
    )
    season_page = tmp_path / "pages" / competition.key / "2026" / "season.html"
    season_page.parent.mkdir(parents=True)
    season_page.write_text('<script>window.data = {"seasonId":11141};</script>', encoding="utf-8")
    monkeypatch.setattr(backend, "_fetch_text", lambda *_args: (_ for _ in ()).throw(RuntimeError("blocked")))

    seasons = backend.resolve_seasons(competition.key, ["2026-2027"])

    assert seasons.loc[(competition.key, "2026"), "season_id"] == 11141


def test_legacy_whoscored_scraper_delegates(monkeypatch):
    captured: dict[str, list[str]] = {}

    def fake_main(argv):
        captured["argv"] = list(argv)

    monkeypatch.setattr(ws_legacy, "whoscored_main", fake_main)
    ws_legacy.main(["--league", "ENG-Premier League", "--seasons", "2025-2026", "--delay", "0"])

    assert captured["argv"][:6] == [
        "--league",
        "ENG-Premier League",
        "--out-dir",
        "data/raw/whoscored",
        "--tables",
        "schedule",
    ]
    assert "--no-derived-tables" in captured["argv"]
