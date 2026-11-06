import json
import os
import sys

import pytest

from fpl_assistant.pipelines import weekly_refresh as refresh


def options(root, *extra):
    return refresh.parse_args(["--season", "2026-2027", "--repo-root", str(root), *extra])


def checkout(tmp_path):
    (tmp_path / "src/fpl_assistant").mkdir(parents=True)
    return tmp_path


def test_weekly_plan_dependencies_and_cache_policy(tmp_path):
    plan = refresh.build_plan(options(tmp_path))
    names = [step["name"] for step in plan]
    assert names.index("fpl-roster") < names.index("whoscored-clean")
    assert names.index("whoscored-schedule") < names.index("whoscored-events")
    assert names.index("understat-clean") < names.index("fpl-metrics")
    assert names.index("fixtures") < names.index("team-form")
    assert not refresh.PAUSED_STAGES.intersection(names)
    assert names.index("player-calendar") < names.index("eligibility") < names.index("player-form")
    assert names[-1] == "assurance"
    events = next(step["command"] for step in plan if step["name"] == "whoscored-events")
    assert "--completed-only" in events
    assert "--skip-existing" not in events and "--no-cache" not in events
    assert "whoscored-previews" not in names
    processing = refresh.build_plan(options(tmp_path, "--processing-only"))
    assert all("scrape" not in step["command"][3] for step in processing)
    assert len(processing) < len(plan)


def test_dry_run_does_not_write(tmp_path, capsys):
    root = checkout(tmp_path)
    assert refresh.execute(options(root, "--dry-run", "--from-stage", "player-form")) == 0
    assert not (root / "data").exists()
    output = capsys.readouterr().out
    assert "player-form" in output and "assurance" in output
    assert "whoscored-events" not in output


def test_failure_stops_downstream_and_resume_retries_failed_stage(tmp_path, monkeypatch):
    root = checkout(tmp_path)
    calls = []
    should_fail = True

    def run(command, root, env, log):
        nonlocal should_fail
        calls.append(log.name)
        assert env["SOCCERDATA_DIR"] == str(root / "data/_soccerdata")
        if "player-form" in log.name and should_fail:
            should_fail = False
            return 7
        return 0

    monkeypatch.setattr(refresh, "run_stage", run)
    args = options(root, "--from-stage", "team-form")
    assert refresh.execute(args) == 7
    assert not any("assurance" in name for name in calls)
    state_path = root / "data/meta/weekly_refresh/2026-2027-full.json"
    state = json.loads(state_path.read_text())
    assert state["status"] == "failed"
    assert state["stages"]["player-form"]["exit_code"] == 7
    assert not (state_path.parent / "refresh.lock").exists()
    calls.clear()
    assert refresh.execute(options(root, "--resume")) == 0
    assert [name.split("-", 1)[1] for name in calls] == ["player-form.log", "assurance.log"]
    assert json.loads(state_path.read_text())["status"] == "complete"
    calls.clear()
    assert refresh.execute(options(root, "--resume")) == 0
    assert calls == []


def test_resume_rejects_changed_plan(tmp_path, monkeypatch):
    root = checkout(tmp_path)
    monkeypatch.setattr(refresh, "run_stage", lambda *a: 1)
    assert refresh.execute(options(root, "--from-stage", "assurance")) == 1
    with pytest.raises(ValueError, match="saved plan differs"):
        refresh.execute(options(root, "--resume", "--headless"))


def test_existing_calendar_is_preserved(tmp_path, monkeypatch):
    root = checkout(tmp_path)
    calendar = root / "data/processed/registry/fixtures/2026-2027/fixture_calendar.csv"
    calendar.parent.mkdir(parents=True)
    calendar.write_text("existing enriched calendar")
    monkeypatch.setattr(refresh, "run_stage", lambda *a: 9)
    assert refresh.execute(options(root, "--from-stage", "fixture-bootstrap")) == 9
    state = json.loads((root / "data/meta/weekly_refresh/2026-2027-full.json").read_text())
    assert state["stages"]["fixture-bootstrap"]["status"] == "success"
    assert state["stages"]["fpl-gameweeks"]["status"] == "failed"
    assert calendar.read_text() == "existing enriched calendar"


def test_lock_blocks_other_runs_and_cleans_up(tmp_path):
    lock = tmp_path / "refresh.lock"
    with refresh.refresh_lock(lock):
        with pytest.raises(RuntimeError, match="Another refresh"):
            with refresh.refresh_lock(lock):
                pytest.fail("second run acquired shared registry lock")
    assert not lock.exists()


def test_stage_streams_output_and_returns_exit_code(tmp_path, capsys):
    log = tmp_path / "stage.log"
    command = [sys.executable, "-u", "-c",
               "import sys; print('provider output'); print('provider error', file=sys.stderr); sys.exit(4)"]
    assert refresh.run_stage(command, tmp_path, os.environ.copy(), log) == 4
    assert "provider output" in log.read_text()
    assert "provider error" in capsys.readouterr().out


def test_resume_date_fingerprint_and_options(tmp_path):
    args = options(tmp_path, "--headless", "--include-previews")
    plan = refresh.build_plan(args)
    assert any(step["name"] == "whoscored-previews" for step in plan)
    events = next(step["command"] for step in plan if step["name"] == "whoscored-events")
    assert "--headless" in events and "--headed" not in events
    original = refresh.fingerprint(plan, args)
    args.clubelo_date = "2026-10-17"
    assert original == refresh.fingerprint(refresh.build_plan(args), args)
    explicit = options(tmp_path, "--clubelo-date", "2026-10-17")
    different = options(tmp_path, "--clubelo-date", "2026-10-18")
    assert refresh.fingerprint(refresh.build_plan(explicit), explicit) == refresh.fingerprint(refresh.build_plan(different), different)


@pytest.mark.parametrize("processing_only", [False, True])
def test_resume_removes_paused_clubelo_stages(tmp_path, monkeypatch, processing_only):
    root = checkout(tmp_path)
    extra = ["--processing-only"] if processing_only else []
    # Reproduce a checkpoint made before ClubElo was paused.
    with monkeypatch.context() as old:
        old.setattr(refresh, "PAUSED_STAGES", set())
        old.setattr(refresh, "run_stage", lambda *a: 1)
        assert refresh.execute(options(root, *extra, "--from-stage", "clubelo-clean")) == 1
    mode = "processing" if processing_only else "full"
    path = root / f"data/meta/weekly_refresh/2026-2027-{mode}.json"
    original = path.read_text()
    assert refresh.execute(options(root, *extra, "--resume", "--dry-run")) == 0
    assert path.read_text() == original
    if not processing_only:
        with pytest.raises(ValueError, match="saved plan differs"):
            refresh.execute(options(root, *extra, "--resume", "--headless"))
    calls = []
    monkeypatch.setattr(refresh, "run_stage", lambda command, *a: calls.append(command) or 0)
    assert refresh.execute(options(root, *extra, "--resume")) == 0
    state = json.loads(path.read_text())
    assert [step["name"] for step in state["plan"]][state["start_index"]] == "team-form"
    assert len(calls) == 5
    assert not any("clubelo" in command[3] for command in calls)
    assert state["status"] == "complete"


def test_whoscored_coverage_rejects_schema_only_and_missing_matches(tmp_path):
    season = tmp_path / "data/raw/whoscored/WhoScored/ENG-Premier League/2627"
    season.mkdir(parents=True)
    (season / "ws_schedule.csv").write_text("game_id,status\n101,FT\n102,FT\n103,scheduled\n")
    surfaces = ["events/events.csv", "derived/match_info.csv", "derived/lineups.csv",
                "stats/player_match_stats.csv", "stats/team_match_stats.csv"]
    for surface in surfaces:
        path = season / surface
        path.parent.mkdir(exist_ok=True)
        path.write_text("game_id\n101\n102\n")
    refresh.validate_whoscored_events(tmp_path, "2026-2027")
    (season / surfaces[0]).write_text("game_id\n")
    with pytest.raises(RuntimeError, match="missing 2 completed"):
        refresh.validate_whoscored_events(tmp_path, "2026-2027")
    (season / surfaces[0]).write_text("game_id\n101\n")
    with pytest.raises(RuntimeError, match="102"):
        refresh.validate_whoscored_events(tmp_path, "2026-2027")


def test_zero_exit_with_failed_coverage_stops_before_cleaning(tmp_path, monkeypatch):
    root = checkout(tmp_path)
    calls = []
    monkeypatch.setattr(refresh, "run_stage", lambda command, *a: calls.append(command) or 0)

    def reject(*args):
        raise RuntimeError("Missing completed match payloads")

    monkeypatch.setattr(refresh, "validate_whoscored_events", reject)
    assert refresh.execute(options(root, "--from-stage", "whoscored-events")) == 1
    assert len(calls) == 1
    state = json.loads((root / "data/meta/weekly_refresh/2026-2027-full.json").read_text())
    assert state["stages"]["whoscored-events"]["status"] == "failed"
    assert "Missing completed" in state["stages"]["whoscored-events"]["error"]


@pytest.mark.parametrize("season", ["2026", "2026-27", "2026-2028", "../../x"])
def test_invalid_seasons_rejected(season):
    with pytest.raises(SystemExit):
        refresh.parse_args(["--season", season])
