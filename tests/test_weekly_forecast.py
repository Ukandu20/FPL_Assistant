import json

import pytest

from fpl_assistant.minutes_v2.cli import build_parser as minutes_parser
from fpl_assistant.pipelines import weekly_forecast as forecast
from fpl_assistant.pipelines import weekly_refresh as refresh


def arguments(root, *extra):
    return ["--repo-root", str(root), "--season", "2026-2027",
            "--cutoff", "2026-10-23T14:00:00-04:00", "--gws", "10,8,9",
            "--minutes-model-dir", "models/minutes", "--goals-model-dir", "models/goals", *extra]


def inputs(root):
    (root / "src/fpl_assistant").mkdir(parents=True)
    for name in ("models/minutes/models.pkl", "models/minutes/calibrators.pkl",
                 "models/minutes/model_card.json", "models/goals/model.joblib",
                 "models/goals/model_card.json", "config/minutes_v2.json",
                 "config/goals_assists_v2.json"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")


def test_forecast_plan_shares_cutoff_horizon_and_minutes(tmp_path):
    args = forecast.parse_args(arguments(tmp_path, "--overrides", "absence.csv",
                                         "--archetype-seasons", "2025-2026", "2026-2027"))
    plan = forecast.build_plan(args)
    assert [step["name"] for step in plan] == ["archetypes", "minutes", "goals-prepare", "goals"]
    assert all(args.cutoff in step["command"] for step in plan)
    assert args.cutoff == "2026-10-23T18:00:00+00:00"
    minute_args = minutes_parser().parse_args(plan[1]["command"][4:])
    goals = plan[3]["command"]
    assert minute_args.gws == goals[goals.index("--gws") + 1] == "8,9,10"
    assert minute_args.output == goals[goals.index("--minutes") + 1]
    assert minute_args.overrides == "absence.csv"
    assert plan[0]["command"][-3:] == ["--seasons", "2025-2026", "2026-2027"]
    assert goals[goals.index("--dataset") + 1].endswith("GW08/dataset/player_fixture.csv")
    assert all("train" not in step["command"] for step in plan)


@pytest.mark.parametrize("extra", [
    ["--cutoff", "2026-10-23"], ["--cutoff", "bad"],
    ["--gws", "8,8"], ["--gws", "0"], ["--gws", "39"], ["--gws", "x"],
    ["--season", "2026-2028"],
])
def test_forecast_rejects_invalid_options(tmp_path, extra):
    with pytest.raises(SystemExit):
        forecast.parse_args(arguments(tmp_path, *extra))


def test_forecast_dry_run_has_no_writes(tmp_path, capsys):
    (tmp_path / "src/fpl_assistant").mkdir(parents=True)
    assert forecast.main(arguments(tmp_path, "--dry-run")) == 0
    assert "goals-prepare" in capsys.readouterr().out
    assert not (tmp_path / "data").exists()


def test_forecast_checks_inputs_before_publication(tmp_path, monkeypatch):
    (tmp_path / "src/fpl_assistant").mkdir(parents=True)
    monkeypatch.setattr(refresh, "run_stage", lambda *a: pytest.fail("ran without model inputs"))
    assert forecast.main(arguments(tmp_path)) == 1
    assert not (tmp_path / "data").exists()


def test_forecast_failure_resume_and_separate_checkpoint(tmp_path, monkeypatch, capsys):
    inputs(tmp_path)
    state_dir = tmp_path / "data/meta/weekly_refresh"
    state_dir.mkdir(parents=True)
    data_checkpoint = state_dir / "2026-2027-full.json"
    data_checkpoint.write_text('{"data": "unchanged"}')
    calls = []
    fail = True

    def run(command, root, env, log):
        nonlocal fail
        name = log.name.split("-", 1)[1].removesuffix(".log")
        calls.append(name)
        if name == "minutes" and fail:
            fail = False
            return 7
        return 0

    monkeypatch.setattr(refresh, "run_stage", run)
    assert forecast.main(arguments(tmp_path)) == 7
    assert calls == ["archetypes", "minutes"]
    assert forecast.main(arguments(tmp_path, "--resume", "--gws", "11")) == 1
    calls.clear()
    assert forecast.main(arguments(tmp_path, "--resume")) == 0
    assert calls == ["minutes", "goals-prepare", "goals"]
    state = json.loads((state_dir / "2026-2027-forecast.json").read_text())
    assert state["status"] == "complete"
    assert data_checkpoint.read_text() == '{"data": "unchanged"}'
    assert not (state_dir / "refresh.lock").exists()
    assert "Assurance passed" not in capsys.readouterr().out
    calls.clear()
    assert forecast.main(arguments(tmp_path, "--resume")) == 0
    assert not calls
