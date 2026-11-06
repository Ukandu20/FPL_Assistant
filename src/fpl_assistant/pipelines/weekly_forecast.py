"""Refresh archetypes, Minutes V2 and Goals/Assists V2 from processed data."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import re
import sys

from .weekly_refresh import execute


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", required=True)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--cutoff", required=True, help="One timezone-aware ISO timestamp for all stages.")
    parser.add_argument("--gws", required=True, help="Comma-separated target gameweeks, e.g. 8,9,10.")
    parser.add_argument("--minutes-model-dir", required=True)
    parser.add_argument("--goals-model-dir", required=True)
    parser.add_argument("--minutes-config", default="config/minutes_v2.json")
    parser.add_argument("--goals-config", default="config/goals_assists_v2.json")
    parser.add_argument("--overrides", help="Timestamped confirmed-absence overrides for Minutes V2.")
    parser.add_argument("--archetype-seasons", nargs="+", help="Evidence seasons; default discovers joinable seasons.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--resume", action="store_true")
    selection.add_argument("--from-stage", help="Start at a named stage using existing upstream outputs.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"\d{4}-\d{4}", args.season) or int(args.season[5:]) != int(args.season[:4]) + 1:
        parser.error("--season must be consecutive years, e.g. 2026-2027")
    try:
        cutoff = datetime.fromisoformat(args.cutoff)
        if cutoff.tzinfo is None:
            raise ValueError
        args.cutoff = cutoff.astimezone(timezone.utc).isoformat()
    except ValueError:
        parser.error("--cutoff must be an ISO timestamp with a timezone, e.g. 2026-10-23T18:00:00Z")
    try:
        gws = [int(value.strip()) for value in args.gws.split(",")]
        if not gws or any(gw < 1 or gw > 38 for gw in gws) or len(gws) != len(set(gws)):
            raise ValueError
        args.gws = ",".join(str(gw) for gw in sorted(gws))
    except ValueError:
        parser.error("--gws must contain distinct gameweeks from 1 to 38")
    # Shared executor options. Forecast checkpoints are separate from data refresh.
    args.processing_only = False
    args.clubelo_date_explicit = False
    return args


def build_plan(args: argparse.Namespace) -> list[dict]:
    first_gw = int(args.gws.split(",")[0])
    minutes_file = f"data/predictions/minutes/v2/{args.season}/GW{first_gw:02d}.csv"
    goals_dir = f"data/predictions/goals_assists/v2.0/{args.season}/GW{first_gw:02d}"
    # Keep prepared inputs alongside the forecast instead of overwriting the
    # dataset used by a historical training experiment.
    dataset_dir = f"{goals_dir}/dataset"
    commands = [
        ("archetypes", ["fpl_assistant.archetypes.publish_cli", "--current-season", args.season,
                        "--as-of", args.cutoff, "--strict-input-contract"]),
        ("minutes", ["fpl_assistant.minutes_v2.cli", "--config", args.minutes_config, "forecast",
                     "--artifact-dir", args.minutes_model_dir, "--season", args.season,
                     "--prediction-cutoff", args.cutoff, "--gws", args.gws,
                     "--legacy-compatibility", "--output", minutes_file]),
        ("goals-prepare", ["fpl_assistant.goals_assists_v2.cli", "--config", args.goals_config,
                           "prepare", "--cutoff", args.cutoff, "--output", dataset_dir]),
        ("goals", ["fpl_assistant.goals_assists_v2.cli", "--config", args.goals_config, "forecast",
                   "--dataset", f"{dataset_dir}/player_fixture.csv", "--minutes", minutes_file,
                   "--model-dir", args.goals_model_dir, "--cutoff", args.cutoff,
                   "--gws", args.gws, "--output", goals_dir]),
    ]
    if args.archetype_seasons:
        commands[0][1].extend(["--seasons", *args.archetype_seasons])
    if args.overrides:
        commands[1][1].extend(["--overrides", args.overrides])
    return [{"name": name, "command": [sys.executable, "-u", "-m", *command]}
            for name, command in commands]


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        if not args.dry_run:
            required = [args.minutes_config, args.goals_config]
            required.extend(str(Path(args.minutes_model_dir) / name)
                            for name in ("models.pkl", "calibrators.pkl", "model_card.json"))
            required.extend(str(Path(args.goals_model_dir) / name)
                            for name in ("model.joblib", "model_card.json"))
            if args.overrides:
                required.append(args.overrides)
            for value in required:
                if not (args.repo_root / value).is_file():
                    raise ValueError(f"Missing forecast input: {value}")
        return execute(args, plan=build_plan(args), checkpoint_mode="forecast")
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Forecast refresh error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
