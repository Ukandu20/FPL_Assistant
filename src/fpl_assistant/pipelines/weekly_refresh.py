"""Run the active-season refresh with checkpoints and streamed per-stage logs."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import date, datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from uuid import uuid4

from ._weekly_refresh_steps import STEPS

# Temporarily paused while ClubElo acquisition is unavailable.
PAUSED_STAGES = {"clubelo-scrape", "clubelo-clean"}


def build_plan(args: argparse.Namespace) -> list[dict]:
    values = dict(season=args.season, start_year=args.season[:4],
                  clubelo_date=args.clubelo_date)
    plan = []
    for definition in STEPS:
        if definition["name"] in PAUSED_STAGES:
            continue
        if args.processing_only and definition["acquisition"]:
            continue
        if definition["name"] == "whoscored-previews" and not args.include_previews:
            continue
        command = [sys.executable, "-u", "-m"] + [
            value.format(**values) for value in definition["args"]
        ]
        if args.headless and definition["name"] == "whoscored-events":
            command[command.index("--headed")] = "--headless"
        plan.append({"name": definition["name"], "command": command})
    return plan


def fingerprint(plan: list[dict], args: argparse.Namespace) -> str:
    # Today's discovery date changes between invocations, but resuming must keep
    # the original date. An explicitly supplied date remains part of the plan.
    normalized = json.loads(json.dumps(plan))
    if not args.clubelo_date_explicit:
        for step in normalized:
            if step["name"] == "clubelo-scrape":
                cmd = step["command"]
                cmd[cmd.index("--date") + 1] = "<run-date>"
    payload = json.dumps(normalized, sort_keys=True) + str(args.repo_root.resolve())
    return hashlib.sha256(payload.encode()).hexdigest()


def save_state(path: Path, state: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


@contextmanager
def refresh_lock(path: Path):
    """All seasons/modes use the same lock because registries are shared."""
    try:
        handle = path.open("x", encoding="utf-8")
    except FileExistsError:
        raise RuntimeError(
            f"Another refresh may be running. Lock: {path}. "
            "If a previous process crashed, verify it has stopped before removing this lock."
        ) from None
    try:
        with handle:
            handle.write(f"pid={os.getpid()} started={datetime.now(timezone.utc).isoformat()}\n")
        yield
    finally:
        path.unlink()


def run_stage(command: list[str], root: Path, env: dict, log_path: Path) -> int:
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n$ " + subprocess.list2cmdline(command) + "\n")
        log.flush()
        process = subprocess.Popen(
            command, cwd=root, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
        )
        try:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            return process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
        finally:
            if process.stdout is not None:
                process.stdout.close()


def validate_whoscored_events(root: Path, season: str) -> None:
    # The legacy scraper can catch acquisition errors and exit zero after
    # writing schema-only CSVs. Require completed-match coverage before cleaning.
    import pandas as pd
    from fpl_assistant.providers.whoscored.scrape.whoscored_match_stats_scraper import (
        _completed_match_ids, _raw_season_folder, _read_saved_schedule,
    )

    raw = root / "data/raw/whoscored"
    league = "ENG-Premier League"
    expected = set(_completed_match_ids(_read_saved_schedule(raw, league, season)))
    if not expected:
        raise RuntimeError("WhoScored schedule contains no completed matches; use the preseason workflow.")
    season_dir = raw / "WhoScored" / league / _raw_season_folder(season)
    for relative in ("events/events.csv", "derived/match_info.csv", "derived/lineups.csv",
                     "stats/player_match_stats.csv", "stats/team_match_stats.csv"):
        path = season_dir / relative
        if not path.exists():
            raise RuntimeError(f"Missing WhoScored output: {path}")
        frame = pd.read_csv(path, usecols=["game_id"])
        observed = set(pd.to_numeric(frame["game_id"], errors="coerce").dropna().astype(int))
        missing = sorted(expected - observed)
        if missing:
            raise RuntimeError(f"WhoScored {relative} is missing {len(missing)} completed matches: {missing[:20]}")


def execute(
    args: argparse.Namespace, *, plan: list[dict] | None = None,
    checkpoint_mode: str | None = None,
) -> int:
    root = args.repo_root.resolve()
    if not (root / "src/fpl_assistant").is_dir():
        raise ValueError(f"Not an FPL Assistant checkout: {root}")
    plan = build_plan(args) if plan is None else plan
    names = [step["name"] for step in plan]
    if args.from_stage and args.from_stage not in names:
        raise ValueError(f"Stage is not enabled: {args.from_stage}. Enabled: {', '.join(names)}")
    start = names.index(args.from_stage) if args.from_stage else 0
    mode = checkpoint_mode or ("processing" if args.processing_only else "full")
    state_dir = root / "data/meta/weekly_refresh"
    state_path = state_dir / f"{args.season}-{mode}.json"
    signature = fingerprint(plan, args)
    state = None
    resume_start = None
    if args.resume:
        if not state_path.exists():
            raise ValueError(f"No previous run to resume: {state_path}")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        saved_plan = state["plan"]
        active_saved_plan = [step for step in saved_plan if step["name"] not in PAUSED_STAGES]
        if fingerprint(active_saved_plan, args) != signature:
            raise ValueError("The saved plan differs. Use the same options or start a new run without --resume.")
        plan = active_saved_plan
        start = sum(step["name"] not in PAUSED_STAGES
                    for step in saved_plan[:state["start_index"]])
        resume_start = start
        # Only a contiguous successful prefix can be reused. Once something
        # reruns, all of its downstream stages must rerun as well.
        while start < len(plan) and state["stages"].get(plan[start]["name"], {}).get("status") == "success":
            start += 1

    if args.dry_run:
        for step in plan[start:]:
            note = " (only if calendar is absent)" if step["name"] == "fixture-bootstrap" else ""
            print(f"{step['name']}{note}\n  {subprocess.list2cmdline(step['command'])}")
        if start == len(plan):
            print("Saved run is complete. Omit --resume to start a fresh refresh.")
        return 0

    state_dir.mkdir(parents=True, exist_ok=True)
    with refresh_lock(state_dir / "refresh.lock"):
        # Read resume state again under the lock, ensuring it did not change
        # between plan selection and acquiring exclusive registry access.
        if state is not None and json.loads(state_path.read_text(encoding="utf-8")) != state:
            raise RuntimeError("Saved run changed; retry --resume.")
        if state is None:
            run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
            state = dict(fingerprint=signature, plan=plan, start_index=start,
                         run_id=run_id, stages={}, status="running")
        else:
            state.update(plan=plan, fingerprint=signature, start_index=resume_start)
        log_dir = state_dir / state["run_id"]
        log_dir.mkdir(exist_ok=True)
        env = os.environ.copy()
        env.update(PYTHONUTF8="1", PYTHONUNBUFFERED="1",
                   SOCCERDATA_DIR=str(root / "data/_soccerdata"), SOCCERDATA_LOGLEVEL="ERROR")
        env["PYTHONPATH"] = str(root / "src") + os.pathsep + env.get("PYTHONPATH", "")
        state["status"] = "running"
        save_state(state_path, state)
        print(f"Checkpoint: {state_path}\nLogs: {log_dir}", flush=True)
        for index in range(start, len(plan)):
            step = plan[index]
            name = step["name"]
            log_path = log_dir / f"{index + 1:02d}-{name}.log"
            record = dict(status="running", started=datetime.now(timezone.utc).isoformat(),
                          log=str(log_path))
            state["stages"][name] = record
            save_state(state_path, state)
            print(f"\n[{index + 1}/{len(plan)}] {name}", flush=True)
            started = time.monotonic()
            try:
                calendar = root / "data/processed/registry/fixtures" / args.season / "fixture_calendar.csv"
                if name == "fixture-bootstrap" and calendar.exists():
                    print("Using existing fixture calendar.", flush=True)
                    record["note"] = "Existing calendar; bootstrap unnecessary."
                    code = 0
                else:
                    code = run_stage(step["command"], root, env, log_path)
                    if code == 0 and name == "whoscored-events":
                        validate_whoscored_events(root, args.season)
                record["exit_code"] = code
                record["status"] = "success" if code == 0 else "failed"
            except (Exception, KeyboardInterrupt) as exc:
                code = 130 if isinstance(exc, KeyboardInterrupt) else 1
                record.update(status="failed", exit_code=code, error=str(exc))
                print(f"{name}: {exc}", file=sys.stderr)
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(f"\nRunner error: {exc}\n")
            record["seconds"] = round(time.monotonic() - started, 3)
            state["status"] = "running" if code == 0 else "failed"
            save_state(state_path, state)
            print(f"{name}: {record['status']} ({record['seconds']:.1f}s)", flush=True)
            if code:
                print(f"Stopped at {name}. See {log_path} and {state_path}. "
                      "Fix the cause and rerun with the same options plus --resume.", file=sys.stderr)
                return code if 0 < code < 256 else 1
        state["status"] = "complete"
        save_state(state_path, state)
        print(("Refresh complete. Assurance passed." if names[-1] == "assurance" else
               "Forecast refresh complete.") if start < len(plan) else
              "Saved run is complete. Omit --resume to start a fresh refresh.")
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", required=True, help="Active season, e.g. 2026-2027.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--processing-only", action="store_true", help="Reuse raw inputs; skip all downloads.")
    parser.add_argument("--include-previews", action="store_true", help="Also download optional WhoScored previews.")
    parser.add_argument("--headless", action="store_true", help="Run WhoScored events without a visible browser.")
    parser.add_argument("--clubelo-date", help="Discovery date (YYYY-MM-DD); defaults to today's local date.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--resume", action="store_true", help="Resume the last matching run; reuse successful stages.")
    selection.add_argument("--from-stage", help="Run this named stage and everything after it, using existing upstream data.")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without writing or running anything.")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"\d{4}-\d{4}", args.season) or int(args.season[5:]) != int(args.season[:4]) + 1:
        parser.error("--season must be consecutive years, e.g. 2026-2027")
    args.clubelo_date_explicit = args.clubelo_date is not None
    try:
        args.clubelo_date = date.fromisoformat(args.clubelo_date).isoformat() if args.clubelo_date else date.today().isoformat()
    except ValueError:
        parser.error("--clubelo-date must be a valid YYYY-MM-DD date")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        return execute(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Refresh error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
