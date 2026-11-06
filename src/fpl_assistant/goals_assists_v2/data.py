from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .corners import corner_exposures

KEY = ["season", "match_id", "player_id"]


def unique(frame: pd.DataFrame, keys: list[str] = KEY) -> None:
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f"Missing or duplicate canonical keys: {keys}")


def select_labels(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for col in ("understat_assists", "whoscored_assists", "official_fpl_assists"):
        out[col] = pd.to_numeric(out.get(col, pd.Series(np.nan, index=out.index)), errors="raise")
        value = out[col].dropna()
        if ((value < 0) | (value % 1 != 0) | ~np.isfinite(value)).any():
            raise ValueError(f"Invalid count: {col}")
    us, ws = out.understat_assists, out.whoscored_assists
    out["provider_assists"] = us.combine_first(ws)
    out["assist_label_source"] = np.select([us.notna(), ws.notna()], ["understat", "whoscored"], default="missing")
    out["assist_fallback"] = us.isna() & ws.notna()
    out["assist_disagreement"] = us.notna() & ws.notna() & us.ne(ws)
    return out


def load_config(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def prepare(config: dict, cutoff: str) -> tuple[pd.DataFrame, dict]:
    """Publish provider-owned labels, with retrospective availability explicitly flagged.

    Old calendars sometimes expose team gf/xg under generic names. Those columns
    are never player labels. No missing DNP labels are manufactured from minutes.
    """
    frames, audit = [], {"sources": {}, "seasons": {}, "warnings": []}
    def read(path: Path) -> pd.DataFrame:
        data = pd.read_csv(path, low_memory=False)
        audit["sources"][str(path)] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "rows": len(data)}
        return data

    for season in config["seasons"]:
        reg = Path(config["registry_root"]) / season / "player_fixture_calendar.csv"
        if not reg.exists():
            audit["warnings"].append(f"Missing registry: {season}")
            continue
        rows = read(reg)
        rows["season"] = season
        duplicates = rows.duplicated(KEY, keep=False)
        if duplicates.any() and not config.get("quarantine_registry_conflicts", False):
            conflicts = rows.loc[duplicates, KEY].drop_duplicates()
            raise ValueError(
                f"{reg}: duplicate canonical keys: {len(conflicts)} player-fixture keys "
                f"across {int(duplicates.sum())} rows. "
                f"Examples: {conflicts.head(5).to_dict('records')}. "
                "Repair upstream identities; for a diagnostic only, "
                "--quarantine-registry-conflicts excludes every conflicting row and writes an audit."
            )
        if duplicates.any() and config.get("quarantine_registry_conflicts", False):
            rejected = rows.loc[duplicates, [*KEY, "team_id", "player", "date_sched"]].to_dict("records")
            audit.setdefault("quarantined_registry_rows", []).extend(rejected)
            audit["warnings"].append(f"Quarantined all {int(duplicates.sum())} rows of conflicting registry keys in {season}; no winner selected")
            rows = rows.loc[~duplicates].copy()
        unique(rows)
        # Keep official labels only where explicitly named; ast is provider-owned.
        rows["official_fpl_assists"] = np.nan
        # Registry assists may contain provider fallback; only explicit FPL source
        # evidence permits them to be treated as official labels.
        if "assists_source" in rows and "assists" in rows:
            rows["official_fpl_assists"] = pd.to_numeric(rows.assists, errors="coerce").where(rows.assists_source.eq("fpl"))
        fpl_path = Path(config["fpl_root"]) / season / "gws/merged_gws.csv"
        if fpl_path.exists():
            fpl = read(fpl_path)
            fpl["season"] = season
            if "match_id" not in fpl and "game_id" in fpl:
                bridge = rows[["fbref_id", "match_id"]].drop_duplicates()
                unique(bridge, ["fbref_id"])
                fpl = fpl.merge(bridge, left_on="game_id", right_on="fbref_id", how="left", validate="many_to_one")
            fpl = fpl.dropna(subset=KEY)
            fpl = fpl.merge(rows[[*KEY, "team_id"]], on=[*KEY, "team_id"], how="inner", validate="many_to_one")
            official = fpl[[*KEY, "assists"]].drop_duplicates().rename(columns={"assists": "_fpl_assists"})
            identical_count = len(fpl) - len(official)
            if identical_count:
                audit["warnings"].append(f"Collapsed {identical_count} identical FPL label records in {season}")
            unique(official)
            rows = rows.merge(official, on=KEY, how="left", validate="one_to_one")
            rows["official_fpl_assists"] = pd.to_numeric(rows.pop("_fpl_assists"), errors="coerce").combine_first(rows.official_fpl_assists)
        rows["date_sched"] = pd.to_datetime(rows.date_sched, utc=True)
        rows["date_played"] = pd.to_datetime(rows.date_played, utc=True, errors="coerce")
        rows["available_at"] = rows.date_played + pd.Timedelta(days=config["result_availability_delay_days"])
        rows["availability_source"] = "retrospective_result_delay_proxy"
        rows["pos"] = rows.pos.replace({"GKP": "GK"})
        us_path = Path(config["understat_root"]) / season / "player_match.csv"
        ws_root = Path(config["whoscored_root"]) / season
        us = read(us_path) if us_path.exists() else pd.DataFrame(columns=KEY)
        us["season"] = season
        unresolved = us[KEY].isna().any(axis=1)
        if unresolved.any():
            audit["warnings"].append(f"Excluded {int(unresolved.sum())} Understat rows without canonical identity in {season}")
            us = us.loc[~unresolved].copy()
        unique(us)
        mapping = {"assists": "understat_assists", "xa": "xa", "goals": "goals", "xg": "player_xg"}
        us = us.rename(columns=mapping)
        # Drop ambiguous registry attack labels so provider data owns the namespace.
        rows = rows.drop(columns=[*mapping.values(), "npxg", "np_goals", "penalty_goals", "penalty_attempts"], errors="ignore")
        rows = rows.merge(us[[*KEY, *[v for v in mapping.values() if v in us]]], on=KEY, how="left", validate="one_to_one")
        schedule_path = us_path.parent / "schedule.csv"
        if schedule_path.exists():
            schedule = read(schedule_path)
            context = schedule[["match_id", "team_id", "team_xg", "opp_xg"]].rename(columns={"opp_xg": "team_xga"})
            unique(context, ["match_id", "team_id"])
            rows = rows.drop(columns=["team_xg", "team_xga"], errors="ignore").merge(context, on=["match_id", "team_id"], how="left", validate="many_to_one")
        rows["understat_version"] = "processed_snapshot:" + audit["sources"].get(str(us_path), {}).get("sha256", "missing")[:12]
        ws_path = ws_root / "player_match/summary.csv"
        if ws_path.exists():
            ws = read(ws_path)
            unique(ws)
            cols = ["assists", "key_passes", "shots_total", "shots_on_target", "processing_version", "metric_definition_version"]
            ws = ws[[*KEY, *[c for c in cols if c in ws]]].rename(columns={"assists": "whoscored_assists", "shots_total": "historical_shots", "shots_on_target": "historical_sot", "processing_version": "whoscored_version"})
            rows = rows.drop(columns=[c for c in ws if c not in KEY], errors="ignore")
            rows = rows.merge(ws, on=KEY, how="left", validate="one_to_one")
        for name in ("understat_assists", "whoscored_assists", "xa", "goals", "player_xg", "key_passes", "historical_shots", "historical_sot", "whoscored_version", "metric_definition_version"):
            if name not in rows:
                rows[name] = np.nan
        # Penalties are decomposed using Understat shots, never mixed goal/xG ratios.
        shots_path = us_path.parent / "shot_events.csv"
        if shots_path.exists():
            shots = read(shots_path)
            shots = shots.drop_duplicates(["match_id", "shot_id"])
            penalty = shots.situation.astype(str).str.contains("Penalty", case=False)
            shots["penalty_xg"] = pd.to_numeric(shots.xg, errors="raise").where(penalty, 0)
            shots["penalty_attempts"] = penalty.astype(int)
            shots["penalty_goals"] = (penalty & shots.result.astype(str).eq("Goal")).astype(int)
            sums = shots.groupby(KEY, as_index=False)[["penalty_xg", "penalty_attempts", "penalty_goals"]].sum()
            rows = rows.merge(sums, on=KEY, how="left", validate="one_to_one")
            # Observed Understat player-match rows with zero shots have zero penalties.
            for name in ("penalty_xg", "penalty_attempts", "penalty_goals"):
                rows[name] = rows[name].where(rows.player_xg.isna(), rows[name].fillna(0))
            rows["npxg"] = rows.player_xg - rows.penalty_xg
            rows["np_goals"] = rows.goals - rows.penalty_goals
        for name in ("npxg", "np_goals", "penalty_attempts", "penalty_goals"):
            if name not in rows:
                rows[name] = np.nan
        for name in ("player_corners", "on_pitch_team_corners", "corner_share"):
            rows[name] = np.nan
        rows["corner_coverage"] = "unavailable"
        events_path = ws_root / "events/normalized_events.parquet"
        try:
            if events_path.exists() and ws_path.exists():
                cols = ["match_id", "player_id", "team_id", "type", "minute", "expanded_minute", "second", "event_id", "qualifiers", "coverage_status", "card_type"]
                events = pd.read_parquet(events_path, columns=cols)
                audit["sources"][str(events_path)] = {"sha256": hashlib.sha256(events_path.read_bytes()).hexdigest(), "rows": len(events)}
                wp = read(ws_path)
                corners = corner_exposures(wp, events)
                rows = rows.drop(columns=["player_corners", "on_pitch_team_corners", "corner_share", "corner_coverage"]).merge(corners, on=["match_id", "player_id"], how="left", validate="one_to_one")
        except (OSError, ValueError) as exc:
            audit["warnings"].append(f"Corners unavailable {season}: {exc}")
        rows = select_labels(rows)
        audit["seasons"][season] = {
            "rows": len(rows), "understat_xa_coverage": float(rows.xa.notna().mean()),
            "positive_minutes_xa_coverage": float(rows.loc[rows.minutes.gt(0), "xa"].notna().mean()),
            "label_sources": rows.assist_label_source.value_counts().to_dict(),
            "disagreements": int(rows.assist_disagreement.sum()),
            "corner_rows": int(rows.corner_coverage.eq("complete").sum()),
            "timestamp_safe_eligibility_rows": int(rows.get("eligibility_timestamp_safe", pd.Series(False, index=rows.index)).astype(str).str.lower().eq("true").sum()),
        }
        frames.append(rows)
    if not frames:
        raise ValueError("No registry seasons available")
    output = pd.concat(frames, ignore_index=True)
    unique(output)
    audit["prediction_cutoff"] = pd.to_datetime(cutoff, utc=True).isoformat()
    audit["availability_limitation"] = "Result availability uses completed-date + configured delay; provider snapshots are retrospective, not archived as-of revisions."
    return output, audit
