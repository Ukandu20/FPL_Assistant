"""Browse published goals/assists V2 forecasts without blending forecast revisions."""

from pathlib import Path
import hashlib
import json
import re

import pandas as pd
import streamlit as st

from apps.fpl.app_data import read_csv
from apps.fpl.catalog import PREDICTIONS_ROOT, file_version
from apps.fpl.forecast_selection import select_gameweek

ATTACKING_ROOT = PREDICTIONS_ROOT / "goals_assists" / "v2.0"


class ForecastPublicationError(ValueError):
    """An incomplete or inconsistent forecast must not be displayed."""


def _validate_publication(fixtures: pd.DataFrame, totals: pd.DataFrame, path: Path) -> None:
    message = "This forecast publication is incomplete or mixes revisions. Refresh the forecasts before using it."
    try:
        cutoffs = []
        for frame in (fixtures, totals):
            dates = pd.to_datetime(frame["prediction_cutoff"], utc=True, errors="coerce")
            if dates.isna().any() or dates.nunique() != 1:
                raise ForecastPublicationError(message)
            cutoffs.append(dates.iloc[0])
        if cutoffs[0] != cutoffs[1]:
            raise ForecastPublicationError(message)
        run_id = None
        if any("forecast_run_id" in frame for frame in (fixtures, totals)):
            runs = [frame["forecast_run_id"].dropna().unique().tolist() for frame in (fixtures, totals)]
            if len(runs[0]) != 1 or runs[0] != runs[1] or not str(runs[0][0]).strip():
                raise ForecastPublicationError(message)
            if any(frame["forecast_run_id"].isna().any() for frame in (fixtures, totals)):
                raise ForecastPublicationError(message)
            run_id = runs[0][0]
        marker = path.with_name("forecast_meta.json")
        if run_id is not None and not marker.is_file():
            raise ForecastPublicationError(message)
        if marker.is_file():
            metadata = json.loads(marker.read_text(encoding="utf-8"))
            if pd.to_datetime(metadata["prediction_cutoff"], utc=True) != cutoffs[0]:
                raise ForecastPublicationError(message)
            if (run_id is not None or metadata.get("forecast_run_id")) and metadata.get("forecast_run_id") != run_id:
                raise ForecastPublicationError(message)
            if run_id is not None and not metadata.get("artifacts"):
                raise ForecastPublicationError(message)
            if "artifacts" in metadata:
                for name in ("fixture_predictions.csv", "gameweek_predictions.csv"):
                    digest = hashlib.sha256(path.with_name(name).read_bytes()).hexdigest()
                    if digest != metadata["artifacts"][name]:
                        raise ForecastPublicationError(message)
    except (KeyError, ValueError, TypeError, OSError) as exc:
        raise ForecastPublicationError(message) from exc


def forecast_files(season: str, root: Path = ATTACKING_ROOT) -> list[Path]:
    folders = (root / season).glob("GW*")
    return [p / "fixture_predictions.csv" for p in sorted(
        (p for p in folders if p.is_dir() and re.fullmatch(r"GW\d+", p.name)
         and (p / "fixture_predictions.csv").is_file()
         and (p / "gameweek_predictions.csv").is_file()),
        key=lambda p: int(p.name[2:]), reverse=True,
    )]


def load_attacking(season: str, path: Path | None = None, *, view: str = "gameweek") -> tuple[pd.DataFrame, Path | None]:
    if view not in {"gameweek", "fixture"}:
        raise ValueError("Choose gameweek or fixture view")
    paths = forecast_files(season) if path is None else [path]
    if not paths:
        return pd.DataFrame(), None
    path = paths[0]
    totals_path = path.with_name("gameweek_predictions.csv")
    publication_paths = (path, totals_path, path.with_name("forecast_meta.json"))
    versions = tuple(file_version(p) for p in publication_paths)
    fixtures = read_csv(str(path), file_version(path)).copy()
    if "season" not in fixtures:
        return pd.DataFrame(), path
    fixtures = fixtures.loc[fixtures.season.astype(str).eq(season)].copy()
    if fixtures.empty:
        return fixtures, path
    totals = read_csv(str(totals_path), file_version(totals_path)).copy()
    if "season" not in totals:
        raise ForecastPublicationError("This forecast publication is incomplete. Refresh the forecasts before using it.")
    totals = totals.loc[totals.season.astype(str).eq(season)].copy()
    _validate_publication(fixtures, totals, path)
    if versions != tuple(file_version(p) for p in publication_paths):
        raise ForecastPublicationError("The forecast publication changed while loading. Reload this page.")
    # Resolve opponent names from the full publication before applying filters.
    names = fixtures.drop_duplicates("team_id").set_index("team_id")["team"]
    fixtures["opponent"] = fixtures.opponent_id.map(names).fillna(fixtures.opponent_id)
    if view == "fixture":
        return fixtures, path
    ids = ["season", "player_id"]
    metadata = fixtures[[*ids, "player", "team", "pos"]].drop_duplicates(ids)
    totals = totals.merge(metadata, on=ids, how="left", validate="many_to_one")
    exposure = fixtures.groupby([*ids, "gw_orig"], as_index=False).agg(
        attack_expected_minutes=("attack_expected_minutes", "sum"), fixtures=("match_id", "nunique"))
    totals = totals.merge(exposure, on=[*ids, "gw_orig"], how="left", validate="one_to_one")
    # A published blank is an observed absence of scheduled fixtures, not missing input.
    totals[["attack_expected_minutes", "fixtures"]] = totals[["attack_expected_minutes", "fixtures"]].fillna(0)
    return totals, path


def attacking_table(data: pd.DataFrame) -> pd.DataFrame:
    labels = {
        "player": "Player", "team": "Team", "pos": "Position", "gw_orig": "GW",
        "opponent": "Opponent", "date_sched": "Fixture date", "fixtures": "Fixtures",
        "attack_expected_minutes": "Expected minutes",
        "expected_goals": "Expected goals", "p_goal_ge1": "Goal %",
        "expected_provider_assists": "Expected provider assists", "p_provider_assist_ge1": "Provider assist %",
        "p_any_attacking_return": "Any attacking return %",
        "expected_attacking_points_proxy": "Attacking points proxy",
    }
    work = data.copy()
    for column in ("p_goal_ge1", "p_provider_assist_ge1", "p_any_attacking_return"):
        if column in work:
            work[column] = pd.to_numeric(work[column], errors="coerce") * 100
    return work[[c for c in labels if c in work]].rename(columns=labels).round(2)


def render_attacking(data: pd.DataFrame, path: Path | None) -> None:
    if data.empty:
        st.info("No published attacking forecast is available for this selection.")
        return
    st.caption(f"{path.parent.parent.name} · Publication from {path.parent.name} · Goals & assists V2 · Experimental forecast")
    st.caption("Provider assists may differ from official FPL assists. Attacking points are a proxy and exclude other FPL scoring components.")
    if "probability_assumption" in data:
        st.caption("Gameweek return chances use an independent-fixture approximation.")
    st.dataframe(attacking_table(data), hide_index=True, width="stretch", column_config={
        label: st.column_config.NumberColumn(format="%.1f%%")
        for label in ("Goal %", "Provider assist %", "Any attacking return %")
    })
    if "prediction_cutoff" in data:
        st.caption("Prediction cutoff: " + ", ".join(data.prediction_cutoff.dropna().astype(str).unique()))


def render_hub_attacking(season: str, row_limit: int | None) -> None:
    paths = forecast_files(season)
    if not paths:
        return
    st.subheader("Attacking forecast")
    path = st.selectbox("Forecast publication", paths, format_func=lambda p: f"From {p.parent.name}",
                        key=f"hub_attacking_gameweek_{season}")
    try:
        data, path = load_attacking(season, path)
    except ForecastPublicationError as exc:
        st.warning(str(exc))
        return
    data, _ = select_gameweek(data, key=f"hub_attacking_target_gw_{season}_{path.parent.name}")
    if not data.empty:
        data = data.sort_values("expected_attacking_points_proxy", ascending=False)
        if row_limit is not None:
            data = data.head(row_limit)
    render_attacking(data, path)
    st.page_link("pages/5_attacking.py", label="Browse all goals & assists forecasts")
