"""Gameweek and fixture views of published attacking forecasts."""

import importlib

import streamlit as st

from apps.fpl import attacking

# A running Streamlit session may retain the module from before publication
# validation was added. Refresh that older module before importing the new API.
if not hasattr(attacking, "ForecastPublicationError"):
    importlib.reload(attacking)

from apps.fpl.attacking import ATTACKING_ROOT, attacking_table, forecast_files, load_attacking, render_attacking, ForecastPublicationError
from apps.fpl.ui import page_header
from apps.fpl.forecast_selection import select_gameweek


def main() -> None:
    page_header("Goals & Assists Forecast", "Expected goals, provider assists and attacking-return chances.")
    seasons = sorted((p.name for p in ATTACKING_ROOT.iterdir() if p.is_dir() and forecast_files(p.name)), reverse=True) if ATTACKING_ROOT.is_dir() else []
    if not seasons:
        st.info("No attacking forecasts have been published yet.")
        return
    left, middle, right = st.columns(3)
    season = left.selectbox("Season", seasons)
    path = middle.selectbox("Forecast publication", forecast_files(season), format_func=lambda p: f"From {p.parent.name}")
    view = right.selectbox("View", ["Gameweek totals", "Fixture rows"])
    try:
        totals, path = load_attacking(season, path)
        selected, gw = select_gameweek(totals, key=f"attacking_gw_{season}_{path.parent.name}")
        if view == "Fixture rows":
            data, path = load_attacking(season, path, view="fixture")
            data = data.loc[data.gw_orig.eq(gw)].copy()
        else:
            data = selected
    except ForecastPublicationError as exc:
        st.warning(str(exc))
        return
    if data.empty:
        render_attacking(data, path)
        return
    left, middle, right = st.columns(3)
    teams = left.multiselect("Teams", sorted(data.team.dropna().unique()))
    positions = middle.multiselect("Positions", sorted(data.pos.dropna().unique()))
    search = right.text_input("Player name")
    filtered = data.copy()
    if teams:
        filtered = filtered.loc[filtered.team.isin(teams)]
    if positions:
        filtered = filtered.loc[filtered.pos.isin(positions)]
    if search.strip():
        filtered = filtered.loc[filtered.player.str.contains(search.strip(), case=False, regex=False, na=False)]
    rankings = {"Attacking points proxy": "expected_attacking_points_proxy", "Expected goals": "expected_goals",
                "Expected provider assists": "expected_provider_assists", "Any attacking return chance": "p_any_attacking_return"}
    rank = st.selectbox("Rank by", list(rankings))
    filtered = filtered.sort_values(rankings[rank], ascending=False)
    render_attacking(filtered, path)
    st.download_button("Download filtered forecast", attacking_table(filtered).to_csv(index=False),
                       file_name=f"attacking_{season}_GW{gw:02d}_{'gameweek' if view == 'Gameweek totals' else 'fixture'}.csv", mime="text/csv")


if __name__ == "__main__":
    main()
