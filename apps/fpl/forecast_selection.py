"""Select a target gameweek independently of the forecast publication."""
import pandas as pd
import streamlit as st


def select_gameweek(data: pd.DataFrame, *, key: str | None = None) -> tuple[pd.DataFrame, int | None]:
    weeks = pd.to_numeric(data.get("gw_orig", pd.Series(dtype="float64")), errors="coerce")
    options = sorted(weeks.dropna().astype(int).unique().tolist())
    if not options:
        return data.iloc[:0].copy(), None
    gw = st.selectbox("Gameweek", options, format_func=lambda value: f"GW{value:02d}", key=key)
    return data.loc[weeks.eq(gw)].copy(), gw
