from __future__ import annotations

import numpy as np
import pandas as pd

KEY = ["match_id", "player_id"]


def corner_exposures(players: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Use ordered event positions for substitution boundaries, including same-second events.

    Unknown substitute entry, absent match events, or incomplete coverage yields missing
    evidence. End events establish the match end; intervals are [entry, exit).
    """
    if players.duplicated(KEY).any():
        raise ValueError("Duplicate corner player-fixtures")
    required = {"match_id", "player_id", "team_id", "type", "minute", "second",
                "event_id", "qualifiers", "coverage_status"}
    if required - set(events):
        raise ValueError(f"Event schema missing {sorted(required - set(events))}")
    events = events.copy()
    identity = ["match_id", "event_id"]
    if events[identity].isna().any().any():
        raise ValueError("Missing event identity")
    duplicate = events.duplicated(identity, keep=False)
    if duplicate.any():
        for _, group in events.loc[duplicate].groupby(identity):
            if len(group.drop_duplicates()) > 1:
                raise ValueError("Conflicting duplicate events")
    events = events.drop_duplicates(identity)
    events["_minute"] = pd.to_numeric(events.get("expanded_minute", events["minute"]), errors="coerce")
    events["_second"] = pd.to_numeric(events["second"], errors="coerce").fillna(0)
    # Preserve provider file order as the final same-timestamp tiebreaker.
    events = events.sort_values(["match_id", "_minute", "_second"], kind="stable")
    groups = {}
    for key, ev in events.groupby("match_id", sort=False):
        ev = ev.reset_index(drop=True)
        valid = ev.coverage_status.eq("complete").all() and ev._minute.notna().all() and ev.type.eq("End").any() and ev.type.eq("Start").any()
        if not valid:
            continue
        corner = ev.type.eq("Pass") & ev.qualifiers.astype(str).str.contains("CornerTaken", regex=False)
        red = ev.type.eq("Card") & ev.get("card_type", pd.Series("", index=ev.index)).isin(["Red", "SecondYellow"])
        entry, exit_, own_corners = {}, {}, {}
        for field, mask in [(entry, ev.type.eq("SubstitutionOn")), (exit_, ev.type.eq("SubstitutionOff") | red), (own_corners, corner)]:
            positions = ev.loc[mask, ["player_id"]]
            for player, g in positions.groupby("player_id", sort=False):
                field[player] = g.index.to_numpy()
        cumulative = {}
        for team in ev.team_id.dropna().unique():
            cumulative[team] = np.r_[0, np.cumsum((corner & ev.team_id.eq(team)).to_numpy(dtype=int))]
        groups[key] = (len(ev), entry, exit_, own_corners, cumulative)
    output = []
    for row in players.itertuples(index=False):
        metadata = groups.get(row.match_id)
        result = dict(match_id=row.match_id, player_id=row.player_id,
                      player_corners=np.nan, on_pitch_team_corners=np.nan,
                      corner_share=np.nan, corner_coverage="unavailable")
        if metadata is None:
            output.append(result)
            continue
        length, entry, exit_, own_corners, cumulative = metadata
        entries = entry.get(row.player_id, [])
        exits = exit_.get(row.player_id, [])
        starter = row.is_starter == 1
        if len(entries) > 1 or len(exits) > 1 or (not starter and len(entries) != 1):
            output.append(result)
            continue
        start = 0 if starter else int(entries[0]) + 1
        end = int(exits[0]) if len(exits) else length
        if end <= start:
            raise ValueError("Invalid substitution ordering")
        indices = own_corners.get(row.player_id, np.array([], dtype=int))
        numerator = int(((indices >= start) & (indices < end)).sum())
        team_counts = cumulative.get(row.team_id)
        if team_counts is None:
            output.append(result)
            continue
        denominator = int(team_counts[end] - team_counts[start])
        result.update(player_corners=numerator, on_pitch_team_corners=denominator,
                      corner_share=numerator / denominator if denominator else np.nan,
                      corner_coverage="complete")
        output.append(result)
    return pd.DataFrame(output)
