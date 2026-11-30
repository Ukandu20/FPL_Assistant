"""Export maintained JSON registries into flat, UTF-8 CSV tables for BI tools."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


def normalize_season(value: str) -> str:
    match = re.fullmatch(r"(\d{4})-(\d{2}|\d{4})", value)
    if match and len(match[2]) == 2:
        start = int(match[1])
        end = start // 100 * 100 + int(match[2])
        if end < start:
            end += 100
        return f"{start}-{end}"
    return value


def export_registries(source: Path, output: Path) -> dict[str, int]:
    output.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    def write(name: str, rows: list[dict], leading: list[str]) -> None:
        columns = leading + sorted({k for row in rows for k in row} - set(leading))
        for row in rows:
            if any(isinstance(value, (dict, list)) for value in row.values()):
                raise ValueError(f"Nested value remains in {name}")
        with (output / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        counts[name] = len(rows)

    def load(name: str) -> dict:
        return json.loads((source / f"{name}.json").read_text(encoding="utf-8-sig"))

    for name, id_column in [
        ("master_players", "player_id"),
        ("master_teams", "team_id"),
        ("master_fpl", "player_id"),
    ]:
        entities, seasons, memberships, prices = [], [], [], []
        for entity_id, entity in load(name).items():
            flat = {k: v for k, v in entity.items() if k not in {"career", "prices"}}
            if id_column in flat and flat[id_column] != entity_id:
                raise ValueError(f"Conflicting {id_column}: {entity_id}")
            entities.append({id_column: entity_id, **flat})
            for season_source, career in entity.get("career", {}).items():
                key = {
                    id_column: entity_id,
                    "season": normalize_season(season_source),
                    "season_source": season_source,
                }
                seasons.append({
                    **key,
                    **{k: v for k, v in career.items() if k not in {"players", "teams"}},
                })
                if name == "master_teams":
                    for index, player in enumerate(career.get("players", []), 1):
                        memberships.append({
                            **key, "membership_index": index,
                            "player_id": player["id"], "player_name": player.get("name"),
                            "league": career.get("league"),
                            "team_name": entity.get("name"),
                            **{k: v for k, v in player.items() if k not in {"id", "name"}},
                        })
                else:
                    for index, team in enumerate(career.get("teams", []), 1):
                        memberships.append({**key, "membership_index": index, **team})
            for season_source, gameweeks in entity.get("prices", {}).items():
                for gameweek, price in gameweeks.items():
                    prices.append({
                        id_column: entity_id, "season": normalize_season(season_source),
                        "season_source": season_source, "gameweek": int(gameweek),
                        "price_m": price,
                    })
        write(name, entities, [id_column, "name"])
        write(f"{name}_seasons", seasons, [id_column, "season", "season_source"])
        suffix = "rosters" if name == "master_teams" else "season_teams"
        write(f"{name}_{suffix}", memberships,
              [id_column, "season", "season_source", "membership_index"])
        if name == "master_fpl":
            write(f"{name}_prices", prices,
                  [id_column, "season", "season_source", "gameweek", "price_m"])

    for name, id_column in [
        ("_id_lookup_players", "player_id"),
        ("_id_lookup_teams", "team_id"),
        ("overrides", "canonical_id"),
    ]:
        write(name, [{"alias": alias, id_column: identifier}
                     for alias, identifier in load(name).items()], ["alias", id_column])

    (output / "README.md").write_text(
        "# Registry CSV exports\n\n"
        "Regenerate from the project root with:\n\n"
        "```powershell\npython -m fpl_assistant.tools.export_registries\n```\n\n"
        "These are snapshots of the JSON registries, not automatically refreshed files.\n"
        "Files use UTF-8 with BOM and a header row. Import all ID columns as Text.\n\n"
        "- `master_players.csv`, `master_teams.csv`, `master_fpl.csv`: one row per source ID.\n"
        "- `*_seasons.csv`: one row per source career entry.\n"
        "- `*_season_teams.csv`: explicit nested team memberships/transfers only; "
        "the main season team is also in `*_seasons.csv`.\n"
        "- `master_teams_rosters.csv`: one row per listed player in each team-season roster.\n"
        "- `master_fpl_prices.csv`: one row per player, source season and gameweek; "
        "prices are already in millions (do not divide by 10).\n"
        "- `_id_lookup_*.csv`: name/code aliases mapped to IDs.\n"
        "- `overrides.csv`: source override aliases and assigned IDs, preserved verbatim.\n"
        "- Provider bridges are already CSVs in the parent `bridges/` directory.\n\n"
        "`season` uses YYYY-YYYY; `season_source` preserves the original key. "
        "Different source keys can normalize to the same season: no records are merged "
        "or deduplicated. `membership_index` preserves source list order.\n\n"
        "Source records are preserved without identity repair. "
        "Filter blank IDs before building relationships. Team names can be abbreviations. "
        "Season team fields do not necessarily describe every match after transfers; "
        "use the match table team_id for match-level analysis.\n",
        encoding="utf-8",
    )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/processed/registry"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    for name, count in export_registries(args.source, args.output or args.source / "csv").items():
        print(f"{name}.csv: {count:,} rows")


if __name__ == "__main__":
    main()
