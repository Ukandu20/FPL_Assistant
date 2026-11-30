"""Paired, deadline-frozen three-GW ablation. See docs/ARCHETYPE_BACKTEST.md."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd


POSITIONS = {"GKP", "DEF", "MID", "FWD"}
METADATA = {
    "row_id", "player_id", "season", "gw_start", "gw_end", "deadline",
    "window_end_at", "outcome_available_at", "features_available_at",
    "eligibility_available_at", "eligible", "position", "actual_points_3gw",
}


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _timestamp(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("Timestamps must be non-null and timezone-aware")
    return stamp.tz_convert("UTC")


def validate_table(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    groups = config["features"]
    if set(groups) != {"fpl", "fbref", "elo"} or any(not v for v in groups.values()):
        raise ValueError("Declare nonempty fpl, fbref and elo feature lists")
    features = sum(groups.values(), [])
    if len(set(features)) != len(features) or set(features) & METADATA:
        raise ValueError("Features must be unique and cannot contain labels or metadata")
    missing = (METADATA | set(features)) - set(frame)
    if missing:
        raise ValueError(f"Historical table missing columns: {sorted(missing)}")
    data = frame.copy()
    if data[list(METADATA)].isna().any().any():
        raise ValueError("Metadata and completed three-GW outcomes cannot be missing")
    for column in ("row_id", "player_id", "season"):
        data[column] = data[column].astype(str)
    if data.row_id.duplicated().any():
        raise ValueError("row_id must be unique")
    for column in ("deadline", "window_end_at", "outcome_available_at",
                   "features_available_at", "eligibility_available_at"):
        data[column] = pd.to_datetime(data[column].map(_timestamp), utc=True)
    for column in ("gw_start", "gw_end"):
        data[column] = pd.to_numeric(data[column], errors="raise")
        if not data[column].between(1, 38).all() or (data[column] % 1).any():
            raise ValueError("Gameweeks must be integers between 1 and 38")
    if not data.gw_end.eq(data.gw_start + 2).all():
        raise ValueError("Every row must describe exactly three consecutive GWs")
    data["position"] = data.position.replace({"GK": "GKP"})
    if not set(data.position) <= POSITIONS:
        raise ValueError("Unknown position")
    if not data.eligible.isin([True, False, 0, 1]).all():
        raise ValueError("eligible must be a deadline-known boolean (or 0/1)")
    data["eligible"] = data.eligible.astype(bool)
    if (data.features_available_at > data.deadline).any() or (
        data.eligibility_available_at > data.deadline
    ).any():
        raise ValueError("Post-deadline features or eligibility are forbidden")
    if (data.window_end_at <= data.deadline).any() or (
        data.outcome_available_at < data.window_end_at
    ).any():
        raise ValueError("Outcomes must cover the fully completed three-GW window")
    if data.duplicated(["season", "gw_start", "player_id"]).any():
        raise ValueError("Expected one frozen three-GW row per player and start GW")
    for _, group in data.groupby(["season", "gw_start"]):
        if group[["deadline", "window_end_at"]].nunique().ne(1).any():
            raise ValueError("Players in a window must share deadline and window end")
    for column in [*features, "actual_points_3gw"]:
        data[column] = pd.to_numeric(data[column], errors="raise")
        if np.isinf(data[column].to_numpy(float)).any():
            raise ValueError(f"Infinite values in {column}")
    return data.sort_values("row_id").reset_index(drop=True)


def build_splits(data: pd.DataFrame, windows: list[dict]) -> list[dict]:
    if len(windows) != 3:
        raise ValueError("Exactly three holdouts are required")
    splits = []
    used_gws = set()
    previous_end = None
    for window in windows:
        season, start = str(window["season"]), int(window["gw_start"])
        keys = {(season, gw) for gw in range(start, start + 3)}
        if used_gws & keys:
            raise ValueError("Holdout gameweeks overlap")
        used_gws |= keys
        test = data.loc[data.season.eq(season) & data.gw_start.eq(start) & data.eligible]
        if test.empty or set(test.position) != POSITIONS:
            raise ValueError("Each holdout must cover eligible players in all four positions")
        deadline, end = test.deadline.iloc[0], test.window_end_at.iloc[0]
        if previous_end is not None and deadline < previous_end:
            raise ValueError("Holdouts must be chronological and non-overlapping in time")
        previous_end = end
        train = data.loc[data.eligible & data.deadline.lt(deadline)
                         & data.outcome_available_at.lt(deadline)]
        if set(train.position) != POSITIONS:
            raise ValueError("Training must cover all four positions before each deadline")
        splits.append({
            "window": f"{season}:GW{start:02d}-{start + 2:02d}",
            "deadline": deadline.isoformat(), "window_end_at": end.isoformat(),
            "train_row_ids": train.row_id.tolist(), "test_row_ids": test.row_id.tolist(),
        })
    return splits


def error_table(predictions: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows = []
    groups = [("overall", "all", predictions)]
    groups += [("position", name, group) for name, group in predictions.groupby("position")]
    groups += [("window", name, group) for name, group in predictions.groupby("window")]
    for scope, group_name, group in groups:
        on = float(group.ae_archetypes_on.mean())
        off = float(group.ae_archetypes_off.mean())
        # A perfect baseline cannot improve; any nonzero loss is a regression.
        improvement = (on - off) / on if on > 0 else (0.0 if off == 0 else None)
        rows.append({"scope": scope, "group": group_name, "n": len(group),
                     "mae_archetypes_on": on, "mae_archetypes_off": off,
                     "relative_improvement": improvement})
    table = pd.DataFrame(rows)
    overall = rows[0]
    wins = sum(r["mae_archetypes_off"] < r["mae_archetypes_on"]
               for r in rows if r["scope"] == "window")
    position_ok = all(r["mae_archetypes_off"] <= r["mae_archetypes_on"] * 1.02 + 1e-12
                      for r in rows if r["scope"] == "position")
    overall_ok = overall["mae_archetypes_off"] <= overall["mae_archetypes_on"] * .98 + 1e-12
    overall_ok = overall_ok and overall["mae_archetypes_on"] > 0
    passed = bool(overall_ok and wins >= 2 and position_ok)
    return table, {
        "keep_archetypes_disabled_for_further_testing": passed,
        "selected_variant": "archetypes_off" if passed else "archetypes_on",
        "overall_improves_at_least_2_percent": bool(overall_ok),
        "windows_improved": wins, "no_position_worsens_more_than_2_percent": bool(position_ok),
        "production_configuration_changed": False,
    }


def _factory(spec: str):
    module, name = spec.split(":")
    return getattr(importlib.import_module(module), name)


def run(table_path: Path, config_path: Path, splits_path: Path, output: Path) -> dict:
    from sklearn.impute import SimpleImputer

    config = json.loads(config_path.read_text(encoding="utf-8"))
    source = table_path.read_bytes()
    raw = pd.read_parquet(table_path) if table_path.suffix == ".parquet" else pd.read_csv(
        table_path, dtype={"row_id": str, "player_id": str, "season": str})
    data = validate_table(raw, config)
    splits = build_splits(data, config["windows"])
    model_factory = _factory(config["model_factory"])
    archetype_factory = _factory(config["archetype_factory"])
    factory_hashes = {}
    for name, factory in (("model", model_factory), ("archetype", archetype_factory)):
        path = inspect.getsourcefile(factory)
        if path is None:
            raise ValueError("Factories must have inspectable local Python source")
        factory_hashes[name] = _digest(Path(path).read_bytes())
    manifest = {"schema_version": 1, "table_sha256": _digest(source),
                "config_sha256": _digest(config_path.read_bytes()),
                "evaluator_sha256": _digest(Path(__file__).read_bytes()),
                "factory_source_sha256": factory_hashes,
                "runtime": {"python": sys.version, **{
                    package: importlib.metadata.version(package)
                    for package in ("numpy", "pandas", "scikit-learn")}},
                "splits": splits}
    if splits_path.exists():
        if json.loads(splits_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Saved splits or input hashes changed; use a new splits path")
    else:
        splits_path.parent.mkdir(parents=True, exist_ok=True)
        with splits_path.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2)
            stream.write("\n")
    seed = int(config["seed"])
    settings = config["model_settings"]
    if "random_state" in settings:
        raise ValueError("Use seed, not model_settings.random_state")
    features = sum(config["features"].values(), [])
    indexed = data.set_index("row_id", drop=False)
    paired = []
    for split in splits:
        train = indexed.loc[split["train_row_ids"]]
        test = indexed.loc[split["test_row_ids"]]
        # Only feature inputs and position enter the archetype transformer, never labels.
        columns = [*features, "position"]
        random.seed(seed)
        np.random.seed(seed)
        archetypes = archetype_factory(**deepcopy(config.get("archetype_settings", {})))
        archetypes.fit(train[columns].copy())
        extra_train = np.asarray(archetypes.transform(train[columns].copy()), dtype=float)
        extra_test = np.asarray(archetypes.transform(test[columns].copy()), dtype=float)
        if (extra_train.ndim != 2 or extra_test.ndim != 2
                or extra_train.shape[0] != len(train) or extra_test.shape[0] != len(test)
                or extra_train.shape[1] == 0 or extra_train.shape[1] != extra_test.shape[1]):
            raise ValueError("Archetype transformer must preserve rows and return a nonempty matrix")
        if np.isinf(extra_train).any() or np.isinf(extra_test).any():
            raise ValueError("Infinite archetype feature")
        for position in sorted(POSITIONS):
            tr = train.position.eq(position).to_numpy()
            te = test.position.eq(position).to_numpy()
            # Fit base preprocessing once; reuse identical base matrices in both arms.
            imputer = SimpleImputer(strategy="median", keep_empty_features=True)
            base_train = imputer.fit_transform(train.loc[tr, features])
            base_test = imputer.transform(test.loc[te, features])
            extra_imputer = SimpleImputer(strategy="median", keep_empty_features=True)
            a_train = extra_imputer.fit_transform(extra_train[tr])
            a_test = extra_imputer.transform(extra_test[te])
            result = test.loc[te, ["row_id", "player_id", "season", "gw_start", "gw_end",
                                   "deadline", "position", "actual_points_3gw"]].copy()
            result["window"] = split["window"]
            for enabled in (True, False):
                random.seed(seed)
                np.random.seed(seed)
                model = model_factory(random_state=seed, **deepcopy(settings))
                x_train = np.column_stack([base_train, a_train]) if enabled else base_train.copy()
                x_test = np.column_stack([base_test, a_test]) if enabled else base_test.copy()
                model.fit(x_train, train.loc[tr, "actual_points_3gw"].to_numpy(copy=True))
                prediction = np.asarray(model.predict(x_test), dtype=float)
                if prediction.shape != (int(te.sum()),) or not np.isfinite(prediction).all():
                    raise ValueError("Model returned missing, nonfinite or misaligned predictions")
                name = "archetypes_on" if enabled else "archetypes_off"
                result[name] = prediction
                result[f"ae_{name}"] = abs(prediction - result.actual_points_3gw)
            result["prediction_delta_off_minus_on"] = result.archetypes_off - result.archetypes_on
            result["ae_delta_off_minus_on"] = result.ae_archetypes_off - result.ae_archetypes_on
            paired.append(result)
    predictions = pd.concat(paired, ignore_index=True).sort_values(["window", "row_id"])
    errors, decision = error_table(predictions)
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output / "paired_predictions.csv", index=False)
    errors.to_csv(output / "errors.csv", index=False)
    report = {**manifest, "config": config, "decision": decision}
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                      encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run(args.table, args.config, args.splits, args.output)
    print(json.dumps(report["decision"], indent=2))


if __name__ == "__main__":
    main()
