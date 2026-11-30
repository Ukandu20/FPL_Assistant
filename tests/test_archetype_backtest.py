from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from fpl_assistant.testing.archetype_backtest import build_splits, error_table, run, validate_table


class TrainingOnlyArchetypes:
    fits = []

    def fit(self, frame):
        assert set(frame) == {"fpl_form", "fbref_xg", "elo", "position"}
        self.fits.append(frame.fpl_form.max())
        self.mean = frame.fbref_xg.mean()
        return self

    def transform(self, frame):
        return (frame[["fbref_xg"]] - self.mean).to_numpy()


class ConstantModel:
    fits = []

    def __init__(self, random_state, **settings):
        self.seed = random_state

    def fit(self, x, y):
        self.fits.append((self.seed, x.copy(), y.copy()))
        self.mean = y.mean()
        return self

    def predict(self, x):
        return np.full(len(x), self.mean)


def inputs():
    rows = []
    origin = pd.Timestamp("2025-01-01T00:00:00Z")
    for start in range(1, 16, 3):
        deadline = origin + pd.Timedelta(days=start * 7)
        for player, position in enumerate(["GKP", "DEF", "MID", "FWD"]):
            rows.append({
                "row_id": f"{start}-{player}", "player_id": f"00{player}",
                "season": "2024-2025", "gw_start": start, "gw_end": start + 2,
                "deadline": deadline.isoformat(),
                "window_end_at": (deadline + pd.Timedelta(days=20)).isoformat(),
                "outcome_available_at": (deadline + pd.Timedelta(days=20)).isoformat(),
                "features_available_at": deadline.isoformat(),
                "eligibility_available_at": deadline.isoformat(), "eligible": True,
                "position": position, "actual_points_3gw": 0 if player == 0 else 6,
                "fpl_form": start, "fbref_xg": player, "elo": 1500,
            })
    config = {
        "features": {"fpl": ["fpl_form"], "fbref": ["fbref_xg"], "elo": ["elo"]},
        "windows": [{"season": "2024-2025", "gw_start": start} for start in (7, 10, 13)],
        "seed": 42, "model_settings": {},
        "model_factory": f"{__name__}:ConstantModel",
        "archetype_factory": f"{__name__}:TrainingOnlyArchetypes",
    }
    return pd.DataFrame(rows), config


def test_paired_run_reuses_splits_and_keeps_zero_players(tmp_path):
    frame, config = inputs()
    frame.to_csv(tmp_path / "history.csv", index=False)
    (tmp_path / "config.json").write_text(json.dumps(config))
    ConstantModel.fits.clear()
    TrainingOnlyArchetypes.fits.clear()
    paths = [tmp_path / name for name in ("history.csv", "config.json", "splits.json", "out")]
    report = run(*paths)
    assert TrainingOnlyArchetypes.fits == [4, 7, 10]
    assert len(ConstantModel.fits) == 24
    for on, off in zip(ConstantModel.fits[::2], ConstantModel.fits[1::2]):
        assert on[0] == off[0] == 42
        np.testing.assert_array_equal(on[1][:, :-1], off[1])
        np.testing.assert_array_equal(on[2], off[2])
    predictions = pd.read_csv(paths[-1] / "paired_predictions.csv", dtype={"player_id": str})
    assert len(predictions) == 12
    assert len(predictions.loc[predictions.actual_points_3gw.eq(0)]) == 3
    assert predictions.player_id.str.startswith("00").all()
    assert len(pd.read_csv(paths[-1] / "errors.csv")) == 8
    assert report["decision"]["selected_variant"] == "archetypes_on"
    previous = (paths[-1] / "paired_predictions.csv").read_bytes()
    assert run(*paths) == report
    assert (paths[-1] / "paired_predictions.csv").read_bytes() == previous
    frame.loc[0, "elo"] = 1600
    frame.to_csv(paths[0], index=False)
    with pytest.raises(ValueError, match="hashes changed"):
        run(*paths)


@pytest.mark.parametrize("column,value,match", [
    ("features_available_at", "2030-01-01T00:00:00Z", "Post-deadline"),
    ("eligibility_available_at", "2030-01-01T00:00:00Z", "Post-deadline"),
    ("outcome_available_at", "2020-01-01T00:00:00Z", "fully completed"),
    ("deadline", "2025-01-01", "timezone-aware"),
    ("actual_points_3gw", np.nan, "cannot be missing"),
    ("gw_end", 8, "exactly three"),
])
def test_unsafe_input_fails(column, value, match):
    frame, config = inputs()
    frame.loc[0, column] = value
    with pytest.raises(ValueError, match=match):
        validate_table(frame, config)


def test_fully_observed_strict_cutoff_and_overlap():
    frame, config = inputs()
    cutoff = frame.loc[frame.gw_start.eq(7), "deadline"].iloc[0]
    frame.loc[frame.gw_start.eq(4), "outcome_available_at"] = cutoff
    data = validate_table(frame, config)
    splits = build_splits(data, config["windows"])
    assert all(row.startswith("1-") for row in splits[0]["train_row_ids"])
    with pytest.raises(ValueError, match="overlap"):
        build_splits(data, [config["windows"][0]] * 3)


def metrics(on, off):
    return pd.DataFrame({"position": ["GKP", "DEF", "MID", "FWD"] * 3,
                         "window": np.repeat(["a", "b", "c"], 4),
                         "ae_archetypes_on": on, "ae_archetypes_off": off})


def test_decision_boundaries_and_guards():
    _, decision = error_table(metrics([100.] * 12, [98.] * 12))
    assert decision["keep_archetypes_disabled_for_further_testing"]
    _, decision = error_table(metrics([100.] * 12, [98.01] * 12))
    assert not decision["keep_archetypes_disabled_for_further_testing"]
    _, decision = error_table(metrics([100.] * 12, [102., 94., 94., 94.] * 3))
    assert decision["keep_archetypes_disabled_for_further_testing"]
    _, decision = error_table(metrics([100.] * 12, [102.01, 94., 94., 94.] * 3))
    assert not decision["keep_archetypes_disabled_for_further_testing"]
    _, decision = error_table(metrics([100.] * 12, [0.] * 4 + [100.] * 8))
    assert decision["windows_improved"] == 1
    assert not decision["keep_archetypes_disabled_for_further_testing"]
    _, decision = error_table(metrics([0.] * 12, [0.] * 12))
    assert not decision["keep_archetypes_disabled_for_further_testing"]

