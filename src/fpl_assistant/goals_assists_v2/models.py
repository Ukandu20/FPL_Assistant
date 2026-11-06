from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from .features import ASSIST_FEATURES, GOAL_FEATURES


@dataclass
class RateHead:
    features: list[str]
    pipeline: Pipeline | None
    constant: float

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(rows[self.features]) if self.pipeline else np.full(len(rows), self.constant)


def fit_head(rows: pd.DataFrame, label: str, features: list[str], alpha: float) -> RateHead:
    mask = rows.minutes.gt(0) & rows[label].notna() & rows.pos.ne("GK")
    train = rows.loc[mask]
    if train.empty:
        raise ValueError(f"No positive-exposure labelled outfield training rows: {label}")
    counts = train[label].to_numpy(dtype=float)
    if (~np.isfinite(counts) | (counts < 0) | (counts % 1 != 0)).any():
        raise ValueError(f"Invalid target counts: {label}")
    exposure = train.minutes.to_numpy(dtype=float) / 90
    if (~np.isfinite(exposure) | (exposure <= 0) | (exposure > 1)).any():
        raise ValueError("Training minute exposure must be finite and in (0,90]")
    constant = float(counts.sum() / exposure.sum())
    if not counts.any():
        return RateHead(features, None, 0.0)
    numeric = [c for c in features if c != "pos"]
    preprocessing = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)), ("scale", StandardScaler())]), numeric),
        ("position", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["pos"]),
    ])
    pipeline = Pipeline([("features", preprocessing), ("rate", PoissonRegressor(alpha=alpha, max_iter=1000))])
    # Poisson rate likelihood weighted by exposure equals count likelihood with
    # a log-exposure offset, up to parameter-independent terms.
    with threadpool_limits(limits=1):
        pipeline.fit(train[features], counts / exposure, rate__sample_weight=exposure)
    return RateHead(features, pipeline, constant)


@dataclass
class ModelBundle:
    assists: RateHead
    goals: RateHead
    gk_assist_rate: float
    gk_goal_rate: float
    historical_assist_prior: float
    assist_scale: float = 1.0
    goal_scale: float = 1.0
    training_end: str = ""
    calibration_end: str = ""
    selected_assist_family: str = "pooled"

    def rates(self, rows: pd.DataFrame, baseline: bool = False) -> tuple[np.ndarray, np.ndarray]:
        assists = self.assists.predict(rows) * self.assist_scale
        goals = self.goals.predict(rows) * self.goal_scale
        if baseline or self.selected_assist_family == "historical":
            # Exposure-aware historical count baseline shrunk toward train-only prior.
            m = rows.provider_assists_minutes_long.to_numpy(dtype=float) / 90
            rate = rows.provider_assists_p90_long.fillna(self.historical_assist_prior).to_numpy()
            assists = (rate * m + self.historical_assist_prior * 10) / (m + 10)
        gk = rows.pos.eq("GK").to_numpy()
        assists[gk], goals[gk] = self.gk_assist_rate, self.gk_goal_rate
        penalties = rows.primary_penalty_taker * rows.team_penalty_rate * rows.penalty_conversion
        return np.maximum(goals + penalties.to_numpy(), 0), np.maximum(assists, 0)


def train(rows: pd.DataFrame, config: dict) -> ModelBundle:
    assists = fit_head(rows, "provider_assists", ASSIST_FEATURES, config["poisson_alpha"])
    goals = fit_head(rows, "np_goals", GOAL_FEATURES, config["poisson_alpha"])
    gk = rows.loc[rows.pos.eq("GK") & rows.minutes.gt(0)]
    def gk_rate(label, prior):
        observed = gk.loc[gk[label].notna()]
        return float((observed[label].sum() + prior * 100) / (observed.minutes.sum() / 90 + 100))
    # Small positive priors preserve possible GK outcomes without inventing labels.
    return ModelBundle(assists, goals, gk_rate("provider_assists", .001), gk_rate("goals", .0005), assists.constant)
