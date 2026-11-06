from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_poisson_deviance

from .inference import forecast


def metrics(predictions: pd.DataFrame, prevalence: dict[str, float] | None = None) -> dict:
    report = {"eligible_rows": len(predictions), "outcomes": {}}
    for label, mean, probability in [("goals", "expected_goals", "p_goal_ge1"), ("provider_assists", "expected_provider_assists", "p_provider_assist_ge1")]:
        observed = predictions[label].notna()
        d = predictions.loc[observed]
        if d.empty:
            report["outcomes"][label] = {"observed_rows": 0, "missing_labels": len(predictions)}
            continue
        y = d[label].to_numpy(dtype=float)
        mu = d[mean].to_numpy(dtype=float)
        p = d[probability].to_numpy(dtype=float)
        binary = (y > 0).astype(float)
        clipped = np.clip(p, 1e-12, 1 - 1e-12)
        prevalence_value = (prevalence or {}).get(label)
        reliability = []
        for lo in np.arange(0, 1, .1):
            bin_mask = (p >= lo) & (p < lo + .1 if lo < .9 else p <= 1)
            if bin_mask.any():
                reliability.append({"lower": float(lo), "rows": int(bin_mask.sum()), "predicted": float(p[bin_mask].mean()), "observed": float(binary[bin_mask].mean())})
        values = {
            "observed_rows": len(d), "missing_labels": int((~observed).sum()),
            "count_deviance": float(mean_poisson_deviance(y, np.maximum(mu, 1e-12))),
            "count_bias": float((mu - y).mean()), "count_mae": float(np.abs(mu - y).mean()),
            "brier": float(np.square(p - binary).mean()),
            "log_loss": float(-(binary * np.log(clipped) + (1 - binary) * np.log1p(-clipped)).mean()),
            "observed_prevalence": float(binary.mean()), "reliability": reliability,
        }
        if prevalence_value is not None:
            q = np.clip(prevalence_value, 1e-12, 1 - 1e-12)
            values["train_prevalence_baseline"] = float(prevalence_value)
            values["prevalence_brier"] = float(np.square(binary - q).mean())
            values["prevalence_log_loss"] = float(-(binary * np.log(q) + (1 - binary) * np.log1p(-q)).mean())
        report["outcomes"][label] = values
    valid = predictions.official_fpl_assists.notna() & predictions.provider_assists.notna()
    report["official_fpl_assist_comparison"] = {
        "paired_rows": int(valid.sum()),
        "label_disagreements": int(predictions.loc[valid, "official_fpl_assists"].ne(predictions.loc[valid, "provider_assists"]).sum()),
        "provider_minus_fpl_count_mean": float((predictions.loc[valid, "provider_assists"] - predictions.loc[valid, "official_fpl_assists"]).mean()) if valid.any() else None,
        "proxy_points_mae": float((3 * predictions.loc[valid, "expected_provider_assists"] - 3 * predictions.loc[valid, "official_fpl_assists"]).abs().mean()) if valid.any() else None,
    }
    return report


def report_groups(predictions: pd.DataFrame, prevalence: dict) -> dict:
    output = {"overall": metrics(predictions, prevalence), "groups": {}}
    for col in ("pos", "season", "history_depth", "minutes_state", "assist_label_source"):
        output["groups"][col] = {str(key): metrics(group, prevalence) for key, group in predictions.groupby(col, dropna=False)}
    return output


def calibrate(models, calibration: pd.DataFrame, minutes: pd.DataFrame, oracle: bool) -> None:
    """Fit a count-rate multiplier on a disjoint calibration block.

    Shared calibrated intensities drive both counts and probabilities, preserving
    the process contract instead of independently remapping marginal probabilities.
    """
    pred = forecast(calibration, models, minutes, oracle=oracle)
    for label, field, scale in [("provider_assists", "expected_provider_assists", "assist_scale"), ("np_goals", "expected_goals", "goal_scale")]:
        valid = pred[label].notna() & pred.pos.ne("GK")
        expected = pred.loc[valid, field].sum()
        if label == "np_goals":
            exposure = pred.loc[valid, "attack_expected_minutes"] / 90
            expected -= (pred.loc[valid, "primary_penalty_taker"] * pred.loc[valid, "team_penalty_rate"] * pred.loc[valid, "penalty_conversion"] * exposure).sum()
        # Shrink toward unchanged rate, reducing instability in sparse calibration.
        setattr(models, scale, float(np.clip((pred.loc[valid, label].sum() + 10) / (max(expected, 0) + 10), .25, 4)))


def paired_uncertainty(candidate: pd.DataFrame, baseline: pd.DataFrame, config: dict) -> dict:
    valid = candidate.provider_assists.notna()
    candidate, baseline = candidate.loc[valid], baseline.loc[valid]
    if candidate.empty:
        return {"status": "no_labels"}
    y = (candidate.provider_assists.to_numpy() > 0).astype(float)
    difference = np.square(candidate.p_provider_assist_ge1.to_numpy() - y) - np.square(baseline.p_provider_assist_ge1.to_numpy() - y)
    blocks = pd.DataFrame({"season": candidate.season.to_numpy(), "gw": candidate.gw_orig.to_numpy(), "difference": difference})
    groups = [g.difference.to_numpy() for _, g in blocks.groupby(["season", "gw"])]
    rng = np.random.default_rng(config["random_seed"])
    draws = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(config["bootstrap_iterations"])]
    return {"metric": "provider_assist_brier_candidate_minus_baseline", "mean": float(difference.mean()), "gw_block_95pct_interval": np.quantile(draws, [.025, .975]).tolist(), "blocks": len(groups)}
