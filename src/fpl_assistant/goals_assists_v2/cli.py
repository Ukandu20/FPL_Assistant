from __future__ import annotations

import argparse
import hashlib
import json
from tempfile import TemporaryDirectory
from uuid import uuid4
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import MODEL_VERSION
from .data import KEY, load_config, prepare, unique
from .evaluation import calibrate, metrics, paired_uncertainty, report_groups
from .features import ASSIST_FEATURES, GOAL_FEATURES, build_features
from .inference import aggregate_horizon, forecast, validate_horizon_minutes
from .models import train


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")


def publish_forecast(output: Path, frames: list[tuple[str, pd.DataFrame]], metadata: dict) -> None:
    """Stage a complete revision and promote its integrity marker last."""
    output.mkdir(parents=True, exist_ok=True)
    run_id = uuid4().hex
    hashes = {}
    with TemporaryDirectory(prefix=".forecast-", dir=output) as temporary:
        staging = Path(temporary)
        for name, frame in frames:
            path = staging / f"{name}.csv"
            frame.assign(forecast_run_id=run_id).to_csv(path, index=False)
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        write_json(staging / "forecast_meta.json", {
            **metadata, "forecast_run_id": run_id, "artifacts": hashes,
        })
        for name in hashes:
            (staging / name).replace(output / name)
        (staging / "forecast_meta.json").replace(output / "forecast_meta.json")


def read_rows(path: str) -> pd.DataFrame:
    rows = pd.read_csv(path, low_memory=False)
    unique(rows)
    for col in ("date_sched", "date_played", "available_at", "prediction_cutoff"):
        if col in rows:
            rows[col] = pd.to_datetime(rows[col], utc=True, format="mixed")
    return rows


def eligibility_safe(rows: pd.DataFrame, cutoff: pd.Timestamp) -> pd.Series:
    if not {"eligibility_timestamp_safe", "information_timestamp", "eligible_for_fixture"}.issubset(rows):
        raise ValueError("Missing as-of eligibility evidence")
    truth = lambda col: rows[col].astype(str).str.lower().isin(["true", "1"])
    return truth("eligibility_timestamp_safe") & truth("eligible_for_fixture") & pd.to_datetime(rows.information_timestamp, utc=True, errors="coerce").le(cutoff)


def run_experiment(rows: pd.DataFrame, config: dict, args) -> tuple[object, dict]:
    cal_start, eval_start, end = [pd.to_datetime(x, utc=True) for x in (args.calibration_start, args.evaluation_start, args.cutoff)]
    if not cal_start < eval_start < end:
        raise ValueError("Require calibration_start < evaluation_start < cutoff")
    eligible = rows.eligible_for_fixture.astype(str).str.lower().isin(["true", "1"]) if "eligible_for_fixture" in rows else pd.Series(True, index=rows.index)
    observed = rows.loc[rows.available_at.lt(end) & eligible].copy()
    fit = observed.loc[observed.available_at.lt(cal_start)].copy()
    calibration = observed.loc[observed.date_sched.ge(cal_start) & observed.available_at.lt(eval_start)].copy()
    evaluation = observed.loc[observed.date_sched.ge(eval_start)].copy()
    if any(x.empty for x in (fit, calibration, evaluation)):
        raise ValueError("Empty chronological fit/calibration/evaluation block")
    # Ensure intended training seasons have verified match xA coverage.
    coverage = fit.loc[fit.minutes.gt(0)].groupby("season").xa.apply(lambda x: x.notna().mean())
    if (coverage < .95).any():
        raise ValueError(f"Understat xA coverage below 95% for intended fitting seasons: {coverage.to_dict()}")
    for frame in (fit, calibration, evaluation):
        # One pre-match cutoff per GW for the immediate-horizon experiment.
        frame["prediction_cutoff"] = frame.groupby(["season", "gw_orig"]).date_sched.transform("min")
    minute_rows = read_rows(args.minutes) if args.minutes else pd.DataFrame()
    if not args.oracle_minutes:
        if minute_rows.empty:
            raise ValueError("End-to-end evaluation requires out-of-sample Minutes V2 artifacts; use --oracle-minutes for explicitly labelled diagnostics")
        for frame in (calibration, evaluation):
            # Artifact cutoffs, rather than fixture kickoffs, govern all historical features.
            cuts = minute_rows[[*KEY, "prediction_cutoff"]]
            matched = frame[KEY].merge(cuts, on=KEY, how="left", validate="one_to_one")
            frame["prediction_cutoff"] = pd.to_datetime(matched.prediction_cutoff, utc=True).to_numpy()
            if frame.prediction_cutoff.isna().any():
                raise ValueError("Minutes predictions missing eligible rows")
            if not eligibility_safe(frame, end).all():
                raise ValueError("Historical eligible pool lacks timestamp-safe evidence")
            if not pd.to_datetime(frame.information_timestamp, utc=True).le(pd.to_datetime(frame.prediction_cutoff, utc=True)).all():
                raise ValueError("Eligibility information postdates historical prediction cutoff")
        if pd.to_datetime(calibration.prediction_cutoff, utc=True).min() < cal_start:
            raise ValueError("Calibration cutoff overlaps rate training")
        if pd.to_datetime(evaluation.prediction_cutoff, utc=True).min() < eval_start:
            raise ValueError("Evaluation cutoff overlaps calibration")
    fit_f = build_features(rows, fit, config)
    cal_f = build_features(rows, calibration, config)
    eval_f = build_features(rows, evaluation, config)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    feature_audit = {}
    for name, frame in [("training", fit_f), ("calibration", cal_f), ("evaluation", eval_f)]:
        latest = pd.to_datetime(frame.history_latest_available_at, utc=True, format="mixed")
        safe = latest.isna() | latest.lt(pd.to_datetime(frame.prediction_cutoff, utc=True))
        if not safe.all():
            raise ValueError("Historical feature evidence crosses target cutoff")
        feature_audit[name] = {"rows": len(frame), "past_only_verified": True, "missingness": frame[list(dict.fromkeys(ASSIST_FEATURES + GOAL_FEATURES))].isna().mean().to_dict()}
        frame.to_csv(out / f"{name}_features.csv", index=False)
    write_json(out / "feature_audit.json", feature_audit)
    model = train(fit_f, config)
    model.training_end = cal_start.isoformat()
    calibrate(model, cal_f, minute_rows, args.oracle_minutes)
    model.calibration_end = eval_start.isoformat()
    pred = forecast(eval_f, model, minute_rows, oracle=args.oracle_minutes)
    base = forecast(eval_f, model, minute_rows, oracle=args.oracle_minutes, baseline=True)
    pred["minutes_state"] = np.select([pred.minutes.eq(0), pred.is_starter.eq(1)], ["zero", "start"], default="cameo")
    base["minutes_state"] = pred.minutes_state
    prevalence = {label: float(fit.loc[fit[label].notna(), label].gt(0).mean()) for label in ("goals", "provider_assists")}
    report = {
        "model_version": MODEL_VERSION, "evaluation_mode": "oracle_minutes_diagnostic" if args.oracle_minutes else "forecast_minutes",
        "configuration": config,
        "feature_audit": feature_audit,
        "input_dataset": {"path": args.dataset, "sha256": hashlib.sha256(Path(args.dataset).read_bytes()).hexdigest()},
        "blocks": {"training_rows": len(fit), "calibration_rows": len(calibration), "evaluation_rows": len(evaluation), "calibration_start": cal_start.isoformat(), "evaluation_start": eval_start.isoformat(), "cutoff": end.isoformat()},
        "xa_training_coverage": coverage.to_dict(),
        "candidate": report_groups(pred, prevalence), "historical_assist_baseline": report_groups(base, prevalence),
        "paired_uncertainty": paired_uncertainty(pred, base, config),
        "acceptance_tolerances": config["acceptance"],
        "limitations": ["Retrospective provider snapshot; result availability delay is a proxy.", "Observed zero-minute eligible rows retained; missing provider labels excluded and counted.", "One chronological fold is a first experiment; repeatable improvement and downstream squad decision performance are not yet established.", "Exposure-weighted Poisson rate equals offset-count Poisson likelihood; no independent family superiority is claimed."],
    }
    audit_path = Path(args.dataset).with_name("audit.json")
    if audit_path.exists():
        report["dataset_audit"] = json.loads(audit_path.read_text(encoding="utf-8"))
    candidate = report["candidate"]["overall"]["outcomes"]["provider_assists"]
    baseline = report["historical_assist_baseline"]["overall"]["outcomes"]["provider_assists"]
    margins = config["acceptance"]
    gate = candidate["count_deviance"] <= baseline["count_deviance"] * (1 - margins["minimum_relative_deviance_improvement"]) and candidate["brier"] <= baseline["brier"] + margins["maximum_brier_deterioration"]
    report["first_fold_gate_pass"] = bool(gate)
    report["production_accepted"] = False
    pred.to_csv(out / "evaluation_predictions.csv", index=False)
    base.to_csv(out / "baseline_predictions.csv", index=False)
    # Understat-only sensitivity refits the assist head on the same folds.
    if fit.assist_fallback.any() or calibration.assist_fallback.any() or evaluation.assist_fallback.any():
        only = fit_f.copy()
        only.loc[only.assist_label_source.ne("understat"), "provider_assists"] = np.nan
        sensitivity = train(only, config)
        cal_only = cal_f.copy()
        cal_only.loc[cal_only.assist_label_source.ne("understat"), "provider_assists"] = np.nan
        calibrate(sensitivity, cal_only, minute_rows, args.oracle_minutes)
        sp = forecast(eval_f, sensitivity, minute_rows, oracle=args.oracle_minutes)
        sp.to_csv(out / "understat_only_predictions.csv", index=False)
        report["understat_only_sensitivity"] = metrics(sp, prevalence)
    # A single diagnostic fold cannot establish a repeatable advantage. Preserve
    # the simpler process for forecasts until a later validated selection exists.
    model.selected_assist_family = "historical"
    report["selected_assist_family"] = "historical"
    report["selection_reason"] = "Pooled candidate has not demonstrated a repeatable accepted improvement; retain the simpler historical assist process."
    joblib.dump(model, out / "model.joblib")
    write_json(out / "model_card.json", report)
    return model, report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Goals/assists V2: audit, chronological experiment, fixture/horizon forecasting")
    parser.add_argument("--config", default="config/goals_assists_v2.json")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--cutoff", required=True)
    p.add_argument("--output", default="data/models/goals_assists/v2.0/dataset")
    p.add_argument("--quarantine-registry-conflicts", action="store_true", help="Exclude every row of duplicate registry keys and publish rejected identities; default is fail")
    p = sub.add_parser("train")
    p.add_argument("--dataset", required=True)
    p.add_argument("--calibration-start", required=True)
    p.add_argument("--evaluation-start", required=True)
    p.add_argument("--cutoff", required=True)
    p.add_argument("--minutes")
    p.add_argument("--oracle-minutes", action="store_true")
    p.add_argument("--output", required=True)
    p = sub.add_parser("forecast")
    p.add_argument("--dataset", required=True)
    p.add_argument("--minutes", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--cutoff", required=True)
    p.add_argument("--gws", help="Comma-separated selectable gameweeks; defaults to next three")
    p.add_argument("--next-k", type=int, default=3)
    p.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.command == "prepare":
        config["quarantine_registry_conflicts"] = args.quarantine_registry_conflicts
        rows, audit = prepare(config, args.cutoff)
        destination = Path(args.output)
        destination.mkdir(parents=True, exist_ok=True)
        rows.to_csv(destination / "player_fixture.csv", index=False)
        write_json(destination / "audit.json", audit)
        if audit.get("quarantined_registry_rows"):
            pd.DataFrame(audit["quarantined_registry_rows"]).to_csv(destination / "quarantined_registry_rows.csv", index=False)
        print(json.dumps(audit["seasons"], indent=2))
    elif args.command == "train":
        _, report = run_experiment(read_rows(args.dataset), config, args)
        print(json.dumps({"evaluation_mode": report["evaluation_mode"], "first_fold_gate_pass": report["first_fold_gate_pass"], "production_accepted": False}))
    else:
        history = read_rows(args.dataset)
        minutes = read_rows(args.minutes)
        cutoff = pd.to_datetime(args.cutoff, utc=True)
        if not pd.to_datetime(minutes.prediction_cutoff, utc=True).eq(cutoff).all():
            raise ValueError("Minutes artifact must share the requested cutoff")
        future = minutes.loc[pd.to_datetime(minutes.date_sched, utc=True).ge(cutoff)].copy()
        if not eligibility_safe(future, cutoff).all():
            raise ValueError("Forecast pool lacks timestamp-safe eligibility evidence")
        if args.next_k < 1:
            raise ValueError("next-k must be positive")
        candidates = future[["season", "player_id", "team_id"]].drop_duplicates()
        unique(candidates, ["season", "player_id"])
        calendar = history.loc[history.date_sched.ge(cutoff), ["season", "match_id", "team_id", "gw_orig", "date_sched"]].drop_duplicates()
        calendar = calendar.loc[calendar.season.isin(candidates.season)]
        gws = [int(x) for x in args.gws.split(",")] if args.gws else sorted(calendar.gw_orig.unique())[:args.next_k]
        validate_horizon_minutes(calendar, candidates, minutes, gws)
        targets = future.loc[future.gw_orig.isin(gws)].copy()
        targets["prediction_cutoff"] = cutoff
        targets = targets.drop(columns=["model_version"], errors="ignore")
        if targets.empty:
            raise ValueError("No future fixture rows in selected horizon")
        featured = build_features(history, targets, config)
        # Load only a locally generated, trusted artifact (joblib is executable).
        model = joblib.load(Path(args.model_dir) / "model.joblib")
        result = forecast(featured, model, minutes)
        per_gw, horizon = aggregate_horizon(result, gws, candidates)
        out = Path(args.output)
        publish_forecast(out, [("fixture_predictions", result), ("gameweek_predictions", per_gw), ("horizon_predictions", horizon)],
                         {"model_version": MODEL_VERSION, "prediction_cutoff": cutoff.isoformat(), "gws": gws, "model_dir": args.model_dir, "minutes_input": args.minutes, "dataset": args.dataset, "production_accepted": False})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
