from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = ROOT / "better-models"
DATASET = ROOT / "data/processed/nyc_311_closed_parquet"
METRICS_DIR = EXPERIMENT_ROOT / "results/metrics"
SUBGROUP_DIR = EXPERIMENT_ROOT / "results/subgroup-results"
FIGURE_DIR = EXPERIMENT_ROOT / "results/figures"
MODEL_DIR = EXPERIMENT_ROOT / "models"


def ensure_directories() -> None:
    for path in [METRICS_DIR, SUBGROUP_DIR, FIGURE_DIR, MODEL_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def regression_metrics(actual_log: np.ndarray, prediction_log: np.ndarray) -> dict[str, float]:
    actual_hours = np.expm1(actual_log)
    predicted_hours = np.maximum(np.expm1(prediction_log), 0)
    error = np.abs(actual_hours - predicted_hours)
    return {
        "mae_hours": float(mean_absolute_error(actual_hours, predicted_hours)),
        "median_absolute_error_hours": float(np.median(error)),
        "rmse_log1p_hours": float(np.sqrt(mean_squared_error(actual_log, prediction_log))),
        "r2_log1p_hours": float(r2_score(actual_log, prediction_log)),
    }


def subgroup_table(frame: pd.DataFrame, actual_log: np.ndarray, prediction_log: np.ndarray,
                   column: str, top_n: int | None = None) -> pd.DataFrame:
    result = frame[[column]].copy()
    result["actual_hours"] = np.expm1(actual_log)
    result["predicted_hours"] = np.maximum(np.expm1(prediction_log), 0)
    result["absolute_error_hours"] = np.abs(result.actual_hours - result.predicted_hours)
    if top_n:
        keep = set(result[column].value_counts().head(top_n).index)
        result = result[result[column].isin(keep)]
    return (
        result.groupby(column, observed=True, dropna=False)
        .agg(
            request_count=("actual_hours", "size"),
            actual_median_hours=("actual_hours", "median"),
            predicted_median_hours=("predicted_hours", "median"),
            mae_hours=("absolute_error_hours", "mean"),
            median_absolute_error_hours=("absolute_error_hours", "median"),
        )
        .reset_index()
        .sort_values("request_count", ascending=False)
    )


def duration_band_table(actual_log: np.ndarray, prediction_log: np.ndarray) -> pd.DataFrame:
    actual = np.expm1(actual_log)
    predicted = np.maximum(np.expm1(prediction_log), 0)
    bands = pd.cut(
        actual,
        bins=[-np.inf, 24, 168, 720, 8760, np.inf],
        labels=["<1 day", "1-7 days", "7-30 days", "30-365 days", ">365 days"],
    )
    frame = pd.DataFrame({"duration_band": bands, "actual": actual, "predicted": predicted})
    frame["error"] = np.abs(frame.actual - frame.predicted)
    return (
        frame.groupby("duration_band", observed=True)
        .agg(request_count=("actual", "size"), mae_hours=("error", "mean"),
             median_absolute_error_hours=("error", "median"))
        .reset_index()
    )


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2))
