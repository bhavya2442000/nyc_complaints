"""Train and evaluate the resolution-time model on the full eligible dataset.

Temporal design:
  Train:      2023-01-01 through 2024-04-30 (all rows)
  Validation: 2024-05-01 through 2024-05-31
  Test:       2024-06-01 through 2024-06-30
  Excluded:   July 2024 because the capped extract ends on July 25
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OrdinalEncoder


ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data/processed/nyc_311_closed_parquet"
OUTPUT = ROOT / "data/output/milestone4_full_model"
FIGURES = ROOT / "data/output/milestone4_figures"
CATEGORICAL = [
    "agency",
    "complaint_type",
    "borough",
    "location_type",
    "open_data_channel_type",
    "created_day_of_week",
]
NUMERIC = ["created_month", "created_hour", "is_weekend"]
FEATURES = CATEGORICAL + NUMERIC


def score(y_log: np.ndarray, prediction_log: np.ndarray) -> dict[str, float]:
    actual_hours = np.expm1(y_log)
    predicted_hours = np.maximum(np.expm1(prediction_log), 0)
    absolute_error = np.abs(actual_hours - predicted_hours)
    return {
        "mae_hours": float(mean_absolute_error(actual_hours, predicted_hours)),
        "median_absolute_error_hours": float(np.median(absolute_error)),
        "rmse_log1p_hours": float(np.sqrt(mean_squared_error(y_log, prediction_log))),
        "r2_log1p_hours": float(r2_score(y_log, prediction_log)),
    }


def build_matrix(frame: pd.DataFrame, encoder: OrdinalEncoder, fit: bool) -> np.ndarray:
    categories = frame[CATEGORICAL].fillna("MISSING")
    encoded = encoder.fit_transform(categories) if fit else encoder.transform(categories)
    numeric = frame[NUMERIC].astype("float32").to_numpy()
    return np.column_stack((encoded.astype("float32"), numeric)).astype("float32", copy=False)


def subgroup_results(test: pd.DataFrame, actual_log: np.ndarray, prediction_log: np.ndarray,
                     column: str, top_n: int | None = None) -> pd.DataFrame:
    result = test[[column]].copy()
    result["actual_hours"] = np.expm1(actual_log)
    result["predicted_hours"] = np.maximum(np.expm1(prediction_log), 0)
    result["absolute_error_hours"] = np.abs(result.actual_hours - result.predicted_hours)
    if top_n:
        keep = set(result[column].value_counts().head(top_n).index)
        result = result[result[column].isin(keep)]
    return (
        result.groupby(column, dropna=False)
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


def performance_chart(results: dict) -> None:
    labels = ["Median baseline", "Full-data model"]
    validation = [results["baseline_validation"]["median_absolute_error_hours"],
                  results["model_validation"]["median_absolute_error_hours"]]
    test = [results["baseline_test"]["median_absolute_error_hours"],
            results["model_test"]["median_absolute_error_hours"]]
    x = np.arange(len(labels))
    width = .34
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    bars1 = ax.bar(x - width/2, validation, width, label="May validation", color="#2A9D8F")
    bars2 = ax.bar(x + width/2, test, width, label="June test", color="#2878B5")
    for bars in (bars1, bars2):
        for bar in bars:
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+.2, f"{bar.get_height():.2f}h",
                    ha="center", fontsize=10)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Median absolute error (hours)")
    ax.set_title("Full-data model substantially improves typical prediction error", fontweight="bold")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "01_full_model_performance.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    started = time.time()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    dataset = ds.dataset(DATASET, format="parquet")
    columns = FEATURES + ["created_date", "response_time_hours"]
    table = dataset.to_table(
        columns=columns,
        filter=(ds.field("created_date") < pd.Timestamp("2024-07-01")),
    )
    frame = table.to_pandas()
    train = frame[frame.created_date < "2024-05-01"].copy()
    validation = frame[(frame.created_date >= "2024-05-01") & (frame.created_date < "2024-06-01")].copy()
    test = frame[(frame.created_date >= "2024-06-01") & (frame.created_date < "2024-07-01")].copy()
    del frame, table

    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    x_train = build_matrix(train, encoder, fit=True)
    x_validation = build_matrix(validation, encoder, fit=False)
    x_test = build_matrix(test, encoder, fit=False)
    y_train = np.log1p(train.response_time_hours.to_numpy(dtype="float64"))
    y_validation = np.log1p(validation.response_time_hours.to_numpy(dtype="float64"))
    y_test = np.log1p(test.response_time_hours.to_numpy(dtype="float64"))

    baseline_log = float(np.median(y_train))
    results = {
        "model_status": "full eligible training population",
        "target": "log1p(response_time_hours)",
        "features": FEATURES,
        "excluded_partial_period": "2024-07-01 through 2024-07-25",
        "split": {"train": len(train), "validation": len(validation), "test": len(test)},
        "baseline_validation": score(y_validation, np.full(len(y_validation), baseline_log)),
        "baseline_test": score(y_test, np.full(len(y_test), baseline_log)),
    }
    model = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=.08,
        max_leaf_nodes=31,
        min_samples_leaf=100,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=.05,
        random_state=6430,
    )
    model.fit(x_train, y_train)
    validation_prediction = model.predict(x_validation)
    test_prediction = model.predict(x_test)
    results["iterations_used"] = int(model.n_iter_)
    results["model_validation"] = score(y_validation, validation_prediction)
    results["model_test"] = score(y_test, test_prediction)
    results["runtime_minutes"] = (time.time() - started) / 60

    subgroup_results(test, y_test, test_prediction, "borough").to_csv(OUTPUT / "test_by_borough.csv", index=False)
    subgroup_results(test, y_test, test_prediction, "agency", 10).to_csv(OUTPUT / "test_by_top_agency.csv", index=False)
    subgroup_results(test, y_test, test_prediction, "complaint_type", 15).to_csv(
        OUTPUT / "test_by_top_complaint.csv", index=False)
    (OUTPUT / "full_model_metrics.json").write_text(json.dumps(results, indent=2))
    performance_chart(results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
