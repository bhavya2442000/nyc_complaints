"""Milestone 4 starter: leakage-safe temporal baseline and regression model.

This script intentionally uses a capped training sample for local development.
The final report must label it as a development model until the full-data model
and final feature/outlier decisions are approved.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder


ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data/processed/nyc_311_closed_parquet"
OUTPUT = ROOT / "data/output/milestone4_model"
FEATURES = [
    "agency", "complaint_type", "borough", "location_type",
    "open_data_channel_type", "created_month", "created_hour",
    "created_day_of_week", "is_weekend",
]
CATEGORICAL = [
    "agency", "complaint_type", "borough", "location_type",
    "open_data_channel_type", "created_day_of_week",
]
NUMERIC = ["created_month", "created_hour", "is_weekend"]


def metrics(y_true: np.ndarray, prediction_log: np.ndarray) -> dict:
    prediction_hours = np.maximum(np.expm1(prediction_log), 0)
    truth_hours = np.expm1(y_true)
    return {
        "mae_hours": float(mean_absolute_error(truth_hours, prediction_hours)),
        "median_absolute_error_hours": float(np.median(np.abs(truth_hours - prediction_hours))),
        "rmse_log1p_hours": float(np.sqrt(mean_squared_error(y_true, prediction_log))),
        "r2_log1p_hours": float(r2_score(y_true, prediction_log)),
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    dataset = ds.dataset(DATASET, format="parquet")
    columns = FEATURES + ["created_date", "response_time_hours"]
    # Deterministic temporal development window. July 2024 is excluded because it is partial.
    table = dataset.to_table(
        columns=columns,
        filter=(ds.field("created_date") >= pd.Timestamp("2023-10-01"))
        & (ds.field("created_date") < pd.Timestamp("2024-07-01")),
    )
    frame = table.to_pandas().sort_values("created_date")
    frame[CATEGORICAL] = frame[CATEGORICAL].fillna("MISSING")
    # Cap local training size reproducibly; validation and test retain all records in their months.
    train = frame[frame.created_date < "2024-05-01"].sample(n=min(400_000, (frame.created_date < "2024-05-01").sum()), random_state=6430)
    validation = frame[(frame.created_date >= "2024-05-01") & (frame.created_date < "2024-06-01")]
    test = frame[(frame.created_date >= "2024-06-01") & (frame.created_date < "2024-07-01")]
    y_train = np.log1p(train.response_time_hours.to_numpy())
    y_validation = np.log1p(validation.response_time_hours.to_numpy())
    y_test = np.log1p(test.response_time_hours.to_numpy())

    baseline_log = np.median(y_train)
    results = {
        "split": {"train_sample": len(train), "validation": len(validation), "test": len(test)},
        "baseline_validation": metrics(y_validation, np.full(len(validation), baseline_log)),
        "baseline_test": metrics(y_test, np.full(len(test), baseline_log)),
    }
    processor = ColumnTransformer(
        [("categorical", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL),
         ("numeric", "passthrough", NUMERIC)]
    )
    model = Pipeline(
        [("features", processor),
         ("model", HistGradientBoostingRegressor(max_iter=250, learning_rate=.08, max_leaf_nodes=31,
                                                  l2_regularization=1.0, random_state=6430))]
    )
    model.fit(train[FEATURES], y_train)
    results["model_validation"] = metrics(y_validation, model.predict(validation[FEATURES]))
    results["model_test"] = metrics(y_test, model.predict(test[FEATURES]))
    (OUTPUT / "development_metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
