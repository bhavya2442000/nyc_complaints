"""Train enhanced CatBoost regression on the full leakage-safe training population."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
from catboost import CatBoostRegressor, Pool

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DATASET, EXPERIMENT_ROOT, FIGURE_DIR, METRICS_DIR, MODEL_DIR, SUBGROUP_DIR,
                    duration_band_table, ensure_directories, regression_metrics, subgroup_table, write_json)


CATEGORICAL = [
    "agency", "complaint_type", "descriptor", "borough", "location_type",
    "incident_zip", "community_board", "council_district", "police_precinct",
    "open_data_channel_type", "created_day_of_week", "season",
]
NUMERIC = ["created_month", "created_hour", "is_weekend", "latitude", "longitude"]
FEATURES = CATEGORICAL + NUMERIC


def load_frame() -> pd.DataFrame:
    dataset = ds.dataset(DATASET, format="parquet")
    columns = FEATURES + ["created_date", "response_time_hours"]
    table = dataset.to_table(
        columns=columns,
        filter=ds.field("created_date") < pd.Timestamp("2024-07-01"),
    )
    for name in CATEGORICAL:
        index = table.schema.get_field_index(name)
        table = table.set_column(index, name, pc.fill_null(table.column(name), "MISSING"))
    frame = table.to_pandas(categories=CATEGORICAL, self_destruct=True)
    frame[NUMERIC] = frame[NUMERIC].fillna(-999).astype("float32")
    return frame


def score_chart(metrics: dict) -> None:
    benchmark = metrics["benchmark_test"]
    catboost = metrics["catboost_test"]
    labels = ["Median abs. error\n(hours)", "Log RMSE", "1 - log R²"]
    old = [benchmark["median_absolute_error_hours"], benchmark["rmse_log1p_hours"],
           1 - benchmark["r2_log1p_hours"]]
    new = [catboost["median_absolute_error_hours"], catboost["rmse_log1p_hours"],
           1 - catboost["r2_log1p_hours"]]
    x = np.arange(len(labels)); width = .34
    fig, ax = plt.subplots(figsize=(9.2, 5.3))
    ax.bar(x-width/2, old, width, label="Existing model", color="#9DB4C0")
    ax.bar(x+width/2, new, width, label="Enhanced CatBoost", color="#2878B5")
    ax.set_xticks(x, labels)
    ax.set_title("Enhanced-model comparison on untouched June test data", fontweight="bold")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "catboost_vs_benchmark.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    started = time.time()
    ensure_directories()
    config = json.loads((EXPERIMENT_ROOT / "configs/catboost_enhanced.json").read_text())
    target_description = config.pop("target")
    frame = load_frame()
    train = frame[frame.created_date < "2024-05-01"].copy()
    validation = frame[(frame.created_date >= "2024-05-01") & (frame.created_date < "2024-06-01")].copy()
    test = frame[(frame.created_date >= "2024-06-01") & (frame.created_date < "2024-07-01")].copy()
    del frame

    y_train = np.log1p(train.response_time_hours.to_numpy())
    y_validation = np.log1p(validation.response_time_hours.to_numpy())
    y_test = np.log1p(test.response_time_hours.to_numpy())
    cat_indices = list(range(len(CATEGORICAL)))
    train_pool = Pool(train[FEATURES], y_train, cat_features=cat_indices)
    validation_pool = Pool(validation[FEATURES], y_validation, cat_features=cat_indices)
    test_pool = Pool(test[FEATURES], cat_features=cat_indices)

    model = CatBoostRegressor(**config, train_dir=str(MODEL_DIR / "catboost-training"), verbose=50)
    model.fit(train_pool, eval_set=validation_pool, use_best_model=True)
    validation_prediction = model.predict(validation_pool)
    test_prediction = model.predict(test_pool)
    benchmark = json.loads((EXPERIMENT_ROOT.parent / "data/output/milestone4_full_model/full_model_metrics.json").read_text())
    results = {
        "model": "CatBoostRegressor enhanced categorical features",
        "target": target_description,
        "features": FEATURES,
        "split": {"train": len(train), "validation": len(validation), "test": len(test)},
        "best_iteration": int(model.get_best_iteration()),
        "benchmark_test": benchmark["model_test"],
        "catboost_validation": regression_metrics(y_validation, validation_prediction),
        "catboost_test": regression_metrics(y_test, test_prediction),
        "runtime_minutes": (time.time() - started) / 60,
    }
    model.save_model(MODEL_DIR / "catboost_enhanced.cbm")
    write_json(METRICS_DIR / "catboost_enhanced.json", results)
    subgroup_table(test, y_test, test_prediction, "borough").to_csv(
        SUBGROUP_DIR / "catboost_test_by_borough.csv", index=False)
    subgroup_table(test, y_test, test_prediction, "agency", 10).to_csv(
        SUBGROUP_DIR / "catboost_test_by_agency.csv", index=False)
    subgroup_table(test, y_test, test_prediction, "complaint_type", 20).to_csv(
        SUBGROUP_DIR / "catboost_test_by_complaint.csv", index=False)
    duration_band_table(y_test, test_prediction).to_csv(
        SUBGROUP_DIR / "catboost_test_by_duration_band.csv", index=False)
    importance = pd.DataFrame({"feature": FEATURES, "importance": model.get_feature_importance(train_pool)})
    importance.sort_values("importance", ascending=False).to_csv(
        SUBGROUP_DIR / "catboost_feature_importance.csv", index=False)
    score_chart(results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
