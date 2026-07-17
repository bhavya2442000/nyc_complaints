"""Two-stage model: detect >30-day cases, then route them to a specialist regressor."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor, Pool
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (EXPERIMENT_ROOT, FIGURE_DIR, METRICS_DIR, MODEL_DIR, SUBGROUP_DIR,
                    duration_band_table, ensure_directories, regression_metrics, subgroup_table, write_json)
from train_catboost_enhanced import CATEGORICAL, FEATURES, load_frame


def classification_metrics(actual: np.ndarray, probability: np.ndarray, threshold: float) -> dict:
    predicted = probability >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, average="binary", zero_division=0)
    return {
        "roc_auc": float(roc_auc_score(actual, probability)),
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "predicted_long_count": int(predicted.sum()),
        "actual_long_count": int(actual.sum()),
    }


def routed_prediction(base_prediction: np.ndarray, long_prediction: np.ndarray,
                      probability: np.ndarray, threshold: float) -> np.ndarray:
    result = base_prediction.copy()
    mask = probability >= threshold
    result[mask] = long_prediction[mask]
    return result


def choose_threshold(actual_log: np.ndarray, base_prediction: np.ndarray,
                     long_prediction: np.ndarray, probability: np.ndarray) -> tuple[float, pd.DataFrame]:
    rows = []
    actual_hours = np.expm1(actual_log)
    for threshold in np.arange(.10, .91, .05):
        prediction = routed_prediction(base_prediction, long_prediction, probability, float(threshold))
        prediction_hours = np.maximum(np.expm1(prediction), 0)
        error = np.abs(actual_hours - prediction_hours)
        rows.append({
            "probability_threshold": float(threshold),
            "mae_hours": float(error.mean()),
            "median_absolute_error_hours": float(np.median(error)),
            "routed_long_count": int((probability >= threshold).sum()),
        })
    table = pd.DataFrame(rows)
    # The two-stage experiment targets the hour-scale tail, so validation MAE selects routing.
    best = float(table.loc[table.mae_hours.idxmin(), "probability_threshold"])
    return best, table


def comparison_chart(metrics: dict) -> None:
    labels = ["Existing HGB", "Enhanced CatBoost", "Two-stage"]
    median = [metrics["benchmark_test"]["median_absolute_error_hours"],
              metrics["catboost_test"]["median_absolute_error_hours"],
              metrics["two_stage_test"]["median_absolute_error_hours"]]
    mae = [metrics["benchmark_test"]["mae_hours"], metrics["catboost_test"]["mae_hours"],
           metrics["two_stage_test"]["mae_hours"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    colors = ["#9DB4C0", "#2878B5", "#2A9D8F"]
    axes[0].bar(labels, median, color=colors)
    axes[0].set_title("Typical error", fontweight="bold")
    axes[0].set_ylabel("Median absolute error (hours)")
    axes[1].bar(labels, mae, color=colors)
    axes[1].set_title("Tail-sensitive error", fontweight="bold")
    axes[1].set_ylabel("Mean absolute error (hours)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.25)
        for patch in ax.patches:
            ax.text(patch.get_x()+patch.get_width()/2, patch.get_height()*1.01,
                    f"{patch.get_height():.1f}", ha="center", fontsize=9)
    fig.suptitle("June 2024 model comparison", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "two_stage_comparison.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    started = time.time()
    ensure_directories()
    config = json.loads((EXPERIMENT_ROOT / "configs/two_stage.json").read_text())
    cutoff = float(config["long_case_threshold_hours"])
    frame = load_frame()
    train = frame[frame.created_date < "2024-05-01"].copy()
    validation = frame[(frame.created_date >= "2024-05-01") & (frame.created_date < "2024-06-01")].copy()
    test = frame[(frame.created_date >= "2024-06-01") & (frame.created_date < "2024-07-01")].copy()
    del frame
    cat_indices = list(range(len(CATEGORICAL)))
    y_train_log = np.log1p(train.response_time_hours.to_numpy())
    y_validation_log = np.log1p(validation.response_time_hours.to_numpy())
    y_test_log = np.log1p(test.response_time_hours.to_numpy())
    y_train_long = train.response_time_hours.to_numpy() > cutoff
    y_validation_long = validation.response_time_hours.to_numpy() > cutoff
    y_test_long = test.response_time_hours.to_numpy() > cutoff

    classifier = CatBoostClassifier(
        **config["classifier"], train_dir=str(MODEL_DIR / "two-stage-classifier-training"), verbose=40)
    classifier.fit(
        Pool(train[FEATURES], y_train_long.astype("int8"), cat_features=cat_indices),
        eval_set=Pool(validation[FEATURES], y_validation_long.astype("int8"), cat_features=cat_indices),
        use_best_model=True,
    )
    validation_probability = classifier.predict_proba(validation[FEATURES])[:, 1]
    test_probability = classifier.predict_proba(test[FEATURES])[:, 1]

    train_long = train[y_train_long]
    validation_long = validation[y_validation_long]
    specialist = CatBoostRegressor(
        **config["long_regressor"], train_dir=str(MODEL_DIR / "two-stage-long-training"), verbose=40)
    specialist.fit(
        Pool(train_long[FEATURES], np.log1p(train_long.response_time_hours.to_numpy()), cat_features=cat_indices),
        eval_set=Pool(validation_long[FEATURES], np.log1p(validation_long.response_time_hours.to_numpy()),
                      cat_features=cat_indices),
        use_best_model=True,
    )

    base = CatBoostRegressor()
    base.load_model(MODEL_DIR / "catboost_enhanced.cbm")
    base_validation = base.predict(validation[FEATURES])
    base_test = base.predict(test[FEATURES])
    specialist_validation = specialist.predict(validation[FEATURES])
    specialist_test = specialist.predict(test[FEATURES])
    best_threshold, threshold_table = choose_threshold(
        y_validation_log, base_validation, specialist_validation, validation_probability)
    two_stage_validation = routed_prediction(
        base_validation, specialist_validation, validation_probability, best_threshold)
    two_stage_test = routed_prediction(base_test, specialist_test, test_probability, best_threshold)

    enhanced = json.loads((METRICS_DIR / "catboost_enhanced.json").read_text())
    results = {
        "model": "two-stage >30-day classifier and specialist regression",
        "long_case_threshold_hours": cutoff,
        "routing_probability_selected_on_validation": best_threshold,
        "split": {"train": len(train), "validation": len(validation), "test": len(test),
                  "long_train": int(y_train_long.sum()), "long_validation": int(y_validation_long.sum()),
                  "long_test": int(y_test_long.sum())},
        "benchmark_test": enhanced["benchmark_test"],
        "catboost_test": enhanced["catboost_test"],
        "classifier_validation": classification_metrics(y_validation_long, validation_probability, best_threshold),
        "classifier_test": classification_metrics(y_test_long, test_probability, best_threshold),
        "two_stage_validation": regression_metrics(y_validation_log, two_stage_validation),
        "two_stage_test": regression_metrics(y_test_log, two_stage_test),
        "runtime_minutes": (time.time()-started)/60,
    }
    classifier.save_model(MODEL_DIR / "long_case_classifier.cbm")
    specialist.save_model(MODEL_DIR / "long_case_regressor.cbm")
    write_json(METRICS_DIR / "two_stage.json", results)
    threshold_table.to_csv(SUBGROUP_DIR / "two_stage_validation_thresholds.csv", index=False)
    subgroup_table(test, y_test_log, two_stage_test, "borough").to_csv(
        SUBGROUP_DIR / "two_stage_test_by_borough.csv", index=False)
    subgroup_table(test, y_test_log, two_stage_test, "complaint_type", 20).to_csv(
        SUBGROUP_DIR / "two_stage_test_by_complaint.csv", index=False)
    duration_band_table(y_test_log, two_stage_test).to_csv(
        SUBGROUP_DIR / "two_stage_test_by_duration_band.csv", index=False)
    comparison_chart(results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
