# NYC 311 Resolution-Time Modeling: From Baseline to Better Models

## Project purpose

This project uses five million closed NYC 311 service requests to study complaint demand and predict how long a newly created request may take to close. The records include complaint type, responsible agency, borough, location information, submission channel, creation time, closure time, and other operational fields.

The modeling objective is not to predict whether residents will submit a complaint. It is to estimate the resolution time of a request after it has been submitted, using only information that would be available when the request is created.

This document explains the modeling process in the order it occurred. It begins with the original data and simplest benchmark, then introduces the first full-data model, the enhanced CatBoost model, and finally the two-stage model designed for long-duration cases.

## 1. Initial data

The analytical dataset contains:

| Dataset characteristic | Value |
|---|---:|
| Closed service requests | 5,000,000 |
| Columns | 34 |
| Parquet files | 100 |
| Compressed size | Approximately 333 MiB |
| Creation-date coverage | January 1, 2023-July 25, 2024 |
| Distinct request keys | 5,000,000 |
| Duplicate request keys | 0 |

The dataset is a capped chronological extract. The original API query covered January 2023 through December 2024, but the downloader stopped after saving five million cleaned records. Because records were ordered by creation time, the local extract ends on July 25, 2024.

Only closed requests with valid creation and closure dates, a nonnegative duration, and a specified borough were retained. The project also standardized text, parsed timestamps, normalized ZIP codes, converted coordinates to numeric values, removed duplicate keys, and derived calendar and response-time features.

## 2. Why resolution time is difficult to model

Resolution time is extremely right-skewed. Many complaints close quickly, but a smaller group remain open for months or years.

| Response-time statistic | Hours | Approximate days |
|---|---:|---:|
| 25th percentile | 0.79 | 0.03 |
| Median | 7.62 | 0.32 |
| 75th percentile | 96.07 | 4.00 |
| 95th percentile | 1,896.59 | 79.02 |
| 99th percentile | 10,038.08 | 418.25 |
| Maximum | 30,013.64 | 1,250.57 |

This distribution creates two modeling problems. First, a model that predicts common short-duration requests well can still produce a very large mean error because of a few extremely long cases. Second, the same model must represent fundamentally different service systems. A noise complaint handled by NYPD may close within an hour, while a housing, tree, or infrastructure complaint may remain active for weeks or months.

For this reason, the target was transformed as:

```text
log1p(response_time_hours)
```

The transformation compresses the extreme tail while preserving the order and differences between durations. Predictions are transformed back into hours when calculating business-facing metrics.

## 3. Temporal training and evaluation

Every model uses the same temporal design:

| Split | Period | Records | Use |
|---|---|---:|---|
| Training | January 2023-April 2024 | 4,194,279 | Fit the model |
| Validation | May 2024 | 277,530 | Select settings and routing rules |
| Test | June 2024 | 298,274 | Final untouched evaluation |
| Excluded | Partial July 2024 | 229,917 | Not a complete month |

A temporal split is more realistic than a random split because the practical task is to learn from earlier requests and predict future requests. June test records are never used to fit models or choose model settings.

## 4. Stage 0: Median baseline

### What the baseline does

The simplest benchmark predicts the same typical resolution time for every request. It uses the median log-resolution time from the complete training population. It does not consider agency, complaint type, borough, time, or location.

The baseline is intentionally simple. A complex model is useful only if it can outperform a reasonable no-feature prediction on future data.

### Baseline results

| June test metric | Result |
|---|---:|
| Median absolute error | 8.35 hours |
| Mean absolute error | 398.20 hours |
| Log RMSE | 2.52 |
| Log-scale R² | -0.023 |

### Interpretation

The baseline misses a typical request by approximately 8.35 hours. Its slightly negative R² means it performs worse on the log target than simply using the test-period mean. The very large MAE shows that one constant prediction cannot represent the long-duration tail.

The baseline demonstrates that requests do not share one common resolution process. Complaint, agency, location, and time information must be incorporated.

## 5. Stage 1: Full-data Histogram Gradient Boosting model

### Why this model was introduced

The first real model needed to learn nonlinear relationships from millions of rows while remaining practical on a local computer. A histogram gradient-boosting regressor was selected because it groups continuous feature values into bins and builds trees sequentially, with each tree attempting to correct errors made by earlier trees.

### Features used

The model uses creation-time information:

- Agency
- Complaint type
- Borough
- Location type
- Submission channel
- Creation month
- Creation hour
- Day of week
- Weekend indicator

Categorical fields were converted to numeric category codes. Closed date, resolution description, resolution-update date, response-time days, and other post-outcome fields were excluded to prevent leakage.

### Results

| June test metric | Median baseline | HGB model | Improvement |
|---|---:|---:|---:|
| Median absolute error | 8.35 h | **3.68 h** | 56.0% lower |
| Mean absolute error | 398.20 h | **258.68 h** | 35.0% lower |
| Log RMSE | 2.52 | **1.15** | 54.4% lower |
| Log-scale R² | -0.023 | **0.788** | Major increase |

![Original full-data model performance](/Users/bhavyapatel/Desktop/problem3_word_count/data/output/milestone4_figures/01_full_model_performance.png)

### Interpretation

The HGB model proves that creation-time fields contain strong predictive information. The typical error falls from 8.35 to 3.68 hours, and the model explains approximately 78.8% of variation in the log-transformed test target.

However, error is uneven. Frequent, quickly resolved complaint categories are predicted accurately, while long-duration categories remain difficult. The model also treats numeric category codes as ordered numbers even though categories such as agency or complaint type have no natural numeric ordering.

These limitations motivated a model that could handle categories directly and use additional creation-time detail.

## 6. Stage 2: Enhanced CatBoost model

### Why CatBoost was introduced

CatBoost is a gradient-boosting model designed for categorical data. Instead of relying on arbitrary category numbers, it learns statistical information from categories while controlling leakage. This makes it well suited to fields such as agency, complaint type, descriptor, borough, and location type.

The model still predicts `log1p(response_time_hours)` and uses all 4,194,279 training records.

### Additional features

The enhanced model includes the original predictors plus:

- Descriptor
- ZIP code
- Community board
- Council district
- Police precinct
- Season
- Latitude
- Longitude

All additional features are available when the request is created. Missing categorical values are represented by a `MISSING` category, while missing numeric coordinates use a consistent sentinel value.

### Most influential features

| Feature | CatBoost importance |
|---|---:|
| Agency | 34.99 |
| Complaint type | 30.85 |
| Location type | 13.10 |
| Descriptor | 7.10 |
| Submission channel | 6.02 |
| Borough | 1.65 |

Agency and complaint type dominate because different services follow different operational processes and closure timelines. These importance values measure predictive contribution inside the model; they do not prove causality.

### Results

| June test metric | HGB model | Enhanced CatBoost | Change |
|---|---:|---:|---:|
| Median absolute error | 3.675 h | **3.212 h** | 12.6% lower |
| Mean absolute error | **258.683 h** | 279.364 h | 8.0% worse |
| Log RMSE | 1.150 | **1.099** | 4.4% lower |
| Log-scale R² | 0.788 | **0.806** | Higher |

### Interpretation

CatBoost improves the typical prediction and the overall log-scale fit. Adding descriptor and allowing native categorical relationships helps the model distinguish common service processes more accurately.

The MAE becomes worse, however. This means CatBoost improves the majority of requests while making larger errors on some extreme-duration cases. The enhanced model is therefore better for a typical request but not better according to every metric.

This tradeoff motivated the next stage: explicitly identifying long-duration requests and routing them to a specialist model.

## 7. Stage 3: Two-stage CatBoost model

### Why a two-stage model was introduced

One regression model was being asked to represent both routine requests and cases that remain open for months or years. The two-stage design separates these tasks.

The model defines a long-duration case as one exceeding 720 hours, or 30 days.

### How the two-stage system works

1. The enhanced CatBoost model produces the normal duration prediction.
2. A CatBoost classifier calculates the probability that the request will exceed 30 days.
3. A specialist CatBoost regressor, trained only on requests exceeding 30 days, produces a long-case prediction.
4. If the classifier probability exceeds the validation-selected threshold, the specialist prediction replaces the normal prediction.

The routing threshold was chosen using May validation MAE, not the June test results.

### Classifier performance

| June classification metric | Result |
|---|---:|
| ROC AUC | 0.967 |
| Routing threshold | 0.80 |
| Precision | 98.1% |
| Recall | 30.6% |

The classifier is deliberately conservative. When it labels a request as long-duration, it is correct approximately 98% of the time. It detects only about 31% of all long cases, because lower routing thresholds generated too many false positives and worsened validation MAE.

### Final comparison

| Model | Median error | MAE | Log RMSE | Log R² |
|---|---:|---:|---:|---:|
| Median baseline | 8.35 h | 398.20 h | 2.52 | -0.023 |
| Full-data HGB | 3.675 h | **258.683 h** | 1.150 | 0.788 |
| Enhanced CatBoost | 3.212 h | 279.364 h | 1.099 | 0.806 |
| Two-stage CatBoost | **3.211 h** | 258.711 h | **1.096** | **0.807** |

![Three-model comparison](/Users/bhavyapatel/Desktop/problem3_word_count/better-models/results/figures/two_stage_comparison.png)

### Long-duration comparison

| Actual duration | Requests | Enhanced CatBoost MAE | Two-stage MAE | Result |
|---|---:|---:|---:|---|
| Under 1 day | 191,752 | 11.35 h | 12.05 h | Slightly worse |
| 1-7 days | 51,020 | 104.50 h | 105.77 h | Slightly worse |
| 7-30 days | 26,229 | 216.11 h | 224.69 h | Worse |
| 30-365 days | 27,662 | 1,910.65 h | **1,685.91 h** | 11.8% better |
| More than 365 days | 1,611 | 10,738.24 h | **10,508.92 h** | 2.1% better |

### Interpretation

The two-stage model preserves the improvement in typical CatBoost performance while recovering almost all of the HGB model's hour-scale MAE. Its MAE is only 0.029 hour higher than HGB, an operationally negligible difference relative to an error near 259 hours.

The specialist meaningfully improves cases lasting 30 days to one year. It produces smaller improvements for requests exceeding one year, which remain extremely difficult. The two-stage design slightly worsens some routine-duration bands because a small number of requests are routed incorrectly.

This is a balanced improvement rather than a perfect solution.

## 8. What we learned from the model progression

### The baseline showed that one estimate is inadequate

Predicting one typical duration for every request ignored major differences between complaint types and agencies.

### The HGB model established strong predictive signal

Agency, complaint, location, and time fields reduced typical error by more than half compared with the baseline.

### CatBoost improved ordinary cases

Native categorical handling and additional service detail lowered median error and improved log-scale fit. Descriptor provided measurable new information.

### The two-stage model improved the tradeoff

Separating confidently identified long cases helped recover tail-sensitive performance without losing CatBoost's typical-case improvement.

### Extreme cases remain structurally difficult

Requests lasting more than one year are not solved by a small algorithm change. Their durations may depend on information absent at creation, including inspection results, contractor schedules, resource availability, follow-up work, legal processes, or administrative closure rules.

## 9. Final project conclusion

The project demonstrates that NYC 311 resolution time is predictable to a useful degree from information available when a request is created. The final two-stage model reduces typical June error from the baseline's 8.35 hours to approximately 3.21 hours and explains about 80.7% of variation in the log-transformed target.

Agency and complaint type are the strongest predictors, confirming that resolution time largely reflects the service process involved. Descriptor, location type, submission channel, and geography add further predictive information.

The two-stage CatBoost model is the recommended final model because it offers the best overall balance. It has the lowest median error, lowest log RMSE, highest log-scale R², and essentially the same hour-scale MAE as the original HGB model. It also reduces error for cases lasting between 30 days and one year.

The model should not be treated as a guaranteed closure-time system. It is accurate for many frequent, routine complaints but remains uncertain for housing, tree, sanitation, maintenance, and other long-duration services. A responsible operational application should present prediction ranges or confidence levels and disclose category-specific accuracy.

## 10. Limitations and future work

- Only closed requests are included, creating selection bias against requests that remained open.
- The extract is chronologically capped and ends during July 2024.
- The model identifies predictive associations, not causal effects.
- Some long-case outcomes depend on post-creation information unavailable to the model.
- The classifier detects only about 31% of long cases at its high-precision threshold.
- Mean error remains dominated by extremely long cases.

The most useful future improvements are quantile prediction intervals, rolling temporal evaluation, complaint-family specialist models, historical backlog features calculated without leakage, and survival analysis using both open and closed requests.

## Reproducibility and result files

- Original full-data model: [`model_resolution_time_full.py`](model_resolution_time_full.py)
- Better-model workspace: [`better-models/README.md`](better-models/README.md)
- Enhanced CatBoost: [`better-models/scripts/train_catboost_enhanced.py`](better-models/scripts/train_catboost_enhanced.py)
- Two-stage model: [`better-models/scripts/train_two_stage.py`](better-models/scripts/train_two_stage.py)
- Model comparison: [`better-models/results/metrics/model_comparison.csv`](better-models/results/metrics/model_comparison.csv)
- Complete two-stage metrics: [`better-models/results/metrics/two_stage.json`](better-models/results/metrics/two_stage.json)

---

**Final takeaway:** Moving from a constant baseline to full-data gradient boosting, enhanced categorical modeling, and specialist long-case routing steadily improved the usefulness of the predictions. The final two-stage model is substantially better for a typical request and better balanced across ordinary and long-duration service processes, but extreme cases still require uncertainty-aware reporting and possibly a different statistical framework.
