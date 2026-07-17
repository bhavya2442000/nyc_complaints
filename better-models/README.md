# Better Resolution-Time Models

This folder contains isolated experiments intended to improve NYC 311 resolution-time prediction. It reads the original Parquet dataset without modifying or copying it. Every derived artifact, fitted model, metric, prediction summary, and figure is written inside `better-models/`.

## Experiment objective

The existing full-data histogram gradient-boosting model provides the benchmark:

| June 2024 test metric | Benchmark |
|---|---:|
| Median absolute error | 3.68 hours |
| Mean absolute error | 258.68 hours |
| Log RMSE | 1.15 |
| Log-scale R² | 0.788 |

The goal is to reduce typical error while improving performance for long-duration complaint categories. A model is not considered better merely because its overall R² increases; it must also remain stable across time and avoid severe subgroup deterioration.

## Isolation and data policy

- Source data: `../data/processed/nyc_311_closed_parquet/`
- Access mode: read-only
- No original project scripts or results are changed by experiments in this folder.
- No full dataset copy is needed because Parquet reads are non-destructive.
- Any future intermediate cache must be written under `better-models/data-cache/`.

## Temporal evaluation design

| Split | Period | Purpose |
|---|---|---|
| Training | January 2023-April 2024 | Fit models and encoders |
| Validation | May 2024 | Model selection and early stopping |
| Test | June 2024 | Final untouched comparison |
| Excluded | Partial July 2024 | Avoid incomplete-month evaluation |

## Leakage protection

Predictors must be available when a request is created. Closed date, resolution description, resolution-update timestamp, response-time days, and other post-outcome information are prohibited. Historical workload features, if added, must be calculated only from earlier requests.

## Planned experiments

1. `benchmark`: preserve the existing full-data result for comparison.
2. `catboost_enhanced`: use native categorical handling plus descriptor, administrative geography, ZIP, season, and existing creation-time fields.
3. `two_stage`: classify long-duration cases and fit separate duration regressors.
4. `comparison`: evaluate overall, temporal, borough, agency, complaint, and duration-band performance.

## Folder layout

```text
better-models/
├── README.md
├── requirements.txt
├── configs/
├── scripts/
├── results/
│   ├── metrics/
│   ├── subgroup-results/
│   └── figures/
└── models/
```

## Current status

- [x] Isolated workspace created
- [x] Benchmark target and temporal split documented
- [x] Enhanced CatBoost model completed on all 4,194,279 training rows
- [x] Two-stage model completed
- [x] Final comparison and recommendation completed

## Experiment results

All results below use the same untouched June 2024 test set of 298,274 requests.

| Model | Median absolute error | MAE | Log RMSE | Log R² |
|---|---:|---:|---:|---:|
| Existing full-data HGB benchmark | 3.675 hours | **258.683 hours** | 1.150 | 0.788 |
| Enhanced CatBoost | 3.212 hours | 279.364 hours | 1.099 | 0.806 |
| Two-stage CatBoost | **3.211 hours** | 258.711 hours | **1.096** | **0.807** |

### What the enhanced CatBoost changed

The enhanced model added native categorical handling and the creation-time fields `descriptor`, `incident_zip`, `community_board`, `council_district`, `police_precinct`, `season`, latitude, and longitude. It trained on the complete training population and selected iteration 137 using the May validation period.

Compared with the existing benchmark, enhanced CatBoost reduced typical June error by 0.463 hour, or approximately 12.6%. It also improved log RMSE by 4.4% and log-scale R² from 0.788 to 0.806. However, MAE worsened by approximately 20.7 hours because the model remained weak on a small number of extremely long cases.

The most influential features were:

| Feature | CatBoost importance |
|---|---:|
| Agency | 34.99 |
| Complaint type | 30.85 |
| Location type | 13.10 |
| Descriptor | 7.10 |
| Submission channel | 6.02 |
| Borough | 1.65 |

These importances are model-based predictive contributions, not causal effects. Agency and complaint type dominate because they encode fundamentally different service processes and closure timelines.

### What the two-stage model changed

The two-stage experiment defines a long-duration request as more than 720 hours, or 30 days. It uses:

1. The enhanced CatBoost model for general resolution-time prediction.
2. A classifier that estimates whether a request will exceed 30 days.
3. A specialist regressor trained only on long-duration requests.
4. A routing threshold selected only from May validation MAE.

The long-case classifier achieved a June ROC AUC of 0.967. At the validation-selected probability threshold of 0.80, June precision was 98.1% and recall was 30.6%. The high threshold intentionally routes only highly confident long cases to the specialist model. Lower thresholds detected more long cases but produced too many costly false positives and worse validation MAE.

The two-stage model retained CatBoost's improvement in typical error while recovering nearly all of the benchmark's hour-scale MAE. Its June MAE of 258.711 hours is only 0.029 hour above the existing benchmark, while its median error and log-scale metrics are substantially better.

### Long-duration results

Compared with enhanced CatBoost alone, two-stage routing reduced error in the tail:

| Actual duration | Requests | CatBoost MAE | Two-stage MAE | Change |
|---|---:|---:|---:|---:|
| Under 1 day | 191,752 | 11.35 h | 12.05 h | Slightly worse |
| 1-7 days | 51,020 | 104.50 h | 105.77 h | Slightly worse |
| 7-30 days | 26,229 | 216.11 h | 224.69 h | Worse |
| 30-365 days | 27,662 | 1,910.65 h | **1,685.91 h** | 11.8% better |
| Over 365 days | 1,611 | 10,738.24 h | **10,508.92 h** | 2.1% better |

This is a real tradeoff rather than a universal improvement. The specialist helps long cases but introduces small errors when routine requests are routed incorrectly. The high routing threshold produces the best validation MAE balance.

![Three-model comparison](results/figures/two_stage_comparison.png)

## Final recommendation

The **two-stage CatBoost model is the best overall experimental model**. It has the lowest median error, lowest log RMSE, highest log-scale R², and nearly the same MAE as the existing benchmark. It also improves the 30-day-to-one-year group compared with enhanced CatBoost alone.

The existing HGB benchmark technically retains the lowest June MAE by 0.029 hour, but that difference is operationally negligible relative to an MAE near 259 hours. The two-stage model provides clearly better typical and log-scale performance, making it the stronger balanced choice.

The result also confirms that the unresolved tail is not simply an algorithm problem. Requests lasting more than one year remain extremely difficult even with a strong classifier and specialist model. A production system should report uncertainty ranges, not only point predictions, and may require survival analysis or agency-specific models for these cases.

## Files produced

### Fitted models

- `models/catboost_enhanced.cbm`
- `models/long_case_classifier.cbm`
- `models/long_case_regressor.cbm`

### Metrics

- `results/metrics/catboost_enhanced.json`
- `results/metrics/two_stage.json`
- `results/metrics/model_comparison.csv`

### Subgroup analysis

- CatBoost performance by borough, agency, complaint, and duration band
- Two-stage performance by borough, complaint, and duration band
- Validation routing-threshold comparison
- CatBoost feature importance

### Figures

- `results/figures/catboost_vs_benchmark.png`
- `results/figures/two_stage_comparison.png`

## Run

From the project root:

```bash
source venv/bin/activate
python better-models/scripts/train_catboost_enhanced.py
python better-models/scripts/train_two_stage.py
```

Both scripts read the original Parquet files without writing to them. Model selection uses May validation data, while June remains the final test period.

## Remaining research directions

The next highest-value experiments would be quantile prediction, agency- or complaint-family specialist models, and leakage-safe historical workload/backlog features. Survival analysis using both open and closed requests would be the most statistically appropriate long-term formulation, but it requires a differently acquired dataset that retains open cases.
