# Large-Scale Analysis of NYC 311 Service Requests

## Project overview

This GBA 6430 project analyzes five million closed NYC 311 service requests to examine complaint patterns, borough-level demand, agency workload, temporal trends, and resolution-time performance. The project implements a reproducible large-data workflow using API acquisition, chunked cleaning, Parquet storage, PySpark/PyArrow analysis, statistical summaries, visualization, and temporal predictive modeling.

The primary analytical questions are:

1. Which complaint types generate the most requests?
2. How does request volume differ across New York City's five boroughs?
3. Which complaint types have the longest resolution times?
4. How do agency workload and response-time performance differ?
5. How does demand vary by month, day, and hour?
6. Can information available when a request is created predict its resolution time?

## Dataset

The data comes from NYC Open Data's **311 Service Requests from 2020 to Present** dataset, Socrata ID `erm2-nwe9`. The analytical extract contains:

| Characteristic | Value |
|---|---:|
| Closed service requests | 5,000,000 |
| Columns | 34 |
| Parquet part files | 100 |
| Compressed size | Approximately 333 MiB |
| Creation-date coverage | January 1, 2023-July 25, 2024 |
| Distinct request keys | 5,000,000 |
| Duplicate request keys | 0 |

The source query covered January 2023 through December 2024 and stopped after retaining five million cleaned records. Because the API results were ordered by creation time and request key, the local data is a capped chronological extract ending on July 25, 2024.

## Acquisition and cleaning

The acquisition program uses the following server-side eligibility rules:

```sql
status = 'Closed'
AND created_date IS NOT NULL
AND closed_date IS NOT NULL
AND closed_date >= created_date
AND borough IS NOT NULL
AND borough != 'Unspecified'
AND created_date >= '2023-01-01T00:00:00'
AND created_date < '2025-01-01T00:00:00'
```

Local processing repeats the principal validity checks and performs the following transformations:

- trims text fields and standardizes borough and status labels;
- parses creation, closure, due, and resolution-update timestamps;
- converts latitude and longitude to numeric values;
- normalizes ZIP codes to five-digit text values;
- validates nonnegative response time;
- removes repeated service-request keys;
- derives response hours/days and calendar features.

The final audit found no duplicate request keys, negative response times, missing creation dates, missing closure dates, or missing boroughs. ZIP code is missing for 0.79% of records, while latitude and longitude are each missing for 1.50%. These records remain available for analyses that do not require the missing geographic field.

## Main exploratory findings

- Illegal Parking is the largest complaint category with 765,818 requests.
- Brooklyn accounts for 31.07% of the extract, followed by Queens with 24.29%.
- Hourly request volume reaches its minimum near 4:00 a.m. and peaks at 10:00 a.m.
- Median resolution time is 7.62 hours, but the 95th percentile is approximately 79 days, demonstrating an extreme right tail.
- Raw borough medians range from 4.52 hours in Queens to 19.37 hours in Staten Island.
- Complaint type and agency composition strongly influence geographic and operational comparisons.

## Predictive modeling

Models use a temporal evaluation design:

| Split | Period | Records |
|---|---|---:|
| Training | January 2023-April 2024 | 4,194,279 |
| Validation | May 2024 | 277,530 |
| Test | June 2024 | 298,274 |

The target is `log1p(response_time_hours)`. Only information available when a request is created is used as a predictor.

| Model | Test median error | Test MAE | Log RMSE | Log R² |
|---|---:|---:|---:|---:|
| Median baseline | 8.35 h | 398.20 h | 2.52 | -0.023 |
| Full-data histogram gradient boosting | 3.675 h | **258.683 h** | 1.150 | 0.788 |
| Enhanced CatBoost | 3.212 h | 279.364 h | 1.099 | 0.806 |
| Two-stage CatBoost | **3.211 h** | 258.711 h | **1.096** | **0.807** |

The two-stage CatBoost model provides the best overall balance. It has the lowest typical error, lowest log RMSE, highest log-scale R², and essentially the same tail-sensitive MAE as the original full-data model. Long-duration requests remain substantially harder to predict than routine parking and noise requests.

## Repository contents

| Path | Purpose |
|---|---|
| `download_nyc311_to_parquet.py` | Socrata API acquisition, validation, cleaning, and Parquet output |
| `check_nyc311_parquet.py` | PySpark schema and dataset validation |
| `milestone3_eda.py` | Full-data quality audit, EDA tables, and figures |
| `model_resolution_time_full.py` | Original full-data temporal regression model |
| `better-models/` | Isolated enhanced CatBoost and two-stage experiments |
| `MILESTONE3_SUBMISSION_REPORT.md` | Formal Milestone 3 report |
| `FINAL_RESULTS_README.md` | Complete EDA and modeling results |
| `bhavya.md` | Step-by-step explanation of the model progression |
| `data/processed/nyc_311_closed_parquet/` | Primary analytical dataset |
| `data/output/` | Generated tables, figures, and model metrics |

## Reproducibility

Install the direct dependencies from `requirements.txt`, then run:

```bash
python milestone3_eda.py
python model_resolution_time_full.py
python better-models/scripts/train_catboost_enhanced.py
python better-models/scripts/train_two_stage.py
```

All analysis scripts read the original Parquet dataset without modifying it. Generated outputs are stored under `data/output/` or `better-models/results/`.

## Conclusion

NYC 311 demand and resolution time vary substantially by complaint type, agency, location, and time. Creation-time information can predict typical resolution duration much more accurately than a constant baseline. The final two-stage model is useful for common requests and improves the treatment of confidently identified long cases, but extreme-duration requests remain uncertain. Model outputs should therefore be interpreted as estimates rather than guaranteed closure times.
