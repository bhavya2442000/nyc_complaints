# NYC 311 Analysis: Final Results

> An interactive, evidence-based summary of five million closed NYC 311 service requests and the full-data resolution-time model.

## Explore the results

[Project question](#project-question) · [Data](#data-used) · [Cleaning](#what-happened-during-cleaning) · [EDA](#exploratory-results) · [Model](#resolution-time-model) · [Conclusions](#final-conclusions) · [Limitations](#limitations) · [Files](#reproduce-or-inspect-the-work)

---

## Project question

This project investigates how NYC 311 request volume and resolution time vary by complaint type, borough, agency, and time. The descriptive analysis asks which services generate the most demand, where requests are concentrated, when demand occurs, and which requests take the longest to close. The predictive analysis asks whether information available when a request is created can estimate how long it will take to resolve.

The project is intended to describe operational patterns and predict resolution time. It does not claim that borough, agency, or complaint type causes a request to close faster or slower.

## Data used

| Characteristic | Value |
|---|---:|
| Closed service requests | 5,000,000 |
| Columns | 34 |
| Parquet files | 100 |
| Compressed size | About 333 MiB |
| Creation-date coverage | January 1, 2023–July 25, 2024 |
| Distinct service keys | 5,000,000 |
| Duplicate service keys | 0 |

The source query covered January 2023 through December 2024, but the downloader stopped after saving five million cleaned records. Because the API results were ordered chronologically, the extract ends on July 25, 2024. It is therefore a large capped extract rather than a random sample or the complete two-year population.

<details>
<summary><strong>View the exact API eligibility rules</strong></summary>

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

The downloader selected 24 source fields, ordered records by `created_date, unique_key`, requested 50,000 rows per page, repeated the main validation rules locally, and wrote cleaned pages as compressed Parquet files.

</details>

## What happened during cleaning

The cleaning process addressed validity, consistency, missingness, duplicates, types, and outliers. Text fields were trimmed, borough values were standardized to uppercase, and status labels were standardized to title case. Creation, closure, due, and resolution-update values were parsed as timestamps. Latitude and longitude were converted to numeric values, and ZIP codes were normalized by extracting a five-digit value while preserving the field as text.

Only closed requests with usable created and closed timestamps, nonnegative durations, and specified boroughs were retained. Duplicate keys were removed within download pages, followed by a dataset-wide duplicate audit. Resolution time and calendar features were then derived for analysis and modeling.

### Verified quality results

| Quality check | Result | Decision |
|---|---:|---|
| Duplicate service keys | 0 | No further deduplication required |
| Negative response times | 0 | Date-order validation succeeded |
| Missing created dates | 0 | Required for inclusion |
| Missing closed dates | 0 | Required for inclusion |
| Missing boroughs | 0 | Required for inclusion |
| Missing ZIP codes | 39,403 (0.79%) | Retained for non-ZIP analyses |
| Missing latitude/longitude | 74,847 each (1.50%) | Retained for non-coordinate analyses |
| Missing location type | 599,990 (12.00%) | Retained as missing category where needed |

Missing location fields were not imputed or used as a reason to remove otherwise valid requests. Every retained record still has a borough, so it remains useful for the principal geographic comparisons.

<details>
<summary><strong>Why were extreme response times not deleted?</strong></summary>

Resolution time is extremely right-skewed. The median request closed in 7.62 hours, but the 95th percentile was approximately 79 days and the maximum was approximately 1,251 days. The conventional IQR rule would label more than 851,000 records as outliers. That is too large and too systematic to treat automatically as erroneous data.

Some agencies and complaint categories genuinely operate over much longer timelines. The analysis therefore retained long cases, emphasized medians and percentiles, used a log-scaled distribution, and modeled `log1p(response_time_hours)`.

</details>

## Exploratory results

### 1. A small number of complaints create much of the workload

Illegal Parking was the largest category with 765,818 requests, or 15.32% of the extract. Noise - Residential followed with 472,774 requests, HEAT/HOT WATER with 365,047, Blocked Driveway with 260,550, and Noise - Street/Sidewalk with 230,027.

![Top NYC 311 complaint types](/Users/bhavyapatel/Desktop/problem3_word_count/data/output/milestone3_figures/01_top_complaint_types.png)

**Interpretation:** Transportation access, neighborhood noise, and housing conditions account for a substantial portion of reported service demand. Staffing and operational analysis should therefore consider complaint mix rather than only total citywide volume.

### 2. Reported request volume is geographically concentrated

| Borough | Requests | Share |
|---|---:|---:|
| Brooklyn | 1,553,634 | 31.07% |
| Queens | 1,214,635 | 24.29% |
| Manhattan | 1,042,970 | 20.86% |
| Bronx | 995,325 | 19.91% |
| Staten Island | 193,436 | 3.87% |

![Borough request share](/Users/bhavyapatel/Desktop/problem3_word_count/data/output/milestone3_figures/02_borough_request_share.png)

**Interpretation:** Brooklyn and Queens together account for more than half of the extract. These are raw request counts, not population-adjusted complaint rates, so they should not be interpreted as showing that residents of one borough are inherently more likely to complain.

### 3. Demand follows daily and monthly patterns

Hourly demand reached its minimum around 4:00 a.m. and peaked at 10:00 a.m. with 304,025 requests across the complete extract. Tuesday was the highest-volume weekday, while Saturday was the lowest. Monthly counts were generally stable across complete months, with June 2024 producing the largest complete-month count of 298,274.

![Hourly NYC 311 demand](/Users/bhavyapatel/Desktop/problem3_word_count/data/output/milestone3_figures/04_hourly_demand.png)

<details>
<summary><strong>View monthly and day-of-week charts</strong></summary>

![Monthly request trend](/Users/bhavyapatel/Desktop/problem3_word_count/data/output/milestone3_figures/03_monthly_request_trend.png)

![Day-of-week request volume](/Users/bhavyapatel/Desktop/problem3_word_count/data/output/milestone3_figures/09_day_of_week_requests.png)

July 2024 is a partial month because the capped extract stops on July 25. Its lower total must not be interpreted as a complete-month demand decline.

</details>

**Interpretation:** Demand is not evenly distributed through time. Operational planning may benefit from aligning capacity with predictable hourly and weekly demand, but the responsible complaint types should be examined before making staffing recommendations.

### 4. A typical request closes quickly, but a meaningful minority take months or years

| Statistic | Hours | Approximate days |
|---|---:|---:|
| 25th percentile | 0.79 | 0.03 |
| Median | 7.62 | 0.32 |
| 75th percentile | 96.07 | 4.00 |
| 95th percentile | 1,896.59 | 79.02 |
| 99th percentile | 10,038.08 | 418.25 |
| Maximum | 30,013.64 | 1,250.57 |

![Response-time distribution](/Users/bhavyapatel/Desktop/problem3_word_count/data/output/milestone3_figures/05_response_time_distribution.png)

**Interpretation:** A single average response time is misleading. Medians describe a typical request more honestly, while the 95th and 99th percentiles expose the long-running cases that matter operationally.

### 5. Raw borough response-time differences partly reflect complaint mix

| Borough | Median hours | Mean hours |
|---|---:|---:|
| Queens | 4.52 | 448.22 |
| Brooklyn | 5.48 | 464.31 |
| Manhattan | 11.62 | 474.40 |
| Bronx | 15.68 | 277.83 |
| Staten Island | 19.37 | 524.77 |

![Borough median resolution time](/Users/bhavyapatel/Desktop/problem3_word_count/data/output/milestone3_figures/06_borough_median_response.png)

The enormous difference between medians and means is caused by the long response-time tail. For example, Queens has a median of 4.52 hours but a mean of 448.22 hours.

Holding complaint type constant produces a more useful comparison. HEAT/HOT WATER remains much slower than parking and noise complaints in every borough, and some within-complaint borough differences remain.

![Complaint-specific borough response times](/Users/bhavyapatel/Desktop/problem3_word_count/data/output/milestone3_figures/10_complaint_borough_controlled_response.png)

**Interpretation:** Borough alone should not be treated as a performance score. Complaint and agency composition strongly influence a borough's overall resolution time.

<details>
<summary><strong>View the agency workload comparison</strong></summary>

![Agency workload versus response time](/Users/bhavyapatel/Desktop/problem3_word_count/data/output/milestone3_figures/07_agency_workload_vs_response.png)

NYPD handled 2,217,465 requests and HPD handled 1,082,250. Their response-time distributions are very different because they handle different services under different operating processes. Workload volume and response duration are separate concepts.

</details>

## Resolution-time model

### Evaluation design

The model uses a temporal split so that earlier requests predict later ones:

```text
All eligible training data       Validation             Test                 Excluded
Jan 2023 ───────── Apr 2024      May 2024               Jun 2024             Partial Jul 2024
4,194,279 records                277,530 records        298,274 records      229,917 records
```

The 4,194,279-row training population was used in full. Validation and test rows were not included in fitting. July was excluded because it is not a complete month.

### Target and predictors

The target is `log1p(response_time_hours)`. Predictors are limited to information available when a request is created:

- Agency
- Complaint type
- Borough
- Location type
- Submission channel
- Creation month
- Creation hour
- Day of week
- Weekend indicator

Closed date, resolution description, resolution-update date, response-time days, and other post-outcome information were excluded to prevent leakage.

### Full-data results

| Evaluation | Median error | MAE | Log RMSE | Log R² |
|---|---:|---:|---:|---:|
| May baseline | 8.37 hours | 395.13 hours | 2.52 | -0.024 |
| May full-data model | **3.35 hours** | **242.76 hours** | **1.11** | **0.800** |
| June baseline | 8.35 hours | 398.20 hours | 2.52 | -0.023 |
| June full-data model | **3.68 hours** | **258.68 hours** | **1.15** | **0.788** |

![Full-data model performance](/Users/bhavyapatel/Desktop/problem3_word_count/data/output/milestone4_figures/01_full_model_performance.png)

**What happened:** The model reduced the typical June prediction error from 8.35 hours to 3.68 hours, an improvement of approximately 56%. Log-scale R² increased from slightly below zero for the baseline to 0.788. Validation and test performance are similar, which provides some evidence that performance was stable across the two future months.

The MAE remains high because the hour-scale metric is dominated by a smaller number of requests that take months or years. The 3.68-hour median error describes typical performance, while the 258.68-hour MAE warns that the model is still unreliable for some long-duration cases.

### Performance is not equal across groups

| Borough | June requests | Median prediction error |
|---|---:|---:|
| Manhattan | 58,252 | 2.56 hours |
| Bronx | 58,973 | 3.33 hours |
| Brooklyn | 92,114 | 3.85 hours |
| Queens | 77,224 | 4.32 hours |
| Staten Island | 11,711 | 7.45 hours |

The model is especially accurate for high-volume, quickly resolved categories. Median error is 0.78 hour for Illegal Parking and 0.45 hour for Noise - Residential. Performance is much weaker for long-duration categories: median error is approximately 152 hours for UNSANITARY CONDITION and 275 hours for Damaged Tree.

<details>
<summary><strong>Why does this matter?</strong></summary>

An overall model score can hide important failures. The model may be suitable for estimating common parking or noise-request durations while being unsuitable for communicating reliable timelines for housing, tree, or other long-duration cases. A future operational tool should show uncertainty or category-specific performance instead of presenting every prediction with the same confidence.

</details>

## Final conclusions

### What the project demonstrates

1. **NYC 311 demand is concentrated.** Illegal Parking, noise, heat/hot water, and blocked-driveway complaints account for a large portion of the observed workload.
2. **Demand varies predictably over time.** Request volume has recognizable hourly, weekday, and monthly patterns that may help with operational planning.
3. **Resolution time is not well represented by an average.** Most requests close relatively quickly, but a meaningful long tail contains cases that remain active for months or years.
4. **Complaint mix matters.** Agency and borough comparisons are influenced by the services they handle. Raw averages should not be treated as simple performance rankings.
5. **Creation-time information has strong predictive value.** The full-data model substantially outperforms a median baseline on future-month validation and testing.
6. **The model is not equally reliable for all services.** Frequent, fast complaints are predicted much more accurately than slow housing, sanitation, and tree-related cases.

### Overall conclusion

The project successfully demonstrates a complete large-data workflow using API acquisition, chunked cleaning, Parquet storage, full-data validation, exploratory aggregation, visualization, and temporal predictive modeling. The main practical conclusion is that NYC 311 workload and resolution time are highly dependent on complaint type, responsible agency, location, and time. A prediction model can provide useful estimates for common requests, but it should not be presented as a universal service guarantee. Long-duration complaint categories require separate evaluation, improved features, or specialized models.

## Limitations

- The dataset includes only closed requests. Results do not describe requests that remained open when the source was queried.
- The five-million-row extract is chronological and capped, not a random sample of the complete two-year source population.
- July 2024 is incomplete and was excluded from model evaluation.
- Borough counts are not adjusted for population, land area, or access to 311.
- Observed resolution time may reflect administrative closure rules as well as actual work duration.
- The current model uses category encodings and one gradient-boosting approach. It should be compared with at least one additional model.
- Long-duration categories remain difficult to predict and should not receive overconfident point estimates.
- The analysis identifies associations and predictive patterns, not causal effects.

## Recommended next improvements

1. Compare the current model with CatBoost, LightGBM, or a Spark ML alternative that handles categorical interactions differently.
2. Add target-capping or winsorization as a documented sensitivity analysis while keeping the uncapped model as the primary result.
3. Add agency–complaint and borough–complaint interaction features.
4. Produce prediction intervals or category-specific uncertainty ranges.
5. Investigate slow categories with separate specialized models.
6. Evaluate later complete months if a newer consistent extract is acquired.
7. If population data is added, calculate borough request rates in addition to raw counts.

## Reproduce or inspect the work

### Primary files

- [`MILESTONE3_SUBMISSION_REPORT.md`](MILESTONE3_SUBMISSION_REPORT.md): full milestone report draft
- [`milestone3_eda.py`](milestone3_eda.py): full-data quality audit, EDA tables, and figures
- [`model_resolution_time_full.py`](model_resolution_time_full.py): full-population temporal model
- [`requirements.txt`](requirements.txt): direct Python dependencies

### Generated results

- [`data/output/milestone3_figures/`](data/output/milestone3_figures/): EDA figures
- [`data/output/milestone3_tables/`](data/output/milestone3_tables/): missingness, quality, and grouped tables
- [`data/output/milestone4_full_model/full_model_metrics.json`](data/output/milestone4_full_model/full_model_metrics.json): complete model metrics
- [`data/output/milestone4_full_model/test_by_borough.csv`](data/output/milestone4_full_model/test_by_borough.csv): borough test performance
- [`data/output/milestone4_full_model/test_by_top_agency.csv`](data/output/milestone4_full_model/test_by_top_agency.csv): agency test performance
- [`data/output/milestone4_full_model/test_by_top_complaint.csv`](data/output/milestone4_full_model/test_by_top_complaint.csv): complaint test performance

### Run locally

```bash
source venv/bin/activate
python milestone3_eda.py
python model_resolution_time_full.py
```

---

**Short takeaway:** NYC 311 service demand is concentrated and highly structured, and the model can predict typical resolution time much better than a simple baseline. However, long-duration cases remain difficult, so model outputs should be interpreted by complaint type and accompanied by uncertainty rather than treated as guaranteed closure times.
