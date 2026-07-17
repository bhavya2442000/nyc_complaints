# GBA 6430 Project Milestone 3: Exploratory Data Analysis and Data Cleaning

| Project information | Details |
|---|---|
| Project title | Large-Scale Analysis of NYC 311 Service Requests |
| Group members | Asli Kurt, Bhavya Patel, and Hyeri Jeong |
| Instructor | Professor He Zhang |
| Course | GBA 6430 Big Data Technology in Business |

## 1. Dataset Status and Description

This project analyzes a large extract from NYC Open Data's *311 Service Requests from 2020 to Present* dataset. NYC 311 is the city's non-emergency reporting system, through which residents report issues such as illegal parking, noise, housing conditions, sanitation problems, street damage, and other service needs. Each record contains a service-request identifier, creation and closure timestamps, responsible agency, complaint type, location information, submission channel, and resolution information. The purpose of the project is to build a reproducible large-data workflow and use it to describe city-service demand, agency workload, and resolution-time patterns.

The current analytical dataset contains exactly 5,000,000 closed requests and 34 columns stored in 100 Snappy-compressed Parquet files. The files occupy 349,225,226 bytes, or approximately 333 MiB, on disk. The source records were created between January 1, 2023 at 12:00 a.m. and July 25, 2024 at 2:21 p.m. Closure dates extend through June 16, 2026 because some requests created during the extraction period remained open for a long time before eventually being closed. The project uses the full five-million-row local extract for data validation, descriptive aggregation, and exploratory analysis. It is not a small analytical sample.

**Table 1. Analytical dataset summary**

| Dataset characteristic | Observed value |
|---|---:|
| Retained records | 5,000,000 |
| Columns | 34 |
| Parquet part files | 100 |
| Compressed storage size | 349,225,226 bytes (about 333 MiB) |
| Distinct service-request keys | 5,000,000 |
| Earliest creation timestamp | January 1, 2023, 12:00 a.m. |
| Latest creation timestamp | July 25, 2024, 2:21 p.m. |
| Earliest closure timestamp | January 1, 2023, 12:13 a.m. |
| Latest closure timestamp | June 16, 2026, 2:50 p.m. |
| Extract type | Capped, chronologically ordered extract |

The scope is slightly different from what was described in Milestone 2. The acquisition program specified a source window from January 1, 2023 through December 31, 2024, but it also stopped once 5,000,000 cleaned records had been saved. Because records were requested in ascending order by creation date and unique key, the cap was reached on July 25, 2024. Therefore, the local data should be described as a capped and chronologically ordered five-million-record extract, rather than the complete population for 2023 and 2024 or a random sample.

The data was acquired from Socrata dataset `erm2-nwe9` using a Python program with paginated HTTP requests. The exact server-side filter required status to equal Closed, created and closed timestamps to be present, the closed timestamp to be greater than or equal to the created timestamp, borough to be present and not Unspecified, and creation time to fall from `2023-01-01T00:00:00` inclusive through `2025-01-01T00:00:00` exclusive. The query selected 24 source variables, ordered the results by `created_date, unique_key`, and requested pages of 50,000 rows. The local program then cleaned and validated every page and stored the resulting records as Parquet files. This workflow reduced transfer volume through server-side filtering while preserving a columnar, schema-aware format for large-scale analysis.

The project is implemented with Python, PyArrow, pandas, PySpark, Matplotlib, Seaborn, and scikit-learn. The full workflow—including loading, cleaning, aggregation, visualization, and modeling—runs reproducibly against the local Parquet dataset. Small CSV summary tables provide efficient inputs for reporting and visualization.

## 2. Key Variables and Business Question

The main business question is how NYC 311 request demand and resolution performance differ across complaint categories, agencies, boroughs, and time periods. The descriptive portion of the analysis asks which complaints create the greatest workload, where request volume is concentrated, when residents submit requests, which complaint categories remain unresolved the longest, and whether agencies or boroughs show different typical resolution times. These questions are operationally relevant because they can help identify high-demand services, scheduling patterns, and categories in which long-running cases deserve closer investigation. The analysis is descriptive and does not claim that a borough, complaint type, or agency causes a request to close more quickly or slowly.

The main outcome variable is resolution time, defined as the difference between `closed_date` and `created_date`. It is represented in hours and days. Request count is a second important outcome for workload and demand analysis. Major explanatory variables include complaint type, descriptor, agency, borough, location type, ZIP code, latitude and longitude, submission channel, creation month, creation hour, day of week, weekend status, and season. Complaint type and agency connect requests to the kind of service and operational unit involved, while geography and time fields describe where and when demand occurred.

For Milestone 4, the prediction task is to estimate resolution time from information that would be known when a request is created. The proposed regression target is `log1p(response_time_hours)`, which reduces the influence of the extreme right tail while retaining all nonnegative cases. Leakage-producing variables such as closed date, resolution description, resolution-action date, and response-time days will not be used as predictors. Due date will also be excluded unless the group verifies that it is consistently assigned at creation and would be available at the exact time a prediction is made.

## 3. Data Cleaning and Preprocessing

The acquisition program applies both server-side and local cleaning rules. Text columns are trimmed to remove leading or trailing whitespace. Creation, closure, due, and resolution-update values are parsed as timestamps, with invalid values coerced to missing. Latitude and longitude are converted to numeric values, ZIP codes are normalized by extracting the first valid five digits, borough labels are converted to uppercase, and status is converted to title case. The local program then retains only Closed records with valid created and closed timestamps, nonnegative time intervals, and specified boroughs. Duplicate service requests are removed within each download page based on `unique_key`. After validation, the program derives resolution hours, resolution days, creation year, month, day, hour, day name, weekend status, and season.

Table 2 states exactly what was checked or changed and why. The cleaning strategy preserves valid analytical records whenever possible. For example, a request with a missing ZIP code remains useful for complaint, agency, borough, and time analysis, so it is not removed from the master dataset. In contrast, a missing creation date would make resolution time impossible to calculate and was therefore excluded through the source filter and repeated local validation.

**Table 2. Cleaning and preprocessing decisions**

| Data issue | Check or transformation performed | Reason and final treatment |
|---|---|---|
| Missing created or closed date | Required both dates in the API filter; parsed locally with invalid values coerced to missing; reapplied nonmissing checks | Resolution time cannot be calculated without both timestamps. No retained rows are missing either date. |
| Wrong timestamp type | Parsed creation, closure, due, and resolution-update fields as timestamp values | Enables valid ordering, duration calculation, temporal grouping, and temporal modeling. |
| Closed date before created date | Required `closed_date >= created_date` on the server and locally | Prevents impossible negative durations. The final audit found zero negative response times. |
| Incorrect request status | Required `status = 'Closed'`, trimmed text, and standardized capitalization | The outcome requires observed closure. All 5,000,000 retained statuses equal Closed. |
| Missing or inconsistent borough | Required a present borough other than Unspecified and converted labels to uppercase | Supports consistent five-borough grouping. The final data has exactly the five expected borough categories and no missing borough. |
| Duplicate service keys | Removed duplicate `unique_key` values within each page and performed a second dataset-wide audit | Prevents counting the same service request more than once. The final audit found zero duplicate keys. |
| Whitespace and category formatting | Trimmed text fields; standardized status and borough case | Prevents logically identical categories from being split by spaces or capitalization. Original complaint labels were otherwise preserved to avoid inventing categories. |
| ZIP-code formatting | Extracted the first valid five-digit sequence and retained the result as text | Preserves leading zeros and handles ZIP+4 or imported text. Missing ZIPs remain missing rather than being imputed. |
| Wrong coordinate type | Coerced latitude and longitude to numeric values | Allows later spatial analysis. Failed conversions become missing and are excluded only from coordinate-dependent work. |
| Missing location details | Measured missingness for ZIP, latitude, longitude, city, location type, and other fields | Records remain in non-geographic analyses because borough is complete. No location values were imputed. |
| Extreme resolution time | Examined quantiles, the IQR fence, one-year threshold, and maximum | Long durations are common and may be genuine. They were retained; medians/percentiles and a log target reduce distortion. |
| Free-text encoding | Preserved source descriptions; observed occasional mojibake punctuation in resolution text | Free text is not used in the current model. Encoding normalization should be added only if text analysis is introduced. |
| Derived analytical variables | Calculated response hours/days and creation year, month, day, hour, weekday, weekend, and season | Creates reproducible fields for trends, group comparisons, and Milestone 4 prediction. |
| Join or merge problems | No external tables were joined for Milestone 3 | Therefore, unmatched keys, duplicate join expansion, and inconsistent join grain are not current issues. Any future population join must be separately audited. |

A dataset-wide audit was performed over all 100 Parquet files rather than relying only on page-level checks. All 5,000,000 records have a unique key, valid created date, valid closed date, agency, complaint type, borough, status, and calculated response time. The audit found 5,000,000 distinct keys and no duplicate service keys across files. All statuses equal Closed and no response time is negative. This confirms that the main analytical fields satisfy the project's required validity rules.

Location information is useful but not complete. ZIP code is missing for 39,403 records, equal to 0.79% of the dataset. Latitude and longitude are each missing for 74,847 records, equal to 1.50%. These records remain usable for non-geographic analyses because borough is complete by design. They should be excluded only from analyses that require the missing geographic field; they should not be dropped from the full project without a specific analytical reason. The missingness table generated by the reproducible analysis script documents null counts and percentages for all 34 columns.

**Table 3. Fields with observed missing values**

| Field | Missing records | Missing percent | Treatment in current analysis |
|---|---:|---:|---|
| Due date | 4,977,149 | 99.54% | Not used as an analytical or predictive feature |
| Additional details | 3,036,329 | 60.73% | Retained as source text; not used in the current EDA or model |
| Location type | 599,990 | 12.00% | Missing category retained; rows are not removed |
| BBL | 554,658 | 11.09% | Not used in current analysis |
| City | 233,073 | 4.66% | Borough is used for the main geographic comparison |
| Descriptor | 124,469 | 2.49% | Original field retained; not used in the initial full-data model |
| Council district | 92,625 | 1.85% | Excluded only from district-level work |
| Latitude | 74,847 | 1.50% | Excluded only from coordinate-dependent work |
| Longitude | 74,847 | 1.50% | Excluded only from coordinate-dependent work |
| Resolution description | 52,736 | 1.05% | Not used as a predictor because it is post-outcome information |
| Incident ZIP | 39,403 | 0.79% | Missing values retained; no ZIP imputation |
| Resolution update timestamp | 662 | 0.01% | Not used as a predictor because it is post-outcome information |

All remaining 22 fields have zero missing values in the final Parquet dataset. This includes the unique key, created and closed dates, agency, complaint type, borough, status, response-time measures, and every derived calendar field used in the core analysis.

![Location data completeness](/Users/bhavyapatel/Desktop/problem3_word_count/data/output/milestone3_figures/08_location_completeness.png)

Resolution time is the most significant data-quality and modeling issue. The minimum is zero hours, the median is 7.62 hours, the 75th percentile is 96.07 hours, the 95th percentile is 1,896.59 hours or approximately 79 days, and the 99th percentile is 10,038.08 hours or approximately 418 days. The maximum is 30,013.64 hours, approximately 1,251 days. Using the conventional 1.5-interquartile-range rule produces an upper fence of 238.99 hours and flags 851,246 records, or 17.02%, while 64,572 records, or 1.29%, exceed one year. The very large number of flagged records indicates that the tail is a structural feature of the service system rather than a small collection of obvious errors. Long cases will therefore not be silently deleted. The descriptive analysis emphasizes medians and percentiles, and the proposed model uses a log-transformed target with an additional sensitivity analysis comparing full and capped target distributions.

**Table 4. Summary statistics for response time**

| Statistic | Hours | Approximate days |
|---|---:|---:|
| Minimum | 0.00 | 0.00 |
| 25th percentile | 0.79 | 0.03 |
| Median | 7.62 | 0.32 |
| 75th percentile | 96.07 | 4.00 |
| 95th percentile | 1,896.59 | 79.02 |
| 99th percentile | 10,038.08 | 418.25 |
| Maximum | 30,013.64 | 1,250.57 |
| IQR upper fence | 238.99 | 9.96 |

The mean is not used as the main citywide summary because it is pulled sharply upward by extreme durations. The distribution figure and the large separation between the median, 95th percentile, and maximum provide direct evidence for reporting robust statistics and using a log-transformed modeling target.

![Response-time distribution](/Users/bhavyapatel/Desktop/problem3_word_count/data/output/milestone3_figures/05_response_time_distribution.png)

The main eligibility rules were applied by the API before download and repeated locally during chunk processing. The final cleaned dataset contains 5,000,000 verified records. Historical rule-level removal counts were not retained, so the report documents the exact filters and reports only counts that can be verified from the final data.

## 4. Exploratory Data Analysis

The EDA was designed around the project's two main outcomes: request volume as a measure of workload and resolution time as a measure of service duration. Frequency tables were calculated for complaint type, borough, agency, creation month, creation hour, day of week, and submission channel. Distribution statistics were calculated for response time. Group comparisons examined resolution time by borough, agency, complaint type, and complaint-within-borough. Time-series summaries examined monthly, hourly, and weekly demand. The analysis used all five million retained records rather than a charting sample.

Traditional Pearson correlations are not emphasized because the most important predictors—complaint type, agency, borough, location type, and submission channel—are categorical, while response time is extremely skewed. Arbitrarily assigning numbers to categories and correlating those codes with response time would be misleading. Grouped medians, upper percentiles, controlled complaint-by-borough comparisons, and the Milestone 4 predictive evaluation are more appropriate for the project questions. A formal association analysis can later add effect sizes or model-based feature importance without pretending that category codes are continuous measurements.

Complaint volume is highly concentrated. Illegal Parking is the largest category with 765,818 requests, representing 15.32% of the five-million-record extract. Noise - Residential follows with 472,774 requests, and HEAT/HOT WATER has 365,047. Blocked Driveway and Noise - Street/Sidewalk account for 260,550 and 230,027 requests, respectively. These categories show that transportation access, noise, and housing services create a substantial share of reported demand. This concentration also means that citywide averages can be strongly influenced by the operational behavior of a small number of high-volume complaint categories.

**Table 5. Five most frequent complaint types**

| Complaint type | Requests | Percent of extract |
|---|---:|---:|
| Illegal Parking | 765,818 | 15.32% |
| Noise - Residential | 472,774 | 9.46% |
| HEAT/HOT WATER | 365,047 | 7.30% |
| Blocked Driveway | 260,550 | 5.21% |
| Noise - Street/Sidewalk | 230,027 | 4.60% |

![Top complaint types](/Users/bhavyapatel/Desktop/problem3_word_count/data/output/milestone3_figures/01_top_complaint_types.png)

Request volume also differs by borough. Brooklyn contains 1,553,634 requests, or 31.07% of the extract. Queens contains 1,214,635 requests, or 24.29%, followed by Manhattan with 1,042,970 or 20.86%, the Bronx with 995,325 or 19.91%, and Staten Island with 193,436 or 3.87%. These are counts of reported requests, not per-capita complaint rates. A population-adjusted comparison would require joining an external population dataset and is outside the present milestone unless the group decides to add that data.

**Table 6. Request frequency by borough**

| Borough | Requests | Percent of extract |
|---|---:|---:|
| Brooklyn | 1,553,634 | 31.07% |
| Queens | 1,214,635 | 24.29% |
| Manhattan | 1,042,970 | 20.86% |
| Bronx | 995,325 | 19.91% |
| Staten Island | 193,436 | 3.87% |

![Borough request shares](/Users/bhavyapatel/Desktop/problem3_word_count/data/output/milestone3_figures/02_borough_request_share.png)

The monthly series is relatively stable across complete months, generally ranging from approximately 220,000 to 298,000 requests. June 2024 is the highest complete month in the extract with 298,274 requests, while February 2023 is the lowest with 220,456. July 2024 contains 229,917 records but is incomplete because the capped extract ends during the afternoon of July 25. It must not be interpreted as a full-month decline. The time series is also affected by the composition of closed records because the project intentionally excludes requests that were not closed when the source was queried.

![Monthly request trend](/Users/bhavyapatel/Desktop/problem3_word_count/data/output/milestone3_figures/03_monthly_request_trend.png)

Hourly demand has a clear daily cycle. Activity reaches its minimum around 4:00 a.m., with 55,967 requests, increases rapidly after 6:00 a.m., and reaches its highest level at 10:00 a.m. with 304,025 requests. Volume remains comparatively high through the afternoon and increases again in the late evening, which may reflect differences in the mix of daytime administrative requests and evening noise or neighborhood complaints. Tuesday has the largest day-of-week count at 762,513, while Saturday has the smallest at 636,473.

**Table 7. Day-of-week frequency**

| Day | Requests | Percent of extract |
|---|---:|---:|
| Monday | 750,169 | 15.00% |
| Tuesday | 762,513 | 15.25% |
| Wednesday | 749,258 | 14.99% |
| Thursday | 730,278 | 14.61% |
| Friday | 717,673 | 14.35% |
| Saturday | 636,473 | 12.73% |
| Sunday | 653,636 | 13.07% |

![Hourly demand](/Users/bhavyapatel/Desktop/problem3_word_count/data/output/milestone3_figures/04_hourly_demand.png)

![Day-of-week demand](/Users/bhavyapatel/Desktop/problem3_word_count/data/output/milestone3_figures/09_day_of_week_requests.png)

Agency workload is similarly concentrated. NYPD handled 2,217,465 requests, equal to 44.35% of the extract, and the Department of Housing Preservation and Development handled 1,082,250, equal to 21.65%. However, workload should not be interpreted as a direct measure of performance. Agencies handle different kinds of requests and operate under different closure rules. NYPD's median response time is approximately 0.81 hours, while HPD's is approximately 101.09 hours. The Department of Parks and Recreation and Department of Buildings have much longer median times for their particular case mixes. These differences motivate complaint- and agency-aware models rather than a single unadjusted comparison.

![Agency workload and resolution time](/Users/bhavyapatel/Desktop/problem3_word_count/data/output/milestone3_figures/07_agency_workload_vs_response.png)

Unadjusted median resolution time also varies by borough. Queens has the lowest median at 4.52 hours and Brooklyn follows at 5.48 hours. Manhattan's median is 11.62 hours, the Bronx is 15.68 hours, and Staten Island is 19.37 hours. Borough averages range from approximately 278 to 525 hours and are dramatically larger than medians, providing additional evidence that arithmetic averages are not representative of a typical request.

**Table 8. Resolution-time comparison by borough**

| Borough | Requests | Median hours | Mean hours | Median days | Mean days |
|---|---:|---:|---:|---:|---:|
| Queens | 1,214,635 | 4.52 | 448.22 | 0.19 | 18.68 |
| Brooklyn | 1,553,634 | 5.48 | 464.31 | 0.23 | 19.35 |
| Manhattan | 1,042,970 | 11.62 | 474.40 | 0.48 | 19.77 |
| Bronx | 995,325 | 15.68 | 277.83 | 0.65 | 11.58 |
| Staten Island | 193,436 | 19.37 | 524.77 | 0.81 | 21.87 |

The mean-median gap is especially important. For example, Queens has a median of only 4.52 hours but a mean of 448.22 hours. This is not a typographical error; a relatively small group of very long cases increases the mean. Consequently, the borough chart uses medians and the narrative reports means only to demonstrate the skew.

![Borough median response time](/Users/bhavyapatel/Desktop/problem3_word_count/data/output/milestone3_figures/06_borough_median_response.png)

The borough differences partly reflect complaint mix, so an additional controlled descriptive comparison was produced for the five highest-volume complaint types. Within Illegal Parking, median response ranges from approximately 0.5 hour in Manhattan to 1.8 hours in the Bronx. Noise - Residential medians range from approximately 0.5 to 0.9 hour. HEAT/HOT WATER is much slower in every borough, with medians of about 31.0 hours in the Bronx, 34.2 in Brooklyn and Queens, and 44.2 in Manhattan and Staten Island. This comparison shows that complaint type is a major source of resolution-time variation and that some borough differences remain even after holding the broad complaint category constant. More detailed modeling is required before attributing those differences to operational performance.

**Table 9. Median response hours within selected complaint types**

| Complaint type | Brooklyn | Queens | Manhattan | Bronx | Staten Island |
|---|---:|---:|---:|---:|---:|
| Illegal Parking | 0.94 | 1.74 | 0.54 | 1.80 | 0.88 |
| Noise - Residential | 0.58 | 0.78 | 0.51 | 0.91 | 0.63 |
| HEAT/HOT WATER | 34.17 | 34.17 | 44.17 | 31.00 | 44.24 |
| Blocked Driveway | 1.05 | 1.69 | 0.59 | 2.05 | 0.91 |
| Noise - Street/Sidewalk | 0.52 | 0.61 | 0.43 | 0.76 | 0.56 |

![Complaint-specific borough medians](/Users/bhavyapatel/Desktop/problem3_word_count/data/output/milestone3_figures/10_complaint_borough_controlled_response.png)

## 5. Preliminary Findings

The preliminary analysis produces five main findings. First, request demand is concentrated in a small set of categories, especially Illegal Parking, residential noise, and heat or hot-water problems. Second, Brooklyn and Queens together account for more than half of the extract's reported requests, although these raw totals should not be interpreted as population-adjusted complaint rates. Third, demand follows a strong daily cycle, with the highest hourly volume in the late morning and the lowest volume before dawn. Fourth, the resolution-time distribution is extremely right-skewed, making the median and upper percentiles more informative than the mean. Fifth, raw borough and agency comparisons are heavily affected by complaint mix: HEAT/HOT WATER requests take much longer than police-related noise and parking cases across every borough examined.

These results are operationally useful because they identify the categories and periods that generate the greatest workload and demonstrate why one overall response-time average is not a fair performance measure. They also clarify the modeling task for Milestone 4. A useful model must account for complaint type, responsible agency, time, and location, and it must handle the long tail of response duration. The findings remain descriptive. The data records reported service requests rather than all underlying city problems, and reporting behavior, access to 311, agency definitions, and administrative closure practices can all affect the observed patterns.

## 6. Preparation for Milestone 4: Modeling and Evaluation

Milestone 4 treats response-time prediction as a supervised regression problem. The primary target is `log1p(response_time_hours)`, while model results are transformed back to hours and days for business interpretation. Features known at creation include agency, complaint type, borough, location type, submission channel, creation month, hour, day of week, and weekend status. Post-resolution variables are excluded to prevent target leakage.

The evaluation design uses time rather than random splitting. Requests from earlier periods form the training set and later complete months form validation and test sets. This more closely represents the real task of using past requests to predict future ones and reduces the risk that changing operational conditions are mixed randomly across every split. The completed full-data experiment trains on all 4,194,279 eligible records created before May 1, 2024, validates on all 277,530 requests created in May 2024, and tests on all 298,274 requests created in June 2024. No training sample is used. The remaining 229,917 July records are excluded because July is only a partial month in the capped extract.

A median-only baseline and a histogram-based gradient boosting regression model were fitted and evaluated. The baseline predicts the median log-resolution time from the complete training population. On the untouched June 2024 test set, the baseline produced a median absolute error of 8.35 hours, mean absolute error of 398.20 hours, log-target RMSE of 2.52, and log-scale R-squared of -0.023. The full-training model reduced median absolute error to 3.68 hours and mean absolute error to 258.68 hours, with a log-target RMSE of 1.15 and log-scale R-squared of 0.788. Validation results were similar: the model achieved a 3.35-hour median absolute error and 0.800 log-scale R-squared in May. The full run used 300 boosting iterations and completed locally in approximately 1.24 minutes after data loading and feature preparation.

**Table 10. Full-data model evaluation**

| Data period and method | Records | Median absolute error (hours) | MAE (hours) | Log RMSE | Log-scale R² |
|---|---:|---:|---:|---:|---:|
| May validation - median baseline | 277,530 | 8.37 | 395.13 | 2.52 | -0.024 |
| May validation - full-data model | 277,530 | 3.35 | 242.76 | 1.11 | 0.800 |
| June test - median baseline | 298,274 | 8.35 | 398.20 | 2.52 | -0.023 |
| June test - full-data model | 298,274 | 3.68 | 258.68 | 1.15 | 0.788 |

![Full-data model performance](/Users/bhavyapatel/Desktop/problem3_word_count/data/output/milestone4_figures/01_full_model_performance.png)

Subgroup results reveal that accuracy is not uniform. On the June test set, median absolute error is 2.56 hours in Manhattan, 3.33 in the Bronx, 3.85 in Brooklyn, 4.32 in Queens, and 7.45 in Staten Island. The model is highly accurate for frequent, quickly resolved categories such as Illegal Parking and Noise - Residential, but errors remain large for long-duration housing, sanitation, and tree-related categories. For example, median absolute error is 0.78 hour for Illegal Parking but 152.22 hours for UNSANITARY CONDITION and 274.90 hours for Damaged Tree. These findings demonstrate the importance of subgroup reporting and comparison models in the final interpretation.

Model evaluation uses MAE in hours, median absolute error in hours, RMSE on the log-transformed target, and log-scale R-squared. Performance is also reported by major borough, agency, and complaint category to identify segments in which the model is systematically less accurate. Long cases are retained in the primary analysis rather than removed without disclosure. The interpretation describes prediction quality and important associations without claiming that a feature causes longer or shorter resolution.

## 7. Reproducibility

The project can be reproduced from the repository root. `download_nyc311_to_parquet.py` contains the API acquisition and chunk-cleaning logic. `check_nyc311_parquet.py` provides a PySpark schema and validation check. `milestone3_eda.py` scans all five million rows, writes the full quality audit and missingness tables, and regenerates all report figures. `model_resolution_time_full.py` runs the full-population temporal baseline and model. Direct Python dependencies are listed in `requirements.txt`. Generated Milestone 3 figures are stored under `data/output/milestone3_figures`, full-model metrics and subgroup tables are stored under `data/output/milestone4_full_model`, and the model comparison figure is stored under `data/output/milestone4_figures`.

The analysis can be rerun with the following commands after activating the project environment:

```bash
python milestone3_eda.py
python model_resolution_time_full.py
```

## 8. Conclusion

The Milestone 3 analysis confirms that the cleaned five-million-record dataset is suitable for large-scale descriptive analysis and predictive modeling. Request volume is concentrated in a limited number of complaint categories and varies meaningfully by borough and time. Resolution time is extremely right-skewed, making medians and upper percentiles more informative than averages. The temporal modeling results demonstrate that creation-time information contains substantial predictive value, while subgroup results show that long-duration housing, sanitation, and tree-related cases remain more difficult than common parking and noise complaints. These findings establish a clear foundation for model comparison, interpretation, and uncertainty-aware reporting.

## References

NYC Open Data. *311 Service Requests from 2020 to Present*. Dataset `erm2-nwe9`. https://data.cityofnewyork.us/
