"""Reproducible Milestone 3 audit, EDA tables, and report-ready figures.

Run from the repository root:
    ./venv/bin/python scripts/analysis/milestone3_eda.py
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import seaborn as sns


ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "data/processed/nyc_311_closed_parquet"
TABLE_DIR = ROOT / "data/output/milestone3_tables"
FIGURE_DIR = ROOT / "data/output/milestone3_figures"
EXISTING_DIR = ROOT / "data/output/dashboard_uploads"
BOROUGH_ORDER = ["BROOKLYN", "QUEENS", "MANHATTAN", "BRONX", "STATEN ISLAND"]
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
NAVY = "#15324B"
BLUE = "#2878B5"
TEAL = "#2A9D8F"
GOLD = "#E9A23B"
CORAL = "#E76F51"
LIGHT = "#DCE8F2"


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 220,
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.titlesize": 17,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def finish(fig: plt.Figure, filename: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / filename, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def add_bar_labels(ax, values, horizontal=False, percent=False) -> None:
    maximum = max(values)
    for patch, value in zip(ax.patches, values):
        label = f"{value:.1f}%" if percent else f"{int(value):,}"
        if horizontal:
            ax.text(value + maximum * 0.012, patch.get_y() + patch.get_height() / 2, label,
                    va="center", fontsize=9, color=NAVY)
        else:
            ax.text(patch.get_x() + patch.get_width() / 2, value + maximum * 0.018, label,
                    ha="center", fontsize=9, color=NAVY)


def scan_quality(dataset: ds.Dataset) -> tuple[dict, pd.DataFrame, np.ndarray, Counter, Counter]:
    columns = dataset.schema.names
    missing = Counter()
    unique_keys: set[str] = set()
    duplicate_count = 0
    responses: list[np.ndarray] = []
    day_counts: Counter = Counter()
    channel_counts: Counter = Counter()
    rows = 0
    min_created = max_created = min_closed = max_closed = None

    scan_cols = columns
    for batch in dataset.scanner(columns=scan_cols, batch_size=131_072).to_batches():
        rows += batch.num_rows
        for name in columns:
            missing[name] += batch.column(name).null_count

        for key in batch.column("unique_key").to_pylist():
            if key in unique_keys:
                duplicate_count += 1
            else:
                unique_keys.add(key)

        response = batch.column("response_time_hours").to_numpy(zero_copy_only=False)
        responses.append(response[np.isfinite(response)])
        day_counts.update(v for v in batch.column("created_day_of_week").to_pylist() if v)
        channel_counts.update(v for v in batch.column("open_data_channel_type").to_pylist() if v)

        created = batch.column("created_date")
        closed = batch.column("closed_date")
        batch_min_created, batch_max_created = pc.min(created).as_py(), pc.max(created).as_py()
        batch_min_closed, batch_max_closed = pc.min(closed).as_py(), pc.max(closed).as_py()
        min_created = batch_min_created if min_created is None else min(min_created, batch_min_created)
        max_created = batch_max_created if max_created is None else max(max_created, batch_max_created)
        min_closed = batch_min_closed if min_closed is None else min(min_closed, batch_min_closed)
        max_closed = batch_max_closed if max_closed is None else max(max_closed, batch_max_closed)

    response = np.concatenate(responses)
    q1, median, q3, p95, p99, p999 = np.quantile(response, [.25, .5, .75, .95, .99, .999])
    upper_fence = q3 + 1.5 * (q3 - q1)
    file_bytes = sum(Path(file).stat().st_size for file in dataset.files)
    audit = {
        "audit_date": "2026-07-16",
        "rows": rows,
        "columns": len(columns),
        "parquet_files": len(dataset.files),
        "compressed_bytes": file_bytes,
        "distinct_unique_keys": len(unique_keys),
        "duplicate_rows_by_unique_key": duplicate_count,
        "created_date_min": str(min_created),
        "created_date_max": str(max_created),
        "closed_date_min": str(min_closed),
        "closed_date_max": str(max_closed),
        "response_time_hours": {
            "minimum": float(response.min()),
            "q1": float(q1),
            "median": float(median),
            "q3": float(q3),
            "p95": float(p95),
            "p99": float(p99),
            "p999": float(p999),
            "maximum": float(response.max()),
            "iqr_upper_fence": float(upper_fence),
            "above_iqr_upper_fence": int((response > upper_fence).sum()),
            "above_365_days": int((response > 8_760).sum()),
            "negative": int((response < 0).sum()),
        },
    }
    missing_table = pd.DataFrame(
        {
            "column": columns,
            "missing_count": [missing[c] for c in columns],
            "missing_percent": [100 * missing[c] / rows for c in columns],
        }
    ).sort_values(["missing_percent", "column"], ascending=[False, True])
    return audit, missing_table, response, day_counts, channel_counts


def controlled_borough_comparison(dataset: ds.Dataset, complaints: list[str]) -> pd.DataFrame:
    values: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    scanner = dataset.scanner(
        columns=["complaint_type", "borough", "response_time_hours"],
        filter=ds.field("complaint_type").isin(complaints),
        batch_size=131_072,
    )
    for batch in scanner.to_batches():
        frame = batch.to_pandas()
        for (complaint, borough), group in frame.groupby(["complaint_type", "borough"], observed=True):
            values[(complaint, borough)].append(group["response_time_hours"].to_numpy())
    rows = []
    for (complaint, borough), chunks in values.items():
        joined = np.concatenate(chunks)
        rows.append(
            {
                "complaint_type": complaint,
                "borough": borough,
                "request_count": len(joined),
                "median_response_hours": float(np.median(joined)),
                "p95_response_hours": float(np.quantile(joined, .95)),
            }
        )
    return pd.DataFrame(rows)


def create_figures(dataset: ds.Dataset, response: np.ndarray, missing: pd.DataFrame,
                   day_counts: Counter, channel_counts: Counter) -> None:
    top = pd.read_csv(EXISTING_DIR / "top_complaints.csv").head(10).sort_values("request_count")
    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    ax.barh(top["complaint_type"], top["request_count"], color=BLUE)
    add_bar_labels(ax, top["request_count"], horizontal=True)
    ax.set(title="Illegal parking dominates NYC 311 request volume", xlabel="Requests", ylabel="")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x/1_000_000:.1f}M")
    ax.grid(axis="y", visible=False)
    finish(fig, "01_top_complaint_types.png")

    borough = pd.read_csv(EXISTING_DIR / "borough_counts.csv")
    borough["share"] = 100 * borough["request_count"] / borough["request_count"].sum()
    borough = borough.set_index("borough").loc[BOROUGH_ORDER].reset_index()
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    ax.bar(borough["borough"].str.title(), borough["share"], color=[BLUE, TEAL, NAVY, CORAL, GOLD])
    add_bar_labels(ax, borough["share"], percent=True)
    ax.set(title="Brooklyn accounts for nearly one-third of the extract", ylabel="Share of requests (%)", xlabel="")
    ax.set_ylim(0, borough["share"].max() * 1.18)
    ax.grid(axis="x", visible=False)
    finish(fig, "02_borough_request_share.png")

    monthly = pd.read_csv(EXISTING_DIR / "monthly_counts.csv")
    monthly["month"] = pd.to_datetime(dict(year=monthly.created_year, month=monthly.created_month, day=1))
    fig, ax = plt.subplots(figsize=(11, 5.4))
    ax.plot(monthly["month"], monthly["request_count"], color=BLUE, linewidth=2.7, marker="o", markersize=4)
    ax.fill_between(monthly["month"], monthly["request_count"], color=BLUE, alpha=.10)
    ax.annotate("Partial month\n(extract ends Jul 25)", xy=(monthly.iloc[-1]["month"], monthly.iloc[-1]["request_count"]),
                xytext=(-105, -45), textcoords="offset points", arrowprops={"arrowstyle": "->", "color": CORAL},
                color=CORAL, fontsize=9)
    ax.set(title="Monthly demand is stable until the capped final month", ylabel="Requests", xlabel="Created month")
    ax.yaxis.set_major_formatter(lambda x, _: f"{x/1000:.0f}K")
    finish(fig, "03_monthly_request_trend.png")

    hourly = pd.read_csv(EXISTING_DIR / "hourly_counts.csv").sort_values("created_hour")
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.plot(hourly["created_hour"], hourly["request_count"], color=TEAL, linewidth=3)
    ax.fill_between(hourly["created_hour"], hourly["request_count"], color=TEAL, alpha=.12)
    peak = hourly.loc[hourly.request_count.idxmax()]
    ax.scatter([peak.created_hour], [peak.request_count], color=CORAL, zorder=3)
    ax.annotate(f"Peak: {int(peak.created_hour):02d}:00\n{int(peak.request_count):,} requests",
                (peak.created_hour, peak.request_count), xytext=(18, 12), textcoords="offset points", fontsize=9)
    ax.set(title="311 activity follows a strong daily demand cycle", xlabel="Hour request was created", ylabel="Requests")
    ax.set_xticks(range(0, 24, 2))
    ax.yaxis.set_major_formatter(lambda x, _: f"{x/1000:.0f}K")
    finish(fig, "04_hourly_demand.png")

    positive = response[response > 0]
    log_bins = np.logspace(np.log10(max(positive.min(), .01)), np.log10(positive.max()), 75)
    fig, ax = plt.subplots(figsize=(10.5, 5.7))
    ax.hist(positive, bins=log_bins, color=BLUE, alpha=.86)
    for value, label, color in [(np.median(response), "Median: 7.6h", TEAL),
                                (np.quantile(response, .95), "P95: 79 days", GOLD),
                                (np.quantile(response, .99), "P99: 418 days", CORAL)]:
        ax.axvline(value, color=color, linewidth=2, label=label)
    ax.set_xscale("log")
    ax.set(title="Resolution time spans minutes to years", xlabel="Resolution time in hours (log scale)", ylabel="Requests")
    ax.legend(frameon=False, ncol=3, fontsize=9)
    finish(fig, "05_response_time_distribution.png")

    response_borough = pd.read_csv(EXISTING_DIR / "borough_response.csv")
    response_borough = response_borough.set_index("borough").loc[BOROUGH_ORDER].reset_index()
    fig, ax = plt.subplots(figsize=(9.5, 5.7))
    ax.bar(response_borough["borough"].str.title(), response_borough["median_response_hours"], color=TEAL)
    for patch, value in zip(ax.patches, response_borough["median_response_hours"]):
        ax.text(patch.get_x() + patch.get_width()/2, value + .5, f"{value:.1f}h", ha="center", fontsize=9)
    ax.set(title="Typical resolution time differs substantially by borough", ylabel="Median resolution time (hours)", xlabel="")
    ax.grid(axis="x", visible=False)
    finish(fig, "06_borough_median_response.png")

    agency = pd.read_csv(EXISTING_DIR / "agency_analysis.csv")
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    sizes = 50 + 850 * agency.request_count / agency.request_count.max()
    ax.scatter(agency.request_count, agency.median_response_days, s=sizes, color=BLUE, alpha=.68, edgecolor="white")
    for _, row in agency.iterrows():
        if row.request_count >= 150_000 or row.median_response_days >= 30:
            ax.annotate(row.agency, (row.request_count, row.median_response_days), xytext=(5, 4),
                        textcoords="offset points", fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=1)
    ax.set(title="Agency workload and typical resolution time are not the same measure",
           xlabel="Requests handled (log scale)", ylabel="Median resolution time (days; symlog scale)")
    finish(fig, "07_agency_workload_vs_response.png")

    location = missing[missing.column.isin(["incident_zip", "latitude", "longitude"])].copy()
    location["available_percent"] = 100 - location["missing_percent"]
    location["label"] = location.column.map({"incident_zip": "ZIP code", "latitude": "Latitude", "longitude": "Longitude"})
    location = location.sort_values("available_percent")
    fig, ax = plt.subplots(figsize=(8.7, 4.5))
    ax.barh(location["label"], location["available_percent"], color=[GOLD, GOLD, TEAL])
    for patch, value, miss in zip(ax.patches, location.available_percent, location.missing_count):
        ax.text(value - .15, patch.get_y()+patch.get_height()/2, f"{value:.2f}% available  |  {miss:,} missing",
                ha="right", va="center", fontsize=9, color="white", fontweight="bold")
    ax.set_xlim(95, 100)
    ax.set(title="Location coverage is high but not complete", xlabel="Available records (%)", ylabel="")
    ax.grid(axis="y", visible=False)
    finish(fig, "08_location_completeness.png")

    days = pd.DataFrame({"day": DAY_ORDER, "request_count": [day_counts[d] for d in DAY_ORDER]})
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.bar(days.day, days.request_count, color=[BLUE]*5 + [GOLD]*2)
    ax.set(title="Weekday and weekend request patterns", xlabel="", ylabel="Requests")
    ax.tick_params(axis="x", rotation=25)
    ax.yaxis.set_major_formatter(lambda x, _: f"{x/1000:.0f}K")
    ax.grid(axis="x", visible=False)
    finish(fig, "09_day_of_week_requests.png")

    complaints = pd.read_csv(EXISTING_DIR / "top_complaints.csv").head(5).complaint_type.tolist()
    controlled = controlled_borough_comparison(dataset, complaints)
    controlled.to_csv(TABLE_DIR / "complaint_borough_response.csv", index=False)
    pivot = controlled.pivot(index="complaint_type", columns="borough", values="median_response_hours")
    pivot = pivot.reindex(index=complaints, columns=BOROUGH_ORDER)
    fig, ax = plt.subplots(figsize=(11, 5.8))
    sns.heatmap(pivot, cmap="YlGnBu", annot=True, fmt=".1f", linewidths=.6,
                cbar_kws={"label": "Median response time (hours)"}, ax=ax)
    ax.set(title="Borough differences persist within some complaint types", xlabel="Borough", ylabel="Complaint type")
    finish(fig, "10_complaint_borough_controlled_response.png")

    pd.DataFrame(day_counts.items(), columns=["created_day_of_week", "request_count"]).to_csv(
        TABLE_DIR / "day_of_week_counts.csv", index=False)
    pd.DataFrame(channel_counts.items(), columns=["channel", "request_count"]).sort_values(
        "request_count", ascending=False).to_csv(TABLE_DIR / "channel_counts.csv", index=False)


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    dataset = ds.dataset(DATASET_PATH, format="parquet")
    audit, missing, response, day_counts, channel_counts = scan_quality(dataset)
    (TABLE_DIR / "data_quality_audit.json").write_text(json.dumps(audit, indent=2))
    missing.to_csv(TABLE_DIR / "missing_values.csv", index=False)
    create_figures(dataset, response, missing, day_counts, channel_counts)
    print(f"Wrote audit tables to {TABLE_DIR}")
    print(f"Wrote report figures to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
