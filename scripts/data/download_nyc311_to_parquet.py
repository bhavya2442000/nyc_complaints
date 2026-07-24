"""
Download closed NYC 311 Service Requests from NYC Open Data/Socrata
and save cleaned, validated chunks as a Parquet dataset.

Dataset:
    311 Service Requests from 2020 to Present
    Socrata ID: erm2-nwe9

Default target:
    5,000,000 closed service requests
    Created between 2023-01-01 and 2025-01-01
    Saved as Parquet part-files

Optional:
    Upload each Parquet part-file to Google Cloud Storage.

Install:
    pip install requests pandas pyarrow tqdm google-cloud-storage

Run locally:
    python scripts/data/download_nyc311_to_parquet.py

Run with a Socrata app token:
    export SOCRATA_APP_TOKEN="YOUR_TOKEN"
    python scripts/data/download_nyc311_to_parquet.py

Run and upload to Google Cloud Storage:
    python scripts/data/download_nyc311_to_parquet.py \
      --gcs-bucket YOUR_BUCKET_NAME \
      --gcs-prefix bigdata/nyc311/parquet
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import time
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
from tqdm import tqdm


# -----------------------------
# Configuration
# -----------------------------

DATASET_ID = "erm2-nwe9"
BASE_CSV_URL = f"https://data.cityofnewyork.us/resource/{DATASET_ID}.csv"
BASE_JSON_URL = f"https://data.cityofnewyork.us/resource/{DATASET_ID}.json"
ROOT = Path(__file__).resolve().parents[2]

# These are API field names, not display names.
# Important correction:
# "Additional Details" on the website = descriptor_2 in the API.
COLUMNS = [
    "unique_key",
    "created_date",
    "closed_date",
    "agency",
    "agency_name",
    "complaint_type",
    "descriptor",
    "descriptor_2",
    "location_type",
    "incident_zip",
    "city",
    "status",
    "due_date",
    "resolution_description",
    "resolution_action_updated_date",
    "community_board",
    "council_district",
    "police_precinct",
    "bbl",
    "borough",
    "latitude",
    "longitude",
    "open_data_channel_type",
    "park_borough",
]

# Read most fields as strings first.
# This avoids pandas messing up IDs, ZIP codes, BBLs, precincts, etc.
DTYPE_MAP = {
    "unique_key": "string",
    "agency": "string",
    "agency_name": "string",
    "complaint_type": "string",
    "descriptor": "string",
    "descriptor_2": "string",
    "location_type": "string",
    "incident_zip": "string",
    "city": "string",
    "status": "string",
    "resolution_description": "string",
    "community_board": "string",
    "council_district": "string",
    "police_precinct": "string",
    "bbl": "string",
    "borough": "string",
    "open_data_channel_type": "string",
    "park_borough": "string",
}


# -----------------------------
# API helpers
# -----------------------------

def build_where_clause(start_date: str, end_date: str) -> str:
    """
    Server-side filter.

    We only download usable closed incidents:
        - status is Closed
        - created_date exists
        - closed_date exists
        - closed_date is not before created_date
        - borough is usable
        - created_date is inside the requested window
    """
    return f"""
status = 'Closed'
AND created_date IS NOT NULL
AND closed_date IS NOT NULL
AND closed_date >= created_date
AND borough IS NOT NULL
AND borough != 'Unspecified'
AND created_date >= '{start_date}'
AND created_date < '{end_date}'
""".strip()


def get_headers() -> dict:
    """
    Socrata app token is optional, but recommended for larger downloads.
    Set it as an environment variable:

        export SOCRATA_APP_TOKEN="YOUR_TOKEN"
    """
    token = os.getenv("SOCRATA_APP_TOKEN")
    if token:
        return {"X-App-Token": token}
    return {}


def request_with_retries(
    url: str,
    params: dict,
    headers: Optional[dict] = None,
    timeout: int = 180,
    max_retries: int = 6,
    sleep_base_seconds: float = 2.0,
) -> requests.Response:
    """
    Robust request wrapper with exponential backoff.
    Handles transient 429, 500, 502, 503, 504 errors.
    """
    headers = headers or {}

    for attempt in range(max_retries):
        try:
            response = requests.get(
                url,
                params=params,
                headers=headers,
                timeout=timeout,
            )

            if response.status_code in {429, 500, 502, 503, 504}:
                wait = sleep_base_seconds * (2 ** attempt)
                print(
                    f"Temporary API issue: HTTP {response.status_code}. "
                    f"Retrying in {wait:.1f}s..."
                )
                time.sleep(wait)
                continue

            response.raise_for_status()
            return response

        except requests.RequestException as exc:
            wait = sleep_base_seconds * (2 ** attempt)
            print(f"Request failed: {exc}. Retrying in {wait:.1f}s...")
            time.sleep(wait)

    raise RuntimeError(f"Request failed after {max_retries} attempts.")


def count_matching_rows(where_clause: str, headers: dict) -> int:
    """
    Ask Socrata how many rows match the filter before downloading.
    """
    params = {
        "$select": "count(*)",
        "$where": where_clause,
    }

    response = request_with_retries(
        BASE_JSON_URL,
        params=params,
        headers=headers,
        timeout=120,
    )

    payload = response.json()

    if not payload:
        return 0

    # Socrata usually returns [{"count": "12345"}]
    value = list(payload[0].values())[0]
    return int(value)


# -----------------------------
# Cleaning / transformation
# -----------------------------

def clean_transform_chunk(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate, clean, and transform one chunk.

    This repeats the server-side checks locally because API filters alone
    should not be blindly trusted in a data-cleaning project.
    """

    # Ensure all expected columns exist.
    # Sometimes a query/schema issue can produce missing fields.
    for col in COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

    # Rename descriptor_2 to a more readable local name.
    df = df.rename(columns={"descriptor_2": "additional_details"})

    # Strip whitespace from text columns.
    text_cols = [
        "unique_key",
        "agency",
        "agency_name",
        "complaint_type",
        "descriptor",
        "additional_details",
        "location_type",
        "incident_zip",
        "city",
        "status",
        "resolution_description",
        "community_board",
        "council_district",
        "police_precinct",
        "bbl",
        "borough",
        "open_data_channel_type",
        "park_borough",
    ]

    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()

    # Parse dates.
    date_cols = [
        "created_date",
        "closed_date",
        "due_date",
        "resolution_action_updated_date",
    ]

    for col in date_cols:
        df[col] = pd.to_datetime(df[col], errors="coerce")

    # Numeric geospatial fields.
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")

    # Normalize ZIP code to first valid 5 digits.
    # Handles values such as "10001", "10001-1234", or weird imported text.
    df["incident_zip"] = (
        df["incident_zip"]
        .astype("string")
        .str.extract(r"(\d{5})", expand=False)
        .astype("string")
    )

    # Normalize borough and status.
    df["borough"] = df["borough"].astype("string").str.upper()
    df["status"] = df["status"].astype("string").str.title()

    # Local validation.
    df = df[
        (df["status"] == "Closed")
        & df["created_date"].notna()
        & df["closed_date"].notna()
        & (df["closed_date"] >= df["created_date"])
        & df["borough"].notna()
        & (df["borough"] != "UNSPECIFIED")
    ].copy()

    # Drop duplicate service request IDs inside this chunk.
    # Cross-chunk duplicates are unlikely with deterministic ordering,
    # but Spark can deduplicate again later if required.
    df = df.drop_duplicates(subset=["unique_key"])

    # Transformations useful for analysis.
    response_seconds = (
        df["closed_date"] - df["created_date"]
    ).dt.total_seconds()

    df["response_time_hours"] = response_seconds / 3600
    df["response_time_days"] = response_seconds / 86400

    df["created_year"] = df["created_date"].dt.year.astype("Int64")
    df["created_month"] = df["created_date"].dt.month.astype("Int64")
    df["created_day"] = df["created_date"].dt.day.astype("Int64")
    df["created_hour"] = df["created_date"].dt.hour.astype("Int64")
    df["created_day_of_week"] = df["created_date"].dt.day_name()
    df["is_weekend"] = df["created_date"].dt.dayofweek.isin([5, 6])

    # Simple season variable.
    month = df["created_date"].dt.month

    df["season"] = pd.NA
    df.loc[month.isin([12, 1, 2]), "season"] = "Winter"
    df.loc[month.isin([3, 4, 5]), "season"] = "Spring"
    df.loc[month.isin([6, 7, 8]), "season"] = "Summer"
    df.loc[month.isin([9, 10, 11]), "season"] = "Fall"
    df["season"] = df["season"].astype("string")

    # Optional high-level complaint group.
    # Keep original complaint_type too.
    df["complaint_group"] = df["complaint_type"].astype("string")

    # Reorder columns: original cleaned fields first, derived fields after.
    final_cols = [
        "unique_key",
        "created_date",
        "closed_date",
        "agency",
        "agency_name",
        "complaint_type",
        "descriptor",
        "additional_details",
        "location_type",
        "incident_zip",
        "city",
        "status",
        "due_date",
        "resolution_description",
        "resolution_action_updated_date",
        "community_board",
        "council_district",
        "police_precinct",
        "bbl",
        "borough",
        "latitude",
        "longitude",
        "open_data_channel_type",
        "park_borough",
        "response_time_hours",
        "response_time_days",
        "created_year",
        "created_month",
        "created_day",
        "created_hour",
        "created_day_of_week",
        "is_weekend",
        "season",
        "complaint_group",
    ]

    return df[final_cols]


# -----------------------------
# Parquet + optional GCS
# -----------------------------

def maybe_upload_to_gcs(
    local_file: Path,
    bucket_name: Optional[str],
    gcs_prefix: Optional[str],
    delete_local_after_upload: bool = False,
) -> Optional[str]:
    """
    Upload a local file to GCS if bucket_name is provided.

    Requires:
        pip install google-cloud-storage

    Authentication:
        - In Google Cloud runtime: usually automatic through attached credentials.
        - Locally: run `gcloud auth application-default login`.
    """
    if not bucket_name:
        return None

    try:
        from google.cloud import storage
    except ImportError as exc:
        raise RuntimeError(
            "google-cloud-storage is not installed. "
            "Run: pip install google-cloud-storage"
        ) from exc

    client = storage.Client()
    bucket = client.bucket(bucket_name)

    prefix = (gcs_prefix or "").strip("/")
    object_name = f"{prefix}/{local_file.name}" if prefix else local_file.name

    blob = bucket.blob(object_name)
    blob.upload_from_filename(str(local_file))

    gcs_uri = f"gs://{bucket_name}/{object_name}"
    print(f"Uploaded to {gcs_uri}")

    if delete_local_after_upload:
        local_file.unlink(missing_ok=True)

    return gcs_uri


def write_parquet_chunk(
    df: pd.DataFrame,
    output_dir: Path,
    part_number: int,
    bucket_name: Optional[str],
    gcs_prefix: Optional[str],
    delete_local_after_upload: bool,
) -> Path:
    """
    Write one cleaned chunk as a compressed Parquet part-file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    part_file = output_dir / f"part_{part_number:05d}.parquet"

    df.to_parquet(
        part_file,
        engine="pyarrow",
        compression="snappy",
        index=False,
    )

    maybe_upload_to_gcs(
        local_file=part_file,
        bucket_name=bucket_name,
        gcs_prefix=gcs_prefix,
        delete_local_after_upload=delete_local_after_upload,
    )

    return part_file


# -----------------------------
# Main download loop
# -----------------------------

def download_to_parquet(
    target_rows: int,
    chunk_size: int,
    start_date: str,
    end_date: str,
    output_dir: Path,
    gcs_bucket: Optional[str],
    gcs_prefix: Optional[str],
    delete_local_after_upload: bool,
) -> None:
    """
    Download filtered rows in pages, clean them, and save as Parquet part-files.
    """
    headers = get_headers()
    where_clause = build_where_clause(start_date, end_date)

    print("\nNYC 311 download configuration")
    print("--------------------------------")
    print(f"Dataset ID:       {DATASET_ID}")
    print(f"Target rows:      {target_rows:,}")
    print(f"Chunk size:       {chunk_size:,}")
    print(f"Start date:       {start_date}")
    print(f"End date:         {end_date}")
    print(f"Output directory: {output_dir}")
    print(f"GCS bucket:       {gcs_bucket or '(none)'}")
    print(f"GCS prefix:       {gcs_prefix or '(none)'}")
    print(f"App token used:   {'yes' if headers else 'no'}")

    print("\nChecking row count from API...")
    available_rows = count_matching_rows(where_clause, headers)
    print(f"Matching rows available: {available_rows:,}")

    if available_rows == 0:
        print("No rows matched your filter. Stop.")
        sys.exit(1)

    if available_rows < target_rows:
        print(
            f"\nOnly {available_rows:,} rows match the filter, "
            f"which is less than target_rows={target_rows:,}."
        )
        print("Widen the date range or lower target_rows.")
        sys.exit(1)

    print("\nStarting download...")

    saved_rows = 0
    api_offset = 0
    part_number = 0

    progress = tqdm(total=target_rows, unit="rows")

    while saved_rows < target_rows:
        rows_needed = target_rows - saved_rows
        this_limit = min(chunk_size, rows_needed)

        params = {
            "$select": ",".join(COLUMNS),
            "$where": where_clause,
            "$order": "created_date, unique_key",
            "$limit": this_limit,
            "$offset": api_offset,
        }

        response = request_with_retries(
            BASE_CSV_URL,
            params=params,
            headers=headers,
            timeout=240,
        )

        content = response.content

        if not content or len(content) < 20:
            print("\nAPI returned empty content. Stop.")
            break

        raw_df = pd.read_csv(
            io.BytesIO(content),
            dtype=DTYPE_MAP,
            low_memory=False,
        )

        if raw_df.empty:
            print("\nAPI returned an empty dataframe. Stop.")
            break

        cleaned_df = clean_transform_chunk(raw_df)

        if cleaned_df.empty:
            print(
                f"\nChunk at offset {api_offset:,} became empty after cleaning. "
                "Continuing to next offset."
            )
            api_offset += this_limit
            continue

        # Make sure final saved total does not exceed target_rows.
        if len(cleaned_df) > rows_needed:
            cleaned_df = cleaned_df.iloc[:rows_needed].copy()

        write_parquet_chunk(
            df=cleaned_df,
            output_dir=output_dir,
            part_number=part_number,
            bucket_name=gcs_bucket,
            gcs_prefix=gcs_prefix,
            delete_local_after_upload=delete_local_after_upload,
        )

        saved_now = len(cleaned_df)
        saved_rows += saved_now
        api_offset += this_limit
        part_number += 1

        progress.update(saved_now)

        print(
            f"Part {part_number:05d} saved. "
            f"Rows saved so far: {saved_rows:,}. "
            f"Next API offset: {api_offset:,}."
        )

        # Small pause to be polite to the public API.
        time.sleep(0.25)

    progress.close()

    print("\nDownload finished.")
    print(f"Final saved rows: {saved_rows:,}")
    print(f"Parquet dataset:  {output_dir}")

    if gcs_bucket:
        prefix = (gcs_prefix or "").strip("/")
        print(f"GCS dataset:      gs://{gcs_bucket}/{prefix}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download NYC 311 closed requests and save to Parquet."
    )

    parser.add_argument(
        "--target-rows",
        type=int,
        default=5_000_000,
        help="Number of cleaned rows to save. Default: 5,000,000.",
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=50_000,
        help="Rows requested per API page. Default: 50,000.",
    )

    parser.add_argument(
        "--start-date",
        type=str,
        default="2023-01-01T00:00:00",
        help="Created date lower bound. Default: 2023-01-01T00:00:00.",
    )

    parser.add_argument(
        "--end-date",
        type=str,
        default="2025-01-01T00:00:00",
        help="Created date upper bound, exclusive. Default: 2025-01-01T00:00:00.",
    )

    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(ROOT / "data/processed/nyc_311_closed_parquet"),
        help="Local Parquet output directory.",
    )

    parser.add_argument(
        "--gcs-bucket",
        type=str,
        default=None,
        help="Optional Google Cloud Storage bucket name, without gs://.",
    )

    parser.add_argument(
        "--gcs-prefix",
        type=str,
        default=None,
        help="Optional GCS prefix/folder, for example bigdata/nyc311/parquet.",
    )

    parser.add_argument(
        "--delete-local-after-upload",
        action="store_true",
        help="Delete local Parquet part-files after uploading them to GCS.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    download_to_parquet(
        target_rows=args.target_rows,
        chunk_size=args.chunk_size,
        start_date=args.start_date,
        end_date=args.end_date,
        output_dir=Path(args.out_dir),
        gcs_bucket=args.gcs_bucket,
        gcs_prefix=args.gcs_prefix,
        delete_local_after_upload=args.delete_local_after_upload,
    )
