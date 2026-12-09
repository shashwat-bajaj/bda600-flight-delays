#!/usr/bin/env python3
"""Preprocess original BTS 2025 monthly ZIP files into a leakage-safe modeling table.

Only genuine original BTS archives are accepted for substantive data output.
Test fixtures live in tests/ and are not capstone data.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile, BadZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"

AIRPORTS = {
    "ATL": "Atlanta", "DFW": "Dallas/Fort Worth", "DEN": "Denver",
    "ORD": "Chicago O'Hare", "LAX": "Los Angeles", "JFK": "New York JFK",
    "SFO": "San Francisco", "SEA": "Seattle-Tacoma",
    "MIA": "Miami", "BOS": "Boston Logan",
}

FIELDS = [
    "FlightDate", "Reporting_Airline", "Origin", "Dest", "DayOfWeek",
    "CRSDepTime", "CRSArrTime", "CRSElapsedTime", "Distance",
    "Cancelled", "Diverted", "ArrDelay",
]

MODEL_COLUMNS = [
    "flight_date", "month", "day_of_week", "airline", "origin", "destination",
    "scheduled_departure_hour", "scheduled_arrival_hour", "scheduled_elapsed_minutes",
    "distance_miles", "arrival_delay_minutes", "late_arrival_15plus",
]

URL = ("https://www.transtats.bts.gov/PREZIP/"
       "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2025_{}.zip")


def zip_path(month: int) -> Path:
    return RAW / f"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2025_{month}.zip"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download_month(month: int) -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    target = zip_path(month)
    if target.is_file() and target.stat().st_size > 10_000:
        return target
    url = URL.format(month)
    temp = target.with_suffix(".part")
    print(f"Downloading month {month}: {url}", flush=True)
    try:
        req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(req, timeout=120) as response, temp.open("wb") as dest:
            for block in iter(lambda: response.read(1024 * 1024), b""):
                dest.write(block)
        with ZipFile(temp) as test:
            if test.testzip() is not None:
                raise ValueError("Downloaded ZIP failed integrity verification")
        temp.replace(target)
        return target
    except (OSError, URLError, BadZipFile, ValueError) as exc:
        temp.unlink(missing_ok=True)
        raise RuntimeError(
            f"BTS download failed for month {month}: {exc}.\n"
            f"Please download {url} in a web browser and place it in {RAW} "
            f"using the exact filename: {target.name}"
        ) from exc


def summarize_chunk(chunk: pd.DataFrame, airport_stats: dict, rowstats: dict) -> pd.DataFrame:
    rowstats["all_reporting_flights"] += len(chunk)
    relevant = chunk.loc[chunk["Origin"].isin(AIRPORTS)].copy()
    rowstats["selected_origin_flights"] += len(relevant)
    if relevant.empty:
        return pd.DataFrame(columns=MODEL_COLUMNS)

    for field in ("Cancelled", "Diverted", "ArrDelay", "CRSDepTime", "CRSArrTime", "CRSElapsedTime", "Distance", "DayOfWeek"):
        relevant[field] = pd.to_numeric(relevant[field], errors="coerce")
    cancelled = relevant["Cancelled"].eq(1)
    diverted = relevant["Diverted"].eq(1)
    rowstats["cancelled"] += int(cancelled.sum())
    rowstats["diverted"] += int(diverted.sum())
    rowstats["missing_arrival_delay"] += int(relevant["ArrDelay"].isna().sum())
    rowstats["missing_scheduled_values"] += int(relevant[["CRSDepTime", "CRSArrTime", "CRSElapsedTime", "Distance", "DayOfWeek"]].isna().any(axis=1).sum())

    dates = pd.to_datetime(relevant["FlightDate"], errors="coerce")
    dep_hour = (relevant["CRSDepTime"] // 100) % 24
    arr_hour = (relevant["CRSArrTime"] // 100) % 24
    valid = (
        ~cancelled & ~diverted & relevant["Cancelled"].eq(0) & relevant["Diverted"].eq(0)
        & relevant["ArrDelay"].notna() & dates.notna()
        & relevant["Reporting_Airline"].notna() & relevant["Dest"].notna()
        & relevant["DayOfWeek"].between(1, 7)
        & relevant["CRSDepTime"].between(0, 2400)
        & relevant["CRSArrTime"].between(0, 2400)
        & ((relevant["CRSDepTime"] % 100) < 60)
        & ((relevant["CRSArrTime"] % 100) < 60)
        & relevant["CRSElapsedTime"].gt(0) & relevant["Distance"].gt(0)
    )
    eligible = relevant.loc[valid].copy()
    rowstats["model_eligible_flights"] += len(eligible)
    rowstats["excluded_other_incomplete"] += int((~valid & ~cancelled & ~diverted).sum())

    if eligible.empty:
        return pd.DataFrame(columns=MODEL_COLUMNS)
    late = (eligible["ArrDelay"] >= 15).astype("int8")
    rowstats["late_arrivals_15plus"] += int(late.sum())
    counts = eligible.assign(late=late).groupby("Origin")["late"].agg(["size", "sum"])
    for code, vals in counts.iterrows():
        airport_stats[code]["model_eligible_flights"] += int(vals["size"])
        airport_stats[code]["late_arrivals_15plus"] += int(vals["sum"])

    result = pd.DataFrame({
        "flight_date": dates.loc[valid].dt.strftime("%Y-%m-%d"),
        "month": dates.loc[valid].dt.month.astype("int8"),
        "day_of_week": eligible["DayOfWeek"].astype("int8"),
        "airline": eligible["Reporting_Airline"].astype(str),
        "origin": eligible["Origin"].astype(str),
        "destination": eligible["Dest"].astype(str),
        "scheduled_departure_hour": dep_hour.loc[valid].astype("int8"),
        "scheduled_arrival_hour": arr_hour.loc[valid].astype("int8"),
        "scheduled_elapsed_minutes": eligible["CRSElapsedTime"].astype("float32"),
        "distance_miles": eligible["Distance"].astype("float32"),
        "arrival_delay_minutes": eligible["ArrDelay"].astype("float32"),
        "late_arrival_15plus": late,
    })
    return result[MODEL_COLUMNS]


def process_month(month: int, path: Path, output: Path, is_first_file: bool,
                  airport_stats: dict, chunksize: int = 100_000) -> dict:
    summary = defaultdict(int)
    with ZipFile(path) as zf:
        csvnames = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csvnames:
            raise RuntimeError(f"No CSV inside {path}")
        chosen = max(csvnames, key=lambda n: zf.getinfo(n).file_size)
        with zf.open(chosen) as csv_file:
            reader = pd.read_csv(csv_file, chunksize=chunksize, low_memory=False, encoding="utf-8-sig", usecols=FIELDS)
            for i, chunk in enumerate(reader):
                # A BTS archive can have extra unnamed columns; avoid importing them into output.
                missing = [key for key in FIELDS if key not in chunk.columns]
                if missing:
                    raise RuntimeError(f"Missing expected BTS fields in {path.name}: {missing}")
                transformed = summarize_chunk(chunk[FIELDS], airport_stats, summary)
                if len(transformed):
                    transformed.to_csv(output, index=False, header=is_first_file, mode="w" if is_first_file else "a")
                    is_first_file = False
                if (i+1) % 5 == 0:
                    print(f"  month={month} processed {summary['all_reporting_flights']:,} raw rows", flush=True)
    summary["month"] = month
    denominator = summary["model_eligible_flights"]
    summary["late_arrival_rate_pct"] = (100 * summary["late_arrivals_15plus"] / denominator) if denominator else None
    return dict(summary), is_first_file


def run(months: list[int], no_download: bool = False, chunksize: int = 100_000) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    combined = PROCESSED / "flights_2025_model_ready.csv"
    # Delete old outputs to avoid accidentally combining previous runs with a different month set.
    combined.unlink(missing_ok=True)
    for stale in ("monthly_quality_summary.csv", "airport_delay_summary.csv", "manifest.json"):
        (OUTPUTS / stale).unlink(missing_ok=True)
    month_rows = []
    airport_stats = defaultdict(lambda: defaultdict(int))
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "BTS Reporting Carrier On-Time Performance 2025",
        "source": "https://www.transtats.bts.gov/PREZIP/",
        "selected_origin_airports": list(AIRPORTS),
        "months_processed": months,
        "outcome": "ArrDelay >= 15, for non-cancelled and non-diverted flights with valid fields",
        "classification_split": "Jan–Sep 2025 training; Oct–Dec 2025 testing (when all months used)",
        "files": [],
    }
    first = True
    for month in months:
        path = zip_path(month)
        if not path.exists():
            if no_download:
                raise FileNotFoundError(f"Required file not present: {path}")
            path = download_month(month)
        print(f"Reading month {month}: {path.name}", flush=True)
        info, first = process_month(month, path, combined, first, airport_stats, chunksize)
        month_rows.append(info)
        manifest["files"].append({"filename": path.name, "size_bytes": path.stat().st_size, "sha256": sha256_file(path)})
    if first:
        # This indicates no records survived; do not pass off empty outputs as data.
        raise RuntimeError("No eligible records in supplied source archives; check dataset and selection criteria")
    pd.DataFrame(month_rows).fillna(0).sort_values("month").to_csv(OUTPUTS / "monthly_quality_summary.csv", index=False)
    ar = []
    for code, title in AIRPORTS.items():
        num = airport_stats[code]["model_eligible_flights"]
        nlate = airport_stats[code]["late_arrivals_15plus"]
        ar.append({"origin": code, "airport": title, "model_eligible_flights": num,
                   "late_arrivals_15plus": nlate, "late_arrival_rate_pct": 100 * nlate / num if num else None})
    pd.DataFrame(ar).sort_values("origin").to_csv(OUTPUTS / "airport_delay_summary.csv", index=False)
    (OUTPUTS / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nProcessing complete. Months: {months}. Output: {combined}", flush=True)
    print("Reminder: percentages reflect selected origin airports and operated/non-diverted flights, not all U.S. flights.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months", nargs="+", default=["1"], help='1 2 3 or "all" for 1 through 12')
    parser.add_argument("--no-download", action="store_true", help="Require manually downloaded original archive files")
    parser.add_argument("--chunksize", type=int, default=100_000)
    a = parser.parse_args()
    if a.months == ["all"]:
        months = list(range(1,13))
    else:
        months = sorted(set(int(n) for n in a.months))
        if any(n < 1 or n > 12 for n in months):
            parser.error("Month must be within 1–12")
    run(months, no_download=a.no_download, chunksize=a.chunksize)


if __name__ == "__main__":
    main()
