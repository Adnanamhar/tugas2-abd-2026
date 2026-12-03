"""Pipeline akuisisi, pembersihan, dan optimasi Parquet untuk US DOT Flight Delays 2015."""

from __future__ import annotations

import shutil
import time
import urllib.request
from pathlib import Path

import polars as pl

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

BASE_URL = "https://huggingface.co/datasets/hsanchezp/us-dot-flight-delays-2015/resolve/main"
DATASET_FILES = (
    "flights.parquet",
    "airlines.parquet",
    "airports.parquet",
    "cancellation_codes.parquet",
)

CLEAN_FLIGHTS_NAME = "flights_clean.parquet"


def download_file(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> Path:
    """Mengunduh satu file secara atomik ke direktori tujuan jika belum tersedia."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")

    req = urllib.request.Request(url, headers={"User-Agent": "TugasBigData2/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out:
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            out.write(chunk)

    tmp_path.replace(dest)
    return dest


def download_raw_dataset(raw_dir: Path = RAW_DIR) -> dict[str, Path]:
    """Mengunduh keempat file Parquet sumber dataset US DOT 2015 bila belum ada."""
    raw_dir = Path(raw_dir)
    paths: dict[str, Path] = {}
    for filename in DATASET_FILES:
        url = f"{BASE_URL}/{filename}"
        dest = raw_dir / filename
        paths[filename] = download_file(url, dest)
    return paths


def _build_flights_lazyframe(raw_flights_path: Path) -> pl.LazyFrame:
    """Menyusun pipeline Polars LazyFrame untuk cleaning, feature engineering, dan downcasting."""
    lf = pl.scan_parquet(raw_flights_path)

    dep_hour_raw = (
        pl.col("SCHEDULED_DEPARTURE")
        .cast(pl.String)
        .str.zfill(4)
        .str.slice(0, 2)
        .cast(pl.Int16, strict=False)
    )
    dep_hour = (
        pl.when(dep_hour_raw == 24)
        .then(pl.lit(0, dtype=pl.Int8))
        .when(dep_hour_raw.is_between(0, 23))
        .then(dep_hour_raw.cast(pl.Int8))
        .otherwise(pl.lit(None, dtype=pl.Int8))
        .alias("DEP_HOUR")
    )

    return (
        lf.with_columns(
            pl.date(pl.col("YEAR"), pl.col("MONTH"), pl.col("DAY")).alias("FLIGHT_DATE"),
            dep_hour,
            pl.col("AIRLINE").cast(pl.String).str.strip_chars(),
            pl.col("ORIGIN_AIRPORT").cast(pl.String).str.strip_chars(),
            pl.col("DESTINATION_AIRPORT").cast(pl.String).str.strip_chars(),
            pl.col("CANCELLATION_REASON").cast(pl.String).str.strip_chars(),
            pl.col("YEAR").cast(pl.Int16),
            pl.col("MONTH").cast(pl.Int8),
            pl.col("DAY").cast(pl.Int8),
            pl.col("DAY_OF_WEEK").cast(pl.Int8),
            pl.col("FLIGHT_NUMBER").cast(pl.Int32),
            pl.col("DEPARTURE_DELAY").cast(pl.Int32),
            pl.col("TAXI_OUT").cast(pl.Int16),
            pl.col("SCHEDULED_TIME").cast(pl.Int16),
            pl.col("ELAPSED_TIME").cast(pl.Int16),
            pl.col("AIR_TIME").cast(pl.Int16),
            pl.col("DISTANCE").cast(pl.Int16),
            pl.col("TAXI_IN").cast(pl.Int16),
            pl.col("ARRIVAL_DELAY").cast(pl.Int32),
            pl.col("DIVERTED").fill_null(0).cast(pl.Int8),
            pl.col("CANCELLED").fill_null(0).cast(pl.Int8),
            pl.col("AIR_SYSTEM_DELAY").cast(pl.Int32),
            pl.col("SECURITY_DELAY").cast(pl.Int32),
            pl.col("AIRLINE_DELAY").cast(pl.Int32),
            pl.col("LATE_AIRCRAFT_DELAY").cast(pl.Int32),
            pl.col("WEATHER_DELAY").cast(pl.Int32),
        )
        .with_columns(
            pl.when((pl.col("CANCELLED") == 0) & (pl.col("DIVERTED") == 0) & (pl.col("ARRIVAL_DELAY") <= 15))
            .then(pl.lit(1, dtype=pl.Int8))
            .when((pl.col("CANCELLED") == 0) & (pl.col("DIVERTED") == 0))
            .then(pl.lit(0, dtype=pl.Int8))
            .otherwise(pl.lit(None, dtype=pl.Int8))
            .alias("IS_ONTIME")
        )
        .select(
            [
                "FLIGHT_DATE",
                "YEAR",
                "MONTH",
                "DAY",
                "DAY_OF_WEEK",
                "DEP_HOUR",
                "AIRLINE",
                "FLIGHT_NUMBER",
                "TAIL_NUMBER",
                "ORIGIN_AIRPORT",
                "DESTINATION_AIRPORT",
                "SCHEDULED_DEPARTURE",
                "DEPARTURE_DELAY",
                "TAXI_OUT",
                "SCHEDULED_TIME",
                "ELAPSED_TIME",
                "AIR_TIME",
                "DISTANCE",
                "TAXI_IN",
                "ARRIVAL_DELAY",
                "IS_ONTIME",
                "DIVERTED",
                "CANCELLED",
                "CANCELLATION_REASON",
                "AIR_SYSTEM_DELAY",
                "SECURITY_DELAY",
                "AIRLINE_DELAY",
                "LATE_AIRCRAFT_DELAY",
                "WEATHER_DELAY",
            ]
        )
        # Urutkan kronologis agar DuckDB mendapat min/max row-group pruning optimal pada filter tanggal/bulan.
        .sort(["FLIGHT_DATE", "AIRLINE"])
    )


def build_processed_dataset(raw_dir: Path = RAW_DIR, processed_dir: Path = PROCESSED_DIR) -> Path:
    """Memproses data mentah ke data/processed/ dengan Parquet ZSTD terurut dan tabel dimensi."""
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    target_flights = processed_dir / CLEAN_FLIGHTS_NAME
    if not target_flights.exists():
        raw_flights = raw_dir / "flights.parquet"
        lf = _build_flights_lazyframe(raw_flights)
        tmp_out = target_flights.with_suffix(".parquet.part")
        lf.sink_parquet(
            tmp_out,
            compression="zstd",
            row_group_size=122_880,
        )
        tmp_out.replace(target_flights)

    for dim_name in ("airlines.parquet", "airports.parquet", "cancellation_codes.parquet"):
        src = raw_dir / dim_name
        dst = processed_dir / dim_name
        if not dst.exists() and src.exists():
            shutil.copy2(src, dst)

    return processed_dir


def ensure_data_ready(raw_dir: Path = RAW_DIR, processed_dir: Path = PROCESSED_DIR) -> Path:
    """Memastikan seluruh Parquet terproses siap dipakai (unduh & bangun otomatis bila belum ada)."""
    processed_dir = Path(processed_dir)
    expected = [processed_dir / CLEAN_FLIGHTS_NAME] + [
        processed_dir / name for name in ("airlines.parquet", "airports.parquet", "cancellation_codes.parquet")
    ]
    if all(p.exists() and p.stat().st_size > 0 for p in expected):
        return processed_dir

    download_raw_dataset(raw_dir=raw_dir)
    return build_processed_dataset(raw_dir=raw_dir, processed_dir=processed_dir)


if __name__ == "__main__":
    t0 = time.perf_counter()
    out_dir = ensure_data_ready()
    elapsed = time.perf_counter() - t0
    print(f"Dataset siap di: {out_dir} (waktu: {elapsed:.2f} detik)")
    for file in sorted(out_dir.glob("*.parquet")):
        size_mb = file.stat().st_size / (1024 * 1024)
        print(f"  - {file.name:<30} {size_mb:7.2f} MB")

