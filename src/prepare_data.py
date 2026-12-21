"""Pipeline akuisisi, pembersihan (Silver), dan pra-agregasi (Gold) US DOT Flight Delays 2015.

Arsitektur berlapis (pola Pertemuan 11):
    data/raw/*.parquet               (sumber mentah 5.819.079 baris)
      -> data/processed/flights_clean.parquet  (lapisan Silver: bersih, terurut, zstd)
      -> data/processed/agg_*.parquet          (lapisan Gold: ringkas untuk dashboard <1 GB RAM)

Pemakaian CLI:
    python -m src.prepare_data
    python -m src.prepare_data --force --verbose

Kode keluar CLI:
    0 = sukses
    1 = error I/O atau jaringan
    2 = skema file sumber berubah (kolom wajib hilang)
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import duckdb
import polars as pl

LOG = logging.getLogger("prepare_data")

ROOT_DIR = Path(__file__).resolve().parent.parent
_DATA_ROOT = Path(os.environ.get("PIPELINE_DATA_DIR", ROOT_DIR / "data"))
RAW_DIR = _DATA_ROOT / "raw"
PROCESSED_DIR = _DATA_ROOT / "processed"

BASE_URL = "https://huggingface.co/datasets/hsanchezp/us-dot-flight-delays-2015/resolve/main"
DATASET_FILES = (
    "flights.parquet",
    "airlines.parquet",
    "airports.parquet",
    "cancellation_codes.parquet",
)
DIMENSION_FILES = (
    "airlines.parquet",
    "airports.parquet",
    "cancellation_codes.parquet",
)
CLEAN_FLIGHTS_NAME = "flights_clean.parquet"

GOLD_FILES = (
    "agg_harian_bandara.parquet",
    "agg_pola_waktu.parquet",
    "agg_pembatalan.parquet",
    "agg_rute.parquet",
    "sampel_top_delay.parquet",
)

REQUIRED_FLIGHTS_COLUMNS = (
    "YEAR",
    "MONTH",
    "DAY",
    "DAY_OF_WEEK",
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
    "DIVERTED",
    "CANCELLED",
    "CANCELLATION_REASON",
    "AIR_SYSTEM_DELAY",
    "SECURITY_DELAY",
    "AIRLINE_DELAY",
    "LATE_AIRCRAFT_DELAY",
    "WEATHER_DELAY",
)


class SkemaBerubah(Exception):
    """Kolom wajib tidak ditemukan pada file sumber (schema drift)."""

    kode_keluar = 2


def download_file(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> Path:
    """Mengunduh satu file secara atomik ke direktori tujuan jika belum tersedia."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        LOG.debug("Lewati unduhan (sudah ada): %s", dest)
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")

    LOG.info("Mengunduh %s -> %s", url, dest)
    req = urllib.request.Request(url, headers={"User-Agent": "TugasBigData2/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, tmp_path.open("wb") as out:
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            out.write(chunk)

    os.replace(tmp_path, dest)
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


def validate_flights_schema(raw_flights_path: Path) -> None:
    """Memvalidasi keberadaan kolom wajib pada flights.parquet sebelum transformasi (fail-fast)."""
    if not raw_flights_path.exists():
        raise FileNotFoundError(f"File sumber tidak ditemukan: {raw_flights_path}")

    schema_names = set(pl.scan_parquet(raw_flights_path).collect_schema().names())
    missing = [col for col in REQUIRED_FLIGHTS_COLUMNS if col not in schema_names]
    if missing:
        raise SkemaBerubah(
            f"{raw_flights_path.name}: kolom wajib hilang {missing}. "
            f"Kolom tersedia: {sorted(schema_names)}"
        )


def _build_flights_lazyframe(raw_flights_path: Path) -> pl.LazyFrame:
    """Menyusun pipeline Polars LazyFrame untuk cleaning, feature engineering, dan downcasting."""
    validate_flights_schema(raw_flights_path)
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


def _copy_parquet_atomik(con: duckdb.DuckDBPyConnection, select_sql: str, dest: Path) -> None:
    """Menulis hasil SELECT DuckDB ke Parquet ZSTD secara atomik (*.tmp lalu replace)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".parquet.part")
    con.execute(f"COPY ({select_sql}) TO '{tmp.as_posix()}' (FORMAT parquet, COMPRESSION zstd)")
    os.replace(tmp, dest)


def build_gold_aggregates(processed_dir: Path = PROCESSED_DIR, force: bool = False) -> dict[str, Path]:
    """Membangun 5 tabel Parquet lapisan Gold dari flights_clean.parquet agar hemat RAM di cloud."""
    processed_dir = Path(processed_dir)
    silver_path = processed_dir / CLEAN_FLIGHTS_NAME
    if not silver_path.exists():
        raise FileNotFoundError(f"Lapisan Silver tidak ditemukan: {silver_path}")

    targets = {name: processed_dir / name for name in GOLD_FILES}
    if not force and all(p.exists() and p.stat().st_size > 0 for p in targets.values()):
        return targets

    con = duckdb.connect()
    con.execute("SET enable_progress_bar = false")
    con.execute(f"CREATE VIEW flights AS SELECT * FROM read_parquet('{silver_path.as_posix()}')")

    try:
        # 1. Agregasi harian x maskapai x bandara asal (KPI, tren, maskapai, penyebab delay, peta bandara)
        if force or not targets["agg_harian_bandara.parquet"].exists():
            LOG.info("Membangun lapisan Gold: agg_harian_bandara.parquet")
            _copy_parquet_atomik(
                con,
                """
                SELECT
                    FLIGHT_DATE,
                    MONTH,
                    AIRLINE,
                    ORIGIN_AIRPORT,
                    COUNT(*)::BIGINT AS total_penerbangan,
                    SUM(CASE WHEN CANCELLED = 0 AND DIVERTED = 0 THEN 1 ELSE 0 END)::BIGINT AS penerbangan_terlaksana,
                    SUM(CASE WHEN IS_ONTIME = 1 THEN 1 ELSE 0 END)::BIGINT AS penerbangan_tepat_waktu,
                    SUM(CANCELLED)::BIGINT AS total_batal,
                    SUM(DIVERTED)::BIGINT AS total_dialihkan,
                    SUM(COALESCE(ARRIVAL_DELAY, 0))::DOUBLE AS sum_arr_delay,
                    COUNT(ARRIVAL_DELAY)::BIGINT AS cnt_arr_delay,
                    SUM(COALESCE(DEPARTURE_DELAY, 0))::DOUBLE AS sum_dep_delay,
                    COUNT(DEPARTURE_DELAY)::BIGINT AS cnt_dep_delay,
                    SUM(COALESCE(DISTANCE, 0))::DOUBLE AS sum_distance,
                    COUNT(DISTANCE)::BIGINT AS cnt_distance,
                    SUM(COALESCE(AIRLINE_DELAY, 0))::DOUBLE AS sum_airline_delay,
                    SUM(COALESCE(LATE_AIRCRAFT_DELAY, 0))::DOUBLE AS sum_late_aircraft_delay,
                    SUM(COALESCE(AIR_SYSTEM_DELAY, 0))::DOUBLE AS sum_air_system_delay,
                    SUM(COALESCE(WEATHER_DELAY, 0))::DOUBLE AS sum_weather_delay,
                    SUM(COALESCE(SECURITY_DELAY, 0))::DOUBLE AS sum_security_delay
                FROM flights
                GROUP BY 1, 2, 3, 4
                ORDER BY 1, 3, 4
                """,
                targets["agg_harian_bandara.parquet"],
            )

        # 2. Pola waktu (bulan x maskapai x bandara asal x hari_ke x jam)
        if force or not targets["agg_pola_waktu.parquet"].exists():
            LOG.info("Membangun lapisan Gold: agg_pola_waktu.parquet")
            _copy_parquet_atomik(
                con,
                """
                SELECT
                    MONTH,
                    AIRLINE,
                    ORIGIN_AIRPORT,
                    DAY_OF_WEEK,
                    DEP_HOUR,
                    COUNT(*)::BIGINT AS jumlah_penerbangan,
                    SUM(CASE WHEN CANCELLED = 0 AND DIVERTED = 0 THEN 1 ELSE 0 END)::BIGINT AS penerbangan_terlaksana,
                    SUM(CASE WHEN IS_ONTIME = 1 THEN 1 ELSE 0 END)::BIGINT AS penerbangan_tepat_waktu,
                    SUM(COALESCE(DEPARTURE_DELAY, 0))::DOUBLE AS sum_dep_delay,
                    COUNT(DEPARTURE_DELAY)::BIGINT AS cnt_dep_delay,
                    SUM(COALESCE(ARRIVAL_DELAY, 0))::DOUBLE AS sum_arr_delay,
                    COUNT(ARRIVAL_DELAY)::BIGINT AS cnt_arr_delay
                FROM flights
                WHERE DEP_HOUR IS NOT NULL
                GROUP BY 1, 2, 3, 4, 5
                ORDER BY 1, 4, 5
                """,
                targets["agg_pola_waktu.parquet"],
            )

        # 3. Alasan pembatalan (tanggal x bulan x maskapai x bandara x kode alasan)
        if force or not targets["agg_pembatalan.parquet"].exists():
            LOG.info("Membangun lapisan Gold: agg_pembatalan.parquet")
            _copy_parquet_atomik(
                con,
                """
                SELECT
                    FLIGHT_DATE,
                    MONTH,
                    AIRLINE,
                    ORIGIN_AIRPORT,
                    COALESCE(CANCELLATION_REASON, '-') AS CANCELLATION_REASON,
                    COUNT(*)::BIGINT AS jumlah_batal
                FROM flights
                WHERE CANCELLED = 1
                GROUP BY 1, 2, 3, 4, 5
                ORDER BY 1, 3
                """,
                targets["agg_pembatalan.parquet"],
            )

        # 4. Agregasi rute (bulan x maskapai x asal x tujuan)
        if force or not targets["agg_rute.parquet"].exists():
            LOG.info("Membangun lapisan Gold: agg_rute.parquet")
            _copy_parquet_atomik(
                con,
                """
                SELECT
                    MONTH,
                    AIRLINE,
                    ORIGIN_AIRPORT,
                    DESTINATION_AIRPORT,
                    COUNT(*)::BIGINT AS total_penerbangan,
                    SUM(CASE WHEN CANCELLED = 0 AND DIVERTED = 0 THEN 1 ELSE 0 END)::BIGINT AS penerbangan_terlaksana,
                    SUM(CASE WHEN IS_ONTIME = 1 THEN 1 ELSE 0 END)::BIGINT AS penerbangan_tepat_waktu,
                    SUM(COALESCE(ARRIVAL_DELAY, 0))::DOUBLE AS sum_arr_delay,
                    COUNT(ARRIVAL_DELAY)::BIGINT AS cnt_arr_delay,
                    SUM(COALESCE(DISTANCE, 0))::DOUBLE AS sum_distance,
                    COUNT(DISTANCE)::BIGINT AS cnt_distance
                FROM flights
                GROUP BY 1, 2, 3, 4
                ORDER BY 1, 3, 4
                """,
                targets["agg_rute.parquet"],
            )

        # 5. Cuplikan Top-2500 penerbangan delay tertinggi + top-100 per maskapai (dedup)
        if force or not targets["sampel_top_delay.parquet"].exists():
            LOG.info("Membangun lapisan Gold: sampel_top_delay.parquet")
            _copy_parquet_atomik(
                con,
                """
                WITH berperingkat AS (
                    SELECT
                        FLIGHT_DATE,
                        MONTH,
                        AIRLINE,
                        FLIGHT_NUMBER,
                        ORIGIN_AIRPORT,
                        DESTINATION_AIRPORT,
                        DEPARTURE_DELAY,
                        ARRIVAL_DELAY,
                        DISTANCE,
                        ROW_NUMBER() OVER (ORDER BY ARRIVAL_DELAY DESC) AS rn_global,
                        ROW_NUMBER() OVER (PARTITION BY AIRLINE ORDER BY ARRIVAL_DELAY DESC) AS rn_maskapai
                    FROM flights
                    WHERE ARRIVAL_DELAY IS NOT NULL
                )
                SELECT
                    FLIGHT_DATE,
                    MONTH,
                    AIRLINE,
                    FLIGHT_NUMBER,
                    ORIGIN_AIRPORT,
                    DESTINATION_AIRPORT,
                    DEPARTURE_DELAY,
                    ARRIVAL_DELAY,
                    DISTANCE
                FROM berperingkat
                WHERE rn_global <= 2500 OR rn_maskapai <= 150
                ORDER BY ARRIVAL_DELAY DESC
                """,
                targets["sampel_top_delay.parquet"],
            )
    finally:
        con.close()

    return targets


def build_processed_dataset(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    force: bool = False,
) -> Path:
    """Memproses data mentah ke Silver (Parquet ZSTD terurut) + dimensi + lapisan Gold."""
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    target_flights = processed_dir / CLEAN_FLIGHTS_NAME
    if force or not target_flights.exists():
        raw_flights = raw_dir / "flights.parquet"
        LOG.info("Memproses Silver %s -> %s", raw_flights, target_flights)
        lf = _build_flights_lazyframe(raw_flights)
        tmp_out = target_flights.with_suffix(".parquet.part")
        lf.sink_parquet(
            tmp_out,
            compression="zstd",
            row_group_size=122_880,
        )
        os.replace(tmp_out, target_flights)

    for dim_name in DIMENSION_FILES:
        src = raw_dir / dim_name
        dst = processed_dir / dim_name
        if (force or not dst.exists()) and src.exists():
            shutil.copy2(src, dst)

    build_gold_aggregates(processed_dir=processed_dir, force=force)
    return processed_dir


def ensure_data_ready(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    force: bool = False,
) -> Path:
    """Memastikan seluruh Parquet Silver, dimensi, dan Gold siap dipakai."""
    processed_dir = Path(processed_dir)
    expected = (
        [processed_dir / CLEAN_FLIGHTS_NAME]
        + [processed_dir / name for name in DIMENSION_FILES]
        + [processed_dir / name for name in GOLD_FILES]
    )
    if not force and all(p.exists() and p.stat().st_size > 0 for p in expected):
        return processed_dir

    if not (processed_dir / CLEAN_FLIGHTS_NAME).exists() or force:
        download_raw_dataset(raw_dir=raw_dir)
    return build_processed_dataset(raw_dir=raw_dir, processed_dir=processed_dir, force=force)


def main(argv: list[str] | None = None) -> int:
    """Entrypoint CLI untuk menjalankan pipeline secara reprodusibel."""
    parser = argparse.ArgumentParser(description="Pipeline Silver + Gold US DOT Flight Delays 2015.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR, help="Direktori file Parquet mentah")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR, help="Direktori keluaran Parquet bersih")
    parser.add_argument("--force", action="store_true", help="Bangun ulang seluruh file Silver & Gold")
    parser.add_argument("--verbose", action="store_true", help="Tampilkan log DEBUG")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        stream=sys.stdout,
        force=True,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    t0 = time.perf_counter()
    try:
        out_dir = ensure_data_ready(raw_dir=args.raw_dir, processed_dir=args.processed_dir, force=args.force)
    except SkemaBerubah as exc:
        LOG.error("SkemaBerubah: %s", exc)
        return exc.kode_keluar
    except (FileNotFoundError, OSError) as exc:
        LOG.error("Gagal menyiapkan data: %s", exc)
        return 1

    elapsed = time.perf_counter() - t0
    LOG.info("Dataset Silver + Gold siap di %s (%.2f detik)", out_dir, elapsed)
    for file in sorted(out_dir.glob("*.parquet")):
        size_mb = file.stat().st_size / (1024 * 1024)
        LOG.info("  - %-30s %7.2f MB", file.name, size_mb)
    return 0


if __name__ == "__main__":
    sys.exit(main())
