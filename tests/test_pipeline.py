"""Test otomatis pipeline data (Silver + Gold) dan pelatihan model ML menggunakan pytest + tmp_path.

Jalankan dari akar repositori:
    pytest -q
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from src.model_delay import MODEL_ARTIFACTS, MODEL_EVAL_JSON, train_and_evaluate
from src.model_delay import main as model_main
from src.prepare_data import (
    CLEAN_FLIGHTS_NAME,
    GOLD_FILES,
    SkemaBerubah,
    build_processed_dataset,
)
from src.prepare_data import (
    main as prepare_main,
)


@pytest.fixture
def sample_raw_dir(tmp_path: Path) -> Path:
    """Membuat dataset Parquet sintetis kecil mengikuti skema resmi US DOT 2015."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)

    rows = []
    # 12 hari di Januari 2015 + 12 hari di November 2015 agar Silver, Gold, & split ML teruji penuh
    for bulan in (1, 11):
        for day in range(1, 13):
            arr_delay = 240 if (bulan == 1 and day == 10) else (5 if day % 2 == 0 else 25)
            rows.append(
                {
                    "YEAR": 2015,
                    "MONTH": bulan,
                    "DAY": day,
                    "DAY_OF_WEEK": ((day + 2) % 7) + 1,
                    "AIRLINE": " AA " if day % 2 == 0 else "DL",
                    "FLIGHT_NUMBER": 100 + bulan * 10 + day,
                    "TAIL_NUMBER": f"N{bulan}{day:02d}AA",
                    "ORIGIN_AIRPORT": "JFK",
                    "DESTINATION_AIRPORT": "LAX",
                    "SCHEDULED_DEPARTURE": "2400" if (bulan == 1 and day == 1) else "0830",
                    "DEPARTURE_TIME": "0835",
                    "DEPARTURE_DELAY": arr_delay - 2,
                    "TAXI_OUT": 15,
                    "WHEELS_OFF": "0850",
                    "SCHEDULED_TIME": 360,
                    "ELAPSED_TIME": 365,
                    "AIR_TIME": 340,
                    "DISTANCE": 2475,
                    "WHEELS_ON": "1130",
                    "TAXI_IN": 10,
                    "SCHEDULED_ARRIVAL": "1140",
                    "ARRIVAL_TIME": "1145",
                    "ARRIVAL_DELAY": arr_delay,
                    "DIVERTED": 0,
                    "CANCELLED": 0,
                    "CANCELLATION_REASON": None,
                    "AIR_SYSTEM_DELAY": 10 if arr_delay > 15 else None,
                    "SECURITY_DELAY": 0 if arr_delay > 15 else None,
                    "AIRLINE_DELAY": 15 if arr_delay > 15 else None,
                    "LATE_AIRCRAFT_DELAY": 0 if arr_delay > 15 else None,
                    "WEATHER_DELAY": 200 if (bulan == 1 and day == 10) else (0 if arr_delay > 15 else None),
                }
            )

    # Tambahkan 1 penerbangan dibatalkan (cuaca)
    rows.append(
        {
            "YEAR": 2015,
            "MONTH": 1,
            "DAY": 10,
            "DAY_OF_WEEK": 6,
            "AIRLINE": "AA",
            "FLIGHT_NUMBER": 999,
            "TAIL_NUMBER": "N999AA",
            "ORIGIN_AIRPORT": "JFK",
            "DESTINATION_AIRPORT": "ORD",
            "SCHEDULED_DEPARTURE": "1900",
            "DEPARTURE_TIME": None,
            "DEPARTURE_DELAY": None,
            "TAXI_OUT": None,
            "WHEELS_OFF": None,
            "SCHEDULED_TIME": 150,
            "ELAPSED_TIME": None,
            "AIR_TIME": None,
            "DISTANCE": 740,
            "WHEELS_ON": None,
            "TAXI_IN": None,
            "SCHEDULED_ARRIVAL": "2030",
            "ARRIVAL_TIME": None,
            "ARRIVAL_DELAY": None,
            "DIVERTED": 0,
            "CANCELLED": 1,
            "CANCELLATION_REASON": "B",
            "AIR_SYSTEM_DELAY": None,
            "SECURITY_DELAY": None,
            "AIRLINE_DELAY": None,
            "LATE_AIRCRAFT_DELAY": None,
            "WEATHER_DELAY": None,
        }
    )

    pl.DataFrame(rows).write_parquet(raw_dir / "flights.parquet")
    pl.DataFrame(
        {"IATA_CODE": ["AA", "DL"], "AIRLINE": ["American Airlines Inc.", "Delta Air Lines Inc."]}
    ).write_parquet(raw_dir / "airlines.parquet")
    pl.DataFrame(
        {
            "IATA_CODE": ["JFK", "LAX", "ORD"],
            "AIRPORT": ["John F. Kennedy Intl", "Los Angeles Intl", "O'Hare Intl"],
            "CITY": ["New York", "Los Angeles", "Chicago"],
            "STATE": ["NY", "CA", "IL"],
            "COUNTRY": ["USA", "USA", "USA"],
            "LATITUDE": [40.63975, 33.94254, 41.97960],
            "LONGITUDE": [-73.77893, -118.40807, -87.90446],
        }
    ).write_parquet(raw_dir / "airports.parquet")
    pl.DataFrame(
        {
            "CANCELLATION_REASON": ["A", "B", "C", "D"],
            "CANCELLATION_DESCRIPTION": ["Airline", "Weather", "NAS", "Security"],
        }
    ).write_parquet(raw_dir / "cancellation_codes.parquet")
    return raw_dir


def test_pipeline_kontrak_silver_dan_gold(sample_raw_dir: Path, tmp_path: Path) -> None:
    """Memastikan lapisan Silver dan 5 tabel Gold terbangun lengkap, bersih, dan konsisten."""
    out_dir = build_processed_dataset(raw_dir=sample_raw_dir, processed_dir=tmp_path / "processed")
    df = pl.read_parquet(out_dir / CLEAN_FLIGHTS_NAME)

    assert df.height == 25
    assert df["FLIGHT_DATE"].is_sorted()
    assert df["AIRLINE"].str.contains(r"^\s|\s$").sum() == 0, "Spasi berlebih pada AIRLINE harus dibersihkan"
    assert df.filter(pl.col("SCHEDULED_DEPARTURE") == "2400")["DEP_HOUR"].to_list() == [0]

    cancelled = df.filter(pl.col("CANCELLED") == 1)
    assert cancelled["IS_ONTIME"].null_count() == 1
    completed_ontime = df.filter((pl.col("CANCELLED") == 0) & (pl.col("ARRIVAL_DELAY") <= 15))
    assert completed_ontime["IS_ONTIME"].to_list() == [1] * completed_ontime.height

    for gold_name in GOLD_FILES:
        gold_path = out_dir / gold_name
        assert gold_path.exists() and gold_path.stat().st_size > 0, f"Tabel Gold {gold_name} harus ada"

    agg = pl.read_parquet(out_dir / "agg_harian_bandara.parquet")
    assert agg["total_penerbangan"].sum() == df.height
    assert agg["total_batal"].sum() == 1


def test_pipeline_idempoten(sample_raw_dir: Path, tmp_path: Path) -> None:
    """Menjalankan pipeline dua kali dengan input sama harus menghasilkan Silver & Gold identik."""
    proc = tmp_path / "processed"
    build_processed_dataset(raw_dir=sample_raw_dir, processed_dir=proc)
    silver1 = pl.read_parquet(proc / CLEAN_FLIGHTS_NAME)
    gold1 = pl.read_parquet(proc / "agg_harian_bandara.parquet")

    build_processed_dataset(raw_dir=sample_raw_dir, processed_dir=proc, force=True)
    silver2 = pl.read_parquet(proc / CLEAN_FLIGHTS_NAME)
    gold2 = pl.read_parquet(proc / "agg_harian_bandara.parquet")
    assert silver1.equals(silver2)
    assert gold1.equals(gold2)


def test_validasi_skema_fail_fast(sample_raw_dir: Path, tmp_path: Path) -> None:
    """Kolom wajib yang hilang harus menghentikan pipeline dengan SkemaBerubah (exit code 2)."""
    rusak = pl.read_parquet(sample_raw_dir / "flights.parquet").drop("ARRIVAL_DELAY")
    rusak.write_parquet(sample_raw_dir / "flights.parquet")

    with pytest.raises(SkemaBerubah, match="ARRIVAL_DELAY"):
        build_processed_dataset(raw_dir=sample_raw_dir, processed_dir=tmp_path / "processed")

    kode = prepare_main(["--raw-dir", str(sample_raw_dir), "--processed-dir", str(tmp_path / "processed")])
    assert kode == 2


def test_pipeline_ml_delay_end_to_end(sample_raw_dir: Path, tmp_path: Path) -> None:
    """Memastikan pelatihan model ML menghasilkan seluruh artefak evaluasi yang valid."""
    proc = build_processed_dataset(raw_dir=sample_raw_dir, processed_dir=tmp_path / "processed")
    ringkasan = train_and_evaluate(processed_dir=proc, max_train_rows=100, perm_sample_rows=12)

    for artifact in MODEL_ARTIFACTS:
        path = proc / artifact
        assert path.exists() and path.stat().st_size > 0, f"Artefak ML {artifact} harus dihasilkan"

    loaded = json.loads((proc / MODEL_EVAL_JSON).read_text(encoding="utf-8"))
    assert loaded["jumlah_fitur"] == 14
    assert 0.0 <= loaded["metrik_uji"]["roc_auc"] <= 1.0
    assert 0.0 <= loaded["metrik_uji"]["f1_score"] <= 1.0
    assert ringkasan["jumlah_baris_valid"] == 24

    # Pastikan CLI exit code 0
    assert model_main(["--processed-dir", str(proc), "--max-train-rows", "100"]) == 0
