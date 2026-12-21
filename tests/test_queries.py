"""Test otomatis lapisan kueri DuckDB & analitik Polars (`src/queries.py`).

Jalankan dari akar repositori:
    pytest -q
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import polars as pl
import pytest

from src.model_delay import train_and_evaluate
from src.prepare_data import CLEAN_FLIGHTS_NAME, DIMENSION_FILES, GOLD_FILES, build_processed_dataset
from src.queries import (
    DEFAULT_HF_DATASET,
    bangun_filter,
    bangun_paket_dashboard,
    buat_koneksi,
    deteksi_anomali_iqr_polars,
    hitung_moving_average_polars,
    opsi_filter,
    query_model_eval,
    sumber_data,
)


@pytest.fixture
def processed_sample_dir(tmp_path: Path) -> Path:
    """Membangun dataset Parquet sintetis (Silver + Gold + dimensi) di `tmp_path`."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)

    rows = []
    # Buat data lintas Jan (bulan 1) dan Nov (bulan 11) agar split & filter lintas bulan teruji
    for bulan in (1, 11):
        for day in range(1, 16):
            arr_delay = 220 if (bulan == 1 and day == 10) else (4 if day % 2 == 0 else 28)
            origin = "JFK" if day % 3 != 0 else "ORD"
            dest = "LAX" if origin == "JFK" else "JFK"
            airline = "AA" if day % 2 == 0 else "DL"
            rows.append(
                {
                    "YEAR": 2015,
                    "MONTH": bulan,
                    "DAY": day,
                    "DAY_OF_WEEK": ((day + bulan) % 7) + 1,
                    "AIRLINE": airline,
                    "FLIGHT_NUMBER": 200 + bulan * 10 + day,
                    "TAIL_NUMBER": f"N{bulan}{day:02d}AA",
                    "ORIGIN_AIRPORT": origin,
                    "DESTINATION_AIRPORT": dest,
                    "SCHEDULED_DEPARTURE": "0630" if day % 2 == 0 else "1930",
                    "DEPARTURE_TIME": "0635",
                    "DEPARTURE_DELAY": arr_delay - 3,
                    "TAXI_OUT": 14,
                    "WHEELS_OFF": "0650",
                    "SCHEDULED_TIME": 350 if origin == "JFK" else 140,
                    "ELAPSED_TIME": 355 if origin == "JFK" else 145,
                    "AIR_TIME": 330 if origin == "JFK" else 120,
                    "DISTANCE": 2475 if origin == "JFK" else 740,
                    "WHEELS_ON": "1130",
                    "TAXI_IN": 9,
                    "SCHEDULED_ARRIVAL": "1140",
                    "ARRIVAL_TIME": "1145",
                    "ARRIVAL_DELAY": arr_delay,
                    "DIVERTED": 0,
                    "CANCELLED": 0,
                    "CANCELLATION_REASON": None,
                    "AIR_SYSTEM_DELAY": 8 if arr_delay > 15 else None,
                    "SECURITY_DELAY": 0 if arr_delay > 15 else None,
                    "AIRLINE_DELAY": 12 if arr_delay > 15 else None,
                    "LATE_AIRCRAFT_DELAY": 8 if arr_delay > 15 else None,
                    "WEATHER_DELAY": 180 if (bulan == 1 and day == 10) else (0 if arr_delay > 15 else None),
                }
            )

    # Tambahkan 2 penerbangan dibatalkan (cuaca & maskapai)
    for idx, (bulan, reason, origin) in enumerate([(1, "B", "JFK"), (11, "A", "ORD")]):
        rows.append(
            {
                "YEAR": 2015,
                "MONTH": bulan,
                "DAY": 10,
                "DAY_OF_WEEK": 6,
                "AIRLINE": "AA",
                "FLIGHT_NUMBER": 990 + idx,
                "TAIL_NUMBER": f"N99{idx}AA",
                "ORIGIN_AIRPORT": origin,
                "DESTINATION_AIRPORT": "LAX",
                "SCHEDULED_DEPARTURE": "1845",
                "DEPARTURE_TIME": None,
                "DEPARTURE_DELAY": None,
                "TAXI_OUT": None,
                "WHEELS_OFF": None,
                "SCHEDULED_TIME": 350,
                "ELAPSED_TIME": None,
                "AIR_TIME": None,
                "DISTANCE": 2475,
                "WHEELS_ON": None,
                "TAXI_IN": None,
                "SCHEDULED_ARRIVAL": "2145",
                "ARRIVAL_TIME": None,
                "ARRIVAL_DELAY": None,
                "DIVERTED": 0,
                "CANCELLED": 1,
                "CANCELLATION_REASON": reason,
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
            "CANCELLATION_DESCRIPTION": ["Airline/Carrier", "Weather", "National Air System", "Security"],
        }
    ).write_parquet(raw_dir / "cancellation_codes.parquet")

    return build_processed_dataset(raw_dir=raw_dir, processed_dir=tmp_path / "processed")


def test_kpi_gold_setara_persis_dengan_silver(processed_sample_dir: Path) -> None:
    """Memastikan seluruh metrik KPI dari tabel Gold identik 100% dengan tabel Silver."""
    con_silver = duckdb.connect()
    silver_kpi = con_silver.execute(
        f"""
        SELECT
            COUNT(*)::BIGINT,
            SUM(CASE WHEN CANCELLED = 0 AND DIVERTED = 0 THEN 1 ELSE 0 END)::BIGINT,
            SUM(CASE WHEN IS_ONTIME = 1 THEN 1 ELSE 0 END)::BIGINT,
            ROUND(
                SUM(CASE WHEN IS_ONTIME = 1 THEN 1 ELSE 0 END) * 100.0
                / NULLIF(SUM(CASE WHEN CANCELLED = 0 AND DIVERTED = 0 THEN 1 ELSE 0 END), 0),
                2
            ),
            ROUND(AVG(ARRIVAL_DELAY), 2),
            ROUND(AVG(DEPARTURE_DELAY), 2),
            SUM(CANCELLED)::BIGINT,
            ROUND(SUM(CANCELLED) * 100.0 / NULLIF(COUNT(*), 0), 2),
            ROUND(AVG(DISTANCE), 1)
        FROM read_parquet('{(processed_sample_dir / CLEAN_FLIGHTS_NAME).as_posix()}')
        """
    ).fetchone()
    con_silver.close()

    con = buat_koneksi(processed_dir=processed_sample_dir, auto_prepare=False, hf_dataset="")
    try:
        paket = bangun_paket_dashboard(con, granularitas="day")
        kpi = paket["kpi"]
        gold_kpi = (
            kpi["total_penerbangan"],
            kpi["penerbangan_terlaksana"],
            kpi["penerbangan_tepat_waktu"],
            kpi["otp_persen"],
            kpi["rata_arr_delay"],
            kpi["rata_dep_delay"],
            kpi["total_batal"],
            kpi["tingkat_batal_persen"],
            kpi["rata_jarak_mil"],
        )
        assert gold_kpi == silver_kpi
    finally:
        con.close()


def test_keamanan_sql_injection_dan_filter_kombinasi(processed_sample_dir: Path) -> None:
    """Memastikan filter berparameter aman dari SQL injection serta irisan filter bekerja akurat."""
    con = buat_koneksi(processed_dir=processed_sample_dir, auto_prepare=False, hf_dataset="")
    try:
        payload = "AA' OR '1'='1"
        where, params = bangun_filter(maskapai=[payload])
        assert payload not in where
        assert params == [payload]

        paket_inj = bangun_paket_dashboard(con, maskapai=[payload])
        assert paket_inj["kpi"]["total_penerbangan"] == 0

        # Filter spesifik bandara ORD pada bulan 11
        paket_ord = bangun_paket_dashboard(
            con,
            bulan=[11],
            bandara_asal=["ORD"],
            tgl_awal=date(2015, 11, 1),
            tgl_akhir=date(2015, 11, 30),
        )
        assert paket_ord["kpi"]["total_penerbangan"] == 6
        assert paket_ord["kpi"]["total_batal"] == 1
        assert paket_ord["peta_bandara"]["kode_bandara"].to_list() == ["ORD"]
        assert paket_ord["pola_waktu"]["jumlah_penerbangan"].sum() == 6

        # Irisan bulan & rentang tanggal yang tidak saling beririsan harus menghasilkan 0 baris
        paket_kosong = bangun_paket_dashboard(
            con,
            bulan=[1],
            tgl_awal=date(2015, 11, 1),
            tgl_akhir=date(2015, 11, 30),
        )
        assert paket_kosong["kpi"]["total_penerbangan"] == 0
        assert paket_kosong["pola_waktu"].is_empty()
        assert paket_kosong["top_rute"].is_empty()
    finally:
        con.close()


def test_opsi_filter_dan_evaluasi_model_terintegrasi(processed_sample_dir: Path) -> None:
    """Memastikan opsi_filter() dan query_model_eval() menangani kondisi sebelum dan sesudah ML."""
    con = buat_koneksi(processed_dir=processed_sample_dir, auto_prepare=False, hf_dataset="")
    try:
        opsi = opsi_filter(con)
        assert opsi["tgl_min"] == date(2015, 1, 1)
        assert opsi["tgl_max"] == date(2015, 11, 15)
        assert opsi["daftar_bulan"] == [1, 11]
        assert opsi["maskapai"].height == 2
        assert query_model_eval(con, processed_dir=processed_sample_dir, hf_dataset="")["tersedia"] is False
    finally:
        con.close()

    # Latih model pada dataset sintetis lalu pastikan query_model_eval() memuat semua artefak
    train_and_evaluate(processed_dir=processed_sample_dir, max_train_rows=100, perm_sample_rows=15)
    con2 = buat_koneksi(processed_dir=processed_sample_dir, auto_prepare=False, hf_dataset="")
    try:
        ml = query_model_eval(con2, processed_dir=processed_sample_dir, hf_dataset="")
        assert ml["tersedia"] is True
        assert ml["confusion_matrix"].height == 4
        assert ml["feature_importance"].height == 14
        assert not ml["risiko_jam"].is_empty()
        assert not ml["risiko_maskapai"].is_empty()
    finally:
        con2.close()


def test_polars_moving_average_dan_iqr() -> None:
    """Menguji helper Polars moving average dan deteksi outlier IQR pada deret angka."""
    df = pl.DataFrame({"nilai": [10.0, 11.0, 10.5, 9.8, 10.2, 11.1, 100.0]})
    ma = hitung_moving_average_polars(df, col_name="nilai", window_size=3)
    assert "ma_3d" in ma.columns
    assert ma["ma_3d"].null_count() == 0

    iqr = deteksi_anomali_iqr_polars(df, col_name="nilai")
    assert iqr.filter(pl.col("is_outlier"))["nilai"].to_list() == [100.0]


def test_sumber_data_otomatis_lokal_dan_hf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Memastikan sumber_data() memilih lokal bila Gold lengkap, env HF_DATASET, atau default HF."""
    monkeypatch.delenv("HF_DATASET", raising=False)

    # Direktori kosong -> otomatis fallback ke HuggingFace Datasets default (Streamlit Cloud)
    kosong = sumber_data(processed_dir=tmp_path)
    assert kosong["mode"] == "hf_datasets"
    assert kosong["agg_harian_bandara"] == f"hf://datasets/{DEFAULT_HF_DATASET}/agg_harian_bandara.parquet"

    # Paksa mode lokal via hf_dataset=""
    paksa_lokal = sumber_data(processed_dir=tmp_path, hf_dataset="")
    assert paksa_lokal["mode"] == "lokal"

    # Jika seluruh file dimensi + Gold tersedia di lokal -> otomatis pilih mode lokal
    for name in (*DIMENSION_FILES, *GOLD_FILES):
        (tmp_path / name).write_bytes(b"ok")
    lengkap_lokal = sumber_data(processed_dir=tmp_path)
    assert lengkap_lokal["mode"] == "lokal"
    assert lengkap_lokal["agg_harian_bandara"].endswith("agg_harian_bandara.parquet")

    # Environment variable HF_DATASET mengesampingkan direktori lokal
    monkeypatch.setenv("HF_DATASET", "pengguna/dataset-custom")
    override = sumber_data(processed_dir=tmp_path)
    assert override["mode"] == "hf_datasets"
    assert override["agg_harian_bandara"] == "hf://datasets/pengguna/dataset-custom/agg_harian_bandara.parquet"

