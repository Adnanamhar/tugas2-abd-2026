"""Lapisan kueri backend (DuckDB) dan transformasi analitik (Polars) untuk Tugas 2.

Seluruh filter & agregasi berat dijalankan di DuckDB langsung di atas file Parquet
dengan parameter `?` yang aman dari SQL injection serta `con.cursor()` yang thread-safe.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import duckdb
import polars as pl

from src.prepare_data import CLEAN_FLIGHTS_NAME, PROCESSED_DIR, ensure_data_ready

ALLOWED_GRANULARITIES = {"day", "week", "month"}


def _execute_to_polars(
    con: duckdb.DuckDBPyConnection,
    sql: str,
    params: Sequence | None = None,
) -> pl.DataFrame:
    """Menjalankan SQL melalui cursor turunan (thread-safe) dan mengembalikan Polars DataFrame."""
    cur = con.cursor()
    try:
        param_list = list(params) if params else None
        try:
            return cur.sql(sql, params=param_list).pl()
        except AttributeError:
            res = cur.execute(sql, param_list) if param_list else cur.execute(sql)
            return pl.from_arrow(res.to_arrow_table())
    finally:
        cur.close()


def buat_koneksi(processed_dir: Path = PROCESSED_DIR, auto_prepare: bool = True) -> duckdb.DuckDBPyConnection:
    """Membuat koneksi DuckDB in-memory dengan VIEW di atas file Parquet teroptimasi."""
    processed_dir = Path(processed_dir)
    if auto_prepare:
        processed_dir = ensure_data_ready(processed_dir=processed_dir)

    flights_path = (processed_dir / CLEAN_FLIGHTS_NAME).as_posix()
    airlines_path = (processed_dir / "airlines.parquet").as_posix()
    airports_path = (processed_dir / "airports.parquet").as_posix()
    cancellations_path = (processed_dir / "cancellation_codes.parquet").as_posix()

    con = duckdb.connect()
    con.execute(f"CREATE OR REPLACE VIEW flights AS SELECT * FROM read_parquet('{flights_path}')")
    con.execute(f"CREATE OR REPLACE VIEW airlines AS SELECT * FROM read_parquet('{airlines_path}')")
    con.execute(f"CREATE OR REPLACE VIEW airports AS SELECT * FROM read_parquet('{airports_path}')")
    con.execute(f"CREATE OR REPLACE VIEW cancellation_codes AS SELECT * FROM read_parquet('{cancellations_path}')")
    return con


def bangun_filter(
    bulan: Sequence[int] | None = None,
    maskapai: Sequence[str] | None = None,
    state_asal: Sequence[str] | None = None,
    bandara_asal: Sequence[str] | None = None,
    tgl_awal: date | None = None,
    tgl_akhir: date | None = None,
    hanya_terlaksana: bool = False,
    table_alias: str = "f",
) -> tuple[str, list]:
    """Menyusun klausa WHERE berparameter (`?`) yang aman untuk filter dashboard."""
    prefix = f"{table_alias}." if table_alias else ""
    syarat: list[str] = []
    params: list = []

    if bulan:
        placeholders = ", ".join("?" * len(bulan))
        syarat.append(f"{prefix}MONTH IN ({placeholders})")
        params.extend(int(b) for b in bulan)

    if maskapai:
        placeholders = ", ".join("?" * len(maskapai))
        syarat.append(f"{prefix}AIRLINE IN ({placeholders})")
        params.extend(str(m) for m in maskapai)

    if state_asal:
        placeholders = ", ".join("?" * len(state_asal))
        syarat.append(
            f"{prefix}ORIGIN_AIRPORT IN (SELECT IATA_CODE FROM airports WHERE STATE IN ({placeholders}))"
        )
        params.extend(str(s) for s in state_asal)

    if bandara_asal:
        placeholders = ", ".join("?" * len(bandara_asal))
        syarat.append(f"{prefix}ORIGIN_AIRPORT IN ({placeholders})")
        params.extend(str(a) for a in bandara_asal)

    if tgl_awal is not None:
        syarat.append(f"{prefix}FLIGHT_DATE >= ?")
        params.append(tgl_awal)

    if tgl_akhir is not None:
        syarat.append(f"{prefix}FLIGHT_DATE <= ?")
        params.append(tgl_akhir)

    if hanya_terlaksana:
        syarat.append(f"{prefix}CANCELLED = 0 AND {prefix}DIVERTED = 0")

    where_sql = ("WHERE " + " AND ".join(syarat)) if syarat else ""
    return where_sql, params


def opsi_filter(con: duckdb.DuckDBPyConnection) -> dict:
    """Mengambil opsi filter unik untuk widget sidebar Streamlit."""
    rentang = _execute_to_polars(
        con,
        """
        SELECT
            MIN(FLIGHT_DATE) AS tgl_min,
            MAX(FLIGHT_DATE) AS tgl_max,
            LIST(DISTINCT MONTH ORDER BY MONTH) AS daftar_bulan
        FROM flights
        """,
    ).row(0, named=True)

    maskapai_df = _execute_to_polars(
        con,
        """
        SELECT IATA_CODE AS kode, AIRLINE AS nama
        FROM airlines
        ORDER BY AIRLINE
        """,
    )

    state_df = _execute_to_polars(
        con,
        """
        SELECT DISTINCT STATE AS state
        FROM airports
        WHERE STATE IS NOT NULL
        ORDER BY STATE
        """,
    )

    bandara_df = _execute_to_polars(
        con,
        """
        SELECT IATA_CODE AS kode, AIRPORT AS nama, CITY AS kota, STATE AS state
        FROM airports
        ORDER BY IATA_CODE
        """,
    )

    return {
        "tgl_min": rentang["tgl_min"],
        "tgl_max": rentang["tgl_max"],
        "daftar_bulan": rentang["daftar_bulan"],
        "maskapai": maskapai_df,
        "state_asal": state_df["state"].to_list(),
        "bandara_asal": bandara_df,
    }


def query_kpi(con: duckdb.DuckDBPyConnection, where: str = "", params: Sequence = ()) -> dict:
    """Menghitung metrik KPI utama penerbangan pada irisan filter aktif."""
    sql = f"""
        SELECT
            COUNT(*) AS total_penerbangan,
            SUM(CASE WHEN f.CANCELLED = 0 AND f.DIVERTED = 0 THEN 1 ELSE 0 END) AS penerbangan_terlaksana,
            SUM(CASE WHEN f.IS_ONTIME = 1 THEN 1 ELSE 0 END) AS penerbangan_tepat_waktu,
            ROUND(
                SUM(CASE WHEN f.IS_ONTIME = 1 THEN 1 ELSE 0 END) * 100.0
                / NULLIF(SUM(CASE WHEN f.CANCELLED = 0 AND f.DIVERTED = 0 THEN 1 ELSE 0 END), 0),
                2
            ) AS otp_persen,
            ROUND(AVG(f.ARRIVAL_DELAY), 2) AS rata_arr_delay,
            ROUND(MEDIAN(f.ARRIVAL_DELAY), 2) AS median_arr_delay,
            ROUND(AVG(f.DEPARTURE_DELAY), 2) AS rata_dep_delay,
            SUM(f.CANCELLED) AS total_batal,
            ROUND(SUM(f.CANCELLED) * 100.0 / NULLIF(COUNT(*), 0), 2) AS tingkat_batal_persen,
            SUM(f.DIVERTED) AS total_dialihkan,
            ROUND(AVG(f.DISTANCE), 1) AS rata_jarak_mil
        FROM flights f
        {where}
    """
    return _execute_to_polars(con, sql, params).row(0, named=True)


def query_tren_temporal(
    con: duckdb.DuckDBPyConnection,
    where: str = "",
    params: Sequence = (),
    granularitas: str = "day",
) -> pl.DataFrame:
    """Mengagregasi tren penerbangan & delay secara harian/mingguan/bulanan + MA 7 hari di Polars."""
    if granularitas not in ALLOWED_GRANULARITIES:
        raise ValueError(f"Granularitas harus salah satu dari {sorted(ALLOWED_GRANULARITIES)}")

    sql = f"""
        SELECT
            date_trunc('{granularitas}', f.FLIGHT_DATE)::DATE AS periode,
            COUNT(*) AS total_penerbangan,
            ROUND(AVG(f.ARRIVAL_DELAY), 2) AS rata_arr_delay,
            ROUND(AVG(f.DEPARTURE_DELAY), 2) AS rata_dep_delay,
            ROUND(
                SUM(CASE WHEN f.IS_ONTIME = 1 THEN 1 ELSE 0 END) * 100.0
                / NULLIF(SUM(CASE WHEN f.CANCELLED = 0 AND f.DIVERTED = 0 THEN 1 ELSE 0 END), 0),
                2
            ) AS otp_persen,
            ROUND(SUM(f.CANCELLED) * 100.0 / NULLIF(COUNT(*), 0), 2) AS tingkat_batal_persen
        FROM flights f
        {where}
        GROUP BY 1
        ORDER BY 1 ASC
    """
    df = _execute_to_polars(con, sql, params)
    if granularitas == "day" and df.height > 0:
        df = hitung_moving_average_polars(df, col_name="rata_arr_delay", window_size=7)
    return df


def query_pola_waktu(con: duckdb.DuckDBPyConnection, where: str = "", params: Sequence = ()) -> pl.DataFrame:
    """Mengagregasi pola kepadatan & delay berdasarkan hari dalam minggu dan jam keberangkatan."""
    extra_clause = "f.DEP_HOUR IS NOT NULL"
    where_full = f"{where} AND {extra_clause}" if where else f"WHERE {extra_clause}"
    sql = f"""
        SELECT
            f.DAY_OF_WEEK AS hari_ke,
            f.DEP_HOUR AS jam,
            COUNT(*) AS jumlah_penerbangan,
            ROUND(AVG(f.DEPARTURE_DELAY), 2) AS rata_dep_delay,
            ROUND(AVG(f.ARRIVAL_DELAY), 2) AS rata_arr_delay,
            ROUND(
                SUM(CASE WHEN f.IS_ONTIME = 1 THEN 1 ELSE 0 END) * 100.0
                / NULLIF(SUM(CASE WHEN f.CANCELLED = 0 AND f.DIVERTED = 0 THEN 1 ELSE 0 END), 0),
                2
            ) AS otp_persen
        FROM flights f
        {where_full}
        GROUP BY 1, 2
        ORDER BY 1, 2
    """
    return _execute_to_polars(con, sql, params)


def query_performa_maskapai(con: duckdb.DuckDBPyConnection, where: str = "", params: Sequence = ()) -> pl.DataFrame:
    """Menghitung metrik performa per maskapai melalui JOIN ke tabel dimensi airlines."""
    sql = f"""
        SELECT
            f.AIRLINE AS kode_maskapai,
            COALESCE(a.AIRLINE, f.AIRLINE) AS nama_maskapai,
            COUNT(*) AS total_penerbangan,
            ROUND(
                SUM(CASE WHEN f.IS_ONTIME = 1 THEN 1 ELSE 0 END) * 100.0
                / NULLIF(SUM(CASE WHEN f.CANCELLED = 0 AND f.DIVERTED = 0 THEN 1 ELSE 0 END), 0),
                2
            ) AS otp_persen,
            ROUND(AVG(f.ARRIVAL_DELAY), 2) AS rata_arr_delay,
            ROUND(AVG(f.DEPARTURE_DELAY), 2) AS rata_dep_delay,
            ROUND(SUM(f.CANCELLED) * 100.0 / NULLIF(COUNT(*), 0), 2) AS tingkat_batal_persen
        FROM flights f
        LEFT JOIN airlines a ON f.AIRLINE = a.IATA_CODE
        {where}
        GROUP BY 1, 2
        ORDER BY total_penerbangan DESC
    """
    return _execute_to_polars(con, sql, params)


def query_komposisi_delay(con: duckdb.DuckDBPyConnection, where: str = "", params: Sequence = ()) -> pl.DataFrame:
    """Mengagregasi total menit dan rata-rata 5 kategori penyebab keterlambatan per maskapai."""
    sql = f"""
        SELECT
            f.AIRLINE AS kode_maskapai,
            COALESCE(a.AIRLINE, f.AIRLINE) AS nama_maskapai,
            ROUND(SUM(COALESCE(f.AIRLINE_DELAY, 0)) / 60.0, 1) AS jam_airline_delay,
            ROUND(SUM(COALESCE(f.LATE_AIRCRAFT_DELAY, 0)) / 60.0, 1) AS jam_late_aircraft_delay,
            ROUND(SUM(COALESCE(f.AIR_SYSTEM_DELAY, 0)) / 60.0, 1) AS jam_air_system_delay,
            ROUND(SUM(COALESCE(f.WEATHER_DELAY, 0)) / 60.0, 1) AS jam_weather_delay,
            ROUND(SUM(COALESCE(f.SECURITY_DELAY, 0)) / 60.0, 1) AS jam_security_delay
        FROM flights f
        LEFT JOIN airlines a ON f.AIRLINE = a.IATA_CODE
        {where}
        GROUP BY 1, 2
        ORDER BY (
            jam_airline_delay + jam_late_aircraft_delay + jam_air_system_delay + jam_weather_delay + jam_security_delay
        ) DESC
    """
    return _execute_to_polars(con, sql, params)


def query_alasan_pembatalan(con: duckdb.DuckDBPyConnection, where: str = "", params: Sequence = ()) -> pl.DataFrame:
    """Menghitung distribusi penyebab pembatalan penerbangan berdasarkan kode alasan."""
    extra_clause = "f.CANCELLED = 1"
    where_full = f"{where} AND {extra_clause}" if where else f"WHERE {extra_clause}"
    sql = f"""
        SELECT
            COALESCE(f.CANCELLATION_REASON, '-') AS kode_alasan,
            COALESCE(c.CANCELLATION_DESCRIPTION, 'Tidak Diketahui') AS deskripsi_alasan,
            COUNT(*) AS jumlah_batal
        FROM flights f
        LEFT JOIN cancellation_codes c ON f.CANCELLATION_REASON = c.CANCELLATION_REASON
        {where_full}
        GROUP BY 1, 2
        ORDER BY jumlah_batal DESC
    """
    return _execute_to_polars(con, sql, params)


def query_peta_bandara(
    con: duckdb.DuckDBPyConnection,
    where: str = "",
    params: Sequence = (),
    min_flights: int = 50,
) -> pl.DataFrame:
    """Mengagregasi volume & rata-rata delay per bandara asal beserta koordinat peta."""
    sql = f"""
        SELECT
            f.ORIGIN_AIRPORT AS kode_bandara,
            ap.AIRPORT AS nama_bandara,
            ap.CITY AS kota,
            ap.STATE AS state,
            ap.LATITUDE AS latitude,
            ap.LONGITUDE AS longitude,
            COUNT(*) AS total_keberangkatan,
            ROUND(AVG(f.DEPARTURE_DELAY), 2) AS rata_dep_delay,
            ROUND(SUM(f.CANCELLED) * 100.0 / NULLIF(COUNT(*), 0), 2) AS tingkat_batal_persen
        FROM flights f
        INNER JOIN airports ap ON f.ORIGIN_AIRPORT = ap.IATA_CODE
        {where}
        GROUP BY 1, 2, 3, 4, 5, 6
        HAVING COUNT(*) >= ? AND ap.LATITUDE IS NOT NULL AND ap.LONGITUDE IS NOT NULL
        ORDER BY total_keberangkatan DESC
    """
    return _execute_to_polars(con, sql, [*params, int(min_flights)])


def query_top_rute(
    con: duckdb.DuckDBPyConnection,
    where: str = "",
    params: Sequence = (),
    min_flights: int = 300,
    limit: int = 15,
) -> pl.DataFrame:
    """Mengambil Top-N rute penerbangan dengan rata-rata arrival delay tertinggi."""
    sql = f"""
        SELECT
            f.ORIGIN_AIRPORT || ' -> ' || f.DESTINATION_AIRPORT AS rute,
            f.ORIGIN_AIRPORT AS asal,
            f.DESTINATION_AIRPORT AS tujuan,
            COUNT(*) AS total_penerbangan,
            ROUND(AVG(f.DISTANCE), 0) AS jarak_mil,
            ROUND(AVG(f.ARRIVAL_DELAY), 2) AS rata_arr_delay,
            ROUND(
                SUM(CASE WHEN f.IS_ONTIME = 1 THEN 1 ELSE 0 END) * 100.0
                / NULLIF(SUM(CASE WHEN f.CANCELLED = 0 AND f.DIVERTED = 0 THEN 1 ELSE 0 END), 0),
                2
            ) AS otp_persen
        FROM flights f
        {where}
        GROUP BY 1, 2, 3
        HAVING COUNT(*) >= ?
        ORDER BY rata_arr_delay DESC NULLS LAST
        LIMIT ?
    """
    return _execute_to_polars(con, sql, [*params, int(min_flights), int(limit)])


def query_sampel_delay(
    con: duckdb.DuckDBPyConnection,
    where: str = "",
    params: Sequence = (),
    limit: int = 500,
) -> pl.DataFrame:
    """Mengambil cuplikan Top-N penerbangan dengan arrival delay tertinggi (dibatasi LIMIT)."""
    extra_clause = "f.ARRIVAL_DELAY IS NOT NULL"
    where_full = f"{where} AND {extra_clause}" if where else f"WHERE {extra_clause}"
    sql = f"""
        SELECT
            f.FLIGHT_DATE AS tanggal,
            COALESCE(a.AIRLINE, f.AIRLINE) AS maskapai,
            f.FLIGHT_NUMBER AS nomor_penerbangan,
            f.ORIGIN_AIRPORT AS asal,
            f.DESTINATION_AIRPORT AS tujuan,
            f.DEPARTURE_DELAY AS delay_berangkat,
            f.ARRIVAL_DELAY AS delay_tiba,
            f.DISTANCE AS jarak_mil
        FROM flights f
        LEFT JOIN airlines a ON f.AIRLINE = a.IATA_CODE
        {where_full}
        ORDER BY f.ARRIVAL_DELAY DESC
        LIMIT ?
    """
    return _execute_to_polars(con, sql, [*params, int(limit)])


def hitung_moving_average_polars(
    df: pl.DataFrame,
    col_name: str = "rata_arr_delay",
    window_size: int = 7,
) -> pl.DataFrame:
    """Menghitung rata-rata bergerak (moving average) menggunakan Polars Expressions."""
    if df.is_empty():
        return df.with_columns(pl.lit(None, dtype=pl.Float64).alias(f"ma_{window_size}d"))
    return df.with_columns(
        pl.col(col_name)
        .rolling_mean(window_size=window_size, min_samples=1)
        .round(2)
        .alias(f"ma_{window_size}d")
    )


def deteksi_anomali_iqr_polars(
    df: pl.DataFrame,
    col_name: str = "rata_arr_delay",
    multiplier: float = 1.5,
) -> pl.DataFrame:
    """Mendeteksi nilai pencilan (outlier) menggunakan metode Interquartile Range (IQR) di Polars."""
    if df.height < 4:
        return df.with_columns(pl.lit(False).alias("is_outlier"))

    q1 = df[col_name].quantile(0.25)
    q3 = df[col_name].quantile(0.75)
    if q1 is None or q3 is None:
        return df.with_columns(pl.lit(False).alias("is_outlier"))

    iqr = q3 - q1
    lower_bound = q1 - (multiplier * iqr)
    upper_bound = q3 + (multiplier * iqr)

    return df.with_columns(
        ((pl.col(col_name) < lower_bound) | (pl.col(col_name) > upper_bound)).alias("is_outlier")
    )


def bangun_paket_dashboard(
    con: duckdb.DuckDBPyConnection,
    bulan: Sequence[int] | None = None,
    maskapai: Sequence[str] | None = None,
    state_asal: Sequence[str] | None = None,
    bandara_asal: Sequence[str] | None = None,
    tgl_awal: date | None = None,
    tgl_akhir: date | None = None,
    granularitas: str = "day",
    sampel_limit: int = 500,
) -> dict:
    """Mengumpulkan seluruh payload ringkas dashboard untuk satu kombinasi filter (siap di-cache)."""
    where, params = bangun_filter(
        bulan=bulan,
        maskapai=maskapai,
        state_asal=state_asal,
        bandara_asal=bandara_asal,
        tgl_awal=tgl_awal,
        tgl_akhir=tgl_akhir,
    )
    tren_harian = query_tren_temporal(con, where, params, granularitas="day")
    anomali_harian = deteksi_anomali_iqr_polars(tren_harian, col_name="rata_arr_delay").filter(
        pl.col("is_outlier")
    )
    tren = tren_harian if granularitas == "day" else query_tren_temporal(con, where, params, granularitas=granularitas)

    return {
        "kpi": query_kpi(con, where, params),
        "tren": tren,
        "anomali_harian": anomali_harian,
        "pola_waktu": query_pola_waktu(con, where, params),
        "maskapai": query_performa_maskapai(con, where, params),
        "komposisi_delay": query_komposisi_delay(con, where, params),
        "pembatalan": query_alasan_pembatalan(con, where, params),
        "peta_bandara": query_peta_bandara(con, where, params),
        "top_rute": query_top_rute(con, where, params),
        "sampel": query_sampel_delay(con, where, params, limit=sampel_limit),
    }


def ukur(fungsi, *args, **kwargs):
    """Menjalankan fungsi dan mengembalikan `(hasil, durasi_detik)` untuk keperluan benchmark."""
    t0 = time.perf_counter()
    hasil = fungsi(*args, **kwargs)
    return hasil, time.perf_counter() - t0
