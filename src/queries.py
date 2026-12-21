"""Lapisan kueri backend (DuckDB) dan transformasi analitik (Polars) untuk Tugas 2.

Seluruh filter & agregasi dijalankan di DuckDB langsung di atas lapisan Parquet Gold
(lokal maupun HuggingFace Datasets lewat protokol `hf://`) dengan parameter `?` yang
aman dari SQL injection, `con.cursor()` yang thread-safe, serta batas memori eksplisit
(`memory_limit = '400MB'`) agar stabil di tier gratis Streamlit Community Cloud (~1 GB RAM).

Prioritas penentuan sumber data (`sumber_data()`):
    1. Argumen `hf_dataset` eksplisit atau environment variable `HF_DATASET` -> `hf://datasets/<repo>`
    2. Direktori lokal `data/processed/` jika seluruh file Gold + dimensi tersedia
    3. Default publik `DEFAULT_HF_DATASET` (`hf://datasets/Adnanamharr/us-dot-flights-2015-clean`)
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path

import duckdb
import polars as pl

from src.model_delay import (
    MODEL_CM_PARQUET,
    MODEL_EVAL_JSON,
    MODEL_FI_PARQUET,
    MODEL_JAM_PARQUET,
    MODEL_MASKAPAI_PARQUET,
)
from src.prepare_data import (
    CLEAN_FLIGHTS_NAME,
    DIMENSION_FILES,
    GOLD_FILES,
    PROCESSED_DIR,
    ensure_data_ready,
)

DEFAULT_HF_DATASET = "Adnanamharr/us-dot-flights-2015-clean"
ALLOWED_GRANULARITIES = {"day", "week", "month"}
TAHUN_MIN_TGL = date(2015, 1, 1)
TAHUN_MAX_TGL = date(2015, 12, 31)

_MODEL_PARQUET_TABLES = (
    ("model_confusion_matrix", MODEL_CM_PARQUET),
    ("model_feature_importance", MODEL_FI_PARQUET),
    ("model_risiko_jam", MODEL_JAM_PARQUET),
    ("model_risiko_maskapai", MODEL_MASKAPAI_PARQUET),
)


def _gold_lengkap_lokal(processed_dir: Path) -> bool:
    """Memeriksa apakah seluruh file dimensi dan Gold tersedia secara lokal."""
    wajib = [*DIMENSION_FILES, *GOLD_FILES]
    return all((processed_dir / name).exists() and (processed_dir / name).stat().st_size > 0 for name in wajib)


def _bangun_peta_sumber(mode: str, prefix: str, https_prefix: str | None = None) -> dict[str, str]:
    """Menyusun dictionary jalur seluruh file dimensi, Gold, Silver, dan artefak ML."""
    peta = {
        "mode": mode,
        "label": prefix,
        "flights": f"{prefix}/{CLEAN_FLIGHTS_NAME}",
        "airlines": f"{prefix}/airlines.parquet",
        "airports": f"{prefix}/airports.parquet",
        "cancellation_codes": f"{prefix}/cancellation_codes.parquet",
        "agg_harian_bandara": f"{prefix}/agg_harian_bandara.parquet",
        "agg_pola_waktu": f"{prefix}/agg_pola_waktu.parquet",
        "agg_pembatalan": f"{prefix}/agg_pembatalan.parquet",
        "agg_rute": f"{prefix}/agg_rute.parquet",
        "sampel_top_delay": f"{prefix}/sampel_top_delay.parquet",
        "model_confusion_matrix": f"{prefix}/{MODEL_CM_PARQUET}",
        "model_feature_importance": f"{prefix}/{MODEL_FI_PARQUET}",
        "model_risiko_jam": f"{prefix}/{MODEL_JAM_PARQUET}",
        "model_risiko_maskapai": f"{prefix}/{MODEL_MASKAPAI_PARQUET}",
        "model_eval": f"{https_prefix}/{MODEL_EVAL_JSON}" if https_prefix else f"{prefix}/{MODEL_EVAL_JSON}",
    }
    return peta


def sumber_data(processed_dir: Path = PROCESSED_DIR, hf_dataset: str | None = None) -> dict[str, str]:
    """Menentukan sumber Parquet aktif (`hf_datasets` lewat `hf://` atau `lokal`)."""
    processed_dir = Path(processed_dir)

    if hf_dataset is not None:
        repo = hf_dataset.strip().strip("/")
        if repo:
            return _bangun_peta_sumber(
                mode="hf_datasets",
                prefix=f"hf://datasets/{repo}",
                https_prefix=f"https://huggingface.co/datasets/{repo}/resolve/main",
            )
        return _bangun_peta_sumber(mode="lokal", prefix=processed_dir.as_posix())

    env_repo = os.environ.get("HF_DATASET", "").strip().strip("/")
    if env_repo:
        return _bangun_peta_sumber(
            mode="hf_datasets",
            prefix=f"hf://datasets/{env_repo}",
            https_prefix=f"https://huggingface.co/datasets/{env_repo}/resolve/main",
        )

    if _gold_lengkap_lokal(processed_dir):
        return _bangun_peta_sumber(mode="lokal", prefix=processed_dir.as_posix())

    return _bangun_peta_sumber(
        mode="hf_datasets",
        prefix=f"hf://datasets/{DEFAULT_HF_DATASET}",
        https_prefix=f"https://huggingface.co/datasets/{DEFAULT_HF_DATASET}/resolve/main",
    )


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


def _muat_httpfs(con: duckdb.DuckDBPyConnection) -> None:
    """Memuat ekstensi httpfs DuckDB agar protokol `hf://` dapat dibaca (dengan fallback `/tmp`)."""
    try:
        con.execute("LOAD httpfs")
    except duckdb.Error:
        try:
            con.execute("INSTALL httpfs")
            con.execute("LOAD httpfs")
        except duckdb.Error:
            con.execute("SET extension_directory = '/tmp/duckdb_ext'")
            con.execute("INSTALL httpfs")
            con.execute("LOAD httpfs")
    con.execute("SET enable_object_cache = true")


def _muat_tabel_opsional(con: duckdb.DuckDBPyConnection, nama_tabel: str, jalur: str) -> bool:
    """Memuat tabel Parquet opsional (mis. artefak ML) tanpa menggagalkan koneksi bila belum ada."""
    try:
        con.execute(f"CREATE OR REPLACE TABLE {nama_tabel} AS SELECT * FROM read_parquet(?)", [jalur])
        return True
    except duckdb.Error:
        return False


def buat_koneksi(
    processed_dir: Path = PROCESSED_DIR,
    auto_prepare: bool = True,
    hf_dataset: str | None = None,
) -> duckdb.DuckDBPyConnection:
    """Membuat koneksi DuckDB in-memory hemat RAM dengan tabel dimensi, Gold, dan artefak ML."""
    sumber = sumber_data(processed_dir=processed_dir, hf_dataset=hf_dataset)
    con = duckdb.connect()
    con.execute("SET enable_progress_bar = false")
    con.execute("SET memory_limit = '400MB'")
    con.execute("SET threads = 2")

    if sumber["mode"] == "hf_datasets":
        _muat_httpfs(con)
    else:
        processed_dir = Path(processed_dir)
        if auto_prepare and not _gold_lengkap_lokal(processed_dir):
            processed_dir = ensure_data_ready(processed_dir=processed_dir)
            sumber = sumber_data(processed_dir=processed_dir, hf_dataset="")

    # Muat 3 tabel dimensi (~18 KB) dan 5 tabel Gold (~9,6 MB) ke memori sekali untuk kueri milidetik
    for dim_name in DIMENSION_FILES:
        tbl = dim_name.removesuffix(".parquet")
        con.execute(f"CREATE OR REPLACE TABLE {tbl} AS SELECT * FROM read_parquet(?)", [sumber[tbl]])

    for gold_name in GOLD_FILES:
        tbl = gold_name.removesuffix(".parquet")
        con.execute(f"CREATE OR REPLACE TABLE {tbl} AS SELECT * FROM read_parquet(?)", [sumber[tbl]])

    # Muat artefak evaluasi ML jika tersedia (opsional agar uji parsial tetap berjalan)
    for tbl, _ in _MODEL_PARQUET_TABLES:
        _muat_tabel_opsional(con, tbl, sumber[tbl])

    return con


def _bulan_efektif(
    bulan: Sequence[int] | None,
    tgl_awal: date | None,
    tgl_akhir: date | None,
) -> list[int] | None:
    """Menghitung irisan bulan aktif untuk tabel Gold bergranularitas bulan (pola waktu & rute)."""
    rentang_bulan: set[int] | None = None
    if tgl_awal is not None or tgl_akhir is not None:
        awal = tgl_awal or TAHUN_MIN_TGL
        akhir = tgl_akhir or TAHUN_MAX_TGL
        if awal > akhir:
            return [-1]
        rentang_bulan = set(range(awal.month, akhir.month + 1))

    pilihan_bulan = {int(b) for b in bulan} if bulan else None

    if rentang_bulan is not None and pilihan_bulan is not None:
        irisan = sorted(rentang_bulan & pilihan_bulan)
        return irisan if irisan else [-1]
    if pilihan_bulan is not None:
        return sorted(pilihan_bulan)
    if rentang_bulan is not None and len(rentang_bulan) < 12:
        return sorted(rentang_bulan)
    return None


def bangun_filter(
    bulan: Sequence[int] | None = None,
    maskapai: Sequence[str] | None = None,
    state_asal: Sequence[str] | None = None,
    bandara_asal: Sequence[str] | None = None,
    tgl_awal: date | None = None,
    tgl_akhir: date | None = None,
    hanya_terlaksana: bool = False,
    table_alias: str = "f",
    punya_tanggal: bool = True,
) -> tuple[str, list]:
    """Menyusun klausa WHERE berparameter (`?`) yang aman dari SQL injection untuk tabel Gold."""
    prefix = f"{table_alias}." if table_alias else ""
    syarat: list[str] = []
    params: list = []

    if punya_tanggal:
        if bulan:
            placeholders = ", ".join("?" * len(bulan))
            syarat.append(f"{prefix}MONTH IN ({placeholders})")
            params.extend(int(b) for b in bulan)
        if tgl_awal is not None:
            syarat.append(f"{prefix}FLIGHT_DATE >= ?")
            params.append(tgl_awal)
        if tgl_akhir is not None:
            syarat.append(f"{prefix}FLIGHT_DATE <= ?")
            params.append(tgl_akhir)
    else:
        bulan_list = _bulan_efektif(bulan=bulan, tgl_awal=tgl_awal, tgl_akhir=tgl_akhir)
        if bulan_list is not None:
            placeholders = ", ".join("?" * len(bulan_list))
            syarat.append(f"{prefix}MONTH IN ({placeholders})")
            params.extend(bulan_list)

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

    if hanya_terlaksana:
        syarat.append(f"{prefix}penerbangan_terlaksana > 0")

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
        FROM agg_harian_bandara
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
    """Menghitung metrik KPI utama penerbangan pada irisan filter aktif dari lapisan Gold."""
    sql = f"""
        SELECT
            COALESCE(SUM(f.total_penerbangan), 0)::BIGINT AS total_penerbangan,
            COALESCE(SUM(f.penerbangan_terlaksana), 0)::BIGINT AS penerbangan_terlaksana,
            COALESCE(SUM(f.penerbangan_tepat_waktu), 0)::BIGINT AS penerbangan_tepat_waktu,
            ROUND(
                SUM(f.penerbangan_tepat_waktu) * 100.0
                / NULLIF(SUM(f.penerbangan_terlaksana), 0),
                2
            ) AS otp_persen,
            ROUND(SUM(f.sum_arr_delay) / NULLIF(SUM(f.cnt_arr_delay), 0), 2) AS rata_arr_delay,
            ROUND(SUM(f.sum_dep_delay) / NULLIF(SUM(f.cnt_dep_delay), 0), 2) AS rata_dep_delay,
            COALESCE(SUM(f.total_batal), 0)::BIGINT AS total_batal,
            ROUND(SUM(f.total_batal) * 100.0 / NULLIF(SUM(f.total_penerbangan), 0), 2) AS tingkat_batal_persen,
            COALESCE(SUM(f.total_dialihkan), 0)::BIGINT AS total_dialihkan,
            ROUND(SUM(f.sum_distance) / NULLIF(SUM(f.cnt_distance), 0), 1) AS rata_jarak_mil
        FROM agg_harian_bandara f
        {where}
    """
    return _execute_to_polars(con, sql, params).row(0, named=True)


def _hitung_kpi_pembanding(
    con: duckdb.DuckDBPyConnection,
    bulan: Sequence[int] | None,
    maskapai: Sequence[str] | None,
    state_asal: Sequence[str] | None,
    bandara_asal: Sequence[str] | None,
    tgl_awal: date | None,
    tgl_akhir: date | None,
) -> tuple[dict | None, str | None]:
    """Menghitung KPI periode sebelumnya (atau baseline nasional jika rentang setahun penuh difilter)."""
    if tgl_awal is not None and tgl_akhir is not None and not bulan:
        panjang = tgl_akhir - tgl_awal
        lalu_akhir = tgl_awal - timedelta(days=1)
        lalu_awal = lalu_akhir - panjang
        if lalu_akhir >= TAHUN_MIN_TGL:
            where_lalu, params_lalu = bangun_filter(
                maskapai=maskapai,
                state_asal=state_asal,
                bandara_asal=bandara_asal,
                tgl_awal=max(lalu_awal, TAHUN_MIN_TGL),
                tgl_akhir=lalu_akhir,
            )
            kpi_lalu = query_kpi(con, where_lalu, params_lalu)
            if kpi_lalu["total_penerbangan"]:
                return kpi_lalu, "vs periode sebelumnya"

    if maskapai or state_asal or bandara_asal or bulan:
        where_base, params_base = bangun_filter(tgl_awal=tgl_awal, tgl_akhir=tgl_akhir)
        return query_kpi(con, where_base, params_base), "vs rata-rata nasional"

    return None, None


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
            SUM(f.total_penerbangan)::BIGINT AS total_penerbangan,
            ROUND(SUM(f.sum_arr_delay) / NULLIF(SUM(f.cnt_arr_delay), 0), 2) AS rata_arr_delay,
            ROUND(SUM(f.sum_dep_delay) / NULLIF(SUM(f.cnt_dep_delay), 0), 2) AS rata_dep_delay,
            ROUND(
                SUM(f.penerbangan_tepat_waktu) * 100.0
                / NULLIF(SUM(f.penerbangan_terlaksana), 0),
                2
            ) AS otp_persen,
            ROUND(SUM(f.total_batal) * 100.0 / NULLIF(SUM(f.total_penerbangan), 0), 2) AS tingkat_batal_persen
        FROM agg_harian_bandara f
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
    sql = f"""
        SELECT
            f.DAY_OF_WEEK AS hari_ke,
            f.DEP_HOUR AS jam,
            SUM(f.jumlah_penerbangan)::BIGINT AS jumlah_penerbangan,
            ROUND(SUM(f.sum_dep_delay) / NULLIF(SUM(f.cnt_dep_delay), 0), 2) AS rata_dep_delay,
            ROUND(SUM(f.sum_arr_delay) / NULLIF(SUM(f.cnt_arr_delay), 0), 2) AS rata_arr_delay,
            ROUND(
                SUM(f.penerbangan_tepat_waktu) * 100.0
                / NULLIF(SUM(f.penerbangan_terlaksana), 0),
                2
            ) AS otp_persen
        FROM agg_pola_waktu f
        {where}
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
            SUM(f.total_penerbangan)::BIGINT AS total_penerbangan,
            ROUND(
                SUM(f.penerbangan_tepat_waktu) * 100.0
                / NULLIF(SUM(f.penerbangan_terlaksana), 0),
                2
            ) AS otp_persen,
            ROUND(SUM(f.sum_arr_delay) / NULLIF(SUM(f.cnt_arr_delay), 0), 2) AS rata_arr_delay,
            ROUND(SUM(f.sum_dep_delay) / NULLIF(SUM(f.cnt_dep_delay), 0), 2) AS rata_dep_delay,
            ROUND(SUM(f.total_batal) * 100.0 / NULLIF(SUM(f.total_penerbangan), 0), 2) AS tingkat_batal_persen
        FROM agg_harian_bandara f
        LEFT JOIN airlines a ON f.AIRLINE = a.IATA_CODE
        {where}
        GROUP BY 1, 2
        ORDER BY total_penerbangan DESC
    """
    return _execute_to_polars(con, sql, params)


def query_komposisi_delay(con: duckdb.DuckDBPyConnection, where: str = "", params: Sequence = ()) -> pl.DataFrame:
    """Mengagregasi total jam 5 kategori penyebab keterlambatan per maskapai."""
    sql = f"""
        SELECT
            f.AIRLINE AS kode_maskapai,
            COALESCE(a.AIRLINE, f.AIRLINE) AS nama_maskapai,
            ROUND(SUM(f.sum_airline_delay) / 60.0, 1) AS jam_airline_delay,
            ROUND(SUM(f.sum_late_aircraft_delay) / 60.0, 1) AS jam_late_aircraft_delay,
            ROUND(SUM(f.sum_air_system_delay) / 60.0, 1) AS jam_air_system_delay,
            ROUND(SUM(f.sum_weather_delay) / 60.0, 1) AS jam_weather_delay,
            ROUND(SUM(f.sum_security_delay) / 60.0, 1) AS jam_security_delay
        FROM agg_harian_bandara f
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
    sql = f"""
        SELECT
            f.CANCELLATION_REASON AS kode_alasan,
            COALESCE(c.CANCELLATION_DESCRIPTION, 'Tidak Diketahui') AS deskripsi_alasan,
            SUM(f.jumlah_batal)::BIGINT AS jumlah_batal
        FROM agg_pembatalan f
        LEFT JOIN cancellation_codes c ON f.CANCELLATION_REASON = c.CANCELLATION_REASON
        {where}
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
            SUM(f.total_penerbangan)::BIGINT AS total_keberangkatan,
            ROUND(SUM(f.sum_dep_delay) / NULLIF(SUM(f.cnt_dep_delay), 0), 2) AS rata_dep_delay,
            ROUND(SUM(f.total_batal) * 100.0 / NULLIF(SUM(f.total_penerbangan), 0), 2) AS tingkat_batal_persen
        FROM agg_harian_bandara f
        INNER JOIN airports ap ON f.ORIGIN_AIRPORT = ap.IATA_CODE
        {where}
        GROUP BY 1, 2, 3, 4, 5, 6
        HAVING SUM(f.total_penerbangan) >= ? AND ap.LATITUDE IS NOT NULL AND ap.LONGITUDE IS NOT NULL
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
            SUM(f.total_penerbangan)::BIGINT AS total_penerbangan,
            ROUND(SUM(f.sum_distance) / NULLIF(SUM(f.cnt_distance), 0), 0) AS jarak_mil,
            ROUND(SUM(f.sum_arr_delay) / NULLIF(SUM(f.cnt_arr_delay), 0), 2) AS rata_arr_delay,
            ROUND(
                SUM(f.penerbangan_tepat_waktu) * 100.0
                / NULLIF(SUM(f.penerbangan_terlaksana), 0),
                2
            ) AS otp_persen
        FROM agg_rute f
        {where}
        GROUP BY 1, 2, 3
        HAVING SUM(f.total_penerbangan) >= ?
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
    """Mengambil cuplikan Top-N penerbangan dengan arrival delay tertinggi dari tabel Gold."""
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
        FROM sampel_top_delay f
        LEFT JOIN airlines a ON f.AIRLINE = a.IATA_CODE
        {where}
        ORDER BY f.ARRIVAL_DELAY DESC
        LIMIT ?
    """
    return _execute_to_polars(con, sql, [*params, int(limit)])


def _baca_json_model(jalur_atau_url: str) -> dict | None:
    """Membaca berkas `model_eval.json` dari disk lokal atau URL HTTPS HuggingFace."""
    try:
        if jalur_atau_url.startswith(("http://", "https://")):
            req = urllib.request.Request(jalur_atau_url, headers={"User-Agent": "TugasBigData2/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        path = Path(jalur_atau_url)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, urllib.error.URLError, json.JSONDecodeError):
        return None


def query_model_eval(
    con: duckdb.DuckDBPyConnection,
    processed_dir: Path = PROCESSED_DIR,
    hf_dataset: str | None = None,
) -> dict:
    """Mengambil artefak evaluasi model ML (metrik, confusion matrix, feature importance, kalibrasi)."""
    sumber = sumber_data(processed_dir=processed_dir, hf_dataset=hf_dataset)
    ringkasan = _baca_json_model(sumber["model_eval"])
    if ringkasan is None:
        return {"tersedia": False}

    try:
        cm_df = _execute_to_polars(con, "SELECT aktual, prediksi, jumlah, persen_total FROM model_confusion_matrix")
        fi_df = _execute_to_polars(
            con,
            """
            SELECT fitur, label_fitur, importance_mean, importance_std
            FROM model_feature_importance
            ORDER BY importance_mean DESC
            """,
        )
        jam_df = _execute_to_polars(
            con,
            """
            SELECT
                jam,
                jumlah_uji,
                ROUND(tingkat_delay_aktual, 2) AS tingkat_delay_aktual,
                ROUND(prob_delay_prediksi, 2) AS prob_delay_prediksi
            FROM model_risiko_jam
            ORDER BY jam ASC
            """,
        )
        maskapai_df = _execute_to_polars(
            con,
            """
            SELECT
                m.kode_maskapai,
                COALESCE(a.AIRLINE, m.kode_maskapai) AS nama_maskapai,
                m.jumlah_uji,
                ROUND(m.tingkat_delay_aktual, 2) AS tingkat_delay_aktual,
                ROUND(m.prob_delay_prediksi, 2) AS prob_delay_prediksi
            FROM model_risiko_maskapai m
            LEFT JOIN airlines a ON m.kode_maskapai = a.IATA_CODE
            ORDER BY m.tingkat_delay_aktual DESC
            """,
        )
    except duckdb.Error:
        return {"tersedia": False}

    return {
        "tersedia": True,
        "ringkasan": ringkasan,
        "confusion_matrix": cm_df,
        "feature_importance": fi_df,
        "risiko_jam": jam_df,
        "risiko_maskapai": maskapai_df,
    }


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
        punya_tanggal=True,
    )
    where_bulan, params_bulan = bangun_filter(
        bulan=bulan,
        maskapai=maskapai,
        state_asal=state_asal,
        bandara_asal=bandara_asal,
        tgl_awal=tgl_awal,
        tgl_akhir=tgl_akhir,
        punya_tanggal=False,
    )

    kpi = query_kpi(con, where, params)
    kpi_pembanding, label_pembanding = _hitung_kpi_pembanding(
        con, bulan, maskapai, state_asal, bandara_asal, tgl_awal, tgl_akhir
    )

    total = kpi["total_penerbangan"] or 0
    min_map = 50 if total >= 100_000 else 1
    min_rute = 300 if total >= 500_000 else (30 if total >= 50_000 else 1)

    tren_harian = query_tren_temporal(con, where, params, granularitas="day")
    anomali_harian = deteksi_anomali_iqr_polars(tren_harian, col_name="rata_arr_delay").filter(
        pl.col("is_outlier")
    )
    tren = tren_harian if granularitas == "day" else query_tren_temporal(con, where, params, granularitas=granularitas)

    return {
        "kpi": kpi,
        "kpi_pembanding": kpi_pembanding,
        "label_pembanding": label_pembanding,
        "tren": tren,
        "anomali_harian": anomali_harian,
        "pola_waktu": query_pola_waktu(con, where_bulan, params_bulan),
        "maskapai": query_performa_maskapai(con, where, params),
        "komposisi_delay": query_komposisi_delay(con, where, params),
        "pembatalan": query_alasan_pembatalan(con, where, params),
        "peta_bandara": query_peta_bandara(con, where, params, min_flights=min_map),
        "top_rute": query_top_rute(con, where_bulan, params_bulan, min_flights=min_rute),
        "sampel": query_sampel_delay(con, where, params, limit=sampel_limit),
    }


def ukur(fungsi, *args, **kwargs):
    """Menjalankan fungsi dan mengembalikan `(hasil, durasi_detik)` untuk keperluan benchmark."""
    t0 = time.perf_counter()
    hasil = fungsi(*args, **kwargs)
    return hasil, time.perf_counter() - t0
