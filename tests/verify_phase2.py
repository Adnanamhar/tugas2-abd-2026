"""Skrip verifikasi dan benchmark backend Phase 2 (Data Pipeline + DuckDB/Polars Query Engine)."""

from __future__ import annotations

import time
from datetime import date

import polars as pl

from src.prepare_data import CLEAN_FLIGHTS_NAME, ensure_data_ready
from src.queries import (
    bangun_filter,
    bangun_paket_dashboard,
    buat_koneksi,
    opsi_filter,
    ukur,
)


def main() -> None:
    """Menjalankan pipeline data, uji keamanan filter, dan benchmark seluruh kueri dashboard."""
    print("1. Memastikan dataset siap di data/processed/ ...")
    processed_dir, durasi_prep = ukur(ensure_data_ready)
    print(f"   Direktori siap: {processed_dir} ({durasi_prep:.2f} detik)")

    flights_path = processed_dir / CLEAN_FLIGHTS_NAME
    total_rows = pl.scan_parquet(flights_path).select(pl.len()).collect().item()
    print(f"   Total baris flights_clean.parquet: {total_rows:,}")
    assert total_rows > 1_000_000, f"Jumlah baris harus > 1 juta, didapat {total_rows}"

    print("\n2. Membuka koneksi DuckDB dan mengambil opsi filter ...")
    con = buat_koneksi(processed_dir=processed_dir, auto_prepare=False)
    opsi, t_opsi = ukur(opsi_filter, con)
    print(
        f"   Rentang tanggal: {opsi['tgl_min']} s.d. {opsi['tgl_max']} | "
        f"Maskapai: {opsi['maskapai'].height} | Negara bagian: {len(opsi['state_asal'])} "
        f"({t_opsi * 1000:.1f} ms)"
    )

    print("\n3. Menguji keamanan SQL injection pada bangun_filter() ...")
    payload = "AA' OR '1'='1"
    where_inj, params_inj = bangun_filter(maskapai=[payload])
    assert payload not in where_inj, "Parameter tidak boleh disisipkan langsung ke SQL!"
    assert params_inj == [payload]
    kpi_inj = bangun_paket_dashboard(con, maskapai=[payload])["kpi"]
    assert kpi_inj["total_penerbangan"] == 0, "Filter berparameter harus aman dari SQL injection!"
    print("   Filter berparameter (?) aman dari SQL injection.")

    print("\n4. Benchmark kueri penuh (seluruh 5,8 juta baris) ...")
    paket_full, t_full = ukur(bangun_paket_dashboard, con, granularitas="day")
    kpi = paket_full["kpi"]
    print(f"   Total waktu seluruh kueri dashboard (5,8M baris): {t_full:.3f} detik")
    print(
        f"   KPI: total={kpi['total_penerbangan']:,}, OTP={kpi['otp_persen']}%, "
        f"avg_arr_delay={kpi['rata_arr_delay']} mnt, batal={kpi['tingkat_batal_persen']}%"
    )
    for nama_komponen, nilai in paket_full.items():
        if isinstance(nilai, pl.DataFrame):
            print(f"   - {nama_komponen:<18}: {nilai.height:>5} baris ({nilai.estimated_size('kb'):6.1f} KB)")

    print("\n5. Benchmark kueri terfilter (Bulan Des 2015, State CA/TX, 3 Maskapai) ...")
    paket_filter, t_filter = ukur(
        bangun_paket_dashboard,
        con,
        bulan=[12],
        state_asal=["CA", "TX"],
        maskapai=["AA", "DL", "UA"],
        tgl_awal=date(2015, 12, 1),
        tgl_akhir=date(2015, 12, 31),
        granularitas="day",
    )
    print(f"   Total waktu kueri terfilter: {t_filter:.3f} detik")
    print(f"   Penerbangan terfilter: {paket_filter['kpi']['total_penerbangan']:,}")
    print(f"   Hari anomali IQR terdeteksi: {paket_filter['anomali_harian'].height} hari")

    con.close()
    print("\nSeluruh verifikasi Phase 2 LULUS.")


if __name__ == "__main__":
    t_start = time.perf_counter()
    main()
    print(f"Total durasi skrip verifikasi: {time.perf_counter() - t_start:.2f} detik")
