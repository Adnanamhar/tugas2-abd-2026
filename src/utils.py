"""Fungsi utilitas pemformatan angka, tanggal, dan pembacaan Parquet untuk dashboard."""

from __future__ import annotations

import polars as pl

NAMA_HARI = {
    1: "Senin",
    2: "Selasa",
    3: "Rabu",
    4: "Kamis",
    5: "Jumat",
    6: "Sabtu",
    7: "Minggu",
}

NAMA_BULAN = {
    1: "Januari",
    2: "Februari",
    3: "Maret",
    4: "April",
    5: "Mei",
    6: "Juni",
    7: "Juli",
    8: "Agustus",
    9: "September",
    10: "Oktober",
    11: "November",
    12: "Desember",
}


def format_ribuan(nilai: float | None) -> str:
    """Memformat bilangan bulat menggunakan pemisah ribuan titik."""
    if nilai is None:
        return "0"
    return f"{round(nilai):,}".replace(",", ".")


def format_angka_ringkas(angka: float | None) -> str:
    """Memformat angka besar menjadi notasi ringkas (K, M, B)."""
    if angka is None:
        return "0"
    abs_angka = abs(angka)
    if abs_angka >= 1_000_000_000:
        return f"{angka / 1_000_000_000:.2f} B"
    if abs_angka >= 1_000_000:
        return f"{angka / 1_000_000:.2f} M"
    if abs_angka >= 1_000:
        return f"{angka / 1_000:.1f} K"
    return f"{angka:.2f}"


def format_menit(menit: float | None) -> str:
    """Memformat durasi keterlambatan dalam satuan menit."""
    if menit is None:
        return "-"
    return f"{menit:+.1f} mnt".replace(".", ",")


def format_persen(nilai: float | None, desimal: int = 2) -> str:
    """Memformat nilai persentase dengan pemisah desimal koma."""
    if nilai is None:
        return "-"
    return f"{nilai:.{desimal}f}%".replace(".", ",")


def hitung_delta_persen(sekarang: float | None, pembanding: float | None) -> str | None:
    """Menghitung selisih persentase relatif terhadap periode/baseline pembanding."""
    if sekarang is None or pembanding in (None, 0):
        return None
    return f"{(sekarang - pembanding) / abs(pembanding):+.1%}"


def load_parquet_aman(filepath_glob: str) -> pl.DataFrame:
    """Membaca file Parquet menggunakan Polars lazy evaluation."""
    return pl.scan_parquet(filepath_glob).collect()
