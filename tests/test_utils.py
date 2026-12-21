"""Test otomatis fungsi utilitas pemformatan dan pembacaan Parquet (`src/utils.py`)."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from src.utils import (
    NAMA_BULAN,
    NAMA_HARI,
    format_angka_ringkas,
    format_menit,
    format_persen,
    format_ribuan,
    hitung_delta_persen,
    load_parquet_aman,
)


def test_format_angka_dan_label() -> None:
    """Memastikan helper pemformatan angka, menit, persen, dan label Indonesia akurat."""
    assert len(NAMA_HARI) == 7 and NAMA_HARI[1] == "Senin"
    assert len(NAMA_BULAN) == 12 and NAMA_BULAN[12] == "Desember"
    assert format_ribuan(5_819_079) == "5.819.079"
    assert format_ribuan(None) == "0"
    assert format_angka_ringkas(5_819_079) == "5.82 M"
    assert format_angka_ringkas(12_500) == "12.5 K"
    assert format_angka_ringkas(None) == "0"
    assert format_menit(4.41) == "+4,4 mnt"
    assert format_menit(-2.6) == "-2,6 mnt"
    assert format_menit(None) == "-"
    assert format_persen(82.09) == "82,09%"
    assert format_persen(None) == "-"


def test_hitung_delta_persen() -> None:
    """Memastikan delta relatif aman terhadap nilai None dan pembagian nol."""
    assert hitung_delta_persen(120, 100) == "+20.0%"
    assert hitung_delta_persen(80, 100) == "-20.0%"
    assert hitung_delta_persen(10, 0) is None
    assert hitung_delta_persen(None, 100) is None


def test_load_parquet_aman(tmp_path: Path) -> None:
    """Memastikan load_parquet_aman membaca file Parquet menggunakan Polars."""
    sample = tmp_path / "contoh.parquet"
    pl.DataFrame({"kode": ["AA", "DL"], "jumlah": [10, 20]}).write_parquet(sample)
    hasil = load_parquet_aman(str(sample))
    assert hasil.height == 2
    assert hasil["jumlah"].sum() == 30
