# Panduan Dataset — Tugas 2 (Data Product)

Folder ini digunakan untuk menempatkan dataset yang dipakai dalam dashboard analitik.

> **PENTING:** Jangan pernah melakukan `git commit` atau `git push` file dataset besar (>100MB) langsung ke repository GitHub! File data besar harus diabaikan melalui `.gitignore`.

---

> **Data teks:** boleh jika setiap baris memiliki kolom waktu dan kategori/wilayah. Hasil NLP disimpan sebagai kolom baru dalam Parquet (lihat README utama, bagian Jenis Data).

## Informasi Dataset Kelompok

- **Nama Dataset:** US DOT Flight Delays and Cancellations 2015
- **Sumber Data Mentah:** https://huggingface.co/datasets/hsanchezp/us-dot-flight-delays-2015 (U.S. Department of Transportation / BTS)
- **Dataset Olahan Publik (HuggingFace Datasets):** https://huggingface.co/datasets/Adnanamharr/us-dot-flights-2015-clean
- **Ukuran File Mentah:** ~144,16 MB (4 file Parquet: `flights.parquet` 144,14 MB, `airports.parquet` 0,02 MB, `airlines.parquet` <0,01 MB, `cancellation_codes.parquet` <0,01 MB)
- **Ukuran File Olahan:** Lapisan Silver `flights_clean.parquet` **90,52 MB** (kompresi ZSTD terurut tanggal) + 5 tabel Gold **9,60 MB** + 5 artefak evaluasi ML **9,3 KB**
- **Jumlah Baris:** 5.819.079 baris (`flights.parquet`, 31 kolom, 0 duplikat kunci penerbangan) + 340 baris tabel dimensi (`airlines`: 14, `airports`: 322, `cancellation_codes`: 4)
- **Format File:** Apache Parquet (ZSTD) & JSON (ringkasan evaluasi model ML)

---

## Instruksi Pengunduhan & Penyiapan Data

### Cara Otomatis (Direkomendasikan)

Jalankan pipeline `src/prepare_data.py` untuk mengunduh data mentah (jika belum ada), memvalidasi skema, membersihkan data (lapisan Silver), dan membentuk 5 tabel pra-agregasi (lapisan Gold), lalu jalankan `src/model_delay.py` untuk melatih & menyimpan artefak evaluasi ML:

```bash
python -m src.prepare_data
python -m src.model_delay
```

> Saat aplikasi dijalankan di Streamlit Community Cloud (tanpa folder `data/processed/` lokal), `src/queries.py` secara otomatis membaca lapisan Gold dan artefak ML dari HuggingFace Datasets publik melalui protokol `hf://datasets/Adnanamharr/us-dot-flights-2015-clean`.

### Cara Manual (Unduh File Mentah)

```bash
mkdir -p data/raw
BASE_URL="https://huggingface.co/datasets/hsanchezp/us-dot-flight-delays-2015/resolve/main"
curl -L -o data/raw/flights.parquet "$BASE_URL/flights.parquet"
curl -L -o data/raw/airlines.parquet "$BASE_URL/airlines.parquet"
curl -L -o data/raw/airports.parquet "$BASE_URL/airports.parquet"
curl -L -o data/raw/cancellation_codes.parquet "$BASE_URL/cancellation_codes.parquet"
```

---

## Skema Struktur Kolom Data

### 1. Tabel Fakta Mentah & Silver (`flights.parquet` -> `flights_clean.parquet`, 5.819.079 baris)

| Nama Kolom | Tipe Data | Deskripsi Makna Bisnis |
|------------|:---------:|------------------------|
| `YEAR`, `MONTH`, `DAY`, `DAY_OF_WEEK` | `Int16` / `Int8` | Waktu penerbangan tahun 2015 (`MONTH` 1–12, `DAY_OF_WEEK` 1–7) |
| `FLIGHT_DATE` *(turunan Silver)* | `Date` | Tanggal penerbangan terurut kronologis untuk *row-group pruning* |
| `DEP_HOUR` *(turunan Silver)* | `Int8` | Jam keberangkatan terjadwal (`0–23`; nilai `2400` dinormalisasi ke `0`) |
| `AIRLINE` | `String` | Kode IATA maskapai (relasi ke `airlines.IATA_CODE`, bebas spasi) |
| `FLIGHT_NUMBER`, `TAIL_NUMBER` | `Int32` / `String` | Nomor penerbangan dan registrasi pesawat (`TAIL_NUMBER` tidak diekspos di Gold/UI) |
| `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT` | `String` | Kode IATA bandara asal dan tujuan (relasi ke `airports.IATA_CODE`) |
| `SCHEDULED_DEPARTURE`, `DEPARTURE_DELAY`, `ARRIVAL_DELAY` | `String` / `Int32` | Jadwal berangkat (`HHMM`) serta keterlambatan berangkat & tiba (menit; negatif = lebih awal) |
| `IS_ONTIME` *(turunan Silver)* | `Int8` (nullable) | `1` jika terlaksana & `ARRIVAL_DELAY <= 15`, `0` jika terlambat, `NULL` jika batal/dialihkan |
| `TAXI_OUT`, `TAXI_IN`, `AIR_TIME`, `ELAPSED_TIME`, `SCHEDULED_TIME`, `DISTANCE` | `Int16` | Durasi operasional (menit) dan jarak tempuh (mil) |
| `DIVERTED`, `CANCELLED`, `CANCELLATION_REASON` | `Int8` / `String` | Indikator dialihkan/dibatalkan (`0`/`1`) dan kode pembatalan (`A`, `B`, `C`, `D`) |
| `AIR_SYSTEM_DELAY`, `SECURITY_DELAY`, `AIRLINE_DELAY`, `LATE_AIRCRAFT_DELAY`, `WEATHER_DELAY` | `Int32` | Dekomposisi durasi keterlambatan berdasarkan 5 penyebab resmi DOT (menit) |

### 2. Tabel Dimensi (`airlines.parquet`, `airports.parquet`, `cancellation_codes.parquet`)

| Tabel & Kolom Kunci | Tipe Data | Deskripsi Makna Bisnis |
|------------|:---------:|------------------------|
| `airlines` (`IATA_CODE`, `AIRLINE`) | `String` | Pemetaan kode IATA ke nama resmi 14 maskapai |
| `airports` (`IATA_CODE`, `AIRPORT`, `CITY`, `STATE`, `COUNTRY`, `LATITUDE`, `LONGITUDE`) | `String` / `Float64` | Metadata 322 bandara AS beserta koordinat untuk peta spasial |
| `cancellation_codes` (`CANCELLATION_REASON`, `CANCELLATION_DESCRIPTION`) | `String` | Deskripsi kode pembatalan (`Airline/Carrier`, `Weather`, `National Air System`, `Security`) |

### 3. Lapisan Gold & Artefak Evaluasi ML (Dibaca Dashboard via `hf://`)

| Nama Berkas | Ukuran | Baris | Fungsi di Dashboard |
|-------------|-------:|------:|---------------------|
| `agg_harian_bandara.parquet` | 4,35 MB | 387.375 | KPI utama, tren harian/mingguan/bulanan, performa maskapai, komposisi delay, peta bandara |
| `agg_pola_waktu.parquet` | 4,28 MB | 615.294 | Heatmap pola keterlambatan & kepadatan berdasarkan hari dalam minggu × jam keberangkatan |
| `agg_rute.parquet` | 0,85 MB | 76.758 | Peringkat Top-15 rute penerbangan dengan rata-rata delay tiba tertinggi |
| `agg_pembatalan.parquet` | 0,08 MB | 42.006 | Distribusi alasan pembatalan penerbangan per tanggal, maskapai, dan bandara |
| `sampel_top_delay.parquet` | 0,04 MB | 3.356 | Cuplikan Top-500 keterlambatan ekstrem tanpa `TAIL_NUMBER` |
| `model_eval.json` + 4 `model_*.parquet` | 9,3 KB | Ringkas | Metrik evaluasi ML (ROC-AUC, PR-AUC, F1), confusion matrix, feature importance, dan kalibrasi jam/maskapai |
