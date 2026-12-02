# Panduan Dataset — Tugas 2 (Data Product)

Folder ini digunakan untuk menempatkan dataset yang dipakai dalam dashboard analitik.

> **PENTING:** Jangan pernah melakukan `git commit` atau `git push` file dataset besar (>100MB) langsung ke repository GitHub! File data besar harus diabaikan melalui `.gitignore`.

---

## Informasi Dataset Kelompok

- **Nama Dataset:** US DOT Flight Delays and Cancellations 2015
- **Sumber Data:** https://huggingface.co/datasets/hsanchezp/us-dot-flight-delays-2015 (U.S. Department of Transportation / BTS)
- **Ukuran File Mentah:** ~144,16 MB (4 file Parquet: `flights.parquet` 144,14 MB, `airports.parquet` 0,02 MB, `airlines.parquet` <0,01 MB, `cancellation_codes.parquet` <0,01 MB)
- **Jumlah Baris:** 5.819.079 baris (`flights.parquet`, 31 kolom) + 340 baris tabel dimensi (`airlines`: 14, `airports`: 322, `cancellation_codes`: 4)
- **Format File:** Apache Parquet

---

## Instruksi Pengunduhan & Penyiapan Data

Tuliskan perintah atau script untuk mengunduh dataset secara otomatis:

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

### Tabel Fakta (`flights.parquet` — 5.819.079 baris)

| Nama Kolom | Tipe Data | Deskripsi Makna Bisnis |
|------------|:---------:|------------------------|
| `YEAR`, `MONTH`, `DAY`, `DAY_OF_WEEK` | `BIGINT` | Waktu penerbangan tahun 2015 (`MONTH` 1–12, `DAY_OF_WEEK` 1–7) |
| `AIRLINE` | `VARCHAR` | Kode IATA maskapai (relasi ke `airlines.IATA_CODE`) |
| `FLIGHT_NUMBER`, `TAIL_NUMBER` | `BIGINT` / `VARCHAR` | Nomor penerbangan dan registrasi pesawat |
| `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT` | `VARCHAR` | Kode IATA bandara asal dan tujuan (relasi ke `airports.IATA_CODE`) |
| `SCHEDULED_DEPARTURE`, `DEPARTURE_TIME` | `VARCHAR` | Jadwal dan waktu keberangkatan aktual (`HHMM`) |
| `DEPARTURE_DELAY`, `ARRIVAL_DELAY` | `BIGINT` | Keterlambatan keberangkatan dan kedatangan (menit; negatif = lebih awal) |
| `TAXI_OUT`, `TAXI_IN`, `AIR_TIME`, `ELAPSED_TIME`, `SCHEDULED_TIME` | `BIGINT` | Durasi taxi, waktu terbang di udara, dan durasi total (menit) |
| `WHEELS_OFF`, `WHEELS_ON`, `SCHEDULED_ARRIVAL`, `ARRIVAL_TIME` | `VARCHAR` | Waktu lepas landas, mendarat, dan kedatangan (`HHMM`) |
| `DISTANCE` | `BIGINT` | Jarak antar bandara (mil) |
| `DIVERTED`, `CANCELLED` | `BIGINT` | Indikator penerbangan dialihkan / dibatalkan (`1` = ya, `0` = tidak) |
| `CANCELLATION_REASON` | `VARCHAR` | Kode penyebab pembatalan (`A`, `B`, `C`, `D`) |
| `AIR_SYSTEM_DELAY`, `SECURITY_DELAY`, `AIRLINE_DELAY`, `LATE_AIRCRAFT_DELAY`, `WEATHER_DELAY` | `BIGINT` | Dekomposisi durasi keterlambatan berdasarkan penyebab (menit) |

### Tabel Dimensi (`airlines.parquet`, `airports.parquet`, `cancellation_codes.parquet`)

| Tabel & Kolom Kunci | Tipe Data | Deskripsi Makna Bisnis |
|------------|:---------:|------------------------|
| `airlines` (`IATA_CODE`, `AIRLINE`) | `VARCHAR` | Pemetaan kode IATA ke nama resmi 14 maskapai |
| `airports` (`IATA_CODE`, `AIRPORT`, `CITY`, `STATE`, `COUNTRY`, `LATITUDE`, `LONGITUDE`) | `VARCHAR` / `DOUBLE` | Metadata 322 bandara AS beserta koordinat untuk peta |
| `cancellation_codes` (`CANCELLATION_REASON`, `CANCELLATION_DESCRIPTION`) | `VARCHAR` | Deskripsi kode pembatalan (`Airline/Carrier`, `Weather`, `National Air System`, `Security`) |
