# Dokumen Arsitektur & Pitch Proposal Produk Data (Phase 1)

**Mata Kuliah:** Analisis Big Data
**Target Check-in:** Pertemuan 10 (Diumumkan Pertemuan 8, repositori dibagikan Pertemuan 9)
**Nama Tim:** Mandiri — Adnan Amhar (202310370311001)
**Topik / Judul Produk Data:** Dashboard Analitik Keterlambatan & Pembatalan Penerbangan US DOT 2015 (5,8 Juta Penerbangan)

---

## 1. Problem Statement & Sasaran Pengguna (The Pitch)

### 1.1 Latar Belakang Masalah

Industri penerbangan komersial mencatat jutaan jadwal operasional setiap tahun yang mencakup keterlambatan keberangkatan/kedatangan, pembatalan, pengalihan rute, hingga rincian penyebab delay (maskapai, cuaca, sistem lalu lintas udara, keamanan, dan efek berantai pesawat terlambat). Pada skala 5,8 juta baris, eksplorasi manual melalui spreadsheet tidak memungkinkan, sehingga diperlukan dashboard interaktif berkecepatan tinggi agar pola kemacetan bandara, performa maskapai, dan faktor musiman dapat dianalisis secara instan.

### 1.2 Target Pengguna (Target Audience)

Manajer operasional maskapai dan bandara (pemantauan *On-Time Performance* dan kemacetan hub), analis transportasi dan perencana jadwal rute, serta pengguna umum yang ingin menilai keandalan maskapai dan jam terbang berisiko delay tinggi.

### 1.3 Nilai Tambah & Wawasan Utama

Pengguna dapat membandingkan performa ketepatan waktu (OTP) dan tingkat pembatalan antar maskapai, membedah akar penyebab keterlambatan (cuaca vs maskapai vs *late aircraft*), mengidentifikasi bulan/hari/jam keberangkatan paling rawan delay, serta memetakan kondisi delay pada 300+ bandara melalui peta spasial interaktif.

---

## 2. Sumber Dataset & Skala Data

| Parameter                          | Keterangan                                                                                                                                                                                                                |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Nama Dataset**             | US DOT Flight Delays and Cancellations 2015                                                                                                                                                                               |
| **Sumber Resmi**             | https://huggingface.co/datasets/hsanchezp/us-dot-flight-delays-2015 (U.S. Department of Transportation / BTS)                                                                                                             |
| **Format Awal**              | Apache Parquet (`flights.parquet`, `airlines.parquet`, `airports.parquet`, `cancellation_codes.parquet`)                                                                                                          |
| **Ukuran Data**              | 5.819.079 baris pada tabel fakta `flights.parquet` + 340 baris tabel dimensi (~144,16 MB terkompresi)                                                                                                                   |
| **Dimensi Waktu / Temporal** | 1 Januari 2015 – 31 Desember 2015 (harian dan jam keberangkatan/kedatangan)                                                                                                                                              |
| **Fitur / Kolom Kunci**      | `MONTH`, `DAY`, `DAY_OF_WEEK`, `AIRLINE`, `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT`, `DEPARTURE_DELAY`, `ARRIVAL_DELAY`, `CANCELLED`, `CANCELLATION_REASON`, `DISTANCE`, serta 5 kolom komponen delay |

---

## 3. Diagram Arsitektur Data & Aliran Informasi

Gambarkan alur bagaimana data mengalir dari disk mentah hingga ke antarmuka pengguna:

```mermaid
flowchart TD
    A["1. Data Mentah Parquet (5,8 Juta Baris)"] -->|Unduh dan rapikan dengan Polars| B["2. Parquet Bersih Terurut Tanggal"]
    B -->|Baca langsung dan agregasi SQL| C["3. DuckDB di src/queries.py"]
    C -->|Hasil ringkas puluhan-ratusan baris| D["4. Polars (Moving Average & Deteksi Anomali)"]
    D -->|Simpan hasil per filter| E["5. Cache Streamlit (@st.cache_data)"]
    E --> F["6. Dashboard Interaktif (Streamlit + Plotly di HF Spaces)"]
```

---

## 4. Rencana Pemrosesan Data & Strategi Caching

### 4.1 Peran DuckDB (SQL Engine)

- Data dibaca langsung dari file Parquet (`flights_clean.parquet` beserta tabel dimensi `airlines.parquet`, `airports.parquet`, `cancellation_codes.parquet`) melalui `CREATE OR REPLACE VIEW` tanpa menyalin 5,8 juta baris ke memori Python.
- Operasi berat yang didelegasikan ke DuckDB mencakup *star schema JOIN*, perhitungan KPI, agregasi tren harian/mingguan/bulanan, dekomposisi 5 penyebab delay, agregasi koordinat peta bandara, serta `LIMIT` sampel penerbangan dengan *predicate pushdown*, *column pruning*, dan filter berparameter (`?`) via `con.cursor()`.

### 4.2 Peran Polars (Transformasi Data)

- Pada tahap pra-pemrosesan (`src/prepare_data.py`), Polars lazy evaluation membentuk kolom `FLIGHT_DATE`, jam keberangkatan terjadwal, indikator *On-Time Performance*, serta mengurutkan data berdasarkan tanggal sebelum ditulis ke Parquet `zstd`.
- Pada layer backend (`src/queries.py`), Polars menghitung *rolling moving average* 7 hari pada tren harian serta deteksi tanggal/bandara anomali menggunakan metode *Interquartile Range* (IQR).

### 4.3 Strategi Optimasi Memori & Caching Streamlit

- Koneksi DuckDB dan inisialisasi data dibungkus `@st.cache_resource`, sedangkan hasil kueri per kombinasi filter disimpan di `@st.cache_data(ttl="1h", max_entries=100)` disertai `st.form` di sidebar untuk mencegah rerun berlebih.
- Karena batas RAM HuggingFace Spaces gratis adalah 16 GB, dashboard tidak pernah memuat 5,8 juta baris mentah ke memori Streamlit—seluruh kueri hanya mengembalikan ringkasan berukuran puluhan hingga maksimal ratusan baris.

---

## 5. Rencana Tampilan Dashboard (Wireframe & Fitur UI)

1. **Header & Key Metrics KPI:**
   - 4 Kartu metrik ringkasan (`st.metric`): Total Penerbangan, Persentase *On-Time Performance* (OTP), Rata-rata Keterlambatan Kedatangan (menit), dan Tingkat Pembatalan (%).
2. **Filter Interaktif (Sidebar dalam `st.form`):**
   - Pilihan Bulan / rentang tanggal (2015), multiselect Maskapai, multiselect Negara Bagian / Bandara Asal, serta pilihan granularitas tren (*Harian / Mingguan / Bulanan*).
3. **Panel Visualisasi Utama (`st.tabs`):**
   - **Tab 1 — Tren Temporal & Pola Waktu:** Line chart interaktif rata-rata delay & volume penerbangan dengan *Moving Average 7 hari* dan *range slider*, serta heatmap hari vs jam keberangkatan.
   - **Tab 2 — Performa Maskapai & Penyebab Delay:** Komparasi OTP dan rata-rata delay per maskapai, grafik komposisi 5 jenis penyebab delay, serta distribusi alasan pembatalan.
   - **Tab 3 — Peta Spasial Bandara & Rute:** Peta sebaran bandara AS (`px.scatter_geo` menggunakan `LATITUDE`/`LONGITUDE`) dan Top-15 rute paling sering terlambat.
   - **Tab 4 — Deteksi Anomali & Tabel Data Detail:** Daftar tanggal anomali delay (IQR Polars), cuplikan Top-500 penerbangan dengan delay terbesar, dan tombol unduh ringkasan CSV.

---

## 6. Pembagian Tugas & Tanggung Jawab Anggota Tim

| Anggota Tim                              | Tanggung Jawab Utama di Phase 1 - 4                                                                                                                                                                                                                   |
| ---------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Adnan Amhar (202310370311001) — Mandiri | Menangani seluruh tahapan: desain arsitektur & data pipeline (`src/prepare_data.py`), penyusunan kueri analitik DuckDB/Polars (`src/queries.py`), serta antarmuka Streamlit, visualisasi Plotly, Dockerfile, dan deployment ke HuggingFace Spaces |
