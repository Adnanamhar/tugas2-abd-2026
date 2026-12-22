# Dokumen Arsitektur & Pitch Proposal Produk Data (Phase 1)

**Mata Kuliah:** Analisis Big Data
**Target Check-in:** Pertemuan 10 (Diumumkan Pertemuan 8, repositori dibagikan Pertemuan 9)
**Nama Tim:** Mandiri — Adnan Amhar (202310370311001)
**Topik / Judul Produk Data:** Dashboard Analitik Keterlambatan & Pembatalan Penerbangan US DOT 2015 (5,8 Juta Penerbangan)

---

## 1. Problem Statement & Sasaran Pengguna (The Pitch)

### 1.1 Latar Belakang Masalah

Industri penerbangan komersial mencatat jutaan jadwal operasional setiap tahun yang mencakup keterlambatan keberangkatan/kedatangan, pembatalan, pengalihan rute, hingga rincian penyebab delay (maskapai, cuaca, sistem lalu lintas udara, keamanan, dan efek berantai pesawat terlambat). Pada skala 5,8 juta baris, eksplorasi manual melalui spreadsheet tidak memungkinkan, sehingga diperlukan dashboard interaktif berkecepatan tinggi sekaligus model prediktif pra-keberangkatan agar pola kemacetan bandara, performa maskapai, faktor musiman, dan risiko delay dapat dianalisis secara instan.

### 1.2 Target Pengguna (Target Audience)

Manajer operasional maskapai dan bandara (pemantauan *On-Time Performance* dan kemacetan hub), analis transportasi dan perencana jadwal rute, serta pengguna umum yang ingin menilai keandalan maskapai dan jam terbang berisiko delay tinggi.

### 1.3 Nilai Tambah & Wawasan Utama

Pengguna dapat membandingkan performa ketepatan waktu (OTP) dan tingkat pembatalan antar maskapai, membedah akar penyebab keterlambatan (cuaca vs maskapai vs *late aircraft*), mengidentifikasi bulan/hari/jam keberangkatan paling rawan delay, memetakan kondisi delay pada 300+ bandara melalui peta spasial interaktif, serta meninjau performa model Machine Learning prediksi risiko delay pra-keberangkatan.

---

## 2. Sumber Dataset & Skala Data

| Parameter                          | Keterangan                                                                                                                                                                                                                |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Nama Dataset**             | US DOT Flight Delays and Cancellations 2015                                                                                                                                                                               |
| **Sumber Resmi**             | https://huggingface.co/datasets/hsanchezp/us-dot-flight-delays-2015 (U.S. Department of Transportation / BTS)                                                                                                             |
| **Dataset Olahan Publik**    | https://huggingface.co/datasets/Adnanamharr/us-dot-flights-2015-clean (Silver + Gold + artefak ML)                                                                                                                       |
| **Format Awal**              | Apache Parquet (`flights.parquet`, `airlines.parquet`, `airports.parquet`, `cancellation_codes.parquet`)                                                                                                          |
| **Ukuran Data**              | 5.819.079 baris pada tabel fakta `flights.parquet` + 340 baris tabel dimensi (~144,16 MB terkompresi)                                                                                                                   |
| **Dimensi Waktu / Temporal** | 1 Januari 2015 – 31 Desember 2015 (harian dan jam keberangkatan/kedatangan)                                                                                                                                              |
| **Fitur / Kolom Kunci**      | `MONTH`, `DAY`, `DAY_OF_WEEK`, `AIRLINE`, `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT`, `DEPARTURE_DELAY`, `ARRIVAL_DELAY`, `CANCELLED`, `CANCELLATION_REASON`, `DISTANCE`, serta 5 kolom komponen delay |

---

## 3. Diagram Arsitektur Data & Aliran Informasi

Gambarkan alur bagaimana data mengalir dari disk mentah hingga ke antarmuka pengguna:

```mermaid
flowchart TD
    A["1. Data Mentah Parquet (5,8 Juta Baris)"] -->|Polars LazyFrame cleaning & validasi skema| B["2. Lapisan Silver (flights_clean.parquet, 90,5 MB)"]
    B -->|Pra-agregasi DuckDB di prepare_data.py| C["3. Lapisan Gold (5 Tabel Parquet, 9,6 MB)"]
    B -->|Polars + float32 HistGradientBoosting di model_delay.py| D["4. Artefak Evaluasi ML (9,3 KB)"]
    C -->|Publikasi ke HuggingFace Datasets| E["5. Penyimpanan Publik hf://"]
    D -->|Publikasi ke HuggingFace Datasets| E
    E -->|Kueri berparameter DuckDB memory_limit 400MB + Polars MA/IQR| F["6. Backend src/queries.py + Cache Streamlit"]
    F -->|Payload ringkas < 100 KB| G["7. Dashboard Interaktif (Streamlit Community Cloud + Plotly)"]
```

---

## 4. Rencana Pemrosesan Data & Strategi Caching

### 4.1 Peran DuckDB (SQL Engine)

- Pada tahap persiapan (`src/prepare_data.py`), DuckDB memproses 5,8 juta baris Silver menjadi 5 tabel agregat lapisan Gold (`agg_harian_bandara`, `agg_pola_waktu`, `agg_pembatalan`, `agg_rute`, `sampel_top_delay`) berukuran total hanya 9,60 MB dengan kompresi ZSTD.
- Pada runtime dashboard (`src/queries.py`), DuckDB memuat tabel dimensi (~18 KB) dan lapisan Gold (lokal maupun jarak jauh lewat ekstensi `httpfs` protokol `hf://`) dengan batas eksplisit `SET memory_limit = '400MB'` dan `SET threads = 2`, lalu menjalankan seluruh filter berparameter (`?`) secara *thread-safe* melalui `con.cursor()`.

### 4.2 Peran Polars & Pemodelan Machine Learning

- Pada tahap pra-pemrosesan (`src/prepare_data.py`), Polars *lazy evaluation* (`scan_parquet` -> `sink_parquet`) melakukan validasi skema *fail-fast* (`SkemaBerubah`), pembersihan spasi & nilai null, pembentukan `FLIGHT_DATE`, `DEP_HOUR`, `IS_ONTIME`, *downcasting* tipe integer, serta pengurutan kronologis secara *out-of-core* tanpa Pandas.
- Pada tahap analitik lanjutan (`src/model_delay.py`), Polars LazyFrame dan NumPy `float32` membangun 14 fitur pra-keberangkatan bebas kebocoran (*5-fold out-of-fold target encoding*) untuk melatih `HistGradientBoostingClassifier` pada split kronologis Jan–Okt 2015 dan mengevaluasinya pada 932.084 penerbangan Nov–Des 2015.
- Pada layer backend (`src/queries.py`), Polars menghitung *rolling moving average* 7 hari pada tren harian serta deteksi hari anomali ekstrem menggunakan metode *Interquartile Range* (IQR).

### 4.3 Strategi Optimasi Memori & Caching Streamlit

- Koneksi DuckDB bersama dibungkus `@st.cache_resource(ttl="6h")`, sedangkan opsi filter, artefak ML, dan hasil kueri per kombinasi filter disimpan di `@st.cache_data(ttl="1h", max_entries=100)` disertai `st.form` di sidebar untuk mencegah rerun berlebih.
- Karena batas RAM gratis **Streamlit Community Cloud** adalah sekitar **~1 GB**, strategi lapisan Gold (9,6 MB) + artefak ML pra-hitung (9,3 KB) + `memory_limit = '400MB'` menjaga puncak pemakaian memori aplikasi tetap di bawah 400 MB dan waktu respons kueri < 200 ms.
- `Dockerfile` tetap dipertahankan sebagai bukti reprodusibilitas lokal, sementara workflow `.github/workflows/jaga_app_aktif.yml` menjaga aplikasi Streamlit Cloud tetap aktif secara berkala.

---

## 5. Rencana Tampilan Dashboard (Wireframe & Fitur UI)

1. **Header & Key Metrics KPI:**
   - 4 Kartu metrik ringkasan (`st.metric`): Total Penerbangan, Persentase *On-Time Performance* (OTP), Rata-rata Keterlambatan Kedatangan (menit), dan Tingkat Pembatalan (%).
2. **Filter Interaktif (Sidebar dalam `st.form`):**
   - Rentang tanggal (2015), multiselect Bulan, multiselect Maskapai, multiselect Negara Bagian Asal (`State`), multiselect Bandara Asal (`IATA`), serta pilihan granularitas tren (*Harian / Mingguan / Bulanan*).
3. **Panel Visualisasi Utama (`st.tabs` — 5 Tab, 12 Grafik Plotly, 7 Narasi Insight):**
   - **Tab 1 — Tren Temporal & Pola Waktu:** Line chart interaktif rata-rata delay & volume penerbangan dengan *Moving Average 7 hari*, titik anomali IQR, *range slider*, serta heatmap hari vs jam keberangkatan.
   - **Tab 2 — Performa Maskapai & Penyebab Delay:** Komparasi OTP dan bubble chart volume vs delay per maskapai, grafik stacked bar 5 penyebab delay, serta grafik distribusi alasan pembatalan.
   - **Tab 3 — Peta Spasial Bandara & Rute:** Peta sebaran bandara AS (`px.scatter_geo` menggunakan `LATITUDE`/`LONGITUDE`) dan Top-15 rute dengan rata-rata delay tiba tertinggi.
   - **Tab 4 — Anomali & Data Detail:** Daftar hari anomali delay (IQR Polars), cuplikan Top-500 penerbangan dengan delay terbesar, dan tombol unduh ringkasan CSV.
   - **Tab 5 — Evaluasi Model ML:** 4 kartu metrik evaluasi (ROC-AUC, PR-AUC, F1-Score, Recall vs baseline), *Confusion Matrix* heatmap, *Permutation Feature Importance* bar chart, serta kalibrasi risiko prediksi vs aktual per jam dan per maskapai.

---

## 6. Pembagian Tugas & Tanggung Jawab Anggota Tim

| Anggota Tim                              | Peran Resmi                                                   | Tanggung Jawab Utama di Phase 1 – Final                                                                                                                                                                                      |
| ---------------------------------------- | ------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Adnan Amhar (202310370311001) — Mandiri | Data Backend + Aplikasi Frontend + Repo & Deploy Maintainer   | Menangani seluruh ketiga peran: pipeline Silver/Gold (`src/prepare_data.py`), model ML (`src/model_delay.py`), query engine DuckDB/Polars (`src/queries.py`), pengujian (`tests/`), dashboard Streamlit/Plotly (`app.py`), serta CI/CD GitHub Actions, `Dockerfile`, publikasi HuggingFace Datasets, dan deployment Streamlit Community Cloud |
