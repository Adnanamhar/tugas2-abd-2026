# Tugas 2: Data Product — Dashboard Analitik Interaktif

Template repositori tim untuk **Tugas 2** mata kuliah **Analisis Big Data** (S1 Teknik Informatika / Sistem Informasi).

---

## Informasi Umum

| Parameter | Keterangan |
|-----------|------------|
| **Tipe Tugas** | Mandiri — Adnan Amhar (`202310370311001`) |
| **Diumumkan** | Pertemuan 8 (Phase 1); repositori dibagikan Pertemuan 9 |
| **Platform Pengumpulan** | GitHub (fork dari [`UMM-GURU/tugas2-abd-2026`](https://github.com/UMM-GURU/tugas2-abd-2026)) & Streamlit Community Cloud |
| **Bobot Penilaian** | 30% dari Nilai Akhir Mata Kuliah (Sub-CPMK 3 dan 4) |
| **Deadline Final** | Minggu 14 |

---

## Jenis Data

- Data **tabular** (CSV/Parquet), minimal >1 juta baris atau >500 MB, dengan kolom waktu dan kategori/wilayah.
- Data **teks** (ulasan, tweet, berita) boleh, asalkan tiap baris punya metadata (waktu, kategori/wilayah) dan dihitung per dokumen.
- Pemrosesan NLP (sentimen, topik, kata kunci) dilakukan **offline**; dashboard hanya membaca hasilnya dalam Parquet.
- Korpus teks murni tanpa metadata **tidak diterima**.

---

## Tahapan Milestone Pengerjaan (Incremental Milestones)

| Fase | Diberikan | Target Check-in | Deliverable Utama |
|------|:---------:|:---------------:|-------------------|
| **Phase 1: Pitch dan Architecture** | Pertemuan 8 | Pertemuan 10 | Pembentukan tim, fork repositori dan pengisian `identitas.md`, pengajuan proposal topik dan skema arsitektur data di `docs/architecture.md`. |
| **Phase 2: Data Pipeline dan Query Engine** | Pertemuan 10 | Pertemuan 11 | Integrasi DuckDB/Polars backend, skrip ekstraksi data dan caching efisien siap dihubungkan ke Streamlit. |
| **Phase 3: Streamlit UI dan Deploy** | Pertemuan 11 | Pertemuan 12 | Prototype dashboard live di Streamlit Community Cloud, CI hijau di GitHub Actions, pengujian interaktivitas widget dan chart Plotly. |
| **Final Release dan Presentasi** | Pertemuan 12 | Minggu 14 | Final deployment production, video presentasi 3–4 menit, penyelesaian laporan `README.md`. Tautan video dan dashboard di README paling lambat Minggu 14 (lihat **Video Presentasi**). Tidak ada presentasi di kelas. |

---

## Persiapan GitHub

### 1. Fork Repositori Tugas (oleh satu anggota)

Anggota yang berperan **Repo & Deploy Maintainer** melakukan fork repositori berikut ke akun GitHub-nya. Di repo milik akun pribadi, hanya pemilik yang bisa mengatur *Settings* (branch protection, GitHub Actions), jadi pemilik fork sebaiknya sekaligus Maintainer:

https://github.com/UMM-GURU/tugas2-abd-2026

1. Login ke GitHub dan buka repositori di atas.
2. Klik tombol **Fork** di pojok kanan atas.
3. Hasil fork akan berada di `https://github.com/USERNAME-MAINTAINER/tugas2-abd-2026`.

### 2. Tambahkan Anggota Lain sebagai Collaborator

Pada repositori hasil fork, buka **Settings → Collaborators → Add people**, lalu undang akun GitHub anggota lain. Setiap anggota wajib menerima undangan tersebut agar dapat melakukan push.

### 3. Clone Repositori

Setiap anggota melakukan clone repositori hasil fork milik ketua:

```bash
git clone https://github.com/Adnanamhar/tugas2-abd-2026.git
cd tugas2-abd-2026
```

### 4. Isi `identitas.md`

Isi nama, NIM, dan akun GitHub seluruh anggota pada file [`identitas.md`](identitas.md), lalu commit dan push sebagai commit pertama kelompok:

```bash
git add identitas.md
git commit -m "Isi identitas kelompok"
git push origin main
```

Kontribusi setiap anggota dinilai dari riwayat commit, jadi pastikan akun GitHub yang dicantumkan sama dengan akun yang digunakan untuk commit.

---

## Anggota Kelompok dan Peran

Identitas lengkap (nama, NIM, akun GitHub, peran) dicantumkan di [`identitas.md`](identitas.md). Proyek ini dikerjakan **mandiri** oleh satu mahasiswa yang memegang ketiga peran berikut:

| No | Nama | Peran | Wilayah Kerja Utama |
|:--:|------|-------|---------------------|
| 1 | Adnan Amhar (`202310370311001`) | **Data Backend + Aplikasi Frontend + Repo & Deploy Maintainer** | `src/`, `tests/`, `data/README.md`, dataset di HuggingFace Datasets, `app.py`, `.github/`, `Dockerfile`, `requirements.txt`, `README.md`, dan deployment Streamlit Community Cloud |

---

## Tautan Produk Data

- **Live Dashboard (Streamlit Community Cloud):** https://tugas2adnan.streamlit.app
- **Dataset Olahan (HuggingFace Datasets):** https://huggingface.co/datasets/Adnanamharr/us-dot-flights-2015-clean
- **Video Presentasi (3–4 Menit):** https://youtu.be/yto_A663y0A

---

## Prasyarat dan Menjalankan Dashboard Secara Lokal

### 1. Menjalankan Langsung dengan Python (Lokal)
```bash
pip install -r requirements.txt
streamlit run app.py
```
Akses dashboard di browser melalui: `http://localhost:8501`

Secara default, apabila folder `data/processed/` belum tersedia di lokal, aplikasi otomatis membaca lapisan Parquet Gold publik dari HuggingFace Datasets (`hf://datasets/Adnanamharr/us-dot-flights-2015-clean`). Untuk mereproduksi penuh pipeline pembersihan (Silver), pra-agregasi (Gold), dan pelatihan model ML dari 5,8 juta baris mentah secara lokal:

```bash
python -m src.prepare_data
python -m src.model_delay
pytest -q
```

### 2. Menjalankan di Lingkungan Docker (bukti reprodusibilitas)
```bash
docker build -t bigdata-dashboard .
docker run -p 8501:8501 bigdata-dashboard
```

---

## Deploy dan CI/CD

Langkah lengkap ada di **[`docs/tutorial_deploy.md`](docs/tutorial_deploy.md)**. Ringkasnya:

```text
branch fitur ──PR──▶ GitHub Actions (lint + test) ──lolos + review──▶ merge ke main ──▶ Streamlit Community Cloud deploy otomatis
                                                                                          │
                                         dataset olahan (Parquet) di HuggingFace Datasets ┘  dibaca lewat hf://
```

Streamlit Community Cloud **tidak memakai Docker**: environment dibangun dari `requirements.txt` (dan `packages.txt` untuk paket sistem). `Dockerfile` tetap dipertahankan untuk menjalankan dashboard secara lokal dan dinilai sebagai bukti reprodusibilitas.

---

## Struktur Folder Repositori

```text
.
├── .github/
│   ├── scripts/
│   │   └── bangunkan_app.py     # Membuka dashboard agar tidak tidur (dipakai jaga_app_aktif.yml)
│   └── workflows/
│       ├── lint_check.yml       # CI GitHub Actions: compile, ruff lint, pytest
│       └── jaga_app_aktif.yml   # Cron setiap 6 jam: jaga dashboard Streamlit tetap aktif
├── data/
│   └── README.md                # Dokumentasi dataset 5,8 juta baris & lapisan Silver/Gold
├── docs/
│   ├── architecture.md          # Dokumen Pitch & Arsitektur Data Product (Phase 1–3)
│   └── tutorial_deploy.md       # Tutorial deploy & CI/CD (Phase 3)
├── src/
│   ├── prepare_data.py          # Pipeline out-of-core Polars & DuckDB (Silver + 5 tabel Gold)
│   ├── model_delay.py           # Pipeline ML prediksi delay pra-keberangkatan (Polars + scikit-learn)
│   ├── queries.py               # Modul kueri DuckDB (Gold + hf://) dan analitik Polars
│   └── utils.py                 # Helper pemformatan metrik & label bahasa Indonesia
├── tests/
│   ├── test_pipeline.py         # Test otomatis pipeline Silver, Gold, schema drift, & model ML
│   ├── test_queries.py          # Test otomatis kueri Gold vs Silver, SQL injection, Polars, & hf://
│   └── verify_phase2.py         # Skrip benchmark lokal atas 5,8 juta baris
├── app.py                       # Skrip utama aplikasi Streamlit (5 tab, 12 grafik Plotly)
├── Dockerfile                   # Container untuk menjalankan lokal (bukan untuk deploy)
├── identitas.md                 # Nama, NIM, akun GitHub, dan peran mahasiswa
├── pyproject.toml               # Konfigurasi Ruff dan Pytest
├── requirements.txt             # Daftar pustaka Python berversi (juga dipakai Streamlit Cloud)
└── README.md                    # Laporan utama proyek
```

---

## Insight Utama

Berdasarkan analisis atas **5.819.079 catatan penerbangan domestik AS tahun 2015** (OTP nasional **82,09%**, rata-rata delay tiba **4,41 menit**, tingkat pembatalan **1,54%**) dan evaluasi model Machine Learning pada dashboard:

1. **Efek Bola Salju Jam Keberangkatan (Tab 1 — Heatmap Pola Waktu):** Penerbangan pagi pukul **05:00–06:00** mencatat ketepatan waktu tertinggi dengan OTP **91,4%–93,1%** (tiba rata-rata lebih awal **-3,78 hingga -2,60 menit**), kemudian memburuk bertahap menuju malam hari pukul **18:00–20:00** dengan OTP turun ke **74,5%–74,9%** dan rata-rata keterlambatan **9,8–10,1 menit** akibat akumulasi keterlambatan rotasi pesawat.
2. **Pola Musiman & Lonjakan Anomali Musim Dingin (Tab 1 & Tab 4 — Tren Temporal + IQR Polars):** Februari 2015 merupakan bulan dengan kinerja terberat (rata-rata delay **8,32 menit**, OTP **77,48%**, pembatalan **4,78%**), sedangkan September–Oktober paling andal (OTP **87,55%–88,15%**, tiba lebih awal **-0,78 menit**). Deteksi anomali IQR di Polars menandai **8 hari anomali ekstrem**, puncaknya **4 Januari 2015** (**31,98 menit**, OTP **51,88%**) dan periode libur akhir tahun **27–30 Desember 2015** (**26,2–28,2 menit**).
3. **Kesenjangan Performa Antar Maskapai (Tab 2 — Bar OTP & Bubble Chart):** Dari 14 maskapai, **Hawaiian Airlines (89,47%)**, **Alaska Airlines (87,66%)**, dan **Delta Air Lines (87,00%** pada 875.881 penerbangan) memimpin ketepatan waktu dengan rasio batal di bawah 0,45%, sedangkan **Spirit Air Lines (71,21%**, delay **14,47 menit**) dan **Frontier Airlines (74,64%**, delay **12,50 menit**) mencatat OTP terendah. **American Eagle (MQ)** memiliki rasio pembatalan tertinggi sebesar **5,10%**.
4. **Kontras Akar Penyebab Delay vs Pembatalan (Tab 2 — Stacked Bar & Grafik Pembatalan):** Faktor internal operasional mendominasi **72,0%** total akumulasi jam delay — yakni *Late Aircraft* (**416.032 jam / 39,8%**) dan *Airline* (**336.216 jam / 32,2%**) — sementara cuaca hanya **4,9%** dari jam delay. Sebaliknya, pada **89.884 penerbangan yang dibatalkan**, **Cuaca (`Weather`) justru menjadi pemicu terbesar (54,35% / 48.851 kasus)**, diikuti Maskapai (**28,11%**) dan Sistem Udara Nasional (**17,52%**).
5. **Konsentrasi Hub Bandara & Rute Paling Rawan Delay (Tab 3 — Peta Spasial & Top-15 Rute):** Lima hub terbesar (ATL, ORD, DFW, DEN, LAX) melayani lebih dari 1,26 juta keberangkatan. **Atlanta (ATL)** tetap stabil pada 346.836 keberangkatan (delay **9,34 menit**, batal **0,74%**), sementara **Chicago O'Hare (ORD)** mengalami tekanan berat (delay **14,15 menit**, batal **2,99%**). Pada level rute (>=300 penerbangan), **ASE → DFW** mencatat rata-rata delay tertinggi (**39,97 menit**, OTP **57,63%**), diikuti **SRQ → LGA** (**30,17 menit**).
6. **Prediksi Risiko Keterlambatan Pra-Keberangkatan Berbasis ML (Tab 5 — Evaluasi Model ML):** Model `HistGradientBoostingClassifier` berbasis Polars + `float32` yang hanya memakai 14 fitur pra-keberangkatan bebas kebocoran (dilatih Jan–Okt 2015, diuji pada **932.084** penerbangan Nov–Des 2015) meraih **ROC-AUC 0,6202** (+0,1202 atas baseline acak 0,5000), **PR-AUC 0,2409** (+39,6% lift), dan **F1-Score 0,3298** (1,87× baseline; Recall **60,89%**). *Permutation importance* menempatkan **Laju Delay Maskapai × Jam** (`0,0421`) dan **Bandara Asal × Jam** (`0,0115`) sebagai prediktor terkuat, dengan kurva kalibrasi per jam mengikuti tren aktual dari **8,45%** (pukul 05:00) ke **23,54%** (pukul 20:00).

---

## Etika Data dan UU PDP

Mengacu pada **UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi (UU PDP)**, pengelolaan dataset dan perancangan dashboard ini memperhatikan aspek privasi serta etika berikut:

- **Status Data Pribadi:** Dataset *US DOT Flight Delays and Cancellations 2015* merupakan data operasional penerbangan publik resmi dari *Bureau of Transportation Statistics* (BTS) AS yang **tidak memuat data pribadi spesifik maupun umum milik penumpang atau individu** (tidak ada nama, NIK, nomor paspor, alamat, surel, nomor telepon, maupun kode pemesanan).
- **Risiko Residual yang Diidentifikasi:** Meskipun bebas data penumpang, kolom `TAIL_NUMBER` (nomor registrasi pesawat) dan kombinasi `FLIGHT_NUMBER` + tanggal berpotensi memicu risiko identifikasi tidak langsung terhadap unit armada tertentu atau jadwal penugasan awak pesawat, serta risiko kesalahpahaman reputasi apabila angka rata-rata keterlambatan ditafsirkan tanpa konteks volume penerbangan atau faktor cuaca.
- **Langkah Mitigasi di Pipeline & Dashboard:**
  1. **Minimisasi & Agregasi Data:** Seluruh 5 tabel lapisan Gold yang dibaca dashboard telah menghapus kolom `TAIL_NUMBER` dan hanya menyimpan metrik agregat harian/jam/bandara/maskapai/rute, bukan rekaman perjalanan individu.
  2. **Pembatasan Tampilan Detail:** Tabel cuplikan di Tab 4 dibatasi ketat (`LIMIT 500`) tanpa menampilkan `TAIL_NUMBER` maupun identitas kru, dan hanya menyajikan statistik keterlambatan operasional publik.
  3. **Konteks Adil & Transparansi Model ML:** Seluruh grafik rute dan bandara menyertakan ambang minimum jumlah penerbangan (`HAVING COUNT >= N`) serta bobot volume agar rute/bandara kecil tidak tampak menyesatkan. Pada Tab 5 (ML), evaluasi secara transparan menjelaskan bahwa skor probabilitas hanya mencerminkan risiko historis pra-keberangkatan dan bukan penilaian kinerja individu/awak.

---

## Penilaian

Tugas 2 menghasilkan **dua nilai per mahasiswa**: **Sub-CPMK 3** (analitik skala besar, model, dan evaluasi) dan **Sub-CPMK 4** (data app, deployment, Docker, dan etika data). Setiap nilai dihitung dari tiga komponen:

| Komponen | Bobot | Dinilai dari |
|----------|:-----:|--------------|
| **Produk tim** | 40% | Sama untuk semua anggota |
| **Peran perorangan** | 50% | Rubrik sesuai peran di `identitas.md`, hanya dari commit dan PR milik sendiri |
| **Pemahaman perorangan** | 10% | Penjelasan Anda sendiri di video tentang bagian yang Anda kerjakan |

Setiap kriteria dimulai dari 100 dan dikurangi dengan alasan tertulis, seperti Tugas 1. Bobot di tabel berikut adalah bobot di dalam Sub-CPMK yang sama.

### Produk Tim (40%)

| Kriteria | Sub-CPMK | Bobot | Yang dinilai |
|----------|:--------:|:-----:|--------------|
| Skala data | 3 | 50% | Dataset > 1 juta baris atau > 500 MB, terverifikasi lewat tautan HF Datasets |
| Relevansi & insight | 3 | 50% | `docs/architecture.md` terisi; minimal 5 butir di bagian **Insight Utama** |
| Dashboard live & berfungsi | 4 | 40% | URL `*.streamlit.app` di README bisa dibuka; semua filter dan grafik berjalan saat dicoba dosen di masa penilaian |
| Video presentasi & demo | 4 | 35% | Video 3–4 menit sesuai isi wajib di bagian **Video Presentasi** di bawah |
| Etika data & UU PDP | 4 | 25% | Bagian **Etika Data dan UU PDP** di README: risiko data pribadi dan cara melindunginya |

### Video Presentasi

Presentasi kelompok **seluruhnya berupa video rekaman** berdurasi **3–4 menit**; tidak ada presentasi di kelas. Unggah ke YouTube (boleh *unlisted*) atau Google Drive yang bisa dibuka siapa saja, lalu cantumkan tautannya di **Tautan Produk Data**. Setiap anggota **tampil dan bersuara** menjelaskan bagian perannya sendiri; penjelasan ini menjadi nilai **Pemahaman perorangan** (anggota yang tidak tampil mendapat 0).

| Perkiraan waktu | Segmen | Penyaji | Wajib terlihat |
|---|---|---|---|
| 0:00–0:20 | Pembuka | bebas | Kelompok dan anggota, pertanyaan bisnis, sumber dan skala data (jumlah baris, ukuran) |
| 0:20–1:00 | Pipeline data | Data Backend | Alur data mentah → Parquet → HF Datasets, contoh query DuckDB, model dan metrik evaluasi (jika ada) |
| 1:00–2:30 | Demo dashboard | Aplikasi Frontend | Dibuka dari URL `*.streamlit.app` (bukan localhost), memakai filter, KPI dan grafik, **2–3 insight utama beserta angkanya** |
| 2:30–3:10 | Repo dan deploy | Maintainer | PR yang di-review, CI hijau, proteksi `main`, redeploy otomatis setelah merge, cron keep-alive, rilis `v1.0` |
| 3:10–3:40 | Etika dan penutup | bebas | Risiko data pribadi dan UU PDP, keterbatasan analisis, kesimpulan |

Nilai video dimulai dari 100 dan dikurangi:

| Temuan | Pengurangan |
|---|---|
| Durasi di luar 3:00–4:15 | −10 |
| Segmen wajib tidak ada | −10 per segmen |
| Demo dari localhost, bukan URL Streamlit Cloud | −15 |
| Insight hanya membaca grafik, tanpa angka dan maknanya | −10 |
| Suara atau tampilan tidak jelas | −5 |
| Tautan tidak ada atau tidak bisa dibuka | nilai video 0 |

Kelompok dengan anggota kurang dari tiga tetap menyajikan semua segmen.

**Dashboard harus tetap live** sampai nilai diumumkan: dosen membuka URL dan mencoba filter serta grafik sendiri (Langkah 8 tutorial menjaga aplikasi tidak tidur).

### Rubrik Peran (50%)

Bukti diambil dari **commit dan pull request akun GitHub Anda sendiri**: baris yang Anda tulis (dilihat dengan `git blame`) di wilayah peran Anda. Pekerjaan anggota lain di wilayah peran Anda tidak dihitung untuk Anda; membantu peran lain boleh, tetapi tidak menggantikan pekerjaan di peran sendiri.

**Data Backend** — wilayah: `src/`, `tests/`, `scripts/`, `notebooks/`, `data/README.md`

| Kriteria | Sub-CPMK | Bobot | Yang dinilai |
|----------|:--------:|:-----:|--------------|
| Pipeline data skala besar | 3 | 40% | Skrip unduh dan pembersihan yang bisa dijalankan ulang; DuckDB/Polars (bukan Pandas); pemrosesan out-of-core; output Parquet; data besar tidak di-commit |
| Analitik lanjutan & evaluasi model | 3 | 35% | Minimal satu analitik lanjutan (ML, NLP/sentimen, forecasting, clustering, atau deteksi anomali) dengan data latih/uji, metrik evaluasi (F1, RMSE, AUC, dll.), dan strategi hemat memori |
| Kualitas data & test | 3 | 25% | Aturan validasi dan penanganan null/duplikat; minimal 3 test sendiri di `tests/` |
| Query engine untuk dashboard | 4 | 60% | `src/queries.py` dipakai `app.py`: kueri berparameter (`?`), agregasi di DuckDB, data dibaca dari HF Datasets (`hf://`) |
| Dokumentasi & publikasi data | 4 | 40% | `data/README.md` diisi sendiri; Parquet olahan dipublikasikan di HuggingFace Datasets |

**Aplikasi Frontend** — wilayah: `app.py`, `pages/`, `.streamlit/config.toml`

| Kriteria | Sub-CPMK | Bobot | Yang dinilai |
|----------|:--------:|:-----:|--------------|
| Analisis & narasi insight | 3 | 100% | Minimal 5 narasi insight di dashboard yang menjelaskan grafik dan hasil model |
| Interaktivitas | 4 | 30% | Minimal 3 widget filter; hasil kosong ditangani dengan pesan, bukan error |
| Visualisasi | 4 | 35% | Minimal 6 grafik Plotly/Altair, minimal 3 jenis, dengan judul dan label sumbu |
| Performa & caching | 4 | 20% | `@st.cache_data`/`@st.cache_resource`; data mentah tidak dibaca langsung di aplikasi |
| Tata letak & KPI | 4 | 15% | Kartu KPI (`st.metric`), tab/kolom, filter di sidebar |

**Repo & Deploy Maintainer** — wilayah: `.github/`, `Dockerfile`, `requirements.txt`, `packages.txt`, `README.md`

| Kriteria | Sub-CPMK | Bobot | Yang dinilai |
|----------|:--------:|:-----:|--------------|
| Reprodusibilitas & pengujian otomatis | 3 | 100% | `requirements.txt` dengan versi; CI menjalankan `pytest` dan hijau di `main`; README menjelaskan cara menjalankan |
| Alur kerja Git & pull request | 4 | 35% | Branch protection + status check wajib di `main`; minimal 5 PR di-merge, mayoritas di-review anggota lain; pesan commit bermakna |
| Deploy & Docker | 4 | 40% | Aplikasi live dari `main` di Streamlit Community Cloud; tidak ada token/rahasia di repo; `Dockerfile` menjalankan Streamlit |
| Dokumentasi & rilis | 4 | 25% | README tanpa isian template, AI disclosure terisi, rilis/tag `v1.0` |

Kelompok 2 orang: anggota yang merangkap Maintainer dinilai dengan rata-rata rubrik kedua perannya. Mahasiswa yang mengerjakan sendiri memegang ketiga peran.

### Aturan Kontribusi

- Anggota **tanpa commit sendiri** di wilayah perannya mendapat nilai peran 0.
- Kerjakan bertahap: commit sendiri yang hanya tersebar di kurang dari 3 hari mengurangi nilai peran 10 poin.
- Akun GitHub di `identitas.md` harus sama dengan akun yang dipakai untuk commit, karena kontribusi dihitung dari riwayat commit. Pastikan email commit terhubung ke akun GitHub (*Settings → Emails*).
- Baris `identitas.md` yang belum diisi nama dan NIM mengurangi 10 poin di tiap Sub-CPMK.

---

## Pernyataan Penggunaan AI (AI Disclosure Statement)

Wajib diisi oleh seluruh kelompok:
- **Apakah menggunakan AI (ChatGPT / Claude / GitHub Copilot / LLM lain)?** Ya
- **Jika Ya, sebutkan alat yang digunakan:** Google Antigravity (Gemini)
- **Komponen mana yang dibantu AI:** Penyusunan struktur pipeline Polars/DuckDB lapisan Gold, penyetelan fitur *out-of-fold* model ML, saran kueri SQL berparameter, tata letak grafik Plotly di Streamlit, pembuatan unit test `pytest`, dan perapian dokumentasi.
- **Komitmen Tim:** Seluruh anggota tim memahami sepenuhnya kode yang diserahkan dan bertanggung jawab penuh atas integritas serta fungsionalitas aplikasi saat evaluasi/presentasi.
