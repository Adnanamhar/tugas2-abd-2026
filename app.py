"""Dashboard Analitik Keterlambatan & Pembatalan Penerbangan US DOT 2015.

Menjalankan secara lokal:
    streamlit run app.py --server.port 8501 --server.address 0.0.0.0

Seluruh agregasi atas 5,8 juta baris dikerjakan DuckDB di `src/queries.py`
menggunakan lapisan Parquet Gold (lokal maupun HuggingFace Datasets lewat `hf://`).
Streamlit hanya menerima hasil ringkas (< 100 KB) dan menyimpannya di cache.
"""

from __future__ import annotations

import time
from datetime import date

import duckdb
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from src import queries as q
from src.utils import (
    NAMA_BULAN,
    NAMA_HARI,
    format_menit,
    format_persen,
    format_ribuan,
    hitung_delta_persen,
)

st.set_page_config(
    page_title="Dashboard Analitik Penerbangan US DOT 2015",
    layout="wide",
    initial_sidebar_state="expanded",
)

GRANULARITAS = {"Harian": "day", "Mingguan": "week", "Bulanan": "month"}
WARNA_PENYEBAB = {
    "Maskapai (Airline)": "#2563eb",
    "Pesawat Terlambat (Late Aircraft)": "#f97316",
    "Sistem Udara (Air System)": "#0ea5e9",
    "Cuaca (Weather)": "#ef4444",
    "Keamanan (Security)": "#8b5cf6",
}


# ---------------------------------------------------------------------------
# 1. Lapisan Caching (@st.cache_resource & @st.cache_data)
# ---------------------------------------------------------------------------
def _ambil_override_hf() -> str | None:
    """Membaca konfigurasi opsional `HF_DATASET` dari `st.secrets` jika disetel di cloud."""
    try:
        val = st.secrets.get("HF_DATASET")
        return str(val).strip() if val else None
    except (FileNotFoundError, KeyError, st.errors.StreamlitAPIException):
        return None


@st.cache_resource(ttl="6h", show_spinner="Menyiapkan koneksi DuckDB dan dataset penerbangan ...")
def get_koneksi() -> duckdb.DuckDBPyConnection:
    """Membuat satu koneksi DuckDB bersama per proses server."""
    return q.buat_koneksi(hf_dataset=_ambil_override_hf())


@st.cache_data(ttl="6h", show_spinner=False)
def get_opsi_filter() -> dict:
    """Mengambil opsi filter statis untuk sidebar."""
    return q.opsi_filter(get_koneksi())


@st.cache_data(ttl="6h", show_spinner=False)
def get_model_eval() -> dict:
    """Mengambil hasil evaluasi model Machine Learning prediksi keterlambatan."""
    return q.query_model_eval(get_koneksi(), hf_dataset=_ambil_override_hf())


def hitung_dashboard(
    bulan: tuple[int, ...],
    maskapai: tuple[str, ...],
    state_asal: tuple[str, ...],
    bandara_asal: tuple[str, ...],
    tgl_awal: date,
    tgl_akhir: date,
    granularitas: str,
) -> dict:
    """Menjalankan seluruh kueri ringkas dashboard untuk satu kombinasi filter."""
    return q.bangun_paket_dashboard(
        get_koneksi(),
        bulan=bulan or None,
        maskapai=maskapai or None,
        state_asal=state_asal or None,
        bandara_asal=bandara_asal or None,
        tgl_awal=tgl_awal,
        tgl_akhir=tgl_akhir,
        granularitas=granularitas,
        sampel_limit=500,
    )


hitung_dashboard_cached = st.cache_data(ttl="1h", max_entries=100, show_spinner=False)(hitung_dashboard)


# ---------------------------------------------------------------------------
# 2. Helper Komponen Tampilan & Narasi Insight
# ---------------------------------------------------------------------------
def _delta_poin(sekarang: float | None, pembanding: float | None, satuan: str, label: str | None) -> str | None:
    """Memformat selisih poin (persentase atau menit) terhadap pembanding."""
    if sekarang is None or pembanding is None or not label:
        return None
    selisih = sekarang - pembanding
    return f"{selisih:+.2f} {satuan} {label}".replace(".", ",")


def _render_kpi(kpi: dict, pembanding: dict | None, label_pembanding: str | None) -> None:
    """Menampilkan 4 kartu KPI utama dengan metrik pembanding."""
    k1, k2, k3, k4 = st.columns(4)

    delta_vol = None
    if pembanding and label_pembanding == "vs periode sebelumnya":
        delta_raw = hitung_delta_persen(kpi["total_penerbangan"], pembanding["total_penerbangan"])
        delta_vol = f"{delta_raw} {label_pembanding}" if delta_raw else None
    elif pembanding and pembanding["total_penerbangan"]:
        porsi = kpi["total_penerbangan"] * 100.0 / pembanding["total_penerbangan"]
        delta_vol = f"{porsi:.1f}% dari total nasional".replace(".", ",")

    k1.metric(
        "Total Penerbangan",
        format_ribuan(kpi["total_penerbangan"]),
        delta=delta_vol,
        delta_color="off" if label_pembanding == "vs rata-rata nasional" else "normal",
        help=(
            f"Terlaksana: {format_ribuan(kpi['penerbangan_terlaksana'])} · "
            f"Dialihkan: {format_ribuan(kpi['total_dialihkan'])} · "
            f"Rata-rata jarak: {kpi['rata_jarak_mil'] or 0:,.0f} mil"
        ),
        border=True,
    )

    k2.metric(
        "On-Time Performance (OTP)",
        format_persen(kpi["otp_persen"]),
        delta=_delta_poin(kpi["otp_persen"], pembanding["otp_persen"] if pembanding else None, "pp", label_pembanding),
        help=(
            f"Tepat waktu (<= 15 mnt): {format_ribuan(kpi['penerbangan_tepat_waktu'])} "
            f"dari {format_ribuan(kpi['penerbangan_terlaksana'])} penerbangan terlaksana."
        ),
        border=True,
    )

    k3.metric(
        "Rata-rata Delay Tiba",
        format_menit(kpi["rata_arr_delay"]),
        delta=_delta_poin(
            kpi["rata_arr_delay"],
            pembanding["rata_arr_delay"] if pembanding else None,
            "mnt",
            label_pembanding,
        ),
        delta_color="inverse",
        help=f"Rata-rata delay keberangkatan: {format_menit(kpi['rata_dep_delay'])}.",
        border=True,
    )

    k4.metric(
        "Tingkat Pembatalan",
        format_persen(kpi["tingkat_batal_persen"]),
        delta=_delta_poin(
            kpi["tingkat_batal_persen"],
            pembanding["tingkat_batal_persen"] if pembanding else None,
            "pp",
            label_pembanding,
        ),
        delta_color="inverse",
        help=f"Total dibatalkan: {format_ribuan(kpi['total_batal'])} penerbangan.",
        border=True,
    )


def _render_tab_temporal(tren: pl.DataFrame, anomali: pl.DataFrame, pola_waktu: pl.DataFrame, label_gran: str) -> None:
    """Tab 1: Tren temporal dengan Moving Average 7 hari, heatmap jam & hari, dan narasi insight."""
    st.subheader("Tren Keterlambatan & Volume Penerbangan")
    metrik = st.radio(
        "Pilih metrik tren:",
        options=["rata_arr_delay", "total_penerbangan", "otp_persen"],
        horizontal=True,
        format_func=lambda m: {
            "rata_arr_delay": "Rata-rata Delay Tiba (menit)",
            "total_penerbangan": "Volume Penerbangan",
            "otp_persen": "On-Time Performance (%)",
        }[m],
    )

    judul_metrik = {
        "rata_arr_delay": f"Tren {label_gran} Rata-rata Delay Tiba (Menit)",
        "total_penerbangan": f"Tren {label_gran} Volume Penerbangan",
        "otp_persen": f"Tren {label_gran} On-Time Performance (%)",
    }[metrik]
    label_y = {
        "rata_arr_delay": "Delay Tiba (menit)",
        "total_penerbangan": "Jumlah Penerbangan",
        "otp_persen": "OTP (%)",
    }[metrik]

    tren_pd = tren.to_pandas()
    fig_tren = go.Figure()
    mode_garis = "lines" if label_gran == "Harian" else "lines+markers"

    fig_tren.add_trace(
        go.Scatter(
            x=tren_pd["periode"],
            y=tren_pd[metrik],
            mode=mode_garis,
            name=label_gran,
            line={
                "color": "#60a5fa" if (label_gran == "Harian" and metrik == "rata_arr_delay") else "#2563eb",
                "width": 1.8,
            },
        )
    )

    if label_gran == "Harian" and metrik == "rata_arr_delay" and "ma_7d" in tren_pd.columns:
        fig_tren.add_trace(
            go.Scatter(
                x=tren_pd["periode"],
                y=tren_pd["ma_7d"],
                mode="lines",
                name="Moving Average 7 Hari",
                line={"color": "#1d4ed8", "width": 2.8},
            )
        )
        if not anomali.is_empty():
            anom_pd = anomali.to_pandas()
            fig_tren.add_trace(
                go.Scatter(
                    x=anom_pd["periode"],
                    y=anom_pd["rata_arr_delay"],
                    mode="markers",
                    name="Anomali IQR",
                    marker={"color": "#ef4444", "size": 9, "symbol": "circle-open-dot", "line": {"width": 2}},
                )
            )

    fig_tren.update_layout(
        title={"text": judul_metrik, "x": 0.0, "xanchor": "left"},
        template="plotly_white",
        hovermode="x unified",
        height=430,
        margin={"l": 10, "r": 10, "t": 55, "b": 10},
        xaxis={"title": f"Periode ({label_gran})", "rangeslider": {"visible": True}},
        yaxis_title=label_y,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 1.0, "xanchor": "right"},
    )
    st.plotly_chart(fig_tren, width="stretch")

    # Insight 1: Dinamis dari tren temporal & anomali IQR
    if not tren.is_empty():
        valid_tren = tren.filter(pl.col("rata_arr_delay").is_not_null())
        if not valid_tren.is_empty():
            puncak = valid_tren.sort("rata_arr_delay", descending=True).row(0, named=True)
            terbaik = valid_tren.sort("rata_arr_delay", descending=False).row(0, named=True)
            teks_anom = (
                f" Deteksi IQR Polars juga menandai **{anomali.height} hari anomali** dengan lonjakan delay ekstrem."
                if not anomali.is_empty()
                else ""
            )
            st.info(
                f"**Insight Tren Temporal:** Pada irisan filter aktif, keterlambatan tertinggi terjadi pada "
                f"**{puncak['periode']:%d %b %Y}** dengan rata-rata **{format_menit(puncak['rata_arr_delay'])}** "
                f"(OTP {format_persen(puncak['otp_persen'])}), sedangkan periode paling lancar terjadi pada "
                f"**{terbaik['periode']:%d %b %Y}** ({format_menit(terbaik['rata_arr_delay'])}, "
                f"OTP {format_persen(terbaik['otp_persen'])}).{teks_anom}"
            )

    st.divider()
    st.subheader("Pola Waktu: Hari dalam Minggu vs Jam Keberangkatan")
    if not pola_waktu.is_empty():
        metrik_heat = st.radio(
            "Nilai warna heatmap:",
            options=["rata_arr_delay", "jumlah_penerbangan"],
            horizontal=True,
            format_func=lambda m: "Rata-rata Delay Tiba (menit)" if m == "rata_arr_delay" else "Jumlah Penerbangan",
        )
        pola_df = pola_waktu.with_columns(
            pl.col("hari_ke").replace_strict(NAMA_HARI, return_dtype=pl.String).alias("nama_hari")
        ).to_pandas()
        pivot = pola_df.pivot(index="nama_hari", columns="jam", values=metrik_heat).reindex(list(NAMA_HARI.values()))
        fig_heat = px.imshow(
            pivot,
            aspect="auto",
            color_continuous_scale="RdYlGn_r" if metrik_heat == "rata_arr_delay" else "Blues",
            title=(
                "Heatmap Rata-rata Delay Tiba per Hari dan Jam Keberangkatan"
                if metrik_heat == "rata_arr_delay"
                else "Heatmap Volume Penerbangan per Hari dan Jam Keberangkatan"
            ),
            labels={
                "x": "Jam Keberangkatan (00–23)",
                "y": "Hari dalam Minggu",
                "color": "Delay (menit)" if metrik_heat == "rata_arr_delay" else "Penerbangan",
            },
        )
        fig_heat.update_layout(height=380, margin={"l": 10, "r": 10, "t": 45, "b": 10})
        st.plotly_chart(fig_heat, width="stretch")

        # Insight 2: Dinamis efek bola salju per jam
        per_jam = (
            pola_waktu.group_by("jam")
            .agg(
                pl.col("jumlah_penerbangan").sum().alias("vol"),
                (pl.col("rata_arr_delay") * pl.col("jumlah_penerbangan")).sum().alias("w_delay"),
                (pl.col("otp_persen") * pl.col("jumlah_penerbangan")).sum().alias("w_otp"),
            )
            .filter(pl.col("vol") > 0)
            .with_columns(
                (pl.col("w_delay") / pl.col("vol")).round(2).alias("avg_delay"),
                (pl.col("w_otp") / pl.col("vol")).round(2).alias("avg_otp"),
            )
            .filter(pl.col("jam").is_between(5, 22))
        )
        if per_jam.height >= 2:
            jam_terbaik = per_jam.sort("avg_delay").row(0, named=True)
            jam_terburuk = per_jam.sort("avg_delay", descending=True).row(0, named=True)
            st.info(
                f"**Insight Pola Waktu (Efek Bola Salju):** Keberangkatan paling tepat waktu berada di sekitar pukul "
                f"**{jam_terbaik['jam']:02d}:00** (rata-rata delay **{format_menit(jam_terbaik['avg_delay'])}**, "
                f"OTP **{format_persen(jam_terbaik['avg_otp'])}**). Keterlambatan terakumulasi sepanjang hari hingga "
                f"memuncak pada pukul **{jam_terburuk['jam']:02d}:00** (rata-rata **{format_menit(jam_terburuk['avg_delay'])}**, "
                f"OTP **{format_persen(jam_terburuk['avg_otp'])}**) akibat efek domino rotasi pesawat."
            )
    else:
        st.info("Data pola waktu tidak tersedia untuk kombinasi filter ini.")


def _render_tab_maskapai(maskapai: pl.DataFrame, komposisi: pl.DataFrame, pembatalan: pl.DataFrame) -> None:
    """Tab 2: Performa maskapai, dekomposisi 5 penyebab delay, alasan pembatalan, dan narasi insight."""
    c1, c2 = st.columns(2)
    maskapai_pd = maskapai.sort("otp_persen").to_pandas()

    with c1:
        st.subheader("On-Time Performance (OTP %) per Maskapai")
        fig_otp = px.bar(
            maskapai_pd,
            x="otp_persen",
            y="nama_maskapai",
            orientation="h",
            color="otp_persen",
            color_continuous_scale="RdYlGn",
            text="otp_persen",
            title="Peringkat Ketepatan Waktu (OTP %) per Maskapai",
            labels={"otp_persen": "On-Time Performance (%)", "nama_maskapai": "Maskapai"},
            hover_data=["kode_maskapai", "total_penerbangan", "rata_arr_delay", "tingkat_batal_persen"],
        )
        fig_otp.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_otp.update_layout(
            template="plotly_white",
            coloraxis_showscale=False,
            height=450,
            xaxis={"range": [0, 108]},
            margin={"l": 10, "r": 25, "t": 45, "b": 10},
        )
        st.plotly_chart(fig_otp, width="stretch")

    with c2:
        st.subheader("Volume vs Rata-rata Delay Tiba")
        fig_bubble = px.scatter(
            maskapai_pd,
            x="total_penerbangan",
            y="rata_arr_delay",
            size="tingkat_batal_persen",
            color="nama_maskapai",
            hover_name="nama_maskapai",
            title="Hubungan Volume Penerbangan, Delay Tiba, dan Rasio Pembatalan",
            labels={
                "total_penerbangan": "Total Penerbangan",
                "rata_arr_delay": "Rata-rata Delay Tiba (menit)",
                "tingkat_batal_persen": "Rasio Batal (%)",
            },
            size_max=40,
        )
        fig_bubble.update_layout(
            template="plotly_white",
            showlegend=False,
            height=450,
            margin={"l": 10, "r": 10, "t": 45, "b": 10},
        )
        st.plotly_chart(fig_bubble, width="stretch")

    # Insight 3: Kesenjangan maskapai
    if maskapai.height >= 2:
        valid_m = maskapai.filter(pl.col("otp_persen").is_not_null())
        if valid_m.height >= 2:
            top_m = valid_m.sort("otp_persen", descending=True).row(0, named=True)
            low_m = valid_m.sort("otp_persen", descending=False).row(0, named=True)
            batal_m = valid_m.sort("tingkat_batal_persen", descending=True).row(0, named=True)
            selisih_otp = top_m["otp_persen"] - low_m["otp_persen"]
            st.info(
                f"**Insight Performa Maskapai:** **{top_m['nama_maskapai']}** mencatat ketepatan waktu tertinggi "
                f"(**{format_persen(top_m['otp_persen'])}**, rata-rata delay {format_menit(top_m['rata_arr_delay'])}), "
                f"unggul **{selisih_otp:.1f} poin persentase** dibanding **{low_m['nama_maskapai']}** "
                f"(**{format_persen(low_m['otp_persen'])}**, delay {format_menit(low_m['rata_arr_delay'])}). "
                f"Sementara itu, rasio pembatalan tertinggi tercatat pada **{batal_m['nama_maskapai']}** "
                f"(**{format_persen(batal_m['tingkat_batal_persen'])}**)."
            )

    st.divider()
    b1, b2 = st.columns([3, 2])
    with b1:
        st.subheader("Komposisi 5 Penyebab Delay (Total Jam)")
        if not komposisi.is_empty():
            renamed = komposisi.rename(
                {
                    "jam_airline_delay": "Maskapai (Airline)",
                    "jam_late_aircraft_delay": "Pesawat Terlambat (Late Aircraft)",
                    "jam_air_system_delay": "Sistem Udara (Air System)",
                    "jam_weather_delay": "Cuaca (Weather)",
                    "jam_security_delay": "Keamanan (Security)",
                }
            )
            melted = renamed.unpivot(
                index=["kode_maskapai", "nama_maskapai"],
                on=list(WARNA_PENYEBAB.keys()),
                variable_name="penyebab",
                value_name="total_jam",
            ).to_pandas()
            fig_comp = px.bar(
                melted,
                x="total_jam",
                y="nama_maskapai",
                color="penyebab",
                orientation="h",
                color_discrete_map=WARNA_PENYEBAB,
                title="Akumulasi Jam Keterlambatan Berdasarkan 5 Kategori Penyebab",
                labels={"total_jam": "Akumulasi Delay (Jam)", "nama_maskapai": "Maskapai", "penyebab": "Penyebab"},
            )
            fig_comp.update_layout(
                template="plotly_white",
                height=460,
                yaxis={"categoryorder": "total ascending"},
                legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
                margin={"l": 10, "r": 10, "t": 75, "b": 10},
            )
            st.plotly_chart(fig_comp, width="stretch")

    with b2:
        st.subheader("Alasan Pembatalan Penerbangan")
        if not pembatalan.is_empty():
            batal_pd = pembatalan.to_pandas()
            fig_batal = px.bar(
                batal_pd,
                x="deskripsi_alasan",
                y="jumlah_batal",
                color="deskripsi_alasan",
                text="jumlah_batal",
                title="Distribusi Penyebab Pembatalan Penerbangan",
                labels={"deskripsi_alasan": "Penyebab Pembatalan", "jumlah_batal": "Jumlah Penerbangan Batal"},
            )
            fig_batal.update_traces(texttemplate="%{text:,}", textposition="outside")
            fig_batal.update_layout(
                template="plotly_white",
                showlegend=False,
                height=460,
                margin={"l": 10, "r": 10, "t": 55, "b": 10},
            )
            st.plotly_chart(fig_batal, width="stretch")
        else:
            st.info("Tidak ada penerbangan yang dibatalkan pada filter ini.")

    # Insight 4: Kontras penyebab delay vs penyebab pembatalan
    if not komposisi.is_empty():
        jam_map = {
            "Pesawat Terlambat (Late Aircraft)": float(komposisi["jam_late_aircraft_delay"].sum()),
            "Maskapai (Airline)": float(komposisi["jam_airline_delay"].sum()),
            "Sistem Udara (Air System)": float(komposisi["jam_air_system_delay"].sum()),
            "Cuaca (Weather)": float(komposisi["jam_weather_delay"].sum()),
            "Keamanan (Security)": float(komposisi["jam_security_delay"].sum()),
        }
        total_jam = sum(jam_map.values())
        if total_jam > 0:
            urut = sorted(jam_map.items(), key=lambda item: item[1], reverse=True)
            top1_nama, top1_jam = urut[0]
            top2_nama, top2_jam = urut[1]
            teks_batal = ""
            if not pembatalan.is_empty():
                batal_top = pembatalan.row(0, named=True)
                total_batal = int(pembatalan["jumlah_batal"].sum())
                porsi_batal = batal_top["jumlah_batal"] * 100.0 / max(total_batal, 1)
                teks_batal = (
                    f" Sebaliknya, pada kasus pembatalan ({format_ribuan(total_batal)} penerbangan), "
                    f"**{batal_top['deskripsi_alasan']}** menjadi penyebab dominan sebesar **{porsi_batal:.1f}%**."
                )
            st.info(
                f"**Insight Penyebab Gangguan:** Akumulasi jam keterlambatan didominasi faktor operasional "
                f"**{top1_nama}** (**{top1_jam * 100.0 / total_jam:.1f}%**) dan **{top2_nama}** "
                f"(**{top2_jam * 100.0 / total_jam:.1f}%**), sedangkan cuaca menyumbang "
                f"**{jam_map['Cuaca (Weather)'] * 100.0 / total_jam:.1f}%** dari total jam delay.{teks_batal}"
            )


def _render_tab_spasial(peta_bandara: pl.DataFrame, top_rute: pl.DataFrame) -> None:
    """Tab 3: Peta spasial bandara AS, Top-15 rute rawan delay, dan narasi insight spasial."""
    st.subheader("Peta Sebaran Volume & Rata-rata Delay Keberangkatan Bandara AS")
    if not peta_bandara.is_empty():
        peta_pd = peta_bandara.to_pandas()
        fig_map = px.scatter_geo(
            peta_pd,
            lat="latitude",
            lon="longitude",
            size="total_keberangkatan",
            color="rata_dep_delay",
            hover_name="nama_bandara",
            hover_data={
                "kode_bandara": True,
                "kota": True,
                "state": True,
                "total_keberangkatan": ":,",
                "rata_dep_delay": ":.2f",
                "tingkat_batal_persen": ":.2f",
                "latitude": False,
                "longitude": False,
            },
            scope="usa",
            color_continuous_scale="RdYlGn_r",
            size_max=34,
            title="Peta Spasial Volume Keberangkatan dan Rata-rata Delay Bandara AS",
            labels={"rata_dep_delay": "Delay Berangkat (mnt)", "total_keberangkatan": "Keberangkatan"},
        )
        fig_map.update_layout(
            height=480,
            margin={"l": 0, "r": 0, "t": 45, "b": 0},
            geo={"bgcolor": "rgba(0,0,0,0)"},
        )
        st.plotly_chart(fig_map, width="stretch")
        st.caption(
            f"Menampilkan {peta_bandara.height} bandara dengan koordinat valid. "
            "Ukuran lingkaran = volume keberangkatan, warna = rata-rata delay keberangkatan."
        )
    else:
        st.info("Tidak ada bandara dengan koordinat valid pada kombinasi filter ini.")

    st.divider()
    st.subheader("Top-15 Rute dengan Rata-rata Delay Tiba Tertinggi")
    if not top_rute.is_empty():
        rute_pd = top_rute.sort("rata_arr_delay").to_pandas()
        fig_rute = px.bar(
            rute_pd,
            x="rata_arr_delay",
            y="rute",
            orientation="h",
            color="otp_persen",
            color_continuous_scale="RdYlGn",
            text="rata_arr_delay",
            hover_data=["total_penerbangan", "jarak_mil", "otp_persen"],
            title="Top-15 Rute Penerbangan dengan Rata-rata Delay Tiba Tertinggi",
            labels={"rata_arr_delay": "Rata-rata Delay Tiba (menit)", "rute": "Rute (Asal -> Tujuan)", "otp_persen": "OTP (%)"},
        )
        fig_rute.update_traces(texttemplate="%{text:.1f} mnt", textposition="outside")
        fig_rute.update_layout(
            template="plotly_white",
            height=470,
            margin={"l": 10, "r": 50, "t": 45, "b": 10},
        )
        st.plotly_chart(fig_rute, width="stretch")
    else:
        st.info("Tidak ada rute yang memenuhi ambang minimum penerbangan pada filter ini.")

    # Insight 5: Konsentrasi hub bandara & rute terpadat/rawan delay
    if not peta_bandara.is_empty():
        tersibuk = peta_bandara.row(0, named=True)
        hub_besar = peta_bandara.head(min(10, peta_bandara.height))
        tertinggi_delay = hub_besar.sort("rata_dep_delay", descending=True).row(0, named=True)
        teks_rute = ""
        if not top_rute.is_empty():
            r_top = top_rute.row(0, named=True)
            teks_rute = (
                f" Pada level rute, **{r_top['rute']}** mencatat rata-rata delay tiba tertinggi "
                f"(**{format_menit(r_top['rata_arr_delay'])}**, OTP **{format_persen(r_top['otp_persen'])}** "
                f"dari {format_ribuan(r_top['total_penerbangan'])} penerbangan)."
            )
        st.info(
            f"**Insight Spasial & Rute:** Bandara tersibuk pada filter ini adalah **{tersibuk['kode_bandara']} "
            f"({tersibuk['kota']}, {tersibuk['state']})** dengan **{format_ribuan(tersibuk['total_keberangkatan'])}** "
            f"keberangkatan (delay berangkat {format_menit(tersibuk['rata_dep_delay'])}, batal "
            f"{format_persen(tersibuk['tingkat_batal_persen'])}). Di antara bandara bervolume terbesar, "
            f"**{tertinggi_delay['kode_bandara']} ({tertinggi_delay['kota']})** memiliki tekanan delay tertinggi "
            f"(**{format_menit(tertinggi_delay['rata_dep_delay'])}**).{teks_rute}"
        )


def _render_tab_anomali_data(
    anomali: pl.DataFrame,
    sampel: pl.DataFrame,
    maskapai: pl.DataFrame,
    peta_bandara: pl.DataFrame,
) -> None:
    """Tab 4: Daftar hari anomali (IQR Polars), tabel Top-500 delay, dan unduh CSV."""
    st.subheader(f"Deteksi Hari Anomali Delay (Metode IQR Polars — {anomali.height} Hari)")
    if not anomali.is_empty():
        st.dataframe(
            anomali.sort("rata_arr_delay", descending=True),
            hide_index=True,
            width="stretch",
            column_config={
                "periode": st.column_config.DateColumn("Tanggal", format="DD MMM YYYY"),
                "total_penerbangan": st.column_config.NumberColumn("Total Penerbangan", format="localized"),
                "rata_arr_delay": st.column_config.NumberColumn("Rata-rata Delay Tiba (mnt)", format="%.2f"),
                "rata_dep_delay": st.column_config.NumberColumn("Rata-rata Delay Berangkat (mnt)", format="%.2f"),
                "otp_persen": st.column_config.NumberColumn("OTP (%)", format="%.2f%%"),
                "tingkat_batal_persen": st.column_config.NumberColumn("Batal (%)", format="%.2f%%"),
                "ma_7d": st.column_config.NumberColumn("MA 7 Hari (mnt)", format="%.2f"),
                "is_outlier": st.column_config.CheckboxColumn("Anomali"),
            },
        )
    else:
        st.info("Tidak ada hari anomali ekstrem (IQR) pada rentang filter terpilih.")

    st.divider()
    st.subheader("Cuplikan Top-500 Penerbangan dengan Delay Tiba Tertinggi")
    st.caption("Diambil dari tabel Gold `sampel_top_delay` di DuckDB dengan klausa `ORDER BY ARRIVAL_DELAY DESC LIMIT 500`.")
    if not sampel.is_empty():
        st.dataframe(
            sampel,
            hide_index=True,
            height=390,
            width="stretch",
            column_config={
                "tanggal": st.column_config.DateColumn("Tanggal", format="DD MMM YYYY"),
                "maskapai": st.column_config.TextColumn("Maskapai"),
                "nomor_penerbangan": st.column_config.NumberColumn("No. Penerbangan", format="%d"),
                "asal": st.column_config.TextColumn("Asal"),
                "tujuan": st.column_config.TextColumn("Tujuan"),
                "delay_berangkat": st.column_config.NumberColumn("Delay Berangkat (mnt)", format="%d"),
                "delay_tiba": st.column_config.NumberColumn("Delay Tiba (mnt)", format="%d"),
                "jarak_mil": st.column_config.NumberColumn("Jarak (mil)", format="localized"),
            },
        )
    else:
        st.info("Tidak ada cuplikan keterlambatan ekstrem pada filter ini.")

    st.divider()
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Unduh Ringkasan Per Maskapai (CSV)",
            data=maskapai.write_csv(),
            file_name="ringkasan_maskapai_us_dot_2015.csv",
            mime="text/csv",
            width="stretch",
        )
    with d2:
        st.download_button(
            "Unduh Ringkasan Per Bandara (CSV)",
            data=peta_bandara.write_csv(),
            file_name="ringkasan_bandara_us_dot_2015.csv",
            mime="text/csv",
            width="stretch",
        )


def _render_tab_model_ml(ml: dict) -> None:
    """Tab 5: Evaluasi model ML prediksi risiko keterlambatan pra-keberangkatan."""
    st.subheader("Evaluasi Model Prediksi Keterlambatan Pra-Keberangkatan (ML)")
    if not ml.get("tersedia"):
        st.warning(
            "Artefak evaluasi model ML belum tersedia. Jalankan `python -m src.model_delay` "
            "(atau unggah berkas `model_*` ke HuggingFace Datasets) lalu muat ulang aplikasi."
        )
        return

    r = ml["ringkasan"]
    m = r["metrik_uji"]
    b = r["metrik_baseline"]

    st.caption(
        f"Model: **{r['model']}** · Target: `{r['target']}` · "
        f"Split: **{r['skema_split']}** · "
        f"Data latih fit: {format_ribuan(r['jumlah_latih_fit'])} baris (dari {format_ribuan(r['jumlah_latih_penuh'])}) · "
        f"Data uji masa depan: **{format_ribuan(r['jumlah_uji'])}** baris · "
        f"Threshold F1 optimal: `{r['threshold_optimal']:.2f}`"
    )

    # 4 kartu metrik evaluasi utama vs baseline
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "ROC-AUC (Uji)",
        f"{m['roc_auc']:.4f}".replace(".", ","),
        delta=f"{m['roc_auc'] - b['roc_auc']:+.4f} vs baseline".replace(".", ","),
        help="Kemampuan peringkat risiko delay pada 932 ribu penerbangan masa depan (Nov–Des 2015).",
        border=True,
    )
    c2.metric(
        "PR-AUC (Uji)",
        f"{m['pr_auc']:.4f}".replace(".", ","),
        delta=f"{m['pr_auc'] - b['pr_auc']:+.4f} vs baseline".replace(".", ","),
        help="Area di bawah kurva Precision–Recall (kritis untuk kelas tidak seimbang ~17% delay).",
        border=True,
    )
    c3.metric(
        "F1-Score (Uji)",
        f"{m['f1_score']:.4f}".replace(".", ","),
        delta=f"{m['f1_score'] - b['f1_score']:+.4f} vs baseline".replace(".", ","),
        help=f"Precision: {m['precision'] * 100:.1f}% · Recall: {m['recall'] * 100:.1f}% pada threshold {r['threshold_optimal']:.2f}.",
        border=True,
    )
    c4.metric(
        "Recall Kelas Terlambat",
        f"{m['recall'] * 100:.1f}%".replace(".", ","),
        delta=f"{(m['recall'] - b['recall']) * 100:+.1f} pp vs baseline".replace(".", ","),
        help=f"Balanced Accuracy: {m['balanced_accuracy'] * 100:.1f}% · Durasi latih: {r['durasi_latih_detik']} detik.",
        border=True,
    )

    # Insight 6: Interpretasi metodologi anti-leakage & hasil evaluasi ML
    st.info(
        f"**Insight Evaluasi Model ML:** Model sengaja hanya memakai **{r['jumlah_fitur']} fitur pra-keberangkatan** "
        f"(jadwal, rute, jarak, kepadatan hub, serta laju delay historis lewat *5-fold out-of-fold encoding* tanpa "
        f"`DEPARTURE_DELAY` atau `TAXI_OUT` agar bebas kebocoran data). Pada **{format_ribuan(r['jumlah_uji'])}** "
        f"penerbangan uji Nov–Des 2015, model mencapai **ROC-AUC {m['roc_auc']:.4f}** (unggul **+{m['roc_auc'] - b['roc_auc']:.4f}** "
        f"atas baseline acak 0,5000) dan **F1-Score {m['f1_score']:.4f}** (**{m['f1_score'] / max(b['f1_score'], 1e-6):.2f}x** baseline) "
        f"dengan menjaring **{m['recall'] * 100:.1f}%** kasus keterlambatan sebelum pesawat lepas landas. "
        f"Sisa variansi yang belum tertangkap mencerminkan gangguan dinamis hari-H (cuaca mendadak & kendala teknis) yang tidak tersedia sebelum keberangkatan."
    )

    g1, g2 = st.columns([2, 3])
    with g1:
        st.subheader("Confusion Matrix (Data Uji Nov–Des 2015)")
        cm_pd = ml["confusion_matrix"].to_pandas()
        pivot_cm = cm_pd.pivot(index="aktual", columns="prediksi", values="jumlah").reindex(
            index=["Tepat Waktu (<=15 mnt)", "Terlambat (>15 mnt)"],
            columns=["Tepat Waktu", "Terlambat"],
        )
        fig_cm = px.imshow(
            pivot_cm,
            text_auto=",",
            aspect="auto",
            color_continuous_scale="Blues",
            title="Confusion Matrix Prediksi Keterlambatan (Threshold Optimal)",
            labels={"x": "Kelas Prediksi", "y": "Kelas Aktual", "color": "Jumlah Penerbangan"},
        )
        fig_cm.update_layout(height=410, margin={"l": 10, "r": 10, "t": 45, "b": 10})
        st.plotly_chart(fig_cm, width="stretch")

    with g2:
        st.subheader("Permutation Feature Importance (Skor ROC-AUC)")
        fi_pd = ml["feature_importance"].head(10).sort("importance_mean").to_pandas()
        fig_fi = px.bar(
            fi_pd,
            x="importance_mean",
            y="label_fitur",
            error_x="importance_std",
            orientation="h",
            color="importance_mean",
            color_continuous_scale="Teal",
            title="10 Fitur Pra-Keberangkatan Paling Berpengaruh (Penurunan ROC-AUC)",
            labels={"importance_mean": "Rata-rata Penurunan ROC-AUC", "label_fitur": "Fitur Pra-Keberangkatan"},
        )
        fig_fi.update_layout(
            template="plotly_white",
            coloraxis_showscale=False,
            height=410,
            margin={"l": 10, "r": 20, "t": 45, "b": 10},
        )
        st.plotly_chart(fig_fi, width="stretch")

    st.divider()
    k1, k2 = st.columns(2)
    with k1:
        st.subheader("Kalibrasi Risiko Delay per Jam Keberangkatan")
        jam_pd = ml["risiko_jam"].to_pandas()
        fig_jam = go.Figure()
        fig_jam.add_trace(
            go.Scatter(
                x=jam_pd["jam"],
                y=jam_pd["tingkat_delay_aktual"],
                mode="lines+markers",
                name="Aktual Nov–Des (%)",
                line={"color": "#2563eb", "width": 2.4},
            )
        )
        fig_jam.add_trace(
            go.Scatter(
                x=jam_pd["jam"],
                y=jam_pd["prob_delay_prediksi"],
                mode="lines+markers",
                name="Rata-rata Probabilitas Prediksi (%)",
                line={"color": "#f97316", "width": 2.4, "dash": "dash"},
            )
        )
        fig_jam.update_layout(
            title={"text": "Perbandingan Laju Delay Aktual vs Prediksi Model per Jam", "x": 0.0},
            template="plotly_white",
            hovermode="x unified",
            height=390,
            xaxis_title="Jam Keberangkatan Terjadwal (00–23)",
            yaxis_title="Proporsi / Probabilitas Terlambat (%)",
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
            margin={"l": 10, "r": 10, "t": 65, "b": 10},
        )
        st.plotly_chart(fig_jam, width="stretch")

    with k2:
        st.subheader("Kalibrasi Risiko Delay per Maskapai (Uji Nov–Des)")
        mp_pd = ml["risiko_maskapai"].to_pandas()
        fig_mp = go.Figure()
        fig_mp.add_trace(
            go.Bar(
                x=mp_pd["kode_maskapai"],
                y=mp_pd["tingkat_delay_aktual"],
                name="Aktual Nov–Des (%)",
                marker_color="#2563eb",
                hovertext=mp_pd["nama_maskapai"],
            )
        )
        fig_mp.add_trace(
            go.Bar(
                x=mp_pd["kode_maskapai"],
                y=mp_pd["prob_delay_prediksi"],
                name="Prediksi Model (%)",
                marker_color="#f97316",
                hovertext=mp_pd["nama_maskapai"],
            )
        )
        fig_mp.update_layout(
            title={"text": "Laju Delay Aktual vs Prediksi Model per Maskapai", "x": 0.0},
            barmode="group",
            template="plotly_white",
            height=390,
            xaxis_title="Kode Maskapai (IATA)",
            yaxis_title="Proporsi / Probabilitas Terlambat (%)",
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
            margin={"l": 10, "r": 10, "t": 65, "b": 10},
        )
        st.plotly_chart(fig_mp, width="stretch")

    # Insight 7: Interpretasi fitur terpenting & kalibrasi kurva
    fi_top = ml["feature_importance"].row(0, named=True)
    fi_second = ml["feature_importance"].row(1, named=True)
    st.info(
        f"**Insight Faktor Prediktif & Kalibrasi:** Berdasarkan *permutation importance*, prediktor paling dominan adalah "
        f"**{fi_top['label_fitur']}** (kontribusi ROC-AUC `{fi_top['importance_mean']:.4f}`) dan "
        f"**{fi_second['label_fitur']}** (`{fi_second['importance_mean']:.4f}`). Hasil ini selaras dengan pola "
        f"heatmap pada Tab 1: kurva probabilitas prediksi model naik konsisten dari pagi hari (~7–8% pada pukul 05–06) "
        f"menuju puncak malam (~27–28% pada pukul 18–20), mengikuti tren keterlambatan aktual Nov–Des 2015."
    )

    with st.expander("Strategi Hemat Memori & Metodologi Pipeline ML (`src/model_delay.py`)"):
        for item in r.get("strategi_hemat_memori", []):
            st.markdown(f"- {item}")


# ---------------------------------------------------------------------------
# 3. Alur Utama Aplikasi
# ---------------------------------------------------------------------------
info_sumber = q.sumber_data(hf_dataset=_ambil_override_hf())
try:
    get_koneksi()
    opsi = get_opsi_filter()
except (duckdb.Error, OSError) as exc:
    st.error(f"Gagal menghubungkan DuckDB ke sumber dataset: {exc}")
    st.info(
        "Lokal: jalankan `python -m src.prepare_data` terlebih dahulu. "
        "Di Streamlit Community Cloud: pastikan dataset publik di HuggingFace Datasets dapat diakses lewat `hf://`."
    )
    st.stop()

peta_maskapai = dict(zip(opsi["maskapai"]["kode"].to_list(), opsi["maskapai"]["nama"].to_list(), strict=False))
peta_bandara = {
    row["kode"]: f"{row['kota']}, {row['state']}"
    for row in opsi["bandara_asal"].iter_rows(named=True)
}

with st.sidebar:
    st.header("Filter Analisis")
    with st.form("form_filter"):
        rentang = st.date_input(
            "Rentang Tanggal (2015)",
            value=(opsi["tgl_min"], opsi["tgl_max"]),
            min_value=opsi["tgl_min"],
            max_value=opsi["tgl_max"],
        )
        bulan_pilih = st.multiselect(
            "Bulan (opsional)",
            options=opsi["daftar_bulan"],
            format_func=lambda m: f"{m:02d} — {NAMA_BULAN[m]}",
            placeholder="Semua bulan",
        )
        maskapai_pilih = st.multiselect(
            "Maskapai",
            options=list(peta_maskapai.keys()),
            format_func=lambda k: f"{k} — {peta_maskapai[k]}",
            placeholder="Semua maskapai (14)",
        )
        state_pilih = st.multiselect(
            "Negara Bagian Asal (State)",
            options=opsi["state_asal"],
            placeholder="Semua negara bagian",
        )
        bandara_pilih = st.multiselect(
            "Bandara Asal (IATA)",
            options=list(peta_bandara.keys()),
            format_func=lambda k: f"{k} — {peta_bandara[k]}",
            placeholder="Semua bandara",
        )
        label_gran = st.radio("Granularitas Tren", list(GRANULARITAS.keys()), index=0, horizontal=True)
        st.form_submit_button("Terapkan filter", type="primary", width="stretch")

    st.divider()
    tanpa_cache = st.toggle(
        "Mode demo: matikan cache",
        help="Aktifkan untuk membandingkan durasi kueri langsung ke DuckDB vs dengan @st.cache_data.",
    )
    if st.button("Kosongkan cache data", width="stretch"):
        st.cache_data.clear()
        st.toast("Cache data berhasil dikosongkan.")

if not isinstance(rentang, (tuple, list)) or len(rentang) != 2:
    st.info("Pilih tanggal awal dan akhir pada sidebar, lalu tekan **Terapkan filter**.")
    st.stop()

tgl_awal, tgl_akhir = rentang
if tgl_awal > tgl_akhir:
    st.warning("Tanggal awal tidak boleh lebih besar dari tanggal akhir.")
    st.stop()

fungsi_query = hitung_dashboard if tanpa_cache else hitung_dashboard_cached
t0 = time.perf_counter()
with st.spinner("Menjalankan kueri DuckDB atas 5,8 juta catatan penerbangan ..."):
    data = fungsi_query(
        tuple(sorted(bulan_pilih)),
        tuple(sorted(maskapai_pilih)),
        tuple(sorted(state_pilih)),
        tuple(sorted(bandara_pilih)),
        tgl_awal,
        tgl_akhir,
        GRANULARITAS[label_gran],
    )
durasi_ms = (time.perf_counter() - t0) * 1000

st.title("Dashboard Analitik Penerbangan US DOT 2015")
st.caption(
    f"Sumber: `{info_sumber['label']}` ({info_sumber['mode']}) · "
    f"Periode {tgl_awal:%d %b %Y} – {tgl_akhir:%d %b %Y} · "
    f"Maskapai: {', '.join(maskapai_pilih) or 'semua'} · "
    f"State: {', '.join(state_pilih) or 'semua'}"
)

kpi = data["kpi"]
if not kpi["total_penerbangan"]:
    st.warning("Tidak ada data penerbangan untuk kombinasi filter yang dipilih. Ubah pilihan filter di sidebar.")
    st.stop()

_render_kpi(kpi, data["kpi_pembanding"], data["label_pembanding"])

tab_tren, tab_maskapai, tab_spasial, tab_anomali, tab_ml = st.tabs(
    [
        "Tren Temporal & Pola Waktu",
        "Performa Maskapai & Penyebab Delay",
        "Peta Spasial Bandara & Rute",
        "Anomali & Data Detail",
        "Evaluasi Model ML",
    ]
)

with tab_tren:
    _render_tab_temporal(data["tren"], data["anomali_harian"], data["pola_waktu"], label_gran)

with tab_maskapai:
    _render_tab_maskapai(data["maskapai"], data["komposisi_delay"], data["pembatalan"])

with tab_spasial:
    _render_tab_spasial(data["peta_bandara"], data["top_rute"])

with tab_anomali:
    _render_tab_anomali_data(data["anomali_harian"], data["sampel"], data["maskapai"], data["peta_bandara"])

with tab_ml:
    _render_tab_model_ml(get_model_eval())

st.divider()
st.caption(
    f"Waktu ambil data: **{durasi_ms:,.0f} ms** "
    f"({'tanpa cache — kueri dijalankan ulang di DuckDB' if tanpa_cache else 'dengan @st.cache_data'}). "
    "Ulangi kombinasi filter yang sama untuk melihat cache hit mendekati 0 ms."
)
