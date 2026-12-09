# app.py
# NEXUS - Sistem Klasifikasi Seleksi Calon Anggota FPCI UNEJ
# Jalankan lokal: streamlit run app.py

import os
import html
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

import latih_model as lm


# ---------------------------------------------------------------------
# KONFIGURASI HALAMAN
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="NEXUS | Seleksi Anggota FPCI UNEJ",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

FILE_DATA = "data_pendaftar.csv"
FILE_MODEL = "model.pkl"
FITUR = lm.FITUR

NAMA_FITUR = {
    "ipk": "IPK",
    "tes_tulis": "Nilai tes tertulis",
    "wawancara": "Nilai wawancara",
    "pengalaman_org": "Pengalaman organisasi",
    "berkas_lengkap": "Berkas yang diunggah",
}

# ---------------------------------------------------------------------
# TEMA / CSS
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    :root {
        --navy: #142B4A;
        --navy-2: #1D3B60;
        --gold: #D5A94D;
        --gold-soft: #F8EFD9;
        --ink: #1F2937;
        --muted: #68758A;
        --canvas: #F4F6FA;
        --line: #E5EAF1;
        --green: #27866A;
        --red: #B94A55;
    }

    .stApp { background: var(--canvas); color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(244, 246, 250, 0.92); }
    .block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #142B4A 0%, #10223B 100%);
        border-right: 1px solid rgba(255,255,255,0.08);
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] small { color: #EAF0F8 !important; }

    [data-testid="stSidebar"] [data-testid="stRadio"] > label {
        color: #D5A94D !important; font-weight: 700;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label {
        background: rgba(255,255,255,0.045);
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 10px; padding: 9px 12px; margin-bottom: 7px;
        transition: all .15s ease;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(255,255,255,0.12);
        border-color: rgba(213,169,77,0.45);
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: rgba(213,169,77,0.18);
        border-color: var(--gold);
    }

    .brand-card {
        padding: 18px 16px; border-radius: 16px;
        background: linear-gradient(135deg, rgba(255,255,255,0.12), rgba(255,255,255,0.035));
        border: 1px solid rgba(255,255,255,0.13); margin: 4px 0 22px 0;
    }

    .brand-mark {
        display: inline-flex; width: 42px; height: 42px;
        align-items: center; justify-content: center; border-radius: 12px;
        background: var(--gold); color: var(--navy); font-size: 22px;
        font-weight: 900; margin-bottom: 12px;
    }

    .brand-name { color: #FFFFFF; font-size: 22px; font-weight: 800; letter-spacing: 2px; line-height: 1.1; }
    .brand-sub { color: #D5A94D; font-size: 10px; font-weight: 700; letter-spacing: 1.5px; margin-top: 6px; }
    .brand-desc { color: #D9E3F0; font-size: 12px; line-height: 1.55; margin-top: 12px; }

    .page-header {
        background: #FFFFFF; border: 1px solid var(--line); border-radius: 18px;
        padding: 24px 28px; margin-bottom: 22px;
        box-shadow: 0 5px 18px rgba(20,43,74,0.045); position: relative; overflow: hidden;
    }

    .page-header:after {
        content: ""; position: absolute; top: 0; right: 0; width: 7px; height: 100%;
        background: var(--gold);
    }

    .eyebrow {
        color: #A77C25; text-transform: uppercase; letter-spacing: 1.6px;
        font-size: 10px; font-weight: 800; margin-bottom: 8px;
    }

    .page-title {
        color: var(--navy); font-size: clamp(25px, 3vw, 34px);
        font-weight: 800; line-height: 1.15; margin: 0;
    }

    .page-desc { color: var(--muted); font-size: 14px; margin-top: 9px; line-height: 1.6; max-width: 900px; }

    .hero {
        background: linear-gradient(115deg, #142B4A 0%, #1D3B60 72%, #25496F 100%);
        border-radius: 20px; padding: 30px 32px; color: white; margin-bottom: 22px;
        box-shadow: 0 12px 28px rgba(20,43,74,0.16); position: relative; overflow: hidden;
    }

    .hero:after {
        content: "N"; position: absolute; right: 28px; top: -45px; font-size: 210px;
        line-height: 1; font-weight: 900; color: rgba(255,255,255,0.045); pointer-events: none;
    }

    .hero-kicker { color: #E7C779; font-size: 11px; font-weight: 800; letter-spacing: 2px; text-transform: uppercase; margin-bottom: 12px; }
    .hero-title { color: #FFFFFF; font-size: clamp(26px, 3vw, 38px); line-height: 1.12; font-weight: 800; max-width: 760px; margin: 0 0 12px 0; }
    .hero-text { color: #DCE6F2; font-size: 14px; line-height: 1.7; max-width: 760px; margin: 0; }
    .hero-tag {
        display: inline-block; color: #F6E5B9; border: 1px solid rgba(213,169,77,0.55);
        background: rgba(213,169,77,0.12); border-radius: 30px; padding: 6px 11px;
        font-size: 11px; font-weight: 700; margin-top: 18px;
    }

    .metric-card {
        background: #FFFFFF; border: 1px solid var(--line); border-radius: 15px;
        padding: 17px 18px; min-height: 116px;
        box-shadow: 0 4px 14px rgba(20,43,74,0.035);
    }

    .metric-top { display: flex; justify-content: space-between; align-items: center; gap: 10px; }
    .metric-label { color: var(--muted); font-size: 12px; font-weight: 650; }
    .metric-icon {
        width: 32px; height: 32px; border-radius: 10px; display: flex;
        align-items: center; justify-content: center; font-size: 16px; background: #EEF2F8;
    }
    .metric-value { color: var(--navy); font-size: 29px; font-weight: 800; line-height: 1.2; margin-top: 9px; }
    .metric-note { color: #8994A5; font-size: 10px; margin-top: 3px; }

    .section-heading {
        background: #FFFFFF; border: 1px solid var(--line); border-radius: 14px;
        padding: 14px 17px; margin: 12px 0 10px 0;
        box-shadow: 0 3px 12px rgba(20,43,74,0.03);
    }
    .panel-title { color: var(--navy); font-size: 16px; font-weight: 800; margin-bottom: 5px; }
    .panel-subtitle { color: var(--muted); font-size: 12px; line-height: 1.55; }

    .step-card { background: #FFFFFF; border: 1px solid var(--line); border-radius: 14px; padding: 16px; height: 100%; }
    .step-number { color: #A77C25; font-size: 11px; font-weight: 900; letter-spacing: 1px; }
    .step-title { color: var(--navy); font-size: 14px; font-weight: 800; margin: 7px 0 5px 0; }
    .step-text { color: var(--muted); font-size: 12px; line-height: 1.55; }

    .result-card { border-radius: 15px; padding: 18px 20px; border: 1px solid; margin: 12px 0 16px 0; }
    .result-accepted { background: #EDF7F1; border-color: #B8DDC7; }
    .result-rejected { background: #FDF0F1; border-color: #EBC2C6; }
    .result-label { font-size: 10px; letter-spacing: 1.4px; text-transform: uppercase; font-weight: 800; margin-bottom: 5px; }
    .result-value { font-size: 25px; font-weight: 900; margin-bottom: 4px; }
    .result-note { font-size: 12px; color: #5E6877; }

    div[data-testid="stMetric"] {
        background: #FFFFFF; border: 1px solid var(--line); padding: 13px 15px;
        border-radius: 13px; box-shadow: 0 3px 12px rgba(20,43,74,0.035);
    }
    div[data-testid="stMetric"] label { color: var(--muted); }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: var(--navy); font-weight: 800; }

    .stButton > button, .stFormSubmitButton > button {
        border-radius: 10px; border: 1px solid var(--navy); background: var(--navy);
        color: #FFFFFF; font-weight: 700; padding: 0.55rem 1.1rem; transition: all .15s ease;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover {
        border-color: #A77C25; background: #1D3B60; color: #FFFFFF;
        box-shadow: 0 5px 13px rgba(20,43,74,0.15);
    }
    .stDownloadButton > button { border-radius: 10px; }
    div[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
    div[data-testid="stForm"] { background: #FFFFFF; border: 1px solid var(--line); border-radius: 16px; padding: 20px; }
    div[data-baseweb="input"] > div, div[data-baseweb="select"] > div { border-radius: 9px; }
    h1, h2, h3 { color: var(--navy); }
    .small-muted { color: var(--muted); font-size: 12px; }
    hr { border-color: var(--line); }
    footer {visibility: hidden;}
    #MainMenu {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# FUNGSI BANTU DATA DAN MODEL
# ---------------------------------------------------------------------
@st.cache_data
def baca_data():
    if not os.path.exists(FILE_DATA):
        import buat_data  # noqa: F401
    return lm.muat_data(FILE_DATA)


@st.cache_resource
def baca_model():
    if not os.path.exists(FILE_MODEL):
        model, nama, _, _ = lm.latih(baca_data())
        lm.simpan_model(model, FILE_MODEL)
    return lm.muat_model(FILE_MODEL)


def kasus_mirip(dataframe, input_baru, jumlah=3):
    """CBR tahap Retrieve: mencari kasus lama dengan jarak Euclidean terdekat."""
    scaler = StandardScaler().fit(dataframe[FITUR])
    semua = scaler.transform(dataframe[FITUR])
    baru = scaler.transform(pd.DataFrame([input_baru])[FITUR])
    jarak = np.sqrt(((semua - baru) ** 2).sum(axis=1))
    hasil = dataframe.copy()
    hasil["jarak"] = jarak
    hasil["kemiripan"] = 1 / (1 + jarak)
    return hasil.sort_values("jarak").head(jumlah)


def header_halaman(kicker, judul, deskripsi):
    st.markdown(
        f"""
        <div class="page-header">
            <div class="eyebrow">{html.escape(kicker)}</div>
            <div class="page-title">{html.escape(judul)}</div>
            <div class="page-desc">{html.escape(deskripsi)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def kartu_angka(label, nilai, ikon, catatan="", warna_latar="#EEF2F8"):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-top">
                <div class="metric-label">{html.escape(str(label))}</div>
                <div class="metric-icon" style="background:{warna_latar}">{ikon}</div>
            </div>
            <div class="metric-value">{html.escape(str(nilai))}</div>
            <div class="metric-note">{html.escape(str(catatan))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def panel_judul(judul, deskripsi=""):
    st.markdown(
        f"""
        <div class="section-heading">
            <div class="panel-title">{html.escape(judul)}</div>
            <div class="panel-subtitle">{html.escape(deskripsi)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def rapikan_sumbu(ax):
    ax.set_facecolor("#FFFFFF")
    ax.grid(axis="y", alpha=0.18, linestyle="--")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#DDE3EC")
    ax.spines["bottom"].set_color("#DDE3EC")
    ax.tick_params(colors="#64748B", labelsize=9)


def gambar_confusion(tp, fn, fp, tn, judul=""):
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    matriks = np.array([[tp, fn], [fp, tn]])
    ax.imshow(matriks, cmap="Blues")
    ambang = matriks.max() / 2 if matriks.max() else 0
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, matriks[i, j],
                ha="center", va="center", fontsize=16, fontweight="bold",
                color="white" if matriks[i, j] > ambang else "#142B4A",
            )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Diterima", "Ditolak"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Diterima", "Ditolak"])
    ax.set_xlabel("Prediksi", color="#64748B")
    ax.set_ylabel("Aktual", color="#64748B")
    ax.set_title(judul, color="#142B4A", fontweight="bold", pad=12)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------
# DATA DAN NAVIGASI
# ---------------------------------------------------------------------
df = baca_data()

if "pesan_simpan" in st.session_state:
    st.success(st.session_state.pop("pesan_simpan"))

st.sidebar.markdown(
    """
    <div class="brand-card">
        <div class="brand-mark">N</div>
        <div class="brand-name">NEXUS</div>
        <div class="brand-sub">FPCI UNEJ SELECTION SYSTEM</div>
        <div class="brand-desc">
            Sistem pendukung keputusan untuk membantu pengurus
            mengelola proses seleksi calon anggota.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown("### NAVIGASI")
halaman = st.sidebar.radio(
    "Pilih halaman",
    [
        "Beranda",
        "Data Pendaftar",
        "Evaluasi Model",
        "Prediksi Pendaftar",
        "Klasterisasi Pendaftar",
    ],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    <div style="font-size:11px;line-height:1.7;color:#DCE6F2">
        <b style="color:#E7C779">KELOMPOK 3 · NEXUS</b><br>
        D4 Teknologi Rekayasa Perangkat Lunak<br>
        Politeknik Negeri Banyuwangi<br><br>
        <span style="color:#AFC0D4">Data yang digunakan merupakan data simulasi.</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# BERANDA
# ---------------------------------------------------------------------
if halaman == "Beranda":
    total = len(df)
    diterima = int((df["status"] == "Diterima").sum())
    ditolak = int((df["status"] == "Ditolak").sum())
    jumlah_divisi = int(df["divisi"].nunique()) if "divisi" in df.columns else 0

    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">NEXUS · FPCI UNEJ</div>
            <div class="hero-title">Sistem Klasifikasi Seleksi Calon Anggota</div>
            <p class="hero-text">
                Platform pendukung proses seleksi yang membantu pengurus membaca data,
                mengevaluasi pola pendaftar, dan memperoleh saran status berdasarkan
                model Machine Learning.
            </p>
            <span class="hero-tag">MACHINE LEARNING · DECISION SUPPORT SYSTEM</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Ringkasan data pendaftar")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        kartu_angka("Total pendaftar", total, "👥", "Seluruh data dalam dataset", "#EAF0F8")
    with m2:
        kartu_angka("Diterima", diterima, "✓", "Status pada dataset", "#E8F5ED")
    with m3:
        kartu_angka("Ditolak", ditolak, "×", "Status pada dataset", "#FBECEE")
    with m4:
        kartu_angka("Divisi pilihan", jumlah_divisi, "▦", "Jumlah divisi yang tersedia", "#F8F0DF")

    st.markdown("")
    kiri, kanan = st.columns([1.15, 0.85], gap="large")

    with kiri:
        panel_judul(
            "Gambaran sistem",
            "Sistem memberikan saran berdasarkan pola dari data pendaftar sebelumnya.",
        )
        st.markdown(
            """
            **Alur kerja aplikasi**
            1. Data pendaftar disiapkan dan dibagi menjadi data training serta testing.
            2. Model klasifikasi dilatih dan dievaluasi menggunakan metrik pengujian.
            3. Model digunakan untuk memberikan saran status bagi pendaftar baru.
            4. Pengurus dapat meninjau saran, mengoreksi keputusan, dan menyimpan kasus baru.
            """
        )

    with kanan:
        panel_judul("Komposisi status", "Distribusi status pada dataset simulasi.")
        fig, ax = plt.subplots(figsize=(4.2, 3.1))
        nilai = [diterima, ditolak]
        if sum(nilai) > 0:
            ax.pie(
                nilai,
                labels=["Diterima", "Ditolak"],
                autopct="%1.0f%%",
                startangle=90,
                colors=["#27866A", "#D5A94D"],
                wedgeprops={"width": 0.38, "edgecolor": "white", "linewidth": 3},
                textprops={"color": "#475569", "fontsize": 9},
            )
            ax.text(0, 0, f"{total}\nData", ha="center", va="center",
                    fontsize=16, fontweight="bold", color="#142B4A")
        else:
            ax.text(0.5, 0.5, "Belum ada data", ha="center", va="center")
        ax.axis("equal")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown("#### Fitur utama")
    fitur_cols = st.columns(4)
    fitur_info = [
        ("01", "Data pendaftar", "Melihat, memfilter, dan memahami data seleksi."),
        ("02", "Evaluasi model", "Membandingkan algoritma dan metrik klasifikasi."),
        ("03", "Prediksi pendaftar", "Mendapatkan saran status dan kasus yang mirip."),
        ("04", "Klasterisasi", "Mengelompokkan profil pendaftar dengan K-Means."),
    ]
    for col, (nomor, judul, deskripsi) in zip(fitur_cols, fitur_info):
        with col:
            st.markdown(
                f"""
                <div class="step-card">
                    <div class="step-number">{nomor} / FITUR</div>
                    <div class="step-title">{judul}</div>
                    <div class="step-text">{deskripsi}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("")
    st.info(
        "Catatan: aplikasi menggunakan data simulasi karena data pendaftar asli mengandung "
        "informasi pribadi. Hasil prediksi merupakan saran sistem, bukan keputusan final "
        "penerimaan anggota. Keputusan akhir tetap berada pada pengurus."
    )


# ---------------------------------------------------------------------
# DATA PENDAFTAR
# ---------------------------------------------------------------------
elif halaman == "Data Pendaftar":
    header_halaman(
        "Eksplorasi data",
        "Data Pendaftar",
        "Lihat distribusi data, saring berdasarkan status, dan amati karakteristik pendaftar.",
    )

    total = len(df)
    diterima = int((df["status"] == "Diterima").sum())
    ditolak = int((df["status"] == "Ditolak").sum())

    c1, c2, c3 = st.columns(3)
    with c1:
        kartu_angka("Jumlah pendaftar", total, "👥", "Total baris data", "#EAF0F8")
    with c2:
        kartu_angka("Diterima", diterima, "✓", "Berdasarkan label dataset", "#E8F5ED")
    with c3:
        kartu_angka("Ditolak", ditolak, "×", "Berdasarkan label dataset", "#FBECEE")

    st.markdown("")
    panel_judul("Daftar calon anggota", "Gunakan filter untuk menampilkan data berdasarkan status.")
    pilihan = st.multiselect(
        "Filter status",
        ["Diterima", "Ditolak"],
        default=["Diterima", "Ditolak"],
    )
    data_tampil = df[df["status"].isin(pilihan)]
    st.dataframe(data_tampil, use_container_width=True, hide_index=True)
    st.caption(f"Menampilkan {len(data_tampil)} dari {len(df)} pendaftar.")

    kiri, kanan = st.columns(2, gap="large")
    with kiri:
        panel_judul("Jumlah pendaftar per divisi", "Perbandingan status pada setiap divisi.")
        per_divisi = df.groupby(["divisi", "status"]).size().unstack(fill_value=0)
        per_divisi = per_divisi.reindex(columns=["Diterima", "Ditolak"], fill_value=0)
        fig, ax = plt.subplots(figsize=(6, 3.8))
        per_divisi.plot(
            kind="barh",
            stacked=True,
            ax=ax,
            color=["#27866A", "#D5A94D"],
            width=0.65,
        )
        ax.set_xlabel("Jumlah pendaftar", color="#64748B")
        ax.set_ylabel("")
        ax.legend(frameon=False, fontsize=8)
        rapikan_sumbu(ax)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with kanan:
        panel_judul("Sebaran IPK dan nilai wawancara", "Setiap titik menunjukkan satu pendaftar.")
        fig, ax = plt.subplots(figsize=(6, 3.8))
        for status, warna in [("Diterima", "#27866A"), ("Ditolak", "#D5A94D")]:
            bagian = df[df["status"] == status]
            ax.scatter(
                bagian["ipk"], bagian["wawancara"],
                label=status, alpha=0.72, c=warna, s=36,
                edgecolors="white", linewidths=0.4,
            )
        ax.set_xlabel("IPK", color="#64748B")
        ax.set_ylabel("Nilai wawancara", color="#64748B")
        ax.legend(frameon=False, fontsize=8)
        rapikan_sumbu(ax)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    panel_judul("Ringkasan atribut", "Statistik deskriptif dari fitur yang digunakan dalam klasifikasi.")
    ringkasan = df[FITUR].describe().rename(index={
        "count": "Jumlah data",
        "mean": "Rata-rata",
        "std": "Simpangan baku",
        "min": "Minimum",
        "25%": "Kuartil 1",
        "50%": "Median",
        "75%": "Kuartil 3",
        "max": "Maksimum",
    }).round(2)
    st.dataframe(ringkasan, use_container_width=True)


# ---------------------------------------------------------------------
# EVALUASI MODEL
# ---------------------------------------------------------------------
elif halaman == "Evaluasi Model":
    header_halaman(
        "Pengujian machine learning",
        "Evaluasi Model Klasifikasi",
        "Bandingkan performa algoritma dan pahami jenis kesalahan prediksi pada data testing.",
    )

    X_train, X_test, y_train, y_test = lm.bagi_data(df)
    a, b = st.columns(2)
    with a:
        st.metric("Data training", len(X_train), help="Bagian data yang digunakan untuk melatih model.")
    with b:
        st.metric("Data testing", len(X_test), help="Bagian data yang digunakan untuk menguji model.")
    st.caption("Pembagian data mengikuti fungsi pada project: 80% training dan 20% testing.")

    panel_judul("1. Pemilihan nilai k pada KNN", "Nilai k diuji dari 1 sampai 15 menggunakan cross-validation pada data training.")
    k_terbaik, hasil_k = lm.cari_k_terbaik(X_train, y_train)
    st.markdown(f"Nilai k terbaik berdasarkan F1 macro cross-validation adalah **k = {k_terbaik}**.")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(
        list(hasil_k.keys()), list(hasil_k.values()),
        marker="o", linewidth=2.5, color="#D5A94D",
        markerfacecolor="#142B4A", markeredgecolor="white", markersize=7,
    )
    ax.set_xlabel("Nilai k", color="#64748B")
    ax.set_ylabel("F1 macro (CV)", color="#64748B")
    rapikan_sumbu(ax)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    k = st.slider("Nilai k untuk perbandingan model", 1, 15, int(k_terbaik))

    panel_judul("2. Perbandingan algoritma", "Evaluasi KNN, Naive Bayes, dan Decision Tree pada data testing.")
    kandidat = lm.buat_kandidat(k)
    baris = []
    hasil_cm = {}
    for nama, model_kandidat in kandidat.items():
        model_kandidat.fit(X_train, y_train)
        pred = model_kandidat.predict(X_test)
        tp, fn, fp, tn = lm.ambil_tp_fn_fp_tn(y_test, pred)
        hasil_cm[nama] = (tp, fn, fp, tn)
        baris.append({"Algoritma": nama, **lm.hitung_metrik(tp, fn, fp, tn)})

    tabel = pd.DataFrame(baris).set_index("Algoritma").round(3)
    st.dataframe(tabel, use_container_width=True)

    panel_judul("3. Confusion matrix", "Matriks memperlihatkan perbandingan label aktual dan hasil prediksi.")
    kolom = st.columns(len(hasil_cm))
    for kol, (nama, cm) in zip(kolom, hasil_cm.items()):
        with kol:
            fig = gambar_confusion(*cm, judul=nama)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            tp, fn, fp, tn = cm
            st.caption(f"TP = {tp} · FN = {fn} · FP = {fp} · TN = {tn}")
    st.markdown(
        """
        **Cara membaca:** kelas positif adalah *Diterima*. FN berarti pendaftar yang
        sebenarnya diterima tetapi diprediksi ditolak. FP berarti pendaftar yang
        sebenarnya ditolak tetapi diprediksi diterima.
        """
    )

    panel_judul("4. Pengaruh metode pengukuran jarak pada KNN", "Membandingkan beberapa metrik jarak dengan nilai k yang sama.")
    baris_jarak = []
    for nama_metrik, param in [
        ("Euclidean", dict(metric="euclidean")),
        ("Manhattan", dict(metric="manhattan")),
        ("Minkowski (p=3)", dict(metric="minkowski", p=3)),
        ("Cosine", dict(metric="cosine", algorithm="brute")),
    ]:
        model_jarak = make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=k, **param),
        )
        model_jarak.fit(X_train, y_train)
        pred_jarak = model_jarak.predict(X_test)
        tp, fn, fp, tn = lm.ambil_tp_fn_fp_tn(y_test, pred_jarak)
        baris_jarak.append({"Jarak": nama_metrik, **lm.hitung_metrik(tp, fn, fp, tn)})
    st.dataframe(pd.DataFrame(baris_jarak).set_index("Jarak").round(3), use_container_width=True)
    st.caption("Euclidean digunakan sebagai pengukuran jarak default pada implementasi KNN project ini.")

    st.warning(
        f"Data testing hanya {len(X_test)} baris. Perubahan satu atau dua prediksi dapat "
        "mengubah nilai metrik secara cukup besar. Interpretasikan hasil dengan hati-hati."
    )


# ---------------------------------------------------------------------
# PREDIKSI PENDAFTAR
# ---------------------------------------------------------------------
elif halaman == "Prediksi Pendaftar":
    header_halaman(
        "Dukungan keputusan",
        "Prediksi Pendaftar Baru",
        "Masukkan atribut pendaftar untuk memperoleh saran status dari model klasifikasi.",
    )

    model = baca_model()

    kiri, kanan = st.columns([1.25, 0.75], gap="large")
    with kiri:
        panel_judul("Formulir calon anggota", "Lengkapi informasi berikut. Kolom nama bersifat opsional.")
        with st.form("form_pendaftar", clear_on_submit=False):
            nama = st.text_input("Nama pendaftar (opsional)", placeholder="Masukkan nama calon anggota")
            divisi = st.selectbox("Divisi pilihan", sorted(df["divisi"].unique()))
            st.markdown("**Nilai dan pengalaman**")
            a, b = st.columns(2)
            ipk = a.number_input("IPK", min_value=0.0, max_value=4.0, value=3.30, step=0.01)
            tes_tulis = b.number_input("Nilai tes tertulis", min_value=0, max_value=100, value=65)
            wawancara = a.number_input("Nilai wawancara", min_value=0, max_value=100, value=70)
            pengalaman = b.number_input("Pengalaman organisasi", min_value=0, max_value=10, value=1)
            berkas = a.selectbox("Berkas yang diunggah (dari 3)", [0, 1, 2, 3], index=3)
            kirim = st.form_submit_button("Jalankan prediksi", type="primary", use_container_width=True)

    with kanan:
        panel_judul("Atribut yang digunakan", "Model mempelajari pola dari lima atribut berikut.")
        for kode in FITUR:
            st.markdown(
                f"""
                <div style="padding:9px 0;border-bottom:1px solid #EEF1F5">
                    <span style="color:#A77C25;font-size:10px;font-weight:800">{html.escape(kode.upper())}</span><br>
                    <span style="color:#243B5A;font-size:13px;font-weight:650">{html.escape(NAMA_FITUR.get(kode, kode))}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.info("Hasil prediksi adalah rekomendasi awal. Pengurus tetap melakukan pemeriksaan dan menentukan keputusan akhir.")

    if kirim:
        data_baru = {
            "ipk": ipk,
            "tes_tulis": tes_tulis,
            "wawancara": wawancara,
            "pengalaman_org": pengalaman,
            "berkas_lengkap": berkas,
        }
        x = pd.DataFrame([data_baru])[FITUR]
        prediksi = model.predict(x)[0]
        peluang = dict(zip(model.classes_, model.predict_proba(x)[0]))
        st.session_state["hasil"] = {
            "nama": nama.strip() or "Tanpa nama",
            "divisi": divisi,
            "data": data_baru,
            "prediksi": prediksi,
            "peluang": {k: float(v) for k, v in peluang.items()},
        }

    if "hasil" in st.session_state:
        h = st.session_state["hasil"]
        peluang_diterima = h["peluang"].get("Diterima", 0.0)
        if h["prediksi"] == "Diterima":
            st.markdown(
                f"""
                <div class="result-card result-accepted">
                    <div class="result-label" style="color:#27866A">Saran hasil klasifikasi</div>
                    <div class="result-value" style="color:#216B54">✓ DITERIMA</div>
                    <div class="result-note">Peluang kelas Diterima menurut model: <b>{peluang_diterima:.0%}</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result-card result-rejected">
                    <div class="result-label" style="color:#B94A55">Saran hasil klasifikasi</div>
                    <div class="result-value" style="color:#A63D48">× DITOLAK</div>
                    <div class="result-note">Peluang kelas Diterima menurut model: <b>{peluang_diterima:.0%}</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.caption(
            "Peluang berasal dari model yang tersimpan. Pada KNN dengan nilai k kecil, "
            "probabilitas dapat berubah dalam lompatan tertentu dan tidak boleh dianggap "
            "sebagai ukuran kepastian yang presisi."
        )

        panel_judul("Kasus lama yang paling mirip", "Tahap Retrieve pada Case-Based Reasoning (CBR).")
        st.caption(
            "Sistem mencari pendaftar terdahulu dengan profil paling dekat berdasarkan "
            "jarak Euclidean pada data yang telah distandarkan."
        )
        mirip = kasus_mirip(df, h["data"])
        tampil = mirip[["id_pendaftar", "divisi"] + FITUR + ["status", "kemiripan"]].copy()
        tampil["kemiripan"] = (tampil["kemiripan"] * 100).round(1).astype(str) + "%"
        st.dataframe(tampil, use_container_width=True, hide_index=True)

        panel_judul("Keputusan akhir pengurus", "Pengurus dapat menerima atau mengoreksi saran sistem.")
        putusan = st.radio(
            f"Keputusan untuk {h['nama']}",
            ["Diterima", "Ditolak"],
            index=0 if h["prediksi"] == "Diterima" else 1,
            horizontal=True,
        )
        if st.button("Simpan keputusan sebagai kasus baru", type="primary"):
            id_baru = f"P{len(df) + 1:03d}"
            baris_baru = {
                "id_pendaftar": id_baru,
                **h["data"],
                "divisi": h["divisi"],
                "status": putusan,
            }
            data_baru_df = pd.concat([df, pd.DataFrame([baris_baru])], ignore_index=True)
            data_baru_df.to_csv(FILE_DATA, index=False)
            baca_data.clear()
            st.session_state.pop("hasil", None)
            st.session_state["pesan_simpan"] = f"Kasus {id_baru} berhasil disimpan ke dataset."
            st.rerun()

    panel_judul("Pembaruan model", "Latih ulang model setelah basis data kasus diperbarui.")
    if st.button("Latih ulang model sekarang"):
        with st.spinner("Model sedang dilatih ulang..."):
            model_baru, nama_model, _, _ = lm.latih(baca_data())
            lm.simpan_model(model_baru, FILE_MODEL)
            baca_model.clear()
        st.success(f"Model berhasil dilatih ulang menggunakan {nama_model}.")


# ---------------------------------------------------------------------
# KLASTERISASI PENDAFTAR
# ---------------------------------------------------------------------
elif halaman == "Klasterisasi Pendaftar":
    header_halaman(
        "Eksplorasi tanpa label",
        "Klasterisasi Pendaftar",
        "Kelompokkan pendaftar berdasarkan kemiripan atribut tanpa menggunakan status sebagai pembentuk klaster.",
    )

    st.info(
        "Klasterisasi menggunakan K-Means. Status Diterima/Ditolak tidak digunakan "
        "untuk membentuk klaster; status hanya ditampilkan sebagai informasi pembanding."
    )

    skala = StandardScaler().fit_transform(df[FITUR])

    daftar_k = list(range(2, 8))
    sse, sil = [], []
    for nilai_k in daftar_k:
        km_uji = KMeans(n_clusters=nilai_k, n_init=10, random_state=42).fit(skala)
        sse.append(km_uji.inertia_)
        sil.append(silhouette_score(skala, km_uji.labels_))

    kiri, kanan = st.columns(2, gap="large")
    with kiri:
        panel_judul("Metode elbow", "Perhatikan perubahan nilai SSE ketika jumlah klaster bertambah.")
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        ax.plot(daftar_k, sse, marker="o", color="#D5A94D", linewidth=2.5,
                markerfacecolor="#142B4A", markeredgecolor="white", markersize=7)
        ax.set_xlabel("Jumlah klaster (k)", color="#64748B")
        ax.set_ylabel("SSE", color="#64748B")
        rapikan_sumbu(ax)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with kanan:
        panel_judul("Silhouette coefficient", "Nilai yang lebih tinggi menunjukkan pemisahan klaster yang lebih baik.")
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        ax.plot(daftar_k, sil, marker="o", color="#27866A", linewidth=2.5,
                markerfacecolor="#142B4A", markeredgecolor="white", markersize=7)
        ax.set_xlabel("Jumlah klaster (k)", color="#64748B")
        ax.set_ylabel("Rata-rata silhouette", color="#64748B")
        rapikan_sumbu(ax)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    k_saran = daftar_k[int(np.argmax(sil))]
    k = st.slider("Pilih jumlah klaster", 2, 7, int(k_saran))
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(skala)
    hasil = df.copy()
    hasil["klaster"] = km.labels_ + 1
    skor_sil = silhouette_score(skala, km.labels_)

    st.metric("Silhouette coefficient untuk pilihan saat ini", f"{skor_sil:.3f}")

    panel_judul("Profil tiap klaster", "Rata-rata atribut pendaftar pada masing-masing kelompok.")
    profil = hasil.groupby("klaster")[FITUR].mean().round(2)
    profil["jumlah"] = hasil.groupby("klaster").size()
    profil["% diterima"] = (
        hasil.groupby("klaster")["status"]
        .apply(lambda s: (s == "Diterima").mean()) * 100
    ).round(0)
    st.dataframe(profil, use_container_width=True)
    st.caption("Kolom '% diterima' hanya untuk membandingkan profil klaster, bukan untuk membentuk klaster.")

    panel_judul("Peta sebaran klaster", "Visualisasi dua atribut: IPK dan nilai wawancara.")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sc = ax.scatter(
        hasil["ipk"], hasil["wawancara"],
        c=hasil["klaster"], cmap="viridis", s=48,
        alpha=0.82, edgecolors="white", linewidths=0.5,
    )
    ax.set_xlabel("IPK", color="#64748B")
    ax.set_ylabel("Nilai wawancara", color="#64748B")
    ax.legend(*sc.legend_elements(), title="Klaster", frameon=False)
    rapikan_sumbu(ax)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ---------------------------------------------------------------------
# FOOTER
# ---------------------------------------------------------------------
st.markdown(
    """
    <div style="text-align:center;padding:22px 0 0 0;color:#94A0B0;font-size:10px">
        NEXUS · FPCI UNEJ SELECTION SYSTEM &nbsp;|&nbsp; Kelompok 3
    </div>
    """,
    unsafe_allow_html=True,
)
