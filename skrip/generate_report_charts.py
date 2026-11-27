"""
generate_report_charts.py
Menghasilkan grafik EDA tambahan, analisis multikolinearitas & skewness,
serta benchmarking algoritma clustering (100% berbasis data aktual)
untuk mendukung laporan akhir FinPD_2401020104.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, BisectingKMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data proses")
VIS_DIR = os.path.join(ROOT, "visualisasi")
os.makedirs(VIS_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

PALETTE = ["#1D4ED8", "#0F766E", "#D97706", "#DC2626", "#7C3AED", "#0284C7"]

# Muat data aktual
df = pd.read_csv(os.path.join(DATA_DIR, "dataset_enriched.csv"))
df["tgl_pinjam_dt"] = pd.to_datetime(df["tgl_pinjam"])
df["ym"] = df["tgl_pinjam_dt"].dt.to_period("M").astype(str)

df_prodi = pd.read_csv(os.path.join(DATA_DIR, "hasil_clustering_prodi.csv"))
df_fak = pd.read_csv(os.path.join(DATA_DIR, "agregasi_per_fakultas.csv"))
df_rules_prodi = pd.read_csv(os.path.join(DATA_DIR, "association_rules_per_prodi.csv"))


def shorten(text, maxlen=38):
    s = str(text).strip()
    return s if len(s) <= maxlen else s[: maxlen - 3] + "..."


# =====================================================================
# 1. Master EDA Dashboard (6-panel ringkas seperti laporan referensi)
# =====================================================================
def plot_master_eda():
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.2), dpi=300)
    fig.suptitle(
        "Dashboard Ringkasan Exploratory Data Analysis (EDA)\n"
        "Peminjaman Buku UPA Perpustakaan UMRAH (N = 19.338 Transaksi, Jan 2024 – Nov 2026)",
        fontsize=14, fontweight="bold", color="#0F172A", y=0.98
    )

    # Panel 1: Top 8 Prodi
    ax = axes[0, 0]
    top_p = df["jurusan"].value_counts().head(8)[::-1]
    bars = ax.barh(top_p.index, top_p.values, color="#1D4ED8", height=0.68)
    ax.set_title("A. Top 8 Program Studi Teraktif", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("Jumlah Transaksi", fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x")
    for b in bars:
        w = b.get_width()
        ax.text(w + 80, b.get_y() + b.get_height() / 2, f"{int(w):,}".replace(",", "."),
                va="center", fontsize=7.5, fontweight="bold", color="#1E293B")
    ax.set_xlim(0, top_p.max() * 1.2)

    # Panel 2: Distribusi Fakultas
    ax = axes[0, 1]
    fak_s = df_fak.sort_values("total_transaksi", ascending=False)
    bars = ax.bar(fak_s["fakultas"], fak_s["total_transaksi"], color=PALETTE[:len(fak_s)], width=0.62)
    ax.set_title("B. Distribusi Transaksi per Fakultas", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylabel("Jumlah Transaksi", fontsize=9)
    ax.tick_params(axis="x", labelsize=8, rotation=20)
    ax.grid(axis="y")
    total_tx = fak_s["total_transaksi"].sum()
    for b in bars:
        h = b.get_height()
        pct = h / total_tx * 100
        ax.text(b.get_x() + b.get_width() / 2, h + 180,
                f"{int(h):,}\n({pct:.1f}%)".replace(",", "."),
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1E293B")
    ax.set_ylim(0, fak_s["total_transaksi"].max() * 1.22)

    # Panel 3: Tren Bulanan
    ax = axes[0, 2]
    monthly = df.groupby("ym").size()
    x = np.arange(len(monthly))
    ax.plot(x, monthly.values, color="#0F766E", linewidth=2.0, marker="o", markersize=3.5)
    ax.fill_between(x, monthly.values, color="#0F766E", alpha=0.14)
    ax.set_title("C. Tren Sirkulasi Bulanan (2024–2026)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylabel("Transaksi / Bulan", fontsize=9)
    step = max(1, len(monthly) // 7)
    ax.set_xticks(x[::step])
    ax.set_xticklabels(monthly.index[::step], rotation=35, ha="right", fontsize=7.5)
    ax.grid(True)

    # Panel 4: Distribusi Durasi Pinjam (Bersih)
    ax = axes[1, 0]
    dur_counts = df["durasi_hari"].value_counts().sort_index()
    dur_cat = pd.Series({
        "0–6 Hari": int(df[df["durasi_hari"] < 7].shape[0]),
        "7 Hari (Standar)": int(df[df["durasi_hari"] == 7].shape[0]),
        "8–14 Hari": int(df[(df["durasi_hari"] > 7) & (df["durasi_hari"] <= 14)].shape[0]),
        "15–30 Hari": int(df[df["durasi_hari"] > 14].shape[0]),
    })
    bars = ax.bar(dur_cat.index, dur_cat.values, color=["#0284C7", "#1D4ED8", "#D97706", "#DC2626"], width=0.58)
    ax.set_title("D. Kategori Durasi Peminjaman (Winsorized)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylabel("Jumlah Transaksi", fontsize=9)
    ax.tick_params(axis="x", labelsize=8, rotation=15)
    ax.grid(axis="y")
    for b in bars:
        h = b.get_height()
        pct = h / len(df) * 100
        ax.text(b.get_x() + b.get_width() / 2, h + 300,
                f"{int(h):,}\n({pct:.1f}%)".replace(",", "."),
                ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax.set_ylim(0, dur_cat.max() * 1.22)

    # Panel 5: Top 6 Buku Terpopuler
    ax = axes[1, 1]
    top_b = df["judul_norm"].value_counts().head(6)[::-1]
    labels_b = [shorten(t, 28) for t in top_b.index]
    bars = ax.barh(labels_b, top_b.values, color="#D97706", height=0.65)
    ax.set_title("E. Top 6 Judul Buku Terpopuler", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("Frekuensi Peminjaman", fontsize=9)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.grid(axis="x")
    for b in bars:
        w = b.get_width()
        ax.text(w + 5, b.get_y() + b.get_height() / 2, f"{int(w)}",
                va="center", fontsize=7.8, fontweight="bold")
    ax.set_xlim(0, top_b.max() * 1.18)

    # Panel 6: Proporsi Sesi 1 Judul vs Multi-Judul
    ax = axes[1, 2]
    sess = df.groupby(["nim", "tgl_pinjam"])["judul_norm"].nunique()
    s_single = int((sess == 1).sum())
    s_multi = int((sess >= 2).sum())
    wedges, texts, autotexts = ax.pie(
        [s_single, s_multi],
        labels=[f"1 Judul\n({s_single:,} sesi)".replace(",", "."),
                f"Multi-Judul (≥2)\n({s_multi:,} sesi)".replace(",", ".")],
        autopct="%1.2f%%",
        colors=["#94A3B8", "#0F766E"],
        startangle=120,
        explode=(0, 0.05),
        textprops={"fontsize": 8.5, "fontweight": "bold"},
    )
    for at in autotexts:
        at.set_color("white")
    ax.set_title("F. Komposisi Sesi Transaksi Unik (N = 12.304)", fontsize=10.5, fontweight="bold", pad=8)

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    out = os.path.join(VIS_DIR, "09_master_eda_dashboard.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


# =====================================================================
# 2. Tren Bulanan Sirkulasi Peminjaman 2024–2026 (Detail)
# =====================================================================
def plot_tren_bulanan():
    monthly = df.groupby("ym").agg(
        transaksi=("judul_norm", "count"),
        peminjam=("nim", "nunique"),
    )
    fig, ax1 = plt.subplots(figsize=(12, 4.8), dpi=300)
    x = np.arange(len(monthly))
    bars = ax1.bar(x, monthly["transaksi"], color="#2563EB", alpha=0.82, width=0.68, label="Total Transaksi")
    ax1.set_ylabel("Jumlah Transaksi Peminjaman", fontsize=10, fontweight="bold", color="#1E3A8A")
    ax1.set_title("Tren Bulanan Volume Peminjaman dan Peminjam Unik (Januari 2024 – November 2026)",
                  fontsize=12, fontweight="bold", pad=12, color="#0F172A")
    ax1.set_xticks(x)
    ax1.set_xticklabels(monthly.index, rotation=45, ha="right", fontsize=8)
    ax1.grid(axis="y")

    # Anotasi puncak
    peak_idx = int(np.argmax(monthly["transaksi"].values))
    peak_val = int(monthly["transaksi"].iloc[peak_idx])
    peak_ym = monthly.index[peak_idx]
    ax1.annotate(
        f"Puncak: {peak_ym}\n({peak_val:,} transaksi)".replace(",", "."),
        xy=(peak_idx, peak_val),
        xytext=(max(0, peak_idx - 5), peak_val * 1.07),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.4),
        fontsize=8.5, fontweight="bold", color="#DC2626",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#DC2626", lw=0.8)
    )
    ax1.set_ylim(0, peak_val * 1.22)

    ax2 = ax1.twinx()
    ax2.plot(x, monthly["peminjam"], color="#DC2626", linewidth=2.0, marker="o", markersize=4, label="Peminjam Unik")
    ax2.set_ylabel("Jumlah Peminjam Unik / Bulan", fontsize=10, fontweight="bold", color="#991B1B")
    ax2.set_ylim(0, monthly["peminjam"].max() * 1.35)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True, fontsize=9)

    plt.tight_layout()
    out = os.path.join(VIS_DIR, "10_tren_bulanan_sirkulasi.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


# =====================================================================
# 3. Top 15 Program Studi & Top 15 Buku Terpopuler
# =====================================================================
def plot_top15_prodi_dan_buku():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), dpi=300)

    # Kiri: Top 15 Prodi
    top_p = df["jurusan"].value_counts().head(15)[::-1]
    colors_p = ["#1D4ED8" if v >= 1000 else ("#0F766E" if v >= 100 else "#64748B") for v in top_p.values]
    b1 = ax1.barh(top_p.index, top_p.values, color=colors_p, height=0.72)
    ax1.set_title("A. Top 15 Program Studi Berdasarkan Volume Transaksi", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlabel("Jumlah Transaksi", fontsize=9.5)
    ax1.tick_params(axis="y", labelsize=8.5)
    ax1.grid(axis="x")
    for b in b1:
        w = b.get_width()
        pct = w / len(df) * 100
        ax1.text(w + 70, b.get_y() + b.get_height() / 2,
                 f"{int(w):,} ({pct:.1f}%)".replace(",", "."),
                 va="center", fontsize=7.6, fontweight="bold", color="#1E293B")
    ax1.set_xlim(0, top_p.max() * 1.28)

    # Kanan: Top 15 Buku
    top_b = df["judul_norm"].value_counts().head(15)[::-1]
    labels_b = [shorten(t, 42) for t in top_b.index]
    b2 = ax2.barh(labels_b, top_b.values, color="#D97706", height=0.72)
    ax2.set_title("B. Top 15 Judul Buku Kanonik Terbanyak Dipinjam", fontsize=11, fontweight="bold", pad=10)
    ax2.set_xlabel("Frekuensi Peminjaman", fontsize=9.5)
    ax2.tick_params(axis="y", labelsize=8)
    ax2.grid(axis="x")
    for b in b2:
        w = b.get_width()
        ax2.text(w + 4, b.get_y() + b.get_height() / 2, f"{int(w)}",
                 va="center", fontsize=7.8, fontweight="bold", color="#1E293B")
    ax2.set_xlim(0, top_b.max() * 1.15)

    plt.tight_layout()
    out = os.path.join(VIS_DIR, "11_top15_prodi_dan_buku.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


# =====================================================================
# 4. Matriks Korelasi Multikolinearitas & Dampak Transformasi log1p
# =====================================================================
def plot_korelasi_dan_skewness():
    raw_cols = [
        "total_transaksi", "jumlah_peminjam", "jumlah_judul_unik",
        "rata_durasi_hari", "rata_buku_per_peminjam", "keberagaman_koleksi"
    ]
    raw_labels = ["Total Tx", "Peminjam", "Judul Unik", "Durasi", "Buku/Mhs", "Keberagaman"]
    sel_cols = ["log_transaksi", "rata_buku_per_peminjam", "keberagaman_koleksi", "rata_durasi_hari"]
    sel_labels = ["log1p(Tx)", "Buku/Mhs", "Keberagaman", "Durasi"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=300)

    # Panel 1: Korelasi 6 Fitur Mentah
    corr_raw = df_prodi[raw_cols].corr()
    sns.heatmap(
        corr_raw, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
        xticklabels=raw_labels, yticklabels=raw_labels, ax=axes[0],
        cbar=False, annot_kws={"size": 8, "weight": "bold"}
    )
    axes[0].set_title("A. Korelasi 6 Fitur Mentah\n(Multikolinearitas r > 0,95)", fontsize=10, fontweight="bold", pad=8)
    axes[0].tick_params(labelsize=8)

    # Panel 2: Korelasi 4 Fitur Terpilih
    corr_sel = df_prodi[sel_cols].corr()
    sns.heatmap(
        corr_sel, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
        xticklabels=sel_labels, yticklabels=sel_labels, ax=axes[1],
        cbar=True, annot_kws={"size": 8.5, "weight": "bold"}
    )
    axes[1].set_title("B. Korelasi 4 Fitur Terpilih\n(Non-Kolinear untuk K-Means)", fontsize=10, fontweight="bold", pad=8)
    axes[1].tick_params(labelsize=8.5)

    # Panel 3: Distribusi Skewness Sebelum vs Sesudah log1p
    skew_raw = df_prodi["total_transaksi"].skew()
    skew_log = df_prodi["log_transaksi"].skew()
    ax = axes[2]
    ax2_twin = ax.twinx()
    sns.histplot(df_prodi["total_transaksi"], bins=10, color="#DC2626", alpha=0.45, ax=ax, label=f"Mentah (Skew={skew_raw:.2f})")
    sns.kdeplot(df_prodi["log_transaksi"], color="#0F766E", linewidth=2.2, ax=ax2_twin, label=f"log1p (Skew={skew_log:.2f})")
    ax.set_title("C. Reduksi Skewness Volume Transaksi\n(Mentah vs Transformasi log1p)", fontsize=10, fontweight="bold", pad=8)
    ax.set_xlabel("Skala Nilai (Merah: Mentah | Hijau: log1p)", fontsize=8.5)
    ax.set_ylabel("Frekuensi Prodi (Mentah)", fontsize=8.5, color="#B91C1C")
    ax2_twin.set_ylabel("Kepadatan (log1p)", fontsize=8.5, color="#0F766E")

    # Ringkas info skewness dalam kotak teks
    ax.text(
        0.97, 0.88,
        f"Skewness Mentah : {skew_raw:.2f}\nSkewness log1p  : {skew_log:.2f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.5, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#475569", lw=0.9)
    )

    plt.tight_layout()
    out = os.path.join(VIS_DIR, "12_korelasi_dan_skewness_fitur.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


# =====================================================================
# 5. Benchmarking Clustering (K=4 pada 28 Prodi)
# =====================================================================
def plot_benchmarking_clustering():
    raw_cols = [
        "total_transaksi", "jumlah_peminjam", "jumlah_judul_unik",
        "rata_durasi_hari", "rata_buku_per_peminjam", "keberagaman_koleksi"
    ]
    sel_cols = ["log_transaksi", "rata_buku_per_peminjam", "keberagaman_koleksi", "rata_durasi_hari"]

    X_raw = StandardScaler().fit_transform(df_prodi[raw_cols])
    X_sel = StandardScaler().fit_transform(df_prodi[sel_cols])

    models = [
        ("K-Means (4 Fitur log1p)\n[Model Final]", X_sel,
         KMeans(n_clusters=4, init="k-means++", n_init=30, random_state=42).fit_predict(X_sel)),
        ("K-Means (6 Fitur Mentah)\n[Baseline]", X_raw,
         KMeans(n_clusters=4, init="k-means++", n_init=30, random_state=42).fit_predict(X_raw)),
        ("Agglomerative (Ward)\n[4 Fitur log1p]", X_sel,
         AgglomerativeClustering(n_clusters=4, linkage="ward").fit_predict(X_sel)),
        ("Bisecting K-Means\n[4 Fitur log1p]", X_sel,
         BisectingKMeans(n_clusters=4, random_state=42, n_init=20).fit_predict(X_sel)),
        ("Gaussian Mixture (GMM)\n[4 Fitur log1p]", X_sel,
         GaussianMixture(n_components=4, random_state=42, n_init=20).fit_predict(X_sel)),
    ]

    rows = []
    for name, X_used, labels in models:
        sil = silhouette_score(X_used, labels)
        dbi = davies_bouldin_score(X_used, labels)
        chi = calinski_harabasz_score(X_used, labels)
        sizes = sorted(pd.Series(labels).value_counts().tolist(), reverse=True)
        rows.append({
            "model": name.replace("\n", " "),
            "short_name": name,
            "silhouette": round(float(sil), 4),
            "davies_bouldin": round(float(dbi), 4),
            "calinski_harabasz": round(float(chi), 2),
            "min_cluster_size": int(min(sizes)),
            "distribusi_klaster": str(sizes),
        })

    df_bm = pd.DataFrame(rows)
    df_bm[["model", "silhouette", "davies_bouldin", "calinski_harabasz", "min_cluster_size", "distribusi_klaster"]].to_csv(
        os.path.join(DATA_DIR, "benchmark_clustering_prodi.csv"), index=False
    )
    print("\n=== BENCHMARK CLUSTERING PRODI (K=4) ===")
    print(df_bm[["model", "silhouette", "davies_bouldin", "calinski_harabasz", "distribusi_klaster"]].to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=300)
    fig.suptitle("Benchmarking Komparatif Algoritma Clustering pada K = 4 (28 Program Studi)",
                 fontsize=12.5, fontweight="bold", y=1.01, color="#0F172A")

    bar_colors = ["#1D4ED8", "#94A3B8", "#0F766E", "#D97706", "#7C3AED"]
    x = np.arange(len(df_bm))

    # Silhouette (lebih tinggi lebih baik)
    b1 = axes[0].bar(x, df_bm["silhouette"], color=bar_colors, width=0.6)
    axes[0].set_title("Silhouette Score\n(Semakin Tinggi Semakin Baik)", fontsize=10, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df_bm["short_name"], fontsize=7.5, rotation=18, ha="right")
    axes[0].grid(axis="y")
    axes[0].set_ylim(0, df_bm["silhouette"].max() * 1.25)
    for b in b1:
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.4f}",
                     ha="center", va="bottom", fontsize=8, fontweight="bold")

    # DBI (lebih rendah lebih baik)
    b2 = axes[1].bar(x, df_bm["davies_bouldin"], color=bar_colors, width=0.6)
    axes[1].set_title("Davies-Bouldin Index (DBI)\n(Semakin Rendah Semakin Baik)", fontsize=10, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df_bm["short_name"], fontsize=7.5, rotation=18, ha="right")
    axes[1].grid(axis="y")
    axes[1].set_ylim(0, df_bm["davies_bouldin"].max() * 1.25)
    for b in b2:
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + 0.02, f"{h:.4f}",
                     ha="center", va="bottom", fontsize=8, fontweight="bold")

    # CHI (lebih tinggi lebih baik)
    b3 = axes[2].bar(x, df_bm["calinski_harabasz"], color=bar_colors, width=0.6)
    axes[2].set_title("Calinski-Harabasz Index (CHI)\n(Semakin Tinggi Semakin Baik)", fontsize=10, fontweight="bold")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(df_bm["short_name"], fontsize=7.5, rotation=18, ha="right")
    axes[2].grid(axis="y")
    axes[2].set_ylim(0, df_bm["calinski_harabasz"].max() * 1.25)
    for b in b3:
        h = b.get_height()
        axes[2].text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=8, fontweight="bold")

    plt.tight_layout()
    out = os.path.join(VIS_DIR, "13_benchmarking_clustering.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


# =====================================================================
# 6. Distribusi Aturan Asosiasi Spesifik per Program Studi (13 Prodi)
# =====================================================================
def plot_rules_per_prodi():
    grp = df_rules_prodi.groupby("jurusan").agg(
        jumlah_aturan=("lift", "count"),
        max_lift=("lift", "max"),
        avg_conf=("confidence", "mean"),
    ).sort_values("jumlah_aturan", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=300)
    fig.suptitle("Distribusi Aturan Asosiasi Spesifik per Program Studi (Total = 299 Aturan pada 13 Prodi)",
                 fontsize=12, fontweight="bold", y=1.01, color="#0F172A")

    b1 = ax1.barh(grp.index, grp["jumlah_aturan"], color="#1D4ED8", height=0.68)
    ax1.set_title("A. Jumlah Aturan Valid (N ≥ 20 Sesi, n ≥ 3)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Jumlah Aturan Asosiasi", fontsize=9.5)
    ax1.grid(axis="x")
    for b in b1:
        w = b.get_width()
        ax1.text(w + 1.5, b.get_y() + b.get_height() / 2, f"{int(w)}",
                 va="center", fontsize=8.2, fontweight="bold")
    ax1.set_xlim(0, grp["jumlah_aturan"].max() * 1.18)

    b2 = ax2.barh(grp.index, grp["max_lift"], color="#0F766E", height=0.68)
    ax2.set_title("B. Nilai Lift Maksimum per Program Studi", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Lift Maksimum", fontsize=9.5)
    ax2.grid(axis="x")
    for b in b2:
        w = b.get_width()
        ax2.text(w + 2.5, b.get_y() + b.get_height() / 2, f"{w:.1f}x",
                 va="center", fontsize=8.2, fontweight="bold")
    ax2.set_xlim(0, grp["max_lift"].max() * 1.18)

    plt.tight_layout()
    out = os.path.join(VIS_DIR, "14_distribusi_rules_per_prodi.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


# =====================================================================
# 7. Diagram Arsitektur End-to-End LibMine UMRAH (untuk BAB VI)
# =====================================================================
def plot_arsitektur_sistem():
    fig, ax = plt.subplots(figsize=(13.5, 5.2), dpi=300)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title("Arsitektur Sistem Analitik & Rekomendasi Perpustakaan LibMine UMRAH",
                 fontsize=13, fontweight="bold", color="#0F172A", pad=10)

    boxes = [
        (0.3, 3.2, 2.3, 1.9, "#EFF6FF", "#1D4ED8", "1. Data Layer\n(Excel & CSV)",
         "• 22.016 baris mentah\n• Referensi 28 Prodi\n• PII Guard (NM/NIM)\n• 19.338 baris bersih"),
        (3.1, 3.2, 2.5, 1.9, "#ECFDF5", "#0F766E", "2. Preprocessing &\nFeature Engine",
         "• 0_data_cleaning.py\n• 1_feature_engineering.py\n• Normalisasi 3.123 judul\n• Winsorize & log1p"),
        (6.1, 3.2, 2.6, 1.9, "#FFFBEB", "#D97706", "3. Modeling Engine\n(Dual-Level & Apriori)",
         "• 2_kmeans_clustering.py\n  (28 Prodi & 2.830 Mhs)\n• 3_apriori_asosiasi.py\n  (39 Global, 299 Prodi)"),
        (9.2, 3.2, 2.2, 1.9, "#F5F3FF", "#7C3AED", "4. Analytical Store\n(data proses/)",
         "• hasil_clustering_*.csv\n• profil_klaster_*.csv\n• association_rules_*.csv\n• dataset_enriched.csv"),
        (11.8, 3.2, 1.95, 1.9, "#FEF2F2", "#DC2626", "5. Presentation\n(Streamlit UI)",
         "• app.py → 4_dashboard\n• 4 Tab Interaktif\n• Plotly Network & PCA\n• Rekomendasi Buku"),
    ]

    for x, y, w, h, fc, ec, title, body in boxes:
        rect = plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=2.0)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.38, title, ha="center", va="top",
                fontsize=8.6, fontweight="bold", color=ec)
        ax.text(x + 0.12, y + h - 0.92, body, ha="left", va="top",
                fontsize=7.4, color="#1E293B", linespacing=1.32)

    arrows = [(2.6, 4.15, 3.1, 4.15), (5.6, 4.15, 6.1, 4.15),
              (8.7, 4.15, 9.2, 4.15), (11.4, 4.15, 11.8, 4.15)]
    for x1, y1, x2, y2 in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.8))

    # Bottom 4 actual Streamlit dashboard tabs
    sub_boxes = [
        (0.3, 0.65, 3.15, 1.65, "#F8FAFC", "#475569", "Tab 1: Ringkasan & EDA",
         "5 KPI utama, Top 15 Prodi,\npie 6 Fakultas, tren bulanan,\n& tabel agregasi prodi."),
        (3.7, 0.65, 3.25, 1.65, "#F8FAFC", "#475569", "Tab 2: Clustering Dual-Level",
         "Evaluasi multi-metrik, PCA 2D,\nprofil 4 klaster 28 Prodi &\n4 segmen 2.830 Mahasiswa."),
        (7.2, 0.65, 3.25, 1.65, "#F8FAFC", "#475569", "Tab 3: Aturan Asosiasi",
         "Network Graph Plotly, Top Rules\nper topik, slider Sup/Conf/Lift,\n& filter rules per Prodi."),
        (10.7, 0.65, 3.05, 1.65, "#F8FAFC", "#475569", "Tab 4: Rekomendasi Buku",
         "Pilih Prodi & buku pinjaman,\nrekomendasi pelengkap (n≥3),\n& Top 20 Buku Terpopuler."),
    ]
    for x, y, w, h, fc, ec, title, body in sub_boxes:
        rect = plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=1.4, linestyle="--")
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="top",
                fontsize=8.3, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h - 0.78, body, ha="center", va="top",
                fontsize=7.6, color="#334155", linespacing=1.35)

    # Vertical arrow from Streamlit down to modules
    ax.annotate("", xy=(12.75, 2.3), xytext=(12.75, 3.2),
                arrowprops=dict(arrowstyle="-|>", color="#DC2626", lw=1.6))

    plt.tight_layout()
    out = os.path.join(VIS_DIR, "15_arsitektur_sistem_libmine.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


if __name__ == "__main__":
    plot_master_eda()
    plot_tren_bulanan()
    plot_top15_prodi_dan_buku()
    plot_korelasi_dan_skewness()
    plot_benchmarking_clustering()
    plot_rules_per_prodi()
    plot_arsitektur_sistem()
    print("ALL SUPPLEMENTARY CHARTS GENERATED SUCCESSFULLY.")
