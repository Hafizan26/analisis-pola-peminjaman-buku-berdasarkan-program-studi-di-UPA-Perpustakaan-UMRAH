#!/usr/bin/env python3
"""
================================================================================
Skrip 2: Pemodelan K-Means Clustering Dual-Level (Program Studi & Mahasiswa)
================================================================================
Proyek  : Analisis Pola Peminjaman Buku Berdasarkan Program Studi
Lokasi  : UPA Perpustakaan Universitas Maritim Raja Ali Haji (UMRAH)
================================================================================

Fungsi utama skrip ini:
1. Level 1 — Segmentasi Program Studi (28 Prodi):
   - Diagnosis multikolinearitas & skewness fitur mentah (eliminasi redundansi
     volume r > 0.95 melalui transformasi log1p & pemilihan 4 fitur ortogonal).
   - Evaluasi multi-metrik K=2..10: Elbow (WCSS), Silhouette Score,
     Davies-Bouldin Index (DBI), Calinski-Harabasz Index (CHI), & Skor Komposit.
   - Pemilihan K optimal secara otomatis (tanpa hardcode) & reduksi PCA 2D.
2. Level 2 — Segmentasi Perilaku Mahasiswa (2.830 Pemustaka):
   - Memanfaatkan data granular 'agregasi_per_mahasiswa.csv' untuk validitas
     statistik ukuran sampel besar (N = 2.830) dengan 4 fitur perilaku non-kolinear.
   - Evaluasi multi-metrik K=2..6 & pelabelan persona pemustaka secara dinamis.
3. Menghasilkan visualisasi beresolusi tinggi (300 DPI) di 'visualisasi/'
   dan menyimpan seluruh tabel evaluasi serta profil klaster di 'data proses/'.

Prasyarat:
  Jalankan skrip/0_data_cleaning.py dan skrip/1_feature_engineering.py dulu.

Jalankan:
  python skrip/2_kmeans_clustering.py
"""

import os
import sys
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)
from sklearn.decomposition import PCA

warnings.filterwarnings('ignore')

# ==============================================================================
# 1. KONFIGURASI
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PROSES = os.path.join(BASE_DIR, 'data proses')
VIZ_DIR = os.path.join(BASE_DIR, 'visualisasi')
os.makedirs(VIZ_DIR, exist_ok=True)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'font.size': 10.5,
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

COLORS = ['#0EA5E9', '#10B981', '#F97316', '#EF4444', '#8B5CF6',
          '#F59E0B', '#EC4899', '#06B6D4', '#84CC16', '#6366F1']

# Fitur perilaku non-kolinear untuk clustering Program Studi
FITUR_MODEL_PRODI = [
    'log_transaksi',           # Skala volume tertransformasi log1p (mengatasi skewness & kolinearitas)
    'rata_buku_per_peminjam',  # Intensitas peminjaman per mahasiswa aktif
    'keberagaman_koleksi',     # Rasio variasi judul unik terhadap total transaksi
    'rata_durasi_hari',        # Kepatuhan / pola durasi peminjaman
]

# Fitur deskriptif lengkap (nilai riil) untuk pelaporan profil prodi
FITUR_PROFIL_PRODI = [
    'total_transaksi',
    'jumlah_peminjam',
    'jumlah_judul_unik',
    'rata_durasi_hari',
    'rata_buku_per_peminjam',
    'keberagaman_koleksi',
]

# Fitur perilaku non-kolinear untuk clustering Mahasiswa (N = 2.830)
FITUR_MODEL_MHS = [
    'log_peminjaman',      # Intensitas volume peminjaman mahasiswa (log1p)
    'buku_per_kunjungan',  # Rata-rata jumlah buku per kunjungan (pola paket tugas)
    'rasio_judul_unik',    # Rasio eksplorasi judul baru vs pinjam ulang
    'rata_durasi',         # Rata-rata durasi pinjam (hari)
]


# ==============================================================================
# 2. FUNGSI EVALUASI MULTI-METRIK & PELABELAN DINAMIS
# ==============================================================================
def evaluate_kmeans_range(X_scaled: np.ndarray, k_range) -> pd.DataFrame:
    """Evaluasi K-Means pada rentang K memakai WCSS, Silhouette, DBI, CHI & skor komposit."""
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, init='k-means++', n_init=20, max_iter=500, random_state=42)
        labels = km.fit_predict(X_scaled)
        rows.append({
            'k': int(k),
            'inertia': float(km.inertia_),
            'silhouette': float(silhouette_score(X_scaled, labels)),
            'davies_bouldin': float(davies_bouldin_score(X_scaled, labels)),
            'calinski_harabasz': float(calinski_harabasz_score(X_scaled, labels)),
        })
    df_eval = pd.DataFrame(rows)

    def _minmax(series: pd.Series, invert: bool = False) -> pd.Series:
        rng = series.max() - series.min()
        if rng == 0:
            return pd.Series(0.5, index=series.index)
        norm = (series - series.min()) / rng
        return (1.0 - norm) if invert else norm

    # Skor validitas internal komposit (bobot seimbang: Silhouette↑, DBI↓, CHI↑ + regularisasi parsimoni ringan)
    df_eval['composite_score'] = (
        (
            _minmax(df_eval['silhouette'], invert=False)
            + _minmax(df_eval['davies_bouldin'], invert=True)
            + _minmax(df_eval['calinski_harabasz'], invert=False)
        ) / 3.0
        - 0.015 * (df_eval['k'] - df_eval['k'].min())
    )

    best_idx = df_eval['composite_score'].idxmax()
    df_eval['is_optimal'] = False
    df_eval.loc[best_idx, 'is_optimal'] = True
    return df_eval


def assign_prodi_cluster_labels(df_prodi: pd.DataFrame) -> tuple[dict, list]:
    """Beri label deskriptif otomatis untuk klaster prodi berdasarkan profil aktual."""
    stats = df_prodi.groupby('klaster').agg(
        mean_tx=('total_transaksi', 'mean'),
        mean_dur=('rata_durasi_hari', 'mean'),
    )
    overall_dur_threshold = max(8.0, df_prodi['rata_durasi_hari'].quantile(0.85))
    overall_tx_median = df_prodi['total_transaksi'].median()

    # Urutkan klaster berdasarkan rata-rata total transaksi (tertinggi ke terendah)
    order = stats.sort_values('mean_tx', ascending=False).index.tolist()

    # Identifikasi apakah ada klaster spesifik bervolume rendah & durasi panjang
    long_dur_ids = [
        cid for cid in order
        if stats.loc[cid, 'mean_dur'] >= overall_dur_threshold
        and stats.loc[cid, 'mean_tx'] < overall_tx_median
    ]

    tier_names = ['Sangat Aktif', 'Aktif Menengah', 'Rendah / Berkembang', 'Minimal']
    label_map = {}
    tier_idx = 0
    for rank, cid in enumerate(order, start=1):
        if cid in long_dur_ids:
            desc = 'Rendah (Durasi Panjang)'
        else:
            desc = tier_names[min(tier_idx, len(tier_names) - 1)]
            tier_idx += 1
        label_map[cid] = f'Klaster {rank}: {desc}'
    return label_map, order


def assign_student_cluster_labels(df_mhs: pd.DataFrame) -> tuple[dict, list]:
    """Beri label persona pemustaka secara otomatis berdasarkan karakteristik klaster."""
    stats = df_mhs.groupby('klaster').agg(
        mean_pinjam=('total_peminjaman', 'mean'),
        mean_kunj=('jumlah_kunjungan', 'mean'),
        mean_bpk=('buku_per_kunjungan', 'mean'),
        mean_dur=('rata_durasi', 'mean'),
        mean_unik=('rasio_judul_unik', 'mean'),
    )
    assigned = {}

    # 1. Klaster dengan durasi rata-rata tertinggi ekstrem (> 9.5 hari)
    dur_max_cid = stats['mean_dur'].idxmax()
    if stats.loc[dur_max_cid, 'mean_dur'] >= 9.5:
        assigned[dur_max_cid] = 'Peminjam Durasi Panjang'

    # 2. Klaster dengan total peminjaman tertinggi -> Peminjam Intensif / Berulang
    remaining = [c for c in stats.index if c not in assigned]
    if remaining:
        top_vol_cid = stats.loc[remaining, 'mean_pinjam'].idxmax()
        assigned[top_vol_cid] = 'Peminjam Intensif / Berulang'

    # 3. Klaster dengan buku per kunjungan tertinggi dari sisanya -> Peminjam Multi-Buku Sesi
    remaining = [c for c in stats.index if c not in assigned]
    if len(remaining) >= 2:
        top_bpk_cid = stats.loc[remaining, 'mean_bpk'].idxmax()
        assigned[top_bpk_cid] = 'Peminjam Multi-Buku Sesi'

    # 4. Sisa klaster -> Peminjam Reguler / Insidental
    remaining = [c for c in stats.index if c not in assigned]
    for idx_r, cid in enumerate(remaining):
        assigned[cid] = 'Peminjam Reguler / Insidental' if idx_r == 0 else f'Segmen Tambahan {idx_r}'

    order = stats.sort_values('mean_pinjam', ascending=False).index.tolist()
    label_map = {cid: f'Segmen {i+1}: {assigned[cid]}' for i, cid in enumerate(order)}
    return label_map, order


# ==============================================================================
# 3. EKSEKUSI CLUSTERING LEVEL 1: PROGRAM STUDI (28 PRODI)
# ==============================================================================
def run_prodi_clustering() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    print("\n" + "=" * 75)
    print("LEVEL 1: K-MEANS CLUSTERING PROGRAM STUDI (NON-KOLINEAR + LOG1P)")
    print("=" * 75)

    prodi_path = os.path.join(DATA_PROSES, 'agregasi_per_prodi.csv')
    if not os.path.exists(prodi_path):
        print("    ✗ File tidak ditemukan. Jalankan skrip/1_feature_engineering.py dulu.")
        sys.exit(1)

    df_prodi = pd.read_csv(prodi_path)
    print(f"\n[1] Memuat data agregasi per Program Studi: {len(df_prodi)} prodi")

    # Diagnosis multikolinearitas fitur volume mentah
    raw_corr = df_prodi[['total_transaksi', 'jumlah_peminjam', 'jumlah_judul_unik']].corr()
    print("    ℹ Audit multikolinearitas fitur volume mentah:")
    print(f"      - r(total_transaksi, jumlah_peminjam)   = {raw_corr.loc['total_transaksi', 'jumlah_peminjam']:.3f}")
    print(f"      - r(total_transaksi, jumlah_judul_unik) = {raw_corr.loc['total_transaksi', 'jumlah_judul_unik']:.3f}")
    print(f"      - Skewness total_transaksi mentah       = {df_prodi['total_transaksi'].skew():.3f}")

    # Transformasi log1p pada volume & seleksi 4 fitur perilaku non-kolinear
    df_prodi['log_transaksi'] = np.log1p(df_prodi['total_transaksi'])
    print(f"    ✓ Setelah transformasi log1p(total_transaksi): skewness = {df_prodi['log_transaksi'].skew():.3f}")
    print(f"    ✓ Fitur model terpilih ({len(FITUR_MODEL_PRODI)}): {FITUR_MODEL_PRODI}")

    X = df_prodi[FITUR_MODEL_PRODI].fillna(0).copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Evaluasi multi-metrik K=2..10
    print("\n[2] Evaluasi multi-metrik K=2..10 (WCSS, Silhouette, DBI, CHI)...")
    k_range = range(2, min(len(df_prodi), 11))
    df_eval = evaluate_kmeans_range(X_scaled, k_range)
    for _, r in df_eval.iterrows():
        mark = "  <-- OPTIMAL" if r['is_optimal'] else ""
        print(f"    K={int(r['k']):>2}: WCSS={r['inertia']:>6.2f} | Sil={r['silhouette']:.4f} | "
              f"DBI={r['davies_bouldin']:.4f} | CHI={r['calinski_harabasz']:>6.2f} | "
              f"Skor={r['composite_score']:.4f}{mark}")

    opt_row = df_eval[df_eval['is_optimal']].iloc[0]
    best_k = int(opt_row['k'])
    best_sil = float(opt_row['silhouette'])
    best_dbi = float(opt_row['davies_bouldin'])
    best_chi = float(opt_row['calinski_harabasz'])
    print(f"\n    ★ K optimal (Prodi) = {best_k} "
          f"(Silhouette={best_sil:.4f}, DBI={best_dbi:.4f}, CHI={best_chi:.2f})")

    # Visualisasi 01: 3-panel Evaluasi (Elbow, Silhouette, Davies-Bouldin)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    ks = df_eval['k'].tolist()

    ax = axes[0]
    ax.plot(ks, df_eval['inertia'], 'o-', color=COLORS[0], linewidth=2.2,
            markersize=7, markerfacecolor='white', markeredgewidth=2)
    ax.axvline(x=best_k, color=COLORS[3], linestyle='--', linewidth=1.5, label=f'K optimal = {best_k}')
    ax.set_xlabel('Jumlah Klaster (K)', fontweight='bold')
    ax.set_ylabel('Inertia (WCSS)', fontweight='bold')
    ax.set_title('Elbow Method (WCSS ↓)')
    ax.legend(fontsize=9.5)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(ks)

    ax = axes[1]
    bar_cols = [COLORS[1] if k == best_k else COLORS[2] for k in ks]
    bars = ax.bar(ks, df_eval['silhouette'], color=bar_cols, edgecolor='white', alpha=0.9)
    ax.set_xlabel('Jumlah Klaster (K)', fontweight='bold')
    ax.set_ylabel('Silhouette Score', fontweight='bold')
    ax.set_title('Silhouette Score (↑ Lebih Baik)')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_xticks(ks)
    for k_val, s_val in zip(ks, df_eval['silhouette']):
        ax.text(k_val, s_val + 0.008, f'{s_val:.3f}', ha='center', fontsize=8, fontweight='bold')

    ax = axes[2]
    bar_cols_dbi = [COLORS[1] if k == best_k else COLORS[4] for k in ks]
    ax.bar(ks, df_eval['davies_bouldin'], color=bar_cols_dbi, edgecolor='white', alpha=0.9)
    ax.set_xlabel('Jumlah Klaster (K)', fontweight='bold')
    ax.set_ylabel('Davies-Bouldin Index', fontweight='bold')
    ax.set_title('Davies-Bouldin Index (↓ Lebih Baik)')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_xticks(ks)
    for k_val, d_val in zip(ks, df_eval['davies_bouldin']):
        ax.text(k_val, d_val + 0.015, f'{d_val:.3f}', ha='center', fontsize=8, fontweight='bold')

    plt.suptitle('Evaluasi Multi-Metrik K-Means Program Studi (Fitur Non-Kolinear + log1p)\n'
                 'UPA Perpustakaan UMRAH', fontsize=13, fontweight='bold', y=1.04)
    plt.tight_layout()
    path_elbow = os.path.join(VIZ_DIR, '01_elbow_dan_silhouette.png')
    plt.savefig(path_elbow)
    plt.close()
    print(f"    ✓ Visualisasi evaluasi -> {path_elbow}")

    # Jalankan K-Means final
    km_final = KMeans(n_clusters=best_k, init='k-means++', n_init=30, max_iter=500, random_state=42)
    df_prodi['klaster'] = km_final.fit_predict(X_scaled)
    label_map, klaster_order = assign_prodi_cluster_labels(df_prodi)
    df_prodi['label_klaster'] = df_prodi['klaster'].map(label_map)

    for cid in klaster_order:
        members = df_prodi[df_prodi['klaster'] == cid]
        print(f"\n    📌 {label_map[cid]} ({len(members)} prodi, "
              f"mean tx={members['total_transaksi'].mean():.1f}, "
              f"mean dur={members['rata_durasi_hari'].mean():.2f} hr):")
        for _, r in members.iterrows():
            print(f"       - {r['jurusan']:<33} (Trans={int(r['total_transaksi']):>5}, "
                  f"Mhs={int(r['jumlah_peminjam']):>4}, Dur={r['rata_durasi_hari']:.1f}hr)")

    # PCA 2D Scatter
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    df_prodi['pca_1'] = X_pca[:, 0]
    df_prodi['pca_2'] = X_pca[:, 1]
    pca_var = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(12.5, 8))
    for i, cid in enumerate(klaster_order):
        mask = df_prodi['klaster'] == cid
        ax.scatter(df_prodi.loc[mask, 'pca_1'], df_prodi.loc[mask, 'pca_2'],
                   c=COLORS[i % len(COLORS)], label=label_map[cid],
                   s=155, edgecolors='white', linewidth=1.5, alpha=0.88, zorder=3)

    for _, r in df_prodi.iterrows():
        ax.annotate(r['jurusan'], (r['pca_1'], r['pca_2']),
                    textcoords='offset points', xytext=(7, 5),
                    fontsize=7.5, alpha=0.88,
                    arrowprops=dict(arrowstyle='-', alpha=0.3, lw=0.5))

    centroids_pca = pca.transform(km_final.cluster_centers_)
    for i, cid in enumerate(klaster_order):
        ax.scatter(centroids_pca[cid, 0], centroids_pca[cid, 1],
                   marker='X', s=220, c=COLORS[i % len(COLORS)],
                   edgecolors='black', linewidth=1.5, zorder=5)

    ax.set_xlabel(f'Komponen Utama 1 ({pca_var[0]*100:.1f}%)', fontweight='bold')
    ax.set_ylabel(f'Komponen Utama 2 ({pca_var[1]*100:.1f}%)', fontweight='bold')
    ax.set_title(f'K-Means Clustering Program Studi (K={best_k} — Variansi PCA {pca_var.sum()*100:.1f}%)\n'
                 f'UPA Perpustakaan UMRAH', fontweight='bold', fontsize=13.5)
    ax.legend(loc='best', fontsize=9, framealpha=0.92)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    path_scatter = os.path.join(VIZ_DIR, '02_scatter_klaster_pca.png')
    plt.savefig(path_scatter)
    plt.close()
    print(f"\n    ✓ Visualisasi PCA 2D   -> {path_scatter}")

    # Radar Chart (4 fitur model non-kolinear)
    klaster_profile = df_prodi.groupby('klaster')[FITUR_PROFIL_PRODI + ['log_transaksi']].mean()
    radar_norm = klaster_profile[FITUR_MODEL_PRODI].copy()
    for col in FITUR_MODEL_PRODI:
        cmin, cmax = radar_norm[col].min(), radar_norm[col].max()
        radar_norm[col] = (radar_norm[col] - cmin) / (cmax - cmin) if cmax > cmin else 0.5

    radar_labels = [
        'Skala Aktivitas\n(log1p Transaksi)',
        'Intensitas\n(Buku / Mhs)',
        'Keberagaman\nKoleksi',
        'Rata-rata\nDurasi (Hari)',
    ]
    fig, ax = plt.subplots(figsize=(9.5, 9.5), subplot_kw=dict(polar=True))
    angles = np.linspace(0, 2 * np.pi, len(FITUR_MODEL_PRODI), endpoint=False).tolist()
    angles += angles[:1]
    for i, cid in enumerate(klaster_order):
        vals = radar_norm.loc[cid].tolist() + [radar_norm.loc[cid].iloc[0]]
        ax.fill(angles, vals, alpha=0.14, color=COLORS[i % len(COLORS)])
        ax.plot(angles, vals, 'o-', linewidth=2.2, markersize=6,
                color=COLORS[i % len(COLORS)], label=label_map[cid])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(radar_labels, fontsize=10, fontweight='bold')
    ax.set_title(f'Profil Perilaku Klaster Program Studi (K={best_k})\nUPA Perpustakaan UMRAH',
                 fontsize=13.5, fontweight='bold', pad=22)
    ax.legend(loc='upper right', bbox_to_anchor=(1.32, 1.12), fontsize=9)
    plt.tight_layout()
    path_radar = os.path.join(VIZ_DIR, '03_radar_profil_klaster.png')
    plt.savefig(path_radar)
    plt.close()
    print(f"    ✓ Visualisasi Radar    -> {path_radar}")

    # Bar Chart Perbandingan 6 Fitur Riil Antar-Klaster
    bar_titles = [
        'Total Transaksi (Mean)', 'Jumlah Peminjam (Mean)', 'Judul Buku Unik (Mean)',
        'Rata-rata Durasi (Hari)', 'Buku per Mahasiswa', 'Keberagaman Koleksi',
    ]
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    for idx, fitur in enumerate(FITUR_PROFIL_PRODI):
        ax = axes[idx]
        vals = [klaster_profile.loc[cid, fitur] for cid in klaster_order]
        lbls = [f'K{i+1}' for i in range(len(klaster_order))]
        cols_b = [COLORS[i % len(COLORS)] for i in range(len(klaster_order))]
        bars = ax.bar(lbls, vals, color=cols_b, edgecolor='white', alpha=0.88)
        ax.set_title(bar_titles[idx], fontweight='bold', fontsize=11)
        ax.grid(True, alpha=0.2, axis='y')
        for bar, v in zip(bars, vals):
            fmt = f'{v:.2f}' if fitur in ['rata_durasi_hari', 'rata_buku_per_peminjam', 'keberagaman_koleksi'] else f'{v:,.1f}'
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    fmt, ha='center', va='bottom', fontsize=8.5, fontweight='bold')
    plt.suptitle(f'Perbandingan Fitur Riil Antar-Klaster Program Studi (K={best_k})\nUPA Perpustakaan UMRAH',
                 fontsize=13.5, fontweight='bold', y=1.02)
    plt.tight_layout()
    path_bar = os.path.join(VIZ_DIR, '04_perbandingan_fitur_klaster.png')
    plt.savefig(path_bar)
    plt.close()
    print(f"    ✓ Visualisasi Bar      -> {path_bar}")

    # Simpan hasil clustering & evaluasi prodi
    cols_save = (
        ['jurusan', 'fakultas', 'klaster', 'label_klaster']
        + FITUR_PROFIL_PRODI
        + ['log_transaksi', 'pca_1', 'pca_2']
    )
    df_hasil = df_prodi[cols_save].copy()
    df_hasil.to_csv(os.path.join(DATA_PROSES, 'hasil_clustering_prodi.csv'), index=False, encoding='utf-8-sig')
    df_hasil.to_excel(os.path.join(DATA_PROSES, 'hasil_clustering_prodi.xlsx'), index=False, engine='openpyxl')

    # Simpan profil klaster (terurut dari Klaster 1 -> Klaster K)
    total_tx_all = df_prodi['total_transaksi'].sum()
    prof_rows = []
    for rank, cid in enumerate(klaster_order, start=1):
        sub = df_prodi[df_prodi['klaster'] == cid]
        row = {
            'klaster': int(cid),
            'urutan': rank,
            'label': label_map[cid],
            'jumlah_prodi': int(len(sub)),
            'total_transaksi_sum': int(sub['total_transaksi'].sum()),
            'pangsa_transaksi_persen': round(float(sub['total_transaksi'].sum() / total_tx_all * 100), 2),
        }
        for col in FITUR_PROFIL_PRODI + ['log_transaksi']:
            row[col] = float(sub[col].mean())
        prof_rows.append(row)
    df_prof = pd.DataFrame(prof_rows)
    df_prof.to_csv(os.path.join(DATA_PROSES, 'profil_klaster.csv'), index=False, encoding='utf-8-sig')

    # Tambahkan info PCA ke evaluasi_kmeans_prodi.csv
    df_eval['pca_1_var'] = round(float(pca_var[0] * 100), 2)
    df_eval['pca_2_var'] = round(float(pca_var[1] * 100), 2)
    df_eval['pca_total_var'] = round(float(pca_var.sum() * 100), 2)
    df_eval.to_csv(os.path.join(DATA_PROSES, 'evaluasi_kmeans_prodi.csv'), index=False, encoding='utf-8-sig')

    meta = {
        'best_k': best_k,
        'silhouette': best_sil,
        'dbi': best_dbi,
        'chi': best_chi,
        'pca_var_total': float(pca_var.sum() * 100),
    }
    return df_hasil, df_eval, meta


# ==============================================================================
# 4. EKSEKUSI CLUSTERING LEVEL 2: MAHASISWA / PEMUSTAKA (N = 2.830)
# ==============================================================================
def run_student_clustering() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    print("\n" + "=" * 75)
    print("LEVEL 2: K-MEANS CLUSTERING PERILAKU MAHASISWA (GRANULAR N = 2.830)")
    print("=" * 75)

    mhs_path = os.path.join(DATA_PROSES, 'agregasi_per_mahasiswa.csv')
    if not os.path.exists(mhs_path):
        print("    ✗ File agregasi_per_mahasiswa.csv tidak ditemukan.")
        sys.exit(1)

    df_mhs = pd.read_csv(mhs_path)
    df_mhs['log_peminjaman'] = np.log1p(df_mhs['total_peminjaman'])
    df_mhs['rasio_judul_unik'] = (df_mhs['jumlah_judul_unik'] / df_mhs['total_peminjaman']).round(4)

    print(f"\n[1] Memuat data granular mahasiswa: {len(df_mhs):,} pemustaka unik")
    print(f"    ✓ Fitur perilaku non-kolinear ({len(FITUR_MODEL_MHS)}): {FITUR_MODEL_MHS}")
    corr_m = df_mhs[FITUR_MODEL_MHS].corr()
    max_abs_r = float(np.max(np.abs(corr_m.values - np.eye(len(FITUR_MODEL_MHS)))))
    print(f"    ✓ Maks korelasi absolut antar-fitur (|r|) = {max_abs_r:.3f} (bebas multikolinearitas)")

    X_m = df_mhs[FITUR_MODEL_MHS].fillna(0).copy()
    X_m_scaled = StandardScaler().fit_transform(X_m)

    # Evaluasi multi-metrik K=2..6 (rentang persona pemustaka yang interpretatif)
    print("\n[2] Evaluasi multi-metrik K=2..6 (WCSS, Silhouette, DBI, CHI)...")
    df_eval_m = evaluate_kmeans_range(X_m_scaled, range(2, 7))
    for _, r in df_eval_m.iterrows():
        mark = "  <-- OPTIMAL" if r['is_optimal'] else ""
        print(f"    K={int(r['k']):>2}: WCSS={r['inertia']:>8.2f} | Sil={r['silhouette']:.4f} | "
              f"DBI={r['davies_bouldin']:.4f} | CHI={r['calinski_harabasz']:>7.2f} | "
              f"Skor={r['composite_score']:.4f}{mark}")

    opt_m = df_eval_m[df_eval_m['is_optimal']].iloc[0]
    best_k_m = int(opt_m['k'])
    best_sil_m = float(opt_m['silhouette'])
    best_dbi_m = float(opt_m['davies_bouldin'])
    best_chi_m = float(opt_m['calinski_harabasz'])
    print(f"\n    ★ K optimal (Mahasiswa) = {best_k_m} "
          f"(Silhouette={best_sil_m:.4f}, DBI={best_dbi_m:.4f}, CHI={best_chi_m:.2f})")

    km_m = KMeans(n_clusters=best_k_m, init='k-means++', n_init=30, max_iter=500, random_state=42)
    df_mhs['klaster'] = km_m.fit_predict(X_m_scaled)
    label_map_m, order_m = assign_student_cluster_labels(df_mhs)
    df_mhs['label_klaster'] = df_mhs['klaster'].map(label_map_m)

    pca_m = PCA(n_components=2, random_state=42)
    Xm_pca = pca_m.fit_transform(X_m_scaled)
    df_mhs['pca_1'] = Xm_pca[:, 0]
    df_mhs['pca_2'] = Xm_pca[:, 1]
    pca_m_var = pca_m.explained_variance_ratio_

    # Profil klaster mahasiswa
    prof_m_rows = []
    for rank, cid in enumerate(order_m, start=1):
        sub = df_mhs[df_mhs['klaster'] == cid]
        pct = len(sub) / len(df_mhs) * 100
        print(f"    📌 {label_map_m[cid]} ({len(sub):,} mhs / {pct:.1f}%): "
              f"Pinjam={sub['total_peminjaman'].mean():.2f}, "
              f"Kunj={sub['jumlah_kunjungan'].mean():.2f}, "
              f"Buku/Kunj={sub['buku_per_kunjungan'].mean():.2f}, "
              f"Unik={sub['rasio_judul_unik'].mean():.2f}, "
              f"Dur={sub['rata_durasi'].mean():.2f} hr")
        prof_m_rows.append({
            'klaster': int(cid),
            'urutan': rank,
            'label': label_map_m[cid],
            'jumlah_mahasiswa': int(len(sub)),
            'persentase_mahasiswa': round(float(pct), 2),
            'rata_total_peminjaman': round(float(sub['total_peminjaman'].mean()), 2),
            'rata_kunjungan': round(float(sub['jumlah_kunjungan'].mean()), 2),
            'rata_buku_per_kunjungan': round(float(sub['buku_per_kunjungan'].mean()), 2),
            'rata_rasio_judul_unik': round(float(sub['rasio_judul_unik'].mean()), 4),
            'rata_durasi': round(float(sub['rata_durasi'].mean()), 2),
        })
    df_prof_m = pd.DataFrame(prof_m_rows)

    # Visualisasi 08: Clustering Mahasiswa (PCA 2D + Ringkasan Persona)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    ax = axes[0]
    for i, cid in enumerate(order_m):
        mask = df_mhs['klaster'] == cid
        ax.scatter(df_mhs.loc[mask, 'pca_1'], df_mhs.loc[mask, 'pca_2'],
                   c=COLORS[i % len(COLORS)], label=f"{label_map_m[cid]} (n={mask.sum():,})",
                   s=22, alpha=0.55, edgecolors='none')
    cent_m_pca = pca_m.transform(km_m.cluster_centers_)
    for i, cid in enumerate(order_m):
        ax.scatter(cent_m_pca[cid, 0], cent_m_pca[cid, 1],
                   marker='X', s=200, c=COLORS[i % len(COLORS)],
                   edgecolors='black', linewidth=1.5, zorder=5)
    ax.set_xlabel(f'PC 1 ({pca_m_var[0]*100:.1f}%)', fontweight='bold')
    ax.set_ylabel(f'PC 2 ({pca_m_var[1]*100:.1f}%)', fontweight='bold')
    ax.set_title(f'Pemetaan PCA 2D — {len(df_mhs):,} Mahasiswa (K={best_k_m})')
    ax.legend(loc='best', fontsize=8.5, framealpha=0.9)
    ax.grid(True, alpha=0.25)

    ax = axes[1]
    x_pos = np.arange(len(df_prof_m))
    bars = ax.barh(x_pos, df_prof_m['jumlah_mahasiswa'],
                   color=[COLORS[i % len(COLORS)] for i in range(len(df_prof_m))],
                   edgecolor='white', alpha=0.9)
    ax.set_yticks(x_pos)
    ax.set_yticklabels(df_prof_m['label'], fontsize=9.5, fontweight='bold')
    ax.invert_yaxis()
    ax.set_xlabel('Jumlah Mahasiswa', fontweight='bold')
    ax.set_title('Distribusi Segmen Perilaku Pemustaka UMRAH')
    ax.grid(True, alpha=0.25, axis='x')
    for bar, (_, r) in zip(bars, df_prof_m.iterrows()):
        ax.text(bar.get_width() + 18, bar.get_y() + bar.get_height() / 2,
                f"{int(r['jumlah_mahasiswa']):,} mhs ({r['persentase_mahasiswa']:.1f}%) | "
                f"{r['rata_total_peminjaman']:.1f} buku, {r['rata_durasi']:.1f} hr",
                va='center', fontsize=8.5, fontweight='bold')
    ax.set_xlim(0, df_prof_m['jumlah_mahasiswa'].max() * 1.65)

    plt.suptitle(f'Segmentasi Perilaku Pemustaka — K-Means Granular (N={len(df_mhs):,}, K={best_k_m})\n'
                 f'Silhouette={best_sil_m:.4f} | DBI={best_dbi_m:.4f} | CHI={best_chi_m:,.1f}',
                 fontsize=13, fontweight='bold', y=1.03)
    plt.tight_layout()
    path_mhs_viz = os.path.join(VIZ_DIR, '08_clustering_mahasiswa.png')
    plt.savefig(path_mhs_viz)
    plt.close()
    print(f"\n    ✓ Visualisasi Mahasiswa -> {path_mhs_viz}")

    # Simpan luaran mahasiswa
    df_eval_m['pca_1_var'] = round(float(pca_m_var[0] * 100), 2)
    df_eval_m['pca_2_var'] = round(float(pca_m_var[1] * 100), 2)
    df_eval_m['pca_total_var'] = round(float(pca_m_var.sum() * 100), 2)
    df_eval_m.to_csv(os.path.join(DATA_PROSES, 'evaluasi_kmeans_mahasiswa.csv'), index=False, encoding='utf-8-sig')
    df_mhs.to_csv(os.path.join(DATA_PROSES, 'hasil_clustering_mahasiswa.csv'), index=False, encoding='utf-8-sig')
    df_prof_m.to_csv(os.path.join(DATA_PROSES, 'profil_klaster_mahasiswa.csv'), index=False, encoding='utf-8-sig')

    meta_m = {
        'n_mhs': len(df_mhs),
        'best_k': best_k_m,
        'silhouette': best_sil_m,
        'dbi': best_dbi_m,
        'chi': best_chi_m,
        'pca_var_total': float(pca_m_var.sum() * 100),
    }
    return df_mhs, df_eval_m, meta_m


def main() -> None:
    print("=" * 75)
    print("SKRIP 2: PEMODELAN K-MEANS CLUSTERING DUAL-LEVEL")
    print("Proyek: Analisis Pola Peminjaman Buku — UPA Perpustakaan UMRAH")
    print("=" * 75)

    _, _, meta_p = run_prodi_clustering()
    _, _, meta_m = run_student_clustering()

    print("\n" + "=" * 75)
    print("RINGKASAN HASIL K-MEANS CLUSTERING DUAL-LEVEL")
    print("=" * 75)
    print(f"  [Level 1 — Program Studi (N=28)]")
    print(f"    K Optimal={meta_p['best_k']} | Silhouette={meta_p['silhouette']:.4f} | "
          f"DBI={meta_p['dbi']:.4f} | CHI={meta_p['chi']:.2f} | PCA 2D={meta_p['pca_var_total']:.1f}%")
    print(f"  [Level 2 — Mahasiswa (N={meta_m['n_mhs']:,})]")
    print(f"    K Optimal={meta_m['best_k']} | Silhouette={meta_m['silhouette']:.4f} | "
          f"DBI={meta_m['dbi']:.4f} | CHI={meta_m['chi']:.2f} | PCA 2D={meta_m['pca_var_total']:.1f}%")
    print(f"  Grafik tersimpan di: {VIZ_DIR}/")
    print("=" * 75)
    print("✅ Skrip 2 selesai. Lanjutkan ke Skrip 3 (Aturan Asosiasi Apriori).")
    print("=" * 75)


if __name__ == '__main__':
    main()
