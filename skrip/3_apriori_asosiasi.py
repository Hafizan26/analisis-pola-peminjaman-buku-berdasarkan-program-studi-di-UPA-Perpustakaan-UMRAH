#!/usr/bin/env python3
"""
================================================================================
Skrip 3: Pemodelan Aturan Asosiasi (Apriori — Market Basket Analysis)
================================================================================
Proyek  : Analisis Pola Peminjaman Buku Berdasarkan Program Studi
Lokasi  : UPA Perpustakaan Universitas Maritim Raja Ali Haji (UMRAH)
================================================================================

Fungsi utama skrip ini:
1. Memuat dataset yang telah diperkaya (Skrip 1).
2. Membentuk keranjang transaksi kunjungan (NIM + Tanggal Pinjam) dengan
   DEDUPLIKASI judul buku unik per sesi kunjungan (sorted(set(...))) sehingga
   peminjaman >1 eksemplar dari judul yang sama tidak mendistorsi keranjang.
3. Menjalankan algoritma Apriori pada SELURUH populasi sesi transaksi (N = 12.304)
   tanpa membuang transaksi 1 buku terlebih dahulu, sehingga nilai Support,
   Confidence (P(B|A)), dan Lift tidak mengalami bias populasi.
4. Menerapkan ambang frekuensi kemunculan absolut minimum:
   - Global    : min_count >= 10 sesi bersama, min_confidence >= 0.10, lift > 1.0
   - Per Prodi : min_sessions >= 20, min_count >= 3 sesi bersama,
                 min_support = max(0.003, 3 / N_prodi), min_confidence >= 0.15,
                 lift > 1.0 (mengeliminasi 100% noise transaksi tunggal n=1).
5. Menyimpan hasil CSV/XLSX terlebih dahulu, KEMUDIAN memanggil modul
   visualisasi dinamis generate_network_and_bar.generate_association_visuals()
   (memperbaiki bug urutan eksekusi).

Prasyarat:
  Jalankan skrip/0_data_cleaning.py dan skrip/1_feature_engineering.py dulu.

Jalankan:
  python skrip/3_apriori_asosiasi.py
"""

import os
import sys
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

warnings.filterwarnings('ignore')

# Pastikan direktori skrip ada di sys.path untuk impor modul lokal
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from generate_network_and_bar import generate_association_visuals, classify_topic

# ==============================================================================
# 1. KONFIGURASI
# ==============================================================================
BASE_DIR = os.path.dirname(SCRIPT_DIR)
DATA_PROSES = os.path.join(BASE_DIR, 'data proses')
VIZ_DIR = os.path.join(BASE_DIR, 'visualisasi')
os.makedirs(VIZ_DIR, exist_ok=True)

# Parameter Apriori Global (Populasi Penuh N = 12.304 sesi)
MIN_COUNT_GLOBAL = 10        # Minimal 10 sesi peminjaman bersama secara absolut
MIN_CONFIDENCE_GLOBAL = 0.10 # Minimal confidence 10%
MIN_LIFT = 1.0               # Lift > 1.0 (asosiasi positif nyata)
MAX_ITEMSET_LEN = 3          # Maksimal item dalam satu itemset

# Parameter Apriori per Program Studi (Bebas Noise n=1)
MIN_SESSIONS_PRODI = 20      # Minimal 20 sesi kunjungan pada prodi
MIN_COUNT_PRODI = 3          # Minimal 3 sesi peminjaman bersama (eliminasi noise n=1 & n=2)
MIN_SUPPORT_FLOOR_PRODI = 0.003
MIN_CONFIDENCE_PRODI = 0.15

COLORS = ['#0EA5E9', '#F97316', '#10B981', '#8B5CF6', '#EF4444',
          '#F59E0B', '#EC4899', '#06B6D4', '#84CC16', '#6366F1']

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial'],
    'font.size': 10,
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})


def format_itemset(itemset) -> str:
    """Format frozenset menggunakan pemisah ' | ' agar tidak bentrok dengan koma di judul."""
    return ' | '.join(sorted(list(itemset)))


def main() -> None:
    print("=" * 75)
    print("SKRIP 3: PEMODELAN ATURAN ASOSIASI (APRIORI — POPULASI PENUH & BEBAS NOISE)")
    print("Proyek: Analisis Pola Peminjaman Buku — UPA Perpustakaan UMRAH")
    print("=" * 75)

    # ==========================================================================
    # 2. MUAT DATA
    # ==========================================================================
    print("\n[1] Memuat dataset yang telah diperkaya...")
    enriched_path = os.path.join(DATA_PROSES, 'dataset_enriched.csv')
    if not os.path.exists(enriched_path):
        print("    ✗ File tidak ditemukan. Jalankan skrip/1_feature_engineering.py dulu.")
        sys.exit(1)

    df = pd.read_csv(enriched_path)
    df['tgl_pinjam'] = pd.to_datetime(df['tgl_pinjam'])
    print(f"    ✓ Berhasil dimuat: {len(df):,} baris transaksi")

    # ==========================================================================
    # 3. BENTUK KERANJANG TRANSAKSI (DEDUPLIKASI JUDUL UNIK PER KUNJUNGAN)
    # ==========================================================================
    print("\n[2] Membentuk keranjang transaksi (NIM + Tanggal Pinjam, judul unik)...")
    df['transaction_id'] = df['nim'].astype(str) + '_' + df['tgl_pinjam'].dt.strftime('%Y-%m-%d')
    df['judul_buku'] = df['judul_buku'].astype(str).str.replace(r'\s+', ' ', regex=True).str.strip()
    df['judul_norm'] = df['judul_buku'].str.lower()

    canon_display_map = (
        df.groupby('judul_norm')['judul_buku']
        .agg(lambda s: s.value_counts().index[0])
        .to_dict()
    )
    df['judul_kanonik'] = df['judul_norm'].map(canon_display_map)

    # Setiap keranjang berisi himpunan unik judul buku yang dipinjam pada kunjungan tersebut
    baskets_raw_list = df.groupby('transaction_id')['judul_kanonik'].apply(list)
    baskets_unique_series = df.groupby('transaction_id')['judul_kanonik'].apply(lambda s: sorted(set(s)))
    transactions_all = baskets_unique_series.tolist()

    n_total_sessions = len(transactions_all)
    n_raw_multi = int((baskets_raw_list.apply(len) >= 2).sum())
    n_true_multi = int(sum(len(t) >= 2 for t in transactions_all))
    n_dup_copy_baskets = n_raw_multi - n_true_multi

    print(f"    Total sesi kunjungan unik (populasi N) : {n_total_sessions:,}")
    print(f"    Sesi dengan >= 2 eksemplar (sebelum)   : {n_raw_multi:,}")
    print(f"    Sesi dengan >= 2 judul unik (koreksi)  : {n_true_multi:,} "
          f"({n_true_multi / n_total_sessions * 100:.2f}%)")
    print(f"    Koreksi duplikasi judul di sesi sama   : {n_dup_copy_baskets:,} sesi (1 judul unik >1 eksemplar)")
    print(f"    Rata-rata judul unik per sesi          : {np.mean([len(t) for t in transactions_all]):.2f}")
    print(f"    Maks judul unik dalam satu sesi        : {max(len(t) for t in transactions_all)}")

    # ==========================================================================
    # 4. ENCODING TRANSAKSI (SELURUH POPULASI SESI N = 12.304)
    # ==========================================================================
    print("\n[3] Encoding seluruh populasi sesi transaksi ke format one-hot...")
    te = TransactionEncoder()
    te_ary = te.fit_transform(transactions_all)
    df_encoded = pd.DataFrame(te_ary, columns=te.columns_)
    print(f"    ✓ Matriks transaksi: {df_encoded.shape[0]:,} sesi × {df_encoded.shape[1]:,} judul buku unik")

    # ==========================================================================
    # 5. JALANKAN ALGORITMA APRIORI GLOBAL
    # ==========================================================================
    min_support_global = max(0.0005, MIN_COUNT_GLOBAL / n_total_sessions)
    print(f"\n[4] Menjalankan Apriori Global (min_count={MIN_COUNT_GLOBAL}, "
          f"min_support={min_support_global:.6f}, max_len={MAX_ITEMSET_LEN})...")

    frequent_itemsets = apriori(
        df_encoded,
        min_support=min_support_global,
        use_colnames=True,
        max_len=MAX_ITEMSET_LEN,
    )
    frequent_itemsets['length'] = frequent_itemsets['itemsets'].apply(len)
    frequent_itemsets['co_occurrence_count'] = (
        frequent_itemsets['support'] * n_total_sessions
    ).round().astype(int)

    print(f"    ✓ Frequent Itemsets ditemukan: {len(frequent_itemsets)}")
    for l_val in sorted(frequent_itemsets['length'].unique()):
        cnt_l = int((frequent_itemsets['length'] == l_val).sum())
        print(f"      - {l_val}-itemset: {cnt_l}")

    # ==========================================================================
    # 6. EKSTRAK ASSOCIATION RULES GLOBAL
    # ==========================================================================
    print(f"\n[5] Mengekstrak Association Rules Global (min_confidence={MIN_CONFIDENCE_GLOBAL}, "
          f"lift>{MIN_LIFT}, min_count>={MIN_COUNT_GLOBAL})...")

    if len(frequent_itemsets) > 0:
        rules = association_rules(
            frequent_itemsets,
            metric='confidence',
            min_threshold=MIN_CONFIDENCE_GLOBAL,
            num_itemsets=len(frequent_itemsets),
        )
        rules['co_occurrence_count'] = (rules['support'] * n_total_sessions).round().astype(int)
        rules['total_sessions'] = n_total_sessions
        rules = rules[
            (rules['lift'] > MIN_LIFT) & (rules['co_occurrence_count'] >= MIN_COUNT_GLOBAL)
        ].copy()

        rules['antecedents_str'] = rules['antecedents'].apply(format_itemset)
        rules['consequents_str'] = rules['consequents'].apply(format_itemset)
        rules['topik'] = (rules['antecedents_str'] + ' ' + rules['consequents_str']).apply(classify_topic)
        rules['rule_str'] = rules['antecedents_str'] + ' → ' + rules['consequents_str']

        rules.sort_values(['lift', 'confidence', 'support'], ascending=False, inplace=True)
        rules.reset_index(drop=True, inplace=True)

        print(f"    ✓ Total Association Rules Global: {len(rules)} "
              f"(min count={rules['co_occurrence_count'].min()} sesi, "
              f"maks count={rules['co_occurrence_count'].max()} sesi)")
        print(f"\n    Top 15 Rules Global (Lift tertinggi):")
        print(f"    {'='*94}")
        print(f"    {'No':>3} {'Sesi':>5} {'Support':>8} {'Confidence':>11} {'Lift':>7}  Rule")
        print(f"    {'='*94}")
        for i, r in rules.head(15).iterrows():
            print(f"    {i+1:>3} {int(r['co_occurrence_count']):>5} {r['support']:>8.4f} "
                  f"{r['confidence']:>11.4f} {r['lift']:>7.2f}  {r['rule_str'][:62]}")
    else:
        rules = pd.DataFrame()
        print("    ⚠ Tidak ditemukan frequent itemsets global.")

    # ==========================================================================
    # 7. ANALISIS PER PROGRAM STUDI (BEBAS NOISE TRANSAKSI TUNGGAL n=1)
    # ==========================================================================
    print(f"\n[6] Analisis aturan asosiasi per Program Studi "
          f"(min_sessions>={MIN_SESSIONS_PRODI}, min_count>={MIN_COUNT_PRODI})...")

    prodi_rules_list = []
    prodi_list = sorted(df['jurusan'].unique())

    for prodi in prodi_list:
        trans_prodi = (
            df[df['jurusan'] == prodi]
            .groupby('transaction_id')['judul_kanonik']
            .apply(lambda s: sorted(set(s)))
            .tolist()
        )
        n_sess_p = len(trans_prodi)
        if n_sess_p < MIN_SESSIONS_PRODI:
            continue

        eff_min_sup = max(MIN_SUPPORT_FLOOR_PRODI, MIN_COUNT_PRODI / n_sess_p)
        try:
            te_p = TransactionEncoder()
            te_p_ary = te_p.fit_transform(trans_prodi)
            df_enc_p = pd.DataFrame(te_p_ary, columns=te_p.columns_)

            freq_p = apriori(df_enc_p, min_support=eff_min_sup, use_colnames=True, max_len=3)
            if len(freq_p) > 0:
                rules_p = association_rules(
                    freq_p,
                    metric='confidence',
                    min_threshold=MIN_CONFIDENCE_PRODI,
                    num_itemsets=len(freq_p),
                )
                rules_p['co_occurrence_count'] = (rules_p['support'] * n_sess_p).round().astype(int)
                rules_p['total_sessions'] = n_sess_p
                rules_p = rules_p[
                    (rules_p['lift'] > 1.0) & (rules_p['co_occurrence_count'] >= MIN_COUNT_PRODI)
                ].copy()

                if len(rules_p) > 0:
                    rules_p['jurusan'] = prodi
                    rules_p['antecedents_str'] = rules_p['antecedents'].apply(format_itemset)
                    rules_p['consequents_str'] = rules_p['consequents'].apply(format_itemset)
                    rules_p.sort_values(['lift', 'confidence'], ascending=False, inplace=True)
                    prodi_rules_list.append(rules_p)
                    print(f"    ✓ {prodi:<33} (N={n_sess_p:>4} sesi) → {len(rules_p):>3} rules "
                          f"(cnt={rules_p['co_occurrence_count'].min()}..{rules_p['co_occurrence_count'].max()}, "
                          f"top lift={rules_p['lift'].max():.2f})")
        except Exception as e:
            print(f"    ⚠ {prodi}: {e}")

    if prodi_rules_list:
        df_prodi_rules = pd.concat(prodi_rules_list, ignore_index=True)
        min_cnt_verified = int(df_prodi_rules['co_occurrence_count'].min())
        assert min_cnt_verified >= MIN_COUNT_PRODI, "Ditemukan aturan per-prodi di bawah min_count!"
        print(f"\n    ✓ Total rules per-prodi: {len(df_prodi_rules)} lintas "
              f"{df_prodi_rules['jurusan'].nunique()} prodi "
              f"(verifikasi min co_occurrence_count = {min_cnt_verified} >= {MIN_COUNT_PRODI}, 0 noise n=1)")
    else:
        df_prodi_rules = pd.DataFrame()

    # ==========================================================================
    # 8. SIMPAN HASIL CSV & XLSX TERLEBIH DAHULU (PERBAIKAN URUTAN EKSEKUSI)
    # ==========================================================================
    print("\n[7] Menyimpan hasil aturan asosiasi ke 'data proses/'...")
    csv_path = os.path.join(DATA_PROSES, 'association_rules_global.csv')
    xlsx_path = os.path.join(DATA_PROSES, 'association_rules_global.xlsx')

    if len(rules) > 0:
        cols_save = [
            'antecedents_str', 'consequents_str', 'co_occurrence_count', 'total_sessions',
            'support', 'confidence', 'lift', 'leverage', 'conviction', 'topik'
        ]
        cols_available = [c for c in cols_save if c in rules.columns]
        rules_save = rules[cols_available].copy()
        rules_save.columns = [c.replace('_str', '') for c in cols_available]
        rules_save.to_csv(csv_path, index=False, encoding='utf-8-sig')
        rules_save.to_excel(xlsx_path, index=False, engine='openpyxl')
        print(f"    ✓ Rules global CSV  → {csv_path}")
        print(f"    ✓ Rules global XLSX → {xlsx_path}")

    if len(df_prodi_rules) > 0:
        cols_prodi = [
            'jurusan', 'antecedents_str', 'consequents_str',
            'co_occurrence_count', 'total_sessions', 'support', 'confidence', 'lift'
        ]
        cols_prodi_avail = [c for c in cols_prodi if c in df_prodi_rules.columns]
        prodi_save = df_prodi_rules[cols_prodi_avail].copy()
        prodi_csv = os.path.join(DATA_PROSES, 'association_rules_per_prodi.csv')
        prodi_xlsx = os.path.join(DATA_PROSES, 'association_rules_per_prodi.xlsx')
        prodi_save.to_csv(prodi_csv, index=False, encoding='utf-8-sig')
        prodi_save.to_excel(prodi_xlsx, index=False, engine='openpyxl')
        print(f"    ✓ Rules per-prodi CSV  → {prodi_csv}")
        print(f"    ✓ Rules per-prodi XLSX → {prodi_xlsx}")

    if len(frequent_itemsets) > 0:
        freq_save = frequent_itemsets.copy()
        freq_save['itemsets_str'] = freq_save['itemsets'].apply(format_itemset)
        freq_csv = os.path.join(DATA_PROSES, 'frequent_itemsets.csv')
        freq_save[['itemsets_str', 'co_occurrence_count', 'support', 'length']].to_csv(
            freq_csv, index=False, encoding='utf-8-sig'
        )
        print(f"    ✓ Frequent Itemsets → {freq_csv}")

    # Simpan ringkasan metrik Apriori untuk laporan & dashboard dinamis
    summary_apriori = pd.DataFrame([{
        'total_sessions': n_total_sessions,
        'multi_copy_sessions_raw': n_raw_multi,
        'multi_title_sessions_unique': n_true_multi,
        'multi_title_pct': round(n_true_multi / n_total_sessions * 100, 2),
        'dup_copy_single_title_sessions': n_dup_copy_baskets,
        'unique_items_encoded': int(df_encoded.shape[1]),
        'frequent_itemsets_count': int(len(frequent_itemsets)),
        'global_rules_count': int(len(rules)),
        'global_min_count': MIN_COUNT_GLOBAL,
        'global_min_support': round(min_support_global, 6),
        'global_min_confidence': MIN_CONFIDENCE_GLOBAL,
        'global_max_lift': round(float(rules['lift'].max()), 2) if len(rules) > 0 else 0.0,
        ' global_min_lift_found': round(float(rules['lift'].min()), 2) if len(rules) > 0 else 0.0,
        'prodi_rules_count': int(len(df_prodi_rules)),
        'prodi_with_rules_count': int(df_prodi_rules['jurusan'].nunique()) if len(df_prodi_rules) > 0 else 0,
        'prodi_min_sessions': MIN_SESSIONS_PRODI,
        'prodi_min_count': MIN_COUNT_PRODI,
    }])
    summary_apriori.columns = [c.strip() for c in summary_apriori.columns]
    summary_apriori.to_csv(os.path.join(DATA_PROSES, 'ringkasan_apriori.csv'), index=False, encoding='utf-8-sig')

    # ==========================================================================
    # 9. VISUALISASI (SETELAH FILE CSV BARU TERSIMPAN DI DISK)
    # ==========================================================================
    if len(rules) > 0:
        print("\n[8] Membuat visualisasi Scatter Plot (Confidence vs Lift)...")
        fig, ax = plt.subplots(figsize=(12, 7))
        scatter = ax.scatter(
            rules['confidence'], rules['lift'],
            c=rules['support'], cmap='YlOrRd',
            s=rules['co_occurrence_count'] * 14, alpha=0.72,
            edgecolors='gray', linewidth=0.6
        )
        cbar = plt.colorbar(scatter, ax=ax, shrink=0.82)
        cbar.set_label('Support (Populasi Penuh N = 12.304 Sesi)', fontweight='bold')

        ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='Lift = 1 (independen)')
        ax.set_xlabel('Confidence P(B | A)', fontweight='bold', fontsize=12)
        ax.set_ylabel('Lift Ratio', fontweight='bold', fontsize=12)
        ax.set_title('Association Rules Global: Confidence vs Lift (Populasi Penuh)\n'
                     'UPA Perpustakaan UMRAH', fontweight='bold', fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.2)

        plt.tight_layout()
        path_scatter = os.path.join(VIZ_DIR, '05_scatter_confidence_vs_lift.png')
        plt.savefig(path_scatter)
        plt.close()
        print(f"    ✓ Tersimpan: {path_scatter}")

        print("\n[9] Membuat visualisasi Network Graph & Top Rules secara dinamis...")
        generate_association_visuals(rules_csv_path=csv_path, viz_dir=VIZ_DIR)

    print("\n[10] Membuat visualisasi distribusi judul unik per sesi transaksi...")
    buku_per_trans = [len(t) for t in transactions_all]
    fig, ax = plt.subplots(figsize=(10, 6))
    counts = pd.Series(buku_per_trans).value_counts().sort_index()
    ax.bar(counts.index, counts.values, color=COLORS[2], edgecolor='white', alpha=0.88)
    ax.set_xlabel('Jumlah Judul Buku Unik per Sesi Kunjungan', fontweight='bold')
    ax.set_ylabel('Frekuensi Sesi Transaksi', fontweight='bold')
    ax.set_title('Distribusi Jumlah Judul Buku Unik per Sesi Peminjaman\n'
                 'UPA Perpustakaan UMRAH', fontweight='bold')
    ax.grid(True, alpha=0.2, axis='y')
    for x_val, y_val in zip(counts.index, counts.values):
        ax.text(x_val, y_val + 80, f'{y_val:,}', ha='center', fontsize=9, fontweight='bold')
    plt.tight_layout()
    path_dist = os.path.join(VIZ_DIR, '07_distribusi_buku_per_transaksi.png')
    plt.savefig(path_dist)
    plt.close()
    print(f"    ✓ Tersimpan: {path_dist}")

    # ==========================================================================
    # 10. RINGKASAN
    # ==========================================================================
    print("\n" + "=" * 75)
    print("RINGKASAN HASIL ATURAN ASOSIASI (APRIORI)")
    print("=" * 75)
    print(f"  Total sesi kunjungan unik (N)     : {n_total_sessions:>10,}")
    print(f"  Sesi multi-judul unik (>=2 judul) : {n_true_multi:>10,} ({n_true_multi/n_total_sessions*100:.2f}%)")
    print(f"  Item unik (judul buku kanonik)    : {df_encoded.shape[1]:>10,}")
    print(f"  Frequent Itemsets Global          : {len(frequent_itemsets):>10}")
    print(f"  Association Rules Global (n>=10)  : {len(rules):>10}")
    print(f"  Association Rules Per-Prodi (n>=3): {len(df_prodi_rules):>10} ({df_prodi_rules['jurusan'].nunique()} prodi)")
    print(f"  Grafik tersimpan di: {VIZ_DIR}/")
    print("=" * 75)
    print("✅ Skrip 3 selesai. Lanjutkan ke Skrip 4 (Dashboard Streamlit).")
    print("=" * 75)


if __name__ == '__main__':
    main()
