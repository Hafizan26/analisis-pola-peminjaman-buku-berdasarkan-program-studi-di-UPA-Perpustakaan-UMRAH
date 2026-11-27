#!/usr/bin/env python3
"""
================================================================================
Skrip 1: Feature Engineering & Agregasi Data per Program Studi
================================================================================
Proyek  : Analisis Pola Peminjaman Buku Berdasarkan Program Studi
Lokasi  : UPA Perpustakaan Universitas Maritim Raja Ali Haji (UMRAH)
================================================================================

Fungsi utama skrip ini:
1. Memuat dataset siap mining (data siap pakai/data siap mining.xlsx) hasil Skrip 0.
2. Memverifikasi normalisasi teks (judul_buku, jurusan, kode_buku) dan membuat kolom judul_norm.
3. Menghitung/memverifikasi durasi peminjaman (hari) dengan penanganan defensif nilai
   negatif/NaN serta winsorization outlier ekstrem (> 30 hari -> 30 hari), plus fitur waktu.
4. Menghitung fitur agregasi per Program Studi:
   - Total transaksi peminjaman
   - Jumlah peminjam unik (mahasiswa)
   - Rata-rata buku dipinjam per transaksi per mahasiswa
   - Rata-rata durasi peminjaman (hari)
   - Jumlah judul buku unik yang dipinjam
   - Keberagaman koleksi (rasio judul unik / total transaksi)
5. Menghitung fitur agregasi per Mahasiswa (untuk analisis granular).
6. Menghitung fitur agregasi per Fakultas.
7. Menyimpan hasil ke folder 'data proses/' dalam format CSV dan XLSX.

Prasyarat:
  Jalankan skrip/0_data_cleaning.py terlebih dahulu.

Jalankan:
  python skrip/1_feature_engineering.py
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime

# ==============================================================================
# 1. KONFIGURASI PATH
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_SIAP   = os.path.join(BASE_DIR, 'data siap pakai')
DATA_PROSES = os.path.join(BASE_DIR, 'data proses')

os.makedirs(DATA_PROSES, exist_ok=True)

print("=" * 75)
print("SKRIP 1: FEATURE ENGINEERING & AGREGASI DATA PER PROGRAM STUDI")
print("Proyek: Analisis Pola Peminjaman Buku — UPA Perpustakaan UMRAH")
print("=" * 75)

# ==============================================================================
# 2. MUAT DATASET UTAMA (HASIL SKRIP 0: DATA CLEANING)
# ==============================================================================
file_dataset = os.path.join(DATA_SIAP, 'data siap mining.xlsx')
print(f"\n[1] Memuat dataset siap mining: {file_dataset}...")
if not os.path.exists(file_dataset):
    print("    ✗ File tidak ditemukan. Jalankan skrip/0_data_cleaning.py terlebih dahulu.")
    sys.exit(1)

df = pd.read_excel(file_dataset, dtype={'Kode Buku': str, 'Judul Buku': str})
print(f"    ✓ Berhasil dimuat: {len(df):,} baris × {len(df.columns)} kolom")
print(f"    Kolom awal: {list(df.columns)}")

# Standardisasi nama kolom
df.columns = df.columns.str.strip()
col_map = {
    'Nama': 'nama',
    'NIM': 'nim',
    'Kode Buku': 'kode_buku',
    'Judul Buku': 'judul_buku',
    'Tanggal Peminjaman': 'tgl_pinjam',
    'Tanggal Pengembalian': 'tgl_kembali',
    'Jurusan': 'jurusan',
    'Fakultas': 'fakultas',
    'Durasi Hari': 'durasi_hari',
    'Durasi Asli': 'durasi_hari_asli',
    'Outlier Durasi': 'is_outlier_durasi',
}
df = df.rename(columns=col_map)

# Pastikan tipe string bersih & bentuk kolom judul terstandarisasi (case-insensitive)
for col_str in ['nama', 'nim', 'kode_buku', 'judul_buku', 'jurusan', 'fakultas']:
    df[col_str] = df[col_str].astype(str).str.replace(r'\s+', ' ', regex=True).str.strip()
df['judul_norm'] = df['judul_buku'].str.lower()

print(f"    ✓ Kolom 'fakultas' berhasil dibaca langsung dari dataset utama.")
print(f"    ✓ Terdistribusi di {df['fakultas'].nunique()} Fakultas: {sorted(df['fakultas'].unique())}")

# ==============================================================================
# 3. PREPROCESSING TANGGAL, DURASI & OUTLIER (WINSORIZATION)
# ==============================================================================
MAX_VALID_DURASI = 30  # Selaras dengan Skrip 0 (capping outlier ekstrem > 30 hari)

print("\n[2] Menghitung & memverifikasi durasi peminjaman...")
df['tgl_pinjam'] = pd.to_datetime(df['tgl_pinjam'], errors='coerce')
df['tgl_kembali'] = pd.to_datetime(df['tgl_kembali'], errors='coerce')
df['durasi_hari_asli'] = (df['tgl_kembali'] - df['tgl_pinjam']).dt.days

# Tangani durasi negatif atau NaN secara defensif
invalid_durasi = df['durasi_hari_asli'].isna() | (df['durasi_hari_asli'] < 0)
valid_for_median = (~invalid_durasi) & (df['durasi_hari_asli'] <= MAX_VALID_DURASI)
median_durasi = df.loc[valid_for_median, 'durasi_hari_asli'].median()

df['durasi_hari'] = df['durasi_hari_asli'].copy()
if invalid_durasi.sum() > 0:
    print(f"    ⚠ Ditemukan {invalid_durasi.sum()} baris dengan durasi tidak valid → diisi median ({median_durasi:.0f} hari).")
    df.loc[invalid_durasi, 'durasi_hari'] = median_durasi

# Tangani outlier durasi ekstrem (> 30 hari) dengan winsorization
df['is_outlier_durasi'] = df['durasi_hari_asli'] > MAX_VALID_DURASI
n_outlier_dur = int(df['is_outlier_durasi'].sum())
if n_outlier_dur > 0:
    print(f"    ⚠ Ditemukan {n_outlier_dur} baris outlier durasi (> {MAX_VALID_DURASI} hari, "
          f"maks={df['durasi_hari_asli'].max():.0f} hari) → di-winsorize ke {MAX_VALID_DURASI} hari.")
df['durasi_hari'] = df['durasi_hari'].clip(lower=0, upper=MAX_VALID_DURASI)

# Tambahkan fitur waktu
df['bulan_pinjam'] = df['tgl_pinjam'].dt.month
df['hari_pinjam'] = df['tgl_pinjam'].dt.day_name()

print(f"    ✓ Durasi peminjaman bersih: min={df['durasi_hari'].min():.0f}, "
      f"max={df['durasi_hari'].max():.0f}, rata-rata={df['durasi_hari'].mean():.2f} hari")

# ==============================================================================
# 4. AGREGASI PER PROGRAM STUDI (LEVEL JURUSAN)
# ==============================================================================
print("\n[3] Menghitung fitur agregasi per Program Studi...")

agg_prodi = df.groupby('jurusan').agg(
    fakultas=('fakultas', 'first'),
    total_transaksi=('nim', 'count'),
    jumlah_peminjam=('nim', 'nunique'),
    jumlah_judul_unik=('judul_buku', 'nunique'),
    rata_durasi_hari=('durasi_hari', 'mean'),
    median_durasi_hari=('durasi_hari', 'median'),
    std_durasi_hari=('durasi_hari', 'std'),
    min_durasi=('durasi_hari', 'min'),
    max_durasi=('durasi_hari', 'max'),
).reset_index()

# Fitur turunan
agg_prodi['rata_buku_per_peminjam'] = (
    agg_prodi['total_transaksi'] / agg_prodi['jumlah_peminjam']
).round(2)
agg_prodi['keberagaman_koleksi'] = (
    agg_prodi['jumlah_judul_unik'] / agg_prodi['total_transaksi']
).round(4)

# Urutkan berdasarkan total transaksi
agg_prodi = agg_prodi.sort_values('total_transaksi', ascending=False).reset_index(drop=True)

print(f"    ✓ Berhasil dihitung: {len(agg_prodi)} Program Studi")
print(f"\n    {'='*70}")
print(f"    {'Program Studi':<35} {'Fak':>5} {'Trans':>7} {'Mhs':>5} "
      f"{'Buku':>6} {'Dur(hr)':>8} {'Buku/Mhs':>9}")
print(f"    {'='*70}")
for _, r in agg_prodi.iterrows():
    print(f"    {r['jurusan']:<35} {r['fakultas']:>5} {r['total_transaksi']:>7,} "
          f"{r['jumlah_peminjam']:>5} {r['jumlah_judul_unik']:>6} "
          f"{r['rata_durasi_hari']:>8.1f} {r['rata_buku_per_peminjam']:>9.1f}")

# ==============================================================================
# 6. AGREGASI PER MAHASISWA (LEVEL NIM)
# ==============================================================================
print("\n[5] Menghitung fitur agregasi per Mahasiswa...")

agg_mhs = df.groupby(['nim', 'nama']).agg(
    jurusan=('jurusan', 'first'),
    fakultas=('fakultas', 'first'),
    total_peminjaman=('kode_buku', 'count'),
    jumlah_judul_unik=('judul_buku', 'nunique'),
    rata_durasi=('durasi_hari', 'mean'),
    jumlah_kunjungan=('tgl_pinjam', 'nunique'),
).reset_index()

# Rata-rata buku per kunjungan
agg_mhs['buku_per_kunjungan'] = (
    agg_mhs['total_peminjaman'] / agg_mhs['jumlah_kunjungan']
).round(2)

agg_mhs = agg_mhs.sort_values('total_peminjaman', ascending=False).reset_index(drop=True)

print(f"    ✓ Berhasil dihitung: {len(agg_mhs):,} mahasiswa unik")
print(f"    Top 10 Peminjam Teraktif:")
for _, r in agg_mhs.head(10).iterrows():
    print(f"      - {r['nama']:<20} ({r['jurusan']:<25}) "
          f"→ {r['total_peminjaman']:>4} buku, {r['jumlah_kunjungan']:>3} kunjungan")

# ==============================================================================
# 7. AGREGASI PER FAKULTAS
# ==============================================================================
print("\n[6] Menghitung fitur agregasi per Fakultas...")

agg_fak = df.groupby('fakultas').agg(
    total_transaksi=('nim', 'count'),
    jumlah_prodi=('jurusan', 'nunique'),
    jumlah_peminjam=('nim', 'nunique'),
    jumlah_judul_unik=('judul_buku', 'nunique'),
    rata_durasi_hari=('durasi_hari', 'mean'),
).reset_index()

agg_fak['rata_buku_per_peminjam'] = (
    agg_fak['total_transaksi'] / agg_fak['jumlah_peminjam']
).round(2)

agg_fak = agg_fak.sort_values('total_transaksi', ascending=False).reset_index(drop=True)
print(f"    ✓ Berhasil dihitung: {len(agg_fak)} Fakultas")
for _, r in agg_fak.iterrows():
    print(f"      - {r['fakultas']:<15} → {r['total_transaksi']:>6,} transaksi, "
          f"{r['jumlah_peminjam']:>5} mhs, {r['jumlah_prodi']} prodi")

# ==============================================================================
# 8. SIMPAN HASIL
# ==============================================================================
print("\n[7] Menyimpan hasil ke folder 'data proses/'...")

# Dataset utama yang telah diperkaya
enriched_path = os.path.join(DATA_PROSES, 'dataset_enriched.csv')
df.to_csv(enriched_path, index=False, encoding='utf-8-sig')
print(f"    ✓ Dataset diperkaya  → {enriched_path}")

# Agregasi per prodi
prodi_csv = os.path.join(DATA_PROSES, 'agregasi_per_prodi.csv')
prodi_xlsx = os.path.join(DATA_PROSES, 'agregasi_per_prodi.xlsx')
agg_prodi.to_csv(prodi_csv, index=False, encoding='utf-8-sig')
agg_prodi.to_excel(prodi_xlsx, index=False, engine='openpyxl')
print(f"    ✓ Agregasi per prodi → {prodi_csv}")

# Agregasi per mahasiswa
mhs_csv = os.path.join(DATA_PROSES, 'agregasi_per_mahasiswa.csv')
mhs_xlsx = os.path.join(DATA_PROSES, 'agregasi_per_mahasiswa.xlsx')
agg_mhs.to_csv(mhs_csv, index=False, encoding='utf-8-sig')
agg_mhs.to_excel(mhs_xlsx, index=False, engine='openpyxl')
print(f"    ✓ Agregasi per mhs   → {mhs_csv}")

# Agregasi per fakultas
fak_csv = os.path.join(DATA_PROSES, 'agregasi_per_fakultas.csv')
agg_fak.to_csv(fak_csv, index=False, encoding='utf-8-sig')
print(f"    ✓ Agregasi per fak   → {fak_csv}")

# ==============================================================================
# 9. RINGKASAN STATISTIK
# ==============================================================================
print("\n" + "=" * 75)
print("RINGKASAN STATISTIK DATASET PERPUSTAKAAN UMRAH")
print("=" * 75)
print(f"  Total transaksi peminjaman     : {len(df):>10,}")
print(f"  Periode data                   : {df['tgl_pinjam'].min().strftime('%d %B %Y')} – "
      f"{df['tgl_pinjam'].max().strftime('%d %B %Y')}")
print(f"  Jumlah mahasiswa unik          : {df['nim'].nunique():>10,}")
print(f"  Jumlah judul buku unik         : {df['judul_buku'].nunique():>10,}")
print(f"  Jumlah program studi           : {df['jurusan'].nunique():>10}")
print(f"  Jumlah fakultas                : {df['fakultas'].nunique():>10}")
print(f"  Rata-rata durasi peminjaman    : {df['durasi_hari'].mean():>10.1f} hari")
print(f"  Rata-rata buku per mahasiswa   : {len(df)/df['nim'].nunique():>10.1f}")
print("=" * 75)
print("✅ Skrip 1 selesai. Lanjutkan ke Skrip 2 (K-Means Clustering).")
print("=" * 75)
