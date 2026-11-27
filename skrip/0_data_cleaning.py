#!/usr/bin/env python3
"""
================================================================================
Skrip 0: Data Cleaning & Prapemrosesan Data Mentah (Reproducible Pipeline)
================================================================================
Proyek  : Analisis Pola Peminjaman Buku Berdasarkan Program Studi
Lokasi  : UPA Perpustakaan Universitas Maritim Raja Ali Haji (UMRAH)
================================================================================

Fungsi utama skrip ini:
1. Membaca data mentah secara langsung dari folder 'data mentah/':
   - Peminjaman-pengembalian pricavy.xlsx (22.016 baris transaksi anonim)
   - Kode fakultas dan jurusan.xlsx (tabel referensi pemetaan prodi -> fakultas)
2. Memfilter baris berjurusan 'Tidak Diketahui (...)' sambil TETAP MEMPERTAHANKAN
   seluruh transaksi sah dengan Kode Buku alfanumerik (mis. 707APBN3.9, 143PB3.1).
3. Menstandardisasi Kode Buku (string bersih, huruf kapital, tanpa titik akhir).
4. Memperbaiki typo & kapitalisasi label Program Studi ('ELOKTRO' -> 'Elektro',
   menyeragamkan prodi ALL-CAPS ke Title Case) serta memetakan kolom Fakultas
   (menangani duplikasi entri referensi 'Ilmu Pemerintahan' -> FISIP).
5. Menghapus duplikasi kunci transaksi (NIM, Kode Buku, Tanggal Peminjaman)
   dengan mempertahankan tanggal pengembalian terbaru.
6. Menormalisasi Judul Buku: konversi ke string, pembersihan karakter kontrol
   (\r, \n, \t, \xa0) & spasi ganda, koreksi typo ejaan terverifikasi, serta
   penyatuan variasi huruf besar/kecil dan tanda baca menjadi satu judul kanonik
   (case-insensitive canonicalization) untuk mencegah aturan asosiasi palsu.
7. Menstandardisasi tanggal (ISO YYYY-MM-DD), menghitung durasi asli, memeriksa
   durasi negatif/NaN secara defensif, serta menangani outlier durasi ekstrem
   (> 30 hari) dengan winsorization (capping 30 hari) sembari menyimpan kolom
   audit 'Durasi Asli' dan 'Outlier Durasi'.
8. Menyimpan luaran terverifikasi:
   - data proses/Data Cleaning.xlsx
   - data siap pakai/data siap mining.xlsx
   - data proses/laporan_audit_cleaning.csv

Jalankan:
  python skrip/0_data_cleaning.py
"""

import os
import re
import sys
import pandas as pd
import numpy as np

# ==============================================================================
# 1. KONFIGURASI PATH & PARAMETER
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_MENTAH = os.path.join(BASE_DIR, 'data mentah')
DATA_PROSES = os.path.join(BASE_DIR, 'data proses')
DATA_SIAP   = os.path.join(BASE_DIR, 'data siap pakai')

os.makedirs(DATA_PROSES, exist_ok=True)
os.makedirs(DATA_SIAP, exist_ok=True)

FILE_RAW  = os.path.join(DATA_MENTAH, 'Peminjaman-pengembalian pricavy.xlsx')
FILE_KODE = os.path.join(DATA_MENTAH, 'Kode fakultas dan jurusan.xlsx')

MAX_VALID_DURASI = 30  # Batas atas wajar durasi pinjam (hari); >30 hari di-winsorize

# Standardisasi typo & kapitalisasi nama Program Studi
JURUSAN_STANDARD_MAP = {
    'ELOKTRO': 'Elektro',
    'INFORMATIKA': 'Informatika',
    'PERKAPALAN': 'Perkapalan',
    'KIMIA': 'Kimia',
    'INDUSTRI': 'Industri',
    'MATEMATIKA': 'Matematika',
    'KEDOKTERAN': 'Kedokteran',
}

# Koreksi typo ejaan terverifikasi pada Judul Buku (batas kata eksplisit)
TITLE_TYPO_RULES = [
    (r'\bakuntasi\b', 'akuntansi'),
    (r'\bmenajemen\b', 'manajemen'),
    (r'\bmanajeman\b', 'manajemen'),
    (r'\bmangament\b', 'management'),
    (r'\baudiiting\b', 'auditing'),
    (r'\bkesantunana\b', 'kesantunan'),
    (r'\bmetodolgi\b', 'metodologi'),
    (r'\bbahasan indonesia\b', 'bahasa indonesia'),
]


# ==============================================================================
# 2. FUNGSI PEMBANTU PEMBERSIHAN TEKS
# ==============================================================================
def clean_whitespace(text: object) -> str:
    """Hilangkan karakter kontrol (\r, \n, \t, \xa0) dan rapikan spasi ganda."""
    s = re.sub(r'[\r\n\t\xa0]+', ' ', str(text))
    return re.sub(r'\s+', ' ', s).strip()


def clean_jurusan(text: object) -> str:
    """Rapikan nama jurusan dan koreksi typo/kapitalisasi yang tidak seragam."""
    s = clean_whitespace(text)
    return JURUSAN_STANDARD_MAP.get(s, s)


def replace_preserve_case(pattern: str, replacement: str, text: str) -> str:
    """Ganti pola regex dengan mempertahankan pola kapitalisasi kata asal."""
    def _repl(match: re.Match) -> str:
        orig = match.group(0)
        if orig.isupper():
            return replacement.upper()
        if orig[0].isupper():
            return replacement[0].upper() + replacement[1:]
        return replacement

    return re.sub(pattern, _repl, text, flags=re.IGNORECASE)


def basic_clean_title(text: object) -> str:
    """Pembersihan dasar judul buku: string, spasi, tanda hubung, dan typo."""
    s = clean_whitespace(text)
    # Hapus tanda baca menggantung di akhir judul
    s = re.sub(r'[.,:;]+$', '', s).strip()
    # Rapikan spasi asimetris di sekitar tanda hubung (mis. 'perundang- undangan')
    s = re.sub(r'(?<=\w)-\s+(?=\w)', '-', s)
    s = re.sub(r'(?<=\w)\s+-(?=\w)', '-', s)
    for pat, repl in TITLE_TYPO_RULES:
        s = replace_preserve_case(pat, repl, s)
    return s


def canonical_title_key(cleaned_title: str) -> str:
    """Kunci kanonik huruf kecil untuk menyatukan variasi kapitalisasi & tanda baca."""
    k = cleaned_title.lower()
    k = re.sub(r'[:;,\-–—]+', ' ', k)
    k = re.sub(r'\s+', ' ', k).strip()
    return k


def pick_canonical_display_title(series: pd.Series) -> str:
    """Pilih judul tampil kanonik paling konsisten dari kelompok judul identik."""
    vc = series.value_counts()
    # Prioritaskan variasi campuran (bukan seluruhnya kapital / seluruhnya kecil)
    mixed = [t for t in vc.index if not t.isupper() and not t.islower()]
    if mixed:
        return mixed[0]
    best = vc.index[0]
    if best.islower():
        return best[0].upper() + best[1:] if len(best) > 1 else best.upper()
    return best


# ==============================================================================
# 3. EKSEKUSI PIPELINE DATA CLEANING
# ==============================================================================
def main() -> None:
    print("=" * 78)
    print("SKRIP 0: DATA CLEANING & PRAPEMROSESAN DATA MENTAH (REPRODUCIBLE)")
    print("Proyek: Analisis Pola Peminjaman Buku — UPA Perpustakaan UMRAH")
    print("=" * 78)

    if not os.path.exists(FILE_RAW):
        print(f"    ✗ File data mentah tidak ditemukan: {FILE_RAW}")
        sys.exit(1)
    if not os.path.exists(FILE_KODE):
        print(f"    ✗ File referensi fakultas tidak ditemukan: {FILE_KODE}")
        sys.exit(1)

    audit_log = []

    def log_step(tahap: str, metrik: str, nilai: object, catatan: str = "") -> None:
        audit_log.append({
            'tahap': tahap,
            'metrik': metrik,
            'nilai': str(nilai),
            'catatan': catatan,
        })

    # ------------------------------------------------------------------
    # [1] MUAT DATA MENTAH
    # ------------------------------------------------------------------
    print(f"\n[1] Memuat data mentah...")
    df_raw = pd.read_excel(FILE_RAW)
    df_kode = pd.read_excel(FILE_KODE)
    df_raw.columns = df_raw.columns.str.strip()
    df_kode.columns = df_kode.columns.str.strip()

    n_raw = len(df_raw)
    print(f"    ✓ Data transaksi mentah : {n_raw:,} baris × {len(df_raw.columns)} kolom")
    print(f"    ✓ Referensi prodi-fak   : {len(df_kode):,} baris × {len(df_kode.columns)} kolom")
    log_step('1_Muat_Data', 'baris_mentah', n_raw, 'Peminjaman-pengembalian pricavy.xlsx')
    log_step('1_Muat_Data', 'missing_value_mentah', int(df_raw.isna().sum().sum()), 'Total sel NaN pada data mentah')

    # ------------------------------------------------------------------
    # [2] FILTER JURUSAN 'TIDAK DIKETAHUI' & STANDARDISASI LABEL PRODI
    # ------------------------------------------------------------------
    print("\n[2] Memfilter jurusan tidak valid & menstandardisasi label Program Studi...")
    jur_raw_clean = df_raw['Jurusan'].apply(clean_whitespace)
    mask_unknown = jur_raw_clean.str.startswith('Tidak Diketahui')
    n_unknown = int(mask_unknown.sum())

    df = df_raw.loc[~mask_unknown].copy()
    print(f"    ✓ Baris 'Tidak Diketahui (...)' dibuang : {n_unknown:,} baris")
    print(f"    ✓ Baris dengan Program Studi valid      : {len(df):,} baris")
    log_step('2_Filter_Jurusan', 'baris_tidak_diketahui_dibuang', n_unknown,
             'Kode NIM tidak terpetakan ke program studi aktif')

    # Hitung berapa baris yang diubah ejaan/kapitalisasi jurusannya
    jur_before = df['Jurusan'].apply(clean_whitespace)
    df['Jurusan'] = jur_before.apply(clean_jurusan)
    n_jur_fixed = int((jur_before != df['Jurusan']).sum())
    n_eloktro = int((jur_before == 'ELOKTRO').sum())
    print(f"    ✓ Label Jurusan distandardisasi         : {n_jur_fixed:,} baris "
          f"(termasuk perbaikan typo 'ELOKTRO' -> 'Elektro': {n_eloktro} baris)")
    log_step('2_Filter_Jurusan', 'baris_label_jurusan_distandardisasi', n_jur_fixed,
             f"Termasuk ELOKTRO->Elektro ({n_eloktro} baris) & penyelarasan kapitalisasi ALL-CAPS")

    # ------------------------------------------------------------------
    # [3] PEMETAAN KOLOM FAKULTAS DARI REFERENSI RESMI
    # ------------------------------------------------------------------
    print("\n[3] Memetakan Program Studi ke Fakultas dari tabel referensi...")
    df_kode['jur_clean'] = df_kode['JURUSAN/PRODI'].apply(clean_jurusan)
    df_kode['fak_clean'] = df_kode['FAKULTAS'].apply(clean_whitespace).str.upper()

    # Deteksi duplikasi pada tabel referensi (mis. Ilmu Pemerintahan di FISIP & KEDOKTERAN)
    dup_ref = df_kode[df_kode.duplicated(subset=['jur_clean'], keep=False)]
    if len(dup_ref) > 0:
        dup_names = sorted(dup_ref['jur_clean'].unique().tolist())
        print(f"    ⚠ Duplikasi referensi prodi terdeteksi ({dup_names}) -> gunakan entri pertama (FISIP).")
        log_step('3_Mapping_Fakultas', 'duplikasi_referensi_prodi', ', '.join(dup_names),
                 'Ilmu Pemerintahan dipetakan ke FISIP (entri XX0501), mengabaikan duplikat XX0602')

    df_kode_dedup = df_kode.drop_duplicates(subset=['jur_clean'], keep='first')
    fak_map = dict(zip(df_kode_dedup['jur_clean'], df_kode_dedup['fak_clean']))
    df['Fakultas'] = df['Jurusan'].map(fak_map)

    n_unmapped = int(df['Fakultas'].isna().sum())
    if n_unmapped > 0:
        unmapped_jurs = sorted(df.loc[df['Fakultas'].isna(), 'Jurusan'].unique().tolist())
        print(f"    ✗ Terdapat {n_unmapped} baris gagal dipetakan ke Fakultas: {unmapped_jurs}")
        sys.exit(1)

    print(f"    ✓ Seluruh {len(df):,} baris berhasil dipetakan ke {df['Fakultas'].nunique()} Fakultas "
          f"dan {df['Jurusan'].nunique()} Program Studi.")
    log_step('3_Mapping_Fakultas', 'jumlah_prodi_unik', int(df['Jurusan'].nunique()), 'Seluruh prodi terpetakan')
    log_step('3_Mapping_Fakultas', 'jumlah_fakultas_unik', int(df['Fakultas'].nunique()),
             ', '.join(sorted(df['Fakultas'].unique().tolist())))

    # ------------------------------------------------------------------
    # [4] STANDARDISASI KODE BUKU (MEMPERTAHANKAN KODE ALFANUMERIK)
    # ------------------------------------------------------------------
    print("\n[4] Menstandardisasi Kode Buku (mempertahankan kode alfanumerik)...")
    kb_raw = df['Kode Buku'].astype(str)
    n_alnum_kb = int(kb_raw.str.contains(r'[A-Za-z]', regex=True).sum())
    kb_uniq_before = int(kb_raw.nunique())

    df['Kode Buku'] = (
        kb_raw
        .apply(clean_whitespace)
        .str.rstrip('.')
        .str.upper()
    )
    kb_uniq_after = int(df['Kode Buku'].nunique())

    print(f"    ✓ Transaksi berkode buku alfanumerik DIPERTAHANKAN : {n_alnum_kb:,} baris")
    print(f"    ✓ Kode Buku unik: {kb_uniq_before:,} -> {kb_uniq_after:,} (penyatuan huruf besar/kecil & titik akhir)")
    log_step('4_Kode_Buku', 'transaksi_kode_alfanumerik_dipertahankan', n_alnum_kb,
             'Sebelumnya terbuang pada pembersihan manual')
    log_step('4_Kode_Buku', 'kode_buku_unik_setelah_cleaning', kb_uniq_after,
             f'Dari {kb_uniq_before} kode mentah')

    # Standardisasi Nama & NIM (pastikan bersih dari spasi tersembunyi)
    df['Nama'] = df['Nama'].apply(clean_whitespace)
    df['NIM'] = df['NIM'].apply(clean_whitespace)

    # Verifikasi privasi (Privacy-Preserving Guard: pastikan 100% teranonim, 0 PII mentah)
    n_unmasked_nama = int((~df['Nama'].str.match(r'^NM\d+$')).sum())
    n_unmasked_nim = int((~df['NIM'].str.match(r'^NIM\d+$')).sum())
    if n_unmasked_nama > 0 or n_unmasked_nim > 0:
        print(f"    ✗ PELANGGARAN PRIVASI: ditemukan PII belum teranonim "
              f"(Nama={n_unmasked_nama}, NIM={n_unmasked_nim})!")
        sys.exit(1)
    print("    ✓ Verifikasi privasi (PII Guard): 100% Nama (NMxxxx) & NIM (NIMxxxx) teranonim.")
    log_step('4_Privasi_PII', 'pii_tidak_teranonim', 0,
             'Seluruh Nama cocok ^NM\\d+$ dan NIM cocok ^NIM\\d+$')

    # ------------------------------------------------------------------
    # [5] PARSING TANGGAL & DEDUPLIKASI KUNCI TRANSAKSI
    # ------------------------------------------------------------------
    print("\n[5] Menstandardisasi tanggal & memeriksa duplikasi transaksi...")
    tp = pd.to_datetime(df['Tanggal Peminjaman'], errors='coerce')
    tk = pd.to_datetime(df['Tanggal Pengembalian'], errors='coerce')
    n_invalid_dates = int(tp.isna().sum() + tk.isna().sum())
    if n_invalid_dates > 0:
        print(f"    ⚠ Ditemukan {n_invalid_dates} tanggal tidak valid -> baris dibuang.")
        valid_date_mask = tp.notna() & tk.notna()
        df = df.loc[valid_date_mask].copy()
        tp = tp.loc[valid_date_mask]
        tk = tk.loc[valid_date_mask]
    else:
        print("    ✓ Seluruh tanggal peminjaman & pengembalian valid (0 NaT).")

    df['Tanggal Peminjaman'] = tp.dt.strftime('%Y-%m-%d')
    df['Tanggal Pengembalian'] = tk.dt.strftime('%Y-%m-%d')

    # Hapus duplikasi pada (NIM, Kode Buku, Tanggal Peminjaman) -> pertahankan Tgl Pengembalian terbaru
    n_before_dedup = len(df)
    df = (
        df.sort_values(['Tanggal Peminjaman', 'Tanggal Pengembalian'])
        .drop_duplicates(subset=['NIM', 'Kode Buku', 'Tanggal Peminjaman'], keep='last')
        .sort_index()
        .reset_index(drop=True)
    )
    n_dup_removed = n_before_dedup - len(df)
    print(f"    ✓ Duplikasi (NIM, Kode Buku, Tgl Pinjam) dihapus : {n_dup_removed:,} baris")
    log_step('5_Tanggal_Duplikasi', 'tanggal_tidak_valid', n_invalid_dates, 'Format ISO YYYY-MM-DD')
    log_step('5_Tanggal_Duplikasi', 'duplikasi_transaksi_dihapus', n_dup_removed,
             'Kunci (NIM, Kode Buku, Tanggal Peminjaman), mempertahankan tanggal kembali terbaru')

    # ------------------------------------------------------------------
    # [6] NORMALISASI JUDUL BUKU (CASE, WHITESPACE, TANDA BACA, TYPO)
    # ------------------------------------------------------------------
    print("\n[6] Menormalisasi Judul Buku (case-insensitive & koreksi typo)...")
    judul_raw_str = df['Judul Buku'].astype(str)
    n_non_str = int((~df['Judul Buku'].apply(lambda x: isinstance(x, str))).sum())
    n_ctrl_ws = int(judul_raw_str.str.contains(r'[\r\n\t\xa0]|\s{2,}', regex=True).sum())
    n_uniq_raw = int(judul_raw_str.nunique())

    judul_basic = df['Judul Buku'].apply(basic_clean_title)
    judul_key = judul_basic.apply(canonical_title_key)

    canon_map = (
        pd.DataFrame({'key': judul_key, 'basic': judul_basic})
        .groupby('key')['basic']
        .apply(pick_canonical_display_title)
        .to_dict()
    )
    df['Judul Buku'] = judul_key.map(canon_map)

    n_uniq_clean = int(df['Judul Buku'].nunique())
    n_uniq_clean_lower = int(df['Judul Buku'].str.lower().nunique())
    n_rows_changed = int((judul_raw_str != df['Judul Buku']).sum())

    print(f"    ✓ Judul non-string dikonversi (mis. '1890') : {n_non_str} baris")
    print(f"    ✓ Judul dengan spasi ganda/newline/tab      : {n_ctrl_ws} baris")
    print(f"    ✓ Total baris judul diseragamkan            : {n_rows_changed:,} baris")
    print(f"    ✓ Judul unik: {n_uniq_raw:,} -> {n_uniq_clean:,} "
          f"(selisih {n_uniq_raw - n_uniq_clean} variasi duplikat disatukan)")
    print(f"    ✓ Verifikasi case-consistency: unique exact ({n_uniq_clean:,}) == "
          f"unique lower ({n_uniq_clean_lower:,})")
    assert n_uniq_clean == n_uniq_clean_lower, "Masih ada duplikat kapitalisasi pada Judul Buku!"

    log_step('6_Normalisasi_Judul', 'judul_unik_sebelum', n_uniq_raw, 'Sebelum normalisasi teks')
    log_step('6_Normalisasi_Judul', 'judul_unik_sesudah', n_uniq_clean,
             f'{n_uniq_raw - n_uniq_clean} variasi kapitalisasi/tanda baca/typo disatukan')
    log_step('6_Normalisasi_Judul', 'baris_judul_diseragamkan', n_rows_changed,
             f'Termasuk {n_non_str} judul non-string dan {n_ctrl_ws} baris kontrol/spasi ganda')

    # ------------------------------------------------------------------
    # [7] PERHITUNGAN DURASI & PENANGANAN OUTLIER EKSTREM
    # ------------------------------------------------------------------
    print(f"\n[7] Menghitung durasi peminjaman & menangani outlier (> {MAX_VALID_DURASI} hari)...")
    tp_clean = pd.to_datetime(df['Tanggal Peminjaman'])
    tk_clean = pd.to_datetime(df['Tanggal Pengembalian'])
    dur_asli = (tk_clean - tp_clean).dt.days

    n_neg = int((dur_asli < 0).sum())
    n_zero = int((dur_asli == 0).sum())
    n_outlier = int((dur_asli > MAX_VALID_DURASI).sum())

    # Imputasi defensif bila ada durasi negatif/NaN -> median durasi valid
    valid_dur = dur_asli[(dur_asli >= 0) & (dur_asli <= MAX_VALID_DURASI)]
    median_dur = int(valid_dur.median())

    dur_bersih = dur_asli.copy()
    if n_neg > 0:
        dur_bersih = dur_bersih.mask(dur_bersih < 0, median_dur)
    # Winsorization / capping untuk outlier ekstrem (> 30 hari)
    dur_bersih = dur_bersih.clip(lower=0, upper=MAX_VALID_DURASI)

    df['Durasi Asli'] = dur_asli.astype(int)
    df['Durasi Hari'] = dur_bersih.astype(int)
    df['Outlier Durasi'] = (dur_asli > MAX_VALID_DURASI)

    print(f"    ✓ Durasi negatif (< 0 hari)    : {n_neg} baris (imputasi defensif median={median_dur} hari)")
    print(f"    ✓ Durasi 0 hari (kembali sama) : {n_zero} baris (dipertahankan)")
    print(f"    ✓ Outlier ekstrem (> {MAX_VALID_DURASI} hari) : {n_outlier} baris "
          f"(maks asli={int(dur_asli.max())} hari -> di-winsorize ke {MAX_VALID_DURASI} hari)")
    print(f"    ✓ Rata-rata durasi: asli={dur_asli.mean():.2f} hari -> bersih={dur_bersih.mean():.2f} hari")

    log_step('7_Durasi_Outlier', 'durasi_negatif', n_neg, '0 pada data aktual; guard defensif aktif')
    log_step('7_Durasi_Outlier', 'durasi_nol_hari', n_zero, 'Pengembalian di hari yang sama (sah)')
    log_step('7_Durasi_Outlier', 'outlier_durasi_diwinsorize', n_outlier,
             f'Durasi > {MAX_VALID_DURASI} hari (maks {int(dur_asli.max())} hari) di-cap ke {MAX_VALID_DURASI} hari')
    log_step('7_Durasi_Outlier', 'rata_durasi_asli_hari', f'{dur_asli.mean():.4f}', 'Sebelum winsorization')
    log_step('7_Durasi_Outlier', 'rata_durasi_bersih_hari', f'{dur_bersih.mean():.4f}', 'Sesudah winsorization')

    # ------------------------------------------------------------------
    # [8] SIMPAN LUARAN DATA CLEANING & DATA SIAP MINING
    # ------------------------------------------------------------------
    print("\n[8] Menyimpan dataset bersih & log audit...")

    cols_cleaning = [
        'Nama', 'NIM', 'Kode Buku', 'Judul Buku',
        'Tanggal Peminjaman', 'Tanggal Pengembalian', 'Jurusan'
    ]
    cols_ready = cols_cleaning + ['Fakultas', 'Durasi Hari', 'Durasi Asli', 'Outlier Durasi']

    path_cleaning = os.path.join(DATA_PROSES, 'Data Cleaning.xlsx')
    path_ready    = os.path.join(DATA_SIAP, 'data siap mining.xlsx')
    path_audit    = os.path.join(DATA_PROSES, 'laporan_audit_cleaning.csv')

    df[cols_cleaning].to_excel(path_cleaning, index=False, sheet_name='Data Cleaning', engine='openpyxl')
    df[cols_ready].to_excel(path_ready, index=False, sheet_name='Sheet1', engine='openpyxl')

    log_step('8_Hasil_Akhir', 'baris_siap_mining', len(df), 'data siap pakai/data siap mining.xlsx')
    log_step('8_Hasil_Akhir', 'mahasiswa_unik', int(df['NIM'].nunique()), 'Identitas tetap teranonim (NM/NIM)')
    pd.DataFrame(audit_log).to_csv(path_audit, index=False, encoding='utf-8-sig')

    print(f"    ✓ Data Cleaning    -> {path_cleaning} ({len(df):,} baris × {len(cols_cleaning)} kolom)")
    print(f"    ✓ Data Siap Mining -> {path_ready} ({len(df):,} baris × {len(cols_ready)} kolom)")
    print(f"    ✓ Audit Cleaning   -> {path_audit}")

    # ------------------------------------------------------------------
    # [9] RINGKASAN AKHIR
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("RINGKASAN DATA CLEANING")
    print("=" * 78)
    print(f"  Baris data mentah                   : {n_raw:>10,}")
    print(f"  Dibuang ('Tidak Diketahui (...)')   : {n_unknown:>10,}")
    print(f"  Dibuang (duplikat kunci transaksi)  : {n_dup_removed:>10,}")
    print(f"  Kode buku alfanumerik dipertahankan : {n_alnum_kb:>10,}")
    print(f"  Baris akhir siap mining             : {len(df):>10,}")
    print(f"  Mahasiswa unik                      : {df['NIM'].nunique():>10,}")
    print(f"  Judul buku unik (kanonik)           : {df['Judul Buku'].nunique():>10,}")
    print(f"  Program Studi / Fakultas            : {df['Jurusan'].nunique():>4} prodi / {df['Fakultas'].nunique()} fakultas")
    print("=" * 78)
    print("✅ Skrip 0 selesai. Lanjutkan ke Skrip 1 (Feature Engineering).")
    print("=" * 78)


if __name__ == '__main__':
    main()
