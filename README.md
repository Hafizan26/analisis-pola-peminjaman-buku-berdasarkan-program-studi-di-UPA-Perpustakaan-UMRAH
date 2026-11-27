# 📚 Analisis Pola Peminjaman Buku Berdasarkan Program Studi
### UPA Perpustakaan Universitas Maritim Raja Ali Haji (UMRAH)

Proyek Penambangan Data (*Data Mining*) untuk menganalisis perilaku peminjaman buku mahasiswa, segmentasi program studi, dan pola asosiasi peminjaman bersama antar buku di UPA Perpustakaan UMRAH.

---

## 👥 Anggota Tim

| NIM | Nama Lengkap | Peran |
| :--- | :--- | :--- |
| `2401020104` | **Hafizan Ziqkry Hartono** | **Ketua** |
| `2401020125` | Muhammad Fatilah Ilmi | Anggota |
| `2401020103` | Muhammad Abthal Antasena | Anggota |
| `2401020115` | Muhammad Faiz Arrahman | Anggota |
| `2401020165` | Adhie Mulia Sembiring | Anggota |

---

## 📂 Struktur Direktori Proyek

```text
D:\data maining (2)\
├── data mentah/          # Data mentah perpustakaan & referensi kode prodi
│   ├── Kode fakultas dan jurusan.xlsx
│   └── Peminjaman-pengembalian pricavy.xlsx
├── data proses/          # Dataset hasil cleaning, feature engineering, clustering & asosiasi
│   ├── Data Cleaning.xlsx               # 19.338 transaksi bersih hasil Skrip 0 (100% teranonim)
│   ├── laporan_audit_cleaning.csv       # Log audit prapemrosesan data mentah -> siap mining
│   ├── dataset_enriched.csv             # 19.338 transaksi diperkaya durasi bersih & fakultas
│   ├── agregasi_per_prodi.csv / .xlsx   # Agregasi fitur per prodi (28 prodi)
│   ├── agregasi_per_mahasiswa.csv       # Profil peminjaman per mahasiswa (2.830 mhs)
│   ├── agregasi_per_fakultas.csv        # Ringkasan per fakultas (6 fakultas)
│   ├── hasil_clustering_prodi.csv       # K-Means Prodi (K=4, fitur non-kolinear + log1p)
│   ├── profil_klaster.csv               # Rata-rata fitur & pangsa per klaster prodi
│   ├── evaluasi_kmeans_prodi.csv        # Evaluasi WCSS, Silhouette, DBI, CHI (K=2..10)
│   ├── hasil_clustering_mahasiswa.csv   # K-Means Mahasiswa (N=2.830, K=4 persona)
│   ├── profil_klaster_mahasiswa.csv     # Profil 4 persona perilaku pemustaka
│   ├── evaluasi_kmeans_mahasiswa.csv    # Evaluasi WCSS, Silhouette, DBI, CHI (K=2..6)
│   ├── association_rules_global.csv     # 39 aturan asosiasi global (n>=10 sesi, lift s.d. 769.00)
│   ├── association_rules_per_prodi.csv  # 299 aturan spesifik pada 13 prodi (n>=3 sesi, 0 noise n=1)
│   ├── frequent_itemsets.csv            # Frequent itemsets Apriori populasi penuh
│   └── ringkasan_apriori.csv            # Ringkasan statistik Apriori populasi penuh
├── data siap pakai/      # Dataset utama siap olah (dihasilkan Skrip 0)
│   └── data siap mining.xlsx
├── skrip/                # 5 Skrip Utama Pipeline Data Mining (Reproducible & Data-Driven)
│   ├── 0_data_cleaning.py               # Cleaning reproducible + PII Guard dari data mentah
│   ├── 1_feature_engineering.py         # Ekstraksi fitur, durasi pinjam, agregasi 3 level
│   ├── 2_kmeans_clustering.py           # Dual-Level K-Means (Prodi & Mahasiswa) + Multi-Metrik
│   ├── 3_apriori_asosiasi.py            # Apriori populasi penuh (N=12.304) & bebas noise n=1
│   ├── 4_dashboard.py                   # Modul tunggal Dashboard Streamlit interaktif
│   └── generate_network_and_bar.py      # Generator Network Graph & Top Rules 100% dinamis
├── laporan/              # File Laporan Akhir & Skrip Pembangun Dokumen (Terpisah)
│   ├── build_final_report.py            # Skrip otomatis generator dokumen Word & PDF (Data-Driven)
│   ├── FinPD_2401020073.pdf             # Dokumen Laporan Akhir Final PDF Resmi
│   ├── FinPD_2401020073.docx            # Dokumen Laporan Akhir Word (Editable)
│   └── LAPORAN_AKHIR_PENAMBANGAN_DATA_KELOMPOK_23.md # Markdown ringkasan laporan
├── visualisasi/          # 9 Grafik Analisis Beresolusi Tinggi (300 DPI)
│   ├── 01_elbow_dan_silhouette.png
│   ├── 02_scatter_klaster_pca.png
│   ├── 03_radar_profil_klaster.png
│   ├── 04_perbandingan_fitur_klaster.png
│   ├── 05_network_graph_asosiasi.png
│   ├── 05_scatter_confidence_vs_lift.png
│   ├── 06_top_rules_asosiasi.png
│   ├── 07_distribusi_buku_per_transaksi.png
│   └── 08_clustering_mahasiswa.png
├── app.py                # Thin Launcher Dashboard Streamlit (delegasi ke skrip/4_dashboard.py)
├── logo_umrah.png        # Logo Universitas Maritim Raja Ali Haji
├── requirements.txt      # Dependensi pustaka data mining
└── README.md             # Dokumentasi proyek
```

---

## 🎯 Ringkasan Angka Kunci Data Mining
* **Data Mentah → Siap Mining**: **22.016 baris mentah** → **19.338 baris bersih siap mining** (membuang 2.676 baris `Tidak Diketahui` & 2 duplikat kunci transaksi, mempertahankan seluruh 1.713 transaksi berkode buku alfanumerik, serta lulus **PII Guard 100% teranonim**)
* **Mahasiswa Unik**: **2.830 mahasiswa** (`NMxxxx` / `NIMxxxx`)
* **Judul Buku Unik (Kanonik)**: **3.123 judul buku** (212 variasi kapitalisasi/tanda baca/typo disatukan)
* **Cakupan Program Studi**: **28 Prodi** lintas **6 Fakultas**
* **Rata-rata Durasi Peminjaman**: **7,17 hari** (7 outlier ekstrem > 30 hari hingga 365 hari di-winsorize ke 30 hari)
* **Dual-Level K-Means Clustering (Fitur Non-Kolinear + `log1p`, Multi-Metrik)**:
  * **Level 1 — Program Studi (28 Prodi)**: **K = 4** optimal (**Silhouette = 0,3922**, **DBI = 0,7659**, **CHI = 32,25**, **PCA 2D = 93,4%**):
    * *Klaster 1 (Sangat Aktif)*: Akuntansi, Manajemen, Pendidikan Bahasa, Ilmu Hukum, Matematika (5 prodi — 83,09% sirkulasi).
    * *Klaster 2 (Aktif Menengah)*: 10 prodi (15,39% sirkulasi).
    * *Klaster 3 (Rendah / Berkembang)*: 10 prodi (1,24% sirkulasi, durasi normal 7,23 hari).
    * *Klaster 4 (Rendah — Durasi Panjang)*: Perkapalan, Manajemen Sumberdaya Perairan, Budidaya Perairan (3 prodi — durasi rata-rata 8,74 hari).
  * **Level 2 — Perilaku Pemustaka (2.830 Mahasiswa)**: **K = 4** optimal (**Silhouette = 0,3979**, **DBI terbaik = 0,9289**, **CHI tertinggi = 1.438,45**):
    * *Segmen 1 (Peminjam Intensif / Berulang)*: 1.113 mhs (39,33%).
    * *Segmen 2 (Peminjam Multi-Buku Sesi)*: 676 mhs (23,89%).
    * *Segmen 3 (Peminjam Durasi Panjang)*: 57 mhs (2,01%, durasi rata-rata 11,73 hari).
    * *Segmen 4 (Peminjam Reguler / Insidental)*: 984 mhs (34,77%).
* **Association Rules (Apriori Populasi Penuh N = 12.304 Sesi & Bebas Noise)**:
  * **4.973 sesi multi-judul unik (40,42%)** setelah deduplikasi 358 sesi eksemplar judul sama
  * **39 Rules Global** (`n >= 10` sesi bersama, Lift tertinggi **769,00**, 0 aturan palsu beda kapitalisasi)
  * **299 Rules Spesifik per Program Studi** mencakup **13 Program Studi** (`N >= 20` sesi, `n >= 3` sesi bersama, **0 noise transaksi tunggal `n=1`**)

---

## 🚀 Panduan Menjalankan Program

### 1. Instalasi Dependensi
```bash
pip install -r requirements.txt
```

### 2. Eksekusi Seluruh Pipeline secara Berurutan
```bash
# Skrip 0: Data Cleaning & Prapemrosesan Data Mentah (Reproducible)
python skrip/0_data_cleaning.py

# Skrip 1: Feature Engineering & Agregasi Data Prodi
python skrip/1_feature_engineering.py

# Skrip 2: K-Means Clustering
python skrip/2_kmeans_clustering.py

# Skrip 3: Aturan Asosiasi Apriori
python skrip/3_apriori_asosiasi.py
```

### 3. Menjalankan Dashboard Interaktif Streamlit
```bash
streamlit run app.py
```
atau:
```bash
streamlit run skrip/4_dashboard.py
```

### 4. Menghasilkan Ulang Laporan Akhir (PDF & Word)
```bash
python laporan/build_final_report.py
```
*Hasil dokumen tersimpan di folder `laporan/` dengan format nama resmi `FinPD_2401020104.pdf` dan `FinPD_2401020104.docx`.*
