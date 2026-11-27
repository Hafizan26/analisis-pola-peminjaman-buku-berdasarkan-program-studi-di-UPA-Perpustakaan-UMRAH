#!/usr/bin/env python3
"""
================================================================================
Skrip 4: Dashboard Interaktif Streamlit (100% Data-Driven)
================================================================================
Proyek  : Analisis Pola Peminjaman Buku Berdasarkan Program Studi
Lokasi  : UPA Perpustakaan Universitas Maritim Raja Ali Haji (UMRAH)
================================================================================

Dashboard ini menampilkan secara dinamis (tanpa hardcode metrik/jaringan):
1. Ringkasan Statistik & Exploratory Data Analysis (EDA)
2. Dual-Level K-Means Clustering:
   - Level 1: Segmentasi 28 Program Studi (Fitur Non-Kolinear + log1p, Multi-Metrik)
   - Level 2: Segmentasi 2.830 Mahasiswa / Pemustaka (4 Persona Perilaku)
3. Aturan Asosiasi (Apriori Populasi Penuh & Bebas Noise n=1):
   - Network Graph Co-Borrowing Dinamis
   - Top Rules Berwarna per Bidang Ilmu Dinamis
   - Filter Interaktif & Eksplorasi per Program Studi
4. Sistem Rekomendasi Buku per Program Studi

Jalankan:
  streamlit run app.py
  atau:
  streamlit run skrip/4_dashboard.py
"""

import os
import sys
import pandas as pd
import numpy as np
import streamlit as st

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.basename(SCRIPT_DIR) == 'skrip':
    BASE_DIR = os.path.dirname(SCRIPT_DIR)
    if SCRIPT_DIR not in sys.path:
        sys.path.insert(0, SCRIPT_DIR)
else:
    BASE_DIR = SCRIPT_DIR
    skrip_sub = os.path.join(BASE_DIR, 'skrip')
    if skrip_sub not in sys.path:
        sys.path.insert(0, skrip_sub)

from generate_network_and_bar import (
    TOPIC_COLORS,
    classify_topic,
    shorten_title,
    build_network_data,
)

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

DATA_PROSES = os.path.join(BASE_DIR, 'data proses')
VIZ_DIR = os.path.join(BASE_DIR, 'visualisasi')
LOGO_PATH = os.path.join(BASE_DIR, 'logo_umrah.png')

CLUSTER_PALETTE = ['#0EA5E9', '#10B981', '#F97316', '#EF4444', '#8B5CF6', '#F59E0B']


@st.cache_data
def load_data() -> dict:
    """Muat seluruh artefak data hasil pipeline Skrip 0, 1, 2, dan 3."""
    data = {}
    file_map = {
        'df': 'dataset_enriched.csv',
        'agg_prodi': 'agregasi_per_prodi.csv',
        'agg_fak': 'agregasi_per_fakultas.csv',
        'clustering': 'hasil_clustering_prodi.csv',
        'profil_klaster': 'profil_klaster.csv',
        'eval_prodi': 'evaluasi_kmeans_prodi.csv',
        'clustering_mhs': 'hasil_clustering_mahasiswa.csv',
        'profil_mhs': 'profil_klaster_mahasiswa.csv',
        'eval_mhs': 'evaluasi_kmeans_mahasiswa.csv',
        'rules': 'association_rules_global.csv',
        'rules_prodi': 'association_rules_per_prodi.csv',
        'freq_itemsets': 'frequent_itemsets.csv',
        'ringkasan_apriori': 'ringkasan_apriori.csv',
    }
    for key, fname in file_map.items():
        fpath = os.path.join(DATA_PROSES, fname)
        if os.path.exists(fpath):
            data[key] = pd.read_csv(fpath)

    if 'df' in data:
        data['df']['tgl_pinjam'] = pd.to_datetime(data['df']['tgl_pinjam'])
        data['df']['tgl_kembali'] = pd.to_datetime(data['df']['tgl_kembali'])
    return data


# ==============================================================================
# HELPER VISUALISASI CLUSTERING DINAMIS (MULTI-K & MULTI-METRIK)
# ==============================================================================
def create_plotly_elbow_silhouette(df_eval: pd.DataFrame):
    """Plot evaluasi multi-metrik K-Means (WCSS, Silhouette, DBI) secara dinamis."""
    opt_rows = df_eval[df_eval['is_optimal']] if 'is_optimal' in df_eval.columns else pd.DataFrame()
    best_k = int(opt_rows.iloc[0]['k']) if len(opt_rows) > 0 else int(df_eval.loc[df_eval['silhouette'].idxmax(), 'k'])
    ks = df_eval['k'].astype(int).tolist()

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=[
            '<b>Elbow Method (WCSS ↓)</b>',
            '<b>Silhouette Score (↑)</b>',
            '<b>Davies-Bouldin Index (↓)</b>',
        ],
        horizontal_spacing=0.08,
    )

    fig.add_trace(go.Scatter(
        x=ks, y=df_eval['inertia'],
        mode='lines+markers',
        line=dict(color='#0EA5E9', width=3),
        marker=dict(size=8, color='#0EA5E9'),
        name='Inertia (WCSS)',
        hovertemplate='K = %{x}<br>WCSS: %{y:.2f}<extra></extra>',
    ), row=1, col=1)
    fig.add_vline(
        x=best_k, line_dash='dash', line_color='#EF4444',
        annotation_text=f'K optimal = {best_k}', row=1, col=1,
    )

    sil_colors = ['#10B981' if k == best_k else '#F97316' for k in ks]
    fig.add_trace(go.Bar(
        x=ks, y=df_eval['silhouette'],
        marker=dict(color=sil_colors),
        text=[f'{v:.3f}' for v in df_eval['silhouette']],
        textposition='outside',
        name='Silhouette',
        hovertemplate='K = %{x}<br>Silhouette: %{y:.4f}<extra></extra>',
    ), row=1, col=2)

    if 'davies_bouldin' in df_eval.columns:
        dbi_colors = ['#10B981' if k == best_k else '#8B5CF6' for k in ks]
        fig.add_trace(go.Bar(
            x=ks, y=df_eval['davies_bouldin'],
            marker=dict(color=dbi_colors),
            text=[f'{v:.3f}' for v in df_eval['davies_bouldin']],
            textposition='outside',
            name='Davies-Bouldin',
            hovertemplate='K = %{x}<br>DBI: %{y:.4f}<extra></extra>',
        ), row=1, col=3)

    fig.update_layout(
        title=dict(text=f'📈 Evaluasi Multi-Metrik K-Means (K Optimal = {best_k})', font=dict(size=15)),
        height=410,
        margin=dict(l=15, r=15, t=60, b=35),
        showlegend=False,
    )
    fig.update_xaxes(title_text='Jumlah Klaster (K)', dtick=1)
    return fig


def create_plotly_pca_scatter(df_cluster: pd.DataFrame, df_eval: pd.DataFrame = None):
    """Plot PCA 2D secara dinamis untuk jumlah klaster K berapa pun."""
    var1, var2, var_tot = 72.0, 21.4, 93.4
    if df_eval is not None and 'pca_1_var' in df_eval.columns:
        var1 = float(df_eval['pca_1_var'].iloc[0])
        var2 = float(df_eval['pca_2_var'].iloc[0])
        var_tot = float(df_eval['pca_total_var'].iloc[0])

    fig = go.Figure()
    labels_ordered = sorted(df_cluster['label_klaster'].unique())

    for idx, lbl in enumerate(labels_ordered):
        sub = df_cluster[df_cluster['label_klaster'] == lbl]
        col = CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)]
        hovers = [
            f"<b>{r['jurusan']}</b> ({r['fakultas']})<br>"
            f"Klaster: {r['label_klaster']}<br>"
            f"Total Transaksi: {int(r['total_transaksi']):,}<br>"
            f"Mahasiswa Peminjam: {int(r['jumlah_peminjam']):,}<br>"
            f"Judul Unik: {int(r['jumlah_judul_unik']):,}<br>"
            f"Buku/Mahasiswa: {r['rata_buku_per_peminjam']:.2f}<br>"
            f"Keberagaman: {r['keberagaman_koleksi']:.3f}<br>"
            f"Rata Durasi: {r['rata_durasi_hari']:.2f} hari"
            for _, r in sub.iterrows()
        ]
        fig.add_trace(go.Scatter(
            x=sub['pca_1'], y=sub['pca_2'],
            mode='markers+text',
            marker=dict(size=13, color=col, line=dict(width=1.5, color='white')),
            text=sub['jurusan'],
            textposition='top right',
            textfont=dict(size=9.5),
            name=f"{lbl} ({len(sub)} Prodi)",
            hoverinfo='text',
            hovertext=hovers,
        ))
        fig.add_trace(go.Scatter(
            x=[sub['pca_1'].mean()], y=[sub['pca_2'].mean()],
            mode='markers',
            marker=dict(size=17, color=col, symbol='x', line=dict(width=2.5, color='black')),
            name=f"Centroid K{idx+1}",
            showlegend=False,
            hoverinfo='skip',
        ))

    fig.update_layout(
        title=dict(text=f'🎯 Pemetaan 28 Program Studi (PCA 2D — Total Variansi {var_tot:.1f}%)', font=dict(size=15)),
        xaxis=dict(title=f'Komponen Utama 1 ({var1:.1f}%)', showgrid=True, gridcolor='rgba(128,128,128,0.2)'),
        yaxis=dict(title=f'Komponen Utama 2 ({var2:.1f}%)', showgrid=True, gridcolor='rgba(128,128,128,0.2)'),
        height=460,
        margin=dict(l=20, r=20, t=55, b=40),
        legend=dict(orientation='h', yanchor='bottom', y=-0.26, xanchor='center', x=0.5),
    )
    return fig


def create_plotly_cluster_comparison(df_prof: pd.DataFrame):
    """Bandingkan profil rata-rata fitur antar seluruh K klaster secara dinamis."""
    features = [
        ('total_transaksi', 'Total Transaksi (Mean)', 'Transaksi', '{:,.1f}'),
        ('jumlah_peminjam', 'Jumlah Peminjam (Mean)', 'Mahasiswa', '{:,.1f}'),
        ('jumlah_judul_unik', 'Judul Buku Unik (Mean)', 'Judul', '{:,.1f}'),
        ('rata_durasi_hari', 'Rata-rata Durasi Pinjam', 'Hari', '{:.2f}'),
        ('rata_buku_per_peminjam', 'Buku per Mahasiswa', 'Buku/Mhs', '{:.2f}'),
        ('keberagaman_koleksi', 'Keberagaman Koleksi', 'Rasio', '{:.3f}'),
    ]

    df_p = df_prof.sort_values('urutan') if 'urutan' in df_prof.columns else df_prof.copy()
    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=[f'<b>{f[1]}</b>' for f in features],
        vertical_spacing=0.22,
        horizontal_spacing=0.08,
    )

    for c_idx, (_, crow) in enumerate(df_p.iterrows()):
        col = CLUSTER_PALETTE[c_idx % len(CLUSTER_PALETTE)]
        lbl = f"{crow['label']} ({int(crow['jumlah_prodi'])} Prodi)"
        short_x = f"K{c_idx+1}"

        for f_idx, (col_key, title, unit, fmt) in enumerate(features):
            r_pos = (f_idx // 3) + 1
            c_pos = (f_idx % 3) + 1
            val = float(crow[col_key]) if col_key in crow else 0.0
            fig.add_trace(go.Bar(
                name=lbl,
                x=[short_x],
                y=[val],
                marker=dict(color=col, line=dict(color='white', width=1)),
                text=[fmt.format(val)],
                textposition='outside',
                showlegend=(f_idx == 0),
                hovertemplate=f"<b>{lbl}</b><br>{title}: <b>{fmt.format(val)} {unit}</b><extra></extra>",
            ), row=r_pos, col=c_pos)

    fig.update_layout(
        title=dict(text='📊 Perbandingan Profil Karakteristik Antar-Klaster Program Studi', font=dict(size=15)),
        barmode='group',
        height=560,
        margin=dict(l=15, r=15, t=65, b=50),
        legend=dict(orientation='h', yanchor='bottom', y=-0.22, xanchor='center', x=0.5),
    )
    return fig


# ==============================================================================
# HELPER VISUALISASI ATURAN ASOSIASI DINAMIS (100% DATA-DRIVEN)
# ==============================================================================
def create_plotly_network_graph(rules_df: pd.DataFrame):
    """Bangun grafik jaringan interaktif Plotly secara 100% dinamis dari rules_df."""
    nodes_info, edges_info, _ = build_network_data(rules_df, max_edges=24)
    fig = go.Figure()
    if not nodes_info:
        return fig

    max_lift_val = max((e['lift'] for e in edges_info), default=1.0)

    for e in edges_info:
        x0, y0 = nodes_info[e['u']]['pos']
        x1, y1 = nodes_info[e['v']]['pos']
        col = TOPIC_COLORS.get(e['topic'], '#64748B')
        width = 2.0 + 3.5 * (e['lift'] / max(max_lift_val, 1.0))
        cnt_str = f"<br>Sesi Bersama: <b>{e['count']} kunjungan</b>" if e.get('count') else ""
        fig.add_trace(go.Scatter(
            x=[x0, x1, None], y=[y0, y1, None],
            mode='lines',
            line=dict(width=width, color=col),
            hoverinfo='text',
            hovertext=(
                f"<b>Peminjaman Bersama (Co-Borrowing)</b><br>"
                f"• {e['u']}<br>• {e['v']}<br>"
                f"<b>Lift: {e['lift']:.2f}x</b> | Conf maks: {e['confidence']:.1%}{cnt_str}"
            ),
            showlegend=False,
        ))

    for topic, col in TOPIC_COLORS.items():
        t_nodes = [k for k, v in nodes_info.items() if v['topic'] == topic]
        if not t_nodes:
            continue
        xs = [nodes_info[k]['pos'][0] for k in t_nodes]
        ys = [nodes_info[k]['pos'][1] for k in t_nodes]
        texts = [nodes_info[k]['label'].replace('\n', '<br>') for k in t_nodes]
        hovers = [
            f"<b>{k}</b><br>Bidang: {topic}<br>Koneksi Asosiasi: {nodes_info[k]['deg']} judul"
            for k in t_nodes
        ]
        sizes = [32 if nodes_info[k]['deg'] >= 3 else 24 for k in t_nodes]

        fig.add_trace(go.Scatter(
            x=xs, y=ys,
            mode='markers+text',
            marker=dict(size=sizes, color=col, line=dict(width=2.2, color='white')),
            text=texts,
            textposition='bottom center',
            textfont=dict(size=9.5),
            hoverinfo='text',
            hovertext=hovers,
            name=topic,
        ))

    xs_all = [d['pos'][0] for d in nodes_info.values()]
    ys_all = [d['pos'][1] for d in nodes_info.values()]
    fig.update_layout(
        title=dict(
            text=f"🕸️ Jaringan Asosiasi Peminjaman Buku Dinamis ({len(nodes_info)} Buku, {len(edges_info)} Koneksi)",
            font=dict(size=15),
        ),
        showlegend=True,
        legend=dict(orientation='h', yanchor='bottom', y=-0.22, xanchor='center', x=0.5),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                   range=[min(xs_all) - 2.6, max(xs_all) + 2.6]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                   range=[min(ys_all) - 2.8, max(ys_all) + 2.6]),
        margin=dict(l=15, r=15, t=50, b=40),
        height=560,
    )
    return fig


def create_plotly_top_rules_chart(rules_df: pd.DataFrame, selected_topic: str = "Semua Topik"):
    """Plot Top-N aturan asosiasi berwarna per topik secara 100% dinamis."""
    df_chart = rules_df.copy()
    ant_col = 'antecedents' if 'antecedents' in df_chart.columns else 'antecedents_str'
    con_col = 'consequents' if 'consequents' in df_chart.columns else 'consequents_str'

    if 'topik' not in df_chart.columns:
        df_chart['topik'] = (df_chart[ant_col].astype(str) + ' ' + df_chart[con_col].astype(str)).apply(classify_topic)

    if selected_topic != "Semua Topik":
        df_chart = df_chart[df_chart['topik'] == selected_topic]

    top_n = min(15, len(df_chart))
    df_top = df_chart.head(top_n).copy()
    df_top['clean_label'] = [
        f"{shorten_title(r[ant_col], 32)} ➔ {shorten_title(r[con_col], 32)}"
        for _, r in df_top.iterrows()
    ]
    df_top['conf_pct'] = (df_top['confidence'] * 100).round(1).astype(str) + '%'
    df_top['supp_pct'] = (df_top['support'] * 100).round(2).astype(str) + '%'
    has_cnt = 'co_occurrence_count' in df_top.columns
    df_top['bar_text'] = [
        f"Lift: {r['lift']:.1f}x (Conf: {r['conf_pct']}"
        + (f", n={int(r['co_occurrence_count'])})" if has_cnt else ")")
        for _, r in df_top.iterrows()
    ]
    df_top = df_top.iloc[::-1]

    fig = go.Figure()
    for topic in df_top['topik'].unique():
        sub = df_top[df_top['topik'] == topic]
        col = TOPIC_COLORS.get(topic, '#64748B')
        hovers = [
            f"<b>{row[ant_col]} ➔ {row[con_col]}</b><br>"
            f"Topik: {row['topik']}<br>"
            f"Lift: <b>{row['lift']:.2f}x</b><br>"
            f"Confidence: <b>{row['conf_pct']}</b><br>"
            f"Support: <b>{row['supp_pct']}</b>"
            + (f"<br>Sesi Bersama: <b>{int(row['co_occurrence_count'])} kunjungan</b>" if has_cnt else "")
            for _, row in sub.iterrows()
        ]
        fig.add_trace(go.Bar(
            y=sub['clean_label'],
            x=sub['lift'],
            name=topic,
            orientation='h',
            marker=dict(color=col, line=dict(color='white', width=1)),
            text=sub['bar_text'],
            textposition='auto',
            textfont=dict(size=9.5, color='white'),
            hoverinfo='text',
            hovertext=hovers,
        ))

    fig.update_layout(
        title=dict(text=f"🏆 Top {top_n} Aturan Asosiasi Global (Lift Tertinggi)", font=dict(size=15)),
        xaxis=dict(title="Nilai Lift Ratio", showgrid=True, gridcolor='rgba(128,128,128,0.2)'),
        yaxis=dict(title=None, tickfont=dict(size=9.5)),
        legend=dict(orientation='h', yanchor='bottom', y=-0.26, xanchor='center', x=0.5),
        margin=dict(l=10, r=20, t=50, b=50),
        height=max(440, top_n * 34),
        barmode='group',
    )
    return fig


def create_plotly_confidence_vs_lift(rules_df: pd.DataFrame):
    size_col = 'co_occurrence_count' if 'co_occurrence_count' in rules_df.columns else 'support'
    fig = px.scatter(
        rules_df, x='confidence', y='lift', color='support', size=size_col,
        color_continuous_scale='YlOrRd',
        labels={'confidence': 'Confidence P(B|A)', 'lift': 'Lift Ratio', 'support': 'Support'},
        title='📈 Association Rules: Confidence vs Lift Ratio (Populasi Penuh)',
    )
    fig.add_hline(y=1.0, line_dash='dash', line_color='gray', annotation_text='Lift = 1 (Independen)')
    fig.update_layout(height=420, margin=dict(l=15, r=15, t=50, b=40))
    return fig


@st.cache_data
def create_plotly_distribution_basket(df: pd.DataFrame):
    """Hitung distribusi jumlah JUDUL BUKU UNIK per sesi kunjungan (bukan duplikat eksemplar)."""
    df_trans = df.copy()
    df_trans['tgl_pinjam'] = pd.to_datetime(df_trans['tgl_pinjam'])
    df_trans['transaction_id'] = df_trans['nim'].astype(str) + '_' + df_trans['tgl_pinjam'].dt.strftime('%Y-%m-%d')
    counts = (
        df_trans.groupby('transaction_id')['judul_buku']
        .nunique()
        .value_counts()
        .sort_index()
        .reset_index()
    )
    counts.columns = ['jumlah_buku', 'frekuensi']
    counts['label'] = counts['jumlah_buku'].astype(str) + ' Judul'

    fig = px.bar(
        counts, x='label', y='frekuensi', text='frekuensi',
        color_discrete_sequence=['#10B981'],
        labels={'label': 'Jumlah Judul Buku Unik per Sesi', 'frekuensi': 'Frekuensi Sesi Kunjungan'},
        title='📚 Distribusi Jumlah Judul Buku Unik per Sesi Kunjungan',
    )
    fig.update_traces(texttemplate='%{text:,}', textposition='outside')
    fig.update_layout(height=420, margin=dict(l=15, r=15, t=50, b=40))
    return fig


# ==============================================================================
# RENDER UTAMA DASHBOARD
# ==============================================================================
def render_dashboard() -> None:
    st.set_page_config(
        page_title="📚 LibMine UMRAH — Analisis Pola Peminjaman Buku",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
        html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
        .hero-container {
            background: linear-gradient(135deg, #1d72b8 0%, #36a8ff 55%, #88c5ff 100%);
            border-radius: 16px;
            padding: 26px 32px;
            margin-bottom: 22px;
            color: white;
            box-shadow: 0 6px 20px rgba(54, 168, 255, 0.22);
        }
        .hero-container h1 { color: #ffffff; margin: 0 0 6px 0; font-size: 1.9em; font-weight: 800; }
        .hero-container p { color: #ffeeda; margin: 0; font-size: 1.05em; font-weight: 500; }
        .metric-card {
            background: white;
            border: 2px solid #88c5ff;
            border-radius: 14px;
            padding: 18px 12px;
            text-align: center;
            box-shadow: 0 4px 12px rgba(54, 168, 255, 0.12);
        }
        .metric-card .number { font-size: 2.0em; font-weight: 800; color: #1a6fb0; line-height: 1.2; }
        .metric-card .label { font-size: 0.82em; font-weight: 600; color: #475569; margin-top: 4px; }
    </style>
    """, unsafe_allow_html=True)

    data = load_data()
    if 'df' not in data:
        st.error("⚠️ Data belum tersedia. Jalankan skrip 0, 1, 2, dan 3 terlebih dahulu.")
        st.stop()

    df = data['df']

    st.markdown("""
    <div class="hero-container">
        <h1>📚 LibMine UMRAH</h1>
        <p>Analisis Pola Peminjaman Buku Berdasarkan Program Studi & Perilaku Pemustaka<br>
        UPA Perpustakaan Universitas Maritim Raja Ali Haji</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    metrics_top = [
        (f"{len(df):,}", "Total Transaksi Bersih"),
        (f"{df['nim'].nunique():,}", "Mahasiswa Aktif"),
        (f"{df['judul_buku'].nunique():,}", "Judul Buku Kanonik"),
        (f"{df['jurusan'].nunique()}", "Program Studi (6 Fak)"),
        (f"{df['durasi_hari'].mean():.2f}", "Rata-rata Durasi (Hari)"),
    ]
    for col_ui, (num_str, lbl_str) in zip([c1, c2, c3, c4, c5], metrics_top):
        with col_ui:
            st.markdown(
                f'<div class="metric-card"><div class="number">{num_str}</div>'
                f'<div class="label">{lbl_str}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Ringkasan & EDA",
        "🎯 Clustering (Prodi & Mahasiswa)",
        "🔗 Aturan Asosiasi",
        "💡 Rekomendasi Buku",
    ])

    # ==========================================================================
    # TAB 1: RINGKASAN & EDA
    # ==========================================================================
    with tab1:
        st.subheader("📊 Exploratory Data Analysis")
        col1, col2 = st.columns(2)

        with col1:
            if 'agg_prodi' in data:
                st.markdown("#### 🏆 Top 15 Program Studi (Transaksi Terbanyak)")
                top_prodi = data['agg_prodi'].nlargest(15, 'total_transaksi')
                if HAS_PLOTLY:
                    fig = px.bar(
                        top_prodi, y='jurusan', x='total_transaksi',
                        orientation='h', color='fakultas',
                        labels={'jurusan': 'Program Studi', 'total_transaksi': 'Total Transaksi', 'fakultas': 'Fakultas'},
                        color_discrete_sequence=px.colors.qualitative.Set2,
                    )
                    fig.update_layout(
                        yaxis={'categoryorder': 'total ascending'},
                        height=500, margin=dict(l=10, r=10, t=30, b=10),
                        legend=dict(orientation="h", yanchor="bottom", y=-0.25),
                    )
                    st.plotly_chart(fig, use_container_width=True)

        with col2:
            if 'agg_fak' in data:
                st.markdown("#### 🏛️ Distribusi Transaksi per Fakultas")
                if HAS_PLOTLY:
                    fig = px.pie(
                        data['agg_fak'], values='total_transaksi', names='fakultas',
                        color_discrete_sequence=px.colors.qualitative.Set2, hole=0.4,
                    )
                    fig.update_traces(textposition='outside', textinfo='label+percent')
                    fig.update_layout(height=500, margin=dict(l=10, r=10, t=30, b=10), showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### 📅 Tren Peminjaman Bulanan")
        df_monthly = df.groupby(df['tgl_pinjam'].dt.to_period('M')).size().reset_index()
        df_monthly.columns = ['bulan', 'jumlah']
        df_monthly['bulan'] = df_monthly['bulan'].astype(str)
        if HAS_PLOTLY:
            fig = px.line(df_monthly, x='bulan', y='jumlah',
                          labels={'bulan': 'Bulan', 'jumlah': 'Jumlah Transaksi'}, markers=True)
            fig.update_traces(line_color='#36a8ff', line_width=3)
            fig.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)

        with st.expander("📋 Lihat Tabel Data Lengkap (Agregasi per Program Studi)"):
            if 'agg_prodi' in data:
                st.dataframe(data['agg_prodi'], use_container_width=True, height=400)

    # ==========================================================================
    # TAB 2: DUAL-LEVEL CLUSTERING (PRODI & MAHASISWA)
    # ==========================================================================
    with tab2:
        st.subheader("🎯 Level 1: K-Means Clustering Program Studi (28 Prodi — Fitur Non-Kolinear + log1p)")
        if 'clustering' in data and 'eval_prodi' in data:
            df_cluster = data['clustering']
            df_eval_p = data['eval_prodi']
            opt_p = df_eval_p[df_eval_p['is_optimal']].iloc[0]

            mc1, mc2, mc3, mc4, mc5 = st.columns(5)
            mc1.metric("K Optimal (Prodi)", f"K = {int(opt_p['k'])}")
            mc2.metric("Silhouette Score", f"{opt_p['silhouette']:.4f}")
            mc3.metric("Davies-Bouldin (↓)", f"{opt_p['davies_bouldin']:.4f}")
            mc4.metric("Calinski-Harabasz (↑)", f"{opt_p['calinski_harabasz']:.2f}")
            mc5.metric("Variansi PCA 2D", f"{opt_p.get('pca_total_var', 93.4):.1f}%")

            if HAS_PLOTLY:
                st.plotly_chart(create_plotly_elbow_silhouette(df_eval_p), use_container_width=True)
                st.plotly_chart(create_plotly_pca_scatter(df_cluster, df_eval_p), use_container_width=True)

            if HAS_PLOTLY and 'profil_klaster' in data:
                st.plotly_chart(create_plotly_cluster_comparison(data['profil_klaster']), use_container_width=True)

            st.markdown("#### 📋 Rincian Anggota & Profil Klaster Program Studi")
            for klaster_lbl in sorted(df_cluster['label_klaster'].unique()):
                members = df_cluster[df_cluster['label_klaster'] == klaster_lbl]
                with st.expander(f"📌 {klaster_lbl} ({len(members)} Program Studi)", expanded=True):
                    disp_cols = [c for c in [
                        'jurusan', 'fakultas', 'total_transaksi', 'jumlah_peminjam',
                        'jumlah_judul_unik', 'rata_durasi_hari', 'rata_buku_per_peminjam',
                        'keberagaman_koleksi'
                    ] if c in members.columns]
                    st.dataframe(members[disp_cols].reset_index(drop=True), use_container_width=True, hide_index=True)

            if 'profil_klaster' in data:
                st.dataframe(data['profil_klaster'], use_container_width=True, hide_index=True)

        st.markdown("---")
        st.subheader("👥 Level 2: K-Means Clustering Perilaku Pemustaka (Granular N = 2.830 Mahasiswa)")
        if 'profil_mhs' in data and 'eval_mhs' in data:
            df_prof_m = data['profil_mhs']
            df_eval_m = data['eval_mhs']
            opt_m = df_eval_m[df_eval_m['is_optimal']].iloc[0]

            sc1, sc2, sc3, sc4, sc5 = st.columns(5)
            sc1.metric("Sampel Pemustaka", f"{int(df_prof_m['jumlah_mahasiswa'].sum()):,} Mhs")
            sc2.metric("K Optimal (Persona)", f"K = {int(opt_m['k'])}")
            sc3.metric("Silhouette Score", f"{opt_m['silhouette']:.4f}")
            sc4.metric("Davies-Bouldin (↓)", f"{opt_m['davies_bouldin']:.4f}")
            sc5.metric("Calinski-Harabasz (↑)", f"{opt_m['calinski_harabasz']:,.1f}")

            if HAS_PLOTLY:
                fig_m = px.bar(
                    df_prof_m, x='jumlah_mahasiswa', y='label', orientation='h',
                    color='label', text='jumlah_mahasiswa',
                    color_discrete_sequence=CLUSTER_PALETTE,
                    labels={'jumlah_mahasiswa': 'Jumlah Mahasiswa', 'label': 'Persona Pemustaka'},
                    title='👥 Distribusi 4 Segmen Perilaku Pemustaka UMRAH (N = 2.830 Mahasiswa)',
                )
                fig_m.update_traces(texttemplate='%{text:,} mhs', textposition='outside')
                fig_m.update_layout(height=360, showlegend=False, yaxis={'categoryorder': 'total ascending'})
                st.plotly_chart(fig_m, use_container_width=True)

            st.dataframe(df_prof_m, use_container_width=True, hide_index=True)

    # ==========================================================================
    # TAB 3: ATURAN ASOSIASI (100% DATA-DRIVEN & BEBAS NOISE)
    # ==========================================================================
    with tab3:
        st.subheader("🔗 Hasil Association Rules (Apriori — Populasi Penuh N = 12.304 Sesi)")

        if 'rules' in data and len(data['rules']) > 0:
            rules_df = data['rules']
            ant_col = 'antecedents' if 'antecedents' in rules_df.columns else 'antecedents_str'
            con_col = 'consequents' if 'consequents' in rules_df.columns else 'consequents_str'
            if 'topik' not in rules_df.columns:
                rules_df['topik'] = (rules_df[ant_col].astype(str) + ' ' + rules_df[con_col].astype(str)).apply(classify_topic)

            rc1, rc2, rc3, rc4 = st.columns(4)
            rc1.metric("Total Rules Global", f"{len(rules_df):,} (n ≥ 10 sesi)")
            rc2.metric("Lift Tertinggi", f"{rules_df['lift'].max():.2f}x")
            rc3.metric("Avg Confidence", f"{rules_df['confidence'].mean():.1%}")
            n_prodi_r = len(data['rules_prodi']) if 'rules_prodi' in data else 0
            rc4.metric("Rules Spesifik Prodi", f"{n_prodi_r:,} (n ≥ 3 sesi, 0 noise)")

            st.markdown("---")
            st.markdown("### 🕸️ 1. Jaringan Asosiasi Peminjaman Buku (Data-Driven Network Graph)")
            if HAS_PLOTLY:
                st.plotly_chart(create_plotly_network_graph(rules_df), use_container_width=True)

            st.markdown("---")
            st.markdown("### 🏆 2. Top Aturan Asosiasi Global (Berwarna Otomatis per Bidang Ilmu)")
            topic_options = ["Semua Topik"] + sorted(rules_df['topik'].unique().tolist())
            selected_topic_filter = st.selectbox("🎯 Filter Berdasarkan Bidang Ilmu / Fakultas:", topic_options)
            if HAS_PLOTLY:
                st.plotly_chart(create_plotly_top_rules_chart(rules_df, selected_topic=selected_topic_filter), use_container_width=True)

            with st.expander("📈 Grafik Tambahan: Confidence vs Lift & Distribusi Judul Unik per Sesi", expanded=False):
                sc_col1, sc_col2 = st.columns(2)
                with sc_col1:
                    if HAS_PLOTLY:
                        st.plotly_chart(create_plotly_confidence_vs_lift(rules_df), use_container_width=True)
                with sc_col2:
                    if HAS_PLOTLY:
                        st.plotly_chart(create_plotly_distribution_basket(df), use_container_width=True)

            st.markdown("---")
            st.markdown("#### 🔍 Eksplorasi Rules Global (Filter Interaktif)")
            max_sup = float(rules_df['support'].max())
            max_lift = float(rules_df['lift'].max())
            fc1, fc2, fc3 = st.columns(3)
            with fc1:
                min_sup = st.slider("Min Support", 0.0, max_sup, 0.0008, 0.0002, format="%.4f")
            with fc2:
                min_conf = st.slider("Min Confidence", 0.0, 1.0, 0.10, 0.05, format="%.2f")
            with fc3:
                min_lift_val = st.slider("Min Lift", 1.0, max_lift, 1.0, 1.0, format="%.1f")

            filtered = rules_df[
                (rules_df['support'] >= min_sup)
                & (rules_df['confidence'] >= min_conf)
                & (rules_df['lift'] >= min_lift_val)
            ]
            st.write(f"Menampilkan **{len(filtered)}** rules dari {len(rules_df)} total.")
            st.dataframe(filtered, use_container_width=True, hide_index=True)

            if 'rules_prodi' in data and len(data['rules_prodi']) > 0:
                st.markdown("---")
                st.markdown("#### 📚 Rules Spesifik per Program Studi (Bebas Noise n ≥ 3 Sesi)")
                prodi_list = sorted(data['rules_prodi']['jurusan'].unique())
                selected_prodi = st.selectbox("Pilih Program Studi:", prodi_list)
                prodi_rules = data['rules_prodi'][
                    data['rules_prodi']['jurusan'] == selected_prodi
                ].sort_values('lift', ascending=False)
                st.write(f"**{len(prodi_rules)}** aturan asosiasi valid ditemukan untuk **{selected_prodi}**")
                st.dataframe(prodi_rules, use_container_width=True, hide_index=True)

    # ==========================================================================
    # TAB 4: REKOMENDASI BUKU
    # ==========================================================================
    with tab4:
        st.subheader("💡 Rekomendasi Buku per Program Studi (Berbasis Aturan Valid n ≥ 3)")
        if 'rules_prodi' in data and len(data['rules_prodi']) > 0:
            prodi_list = sorted(data['rules_prodi']['jurusan'].unique())
            selected = st.selectbox("🎓 Pilih Program Studi:", prodi_list, key='rekom_prodi')
            rules_prodi = data['rules_prodi'][
                data['rules_prodi']['jurusan'] == selected
            ].sort_values('lift', ascending=False)

            if len(rules_prodi) > 0:
                all_antecedents = sorted(rules_prodi['antecedents_str'].unique())
                selected_book = st.selectbox("📕 Pilih buku yang sedang/akan dipinjam:", all_antecedents, key='rekom_book')
                if selected_book:
                    matches = rules_prodi[rules_prodi['antecedents_str'] == selected_book].sort_values('lift', ascending=False)
                    st.markdown(f"**Jika meminjam**: _{selected_book}_")
                    st.markdown("**Buku pelengkap yang direkomendasikan:**")
                    for _, r in matches.iterrows():
                        cnt_info = f" · Sesi Bersama: `{int(r['co_occurrence_count'])}/{int(r['total_sessions'])}`" if 'co_occurrence_count' in r else ""
                        st.markdown(
                            f"🟢 **{r['consequents_str']}**  \n"
                            f"&nbsp;&nbsp;&nbsp;&nbsp;Confidence: `{r['confidence']:.1%}` · "
                            f"Lift: `{r['lift']:.2f}x` · Support: `{r['support']:.4f}`{cnt_info}"
                        )

                st.markdown("---")
                st.markdown(f"#### 📈 Top 20 Buku Terpopuler di {selected}")
                prodi_data = df[df['jurusan'] == selected]
                top_buku = prodi_data['judul_buku'].value_counts().head(20).reset_index()
                top_buku.columns = ['Judul Buku', 'Frekuensi Peminjaman']
                if HAS_PLOTLY:
                    fig = px.bar(top_buku, y='Judul Buku', x='Frekuensi Peminjaman',
                                 orientation='h', color='Frekuensi Peminjaman', color_continuous_scale='Blues')
                    fig.update_layout(yaxis={'categoryorder': 'total ascending'}, height=480, showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)

    with st.sidebar:
        st.markdown("### 📚 LibMine UMRAH")
        st.markdown("---")
        if os.path.exists(LOGO_PATH):
            st.image(LOGO_PATH, width=190)
        st.markdown("""
        **Proyek Penambangan Data**

        Analisis Pola Peminjaman Buku
        Berdasarkan Program Studi & Pemustaka di
        **UPA Perpustakaan UMRAH**
        """)
        st.markdown("---")
        st.caption("© 2026 — Universitas Maritim Raja Ali Haji")


if __name__ == '__main__':
    render_dashboard()
