#!/usr/bin/env python3
"""
================================================================================
Modul Visualisasi Dinamis (Data-Driven) untuk Aturan Asosiasi (Apriori)
================================================================================
Proyek  : Analisis Pola Peminjaman Buku Berdasarkan Program Studi
Lokasi  : UPA Perpustakaan Universitas Maritim Raja Ali Haji (UMRAH)
================================================================================

Menghasilkan secara 100% dinamis dari data proses/association_rules_global.csv:
1. 05_network_graph_asosiasi.png — Network Graph co-borrowing (tata letak
   otomatis berbasis komponen terhubung, tanpa hardcode simpul/edge/lift).
2. 06_top_rules_asosiasi.png     — Top-N aturan asosiasi berdasarkan Lift Ratio
   berwarna otomatis menurut bidang ilmu / topik.

Modul ini aman diimpor tanpa efek samping (tidak langsung mengeksekusi plot saat
di-import) dan juga menyediakan fungsi helper bagi Dashboard Streamlit.
"""

import os
import math
import textwrap
from collections import defaultdict, deque

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_RULES_CSV = os.path.join(BASE_DIR, 'data proses', 'association_rules_global.csv')
DEFAULT_VIZ_DIR = os.path.join(BASE_DIR, 'visualisasi')

TOPIC_COLORS = {
    'Hukum & Tata Negara (FISIP)': '#0EA5E9',
    'Pendidikan & Sastra (FKIP)': '#10B981',
    'Matematika & Sains (Eksakta)': '#F97316',
    'Metodologi Penelitian (Multi-Disiplin)': '#8B5CF6',
    'Akuntansi, Bisnis & Ekonomi (FEBM)': '#EF4444',
    'Bidang Lainnya': '#64748B',
}


def classify_topic(text: object) -> str:
    """Klasifikasikan judul buku / aturan asosiasi ke klaster topik secara dinamis."""
    t = str(text).lower()
    if any(k in t for k in ['hukum', 'peraturan daerah', 'peradilan', 'kuhp', 'kuhd', 'agraria', 'pajak']):
        return 'Hukum & Tata Negara (FISIP)'
    if any(k in t for k in ['karakter', 'sastra', 'bahasa', 'pembelajaran', 'pendidikan', 'pragmatik', 'semantik']):
        return 'Pendidikan & Sastra (FKIP)'
    if any(k in t for k in ['trigonometri', 'statistika', 'matematika', 'kalkulus', 'fisika', 'kimia', 'biologi']):
        return 'Matematika & Sains (Eksakta)'
    if any(k in t for k in ['metodologi penelitian', 'metode penelitian', 'riset', 'kualitatif', 'kuantitatif']):
        return 'Metodologi Penelitian (Multi-Disiplin)'
    if any(k in t for k in ['akuntansi', 'auditing', 'ekonomi', 'manajemen', 'bisnis', 'keuangan', 'pemasaran']):
        return 'Akuntansi, Bisnis & Ekonomi (FEBM)'
    return 'Bidang Lainnya'


def split_itemset_str(itemset_str: object) -> list[str]:
    """Pecah string itemset ('Item A | Item B') menjadi daftar judul buku individual."""
    raw = str(itemset_str).strip()
    if ' | ' in raw:
        return [p.strip() for p in raw.split(' | ') if p.strip()]
    return [raw] if raw else []


def shorten_title(text: object, max_len: int = 38) -> str:
    """Ringkas judul buku panjang secara dinamis tanpa memotong di tengah kata."""
    items = split_itemset_str(text)
    shortened = []
    for item in items:
        s = item.strip()
        if len(s) > max_len:
            cut = s[:max_len].rsplit(' ', 1)[0].rstrip(' :,-;')
            s = (cut if len(cut) >= 12 else s[:max_len].rstrip()) + '…'
        shortened.append(s)
    return ' + '.join(shortened)


def wrap_node_label(text: str, width: int = 20, max_lines: int = 3) -> str:
    """Bungkus label simpul grafik jaringan agar rapi dan mudah dibaca."""
    lines = textwrap.wrap(text.strip(), width=width)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1][: max(1, width - 1)].rstrip(' ,:-') + '…'
    return '\n'.join(lines)


def build_network_data(rules_df: pd.DataFrame, max_edges: int = 24) -> tuple[dict, list, list]:
    """
    Bangun struktur simpul (nodes), sisi (edges), dan klaster komponen terhubung
    beserta koordinat 2D secara 100% dinamis dari DataFrame aturan asosiasi.
    """
    if rules_df is None or len(rules_df) == 0:
        return {}, [], []

    ant_col = 'antecedents' if 'antecedents' in rules_df.columns else 'antecedents_str'
    con_col = 'consequents' if 'consequents' in rules_df.columns else 'consequents_str'

    # Agregasi pasangan unik tak-berarah (u, v) dengan Lift tertinggi
    edge_map = {}
    for _, row in rules_df.iterrows():
        ants = split_itemset_str(row[ant_col])
        cons = split_itemset_str(row[con_col])
        lift_val = float(row['lift'])
        conf_val = float(row['confidence'])
        supp_val = float(row['support'])
        cnt_val = int(row['co_occurrence_count']) if 'co_occurrence_count' in row and pd.notna(row['co_occurrence_count']) else 0

        for a in ants:
            for c in cons:
                if a == c:
                    continue
                pair = tuple(sorted((a, c)))
                prev = edge_map.get(pair)
                if prev is None or lift_val > prev['lift']:
                    edge_map[pair] = {
                        'u': pair[0],
                        'v': pair[1],
                        'lift': lift_val,
                        'confidence': conf_val,
                        'support': supp_val,
                        'count': cnt_val,
                    }

    edges_sorted = sorted(edge_map.values(), key=lambda e: e['lift'], reverse=True)[:max_edges]
    if not edges_sorted:
        return {}, [], []

    # Bangun adjacency list & derajat tiap simpul
    adj = defaultdict(set)
    for e in edges_sorted:
        adj[e['u']].add(e['v'])
        adj[e['v']].add(e['u'])

    # Temukan komponen terhubung (klaster ekosistem buku) via BFS
    visited = set()
    components = []
    for node in sorted(adj.keys()):
        if node in visited:
            continue
        comp = []
        q = deque([node])
        visited.add(node)
        while q:
            curr = q.popleft()
            comp.append(curr)
            for nb in sorted(adj[curr]):
                if nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        # Hitung lift maks komponen untuk pengurutan
        comp_edges = [e for e in edges_sorted if e['u'] in comp and e['v'] in comp]
        max_lift_comp = max((e['lift'] for e in comp_edges), default=1.0)
        min_lift_comp = min((e['lift'] for e in comp_edges), default=1.0)
        components.append({
            'nodes': sorted(comp, key=lambda n: (-len(adj[n]), n)),
            'max_lift': max_lift_comp,
            'min_lift': min_lift_comp,
        })

    components.sort(key=lambda c: (-c['max_lift'], -len(c['nodes'])))

    # Hitung tata letak grid/lingkaran deterministik bebas tumpang tindih
    n_comp = len(components)
    cols_grid = min(3, max(1, math.ceil(math.sqrt(n_comp))))
    rows_grid = math.ceil(n_comp / cols_grid)
    spacing_x = 5.4
    spacing_y = 4.6

    nodes_info = {}
    cluster_hulls = []

    for idx, comp in enumerate(components):
        r_idx = idx // cols_grid
        c_idx = idx % cols_grid
        # Pusatkan baris terakhir bila jumlah kolom lebih sedikit
        items_in_row = cols_grid if r_idx < rows_grid - 1 else (n_comp - r_idx * cols_grid)
        cx = (c_idx - (items_in_row - 1) / 2.0) * spacing_x
        cy = ((rows_grid - 1) / 2.0 - r_idx) * spacing_y

        c_nodes = comp['nodes']
        k_n = len(c_nodes)
        # Topik dominan komponen
        topics_c = [classify_topic(n) for n in c_nodes]
        dom_topic = pd.Series(topics_c).value_counts().index[0]

        if k_n == 1:
            local_pos = [(cx, cy)]
            radius = 1.0
        elif k_n == 2:
            local_pos = [(cx - 1.15, cy), (cx + 1.15, cy)]
            radius = 1.85
        elif k_n >= 4 and len(adj[c_nodes[0]]) >= 3:
            # Tata letak bintang (hub di tengah, satelit melingkar)
            rad_ring = 1.55
            local_pos = [(cx, cy)]
            for j in range(1, k_n):
                ang = 2 * math.pi * (j - 1) / (k_n - 1) + math.pi / 6
                local_pos.append((cx + rad_ring * math.cos(ang), cy + rad_ring * math.sin(ang)))
            radius = 2.15
        else:
            rad_ring = 1.25 if k_n == 3 else 1.55
            local_pos = []
            for j in range(k_n):
                ang = 2 * math.pi * j / k_n + math.pi / 2
                local_pos.append((cx + rad_ring * math.cos(ang), cy + rad_ring * math.sin(ang)))
            radius = rad_ring + 0.75

        for node_name, pos in zip(c_nodes, local_pos):
            t_node = classify_topic(node_name)
            nodes_info[node_name] = {
                'pos': pos,
                'label': wrap_node_label(node_name, width=21, max_lines=3),
                'short_label': shorten_title(node_name, max_len=30),
                'topic': t_node,
                'deg': len(adj[node_name]),
            }

        lift_rng = (
            f"Lift: {comp['max_lift']:.1f}x"
            if abs(comp['max_lift'] - comp['min_lift']) < 0.5
            else f"Lift: {comp['min_lift']:.1f}x – {comp['max_lift']:.1f}x"
        )
        cluster_hulls.append({
            'center': (cx, cy),
            'radius': radius,
            'topic': dom_topic,
            'color': TOPIC_COLORS.get(dom_topic, '#64748B'),
            'title': f"{dom_topic.split('(')[0].strip()}\n({lift_rng})",
        })

    # Perkaya edge dengan warna topik
    for e in edges_sorted:
        e['topic'] = nodes_info[e['u']]['topic']

    return nodes_info, edges_sorted, cluster_hulls


def generate_association_visuals(
    rules_csv_path: str = DEFAULT_RULES_CSV,
    viz_dir: str = DEFAULT_VIZ_DIR,
) -> None:
    """Buat 05_network_graph_asosiasi.png dan 06_top_rules_asosiasi.png secara dinamis."""
    os.makedirs(viz_dir, exist_ok=True)
    if not os.path.exists(rules_csv_path):
        raise FileNotFoundError(f"File aturan asosiasi tidak ditemukan: {rules_csv_path}")

    df_rules = pd.read_csv(rules_csv_path)
    if len(df_rules) == 0:
        print("    ⚠ Tidak ada aturan asosiasi untuk divisualisasikan.")
        return

    df_rules = df_rules.sort_values('lift', ascending=False).reset_index(drop=True)

    # ------------------------------------------------------------------
    # 1. NETWORK GRAPH DINAMIS
    # ------------------------------------------------------------------
    print("    [Viz-1] Membuat Network Graph dinamis dari association_rules_global.csv...")
    nodes_info, edges_info, cluster_hulls = build_network_data(df_rules, max_edges=24)

    if nodes_info:
        xs_all = [d['pos'][0] for d in nodes_info.values()]
        ys_all = [d['pos'][1] for d in nodes_info.values()]
        max_lift_global = max(e['lift'] for e in edges_info)

        fig, ax = plt.subplots(figsize=(16, 11), facecolor='white')
        ax.set_facecolor('#fafbfc')

        # Gambar lingkaran latar komponen terhubung
        for hull in cluster_hulls:
            cx, cy = hull['center']
            r = hull['radius']
            col = hull['color']
            ax.add_patch(plt.Circle((cx, cy), r, color=col, alpha=0.06, zorder=1))
            ax.add_patch(plt.Circle((cx, cy), r, fill=False, edgecolor=col,
                                    alpha=0.28, linestyle='--', linewidth=1.2, zorder=1))
            ax.text(cx, cy + r + 0.25, hull['title'], fontsize=8.5, fontweight='bold',
                    color=col, ha='center', va='bottom',
                    bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                              edgecolor=col, alpha=0.92, lw=1.0), zorder=7)

        # Gambar edges
        for e in edges_info:
            x0, y0 = nodes_info[e['u']]['pos']
            x1, y1 = nodes_info[e['v']]['pos']
            col = TOPIC_COLORS.get(e['topic'], '#64748B')
            lw = 1.4 + 3.2 * (e['lift'] / max(max_lift_global, 1.0))
            ax.plot([x0, x1], [y0, y1], color=col, alpha=0.68, linewidth=lw, zorder=2)

            mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            ax.text(mx, my, f"Lift {e['lift']:.0f}x", fontsize=7.2, fontweight='bold',
                    color='#1e293b', ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.18', facecolor='white',
                              edgecolor=col, alpha=0.9, lw=0.7), zorder=3)

        # Gambar nodes
        for _, d in nodes_info.items():
            x, y = d['pos']
            col = TOPIC_COLORS.get(d['topic'], '#64748B')
            sz = 720 if d['deg'] >= 3 else 500
            ax.scatter(x, y, s=sz + 200, color=col, alpha=0.2, zorder=4)
            ax.scatter(x, y, s=sz, color=col, edgecolor='white', linewidth=2.2, zorder=5)
            ax.text(x, y, d['label'], fontsize=7.2, fontweight='bold', color='#0f172a',
                    ha='center', va='center', zorder=6,
                    bbox=dict(boxstyle='round,pad=0.22', facecolor='white',
                              edgecolor='#cbd5e1', alpha=0.92, lw=0.6))

        pad_x, pad_y = 2.6, 2.8
        ax.set_xlim(min(xs_all) - pad_x, max(xs_all) + pad_x)
        ax.set_ylim(min(ys_all) - pad_y, max(ys_all) + pad_y + 1.1)
        ax.axis('off')

        ax.set_title(
            f"Jaringan Asosiasi Peminjaman Buku (Data-Driven Network Graph — "
            f"{len(nodes_info)} Buku, {len(edges_info)} Koneksi)\n"
            f"UPA Perpustakaan Universitas Maritim Raja Ali Haji",
            fontsize=14, fontweight='bold', color='#0f172a', pad=14
        )

        present_topics = sorted({d['topic'] for d in nodes_info.values()})
        legend_handles = [
            Line2D([0], [0], marker='o', color='w',
                   markerfacecolor=TOPIC_COLORS.get(t, '#64748B'),
                   markersize=9.5, label=t)
            for t in present_topics
        ]
        leg = ax.legend(handles=legend_handles, loc='lower center', ncol=min(3, len(present_topics)),
                        fontsize=8.5, frameon=True, facecolor='white', edgecolor='#cbd5e1',
                        title="Klaster Bidang Ilmu / Topik", title_fontsize=9.5)
        leg.get_title().set_fontweight('bold')

        plt.tight_layout()
        out_net = os.path.join(viz_dir, '05_network_graph_asosiasi.png')
        plt.savefig(out_net, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"    ✓ Tersimpan: {out_net}")

    # ------------------------------------------------------------------
    # 2. TOP-N ASSOCIATION RULES BAR CHART DINAMIS
    # ------------------------------------------------------------------
    top_n = min(15, len(df_rules))
    print(f"    [Viz-2] Membuat Top {top_n} Rules Berwarna secara dinamis...")

    ant_col = 'antecedents' if 'antecedents' in df_rules.columns else 'antecedents_str'
    con_col = 'consequents' if 'consequents' in df_rules.columns else 'consequents_str'

    top_df = df_rules.head(top_n).copy()
    top_df['clean_label'] = [
        f"{shorten_title(r[ant_col], 30)} → {shorten_title(r[con_col], 30)}"
        for _, r in top_df.iterrows()
    ]
    top_df['topik'] = (top_df[ant_col].astype(str) + ' ' + top_df[con_col].astype(str)).apply(classify_topic)
    top_df['color'] = top_df['topik'].map(lambda t: TOPIC_COLORS.get(t, '#64748B'))

    fig, ax = plt.subplots(figsize=(15, max(6.5, top_n * 0.56)), facecolor='white')
    ax.set_facecolor('#fafbfc')

    y_pos = np.arange(len(top_df))
    bars = ax.barh(y_pos, top_df['lift'], color=top_df['color'],
                   edgecolor='white', alpha=0.92, height=0.66, zorder=3)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_df['clean_label'], fontsize=8.6, fontweight='medium')
    ax.invert_yaxis()
    ax.set_xlabel('Nilai Lift Ratio (Kekuatan Peminjaman Bersama)', fontweight='bold', fontsize=11)
    ax.set_title(f'Top {top_n} Aturan Asosiasi Peminjaman Buku Berdasarkan Nilai Lift\n'
                 f'UPA Perpustakaan Universitas Maritim Raja Ali Haji',
                 fontweight='bold', fontsize=13.5, color='#0f172a', pad=14)
    ax.grid(True, alpha=0.25, axis='x', zorder=1)

    max_lift_val = float(top_df['lift'].max())
    has_cnt = 'co_occurrence_count' in top_df.columns
    for bar, (_, r) in zip(bars, top_df.iterrows()):
        cnt_txt = f" | n={int(r['co_occurrence_count'])}" if has_cnt else ""
        ax.text(
            bar.get_width() + max_lift_val * 0.012,
            bar.get_y() + bar.get_height() / 2.0,
            f"Lift: {r['lift']:.1f}x | Conf: {r['confidence']*100:.0f}%{cnt_txt}",
            va='center', fontsize=8.0, fontweight='bold', color='#1e293b', zorder=4
        )

    ax.set_xlim(0, max_lift_val * 1.32)

    unique_topics = top_df['topik'].unique().tolist()
    legend_patches = [
        mpatches.Patch(color=TOPIC_COLORS.get(t, '#64748B'), label=t)
        for t in unique_topics
    ]
    leg = ax.legend(handles=legend_patches, loc='lower right', fontsize=8.8,
                    title="Bidang Ilmu / Fakultas", title_fontsize=9.8,
                    frameon=True, facecolor='white', edgecolor='#cbd5e1')
    leg.get_title().set_fontweight('bold')

    plt.tight_layout()
    out_bar = os.path.join(viz_dir, '06_top_rules_asosiasi.png')
    plt.savefig(out_bar, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    ✓ Tersimpan: {out_bar}")


if __name__ == '__main__':
    generate_association_visuals()
