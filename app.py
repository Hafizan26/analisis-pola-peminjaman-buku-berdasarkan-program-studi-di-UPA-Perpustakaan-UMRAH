#!/usr/bin/env python3
"""
================================================================================
Launcher Utama Dashboard Streamlit — LibMine UMRAH
================================================================================
Mendelegasikan eksekusi ke modul tunggal skrip/4_dashboard.py (Single Source of
Truth) agar tidak terjadi duplikasi kode antara app.py dan skrip/4_dashboard.py.

Jalankan:
  streamlit run app.py
"""

import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SKRIP_DIR = os.path.join(BASE_DIR, 'skrip')
if SKRIP_DIR not in sys.path:
    sys.path.insert(0, SKRIP_DIR)

from importlib import import_module

_dashboard_mod = import_module('4_dashboard')

if __name__ == '__main__':
    _dashboard_mod.render_dashboard()
