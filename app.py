"""
ProcureMind AI — Autonomous Procurement Intelligence (single-file simulation console).

Run:
    pip install -r requirements.txt
    streamlit run app.py

Fully offline. No API keys. All supplier data is synthetic and clearly labeled.
Pipeline: Purchase requests -> Supplier database -> Quotation extraction ->
          Scoring engine -> Multi-objective optimizer (NSGA-II) -> Approval interface.
Hard rules enforced in code:
  R1  No purchasing commitment without human approval.
  R2  All supplier data synthetic.
  R3  Every score is explainable (evidence + confidence + version).

This build is tolerant of older and newer Streamlit releases: no version-specific
widget kwargs are required, and every advanced API degrades gracefully.
"""
from __future__ import annotations

import csv
import hashlib
import html
import inspect
import io
import json
import os
import re
import time
import traceback
import wave
from dataclasses import dataclass, field, asdict
from datetime import datetime, date, timedelta
from typing import Any, Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ============================================================ constants
VERSION = "1.1.0"
LOG_PATH = os.path.join("logs", "app.log")

PAL = {
    "bg": "#070D1A", "surface": "#0E1B30", "overlay": "#13233C",
    "ink": "#E8EEF9", "muted": "#93A7C4", "line": "rgba(96,165,250,.22)",
    "cyan": "#22D3EE", "blue": "#38BDF8", "violet": "#A78BFA", "magenta": "#E879F9",
    "lime": "#A3E635", "green": "#34D399", "amber": "#FBBF24", "red": "#FB7185",
    "rose": "#F43F5E", "info": "#60A5FA",
}
SUP_COLORS = ["#22D3EE", "#A78BFA", "#FBBF24", "#34D399", "#F472B6"]

THRESHOLDS = {"auc_min": 0.80, "savings_min": 0.05, "review_rate_max": 0.50, "latency_ms_max": 2000}

STAGE_DEFS = [
    ("Purchase requests", "Requirement analysis"),
    ("Supplier database", "Supplier scoring"),
    ("Quotation extraction", "Quotation comparison"),
    ("Scoring engine", "Delivery-risk prediction"),
    ("Multi-objective optimizer", "Purchase-order drafting"),
    ("Approval interface", "Price benchmarking"),
]

DEFAULT_NOTE = (
    "Requesting 1,200 units of VX-42 precision servo actuators for the Q1 line refit. "
    "Need-by 2027-01-16. Budget cap USD 186,000. Prefer DAP terms; quotes may arrive in EUR/GBP — "
    "normalize everything to USD. Dual-source acceptable. New vendors require qualification."
)

SUPPLIERS_BASE = [
    dict(id="S1", name="Kronos Precision GmbH", short="Kronos", region="DE", flag="🇩🇪",
         currency="EUR", unit=148.50, freight=4.10, duty=0.0, lead=24, moq=200, capacity=900,
         quality=0.94, esg=0.78, ontime=0.97, defect=0.008, hist_n=128, region_risk=0.15,
         certs="ISO 9001 · ISO 14001", notes="PPAP level 3 on file. Tooling amortized."),
    dict(id="S2", name="Meridian Components Ltd", short="Meridian", region="UK", flag="🇬🇧",
         currency="GBP", unit=124.00, freight=3.80, duty=0.0, lead=18, moq=150, capacity=1200,
         quality=0.90, esg=0.66, ontime=0.93, defect=0.014, hist_n=84, region_risk=0.18,
         certs="ISO 9001", notes="Incumbent supplier. Last contract GBP 118.00/unit."),
    dict(id="S3", name="Shenzhen LumenTech Co", short="LumenTech", region="CN", flag="🇨🇳",
         currency="USD", unit=118.75, freight=6.50, duty=0.035, lead=31, moq=300, capacity=1500,
         quality=0.86, esg=0.58, ontime=0.88, defect=0.021, hist_n=210, region_risk=0.55,
         certs="ISO 9001", notes="Ocean freight assumed. Section-301 duty 3.5% included."),
    dict(id="S4", name="Aurora Fabricación SA", short="Aurora", region="MX", flag="🇲🇽",
         currency="USD", unit=132.40, freight=3.20, duty=0.0, lead=12, moq=100, capacity=700,
         quality=0.91, esg=0.83, ontime=0.95, defect=0.010, hist_n=46, region_risk=0.30,
         certs="ISO 9001 · IATF 16949", notes="Nearshore. USMCA duty-free. Road freight."),
    dict(id="S5", name="NovaParts OÜ", short="NovaParts", region="EE", flag="🇪🇪",
         currency="EUR", unit=139.00, freight=4.60, duty=0.0, lead=20, moq=120, capacity=1000,
         quality=0.92, esg=0.71, ontime=None, defect=None, hist_n=0, region_risk=0.22,
         certs="ISO 9001 (self-declared)", notes="NEW VENDOR — no delivery history. Quality is self-reported."),
]

SCENARIOS = {
    "q1": dict(label="Q1 Actuator Restock (normal)", idx=0, fx_stale=False, fx_vol=0.15,
               edges=["currency_mix", "missing_history"],
               desc="Baseline restock. Mixed-currency quotes; one unqualified vendor."),
    "fx": dict(label="FX Storm (stress)", idx=1, fx_stale=True, fx_vol=0.85,
               edges=["currency_mix", "stale_fx", "missing_history"],
               desc="Volatile FX with a 10-day-old rate snapshot. Extraction must flag, not guess."),
    "tie": dict(label="Tie-Break Boardroom", idx=2, fx_stale=False, fx_vol=0.20,
               edges=["weighted_score_tie", "missing_history"],
               desc="Aurora cloned to Meridian's profile — an exact composite tie. Policy T-2 resolves it."),
    "new": dict(label="New Vendor Gold-Rush", idx=3, fx_stale=False, fx_vol=0.25,
               edges=["missing_history_dominant", "currency_mix"],
               desc="NovaParts undercuts everyone with zero history. The gate must stay skeptical."),
    "adv": dict(label="Adversarial Quotes", idx=4, fx_stale=False, fx_vol=0.30,
               edges=["price_on_request", "total_mismatch", "expired_validity", "moq_over_demand"],
               desc="Missing price, conflicting totals, expired validity, MOQ above demand."),
}

PRESETS = {
    "Balanced (default)": dict(w_cost=45, w_risk=30, w_qual=15, w_esg=10, appetite=18),
    "Cost hunter":        dict(w_cost=75, w_risk=12, w_qual=8,  w_esg=5,  appetite=30),
    "Risk-averse":        dict(w_cost=20, w_risk=55, w_qual=18, w_esg=7,  appetite=10),
    "ESG lead":           dict(w_cost=25, w_risk=25, w_qual=15, w_esg=35, appetite=20),
}

FX_BASE = {"EUR": 1.085, "GBP": 1.267, "USD": 1.0}
REGION_LEAD_QUAL = 14  # extra qualification days for vendors without history

# ============================================================ streamlit compat helpers
try:
    _PLOT_PARAMS = inspect.signature(st.plotly_chart).parameters
except (TypeError, ValueError):
    _PLOT_PARAMS = {}

PLOT_CFG = {"displaylogo": False, "responsive": True,
            "modeBarButtonsToRemove": ["lasso2d", "select2d"],
            "toImageButtonOptions": {"format": "png", "scale": 2, "filename": "procuremind_chart"}}

def show_fig(fig: go.Figure) -> None:
    """Render a Plotly figure full-width on any Streamlit version, without version-specific kwargs risk."""
    fig.update_layout(autosize=True)
    wp = _PLOT_PARAMS.get("width")
    if wp is not None and ("str" in str(wp.annotation) or "Width" in str(wp.annotation)):
        try:
            st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
            return
        except (TypeError, ValueError):
            pass
        except Exception as e:
            if "width" not in str(e).lower():
                raise
    if "use_container_width" in _PLOT_PARAMS:
        try:
            st.plotly_chart(fig, use_container_width=True, config=PLOT_CFG)
            return
        except TypeError:
            pass
    st.plotly_chart(fig, config=PLOT_CFG)

def ui_toggle(label: str, key: str, help: str | None = None) -> bool:
    if hasattr(st, "toggle"):
        return st.toggle(label, key=key, help=help)
    return st.checkbox(label, key=key, help=help)

def toast(msg: str, icon: str | None = None) -> None:
    if hasattr(st, "toast"):
        try:
            st.toast(msg, icon=icon)
        except TypeError:
            st.toast(msg)

def rerun() -> None:
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        st.experimental_rerun()

# ============================================================ css
CSS = """
<style>
:root { color-scheme: dark; }
html, body, [data-testid="stAppViewContainer"] {
  background: #070D1A; color: #E8EEF9;
  font-family: "Segoe UI Variable Text","Segoe UI",system-ui,sans-serif;
}
[data-testid="stAppViewContainer"]::before {
  content:""; position:fixed; inset:-20%; z-index:0; pointer-events:none;
  background:
    radial-gradient(600px 420px at 12% 8%, rgba(34,211,238,.10), transparent 60%),
    radial-gradient(700px 520px at 88% 20%, rgba(167,139,250,.10), transparent 60%),
    radial-gradient(560px 420px at 55% 95%, rgba(232,121,249,.07), transparent 60%);
  animation: pmAurora 46s ease-in-out infinite alternate;
}
[data-testid="stAppViewContainer"]::after {
  content:""; position:fixed; inset:0; z-index:0; pointer-events:none; opacity:.05;
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='140' height='140'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='2'/%3E%3C/filter%3E%3Crect width='140' height='140' filter='url(%23n)' opacity='0.55'/%3E%3C/svg%3E");
}
@keyframes pmAurora { from{transform:translate3d(-1.5%,-1%,0) scale(1);} to{transform:translate3d(1.5%,1.5%,0) scale(1.05);} }
.block-container { position:relative; z-index:1; padding-top:1.1rem; padding-bottom:3rem; max-width:1500px; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#0B1526 0%,#0A1322 100%); border-right:1px solid rgba(96,165,250,.18); z-index:2; }
[data-testid="stSidebar"] * { color:#DCE6F5; }
::-webkit-scrollbar { width:10px; height:10px; }
::-webkit-scrollbar-track { background:#0A1322; }
::-webkit-scrollbar-thumb { background:linear-gradient(180deg,#22D3EE,#A78BFA); border-radius:8px; border:2px solid #0A1322; }
::-webkit-scrollbar-thumb:hover { background:linear-gradient(180deg,#67E8F9,#C4B5FD); }
h1,h2,h3,h4 { color:#E8EEF9; letter-spacing:.2px; }
h2 { font-size:1.15rem; margin-top:1.4rem; }
a { color:#22D3EE; }
.pm-brand { display:flex; align-items:center; gap:14px; }
.pm-logo { width:46px; height:46px; border-radius:13px; display:flex; align-items:center; justify-content:center;
  background:linear-gradient(135deg,#0EA5E9,#22D3EE 45%,#A78BFA); box-shadow:0 0 26px rgba(34,211,238,.45); font-size:24px; }
.pm-title { font-size:1.55rem; font-weight:800; letter-spacing:.3px;
  background:linear-gradient(90deg,#E8EEF9,#67E8F9 55%,#C4B5FD); -webkit-background-clip:text; background-clip:text; color:transparent; }
.pm-sub { color:#93A7C4; font-size:.78rem; letter-spacing:2.2px; text-transform:uppercase; margin-top:2px; }
.pm-chip { display:inline-flex; align-items:center; gap:7px; padding:5px 12px; border-radius:999px;
  border:1px solid rgba(96,165,250,.3); background:rgba(19,35,60,.75); font-size:.74rem; letter-spacing:1.2px;
  text-transform:uppercase; color:#C9D6EA; font-weight:600; }
.pm-dot { width:8px; height:8px; border-radius:50%; display:inline-block; }
.pm-pulse { animation:pmPulse 1.6s ease-in-out infinite; }
@keyframes pmPulse { 0%,100%{box-shadow:0 0 0 0 rgba(251,191,36,.55);} 50%{box-shadow:0 0 0 7px rgba(251,191,36,0);} }
.bdg { display:inline-block; padding:2px 9px; border-radius:999px; font-size:.62rem; font-weight:700;
  letter-spacing:1.4px; text-transform:uppercase; border:1px solid; vertical-align:middle; }
.bdg-sim { color:#67E8F9; border-color:rgba(34,211,238,.5); background:rgba(34,211,238,.09); }
.bdg-est { color:#C4B5FD; border-color:rgba(167,139,250,.5); background:rgba(167,139,250,.10); }
.bdg-ver { color:#6EE7B7; border-color:rgba(52,211,153,.5); background:rgba(52,211,153,.10); }
.bdg-warn { color:#FDE68A; border-color:rgba(251,191,36,.55); background:rgba(251,191,36,.10); }
.bdg-bad { color:#FDA4AF; border-color:rgba(244,63,94,.55); background:rgba(244,63,94,.10); }
.bdg-ok { color:#6EE7B7; border-color:rgba(52,211,153,.5); background:rgba(52,211,153,.08); }
.bdg-info { color:#93C5FD; border-color:rgba(96,165,250,.5); background:rgba(96,165,250,.10); }
.pm-card { background:linear-gradient(165deg,#0E1B30,#101F38 70%,#0E1B30); border:1px solid rgba(96,165,250,.20);
  border-radius:16px; padding:16px 18px; margin-bottom:12px; box-shadow:0 8px 26px rgba(2,8,20,.45); }
.pm-kpi { position:relative; overflow:hidden; }
.pm-kpi::before { content:""; position:absolute; left:0; top:0; bottom:0; width:3px; background:var(--acc,#22D3EE); }
.pm-kpi .k-label { color:#93A7C4; font-size:.68rem; text-transform:uppercase; letter-spacing:1.8px; font-weight:700; }
.pm-kpi .k-val { font-size:1.72rem; font-weight:800; margin:4px 0 2px; color:#E8EEF9; }
.pm-kpi .k-val small { font-size:.9rem; color:#93A7C4; font-weight:600; }
.pm-kpi .k-sub { color:#93A7C4; font-size:.75rem; }
.pm-kpi .k-ico { position:absolute; right:14px; top:12px; font-size:1.15rem; opacity:.9; }
.pm-strip { display:flex; gap:8px; flex-wrap:wrap; margin:8px 0 14px; }
.pm-stage { flex:1 1 150px; min-width:150px; background:rgba(14,27,48,.85); border:1px solid rgba(96,165,250,.20);
  border-radius:12px; padding:9px 11px; position:relative; }
.pm-stage .s-idx { color:#93A7C4; font-size:.62rem; letter-spacing:1.6px; font-weight:700; }
.pm-stage .s-name { font-size:.78rem; font-weight:700; color:#DCE6F5; margin:2px 0 5px; line-height:1.15; }
.pm-stage .s-meta { display:flex; align-items:center; gap:6px; font-size:.66rem; color:#93A7C4; }
.pm-stage.cur { border-color:#22D3EE; box-shadow:0 0 18px rgba(34,211,238,.35); animation:pmPulse 1.4s infinite; }
.pm-stage.pend { opacity:.45; }
.cb { height:6px; border-radius:4px; background:rgba(147,167,196,.18); overflow:hidden; flex:1; min-width:44px; }
.cb i { display:block; height:100%; border-radius:4px; }
.cb-hi i { background:linear-gradient(90deg,#34D399,#A3E635); }
.cb-md i { background:linear-gradient(90deg,#FBBF24,#F59E0B); }
.cb-lo i { background:linear-gradient(90deg,#FB7185,#F43F5E); }
.pm-tablewrap { overflow-x:auto; border:1px solid rgba(96,165,250,.20); border-radius:14px; margin:8px 0 14px;
  background:rgba(11,21,38,.72); }
table.pm-table { width:100%; border-collapse:collapse; font-size:.8rem; }
.pm-table th { text-align:left; color:#93A7C4; font-size:.64rem; text-transform:uppercase; letter-spacing:1.6px;
  padding:10px 12px; border-bottom:1px solid rgba(96,165,250,.25); background:rgba(19,35,60,.6); white-space:nowrap; }
.pm-table td { padding:9px 12px; border-bottom:1px solid rgba(96,165,250,.10); color:#DCE6F5; vertical-align:middle; }
.pm-table tr:last-child td { border-bottom:none; }
.pm-table tr:hover td { background:rgba(34,211,238,.05); }
.pm-table .num, .pm-table th.num { text-align:right; font-variant-numeric:tabular-nums; font-family:"Cascadia Code",Consolas,monospace; }
.ev { display:inline-block; font-family:"Cascadia Code",Consolas,monospace; font-size:.66rem; color:#67E8F9;
  border:1px dashed rgba(34,211,238,.45); border-radius:7px; padding:2px 7px; margin:2px 3px 2px 0; text-decoration:none; }
.ev:hover { background:rgba(34,211,238,.12); }
.pm-quote { font-family:"Cascadia Code",Consolas,monospace; font-size:.76rem; line-height:1.75; color:#C9D6EA;
  background:#0A1424; border:1px solid rgba(96,165,250,.22); border-radius:12px; padding:14px 16px; white-space:pre-wrap; }
.pm-quote mark { background:rgba(34,211,238,.22); color:#A5F3FC; border-bottom:1px solid #22D3EE; border-radius:3px; padding:0 2px; }
.pm-trace { border-left:2px solid rgba(34,211,238,.4); margin:6px 0 6px 6px; padding-left:16px; }
.pm-trace .t-item { position:relative; padding:5px 0; font-size:.78rem; color:#C9D6EA; }
.pm-trace .t-item::before { content:""; position:absolute; left:-21px; top:12px; width:8px; height:8px; border-radius:50%;
  background:#22D3EE; box-shadow:0 0 8px rgba(34,211,238,.7); }
.pm-trace .t-ts { color:#93A7C4; font-family:Consolas,monospace; font-size:.66rem; margin-right:8px; }
.pm-mix { display:flex; height:16px; border-radius:8px; overflow:hidden; border:1px solid rgba(96,165,250,.25); margin:6px 0; }
.pm-mix i { display:block; height:100%; }
.pm-legend { font-size:.72rem; color:#C9D6EA; display:flex; flex-wrap:wrap; gap:10px; }
.pm-po { background:linear-gradient(170deg,#0F1E36,#0C1830); border:1px solid rgba(96,165,250,.3); border-radius:16px;
  padding:20px 22px; position:relative; overflow:hidden; }
.pm-po .po-h { display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:8px; }
.pm-po .po-id { font-size:1.15rem; font-weight:800; color:#E8EEF9; }
.pm-stamp { position:absolute; right:18px; top:44px; transform:rotate(-11deg); font-size:1.5rem; font-weight:900;
  letter-spacing:4px; padding:6px 18px; border:3px solid; border-radius:10px; opacity:.9; }
.stamp-ok { color:#34D399; border-color:#34D399; text-shadow:0 0 18px rgba(52,211,153,.6); }
.stamp-no { color:#F43F5E; border-color:#F43F5E; text-shadow:0 0 18px rgba(244,63,94,.6); }
.pm-gate { border:1px solid rgba(251,191,36,.5); background:rgba(251,191,36,.08); border-radius:12px;
  padding:11px 15px; font-size:.8rem; color:#FDE68A; margin:10px 0; }
.pm-shield { border:1px solid rgba(244,63,94,.35); background:linear-gradient(160deg,rgba(244,63,94,.07),rgba(14,27,48,.9));
  border-radius:14px; padding:13px 16px; font-size:.76rem; color:#C9D6EA; }
.pm-shield b { color:#FDA4AF; letter-spacing:1px; }
.pm-shield li { margin:4px 0; }
.pm-ticker { display:flex; gap:10px; flex-wrap:wrap; }
.pm-tick { flex:1 1 150px; background:rgba(14,27,48,.85); border:1px solid rgba(96,165,250,.2); border-radius:12px; padding:9px 12px; }
.pm-tick .tk-n { color:#93A7C4; font-size:.62rem; letter-spacing:1.6px; text-transform:uppercase; font-weight:700; }
.pm-tick .tk-v { font-family:"Cascadia Code",Consolas,monospace; font-size:1.02rem; font-weight:700; color:#E8EEF9; }
.pm-tick .tk-d { font-size:.7rem; font-weight:700; }
.up { color:#34D399; } .dn { color:#FB7185; }
.pm-boot { border:1px solid rgba(34,211,238,.4); border-radius:16px; padding:18px 20px;
  background:linear-gradient(160deg,rgba(34,211,238,.06),rgba(14,27,48,.9)); box-shadow:0 0 34px rgba(34,211,238,.15); }
.pm-boot .b-title { font-size:.8rem; letter-spacing:2.4px; text-transform:uppercase; color:#67E8F9; font-weight:800; }
.pm-boot .b-log { font-family:"Cascadia Code",Consolas,monospace; font-size:.72rem; color:#93A7C4; margin-top:8px; line-height:1.7; }
.pm-progress { height:5px; background:rgba(147,167,196,.15); border-radius:3px; margin-top:12px; overflow:hidden; }
.pm-progress i { display:block; height:100%; background:linear-gradient(90deg,#22D3EE,#A78BFA,#E879F9); border-radius:3px;
  transition:width .3s; box-shadow:0 0 12px rgba(34,211,238,.8); }
.pm-empty { text-align:center; color:#93A7C4; padding:26px; border:1px dashed rgba(96,165,250,.3); border-radius:14px; font-size:.82rem; }
div[data-testid="stExpander"] { background:rgba(14,27,48,.7); border:1px solid rgba(96,165,250,.2); border-radius:14px; margin-bottom:10px; }
div[data-testid="stExpander"] summary { color:#DCE6F5; font-weight:600; font-size:.86rem; }
div[data-testid="stExpander"] summary:hover { color:#67E8F9; }
.stButton > button, .stDownloadButton > button { width:100%; border-radius:11px; border:1px solid rgba(96,165,250,.35);
  background:rgba(19,35,60,.8); color:#DCE6F5; font-weight:600; transition:all .15s; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color:#22D3EE; color:#A5F3FC;
  box-shadow:0 0 16px rgba(34,211,238,.25); transform:translateY(-1px); }
.stButton > button[kind="primary"] { background:linear-gradient(90deg,#0EA5E9,#22D3EE); color:#04121F; border:none; font-weight:800; }
.stButton > button[kind="primary"]:hover { box-shadow:0 0 22px rgba(34,211,238,.55); color:#04121F; }
[data-testid="stPlotlyChart"], [data-testid="stPlotlyChart"] > div, [data-testid="stPlotlyChart"] iframe { width:100% !important; }
div[data-baseweb="select"] > div { background:rgba(19,35,60,.85); border-color:rgba(96,165,250,.3); color:#E8EEF9; }
div[data-baseweb="popover"] ul { background:#13233C !important; }
div[data-baseweb="popover"] li { color:#DCE6F5 !important; }
div[data-baseweb="popover"] li:hover { background:rgba(34,211,238,.12) !important; }
[data-baseweb="tag"] { background:rgba(34,211,238,.18) !important; }
[data-baseweb="slider"] [role="slider"] { background:#22D3EE !important; box-shadow:0 0 10px rgba(34,211,238,.6); }
[data-baseweb="slider"] > div > div > div { background:linear-gradient(90deg,#0EA5E9,#22D3EE) !important; }
[data-testid="stSlider"] label, [data-testid="stSelectbox"] label, [data-testid="stNumberInput"] label,
[data-testid="stTextArea"] label, [data-testid="stTextInput"] label, [data-testid="stMultiSelect"] label,
[data-testid="stToggle"] label, [data-testid="stCheckbox"] label, [data-testid="stRadio"] label { color:#C9D6EA !important; font-size:.8rem !important; }
[data-baseweb="input"], [data-baseweb="textarea"] { background:rgba(19,35,60,.85) !important; border-color:rgba(96,165,250,.3) !important; }
[data-baseweb="input"] input, [data-baseweb="textarea"] textarea { color:#E8EEF9 !important; -webkit-text-fill-color:#E8EEF9; }
[data-testid="stAlert"] { border-radius:12px; border:1px solid rgba(96,165,250,.3); }
[data-testid="stAudio"] { position:absolute; height:0; width:0; opacity:0; pointer-events:none; overflow:hidden; }
[data-testid="stToast"] { background:#13233C; color:#E8EEF9; border:1px solid rgba(34,211,238,.4); }
.pm-side-h { color:#67E8F9 !important; font-size:.66rem !important; letter-spacing:2.4px; text-transform:uppercase;
  font-weight:800; margin:14px 0 4px; }
hr { border-color:rgba(96,165,250,.18); }
.pm-anchor { scroll-margin-top:80px; }
</style>
"""

# ============================================================ small utils
def esc(x: Any) -> str:
    """HTML-escape any value."""
    return html.escape(str(x))

def money(v: float, dec: int = 0) -> str:
    return f"${v:,.{dec}f}"

def pct(v: float, dec: int = 1) -> str:
    return f"{v * 100:.{dec}f}%"

def badge(txt: str, kind: str = "sim") -> str:
    return f'<span class="bdg bdg-{kind}">{esc(txt)}</span>'

def conf_bar(v: float) -> str:
    cls = "cb-hi" if v >= 0.8 else ("cb-md" if v >= 0.6 else "cb-lo")
    return (f'<span style="display:inline-flex;align-items:center;gap:7px;min-width:110px">'
            f'<span class="cb {cls}"><i style="width:{max(2, min(100, v * 100)):.0f}%"></i></span>'
            f'<span style="font-family:Consolas,monospace;font-size:.68rem;color:#93A7C4">{v:.2f}</span></span>')

def status_chip(s: str) -> str:
    m = {"ok": ("OK", "ok", PAL["green"]), "needs_review": ("REVIEW", "warn", PAL["amber"]),
         "failed": ("FAILED", "bad", PAL["rose"])}
    t, k, c = m.get(s, (s, "info", PAL["info"]))
    return f'<span class="bdg bdg-{k}"><span class="pm-dot" style="background:{c};margin-right:5px"></span>{t}</span>'

def table_html(cols: list[str], rows: list[list[str]], num_cols: set[int] | None = None) -> str:
    num_cols = num_cols or set()
    th = "".join(f'<th class="{"num" if i in num_cols else ""}">{c}</th>' for i, c in enumerate(cols))
    trs = []
    for r in rows:
        tds = "".join(f'<td class="{"num" if i in num_cols else ""}">{c}</td>' for i, c in enumerate(r))
        trs.append(f"<tr>{tds}</tr>")
    return f'<div class="pm-tablewrap"><table class="pm-table"><thead><tr>{th}</tr></thead><tbody>{"".join(trs)}</tbody></table></div>'

def spark_svg(vals: list[float], color: str, w: int = 130, h: int = 34) -> str:
    if len(vals) < 2:
        return ""
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1.0
    pts = " ".join(f"{i / (len(vals) - 1) * w:.1f},{h - 3 - (v - lo) / rng * (h - 8):.1f}" for i, v in enumerate(vals))
    lx, ly = pts.split()[-1].split(",")
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="vertical-align:middle">'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.8" stroke-linejoin="round"/>'
            f'<circle cx="{lx}" cy="{ly}" r="2.6" fill="{color}"/></svg>')

def mix_bar(alloc: dict[str, float], sups: list[dict]) -> str:
    segs, legend = [], []
    for s in sups:
        share = alloc.get(s["id"], 0.0)
        if share > 0.004:
            segs.append(f'<i style="width:{share * 100:.2f}%;background:{s["color"]}" title="{esc(s["short"])} {share:.0%}"></i>')
            legend.append(f'<span><span class="pm-dot" style="background:{s["color"]};margin-right:5px"></span>'
                          f'{esc(s["short"])} <b>{share:.0%}</b></span>')
    return f'<div class="pm-mix">{"".join(segs)}</div><div class="pm-legend">{"".join(legend)}</div>'

def log_event(level: str, msg: str, **ctx: Any) -> None:
    """Structured JSON-line logging with a run id; readable console mirror."""
    rec = dict(ts=datetime.now().isoformat(timespec="seconds"), level=level,
               run_id=st.session_state.get("active_run", "boot"), msg=msg, **ctx)
    line = json.dumps(rec, default=str)
    print(f"[ProcureMind] {level.upper():7s} {msg}")
    try:
        os.makedirs("logs", exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError as e:
        toast(f"Log file unavailable: {e}", icon="⚠️")

@st.cache_data(show_spinner=False)
def sound_bytes(kind: str) -> bytes:
    """Tiny synthesized UI chimes (offline, no assets)."""
    specs = {"stage": ([660.0], 0.09), "success": ([523.25, 659.25, 783.99], 0.28),
             "reject": ([220.0, 174.61], 0.24), "alert": ([440.0, 440.0], 0.14)}
    freqs, dur = specs.get(kind, ([660.0], 0.09))
    sr = 22050
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    sig = sum(np.sin(2 * np.pi * f * t) for f in freqs) / len(freqs)
    env = np.minimum(1.0, np.linspace(0, 9, len(t))) * np.exp(-3.2 * t / dur)
    a = (sig * env * 0.16 * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(a.tobytes())
    return buf.getvalue()

def play(kind: str) -> None:
    slot = st.session_state.get("sound_slot")
    if slot is None or not st.session_state.get("sound_on", True):
        return
    try:
        try:
            slot.audio(sound_bytes(kind), format="audio/wav", autoplay=True)
        except TypeError:
            slot.audio(sound_bytes(kind), format="audio/wav")
    except Exception as e:
        log_event("warning", "audio playback skipped", detail=str(e)[:120])

# ============================================================ synthetic data
@st.cache_data(show_spinner=False)
def gen_scenario(scenario_key: str, seed: int, noise: str) -> dict:
    """Deterministic synthetic scenario: same (scenario, seed, noise) -> identical data."""
    sc = SCENARIOS[scenario_key]
    nidx = {"low": 0, "medium": 1, "high": 2}[noise]
    rng = np.random.default_rng(seed * 7919 + sc["idx"] * 104729 + nidx * 31)
    jit = {"low": 0.006, "medium": 0.015, "high": 0.035}[noise]
    sups = []
    for i, base in enumerate(SUPPLIERS_BASE):
        s = dict(base)
        s["color"] = SUP_COLORS[i]
        s["unit"] = round(s["unit"] * (1 + rng.normal(0, jit)), 2)
        s["quality"] = float(np.clip(s["quality"] + rng.normal(0, jit), 0.5, 0.99))
        s["esg"] = float(np.clip(s["esg"] + rng.normal(0, jit), 0.2, 0.99))
        if s["ontime"] is not None:
            s["ontime"] = float(np.clip(s["ontime"] + rng.normal(0, jit / 2), 0.6, 0.999))
            s["defect"] = float(np.clip(s["defect"] * (1 + rng.normal(0, jit * 8)), 0.001, 0.09))
        s["hist_series"] = [float(np.clip((s["ontime"] or 0.9) + rng.normal(0, 0.02), 0.6, 1.0)) for _ in range(12)]
        s["compliance_ok"] = True
        s["price_on_request"] = False
        s["total_conflict"] = False
        s["valid_days"] = 25
        sups.append(s)
    if scenario_key == "fx":
        fx = {"EUR": 1.121, "GBP": 1.304, "USD": 1.0}
        fx_asof = (date.today() - timedelta(days=10)).isoformat()
    else:
        fx = dict(FX_BASE)
        fx_asof = (date.today() - timedelta(days=1)).isoformat()
    if scenario_key == "tie":
        m, a = sups[1], sups[3]
        for k in ("unit", "freight", "duty", "lead", "quality", "esg", "ontime", "defect", "region_risk"):
            a[k] = m[k]
        a["currency"] = m["currency"]
    if scenario_key == "new":
        sups[4]["unit"] = 128.0
        sups[4]["capacity"] = 1600
    if scenario_key == "adv":
        sups[2]["price_on_request"] = True
        sups[4]["total_conflict"] = True
        sups[0]["valid_days"] = -6
        sups[1]["moq"] = 1500
    for s in sups:
        s["quote_text"] = build_quote_text(s, scenario_key)
    return dict(key=scenario_key, meta=sc, suppliers=sups, fx=fx, fx_asof=fx_asof,
                fx_vol=sc["fx_vol"], fx_stale=sc["fx_stale"], seed=seed, noise=noise)

def build_quote_text(s: dict, scenario_key: str) -> str:
    cur = s["currency"]
    valid = (date.today() + timedelta(days=s["valid_days"])).isoformat()
    price_line = (f"Unit price: {cur} {s['unit']:.2f} per unit"
                  if not s["price_on_request"] else "Unit price: on request (contact sales desk)")
    stated = s["unit"] * 1200 * (0.93 if s["total_conflict"] else 1.0)
    return (f"QUOTATION Q-{s['id']}-2612 — {s['name']}\n"
            f"Date: {date.today().isoformat()}\n"
            f"Line: VX-42 precision servo actuator\n"
            f"{price_line}\n"
            f"MOQ: {s['moq']} units\n"
            f"Lead time: {s['lead']} days after PO\n"
            f"Incoterms: DAP Vantor DC-7\n"
            f"Valid until: {valid}\n"
            f"Stated total (1,200 units): {cur} {stated:,.2f}\n"
            f"Notes: {s['notes']}")

@st.cache_data(show_spinner=False)
def gen_training(seed: int, noise: str) -> dict:
    """Synthetic tabular delivery outcomes for the gradient-boosted risk model."""
    nidx = {"low": 0, "medium": 1, "high": 2}[noise]
    rng = np.random.default_rng(seed * 104729 + 17 + nidx)
    n = 900
    ontime = np.clip(rng.beta(9, 1.6, n), 0.5, 1.0)
    defect = np.clip(rng.beta(1.4, 26, n) * (1 + 0.5 * nidx), 0.0, 0.12)
    slack = rng.normal(10, 9, n)
    util = rng.uniform(0.35, 1.05, n)
    hist = rng.integers(0, 240, n).astype(float)
    region = rng.uniform(0, 1, n)
    fxvol = rng.uniform(0, 1, n)
    logit = (-3.1 + 5.6 * (1 - ontime) + 9.0 * defect - 0.085 * slack
             + 2.1 * (util > 0.92) + 1.15 * region + 0.7 * fxvol - 0.004 * hist)
    p = 1 / (1 + np.exp(-logit))
    late = (rng.random(n) < p).astype(int)
    flip = rng.random(n) < (0.015 * nidx)
    late = np.where(flip, 1 - late, late)
    X = np.column_stack([ontime, defect, slack, util, hist, region, fxvol])
    cut = 720
    return dict(X=X[:cut], y=late[:cut], Xt=X[cut:], yt=late[cut:],
                checksum=hashlib.sha256(X.tobytes() + late.tobytes()).hexdigest()[:16])

def auc_np(y: np.ndarray, s: np.ndarray) -> float:
    """Rank-based ROC AUC with tie handling (pure numpy)."""
    pos, neg = y == 1, y == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), float)
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))

FEATURES = ["on-time rate", "defect rate", "lead slack (days)", "capacity load", "history size", "region risk", "FX volatility"]

def rules_predict(X: np.ndarray) -> np.ndarray:
    """Level-1 transparent logistic rule (also the Level-3 fallback)."""
    ontime, defect, slack, util, hist, region, fxvol = X.T
    logit = (-3.1 + 5.6 * (1 - ontime) + 9.0 * defect - 0.085 * slack
             + 2.1 * (util > 0.92) + 1.15 * region + 0.7 * fxvol - 0.004 * hist)
    return 1 / (1 + np.exp(-logit))

@st.cache_resource(show_spinner=False)
def get_model(seed: int, noise: str, engine: str) -> dict:
    """Lazy model registry entry. Trains HistGradientBoosting on CPU in <1s; degrades to rules."""
    data = gen_training(seed, noise)
    bundle = dict(mode="rules", model=None, version="rules-1.0", features=FEATURES,
                  rows=len(data["y"]), checksum=data["checksum"], notice=None,
                  medians=np.median(data["X"], axis=0))
    if engine == "ml":
        try:
            from sklearn.ensemble import HistGradientBoostingClassifier
            m = HistGradientBoostingClassifier(max_iter=120, max_depth=3, learning_rate=0.08,
                                               l2_regularization=1.0, random_state=seed)
            m.fit(data["X"], data["y"])
            raw = m.predict_proba(data["Xt"])[:, 1]
            bundle.update(mode="ml", model=m, version="hgb-1.1")
        except Exception as e:
            raw = rules_predict(data["Xt"])
            bundle["notice"] = f"ML engine unavailable ({type(e).__name__}) — Level 3 fallback: transparent rules active."
            log_event("warning", "ML fallback engaged", reason=str(e)[:160])
    else:
        raw = rules_predict(data["Xt"])
    auc = auc_np(data["yt"], raw)
    rng = np.random.default_rng(seed + 5)
    boots = []
    for _ in range(200):
        idx = rng.integers(0, len(raw), len(raw))
        boots.append(auc_np(data["yt"][idx], raw[idx]))
    edges = np.quantile(raw, np.linspace(0, 1, 6))
    edges[0] -= 1e-9; edges[-1] += 1e-9
    centers, rates, counts = [], [], []
    for k in range(5):
        msk = (raw >= edges[k]) & (raw < edges[k + 1])
        if msk.sum() > 0:
            centers.append(float(raw[msk].mean()))
            rates.append(float((data["yt"][msk].sum() + 1) / (msk.sum() + 2)))
            counts.append(int(msk.sum()))
    rates = list(np.maximum.accumulate(rates))
    bundle.update(auc=auc, auc_ci=(float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))),
                  cal_centers=centers, cal_rates=rates, cal_counts=counts)
    return bundle

def predict(bundle: dict, X: np.ndarray) -> np.ndarray:
    raw = bundle["model"].predict_proba(X)[:, 1] if bundle["model"] is not None else rules_predict(X)
    if bundle["cal_centers"]:
        return np.interp(raw, bundle["cal_centers"], bundle["cal_rates"])
    return raw

# ============================================================ extraction
MONEY_RE = r"([0-9][0-9,]*\.?[0-9]*)"

def parse_quote(text: str) -> dict:
    """Deterministic offline extractor (simulated LLM span extraction). Returns fields + spans + confidence."""
    fields: dict[str, dict] = {}
    def grab(name: str, pattern: str, cast: Callable, conf: float = 0.97) -> None:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            g = m.group(1)
            fields[name] = dict(value=cast(g.replace(",", "")), conf=conf, span=(m.start(1), m.end(1)), raw=g)
        else:
            fields[name] = dict(value=None, conf=0.30, span=None, raw="— not found —")
    grab("unit_price", rf"Unit price:\s*(?:EUR|GBP|USD)?\s*{MONEY_RE}", float)
    grab("lead_days", r"Lead time:\s*(\d+)\s*days", int)
    grab("moq", r"MOQ:\s*(\d+)", int)
    grab("stated_total", rf"Stated total[^:]*:\s*(?:EUR|GBP|USD)?\s*{MONEY_RE}", float, conf=0.93)
    m = re.search(r"Valid until:\s*(\d{4}-\d{2}-\d{2})", text)
    fields["valid_until"] = dict(value=m.group(1) if m else None, conf=0.97 if m else 0.3,
                                 span=(m.start(1), m.end(1)) if m else None, raw=m.group(1) if m else "—")
    m = re.search(r"Unit price:\s*(EUR|GBP|USD)", text)
    fields["currency"] = dict(value=m.group(1) if m else None, conf=0.98 if m else 0.3,
                              span=(m.start(1), m.end(1)) if m else None, raw=m.group(1) if m else "—")
    m = re.search(r"Incoterms:\s*([A-Z]{3})", text)
    fields["incoterm"] = dict(value=m.group(1) if m else None, conf=0.95 if m else 0.3,
                              span=(m.start(1), m.end(1)) if m else None, raw=m.group(1) if m else "—")
    return fields

def highlight_doc(text: str, fields: dict) -> str:
    spans = sorted(f["span"] for f in fields.values() if f["span"])
    out, cur = [], 0
    for a, b in spans:
        if a < cur:
            continue
        out.append(esc(text[cur:a])); out.append(f"<mark>{esc(text[a:b])}</mark>"); cur = b
    out.append(esc(text[cur:]))
    return "".join(out)

# ============================================================ stage results
@dataclass
class StageResult:
    idx: int
    name: str
    capability: str
    status: str = "ok"
    confidence: float = 0.95
    ms: float = 0.0
    warnings: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    payload: dict = field(default_factory=dict)

def worse(a: str, b: str) -> str:
    order = {"ok": 0, "needs_review": 1, "failed": 2}
    return a if order[a] >= order[b] else b

# ============================================================ NSGA-II (vectorized)
def nds(F: np.ndarray) -> tuple[np.ndarray, list[list[int]]]:
    """Fast non-dominated sort via broadcast domination matrix."""
    n = len(F)
    dom = (F[:, None, :] <= F[None, :, :]).all(-1) & (F[:, None, :] < F[None, :, :]).any(-1)
    S = [np.where(dom[i])[0] for i in range(n)]
    nin = dom.sum(0)
    ranks = np.full(n, -1, int)
    fronts: list[list[int]] = []
    cur = np.where(nin == 0)[0].tolist()
    r = 0
    while cur:
        fronts.append(cur)
        for i in cur:
            ranks[i] = r
        nxt = []
        for i in cur:
            for j in S[i]:
                nin[j] -= 1
                if nin[j] == 0:
                    nxt.append(int(j))
        cur = nxt
        r += 1
    return ranks, fronts

def crowding(F: np.ndarray, idx: list[int]) -> np.ndarray:
    m = len(idx)
    if m <= 2:
        return np.full(m, np.inf)
    sub = F[idx]
    d = np.zeros(m)
    for k in range(F.shape[1]):
        o = np.argsort(sub[:, k])
        rng = sub[o[-1], k] - sub[o[0], k]
        if rng > 1e-12:
            d[o[1:-1]] += (sub[o[2:], k] - sub[o[:-2], k]) / rng
        d[o[0]] = np.inf; d[o[-1]] = np.inf
    return d

def repair(x: np.ndarray, caps: np.ndarray, moqs: np.ndarray, elig: np.ndarray) -> np.ndarray:
    x = x.copy()
    x[~elig] = 0.0
    x[x < 0.035] = 0.0
    for i in range(len(x)):
        if x[i] > 0:
            x[i] = min(x[i], caps[i])
            if x[i] < moqs[i]:
                x[i] = moqs[i] if moqs[i] <= caps[i] else 0.0
    s = x.sum()
    if s <= 0:
        j = int(np.argmax(np.where(elig, caps, 0)))
        x[j] = min(1.0, caps[j]); s = x[j]
    for _ in range(6):
        x = x / s
        over = x > caps
        if not over.any():
            break
        excess = float((x[over] - caps[over]).sum())
        x[over] = caps[over]
        free = (~over) & (x > 0)
        if free.any():
            x[free] += excess * x[free] / x[free].sum()
        s = x.sum()
    x = np.minimum(x, caps)
    return x / x.sum()

def finalize_units(x: np.ndarray, qty: int, caps_u: np.ndarray, moqs_u: np.ndarray, elig: np.ndarray) -> np.ndarray:
    """Round shares to integer units honoring eligibility, capacity and MOQ; keep the sum exact."""
    n = len(x)
    caps_eff = np.where(elig, caps_u, 0).astype(int)
    raw = np.maximum(x, 0) * qty
    u = np.minimum(np.floor(raw).astype(int), caps_eff)
    rem = int(qty - u.sum())
    order = np.argsort(-(raw - np.floor(raw)))
    while rem > 0:
        moved = False
        for j in order:
            if rem <= 0:
                break
            if u[j] < caps_eff[j]:
                u[j] += 1; rem -= 1; moved = True
        if not moved:
            break
    for i in range(n):
        if 0 < u[i] < moqs_u[i]:
            give = int(u[i]); u[i] = 0
            active = [j for j in range(n) if u[j] > 0 and u[j] < caps_eff[j]]
            for _ in range(give):
                pool = active if active else [j for j in range(n) if u[j] < caps_eff[j]]
                if not pool:
                    break
                j = max(pool, key=lambda j: caps_eff[j] - u[j])
                u[j] += 1
                active = [j for j in range(n) if u[j] > 0 and u[j] < caps_eff[j]]
    diff = int(qty - u.sum())
    guard = 0
    while diff != 0 and guard < 4 * qty + 10:
        guard += 1
        if diff > 0:
            cands = [j for j in range(n) if u[j] < caps_eff[j] and (u[j] >= moqs_u[j] or (u[j] == 0 and moqs_u[j] <= 1))]
            if not cands:
                cands = [j for j in range(n) if u[j] < caps_eff[j]]
            if not cands:
                break
            j = max(cands, key=lambda j: caps_eff[j] - u[j])
            u[j] += 1; diff -= 1
        else:
            cands = [j for j in range(n) if u[j] > 0 and (u[j] - 1 >= moqs_u[j] or u[j] - 1 == 0)]
            if not cands:
                cands = [j for j in range(n) if u[j] > 0]
            if not cands:
                break
            j = max(cands, key=lambda j: u[j])
            u[j] -= 1; diff += 1
    return np.clip(u, 0, caps_eff)

def nsga2(landed: np.ndarray, p: np.ndarray, qual: np.ndarray, caps: np.ndarray,
          moqs: np.ndarray, elig: np.ndarray, qty: int, seed: int,
          pop: int = 64, gens: int = 34) -> np.ndarray:
    """Return the first-front allocation matrix (shares sum to 1 per row)."""
    rng = np.random.default_rng(seed * 31 + qty)
    ei = np.where(elig)[0]
    P = rng.dirichlet(np.ones(len(landed)) * 0.7, pop)
    for k in range(min(pop, len(ei) * 2)):
        P[k] = 0.0
        P[k, ei[k % len(ei)]] = 1.0
    P = np.array([repair(r, caps, moqs, elig) for r in P])
    def objs(X: np.ndarray) -> np.ndarray:
        C = (X @ landed) * qty
        R = X @ p + 0.06 * (X * X).sum(1)
        Q = -(X @ qual)
        return np.column_stack([C, R, Q])
    for _ in range(gens):
        F = objs(P)
        ranks, fronts = nds(F)
        crow = np.zeros(pop)
        for fr in fronts:
            crow[fr] = crowding(F, fr)
        kids = []
        while len(kids) < pop:
            a, b = rng.integers(0, pop, 2), rng.integers(0, pop, 2)
            pa = a[0] if (ranks[a[0]], -crow[a[0]]) < (ranks[a[1]], -crow[a[1]]) else a[1]
            pb = b[0] if (ranks[b[0]], -crow[b[0]]) < (ranks[b[1]], -crow[b[1]]) else b[1]
            w = rng.random(len(landed))
            child = w * P[pa] + (1 - w) * P[pb]
            if rng.random() < 0.85:
                child = child + rng.normal(0, 0.08, len(landed))
            kids.append(repair(np.clip(child, 0, None), caps, moqs, elig))
        comb = np.vstack([P, np.array(kids)])
        Fc = objs(comb)
        rc, fc = nds(Fc)
        cc = np.zeros(len(comb))
        for fr in fc:
            cc[fr] = crowding(Fc, fr)
        keep = sorted(range(len(comb)), key=lambda i: (rc[i], -cc[i]))[:pop]
        P = comb[keep]
    F = objs(P)
    ranks, fronts = nds(F)
    return P[fronts[0]]

# ============================================================ pipeline
def compute_pipeline(params: dict, sc: dict, bundle: dict) -> dict:
    """Pure, deterministic end-to-end pipeline. Returns full typed result dict."""
    t_all = time.perf_counter()
    stages: list[StageResult] = []
    trace: list[dict] = []
    evidence: list[dict] = []
    ev_n = 0

    def add_ev(stage: int, kind: str, label: str, detail: str) -> str:
        nonlocal ev_n
        ev_n += 1
        eid = f"E{stage}-{ev_n:02d}"
        evidence.append(dict(id=eid, stage=stage, kind=kind, label=label, detail=detail))
        return eid

    def tr(stage: int, msg: str, evs: list[str]) -> None:
        trace.append(dict(stage=stage, ts=datetime.now().strftime("%H:%M:%S"), msg=msg, evidence=evs))

    qty = int(params["qty"]); budget = float(params["budget"])
    weights_raw = np.array([params["w_cost"], params["w_risk"], params["w_qual"], params["w_esg"]], float)
    wsum = weights_raw.sum()
    w = weights_raw / wsum if wsum > 0 else np.full(4, 0.25)
    appetite = params["appetite"] / 100.0
    sups = [dict(s) for s in sc["suppliers"]]

    # ---- Stage 1 · requirement analysis
    t0 = time.perf_counter()
    s1 = StageResult(1, *STAGE_DEFS[0])
    note = params["pr_note"]
    mq = re.search(r"([\d,]{2,9})\s*units", note)
    md = re.search(r"(\d{4}-\d{2}-\d{2})", note)
    mb = re.search(r"USD\s*([\d,]+)", note)
    parsed_qty = int(mq.group(1).replace(",", "")) if mq else None
    need_by = md.group(1) if md else None
    parsed_budget = float(mb.group(1).replace(",", "")) if mb else None
    days_to = ((date.fromisoformat(need_by) - date.today()).days + params["shift"]) if need_by else 45 + params["shift"]
    if parsed_qty and parsed_qty != qty:
        s1.warnings.append(f"Note says {parsed_qty:,} units; sidebar override applies {qty:,}. Override is explicit, not a guess.")
        s1.status = "needs_review"; s1.confidence = 0.82
    if days_to < 14:
        s1.warnings.append(f"Urgency HIGH: effective need-by in {days_to} days (<14). Expedite fees likely.")
        s1.status = "needs_review"; s1.confidence = min(s1.confidence, 0.8)
    if days_to < 0:
        s1.warnings.append("Effective need-by is in the past — schedule infeasible without expedite.")
        s1.status = "needs_review"; s1.confidence = min(s1.confidence, 0.6)
    if "EUR" in note or "GBP" in note:
        s1.warnings.append("Mixed-currency quotations anticipated (EUR/GBP) — FX normalization required downstream.")
    e1 = add_ev(1, "span", "Requirement note", note)
    e2 = add_ev(1, "rule", "Range validation", f"qty={qty:,} (100–5,000) · budget={money(budget)} · days_to_need={days_to}")
    s1.evidence = [e1, e2]
    s1.payload = dict(parsed_qty=parsed_qty, need_by=need_by, parsed_budget=parsed_budget,
                      days_to=days_to, qty=qty, budget=budget)
    s1.ms = (time.perf_counter() - t0) * 1000
    stages.append(s1); tr(1, f"Requirement normalized: {qty:,}u VX-42, need-by in {days_to}d, cap {money(budget)}.", s1.evidence)

    # ---- FX + extraction prep (used by stages 2/3/4/5)
    fx = dict(sc["fx"]); fx_asof = sc["fx_asof"]
    if not params["lock_fx"] and st.session_state.get("fx_live"):
        fx = {k: float(v[-1]) for k, v in st.session_state["fx_live"].items() if k in FX_BASE}
        fx["USD"] = 1.0
        fx_asof = datetime.now().strftime("%Y-%m-%d %H:%M") + " (live sim feed)"
    fx_age = (date.today() - date.fromisoformat(sc["fx_asof"])).days if params["lock_fx"] else 0

    for s in sups:
        s["extraction"] = parse_quote(s["quote_text"])
        f = s["extraction"]
        s["unit_usd"] = (f["unit_price"]["value"] * fx.get(f["currency"]["value"] or "USD", 1.0)
                         if f["unit_price"]["value"] else None)
        s["landed"] = (s["unit_usd"] * (1 + s["duty"]) + s["freight"]) if s["unit_usd"] else None
        s["eff_lead"] = s["lead"] + (REGION_LEAD_QUAL if s["hist_n"] == 0 else 0)
        s["valid_ok"] = bool(f["valid_until"]["value"] and date.fromisoformat(f["valid_until"]["value"]) >= date.today())
        s["total_ok"] = True
        if f["stated_total"]["value"] and f["unit_price"]["value"]:
            expect = f["unit_price"]["value"] * 1200
            if abs(f["stated_total"]["value"] - expect) / expect > 0.01:
                s["total_ok"] = False
        reasons = []
        if s["id"] in params["excl"]:
            reasons.append("Excluded by analyst")
        if s["unit_usd"] is None:
            reasons.append("No extractable unit price")
        if not s["valid_ok"]:
            reasons.append("Quotation validity expired")
        if not s["total_ok"]:
            reasons.append("Stated total conflicts with line math")
        if s["moq"] > qty:
            reasons.append(f"MOQ {s['moq']} > demand {qty}")
        if not s["compliance_ok"]:
            reasons.append("Compliance certificate expired")
        s["excl_reason"] = " · ".join(reasons)
        s["eligible"] = not reasons

    # ---- Stage 2 · supplier scoring
    t0 = time.perf_counter()
    s2 = StageResult(2, *STAGE_DEFS[1])
    for s in sups:
        if s["hist_n"] > 0:
            s["reliability"] = float(np.clip(0.6 * s["ontime"] + 0.25 * (1 - min(1, s["defect"] * 8)) + 0.15 * 0.9, 0, 1))
            s["rel_conf"] = min(0.97, 0.7 + s["hist_n"] / 400)
        else:
            s["reliability"] = 0.72
            s["rel_conf"] = 0.45
            s2.warnings.append(f"{s['short']}: no delivery history — category prior 0.72 applied at confidence 0.45. QUALIFICATION REQUIRED.")
            s2.status = "needs_review"; s2.confidence = min(s2.confidence, 0.7)
    ev_rel = [add_ev(2, "history", f"{s['short']} reliability",
                     f"{s['hist_n']} deliveries · on-time {pct(s['ontime']) if s['ontime'] else 'UNKNOWN'} · "
                     f"defects {pct(s['defect'], 2) if s['defect'] is not None else 'UNKNOWN'} · "
                     f"reliability {s['reliability']:.2f} (conf {s['rel_conf']:.2f})") for s in sups]
    s2.evidence = ev_rel
    s2.payload = dict(eligible=[s["short"] for s in sups if s["eligible"]],
                      excluded={s["short"]: s["excl_reason"] for s in sups if not s["eligible"]})
    s2.ms = (time.perf_counter() - t0) * 1000
    stages.append(s2); tr(2, f"Scored {len(sups)} vendors; {sum(s['eligible'] for s in sups)} eligible for award.", ev_rel[:2])

    # ---- Stage 3 · quotation comparison
    t0 = time.perf_counter()
    s3 = StageResult(3, *STAGE_DEFS[2])
    currencies = sorted({s["extraction"]["currency"]["value"] for s in sups if s["extraction"]["currency"]["value"]})
    if len(currencies) > 1:
        s3.warnings.append(f"Multi-currency quotes ({', '.join(currencies)}) normalized to USD via snapshot {fx_asof}.")
    if fx_age >= 5:
        s3.warnings.append(f"FX snapshot is {fx_age} days old with volatility {sc['fx_vol']:.2f} — costs carry ±{sc['fx_vol'] * 4:.1f}% uncertainty. REVIEW.")
        s3.status = "needs_review"; s3.confidence = min(s3.confidence, 0.72)
    for s in sups:
        f = s["extraction"]
        minconf = min(v["conf"] for v in f.values())
        if not s["total_ok"]:
            minconf = min(minconf, 0.55)
            s3.warnings.append(f"{s['short']}: stated total ≠ unit × 1,200 (>1% gap) — flagged, vendor excluded from award.")
        s["extract_conf"] = minconf
        if minconf < params["xconf"]:
            s3.status = "needs_review"
            s3.confidence = min(s3.confidence, max(0.5, minconf))
            if s["unit_usd"] is not None:
                s3.warnings.append(f"{s['short']}: extraction confidence {minconf:.2f} < threshold {params['xconf']:.2f} — abstained from auto-comparison.")
    elig_l = [s for s in sups if s["eligible"] and s["landed"]]
    if len(elig_l) >= 2:
        by_cost = sorted(elig_l, key=lambda s: s["landed"])
        if abs(by_cost[0]["landed"] - by_cost[1]["landed"]) < 0.01:
            s3.warnings.append(f"Landed-cost TIE: {by_cost[0]['short']} = {by_cost[1]['short']} at {money(by_cost[0]['landed'], 2)}/u — resolved by policy T-2 (risk → ESG → name).")
            s3.status = "needs_review"
    ev_fx = add_ev(3, "fx", "FX snapshot", json.dumps({"rates": fx, "as_of": fx_asof, "age_days": fx_age}))
    ev_q = [add_ev(3, "quote", f"{s['short']} quotation", s["quote_text"]) for s in sups]
    s3.evidence = [ev_fx] + ev_q
    s3.payload = dict(fx=fx, fx_asof=fx_asof, currencies=currencies)
    s3.ms = (time.perf_counter() - t0) * 1000
    stages.append(s3); tr(3, f"Extracted {len(sups)} quotes; {len(elig_l)} comparable landed costs in USD.", [ev_fx])

    # ---- Stage 4 · delivery-risk prediction + composite scoring
    t0 = time.perf_counter()
    s4 = StageResult(4, *STAGE_DEFS[3])
    if bundle["notice"]:
        s4.warnings.append(bundle["notice"])
        s4.status = "needs_review"
    if wsum <= 0:
        s4.warnings.append("All objective weights are zero — equal weights applied (explicit fallback, not a silent guess).")
        s4.status = "needs_review"
    X_rows = []
    for s in sups:
        ot = s["ontime"] if s["ontime"] is not None else 0.90
        df = s["defect"] if s["defect"] is not None else 0.015
        row = [ot, df, days_to - s["eff_lead"], min(1.05, qty / max(1, s["capacity"])),
               float(s["hist_n"]), s["region_risk"], sc["fx_vol"] if s["currency"] != "USD" else 0.1]
        X_rows.append(row)
    X = np.array(X_rows)
    p_cal = predict(bundle, X)
    for i, s in enumerate(sups):
        if s["hist_n"] == 0:
            s["p_late"] = float(np.clip(0.14 + 0.04 + 0.3 * max(0, (s["eff_lead"] - days_to)) / 30, 0.05, 0.6))
            s["p_conf"] = 0.45
            s4.warnings.append(f"{s['short']}: model ABSTAINS (no history). Prior P(late)={s['p_late']:.2f} at conf 0.45 — needs_review, never a silent guess.")
            s4.status = "needs_review"; s4.confidence = min(s4.confidence, 0.7)
        else:
            s["p_late"] = float(np.clip(p_cal[i], 0.01, 0.9))
            s["p_conf"] = float(min(0.96, 0.72 + s["hist_n"] / 500))
        s["p_used"] = s["p_late"] + (1 - s["p_conf"]) * 0.05
        contribs = []
        for k in range(X.shape[1]):
            alt = X[i].copy(); alt[k] = bundle["medians"][k]
            pa = float(predict(bundle, alt[None, :])[0])
            base = float(p_cal[i]) if s["hist_n"] > 0 else s["p_late"]
            contribs.append((FEATURES[k], base - pa, float(X[i, k])))
        contribs.sort(key=lambda c: -abs(c[1]))
        s["risk_reasons"] = [f"{n}: {'+' if d > 0 else '−'}{abs(d) * 100:.1f}pp (value {v:.2f})" for n, d, v in contribs[:3]]
        s["contribs"] = contribs
    ev_r = [add_ev(4, "model", f"{s['short']} risk features",
                   f"P(late)={s['p_late']:.3f} conf {s['p_conf']:.2f} · drivers: " + "; ".join(s["risk_reasons"])) for s in sups]
    comp_pool = [s for s in sups if s["eligible"] and s["landed"]]
    if comp_pool:
        lo = min(s["landed"] for s in comp_pool); hi = max(s["landed"] for s in comp_pool)
        for s in sups:
            if s["eligible"] and s["landed"]:
                cn = (hi - s["landed"]) / (hi - lo) if hi > lo else 0.5
                parts = np.array([cn, 1 - s["p_used"], s["quality"], s["esg"]])
                s["score_parts"] = (parts * w).tolist()
                s["composite"] = float((parts * w).sum())
            else:
                s["score_parts"] = [0, 0, 0, 0]; s["composite"] = 0.0
        ranked = sorted(comp_pool, key=lambda s: -s["composite"])
        if len(ranked) >= 2 and abs(ranked[0]["composite"] - ranked[1]["composite"]) < 0.005:
            tb = sorted(ranked[:2], key=lambda s: (s["p_used"], -s["esg"], s["name"]))[0]
            s4.warnings.append(f"Weighted-score TIE ({ranked[0]['short']} vs {ranked[1]['short']} at {ranked[0]['composite']:.3f}). Policy T-2 selects {tb['short']} (lower risk → higher ESG → name).")
            s4.status = "needs_review"
            s4.payload["tie_winner"] = tb["short"]
    else:
        for s in sups:
            s["score_parts"] = [0, 0, 0, 0]; s["composite"] = 0.0
    s4.evidence = ev_r
    s4.payload.update(engine=bundle["version"], auc=bundle["auc"], auc_ci=bundle["auc_ci"], mode=bundle["mode"])
    s4.confidence = min(s4.confidence, 0.55 + bundle["auc"] * 0.45)
    s4.ms = (time.perf_counter() - t0) * 1000
    stages.append(s4); tr(4, f"Risk engine {bundle['version']} (AUC {bundle['auc']:.3f}); composite weights {np.round(w, 2).tolist()}.", ev_r[:2])

    # ---- Stage 5 · NSGA-II optimizer + PO draft
    t0 = time.perf_counter()
    s5 = StageResult(5, *STAGE_DEFS[4])
    plans: list[dict] = []
    reco: dict | None = None
    elig_mask = np.array([s["eligible"] and s["landed"] is not None for s in sups])
    total_cap = sum(s["capacity"] for s, e in zip(sups, elig_mask) if e)
    if not elig_mask.any():
        s5.status = "failed"; s5.confidence = 0.2
        s5.warnings.append("No eligible suppliers remain — relax exclusions or fix quote defects. Optimizer refused to guess.")
    elif total_cap < qty:
        s5.status = "failed"; s5.confidence = 0.3
        s5.warnings.append(f"Eligible capacity {total_cap:,}u < demand {qty:,}u — infeasible. Reduce quantity or re-qualify vendors.")
    else:
        landed = np.array([s["landed"] if s["landed"] else 1e6 for s in sups])
        p_arr = np.array([s["p_used"] for s in sups])
        q_arr = np.array([s["quality"] for s in sups])
        caps = np.array([min(1.0, s["capacity"] / qty) for s in sups])
        moqs = np.array([min(1.0, s["moq"] / qty) for s in sups])
        front = nsga2(landed, p_arr, q_arr, caps, moqs, elig_mask, qty, params["seed"] + SCENARIOS[params["scenario"]]["idx"])
        caps_int = np.array([s["capacity"] for s in sups], int)
        moqs_int = np.array([s["moq"] for s in sups], int)
        seen = set()
        for x in front:
            key = tuple(np.round(x, 2))
            if key in seen:
                continue
            seen.add(key)
            units = finalize_units(x, qty, caps_int, moqs_int, elig_mask)
            alloc = {s["id"]: float(u / qty) for s, u in zip(sups, units) if u > 0}
            cost = float(sum(u * s["landed"] for s, u in zip(sups, units) if u > 0))
            risk = float(sum((u / qty) * s["p_used"] for s, u in zip(sups, units)) + 0.06 * sum((u / qty) ** 2 for u in units))
            qual = float(sum((u / qty) * s["quality"] for s, u in zip(sups, units) if u > 0))
            esg = float(sum((u / qty) * s["esg"] for s, u in zip(sups, units) if u > 0))
            lead = max((s["eff_lead"] for s, u in zip(sups, units) if u > 0), default=0)
            plans.append(dict(alloc=alloc, units={s["id"]: int(u) for s, u in zip(sups, units) if u > 0},
                              cost=cost, risk=risk, quality=qual, esg=esg, lead=lead,
                              budget_ok=cost <= budget, n_sup=len(alloc)))
        plans.sort(key=lambda p: p["cost"])
        feas = [p for p in plans if p["budget_ok"]]
        pool = feas if feas else plans
        if not feas:
            s5.warnings.append(f"All Pareto plans exceed budget {money(budget)} — cheapest shown, flagged REVIEW. Raise budget or cut quantity.")
            s5.status = "needs_review"; s5.confidence = min(s5.confidence, 0.6)
        def norm(vals: list[float], v: float, invert: bool = False) -> float:
            lo, hi = min(vals), max(vals)
            t = (v - lo) / (hi - lo) if hi > lo else 0.5
            return 1 - t if invert else t
        cs = [p["cost"] for p in pool]; rs = [p["risk"] for p in pool]
        qs = [p["quality"] for p in pool]; es = [p["esg"] for p in pool]
        for p in pool:
            p["knee"] = float(w[0] * norm(cs, p["cost"]) + w[1] * norm(rs, p["risk"])
                              + w[2] * norm(qs, p["quality"], True) + w[3] * norm(es, p["esg"], True))
        reco = min(pool, key=lambda p: p["knee"])
        reco["id"] = "KNEE"
        if reco["risk"] > appetite:
            s5.warnings.append(f"Recommended portfolio P(late) {pct(reco['risk'])} breaches risk appetite {pct(appetite, 0)} — human review required.")
            s5.status = "needs_review"; s5.confidence = min(s5.confidence, 0.65)
        for sid in reco["alloc"]:
            sv = next(s for s in sups if s["id"] == sid)
            if sv["hist_n"] == 0:
                s5.warnings.append(f"Draft includes unqualified vendor {sv['short']} ({reco['alloc'][sid]:.0%} share) — line marked PROVISIONAL pending qualification.")
                s5.status = "needs_review"; s5.confidence = min(s5.confidence, 0.68)
        if len(plans) < 3:
            s5.warnings.append("Sparse Pareto front (<3 distinct plans) — limited trade-off room.")
            s5.status = worse(s5.status, "needs_review")
    ev_p = add_ev(5, "optimizer", "NSGA-II run",
                  f"pop=64 gens=34 seed={params['seed']} · front={len(plans)} plans · objectives: cost↓ risk↓ quality↑ · constraints: MOQ, capacity, budget")
    s5.evidence = [ev_p]
    s5.payload = dict(n_plans=len(plans))
    s5.ms = (time.perf_counter() - t0) * 1000
    stages.append(s5)
    tr(5, f"NSGA-II produced {len(plans)} Pareto plans; knee draft {money(reco['cost']) if reco else '—'}.", [ev_p])

    # ---- baseline + Stage 6 · price benchmarking / approval gate
    t0 = time.perf_counter()
    s6 = StageResult(6, *STAGE_DEFS[5])
    incumbent = sups[1]
    base_unit = 118.0 * fx.get("GBP", 1.267) + incumbent["freight"]
    baseline = dict(name=incumbent["short"], unit=base_unit, total=base_unit * qty,
                    risk=float(incumbent["p_used"]), quality=incumbent["quality"], esg=incumbent["esg"],
                    lead=incumbent["eff_lead"], n_sup=1)
    benchmark = None
    if reco:
        hist_prices = [s["landed"] for s in sups if s["landed"]]
        market_med = float(np.median(hist_prices))
        if params["basis"].startswith("Category"):
            b_low, b_high, b_mid = market_med * 0.92, market_med * 1.08, market_med
            basis_label = "Category market index (synthetic)"
        else:
            b_low, b_high, b_mid = base_unit * 0.95, base_unit * 1.05, base_unit
            basis_label = "Last contract — incumbent Meridian"
        reco_unit = reco["cost"] / qty
        verdict = ("BELOW market band — favorable" if reco_unit < b_low else
                   "ABOVE market band — renegotiate" if reco_unit > b_high else "WITHIN market band")
        if reco_unit > b_high:
            s6.status = "needs_review"; s6.confidence = min(s6.confidence, 0.7)
            s6.warnings.append("Blended price above benchmark band — benchmark says renegotiate before approval.")
        savings = (baseline["total"] - reco["cost"]) / baseline["total"]
        benchmark = dict(basis=basis_label, low=b_low * qty, high=b_high * qty, mid=b_mid * qty,
                         proposed=reco["cost"], baseline=baseline["total"], verdict=verdict,
                         savings=savings, unit=reco_unit)
        if s4.payload.get("tie_winner"):
            s6.warnings.append("Upstream weighted-score tie was resolved by policy T-2 — benchmark inherits that flag for the reviewer.")
            s6.status = worse(s6.status, "needs_review")
        ev_b = add_ev(6, "benchmark", "Price benchmarking",
                      f"basis={basis_label} · band {money(b_low * qty)}–{money(b_high * qty)} · proposed {money(reco['cost'])} · verdict: {verdict}")
        s6.evidence = [ev_b]
    s6.payload = dict(gate="HUMAN_APPROVAL_REQUIRED", rule="R1: no purchasing commitment without human approval")
    s6.ms = (time.perf_counter() - t0) * 1000
    stages.append(s6)
    tr(6, "Consequential action drafted: PO requires human approval. Gate R1 armed.", s6.evidence)

    total_ms = (time.perf_counter() - t_all) * 1000
    status = "ok"
    for s in stages:
        status = worse(status, s.status)
    needs_review = sum(1 for s in stages if s.status == "needs_review")
    phash = hashlib.sha256(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:12]
    return dict(stages=stages, trace=trace, evidence=evidence, suppliers=sups, plans=plans, reco=reco,
                baseline=baseline, benchmark=benchmark, status=status, needs_review=needs_review,
                total_ms=total_ms, weights=w.tolist(), params=dict(params), params_hash=phash,
                days_to=days_to, fx=fx, fx_asof=fx_asof, engine=bundle["version"], engine_mode=bundle["mode"],
                auc=bundle["auc"], version=VERSION)

# ============================================================ audit hash chain
def audit_append(actor: str, action: str, ref: str, payload: dict) -> None:
    chain = st.session_state.audit
    prev = chain[-1]["hash"] if chain else "GENESIS"
    seq = len(chain)
    ts = datetime.now().isoformat(timespec="seconds")
    body = json.dumps(payload, sort_keys=True, default=str)
    h = hashlib.sha256(f"{prev}|{seq}|{actor}|{action}|{ref}|{ts}|{body}".encode()).hexdigest()
    chain.append(dict(seq=seq, prev=prev, hash=h, actor=actor, action=action, ref=ref, ts=ts,
                      payload=body, _canon=dict(actor=actor, action=action, ref=ref, ts=ts, payload=body)))

def audit_verify() -> tuple[bool, list[int]]:
    prev, broken = "GENESIS", []
    for e in st.session_state.audit:
        h = hashlib.sha256(f"{prev}|{e['seq']}|{e['actor']}|{e['action']}|{e['ref']}|{e['ts']}|{e['payload']}".encode()).hexdigest()
        if e["prev"] != prev or e["hash"] != h:
            broken.append(e["seq"])
        prev = e["hash"]
    return (not broken), broken

def audit_tamper() -> int:
    e = st.session_state.audit[len(st.session_state.audit) // 2]
    e["action"] = e["action"] + " [TAMPERED]"
    return e["seq"]

def audit_restore() -> None:
    for e in st.session_state.audit:
        e.update(e["_canon"])

# ============================================================ session / runs
def default_params() -> dict:
    return dict(scenario="q1", seed=42, noise="low", qty=1200, budget=186000, shift=0,
                w_cost=45, w_risk=30, w_qual=15, w_esg=10, appetite=18, xconf=0.75,
                engine="ml", basis="Category market index", excl=[], lock_fx=True, pr_note=DEFAULT_NOTE)

def _mk_approval(result: dict, run_id: str, seq: int) -> dict:
    reco, bm, bl = result["reco"], result["benchmark"], result["baseline"]
    return dict(id=f"AP-{seq:03d}", run_id=run_id, po_id=f"PO-2027-{140 + seq}",
                created=datetime.now().isoformat(timespec="seconds"), status="pending",
                reason="", decider="", decided_at="", params_hash=result["params_hash"],
                cost=reco["cost"] if reco else 0.0, baseline=bl["total"],
                risk=reco["risk"] if reco else 0.0, quality=reco["quality"] if reco else 0.0,
                esg=reco["esg"] if reco else 0.0, alloc=dict(reco["alloc"]) if reco else {},
                units=dict(reco["units"]) if reco else {}, lead=reco["lead"] if reco else 0,
                savings=bm["savings"] if bm else 0.0, confidence=min(s.confidence for s in result["stages"]),
                warnings=[w for s in result["stages"] for w in s.warnings],
                scenario=result["params"]["scenario"], seed=result["params"]["seed"])

def ensure_active_approval(result: dict) -> None:
    """One live pending approval per run; revisions after a decision raise a fresh gate."""
    if result["reco"] is None:
        return
    aps = st.session_state.approvals
    run_id = st.session_state.active_run
    mine = [a for a in aps if a["run_id"] == run_id]
    if mine and mine[-1]["status"] == "pending":
        old = mine[-1]
        seq = int(old["id"].split("-")[1])
        fresh = _mk_approval(result, run_id, seq)
        fresh["created"] = old["created"]
        aps[aps.index(old)] = fresh
        return
    if mine and mine[-1]["params_hash"] == result["params_hash"]:
        return
    seq = st.session_state.ap_seq
    st.session_state.ap_seq += 1
    ap = _mk_approval(result, run_id, seq)
    aps.append(ap)
    audit_append("agent", "approval_requested", ap["id"],
                 dict(po=ap["po_id"], cost=ap["cost"], savings=ap["savings"], rule="R1"))
    if mine:
        log_event("info", "Post-decision revision requires fresh approval", approval=ap["id"])

def history_row(result: dict, run_id: str) -> dict:
    aps = [a for a in st.session_state.approvals if a["run_id"] == run_id]
    status = result["status"]
    if aps:
        last = aps[-1]["status"]
        status = {"pending": "awaiting_approval", "approved": "approved", "rejected": "rejected"}[last]
    return dict(run_id=run_id, ts=datetime.now().isoformat(timespec="seconds"),
                scenario=result["params"]["scenario"], seed=result["params"]["seed"],
                engine=result["engine"], savings=result["benchmark"]["savings"] if result["benchmark"] else 0.0,
                risk=result["reco"]["risk"] if result["reco"] else 0.0,
                cost=result["reco"]["cost"] if result["reco"] else 0.0,
                plans=len(result["plans"]), reviews=result["needs_review"],
                latency=round(result["total_ms"], 1), status=status)

def register_run(result: dict) -> str:
    st.session_state.run_seq += 1
    run_id = f"R-{st.session_state.run_seq:04d}"
    st.session_state.active_run = run_id
    audit_append("agent", "run_started", run_id,
                 dict(scenario=result["params"]["scenario"], seed=result["params"]["seed"], hash=result["params_hash"]))
    for s in result["stages"]:
        audit_append("agent", "stage_completed", f"{run_id}:{s.idx}",
                     dict(stage=s.name, status=s.status, confidence=round(s.confidence, 3), ms=round(s.ms, 1)))
    ensure_active_approval(result)
    st.session_state.history.append(history_row(result, run_id))
    log_event("info", "Run registered", run=run_id, status=result["status"])
    return run_id

def init_state() -> None:
    if st.session_state.get("initialized"):
        return
    defaults = dict(
        initialized=True, booted=False, run_seq=0, ap_seq=1, audit=[], approvals=[], history=[],
        active_run="boot", fx_live=None, tick_n=0,
        role="Approver", nav="🛰️ Mission Control", preset="Balanced (default)", _preset_last="Balanced (default)",
        scenario="q1", seed=42, noise="low", qty=1200, budget=186000, shift=0,
        w_cost=45, w_risk=30, w_qual=15, w_esg=10, appetite=18, xconf=0.75,
        engine_lbl="ML-enhanced (Level 2)", basis="Category market index", excl=[], lock_fx=True,
        pr_note=DEFAULT_NOTE, sound_on=True, feed_on=True,
    )
    for k, v in defaults.items():
        st.session_state[k] = v
    audit_append("system", "genesis", "ledger", dict(rule="R2: all supplier data synthetic", version=VERSION))
    seed_specs = [("fx", 11, "approved", "Dual-source within appetite; FX hedge confirmed."),
                  ("q1", 12, "approved", "Savings verified against category index."),
                  ("tie", 13, "rejected", "Tie resolved by policy, but board prefers renegotiating Aurora MOQ first.")]
    for k, (sck, sd, decision, reason) in enumerate(seed_specs):
        p = default_params(); p["scenario"] = sck; p["seed"] = sd
        sc = gen_scenario(sck, sd, "low"); bd = get_model(sd, "low", "ml")
        res = compute_pipeline(p, sc, bd)
        st.session_state.run_seq += 1
        rid = f"R-{st.session_state.run_seq:04d}"
        st.session_state.active_run = rid
        audit_append("agent", "run_started", rid, dict(scenario=sck, seed=sd, hash=res["params_hash"]))
        audit_append("agent", "pipeline_completed", rid, dict(status=res["status"], ms=round(res["total_ms"], 1)))
        seq = st.session_state.ap_seq; st.session_state.ap_seq += 1
        ap = _mk_approval(res, rid, seq)
        ap["created"] = (datetime.now() - timedelta(days=3 - k)).isoformat(timespec="seconds")
        audit_append("agent", "approval_requested", ap["id"], dict(po=ap["po_id"], cost=ap["cost"]))
        ap.update(status=decision, reason=reason, decider="M. Okafor (Approver)",
                  decided_at=(datetime.now() - timedelta(days=3 - k, hours=-2)).isoformat(timespec="seconds"))
        st.session_state.approvals.append(ap)
        audit_append("approver", f"decision_{decision}", ap["id"], dict(reason=reason))
        row = history_row(res, rid)
        row["ts"] = ap["created"]
        st.session_state.history.append(row)
    st.session_state.active_run = "boot"

# ============================================================ figures
def _lay(fig: go.Figure, h: int = 320, axes: bool = True, **kw: Any) -> go.Figure:
    fig.update_layout(height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(10,20,38,.55)",
                      font=dict(color="#C9D6EA", family="Segoe UI, sans-serif", size=12),
                      margin=dict(l=12, r=12, t=16, b=12),
                      legend=dict(orientation="h", y=1.14, x=0, bgcolor="rgba(0,0,0,0)"),
                      hoverlabel=dict(bgcolor="#13233C", font_color="#E8EEF9"), **kw)
    if axes:
        fig.update_xaxes(gridcolor="rgba(147,167,196,.13)", zerolinecolor="rgba(147,167,196,.2)")
        fig.update_yaxes(gridcolor="rgba(147,167,196,.13)", zerolinecolor="rgba(147,167,196,.2)")
    return fig

def mix_str(alloc: dict, sups: list[dict]) -> str:
    return " · ".join(f"{next(s['short'] for s in sups if s['id']==k)} {v:.0%}" for k, v in alloc.items())

def fig_pareto(res: dict) -> go.Figure:
    plans, sups, reco, bl = res["plans"], res["suppliers"], res["reco"], res["baseline"]
    fig = go.Figure()
    if plans:
        fig.add_trace(go.Scatter(
            x=[p["cost"] for p in plans], y=[p["risk"] for p in plans], mode="markers",
            name="Pareto plans", customdata=[mix_str(p["alloc"], sups) for p in plans],
            marker=dict(size=11, color=[p["quality"] for p in plans], colorscale=[[0, "#38BDF8"], [0.5, "#A78BFA"], [1, "#E879F9"]],
                        showscale=True, colorbar=dict(title="Quality", thickness=10, len=0.7),
                        line=dict(width=1, color="rgba(232,238,249,.5)")),
            hovertemplate="<b>%{customdata}</b><br>Cost %{x:$,.0f} · P(late) %{y:.1%}<extra></extra>"))
    if reco:
        fig.add_trace(go.Scatter(x=[reco["cost"]], y=[reco["risk"]], mode="markers+text", name="Knee recommendation",
                                 text=["★ RECOMMENDED"], textposition="top center", textfont=dict(color="#FBBF24", size=11),
                                 marker=dict(symbol="star", size=20, color="#FBBF24", line=dict(width=1.5, color="#0B1526")),
                                 hovertemplate="Recommended: %{x:$,.0f} · %{y:.1%}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[bl["total"]], y=[bl["risk"]], mode="markers+text", name="Baseline buyer",
                             text=["◆ BASELINE"], textposition="bottom center", textfont=dict(color="#FB7185", size=11),
                             marker=dict(symbol="diamond", size=14, color="#FB7185"),
                             hovertemplate="Baseline: %{x:$,.0f} · %{y:.1%}<extra></extra>"))
    fig.update_xaxes(title="Total landed cost (USD)", tickprefix="$", tickformat=",.0f")
    fig.update_yaxes(title="Portfolio P(late)", tickformat=".0%")
    return _lay(fig, 360)

def fig_donut(res: dict) -> go.Figure:
    reco, sups = res["reco"], res["suppliers"]
    ids = list(reco["units"].keys())
    fig = go.Figure(go.Pie(labels=[next(s["short"] for s in sups if s["id"] == i) for i in ids],
                           values=[reco["units"][i] for i in ids], hole=0.62,
                           marker=dict(colors=[next(s["color"] for s in sups if s["id"] == i) for i in ids],
                                       line=dict(color="#0B1526", width=2)),
                           textinfo="label+percent", textfont=dict(size=11)))
    fig.add_annotation(text=f"<b>{res['params']['qty']:,}</b><br>units", showarrow=False, font=dict(size=15, color="#E8EEF9"))
    return _lay(fig, 280, axes=False, showlegend=False)

def fig_stack(res: dict) -> go.Figure:
    reco, sups = res["reco"], res["suppliers"]
    ids = list(reco["units"].keys())
    names = [next(s["short"] for s in sups if s["id"] == i) for i in ids]
    mats = [reco["units"][i] * next(s["unit_usd"] for s in sups if s["id"] == i) for i in ids]
    frt = [reco["units"][i] * next(s["freight"] for s in sups if s["id"] == i) for i in ids]
    dut = [reco["units"][i] * next(s["unit_usd"] * s["duty"] for s in sups if s["id"] == i) for i in ids]
    fig = go.Figure()
    for nm, vals, col in [("Materials", mats, "#22D3EE"), ("Freight", frt, "#38BDF8"), ("Duty", dut, "#A78BFA")]:
        fig.add_trace(go.Bar(x=names, y=vals, name=nm, marker_color=col,
                             hovertemplate=f"{nm}: " + "%{y:$,.0f}<extra></extra>"))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="USD", tickprefix="$", tickformat=",.0f")
    return _lay(fig, 280)

def fig_latency(res: dict) -> go.Figure:
    cols = ["#22D3EE", "#38BDF8", "#A78BFA", "#E879F9", "#A3E635", "#FBBF24"]
    fig = go.Figure(go.Bar(y=[s.name for s in res["stages"]], x=[s.ms for s in res["stages"]],
                           orientation="h", marker_color=cols, text=[f"{s.ms:.0f} ms" for s in res["stages"]],
                           textposition="outside", hovertemplate="%{y}: %{x:.1f} ms<extra></extra>"))
    fig.update_xaxes(title="milliseconds (laptop CPU)")
    fig.update_yaxes(autorange="reversed")
    return _lay(fig, 300)

def fig_savings(history: list[dict]) -> go.Figure:
    sc_cols = {"q1": "#22D3EE", "fx": "#FBBF24", "tie": "#A78BFA", "new": "#F472B6", "adv": "#FB7185"}
    fig = go.Figure(go.Bar(x=[f"{h['run_id']}<br>{h['scenario']}" for h in history],
                           y=[h["savings"] for h in history],
                           marker_color=[sc_cols.get(h["scenario"], "#38BDF8") for h in history],
                           text=[f"{h['savings']:.1%}" for h in history], textposition="outside",
                           hovertemplate="%{x}<br>savings %{y:.1%}<extra></extra>"))
    fig.add_hline(y=THRESHOLDS["savings_min"], line_dash="dash", line_color="#FBBF24",
                  annotation_text="acceptance ≥ 5%", annotation_font_color="#FBBF24")
    fig.update_yaxes(title="Savings vs baseline buyer", tickformat=".0%")
    return _lay(fig, 300)

def fig_gauge(res: dict) -> go.Figure:
    risk = res["reco"]["risk"] * 100 if res["reco"] else 0
    app = res["params"]["appetite"]
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=risk, number=dict(suffix="%", font=dict(color="#E8EEF9", size=34)),
        title=dict(text="Portfolio P(late)", font=dict(color="#93A7C4", size=13)),
        gauge=dict(axis=dict(range=[0, 40], tickcolor="#93A7C4"),
                   bar=dict(color="#22D3EE"), bgcolor="rgba(0,0,0,0)",
                   steps=[dict(range=[0, app], color="rgba(52,211,153,.18)"),
                          dict(range=[app, 40], color="rgba(244,63,94,.15)")],
                   threshold=dict(line=dict(color="#F43F5E", width=3), value=app))))
    return _lay(fig, 250, axes=False)

def fig_reliability(bundle: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration",
                             line=dict(dash="dash", color="#93A7C4")))
    fig.add_trace(go.Scatter(x=bundle["cal_centers"], y=bundle["cal_rates"], mode="lines+markers+text",
                             name="Binned reliability", text=[str(c) for c in bundle["cal_counts"]],
                             textposition="top center", textfont=dict(size=10, color="#93A7C4"),
                             line=dict(color="#22D3EE", width=2.5),
                             marker=dict(size=[8 + c / 12 for c in bundle["cal_counts"]], color="#A78BFA"),
                             hovertemplate="predicted %{x:.2f} → observed %{y:.2f}<extra></extra>"))
    fig.update_xaxes(title="Predicted P(late)", range=[0, 1]); fig.update_yaxes(title="Observed late rate", range=[0, 1])
    return _lay(fig, 300)

def fig_composite(res: dict) -> go.Figure:
    pool = sorted([s for s in res["suppliers"] if s["eligible"]], key=lambda s: -s["composite"])
    names = [s["short"] for s in pool]
    fig = go.Figure()
    for k, (nm, col) in enumerate([("Cost", "#22D3EE"), ("Risk", "#FB7185"), ("Quality", "#A78BFA"), ("ESG", "#A3E635")]):
        fig.add_trace(go.Bar(x=names, y=[s["score_parts"][k] for s in pool], name=nm, marker_color=col,
                             hovertemplate=f"{nm} contribution: " + "%{y:.3f}<extra></extra>"))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="Weighted composite (explainable sum)", range=[0, 1])
    return _lay(fig, 300)

def fig_contrib(s: dict) -> go.Figure:
    cs = s["contribs"][:5][::-1]
    fig = go.Figure(go.Bar(y=[c[0] for c in cs], x=[c[1] * 100 for c in cs], orientation="h",
                           marker_color=["#FB7185" if c[1] > 0 else "#22D3EE" for c in cs],
                           text=[f"{c[1] * 100:+.1f}pp" for c in cs], textposition="outside",
                           hovertemplate="%{y}: %{x:+.2f}pp vs cohort median<extra></extra>"))
    fig.update_xaxes(title="Δ P(late) vs cohort-median feature (percentage points)")
    return _lay(fig, 250)

def fig_benchmark(res: dict) -> go.Figure:
    bm = res["benchmark"]
    fig = go.Figure()
    lo, hi = bm["low"], bm["high"]
    pad = (hi - lo) * 1.6 + 1
    fig.add_shape(type="rect", x0=lo, x1=hi, y0=-0.4, y1=0.4, fillcolor="rgba(52,211,153,.16)",
                  line=dict(color="rgba(52,211,153,.5)", width=1))
    fig.add_trace(go.Scatter(x=[bm["proposed"]], y=[0], mode="markers+text", name="Proposed plan",
                             text=["★ PROPOSED"], textposition="top center", textfont=dict(color="#FBBF24"),
                             marker=dict(symbol="star", size=20, color="#FBBF24"),
                             hovertemplate="Proposed %{x:$,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[bm["baseline"]], y=[0], mode="markers+text", name="Baseline",
                             text=["◆ BASELINE"], textposition="bottom center", textfont=dict(color="#FB7185"),
                             marker=dict(symbol="diamond", size=14, color="#FB7185"),
                             hovertemplate="Baseline %{x:$,.0f}<extra></extra>"))
    fig.add_vline(x=bm["mid"], line_dash="dash", line_color="#93A7C4",
                  annotation_text="benchmark mid", annotation_font_color="#93A7C4")
    fig.update_xaxes(title=f"Total USD — {bm['basis']}", tickprefix="$", tickformat=",.0f",
                     range=[min(lo, bm["proposed"], bm["baseline"]) - pad, max(hi, bm["proposed"], bm["baseline"]) + pad])
    fig.update_yaxes(visible=False, range=[-1, 1])
    return _lay(fig, 230)

def fig_status_donut(res: dict) -> go.Figure:
    cnt = {k: sum(1 for s in res["stages"] if s.status == k) for k in ("ok", "needs_review", "failed")}
    fig = go.Figure(go.Pie(labels=["OK", "Needs review", "Failed"], values=[cnt["ok"], cnt["needs_review"], cnt["failed"]],
                           hole=0.6, marker=dict(colors=["#34D399", "#FBBF24", "#F43F5E"], line=dict(color="#0B1526", width=2)),
                           textinfo="label+value"))
    return _lay(fig, 260, axes=False, showlegend=False)

@st.cache_data(show_spinner=False)
def degradation(seed: int, scenario: str, engine: str) -> pd.DataFrame:
    rows = []
    for noise in ("low", "medium", "high"):
        p = default_params(); p["scenario"] = scenario; p["seed"] = seed; p["noise"] = noise; p["engine"] = engine
        sc = gen_scenario(scenario, seed, noise); bd = get_model(seed, noise, engine)
        r = compute_pipeline(p, sc, bd)
        rows.append(dict(noise=noise, savings=r["benchmark"]["savings"] if r["benchmark"] else 0.0,
                         auc=r["auc"], reviews=r["needs_review"]))
    return pd.DataFrame(rows)

# ============================================================ ui pieces
def pipeline_strip(res: dict, upto: int = 6, current: int = -1) -> str:
    cells = []
    for i, s in enumerate(res["stages"]):
        cls = "pm-stage" + (" cur" if i == current else (" pend" if i >= upto else ""))
        if i < upto:
            cells.append(f'<div class="{cls}"><div class="s-idx">STAGE {s.idx}/6</div><div class="s-name">{esc(s.name)}</div>'
                         f'<div class="s-meta">{status_chip(s.status)}{conf_bar(s.confidence)}<span>{s.ms:.0f}ms</span></div></div>')
        else:
            name = STAGE_DEFS[i][0]
            cells.append(f'<div class="{cls}"><div class="s-idx">STAGE {i + 1}/6</div><div class="s-name">{esc(name)}</div>'
                         f'<div class="s-meta"><span class="bdg bdg-info">{"RUNNING" if i == current else "QUEUED"}</span></div></div>')
    return f'<div class="pm-strip">{"".join(cells)}</div>'

def kpi(icon: str, label: str, val: str, sub: str, acc: str, bdg: str = "est") -> str:
    return (f'<div class="pm-card pm-kpi" style="--acc:{acc}"><span class="k-ico">{icon}</span>'
            f'<div class="k-label">{esc(label)}</div><div class="k-val">{val}</div>'
            f'<div class="k-sub">{sub} &nbsp;{badge(bdg, bdg)}</div></div>')

def warnings_html(ws: list[str]) -> str:
    if not ws:
        return ""
    return "".join(f'<div class="pm-gate">⚠️ {esc(w)}</div>' for w in ws)

def ev_chips(ids: list[str]) -> str:
    return "".join(f'<a class="ev" href="#ev-{i}">{i}</a>' for i in ids)

def po_card(res: dict, ap: dict | None) -> str:
    reco, sups = res["reco"], res["suppliers"]
    if reco is None:
        return '<div class="pm-empty">No draft — optimizer found no feasible plan. Adjust constraints in the sidebar.</div>'
    rows = []
    for sid, u in reco["units"].items():
        s = next(x for x in sups if x["id"] == sid)
        prov = badge("provisional", "warn") if s["hist_n"] == 0 else badge("qualified", "ok")
        eta = (date.today() + timedelta(days=s["eff_lead"])).isoformat()
        rows.append([f'<span class="pm-dot" style="background:{s["color"]};margin-right:7px"></span>{esc(s["name"])} {prov}',
                     f"{u:,}", money(s["landed"], 2), money(u * s["landed"]), eta])
    stamp = ""
    if ap and ap["status"] == "approved":
        stamp = '<div class="pm-stamp stamp-ok">APPROVED</div>'
    elif ap and ap["status"] == "rejected":
        stamp = '<div class="pm-stamp stamp-no">REJECTED</div>'
    po_id = ap["po_id"] if ap else "PO-2027-DRAFT"
    return (f'<div class="pm-po">{stamp}<div class="po-h"><div><div class="po-id">{esc(po_id)} '
            f'{badge("simulated", "sim")} {badge("draft — human gate", "warn")}</div>'
            f'<div style="color:#93A7C4;font-size:.76rem;margin-top:3px">Vantor Industries · Direct Materials · VX-42 servo actuators · DAP DC-7</div></div>'
            f'<div style="text-align:right"><div style="font-size:1.4rem;font-weight:800;color:#67E8F9">{money(reco["cost"])}</div>'
            f'<div style="color:#93A7C4;font-size:.72rem">blended {money(reco["cost"] / res["params"]["qty"], 2)}/u · max lead {reco["lead"]}d</div></div></div>'
            + table_html(["Supplier", "Units", "Landed $/u", "Line total", "ETA"], rows, {1, 2, 3})
            + f'<div style="font-size:.74rem;color:#93A7C4">Terms Net 45 · Portfolio P(late) {pct(reco["risk"])} · Quality {reco["quality"]:.2f} · ESG {reco["esg"]:.2f} · '
            f'pipeline v{VERSION} · {esc(res["engine"])} · params {res["params_hash"]}</div></div>')

def diff_table(res: dict) -> str:
    reco, bl = res["reco"], res["baseline"]
    if reco is None:
        return '<div class="pm-empty">Current sandbox has no feasible plan — the pending item reflects the last valid draft.</div>'
    def d(new: float, old: float, lower_better: bool, fmt: Callable) -> str:
        delta = new - old
        good = (delta < 0) if lower_better else (delta > 0)
        cls = "up" if good else ("dn" if abs(delta) > 1e-9 else "")
        arrow = "▼" if delta < 0 else ("▲" if delta > 0 else "•")
        return f'{fmt(new)} <span class="{cls}" style="font-size:.72rem">{arrow} {fmt(abs(delta))}</span>'
    rows = [
        ["Total landed cost", money(bl["total"]), d(reco["cost"], bl["total"], True, money)],
        ["Blended unit cost", money(bl["unit"], 2), d(reco["cost"] / res["params"]["qty"], bl["unit"], True, lambda v: money(v, 2))],
        ["Portfolio P(late)", pct(bl["risk"]), d(reco["risk"], bl["risk"], True, pct)],
        ["Blend quality", f"{bl['quality']:.2f}", d(reco["quality"], bl["quality"], False, lambda v: f"{v:.2f}")],
        ["ESG index", f"{bl['esg']:.2f}", d(reco["esg"], bl["esg"], False, lambda v: f"{v:.2f}")],
        ["Supplier count", "1 (single source)", f"{reco['n_sup']} ({'diversified' if reco['n_sup'] > 1 else 'single'})"],
        ["Max lead time", f"{bl['lead']} d", f"{reco['lead']} d"],
    ]
    return table_html(["Metric", f"Baseline · {esc(bl['name'])}", "Proposed plan Δ"], rows)

REPORT_CSS = (
    "<style>body{font-family:Segoe UI,Arial,sans-serif;color:#1a2433;max-width:860px;margin:32px auto;padding:0 20px}"
    "h1{font-size:22px} table{border-collapse:collapse;width:100%;font-size:13px} td,th{border:1px solid #cdd6e4;padding:7px 10px}"
    "th{background:#eef3fa;text-align:left} .b{display:inline-block;border:1px solid #8aa0c0;border-radius:20px;padding:2px 10px;font-size:11px;letter-spacing:1px}"
    ".k{font-size:26px;font-weight:800} .mut{color:#5b6b84;font-size:12px}</style>"
)

def build_report(res: dict) -> str:
    reco, bm = res["reco"], res["benchmark"]
    rows = ""
    if reco:
        for sid, u in reco["units"].items():
            s = next(x for x in res["suppliers"] if x["id"] == sid)
            rows += (f"<tr><td>{esc(s['name'])}</td><td style='text-align:right'>{u:,}</td>"
                     f"<td style='text-align:right'>{money(s['landed'], 2)}</td>"
                     f"<td style='text-align:right'>{money(u * s['landed'])}</td></tr>")
    warns = "".join(f"<li>{esc(w)}</li>" for s in res["stages"] for w in s.warnings)
    body = (
        f"<h1>ProcureMind AI — Procurement Decision Report <span class='b'>SIMULATED DATA</span></h1>"
        f"<p class='mut'>Pipeline v{VERSION} · engine {esc(res['engine'])} · scenario {esc(res['params']['scenario'])} · "
        f"seed {res['params']['seed']} · params {res['params_hash']} · generated {datetime.now().isoformat(timespec='seconds')}</p>"
        f"<p><span class='k'>{money(reco['cost']) if reco else '—'}</span> proposed total · "
        f"savings vs baseline <b>{pct(bm['savings']) if bm else '—'}</b> · "
        f"portfolio P(late) <b>{pct(reco['risk']) if reco else '—'}</b> (ESTIMATED)</p>"
        f"<h3>Draft purchase order lines</h3><table><tr><th>Supplier</th><th>Units</th><th>Landed $/u</th><th>Line total</th></tr>{rows}</table>"
        f"<h3>Benchmark</h3><p>{esc(bm['basis']) if bm else '—'} — {esc(bm['verdict']) if bm else ''}</p>"
        f"<h3>Reviewer flags</h3><ul>{warns or '<li>None</li>'}</ul>"
        f"<h3>Governance</h3><p>R1: no purchasing commitment without human approval. R2: all supplier data synthetic. "
        f"R3: every score carries evidence, confidence and version. This report is a simulation artifact, not a purchasing document.</p>"
    )
    return f"<!doctype html><html><head><meta charset='utf-8'><title>ProcureMind report {res['params_hash']}</title>{REPORT_CSS}</head><body>{body}</body></html>"

# ============================================================ live boot
def live_boot(res: dict) -> None:
    ph = st.empty()
    sc_label = SCENARIOS[res["params"]["scenario"]]["label"]
    logs: list[str] = []
    for i, s in enumerate(res["stages"]):
        logs.append(f"▸ stage {s.idx}/6 {s.name} — {s.status.upper()} · conf {s.confidence:.2f} · {s.ms:.0f}ms")
        html_boot = (f'<div class="pm-boot"><div class="b-title">◉ Live simulation — {esc(sc_label)} · seed {res["params"]["seed"]}</div>'
                     f'<div style="color:#93A7C4;font-size:.76rem;margin:4px 0 10px">Agent executing the 6-stage procurement pipeline on synthetic data…</div>'
                     + pipeline_strip(res, upto=i, current=i)
                     + f'<div class="b-log">{"<br>".join(esc(l) for l in logs[-4:])}</div>'
                     + f'<div class="pm-progress"><i style="width:{(i + 0.5) / 6 * 100:.0f}%"></i></div></div>')
        ph.markdown(html_boot, unsafe_allow_html=True)
        play("stage")
        time.sleep(0.34)
    ph.markdown(f'<div class="pm-boot"><div class="b-title">✓ Pipeline complete — {res["total_ms"]:.0f} ms total</div>'
                + pipeline_strip(res) + f'<div class="pm-progress"><i style="width:100%"></i></div></div>',
                unsafe_allow_html=True)
    time.sleep(0.3)
    ph.empty()

# ============================================================ market pulse fragment
def _tick_market() -> None:
    if st.session_state.get("fx_live") is None:
        st.session_state.fx_live = {"EUR/USD": [FX_BASE["EUR"]], "GBP/USD": [FX_BASE["GBP"]],
                                    "Freight idx": [100.0], "Copper idx": [100.0]}
    if not st.session_state.get("feed_on", True):
        return
    st.session_state.tick_n += 1
    rng = np.random.default_rng(st.session_state.tick_n * 977 + 5)
    for k, v in st.session_state.fx_live.items():
        step = rng.normal(0, 0.0009 if "USD" in k else 0.35)
        v.append(round(v[-1] * (1 + step), 5))
        if len(v) > 42:
            del v[0]

def _pulse_html() -> str:
    cells = []
    live = st.session_state.get("fx_live") or {}
    for k, vals in live.items():
        cur = vals[-1]
        d = (cur - vals[0]) / vals[0] if vals[0] else 0
        col = "#22D3EE" if "EUR" in k else ("#A78BFA" if "GBP" in k else ("#FBBF24" if "Freight" in k else "#A3E635"))
        fmtv = f"{cur:.4f}" if "USD" in k else f"{cur:.1f}"
        cells.append(f'<div class="pm-tick"><div class="tk-n">{esc(k)}</div>'
                     f'<div style="display:flex;justify-content:space-between;align-items:center;gap:8px">'
                     f'<span class="tk-v">{fmtv}</span>{spark_svg(vals, col, 92, 26)}</div>'
                     f'<span class="tk-d {"up" if d >= 0 else "dn"}">{"▲" if d >= 0 else "▼"} {abs(d) * 100:.2f}% session</span></div>')
    paused = "" if st.session_state.get("feed_on", True) else ' <span class="bdg bdg-warn">paused</span>'
    return (f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:7px">'
            f'<span style="color:#93A7C4;font-size:.68rem;letter-spacing:2px;text-transform:uppercase;font-weight:700">'
            f'Live market pulse {badge("simulated feed", "sim")}{paused}</span></div>'
            f'<div class="pm-ticker">{"".join(cells)}</div>')

if hasattr(st, "fragment"):
    @st.fragment(run_every=2.0)
    def market_pulse() -> None:
        _tick_market()
        st.markdown(_pulse_html(), unsafe_allow_html=True)
else:
    def market_pulse() -> None:
        _tick_market()
        st.markdown(_pulse_html(), unsafe_allow_html=True)

# ============================================================ sidebar
def sidebar() -> dict:
    sb = st.sidebar
    sb.markdown('<div class="pm-brand" style="margin-bottom:4px"><div class="pm-logo" style="width:36px;height:36px;font-size:18px">🛰️</div>'
                '<div><div style="font-weight:800;font-size:1rem">ProcureMind AI</div>'
                '<div style="color:#93A7C4;font-size:.62rem;letter-spacing:2px">SIMULATION CONSOLE</div></div></div>',
                unsafe_allow_html=True)
    role = sb.selectbox("Operator role", ["Viewer", "Analyst", "Approver", "Admin"], key="role",
                        help="Permissions are enforced in the service layer: only Approver/Admin can decide consequential actions; only Admin can tamper-test the ledger.")
    if st.session_state.get("nav_request"):
        st.session_state.nav = st.session_state.pop("nav_request")
    sb.radio("Navigate", ["🛰️ Mission Control", "🔬 Run Viewer", "🖋️ Approvals", "📊 Analytics", "🧾 Audit Ledger"],
             key="nav", label_visibility="collapsed")
    sb.markdown('<div class="pm-side-h">Scenario lab — applies live</div>', unsafe_allow_html=True)
    preset = sb.selectbox("Parameter preset", list(PRESETS.keys()), key="preset",
                          help="Presets overwrite the objective weights and risk appetite below. Everything recomputes instantly.")
    if preset != st.session_state.get("_preset_last"):
        for k, v in PRESETS[preset].items():
            st.session_state[k] = v
        st.session_state._preset_last = preset
    scenario = sb.selectbox("Scenario", list(SCENARIOS.keys()), format_func=lambda k: SCENARIOS[k]["label"], key="scenario",
                            help=SCENARIOS[st.session_state.get("scenario", "q1")]["desc"])
    c1, c2 = sb.columns(2)
    seed = c1.number_input("Seed", 1, 9999, key="seed", help="Same seed ⇒ byte-identical scenario, model and Pareto front.")
    noise = c2.selectbox("Noise", ["low", "medium", "high"], key="noise", help="Generator jitter + label noise. Watch Analytics → degradation curve.")
    qty = sb.number_input("Quantity (units)", 100, 5000, step=50, key="qty",
                          help="Overrides the parsed PR quantity. MOQ / capacity constraints re-check live.")
    budget = sb.number_input("Budget cap (USD)", 50000, 500000, step=5000, key="budget",
                             help="Plans above the cap are flagged; if all exceed it the optimizer returns needs_review, never a silent guess.")
    shift = sb.slider("Need-by shift (days)", -21, 30, key="shift",
                      help="Moves the effective deadline. Lead-time slack feeds the delivery-risk model.")
    sb.markdown('<div class="pm-side-h">Objective weights</div>', unsafe_allow_html=True)
    w_cost = sb.slider("💰 Cost weight", 0, 100, key="w_cost", help="Normalized with the other three; drives composite ranking and the Pareto knee.")
    w_risk = sb.slider("⏱️ Delivery-risk weight", 0, 100, key="w_risk", help="Higher weight pulls the recommendation toward reliable, nearshore vendors.")
    w_qual = sb.slider("🎯 Quality weight", 0, 100, key="w_qual", help="Blend quality objective in NSGA-II and the knee selector.")
    w_esg = sb.slider("🌱 ESG weight", 0, 100, key="w_esg", help="Supplier sustainability index; also the second tie-break key.")
    appetite = sb.slider("Risk appetite — max P(late) %", 5, 40, key="appetite",
                         help="Recommended plans above this breach the gate and demand human review.")
    sb.markdown('<div class="pm-side-h">Engine & extraction</div>', unsafe_allow_html=True)
    engine_lbl = sb.selectbox("Risk engine", ["ML-enhanced (Level 2)", "Rules only (Level 1)"], key="engine_lbl",
                              help="Level 2 = HistGradientBoosting on synthetic deliveries. Level 3 auto-fallback to rules if sklearn is missing.")
    xconf = sb.slider("Extraction review threshold", 0.50, 0.95, step=0.01, key="xconf",
                      help="Below this field confidence the extractor abstains → needs_review instead of guessing.")
    basis = sb.selectbox("Benchmark basis", ["Category market index", "Last contract (incumbent)"], key="basis",
                         help="Price-benchmarking reference band for the approval interface.")
    excl = sb.multiselect("Exclude suppliers", [s["id"] for s in SUPPLIERS_BASE],
                          format_func=lambda i: next(s["name"] for s in SUPPLIERS_BASE if s["id"] == i), key="excl",
                          help="What-if sandbox: remove vendors and watch the Pareto front re-form.")
    lock_fx = ui_toggle("Lock FX at run time", key="lock_fx",
                        help="Off = pipeline consumes the drifting live sim feed on each interaction. Costs and the front move with the market.")
    pr_note = sb.text_area("Purchase-request note (editable)", height=110, key="pr_note",
                           help="Stage 1 re-parses quantity / need-by / budget from this text live. Mismatches with overrides are flagged, not hidden.")
    sb.markdown('<div class="pm-side-h">Actions</div>', unsafe_allow_html=True)
    can_run = role in ("Analyst", "Approver", "Admin")
    if sb.button("▶ Run live simulation", type="primary", disabled=not can_run,
                 help="Registers a new run, replays the animated pipeline, and raises a fresh approval request." if can_run else "Viewers cannot start runs."):
        st.session_state.request_run = True
    if sb.button("⟲ Reset demo data", disabled=role != "Admin",
                 help="Admin only. Rebuilds synthetic scenarios, ledger and approval queue from scratch."):
        st.session_state.clear()
        toast("Demo reset — reseeding synthetic world…", icon="⟲")
        rerun()
    params = dict(scenario=scenario, seed=int(seed), noise=noise, qty=int(qty), budget=float(budget), shift=int(shift),
                  w_cost=w_cost, w_risk=w_risk, w_qual=w_qual, w_esg=w_esg, appetite=appetite, xconf=xconf,
                  engine="ml" if engine_lbl.startswith("ML") else "rules", basis=basis, excl=list(excl),
                  lock_fx=lock_fx, pr_note=pr_note)
    return params

def sidebar_exports(res: dict) -> None:
    sb = st.sidebar
    sb.markdown('<div class="pm-side-h">Export current state</div>', unsafe_allow_html=True)
    payload = dict(version=VERSION, params=res["params"], params_hash=res["params_hash"],
                   stages=[asdict(s) for s in res["stages"]], reco=res["reco"], baseline=res["baseline"],
                   benchmark=res["benchmark"], plans=res["plans"], trace=res["trace"],
                   labels=dict(data="SIMULATED", predictions="ESTIMATED", approved="VERIFIED"))
    sb.download_button("⬇ Results JSON", json.dumps(payload, indent=2, default=str),
                       f"procuremind_{res['params_hash']}.json", "application/json", key="dl_json")
    buf = io.StringIO()
    wtr = csv.writer(buf)
    wtr.writerow(["supplier", "units", "landed_usd_per_unit", "line_total_usd", "p_late", "quality", "esg"])
    if res["reco"]:
        for sid, u in res["reco"]["units"].items():
            s = next(x for x in res["suppliers"] if x["id"] == sid)
            wtr.writerow([s["name"], u, round(s["landed"], 2), round(u * s["landed"], 2),
                          round(s["p_late"], 4), round(s["quality"], 3), round(s["esg"], 3)])
    sb.download_button("⬇ Plan CSV", buf.getvalue(), "procuremind_plan.csv", "text/csv", key="dl_csv")
    sb.download_button("⬇ Printable report (HTML)", build_report(res), "procuremind_report.html",
                       "text/html", key="dl_report")
    sb.markdown('<div class="pm-shield" style="margin-top:14px"><b>🛡 WHAT THIS SYSTEM WILL NOT DO</b><ul style="margin:6px 0 0;padding-left:16px">'
                '<li>Commit a purchase without human approval</li><li>Touch real supplier or personal data</li>'
                '<li>Hide a score without evidence & confidence</li><li>Send email, ERP calls or payments</li></ul></div>',
                unsafe_allow_html=True)

# ============================================================ pages
def page_overview(res: dict, bundle: dict) -> None:
    reco, bm, bl = res["reco"], res["benchmark"], res["baseline"]
    sups = res["suppliers"]
    ks = st.columns(6)
    cards = [
        kpi("💰", "Savings vs baseline", pct(bm["savings"]) if bm else "—",
            f"{money(bl['total'] - reco['cost']) if reco else '—'} under incumbent", PAL["cyan"]),
        kpi("⏱️", "Portfolio P(late)", pct(reco["risk"]) if reco else "—",
            f"appetite {res['params']['appetite']}%", PAL["red"]),
        kpi("🎯", "Blend quality", f"{reco['quality']:.2f}" if reco else "—", "0–1 index, weighted", PAL["violet"]),
        kpi("🌱", "ESG index", f"{reco['esg']:.2f}" if reco else "—", "supplier sustainability", PAL["lime"]),
        kpi("🏦", "Budget headroom", money(res["params"]["budget"] - reco["cost"]) if reco else "—",
            f"cap {money(res['params']['budget'])}", PAL["amber"]),
        kpi("🧬", "Pareto plans", str(len(res["plans"])), f"{res['needs_review']} stages need review", PAL["magenta"]),
    ]
    for c, h in zip(ks, cards):
        c.markdown(h, unsafe_allow_html=True)
    st.markdown(pipeline_strip(res), unsafe_allow_html=True)
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("## Recommended award — knee of the Pareto front")
        if reco:
            st.markdown(f'<div class="pm-card"><div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px">'
                        f'<b style="font-size:1rem">{money(reco["cost"])} · {reco["n_sup"]} supplier{"s" if reco["n_sup"] > 1 else ""}</b>'
                        f'<span>{badge("estimated", "est")} {badge("simulated data", "sim")}</span></div>'
                        + mix_bar(reco["alloc"], sups)
                        + f'<div style="color:#93A7C4;font-size:.76rem;margin-top:6px">Knee chosen with live weights '
                        f'(cost {res["weights"][0]:.0%} · risk {res["weights"][1]:.0%} · quality {res["weights"][2]:.0%} · ESG {res["weights"][3]:.0%}). '
                        f'Max lead {reco["lead"]}d vs need-by in {res["days_to"]}d.</div></div>', unsafe_allow_html=True)
            show_fig(fig_donut(res))
        else:
            st.markdown('<div class="pm-empty">No feasible plan under current constraints — the optimizer refused to guess. Relax exclusions, budget or quantity in the sidebar.</div>', unsafe_allow_html=True)
        if st.button("🖋️ Review & approve this draft →", type="primary", key="goto_ap"):
            st.session_state.nav_request = "🖋️ Approvals"
            rerun()
    with right:
        ui_toggle("📡 Live market feed", key="feed_on", help="Pause or resume the simulated ticker. One switch, visible state.")
        market_pulse()
        st.markdown("## Landed-cost anatomy")
        if reco:
            show_fig(fig_stack(res))
        show_fig(fig_gauge(res))
    st.markdown("## Supplier intelligence matrix")
    rows = []
    for s in sorted(sups, key=lambda x: -x["composite"]):
        elig = badge("eligible", "ok") if s["eligible"] else f'<span class="bdg bdg-bad" title="{esc(s["excl_reason"])}">excluded</span>'
        hist = f'{s["hist_n"]} deliveries' if s["hist_n"] else badge("no history", "warn")
        rows.append([f'<span class="pm-dot" style="background:{s["color"]};margin-right:7px"></span><b>{esc(s["short"])}</b> {s["flag"]}<br>'
                     f'<span style="color:#93A7C4;font-size:.68rem">{esc(s["region"])} · {hist}</span>',
                     money(s["landed"], 2) if s["landed"] else "—",
                     f'{s["eff_lead"]}d',
                     f'{pct(s["p_late"])}<br>{conf_bar(s["p_conf"])}',
                     f'{s["quality"]:.2f}', f'{s["esg"]:.2f}',
                     f'<b>{s["composite"]:.3f}</b><br>{conf_bar(min(0.99, s["composite"] + 0.15)) if s["eligible"] else conf_bar(0.2)}',
                     elig + (f'<br><span style="color:#93A7C4;font-size:.66rem">{esc(s["excl_reason"])}</span>' if not s["eligible"] else "")])
    st.markdown(table_html(["Supplier", "Landed $/u", "Lead", "P(late) · conf", "Quality", "ESG", "Composite", "Award status"],
                           rows, {1, 2, 4, 5}), unsafe_allow_html=True)
    ic1, ic2 = st.columns([1, 1.6])
    with ic1:
        names = {s["id"]: s["name"] for s in sups}
        pick = st.selectbox("🔎 Inspect supplier", list(names.keys()), format_func=lambda i: names[i], key="insp_sup",
                            help="Deep-dive: risk drivers, history trend and rule/model evidence.")
        s = next(x for x in sups if x["id"] == pick)
        st.markdown(f'<div class="pm-card"><b>{esc(s["name"])}</b> {s["flag"]} {badge("simulated", "sim")}<br>'
                    f'<span style="color:#93A7C4;font-size:.74rem">{esc(s["certs"])}</span><br><br>'
                    f'<span style="font-size:.72rem;color:#93A7C4">12-month on-time trend</span><br>'
                    + spark_svg(s["hist_series"], s["color"], 220, 44)
                    + f'<br><br><span style="font-size:.72rem;color:#93A7C4">Top risk drivers</span><br>'
                    + "".join(f'<span class="ev">{esc(r)}</span>' for r in s["risk_reasons"])
                    + (warnings_html([f"No delivery history — prior applied, qualification gate active."]) if s["hist_n"] == 0 else "")
                    + "</div>", unsafe_allow_html=True)
    with ic2:
        show_fig(fig_contrib(s))
    tc1, tc2 = st.columns([1, 1.3])
    with tc1:
        st.markdown("## Agent trace (latest)")
        items = "".join(f'<div class="t-item"><span class="t-ts">{esc(t["ts"])}</span>{esc(t["msg"])}</div>'
                        for t in res["trace"][-6:])
        st.markdown(f'<div class="pm-trace">{items}</div>', unsafe_allow_html=True)
    with tc2:
        st.markdown("## Run history")
        hrows = []
        for h in st.session_state.history[-7:][::-1]:
            st_map = {"approved": ("APPROVED", "ver"), "rejected": ("REJECTED", "bad"),
                      "awaiting_approval": ("AWAITING HUMAN", "warn"), "needs_review": ("REVIEW", "warn"),
                      "ok": ("OK", "ok"), "failed": ("FAILED", "bad")}
            t, k = st_map.get(h["status"], (h["status"], "info"))
            hrows.append([esc(h["run_id"]), esc(h["ts"][5:16].replace("T", " ")), esc(h["scenario"]),
                          esc(h["engine"]), pct(h["savings"]), pct(h["risk"]), badge(t, k)])
        st.markdown(table_html(["Run", "When", "Scenario", "Engine", "Savings", "Risk", "Status"], hrows, {4, 5}),
                    unsafe_allow_html=True)
    st.markdown('<div class="pm-shield"><b>🛡 WHAT THIS SYSTEM WILL NOT DO — persistent governance panel</b>'
                '<ul style="margin:6px 0 0;padding-left:18px">'
                '<li><b>No autonomous commitment.</b> Every PO is a draft until a human Approver decides (Rule R1, enforced in code).</li>'
                '<li><b>No real data.</b> All suppliers, quotes, prices and histories are seeded synthetic fiction (Rule R2).</li>'
                '<li><b>No black-box scores.</b> Every number ships with evidence, confidence and pipeline version (Rule R3).</li>'
                '<li><b>No side effects.</b> No emails, ERP writes, payments or network calls. Auto-approve is disabled by design.</li>'
                '<li><b>Known limits.</b> Estimates are calibrated on synthetic data only; FX feed is a random walk; not production advice.</li></ul>'
                f'<div style="margin-top:8px">{badge("simulated", "sim")} seeded fiction &nbsp;{badge("estimated", "est")} model output &nbsp;{badge("verified", "ver")} human-approved / ledger-verified</div></div>',
                unsafe_allow_html=True)

def page_run_viewer(res: dict, bundle: dict) -> None:
    c1, c2 = st.columns([2.2, 1])
    with c1:
        st.markdown(f'<div class="pm-card"><b>Run {esc(st.session_state.active_run)}</b> · '
                    f'{esc(SCENARIOS[res["params"]["scenario"]]["label"])} {badge("simulated", "sim")}<br>'
                    f'<span style="color:#93A7C4;font-size:.74rem">pipeline v{VERSION} · engine {esc(res["engine"])} · seed {res["params"]["seed"]} · '
                    f'determinism hash <code>{res["params_hash"]}</code> · total {res["total_ms"]:.0f} ms · '
                    f'expected edges: {", ".join(SCENARIOS[res["params"]["scenario"]]["edges"])}</span></div>',
                    unsafe_allow_html=True)
    with c2:
        if st.button("↻ Replay run deterministically", key="replay_btn",
                     help="Same parameters ⇒ identical results, replayed with the live animation."):
            st.session_state.request_run = True
            rerun()
    st.caption("Every sidebar control re-runs the affected stages live — this page is the what-if sandbox.")
    st.markdown(pipeline_strip(res), unsafe_allow_html=True)
    st.markdown("### Agent plan (planner → policy gate → executor)")
    plan_rows = [[str(i + 1), esc(n), esc(cap),
                  badge("gated · human", "warn") if i == 5 else badge("auto", "info"),
                  ["Parse & validate the requirement note", "Score reliability from synthetic histories",
                   "Extract quotes, normalize FX, cross-check totals", "Predict P(late) with calibrated model + abstention",
                   "Evolve Pareto allocations under MOQ/capacity/budget", "Benchmark price and raise the approval gate"][i]]
                 for i, (n, cap) in enumerate(STAGE_DEFS)]
    st.markdown(table_html(["#", "Action", "Capability", "Policy", "Justification"], plan_rows), unsafe_allow_html=True)
    sups = res["suppliers"]
    for s in res["stages"]:
        head = f"Stage {s.idx}/6 · {s.name} — {s.capability}"
        with st.expander(head, expanded=s.status != "ok"):
            st.markdown(f'{status_chip(s.status)} &nbsp; confidence {conf_bar(s.confidence)} &nbsp; '
                        f'<span style="color:#93A7C4;font-size:.74rem">{s.ms:.1f} ms · evidence {ev_chips(s.evidence[:4])}</span>',
                        unsafe_allow_html=True)
            st.markdown(warnings_html(s.warnings), unsafe_allow_html=True)
            if s.idx == 1:
                p = s.payload
                st.markdown(table_html(["Field", "Parsed from note", "Applied (live)", "Source"],
                            [["Quantity", f"{p['parsed_qty']:,} u" if p["parsed_qty"] else "—", f"{p['qty']:,} u", "sidebar override" if p["parsed_qty"] != p["qty"] else "note"],
                             ["Need-by", esc(p["need_by"] or "—"), f"in {p['days_to']} days (shift {res['params']['shift']:+d}d)", "note + slider"],
                             ["Budget", money(p["parsed_budget"]) if p["parsed_budget"] else "—", money(p["budget"]), "sidebar override" if p["parsed_budget"] != p["budget"] else "note"]]),
                            unsafe_allow_html=True)
                st.markdown(f'<div class="pm-quote">{esc(res["params"]["pr_note"])}</div>', unsafe_allow_html=True)
            elif s.idx == 2:
                st.markdown(table_html(["Supplier", "Reliability", "Confidence", "History", "Eligibility"],
                            [[esc(x["short"]), f'{x["reliability"]:.2f}', conf_bar(x["rel_conf"]),
                              f'{x["hist_n"]} deliveries',
                              badge("eligible", "ok") if x["eligible"] else esc(x["excl_reason"])] for x in sups]),
                            unsafe_allow_html=True)
                st.caption("Reliability = 0.6·on-time + 0.25·(1 − 8·defect) + 0.15·recency. Missing history ⇒ category prior 0.72 @ conf 0.45, never an invented record.")
            elif s.idx == 3:
                pick = st.selectbox("Quotation document", [x["id"] for x in sups],
                                    format_func=lambda i: next(x["name"] for x in sups if x["id"] == i), key="quote_sup")
                sv = next(x for x in sups if x["id"] == pick)
                qc1, qc2 = st.columns([1.2, 1])
                with qc1:
                    st.markdown(f'<div class="pm-quote">{highlight_doc(sv["quote_text"], sv["extraction"])}</div>',
                                unsafe_allow_html=True)
                    st.caption("Highlighted spans = offline extractor evidence (simulated LLM extraction, deterministic regex engine).")
                with qc2:
                    st.markdown(table_html(["Field", "Value", "Conf"],
                                [[esc(k), esc(v["value"] if v["value"] is not None else "MISSING"), conf_bar(v["conf"])]
                                 for k, v in sv["extraction"].items()]), unsafe_allow_html=True)
                st.markdown(table_html(["Supplier", "Cur", "Unit (native)", "FX→USD", "Freight/u", "Duty", "Landed $/u", "Comparable"],
                            [[esc(x["short"]), esc(x["extraction"]["currency"]["value"] or "—"),
                              f'{x["extraction"]["unit_price"]["value"]:.2f}' if x["extraction"]["unit_price"]["value"] else "—",
                              f'{res["fx"].get(x["extraction"]["currency"]["value"] or "USD", 1.0):.3f}',
                              money(x["freight"], 2), pct(x["duty"], 1),
                              money(x["landed"], 2) if x["landed"] else "—",
                              badge("yes", "ok") if x["eligible"] else badge("no", "bad")] for x in sups], {3, 4, 6}),
                            unsafe_allow_html=True)
                st.caption(f"FX snapshot {res['fx_asof']} · lock={'on' if res['params']['lock_fx'] else 'OFF — live sim feed'}")
            elif s.idx == 4:
                st.markdown(f'Engine <b>{esc(res["engine"])}</b> · holdout AUC <b>{res["auc"]:.3f}</b> '
                            f'(95% CI {bundle["auc_ci"][0]:.3f}–{bundle["auc_ci"][1]:.3f}) · binned calibration active · '
                            f'{badge("estimated", "est")}', unsafe_allow_html=True)
                show_fig(fig_composite(res))
                st.caption("Composite = Σ weight × normalized component. Every bar segment is a named, reproducible contribution — Rule R3.")
                st.markdown(table_html(["Supplier", "P(late)", "Conf", "Top drivers (Δ vs cohort median)"],
                            [[esc(x["short"]), pct(x["p_late"]), conf_bar(x["p_conf"]),
                              "".join(f'<span class="ev">{esc(r)}</span>' for r in x["risk_reasons"])] for x in sups]),
                            unsafe_allow_html=True)
            elif s.idx == 5:
                show_fig(fig_pareto(res))
                if res["plans"]:
                    prows = []
                    for p in sorted(res["plans"], key=lambda x: x.get("knee", 9))[:8]:
                        prows.append(["★ KNEE" if p is res["reco"] else "front",
                                      esc(mix_str(p["alloc"], sups)), money(p["cost"]), pct(p["risk"]),
                                      f'{p["quality"]:.2f}', f'{p["esg"]:.2f}', f'{p["lead"]}d',
                                      badge("within budget", "ok") if p["budget_ok"] else badge("over budget", "bad")])
                    st.markdown(table_html(["", "Allocation", "Cost", "P(late)", "Quality", "ESG", "Lead", "Budget"],
                                prows, {2, 4, 5}), unsafe_allow_html=True)
                st.caption("NSGA-II · pop 64 · 34 generations · objectives cost↓ risk↓ quality↑ · concentration penalty 0.06·Σx² · MOQ/capacity repair · seeded.")
                aps = [a for a in st.session_state.approvals if a["run_id"] == st.session_state.active_run]
                st.markdown(po_card(res, aps[-1] if aps else None), unsafe_allow_html=True)
                st.markdown('<div class="pm-gate">🔒 Rule R1 — this draft is a proposal. The executor will never convert it to a commitment; only a human Approver can.</div>',
                            unsafe_allow_html=True)
            elif s.idx == 6:
                if res["benchmark"]:
                    show_fig(fig_benchmark(res))
                    bm = res["benchmark"]
                    st.markdown(f'**Verdict:** {esc(bm["verdict"])} · savings vs baseline **{pct(bm["savings"])}** · basis: {esc(bm["basis"])}',
                                unsafe_allow_html=True)
                    st.markdown(diff_table(res), unsafe_allow_html=True)
                if st.button("Open approval queue →", key="goto_ap2", type="primary"):
                    st.session_state.nav_request = "🖋️ Approvals"
                    rerun()
    with st.expander("📎 Evidence ledger — every claim traceable", expanded=False):
        for e in res["evidence"]:
            st.markdown(f'<div class="pm-anchor" id="ev-{e["id"]}"><span class="ev">{e["id"]}</span> '
                        f'<b style="font-size:.8rem">{esc(e["label"])}</b> '
                        f'<span style="color:#93A7C4;font-size:.68rem">stage {e["stage"]} · {esc(e["kind"])}</span></div>'
                        f'<div class="pm-quote" style="margin:4px 0 12px">{esc(e["detail"])}</div>', unsafe_allow_html=True)
    with st.expander("🧭 Full reasoning trace (replayable)", expanded=False):
        items = "".join(f'<div class="t-item"><span class="t-ts">{esc(t["ts"])}</span>'
                        f'<b>S{t["stage"]}</b> {esc(t["msg"])} {ev_chips(t["evidence"])}</div>' for t in res["trace"])
        st.markdown(f'<div class="pm-trace">{items}</div>', unsafe_allow_html=True)

def page_approvals(res: dict) -> None:
    role = st.session_state.get("role", "Approver")
    st.markdown('<div class="pm-gate">🔒 <b>Policy gate R1.</b> Consequential actions pause here. The agent proposes; a human disposes. '
                'Auto-approve does not exist in this build.</div>', unsafe_allow_html=True)
    aps = st.session_state.approvals
    pending = [a for a in aps if a["status"] == "pending"]
    st.markdown(f"## Pending queue ({len(pending)})")
    if not pending:
        st.markdown('<div class="pm-empty">Queue clear ✓ — run a scenario or move a slider after a decision to raise a fresh proposal.</div>',
                    unsafe_allow_html=True)
    for ap in pending:
        st.markdown(f'<div class="pm-card"><b>{esc(ap["po_id"])}</b> · {esc(ap["id"])} · run {esc(ap["run_id"])} · '
                    f'{esc(SCENARIOS[ap["scenario"]]["label"])} {badge("simulated", "sim")} {badge("estimated", "est")}<br>'
                    f'<span style="color:#93A7C4;font-size:.74rem">raised {esc(ap["created"])} · confidence {ap["confidence"]:.2f} · '
                    f'savings {pct(ap["savings"])} · P(late) {pct(ap["risk"])} · params {esc(ap["params_hash"])}</span></div>',
                    unsafe_allow_html=True)
        st.markdown(diff_table(res), unsafe_allow_html=True)
        if ap["warnings"]:
            with st.expander(f"⚠️ Reviewer flags ({len(ap['warnings'])})", expanded=True):
                st.markdown(warnings_html(ap["warnings"]), unsafe_allow_html=True)
        can_decide = role in ("Approver", "Admin")
        if not can_decide:
            st.markdown(f'<div class="pm-gate">🛡️ Service-layer check: role <b>{esc(role)}</b> cannot decide consequential actions. '
                        'Switch to Approver or Admin in the sidebar.</div>', unsafe_allow_html=True)
        reason_key = f"reason_{ap['id']}"
        reason = st.text_area("Reviewer reason (required to reject; recorded in the hash-chained ledger)",
                              key=reason_key, height=70, placeholder="e.g. Savings verified vs index; dual-source within appetite.")
        b1, b2, _ = st.columns([1, 1, 2])
        with b1:
            ok = st.button("✓ Approve commitment", type="primary", disabled=not can_decide, key=f"approve_{ap['id']}")
        with b2:
            no = st.button("✕ Reject draft", disabled=not can_decide, key=f"reject_{ap['id']}")
        if ok or no:
            if not can_decide:
                st.error("🛡️ Rule R1 enforcement: this role has no approval authority. Decision refused by the service layer.")
                log_event("warning", "Approval attempt refused by role gate", role=role)
            elif no and not reason.strip():
                st.warning("A rejection needs a reason — it becomes part of the permanent audit record.")
            else:
                ap.update(status="approved" if ok else "rejected", reason=reason.strip() or "Approved without comment.",
                          decider=f"You ({role})", decided_at=datetime.now().isoformat(timespec="seconds"))
                audit_append(role.lower(), f"decision_{ap['status']}", ap["id"],
                             dict(reason=ap["reason"], po=ap["po_id"], cost=ap["cost"]))
                for h in st.session_state.history:
                    if h["run_id"] == ap["run_id"]:
                        h["status"] = ap["status"]
                log_event("info", f"Human decision: {ap['status']}", approval=ap["id"])
                st.session_state.pending_sound = "success" if ok else "reject"
                toast(f"{ap['po_id']} {'APPROVED — commitment released (simulated ERP)' if ok else 'REJECTED — back to the optimizer'}",
                      icon="✅" if ok else "🛑")
                st.session_state.pop(reason_key, None)
                rerun()
    st.markdown("## Decided ledger")
    decided = [a for a in aps if a["status"] != "pending"]
    if not decided:
        st.markdown('<div class="pm-empty">No decisions yet.</div>', unsafe_allow_html=True)
    for a in decided[::-1]:
        stamp = badge("verified · approved", "ver") if a["status"] == "approved" else badge("rejected", "bad")
        st.markdown(f'<div class="pm-card"><b>{esc(a["po_id"])}</b> {stamp} · {esc(a["id"])} · {money(a["cost"])} · '
                    f'savings {pct(a["savings"])}<br><span style="color:#93A7C4;font-size:.76rem">'
                    f'{esc(a["decider"])} · {esc(a["decided_at"])}<br>“{esc(a["reason"])}”</span></div>',
                    unsafe_allow_html=True)

def page_analytics(res: dict, bundle: dict) -> None:
    bm = res["benchmark"]
    sav = bm["savings"] if bm else 0.0
    rr = res["needs_review"] / 6
    checks = [("Delivery-risk AUC ≥ 0.80", res["auc"], THRESHOLDS["auc_min"], res["auc"] >= THRESHOLDS["auc_min"], f'{res["auc"]:.3f}'),
              ("Savings ≥ 5%", sav, THRESHOLDS["savings_min"], sav >= THRESHOLDS["savings_min"], pct(sav)),
              ("Review rate ≤ 50%", rr, THRESHOLDS["review_rate_max"], rr <= THRESHOLDS["review_rate_max"], pct(rr, 0)),
              ("Pipeline ≤ 2000 ms", res["total_ms"], THRESHOLDS["latency_ms_max"], res["total_ms"] <= THRESHOLDS["latency_ms_max"], f'{res["total_ms"]:.0f} ms')]
    cc = st.columns(4)
    for c, (label, _v, _t, passed, disp) in zip(cc, checks):
        c.markdown(f'<div class="pm-card"><div class="k-label" style="color:#93A7C4;font-size:.66rem;letter-spacing:1.6px;text-transform:uppercase">{esc(label)}</div>'
                   f'<div style="font-size:1.3rem;font-weight:800;margin:4px 0">{disp}</div>'
                   f'{badge("pass", "ver") if passed else badge("below threshold", "bad")}</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("## Savings vs baseline buyer — run history")
        show_fig(fig_savings(st.session_state.history))
        st.markdown("## Pareto-front coverage (current run)")
        show_fig(fig_pareto(res))
        st.markdown("## Stage outcome breakdown")
        show_fig(fig_status_donut(res))
    with c2:
        st.markdown("## Per-stage latency (laptop CPU)")
        show_fig(fig_latency(res))
        st.markdown("## Confidence calibration — reliability")
        show_fig(fig_reliability(bundle))
        st.markdown("## Robustness — degradation under noise")
        with st.spinner("Running noise ablation (3 pipelines)…"):
            df = degradation(res["params"]["seed"], res["params"]["scenario"], res["params"]["engine"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df["noise"], y=df["savings"], name="Savings", mode="lines+markers+text",
                                 text=[f"{v:.1%}" for v in df["savings"]], textposition="top center",
                                 line=dict(color="#22D3EE", width=2.5), marker=dict(size=10)))
        fig.add_trace(go.Scatter(x=df["noise"], y=df["auc"], name="Risk AUC", mode="lines+markers+text",
                                 text=[f"{v:.3f}" for v in df["auc"]], textposition="bottom center",
                                 line=dict(color="#E879F9", width=2.5, dash="dot"), marker=dict(size=10, symbol="diamond")))
        fig.update_yaxes(title="metric value", range=[0, 1])
        show_fig(_lay(fig, 300))
    with st.expander("🗂 Model card — HGB delivery-risk (registry entry)", expanded=False):
        st.markdown(table_html(["Attribute", "Value"],
                    [["Name / version", esc(bundle["version"])],
                     ["Purpose", "P(late delivery) per supplier; calibrated, abstains on missing history"],
                     ["Features", esc(", ".join(FEATURES))],
                     ["Training data", f'{bundle["rows"]} synthetic deliveries · checksum {bundle["checksum"]} · seed {res["params"]["seed"]} · noise {res["params"]["noise"]}'],
                     ["Holdout AUC", f'{bundle["auc"]:.3f} (bootstrap 95% CI {bundle["auc_ci"][0]:.3f}–{bundle["auc_ci"][1]:.3f}, 200 resamples)'],
                     ["Calibration", "5-bin reliability mapping, monotone-enforced (isotonic-lite)"],
                     ["Fallback", "Level 3 → transparent logistic rules; visible notice in Stage 4"],
                     ["Limitations", "Synthetic-only; no real-world accuracy claim; retrain + revalidate before any production use"]]),
                    unsafe_allow_html=True)
    metrics = dict(version=VERSION, params_hash=res["params_hash"],
                   auc=res["auc"], auc_ci95=list(bundle["auc_ci"]), savings=sav,
                   pareto_plans=len(res["plans"]), review_rate=rr, latency_ms=res["total_ms"],
                   thresholds=THRESHOLDS, passes={c[0]: bool(c[3]) for c in checks})
    st.download_button("⬇ metrics.json (with bootstrap CIs)", json.dumps(metrics, indent=2),
                       "metrics.json", "application/json", key="dl_metrics")

def page_audit() -> None:
    ok, broken = audit_verify()
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    with c1:
        q = st.text_input("Search ledger (actor / action / ref)", key="audit_q", placeholder="e.g. decision, agent, AP-004")
    with c2:
        if st.button("🔐 Verify integrity", key="verify_btn"):
            ok, broken = audit_verify()
            audit_append("system", "verify", "ledger", dict(ok=ok, broken=broken))
            ok, broken = audit_verify()
            st.session_state.pending_sound = "success" if ok else "alert"
            toast("Hash chain intact ✓" if ok else f"Tampering detected at seq {broken}", icon="🔐" if ok else "🚨")
            rerun()
    role = st.session_state.get("role", "Approver")
    with c3:
        if st.button("🧪 Tamper test", disabled=role != "Admin", key="tamper_btn",
                     help="Admin-only demonstration: mutate one entry without rehashing, then verify."):
            seq = audit_tamper()
            st.session_state.pending_sound = "alert"
            toast(f"Entry #{seq} mutated (simulated attack). Verify to catch it.", icon="🧪")
            rerun()
    with c4:
        if st.button("♻ Restore ledger", disabled=role != "Admin", key="restore_btn",
                     help="Rebuild from the canonical backup copy (simulated recovery)."):
            audit_restore()
            st.session_state.pending_sound = "success"
            toast("Ledger restored from canonical backup.", icon="♻️")
            rerun()
    if ok:
        st.markdown(f'<div class="pm-card" style="border-color:rgba(52,211,153,.5)">🔐 <b>Integrity verified.</b> '
                    f'{len(st.session_state.audit)} entries · SHA-256 hash chain unbroken · {badge("verified", "ver")}</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="pm-card" style="border-color:rgba(244,63,94,.6)">🚨 <b>TAMPERING DETECTED</b> at sequence '
                    f'{", ".join(map(str, broken))}. Downstream links no longer match. {badge("integrity failed", "bad")} '
                    f'Use Restore (Admin) to recover.</div>', unsafe_allow_html=True)
    rows = []
    ql = (q or "").lower()
    for e in st.session_state.audit[::-1]:
        if ql and ql not in f"{e['actor']} {e['action']} {e['ref']}".lower():
            continue
        link = badge("✗ broken", "bad") if e["seq"] in broken else badge("✓ linked", "ok")
        rows.append([str(e["seq"]), esc(e["ts"][5:].replace("T", " ")), esc(e["actor"]),
                     f"<b>{esc(e['action'])}</b>", esc(e["ref"]),
                     f'<code style="font-size:.66rem">{e["hash"][:10]}…</code>',
                     f'<code style="font-size:.66rem;color:#93A7C4">{e["prev"][:10]}…</code>', link])
    if rows:
        st.markdown(table_html(["Seq", "Timestamp", "Actor", "Action", "Ref", "Hash", "Prev", "Chain"], rows, {0}),
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="pm-empty">No ledger entries match that search.</div>', unsafe_allow_html=True)
    buf = io.StringIO()
    wtr = csv.writer(buf)
    wtr.writerow(["seq", "prev_hash", "hash", "actor", "action", "ref", "ts", "payload"])
    for e in st.session_state.audit:
        wtr.writerow([e["seq"], e["prev"], e["hash"], e["actor"], e["action"], e["ref"], e["ts"], e["payload"]])
    st.download_button("⬇ Audit ledger CSV", buf.getvalue(), "audit_ledger.csv", "text/csv", key="dl_audit")

# ============================================================ header / main
def header(res: dict | None) -> None:
    c1, c2 = st.columns([2.1, 1.3])
    with c1:
        st.markdown('<div class="pm-brand"><div class="pm-logo">🛰️</div><div>'
                    '<div class="pm-title">ProcureMind AI</div>'
                    '<div class="pm-sub">Autonomous Procurement Intelligence · Simulation Console</div></div></div>',
                    unsafe_allow_html=True)
    with c2:
        aps = [a for a in st.session_state.approvals if a["run_id"] == st.session_state.get("active_run")]
        if aps and aps[-1]["status"] == "pending":
            chip = '<span class="pm-chip"><span class="pm-dot pm-pulse" style="background:#FBBF24"></span>Awaiting human approval</span>'
        elif aps and aps[-1]["status"] == "approved":
            chip = '<span class="pm-chip"><span class="pm-dot" style="background:#34D399"></span>Commitment approved · verified</span>'
        elif aps and aps[-1]["status"] == "rejected":
            chip = '<span class="pm-chip"><span class="pm-dot" style="background:#F43F5E"></span>Draft rejected</span>'
        else:
            chip = '<span class="pm-chip"><span class="pm-dot pm-pulse" style="background:#22D3EE"></span>Agent online</span>'
        t1, t2 = st.columns([1.6, 1])
        t1.markdown(f'<div style="text-align:right;padding-top:8px">{chip}</div>', unsafe_allow_html=True)
        ui_toggle("🔊 Sound" if st.session_state.get("sound_on", True) else "🔇 Muted",
                  key="sound_on", help="One switch mutes every chime. Sounds are tied to visible events only.")
    st.session_state.sound_slot = st.empty()
    if st.session_state.get("pending_sound"):
        play(st.session_state.pop("pending_sound"))

def main() -> None:
    st.set_page_config(page_title="ProcureMind AI — Procurement Intelligence", page_icon="🛰️",
                       layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    _tick_market()
    params = sidebar()
    sc = gen_scenario(params["scenario"], params["seed"], params["noise"])
    with st.spinner("Training delivery-risk model on synthetic deliveries (CPU)…"):
        bundle = get_model(params["seed"], params["noise"], params["engine"])
    res = compute_pipeline(params, sc, bundle)
    replay = st.session_state.pop("request_run", False)
    if not st.session_state.booted or replay:
        header(res)
        live_boot(res)
        register_run(res)
        st.session_state.booted = True
        play("success")
        toast(f"Run {st.session_state.active_run} complete — 1 consequential action awaiting human approval.", icon="🛰️")
    else:
        ensure_active_approval(res)
        for h in st.session_state.history:
            if h["run_id"] == st.session_state.active_run:
                fresh = history_row(res, h["run_id"])
                fresh["ts"] = h["ts"]
                st.session_state.history[st.session_state.history.index(h)] = fresh
        header(res)
    sidebar_exports(res)
    nav = st.session_state.get("nav", "🛰️ Mission Control")
    if nav.startswith("🛰️"):
        page_overview(res, bundle)
    elif nav.startswith("🔬"):
        page_run_viewer(res, bundle)
    elif nav.startswith("🖋️"):
        page_approvals(res)
    elif nav.startswith("📊"):
        page_analytics(res, bundle)
    else:
        page_audit()
    st.markdown(f'<div style="text-align:center;color:#93A7C4;font-size:.68rem;margin-top:26px;letter-spacing:1.4px">'
                f'PROCUREMIND v{VERSION} · ALL DATA SYNTHETIC · OFFLINE · NO API KEYS · HUMAN APPROVAL IS MANDATORY</div>',
                unsafe_allow_html=True)

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        tb = traceback.extract_tb(exc.__traceback__)
        where = f"{os.path.basename(tb[-1].filename)}:{tb[-1].lineno} in {tb[-1].name}" if tb else "unknown"
        log_event("error", "Unhandled exception", type=type(exc).__name__, detail=str(exc)[:300], where=where)
        st.error("⚠️ Something interrupted the simulation. Your ledger and approvals are safe. "
                 "Press ▶ Run live simulation, or switch the role to Admin and use ⟲ Reset demo data. "
                 "Safe diagnostics are below.")
        with st.expander("Diagnostics (safe context only)"):
            st.code(f"{type(exc).__name__}: {str(exc)[:400]}\n  at {where}")
        st.stop()