"""
Resume Matcher AI — Streamlit Application.

A SaaS-style interface organised into three pages:
1. Home              — hero, workflow, resume upload card and job description card.
2. Analysis Results  — tabs: Overview, Skill Gap, Explainable AI, AI Recommendations, Dashboard.
3. Download Report   — report preview and PDF download.

All analysis logic lives in the ``modules`` package; this file only handles layout,
styling, navigation and session state.
"""

import html
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.ai_recommendations import generate_recommendations, get_gemini_api_key
from modules.explainable_ai import (
    create_contribution_breakdown_chart,
    create_section_relevance_chart,
    generate_gemini_xai_summary,
    generate_xai_explanation,
)
from modules.jd_analyzer import analyze_job_description
from modules.matching_engine import (
    DEFAULT_KEYWORD_WEIGHT,
    run_matching,
)
from modules.report_generator import generate_pdf_report
from modules.resume_parser import parse_resume


NAV_PAGES = ["Home", "Analysis Results", "Download Report"]
NAV_LABELS = {
    "Home": ":material/home: Home",
    "Analysis Results": ":material/analytics: Analysis Results",
    "Download Report": ":material/download: Download Report",
}

NAVY = "#14246B"
VIOLET = "#7C3AED"
GREEN = "#16A34A"
RED = "#EF4444"
SLATE = "#334155"

SECTION_LABELS = {
    "work_experience": "Work Experience",
    "projects": "Projects",
    "education": "Education",
}

# Inline SVG icon paths (24x24 viewBox, stroke style) so icons render without extra dependencies.
_ICON_PATHS = {
    "file": '<path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/>',
    "briefcase": '<rect x="2" y="7" width="20" height="14" rx="2" ry="2"/><path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "layers": '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><polyline points="9 12 11 14 15 10"/>',
    "bulb": '<path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/>',
    "chart": '<line x1="12" y1="20" x2="12" y2="10"/><line x1="18" y1="20" x2="18" y2="4"/><line x1="6" y1="20" x2="6" y2="16"/>',
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/>',
    "download": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/>',
    "sparkles": '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/><path d="M19 15l.7 1.8L21.5 17.5l-1.8.7L19 20l-.7-1.8-1.8-.7 1.8-.7z"/>',
    "check": '<circle cx="12" cy="12" r="10"/><polyline points="8 12 11 15 16 9"/>',
    "alert": '<path d="M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
    "search": '<circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>',
}


def _icon(name: str, size: int = 20) -> str:
    """Return an inline SVG icon."""
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{_ICON_PATHS[name]}</svg>'
    )


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

def _inject_custom_css() -> None:
    """Apply the SaaS design system: light theme, deep navy primary, violet accent."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {
            --navy: #14246B;
            --navy-dark: #0B1544;
            --violet: #7C3AED;
            --ink: #0F172A;
            --muted: #64748B;
            --line: #E6E8F0;
            --soft: #F4F5FA;
            --green: #16A34A;
            --red: #EF4444;
        }

        html, body, .stApp, button, input, textarea {
            font-family: 'Inter', -apple-system, 'Segoe UI', Roboto, sans-serif;
        }
        .stApp { background: #F6F7FB; color: var(--ink); }
        #MainMenu, footer, [data-testid="stAppDeployButton"], [data-testid="stDeployButton"] { display: none !important; }
        header[data-testid="stHeader"] { background: transparent; }
        .block-container { padding: 1.6rem 2.2rem 3rem; max-width: 1180px; }
        h1, h2, h3, h4 { color: var(--navy-dark); letter-spacing: -0.01em; }

        /* ---------- Sidebar ---------- */
        [data-testid="stSidebar"] {
            background: #FFFFFF;
            border-right: 1px solid var(--line);
        }
        [data-testid="stSidebar"] > div:first-child { padding-top: 0.5rem; }
        .rm-brand { display: flex; align-items: center; gap: 0.7rem; padding: 0.4rem 0.2rem 1rem; }
        .rm-brand-mark {
            width: 40px; height: 40px; border-radius: 12px; color: #fff;
            background: linear-gradient(135deg, var(--navy) 0%, var(--violet) 100%);
            display: flex; align-items: center; justify-content: center;
            box-shadow: 0 6px 14px rgba(124, 58, 237, 0.28);
        }
        .rm-brand-name { font-weight: 800; font-size: 1.02rem; color: var(--navy-dark); line-height: 1.15; }
        .rm-brand-sub { font-size: 0.74rem; color: var(--muted); margin-top: 2px; }

        .st-key-nav_page [role="radiogroup"] { gap: 0.3rem; }
        .st-key-nav_page [data-testid="stRadioOption"] {
            padding: 0.62rem 0.8rem; border-radius: 10px; width: 100%;
            transition: background 0.15s ease; cursor: pointer;
        }
        .st-key-nav_page [data-testid="stRadioOption"]:hover { background: var(--soft); }
        .st-key-nav_page [data-testid="stRadioOption"] > div > div:first-child { display: none; }
        .st-key-nav_page [data-testid="stRadioOption"] p { font-weight: 600; color: #475569; font-size: 0.93rem; }
        .st-key-nav_page [data-testid="stRadioOption"][data-selected="true"] {
            background: linear-gradient(90deg, rgba(124, 58, 237, 0.12), rgba(20, 36, 107, 0.05));
            box-shadow: inset 3px 0 0 var(--violet);
        }
        .st-key-nav_page [data-testid="stRadioOption"][data-selected="true"] p { color: var(--navy); }

        .rm-status { display: flex; flex-direction: column; gap: 0.4rem; margin: 1.1rem 0 0.8rem; }
        .rm-status-row {
            display: flex; justify-content: space-between; align-items: center;
            font-size: 0.8rem; color: #475569; background: var(--soft);
            padding: 0.45rem 0.7rem; border-radius: 9px;
        }
        .rm-dot { font-weight: 700; font-size: 0.75rem; }
        .rm-dot.ok { color: var(--green); }
        .rm-dot.wait { color: #94A3B8; }

        /* ---------- Hero ---------- */
        .rm-hero {
            background: linear-gradient(120deg, #0B1544 0%, #14246B 45%, #6D28D9 100%);
            border-radius: 22px; padding: 2.3rem 2.6rem; color: #fff;
            box-shadow: 0 18px 40px rgba(20, 36, 107, 0.22);
            position: relative; overflow: hidden;
        }
        .rm-hero::after {
            content: ""; position: absolute; right: -80px; top: -90px; width: 300px; height: 300px;
            border-radius: 50%; background: radial-gradient(circle, rgba(255,255,255,0.18), transparent 70%);
        }
        .rm-hero-badge {
            display: inline-flex; align-items: center; gap: 0.45rem; font-size: 0.78rem; font-weight: 600;
            background: rgba(255,255,255,0.14); padding: 0.3rem 0.8rem; border-radius: 999px;
            border: 1px solid rgba(255,255,255,0.22);
        }
        .rm-hero h1 {
            color: #fff; font-size: 2.05rem; font-weight: 800; line-height: 1.18;
            margin: 0.9rem 0 0.7rem; max-width: 640px;
        }
        .rm-hero p { color: #DDE3FF; font-size: 1rem; line-height: 1.6; max-width: 620px; margin: 0; }
        .rm-hero-actions { display: flex; align-items: center; gap: 1rem; margin-top: 1.4rem; flex-wrap: wrap; }
        a.rm-cta, a.rm-cta:visited {
            background: #fff; color: var(--navy) !important; font-weight: 700; font-size: 0.95rem;
            padding: 0.7rem 1.5rem; border-radius: 12px; text-decoration: none !important;
            box-shadow: 0 8px 18px rgba(0,0,0,0.18); transition: transform 0.15s ease;
        }
        a.rm-cta:hover { transform: translateY(-1px); }
        .rm-hero-note { font-size: 0.82rem; color: #C7D0FF; }

        /* ---------- Cards ---------- */
        .rm-feature, .saas-card {
            background: #fff; border: 1px solid var(--line); border-radius: 16px;
            padding: 1.1rem 1.2rem; box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .rm-feature-icon {
            width: 38px; height: 38px; border-radius: 11px; display: flex; align-items: center; justify-content: center;
            background: linear-gradient(135deg, rgba(20,36,107,0.10), rgba(124,58,237,0.16)); color: var(--violet);
            margin-bottom: 0.7rem;
        }
        .rm-feature h4, .rm-card-title { margin: 0 0 0.3rem; font-size: 0.98rem; font-weight: 700; color: var(--navy-dark); }
        .rm-feature p { margin: 0; font-size: 0.85rem; color: var(--muted); line-height: 1.5; }

        .rm-section-title { font-size: 1.15rem; font-weight: 800; color: var(--navy-dark); margin: 1.6rem 0 0.2rem; }
        .rm-section-sub { font-size: 0.88rem; color: var(--muted); margin: 0 0 0.9rem; }

        .rm-features { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; }
        .rm-steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; }
        .rm-step {
            background: #fff; border: 1px solid var(--line); border-radius: 16px; padding: 1rem 1.2rem;
            display: flex; gap: 0.9rem; align-items: flex-start; box-shadow: 0 2px 10px rgba(15,23,42,0.04);
        }
        .rm-step-num {
            flex: 0 0 34px; height: 34px; border-radius: 50%; color: #fff; font-weight: 700; font-size: 0.95rem;
            background: linear-gradient(135deg, var(--navy), var(--violet));
            display: flex; align-items: center; justify-content: center;
        }
        .rm-step h4 { margin: 0 0 2px; font-size: 0.95rem; font-weight: 700; }
        .rm-step p { margin: 0; font-size: 0.82rem; color: var(--muted); line-height: 1.45; }

        /* Input cards (key-based containers hold the Streamlit widgets) */
        .st-key-resume_card, .st-key-jd_card {
            background: #fff; border: 1px solid var(--line); border-radius: 18px;
            padding: 1.3rem 1.4rem 1.4rem; box-shadow: 0 4px 16px rgba(15,23,42,0.05);
        }
        .rm-card-head { display: flex; align-items: center; gap: 0.75rem; margin-bottom: 0.9rem; }
        .rm-card-head .rm-feature-icon { margin: 0; }
        .rm-card-head h3 { margin: 0; font-size: 1.05rem; font-weight: 700; }
        .rm-card-head p { margin: 0; font-size: 0.82rem; color: var(--muted); }

        /* Bordered containers act as chart / content cards */
        [class*="st-key-rmcard_"] {
            background: #fff; border: 1px solid var(--line) !important; border-radius: 16px !important;
            box-shadow: 0 2px 10px rgba(15,23,42,0.04); padding: 0.9rem 1rem;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #fff; border: 1px solid var(--line) !important; border-radius: 16px;
            box-shadow: 0 2px 10px rgba(15,23,42,0.04);
        }

        /* ---------- Widgets ---------- */
        [data-testid="stFileUploaderDropzone"] {
            border: 1.5px dashed #C4B5FD; background: #FAF9FF; border-radius: 14px; padding: 1.2rem;
        }
        [data-testid="stFileUploaderDropzone"]:hover { border-color: var(--violet); background: #F5F3FF; }
        .stTextArea textarea {
            border-radius: 12px; border: 1px solid var(--line); background: #FBFBFE; font-size: 0.92rem;
        }
        .stTextArea textarea:focus { border-color: var(--violet); box-shadow: 0 0 0 3px rgba(124,58,237,0.14); }

        .stButton > button, .stDownloadButton > button {
            border-radius: 11px; font-weight: 600; padding: 0.55rem 1.2rem; border: 1px solid var(--line);
            transition: transform 0.12s ease, box-shadow 0.12s ease;
        }
        .stButton > button:hover, .stDownloadButton > button:hover { transform: translateY(-1px); }
        [data-testid="stBaseButton-primary"], [data-testid="stBaseButton-secondary"][kind="primary"] {
            background: linear-gradient(120deg, var(--navy) 0%, var(--violet) 100%); color: #fff; border: none;
            box-shadow: 0 8px 18px rgba(124, 58, 237, 0.25);
        }
        [data-testid="stBaseButton-primary"]:hover { color: #fff; box-shadow: 0 10px 22px rgba(124,58,237,0.34); }

        .stTabs [data-baseweb="tab-list"], .stTabs [role="tablist"] {
            gap: 0.25rem; background: #ECEEF6; padding: 0.3rem; border-radius: 13px; margin-bottom: 0.6rem;
            border-bottom: none !important;
        }
        .stTabs [data-baseweb="tab"], .stTabs [data-testid="stTab"] {
            border-radius: 10px; padding: 0.5rem 1rem; height: auto; font-weight: 600;
        }
        .stTabs [aria-selected="true"] { background: #fff; color: var(--navy); box-shadow: 0 2px 8px rgba(15,23,42,0.08); }
        .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"],
        .stTabs .react-aria-SelectionIndicator { display: none !important; }

        [data-testid="stAlert"] { border-radius: 12px; }
        [data-testid="stExpander"] details { border-radius: 14px; border: 1px solid var(--line); background: #fff; }

        /* ---------- KPI / score components ---------- */
        .metric-card {
            background: #fff; border: 1px solid var(--line); border-radius: 16px; padding: 1rem 1.15rem;
            box-shadow: 0 2px 10px rgba(15,23,42,0.04); height: 100%;
        }
        .metric-title { font-size: 0.74rem; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
        .metric-value { font-size: 1.95rem; font-weight: 800; color: var(--navy); margin: 0.2rem 0 0.05rem; line-height: 1.1; }
        .metric-card.purple .metric-value { color: var(--violet); }
        .metric-card.green .metric-value { color: var(--green); }
        .metric-card.teal .metric-value { color: #0D9488; }
        .metric-card.red .metric-value { color: var(--red); }
        .metric-sub { font-size: 0.8rem; color: var(--muted); }
        .rm-bar { height: 7px; background: #E8EAF3; border-radius: 99px; margin-top: 0.7rem; overflow: hidden; }
        .rm-bar > div { height: 100%; border-radius: 99px; background: linear-gradient(90deg, var(--navy), var(--violet)); }
        .rm-bar.green > div { background: var(--green); }
        .rm-bar.teal > div { background: #0D9488; }
        .rm-bar.red > div { background: var(--red); }
        .rm-bar.violet > div { background: var(--violet); }

        .rm-score-card {
            background: #fff; border: 1px solid var(--line); border-radius: 18px; padding: 1.4rem 1rem 1.2rem;
            box-shadow: 0 4px 16px rgba(15,23,42,0.05); text-align: center; height: 100%;
        }
        .rm-ring {
            --p: 0; width: 172px; height: 172px; border-radius: 50%; margin: 0 auto;
            background: conic-gradient(from 0deg, var(--navy) 0%, var(--violet) calc(var(--p) * 1%), #E8EAF3 0);
            display: grid; place-items: center;
        }
        .rm-ring-inner {
            width: 138px; height: 138px; border-radius: 50%; background: #fff;
            display: flex; flex-direction: column; align-items: center; justify-content: center;
            box-shadow: inset 0 2px 8px rgba(15,23,42,0.06);
        }
        .rm-ring-value { font-size: 2.15rem; font-weight: 800; color: var(--navy); line-height: 1; }
        .rm-ring-label { font-size: 0.72rem; color: var(--muted); font-weight: 600; margin-top: 4px; text-transform: uppercase; letter-spacing: 0.05em; }
        .rm-band {
            display: inline-block; margin-top: 0.9rem; padding: 0.3rem 0.85rem; border-radius: 999px;
            font-size: 0.8rem; font-weight: 700;
        }
        .rm-band.strong { background: #DCFCE7; color: #166534; }
        .rm-band.moderate { background: #EDE9FE; color: #5B21B6; }
        .rm-band.low { background: #FEF3C7; color: #92400E; }

        .rm-summary { margin: 0; padding-left: 1.1rem; color: #334155; font-size: 0.92rem; line-height: 1.65; }
        .rm-summary li { margin-bottom: 0.2rem; }

        /* ---------- Skill pills ---------- */
        .pill-container { display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0.35rem 0 0.2rem; }
        .skill-pill { display: inline-block; padding: 0.26rem 0.7rem; border-radius: 999px; font-size: 0.8rem; font-weight: 500; }
        .pill-matched { background: #DCFCE7; color: #166534; border: 1px solid #BBF7D0; }
        .pill-missing { background: #FEE2E2; color: #991B1B; border: 1px solid #FECACA; }
        .pill-additional { background: #EDE9FE; color: #5B21B6; border: 1px solid #DDD6FE; }
        .pill-neutral { background: #EEF2FF; color: #1E3A8A; border: 1px solid #C7D2FE; }

        .rm-skill-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; align-items: stretch; }
        .rm-skill-col { background: #fff; border: 1px solid var(--line); border-radius: 16px; padding: 1rem 1.1rem; height: 100%; box-shadow: 0 2px 10px rgba(15,23,42,0.04); }
        .rm-skill-col h4 { display: flex; justify-content: space-between; align-items: center; margin: 0 0 0.4rem; font-size: 0.95rem; }
        .rm-count { font-size: 0.78rem; font-weight: 700; padding: 0.1rem 0.55rem; border-radius: 999px; }
        .rm-count.g { background: #DCFCE7; color: #166534; }
        .rm-count.r { background: #FEE2E2; color: #991B1B; }
        .rm-count.v { background: #EDE9FE; color: #5B21B6; }
        .rm-empty { color: #94A3B8; font-size: 0.85rem; }

        /* ---------- XAI / recommendations ---------- */
        .rm-factor {
            background: #fff; border: 1px solid var(--line); border-left: 4px solid var(--green);
            border-radius: 12px; padding: 0.7rem 0.9rem; margin-bottom: 0.55rem;
            font-size: 0.88rem; color: #334155; line-height: 1.5;
        }
        .rm-factor.neg { border-left-color: #F59E0B; }
        .rm-evid-skill { margin: 0.2rem 0 0.9rem; }
        .rm-quote {
            margin: 0.3rem 0 0 0.2rem; padding: 0.4rem 0.8rem; border-left: 3px solid #C4B5FD;
            background: #FAF9FF; border-radius: 0 8px 8px 0; font-size: 0.84rem; color: #475569;
        }
        .rm-why { display: flex; gap: 0.7rem; align-items: baseline; padding: 0.5rem 0; border-bottom: 1px dashed var(--line); font-size: 0.86rem; color: #475569; }
        .rm-why:last-child { border-bottom: none; }
        .rm-why .skill-pill { flex: 0 0 auto; }

        .rm-rec-card { background: #fff; border: 1px solid var(--line); border-radius: 16px; padding: 1rem 1.2rem; box-shadow: 0 2px 10px rgba(15,23,42,0.04); margin-bottom: 0.9rem; }
        .rm-rec-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-bottom: 0.9rem; }
        .rm-rec-grid .rm-rec-card { margin-bottom: 0; }
        .rm-rec-card h4 { display: flex; align-items: center; gap: 0.5rem; margin: 0 0 0.6rem; font-size: 0.98rem; }
        .rm-rec-card h4 svg { color: var(--violet); }
        .rm-list { margin: 0; padding-left: 1.1rem; color: #334155; font-size: 0.9rem; line-height: 1.6; }
        .rm-list li { margin-bottom: 0.3rem; }
        .rm-ba { display: grid; grid-template-columns: 1fr 1fr; gap: 0.7rem; margin-bottom: 0.7rem; }
        .rm-ba > div { border-radius: 12px; padding: 0.7rem 0.9rem; font-size: 0.87rem; line-height: 1.5; color: #334155; }
        .rm-ba .before { background: #F8FAFC; border: 1px solid var(--line); }
        .rm-ba .after { background: #F5F3FF; border: 1px solid #DDD6FE; }
        .rm-ba small { display: block; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; font-size: 0.68rem; margin-bottom: 0.25rem; color: var(--muted); }
        .rm-ba .after small { color: var(--violet); }

        /* ---------- Report page ---------- */
        .rm-checklist { list-style: none; padding: 0; margin: 0.6rem 0 1rem; }
        .rm-checklist li { display: flex; align-items: center; gap: 0.5rem; font-size: 0.88rem; color: #334155; padding: 0.28rem 0; }
        .rm-checklist svg { color: var(--green); flex: 0 0 auto; }
        .rm-checklist li.off { color: #94A3B8; }
        .rm-checklist li.off svg { color: #CBD5E1; }
        .rm-empty-state { text-align: center; padding: 2.2rem 1rem; }
        .rm-empty-state .rm-feature-icon { margin: 0 auto 0.8rem; }

        .rm-page-head { margin-bottom: 0.9rem; }
        .rm-page-head h2 { margin: 0; font-size: 1.55rem; font-weight: 800; }
        .rm-page-head p { margin: 0.2rem 0 0; color: var(--muted); font-size: 0.92rem; }

        @media (max-width: 900px) {
            .rm-steps { grid-template-columns: 1fr; }
            .rm-features { grid-template-columns: 1fr 1fr; }
            .rm-skill-grid { grid-template-columns: 1fr; }
            .rm-ba { grid-template-columns: 1fr; }
            .rm-rec-grid { grid-template-columns: 1fr; }
            .rm-hero { padding: 1.6rem 1.3rem; }
            .rm-hero h1 { font-size: 1.55rem; }
            .block-container { padding: 1rem 1rem 2rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# State, navigation and small HTML helpers
# ---------------------------------------------------------------------------

def _init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    defaults: Dict[str, Any] = {
        "resume_data": None,
        "resume_sig": None,
        "resume_error": None,
        "jd_text": "",
        "jd_data": None,
        "match_results": None,
        "xai_data": None,
        "xai_gemini_summary": None,
        "recommendations_data": None,
        "keyword_weight": DEFAULT_KEYWORD_WEIGHT,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _navigate(page: str) -> None:
    """Switch the active page from a button. Applied at the top of the next run."""
    st.session_state["_goto"] = page
    st.rerun()


def _resume_ok() -> bool:
    return bool(st.session_state.resume_data and st.session_state.resume_data.get("success"))


def _jd_ok() -> bool:
    return bool(st.session_state.jd_data and st.session_state.jd_data.get("success"))


def _match_ok() -> bool:
    return bool(st.session_state.match_results and st.session_state.match_results.get("success"))


def _pills_html(items: List[str], pill_class: str, empty_text: str = "None", limit: Optional[int] = None) -> str:
    """Return HTML-escaped skill badges, optionally truncated with a '+N more' badge."""
    if not items:
        return f'<span class="rm-empty">{html.escape(empty_text)}</span>'
    shown = items if limit is None else items[:limit]
    badges = "".join(
        f'<span class="skill-pill {pill_class}">{html.escape(str(item))}</span>' for item in shown
    )
    if limit is not None and len(items) > limit:
        badges += f'<span class="skill-pill pill-neutral">+{len(items) - limit} more</span>'
    return f'<div class="pill-container">{badges}</div>'


def _render_skill_pills(items: List[str], pill_class: str, empty_text: str = "None") -> None:
    """Render a clean flexbox list of HTML-escaped skill badges."""
    st.markdown(_pills_html(items, pill_class, empty_text), unsafe_allow_html=True)


def _list_html(items: List[str], empty_text: str = "Nothing detected.") -> str:
    if not items:
        return f'<span class="rm-empty">{html.escape(empty_text)}</span>'
    return '<ul class="rm-list">' + "".join(f"<li>{html.escape(str(i))}</li>" for i in items) + "</ul>"


def _bar_html(pct: float, tone: str = "") -> str:
    pct = max(0.0, min(100.0, float(pct)))
    return f'<div class="rm-bar {tone}"><div style="width:{pct:.1f}%"></div></div>'


def _render_metric_card(
    title: str,
    value: str,
    subtitle: str,
    variant: str = "",
    pct: Optional[float] = None,
) -> None:
    """Render a styled KPI metric card with an optional progress bar."""
    cls = f"metric-card {variant}".strip()
    bar = _bar_html(pct, variant if variant in ("green", "red", "teal") else ("violet" if variant == "purple" else "")) if pct is not None else ""
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="metric-title">{html.escape(title)}</div>
            <div class="metric-value">{html.escape(value)}</div>
            <div class="metric-sub">{html.escape(subtitle)}</div>
            {bar}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="rm-page-head"><h2>{html.escape(title)}</h2><p>{html.escape(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def _card_head(icon: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="rm-card-head">
            <div class="rm-feature-icon">{_icon(icon)}</div>
            <div><h3>{html.escape(title)}</h3><p>{html.escape(subtitle)}</p></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _empty_state(title: str, message: str, button_label: str, target_page: str, key: str) -> None:
    """Friendly placeholder shown when a page needs data that has not been provided yet."""
    st.markdown(
        f"""
        <div class="saas-card rm-empty-state">
            <div class="rm-feature-icon">{_icon("upload", 22)}</div>
            <h3 style="margin:0 0 0.3rem;">{html.escape(title)}</h3>
            <p style="color:#64748B;margin:0 auto;max-width:460px;font-size:0.92rem;">{html.escape(message)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _, mid, _ = st.columns([1, 1, 1])
    with mid:
        if st.button(button_label, type="primary", width="stretch", key=key):
            _navigate(target_page)


# ---------------------------------------------------------------------------
# Matching pipeline helpers (logic unchanged)
# ---------------------------------------------------------------------------

def _recompute_matching() -> None:
    """Run matching engine and XAI whenever resume and JD are both valid."""
    resume_data = st.session_state.resume_data
    jd_data = st.session_state.jd_data
    if not (resume_data and resume_data.get("success") and jd_data and jd_data.get("success")):
        st.session_state.match_results = None
        st.session_state.xai_data = None
        return

    kw_weight = round(float(st.session_state.keyword_weight), 2)
    sem_weight = round(1.0 - kw_weight, 2)

    with st.spinner("Calculating keyword match, semantic similarity, and XAI breakdown..."):
        match_res = run_matching(
            resume_data,
            jd_data,
            keyword_weight=kw_weight,
            semantic_weight=sem_weight,
        )
    st.session_state.match_results = match_res
    if match_res.get("success"):
        st.session_state.xai_data = generate_xai_explanation(resume_data, jd_data, match_res)
    else:
        st.session_state.xai_data = None

    # Clear cached Gemini outputs when underlying match data changes
    st.session_state.xai_gemini_summary = None
    st.session_state.recommendations_data = None


def _ensure_ready_for_matching(page_key: str) -> bool:
    """Check whether both resume and JD are available; compute match if needed."""
    if not _resume_ok() or not _jd_ok():
        missing = []
        if not _resume_ok():
            missing.append("a resume")
        if not _jd_ok():
            missing.append("a job description")
        _empty_state(
            "Nothing to analyze yet",
            f"Add {' and '.join(missing)} on the Home page, then run the analysis to see your results here.",
            "Go to Home",
            "Home",
            key=f"empty_{page_key}",
        )
        return False

    if st.session_state.match_results is None:
        _recompute_matching()

    match_res = st.session_state.match_results
    if not match_res or not match_res.get("success"):
        st.error((match_res or {}).get("error", "Unable to compute matching results."))
        return False
    return True


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def _style_fig(fig: go.Figure, height: int = 330, bottom: int = 48, legend_y: float = -0.15) -> go.Figure:
    """Apply the shared chart look (font, transparent background, compact margins)."""
    fig.update_layout(
        font=dict(family="Inter, -apple-system, Segoe UI, sans-serif", color=SLATE, size=12.5),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=12, r=12, t=48, b=bottom),
        title=dict(font=dict(size=15, color="#0B1544"), x=0.02),
        legend=dict(orientation="h", yanchor="top", y=legend_y, x=0.5, xanchor="center"),
    )
    return fig


def _create_skill_donut_chart(skill_gap: Dict[str, Any]) -> go.Figure:
    """Create a Plotly donut chart for Matched, Missing, and Additional skills."""
    labels = ["Matched Skills", "Missing Skills", "Additional Skills"]
    values = [
        len(skill_gap.get("matched_skills", [])),
        len(skill_gap.get("missing_skills", [])),
        len(skill_gap.get("additional_skills", [])),
    ]
    colors = [GREEN, RED, VIOLET]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.62,
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
                textinfo="value",
                sort=False,
            )
        ]
    )
    fig.update_layout(title="Skill Distribution")
    return _style_fig(fig)


def _create_score_comparison_chart(scores: Dict[str, Any]) -> go.Figure:
    """Create a Plotly bar chart comparing Keyword, Semantic, and Final Match scores."""
    categories = ["Keyword Matching", "Semantic Similarity", "Final Match Score"]
    values = [
        scores.get("keyword_score", 0.0),
        scores.get("semantic_similarity_score", 0.0),
        scores.get("final_match_score", 0.0),
    ]
    colors = [NAVY, VIOLET, "#0D9488"]

    fig = go.Figure(
        go.Bar(
            x=categories,
            y=values,
            marker_color=colors,
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Score Comparison (0 - 100)",
        yaxis=dict(range=[0, 115], gridcolor="#EEF0F6", title=None),
        xaxis=dict(title=None),
        showlegend=False,
    )
    return _style_fig(fig)


def _card(key: str, height: Optional[int] = None):
    """Bordered container styled as a card (keyed so CSS can target it reliably)."""
    if height is None:
        return st.container(border=True, key=f"rmcard_{key}")
    return st.container(border=True, key=f"rmcard_{key}", height=height)


def _chart_card(fig: go.Figure, key: str) -> None:
    with _card(f"chart_{key}"):
        st.plotly_chart(fig, width="stretch", key=key)


# ---------------------------------------------------------------------------
# Derived presentation helpers (no new scoring — everything comes from real results)
# ---------------------------------------------------------------------------

def _score_band(score: float) -> Tuple[str, str]:
    """Presentation label only; mirrors the 75 / 50 thresholds already used by the XAI module."""
    if score >= 75:
        return "strong", "Strong match"
    if score >= 50:
        return "moderate", "Moderate match"
    return "low", "Room to improve"


def _build_summary(match_res: Dict[str, Any], xai: Dict[str, Any]) -> List[str]:
    """Compose a short plain-language summary strictly from calculated results."""
    scores = match_res["scores"]
    keywords = match_res["keywords"]
    final = scores["final_match_score"]
    _, band_label = _score_band(final)
    lines = [
        f"Your resume scored {final:.1f}/100 for this role ({band_label.lower()}).",
        f"It covers {len(keywords['matched_keywords'])} of {keywords['total_target_keywords']} target job keywords "
        f"({scores['keyword_score']:.1f}% keyword score).",
    ]
    missing_required = xai.get("missing_required_skills", [])
    if missing_required:
        shown = ", ".join(missing_required[:6])
        extra = f" (+{len(missing_required) - 6} more)" if len(missing_required) > 6 else ""
        lines.append(f"Required skills not found in your resume: {shown}{extra}.")
    else:
        lines.append("No required skills from the job description are missing from your resume.")
    lines.append(
        f"Overall semantic similarity is {scores['semantic_similarity_score']:.1f}% "
        f"({xai['semantic_interpretation']['level'].lower()})."
    )
    relevance = {k: v for k, v in xai.get("section_relevance", {}).items() if v is not None}
    if relevance:
        best = max(relevance, key=relevance.get)
        lines.append(f"Your {SECTION_LABELS.get(best, best)} section aligns most closely with the role ({relevance[best]:.1f}%).")
    return lines


def _parse_before_after(item: str) -> Optional[Tuple[str, str]]:
    """Split an 'Original: ... | Improved: ...' recommendation into its two halves, if it has that shape."""
    match = re.match(
        r"^\s*Original\s*:\s*(.+?)\s*[|\-–—>\s]*\bImproved\s*:\s*(.+?)\s*$",
        item or "",
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return None
    before = match.group(1).strip().strip("\"'“”").rstrip("|").strip()
    after = match.group(2).strip().strip("\"'“”")
    return (before, after) if before and after else None


# ---------------------------------------------------------------------------
# Reusable detail views
# ---------------------------------------------------------------------------

def _render_resume_details(resume_data: Dict[str, Any]) -> None:
    """Full parsed-resume view (contact, education, skills, experience, projects, certifications)."""
    sections = resume_data["sections"]
    c1, c2 = st.columns(2, gap="large")
    with c1:
        contact = sections.get("contact_info", {})
        contact_lines = [
            f"{k.replace('_', ' ').title()}: {', '.join(v) if isinstance(v, list) else v}"
            for k, v in contact.items()
        ]
        st.markdown("**Contact Information**")
        st.markdown(_list_html(contact_lines, "No contact details detected."), unsafe_allow_html=True)
        st.markdown("**Education**")
        st.markdown(_list_html(sections.get("education", []), "No Education section detected."), unsafe_allow_html=True)
        st.markdown("**Certifications**")
        st.markdown(_list_html(sections.get("certifications", []), "No Certifications section detected."), unsafe_allow_html=True)
    with c2:
        st.markdown(f"**Technical Skills ({len(sections.get('technical_skills', []))})**")
        _render_skill_pills(sections.get("technical_skills", []), "pill-neutral", "No technical skills detected.")
        st.markdown("**Work Experience**")
        st.markdown(_list_html(sections.get("work_experience", []), "No Work Experience section detected."), unsafe_allow_html=True)
        st.markdown("**Projects**")
        st.markdown(_list_html(sections.get("projects", []), "No Projects section detected."), unsafe_allow_html=True)


def _render_jd_details(jd_data: Dict[str, Any]) -> None:
    """Full job-description analysis view."""
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("**Required Skills**")
        _render_skill_pills(jd_data.get("required_skills", []), "pill-neutral", "No explicit required skills detected.")
        st.markdown("**Educational Qualifications**")
        st.markdown(_list_html(jd_data.get("educational_qualifications", []), "No explicit educational requirements detected."), unsafe_allow_html=True)
    with c2:
        st.markdown("**Preferred Skills**")
        _render_skill_pills(jd_data.get("preferred_skills", []), "pill-additional", "No separate preferred skills detected.")
        st.markdown("**Experience Requirements**")
        st.markdown(_list_html(jd_data.get("experience_requirements", []), "No explicit experience requirements detected."), unsafe_allow_html=True)
    st.markdown("**Job Responsibilities**")
    st.markdown(_list_html(jd_data.get("job_responsibilities", [])[:12], "No explicit responsibilities detected."), unsafe_allow_html=True)
    st.markdown("**Important Keywords**")
    _render_skill_pills(jd_data.get("important_keywords", []), "pill-neutral", "No keywords extracted.")


# ---------------------------------------------------------------------------
# PAGE 1 — Home
# ---------------------------------------------------------------------------

def _render_hero() -> None:
    st.markdown(
        f"""
        <div class="rm-hero">
            <span class="rm-hero-badge">{_icon("sparkles", 14)} Resume Matcher AI</span>
            <h1>Find How Well Your Resume Matches Your Dream Job.</h1>
            <p>Compare your resume with any job description using NLP and semantic embeddings. See exactly why you
            scored the way you did, which skills you are missing, and how to close the gap with honest,
            AI-powered suggestions.</p>
            <div class="rm-hero-actions">
                <a class="rm-cta" href="#get-started">Get Started &rarr;</a>
                <span class="rm-hero-note">PDF or DOCX &nbsp;·&nbsp; Transparent scoring &nbsp;·&nbsp; Downloadable report</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_features() -> None:
    features = [
        ("target", "Smart Matching", "Keyword coverage plus Sentence-Transformer semantic similarity."),
        ("layers", "Skill Gap Analysis", "See matched, missing and additional skills at a glance."),
        ("shield", "Explainable AI", "Every point of your score is traced to real resume evidence."),
        ("bulb", "AI Recommendations", "Gemini-powered, non-fabricated advice and a PDF report."),
    ]
    cards = "".join(
        f'<div class="rm-feature"><div class="rm-feature-icon">{_icon(icon)}</div>'
        f"<h4>{html.escape(title)}</h4><p>{html.escape(text)}</p></div>"
        for icon, title, text in features
    )
    st.markdown(f'<div class="rm-features">{cards}</div>', unsafe_allow_html=True)


def _render_steps() -> None:
    st.markdown(
        """
        <div class="rm-section-title">How it works</div>
        <div class="rm-steps" style="margin-top:0.6rem;">
            <div class="rm-step"><div class="rm-step-num">1</div>
                <div><h4>Upload Resume</h4><p>Drop in a PDF or DOCX and review what was extracted.</p></div></div>
            <div class="rm-step"><div class="rm-step-num">2</div>
                <div><h4>Add Job Description</h4><p>Paste the full posting you want to target.</p></div></div>
            <div class="rm-step"><div class="rm-step-num">3</div>
                <div><h4>Analyze and Improve</h4><p>Get your score, explanations and tailored suggestions.</p></div></div>
        </div>
        <div id="get-started"></div>
        """,
        unsafe_allow_html=True,
    )


def _handle_resume_upload(uploaded_file: Any) -> None:
    """Parse a newly uploaded resume exactly once (keyed by file name + size)."""
    sig = (uploaded_file.name, uploaded_file.size)
    if st.session_state.resume_sig == sig:
        return
    with st.spinner("Extracting text and identifying resume sections..."):
        parsed = parse_resume(uploaded_file)
    st.session_state.resume_sig = sig
    if parsed.get("success"):
        st.session_state.resume_data = parsed
        st.session_state.resume_error = None
        if _jd_ok():
            _recompute_matching()
        else:
            st.session_state.match_results = None
            st.session_state.xai_data = None
            st.session_state.recommendations_data = None
            st.session_state.xai_gemini_summary = None
    else:
        st.session_state.resume_data = None
        st.session_state.match_results = None
        st.session_state.xai_data = None
        st.session_state.resume_error = parsed.get("error", "Failed to parse resume.")


def _render_resume_card() -> None:
    with st.container(key="resume_card"):
        _card_head("file", "Your Resume", "Upload a text-based PDF or a Word document.")
        uploaded_file = st.file_uploader(
            "Upload resume",
            type=["pdf", "docx"],
            label_visibility="collapsed",
            key="resume_uploader",
            help="Text-based PDFs and Word (.docx) documents are supported.",
        )
        if uploaded_file is not None:
            _handle_resume_upload(uploaded_file)

        if st.session_state.resume_error:
            st.error(st.session_state.resume_error)

        if _resume_ok():
            data = st.session_state.resume_data
            sections = data["sections"]
            st.markdown(
                f"""
                <div style="display:flex;align-items:center;gap:0.5rem;margin:0.9rem 0 0.6rem;">
                    <span class="skill-pill pill-matched">&#10003; Extraction complete</span>
                    <span style="font-size:0.84rem;color:#475569;">{html.escape(data['filename'])}
                    &middot; {html.escape(str(data['file_type']))} &middot; {data['word_count']} words</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            stats = [
                ("Skills", len(sections.get("technical_skills", []))),
                ("Education", len(sections.get("education", []))),
                ("Experience", len(sections.get("work_experience", []))),
                ("Projects", len(sections.get("projects", []))),
                ("Certs", len(sections.get("certifications", []))),
            ]
            cols = st.columns(5, gap="small")
            for col, (label, value) in zip(cols, stats):
                with col:
                    st.markdown(
                        f'<div class="metric-card" style="padding:0.6rem 0.4rem;text-align:center;">'
                        f'<div class="metric-value" style="font-size:1.35rem;">{value}</div>'
                        f'<div class="metric-sub">{label}</div></div>',
                        unsafe_allow_html=True,
                    )
            contact = sections.get("contact_info", {})
            contact_pills = [
                f"{k.replace('_', ' ').title()}: {', '.join(v) if isinstance(v, list) else v}"
                for k, v in contact.items()
            ]
            if contact_pills:
                st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
                st.markdown(_pills_html(contact_pills, "pill-neutral", limit=4), unsafe_allow_html=True)
            st.markdown("<div style='font-size:0.8rem;font-weight:600;color:#64748B;margin-top:0.4rem;'>DETECTED SKILLS</div>", unsafe_allow_html=True)
            st.markdown(
                _pills_html(sections.get("technical_skills", []), "pill-neutral", "No technical skills detected.", limit=14),
                unsafe_allow_html=True,
            )
            with st.expander("View raw extracted text"):
                st.text(data.get("raw_text", ""))
        elif uploaded_file is None and not st.session_state.resume_error:
            st.caption("No resume uploaded yet. Your extracted information will appear here.")


def _render_jd_card() -> None:
    with st.container(key="jd_card"):
        _card_head("briefcase", "Job Description", "Paste the full posting: skills, qualifications and responsibilities.")
        jd_input = st.text_area(
            "Job description",
            value=st.session_state.jd_text,
            height=300,
            label_visibility="collapsed",
            placeholder="Paste the full job posting here, including required skills, preferred skills, qualifications and responsibilities...",
        )

        if st.button("Analyze Resume Match", type="primary", width="stretch", key="analyze_btn"):
            st.session_state.jd_text = jd_input
            analyzed = analyze_job_description(jd_input)
            if analyzed.get("success"):
                st.session_state.jd_data = analyzed
                if _resume_ok():
                    _recompute_matching()
                    if _match_ok():
                        _navigate("Analysis Results")
                    else:
                        st.error(st.session_state.match_results.get("error", "Unable to compute matching results."))
                else:
                    st.warning("Job description analyzed. Upload your resume on the left to run the match.")
            else:
                st.session_state.jd_data = None
                st.session_state.match_results = None
                st.session_state.xai_data = None
                st.error(analyzed.get("error", "Unable to analyze job description."))

        if _jd_ok():
            jd = st.session_state.jd_data
            st.markdown(
                f"""
                <div style="display:flex;align-items:center;gap:0.5rem;margin:0.9rem 0 0.4rem;">
                    <span class="skill-pill pill-matched">&#10003; Job description analyzed</span>
                    <span style="font-size:0.84rem;color:#475569;">{jd['word_count']} words
                    &middot; {len(jd.get('required_skills', []))} required
                    &middot; {len(jd.get('preferred_skills', []))} preferred skills</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("<div style='font-size:0.8rem;font-weight:600;color:#64748B;'>REQUIRED SKILLS</div>", unsafe_allow_html=True)
            st.markdown(
                _pills_html(jd.get("required_skills", []), "pill-neutral", "No explicit required skills detected.", limit=12),
                unsafe_allow_html=True,
            )


def render_home() -> None:
    """Page 1: hero, workflow, resume upload card and job description card."""
    _render_hero()
    st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)
    _render_features()
    _render_steps()

    st.markdown(
        '<div class="rm-section-title">Start your analysis</div>'
        '<div class="rm-section-sub">Add your resume and the job you are targeting. Both live on this page.</div>',
        unsafe_allow_html=True,
    )
    left, right = st.columns(2, gap="large")
    with left:
        _render_resume_card()
    with right:
        _render_jd_card()

    if _match_ok():
        score = st.session_state.match_results["scores"]["final_match_score"]
        b1, b2 = st.columns([3, 1], gap="medium")
        with b1:
            st.markdown(
                f'<div class="saas-card" style="padding:0.8rem 1.1rem;display:flex;align-items:center;gap:0.7rem;">'
                f'<span style="color:#16A34A;">{_icon("check", 22)}</span>'
                f'<span style="font-size:0.92rem;color:#334155;">Analysis ready &mdash; your Job Match Score is '
                f'<b>{score:.1f}%</b>.</span></div>',
                unsafe_allow_html=True,
            )
        with b2:
            if st.button("View Results", type="primary", width="stretch", key="home_view_results"):
                _navigate("Analysis Results")

    kw = round(float(st.session_state.keyword_weight), 2)
    st.caption(
        f"Scoring formula: Final Match Score = ({kw:.2f} × Keyword Score) + ({1 - kw:.2f} × Semantic Similarity Score). "
        "This is a project-defined, adjustable formula for transparent evaluation, not a universal industry-standard hiring metric."
    )


# ---------------------------------------------------------------------------
# PAGE 2 — Analysis Results (tabs)
# ---------------------------------------------------------------------------

def _tab_overview(match_res: Dict[str, Any], xai: Dict[str, Any]) -> None:
    scores = match_res["scores"]
    keywords = match_res["keywords"]
    band_cls, band_label = _score_band(scores["final_match_score"])

    ring_col, right_col = st.columns([1, 2], gap="medium")
    with ring_col:
        st.markdown(
            f"""
            <div class="rm-score-card">
                <div class="rm-ring" style="--p:{scores['final_match_score']:.1f}">
                    <div class="rm-ring-inner">
                        <span class="rm-ring-value">{scores['final_match_score']:.1f}%</span>
                        <span class="rm-ring-label">Job Match</span>
                    </div>
                </div>
                <span class="rm-band {band_cls}">{band_label}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right_col:
        _render_metric_card(
            "Keyword Matching",
            f"{scores['keyword_score']:.1f}%",
            f"{len(keywords['matched_keywords'])} of {keywords['total_target_keywords']} target keywords found",
            pct=scores["keyword_score"],
        )
        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
        _render_metric_card(
            "Semantic Similarity",
            f"{scores['semantic_similarity_score']:.1f}%",
            "Sentence Transformer cosine similarity",
            "purple",
            pct=scores["semantic_similarity_score"],
        )

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
    summary_items = "".join(f"<li>{html.escape(line)}</li>" for line in _build_summary(match_res, xai))
    st.markdown(
        f'<div class="saas-card" style="height:auto;"><div class="rm-card-title">Analysis summary</div>'
        f'<ul class="rm-summary">{summary_items}</ul></div>',
        unsafe_allow_html=True,
    )

    st.caption(match_res["formula_note"])

    with st.expander("Parsed resume details"):
        _render_resume_details(st.session_state.resume_data)
    with st.expander("Job description analysis"):
        _render_jd_details(st.session_state.jd_data)


def _skill_column_html(title: str, items: List[str], pill_cls: str, empty: str) -> str:
    return f'<div class="rm-skill-col"><h4>{html.escape(title)}</h4>{_pills_html(items, pill_cls, empty)}</div>'


def _tab_skill_gap(match_res: Dict[str, Any]) -> None:
    skill_gap = match_res["skill_gap"]
    keywords = match_res["keywords"]
    matched = len(skill_gap["matched_skills"])
    missing = len(skill_gap["missing_skills"])
    additional = len(skill_gap["additional_skills"])
    jd_total = matched + missing
    coverage = (matched / jd_total * 100.0) if jd_total else 0.0

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        _render_metric_card("Matched Skills", str(matched), f"{coverage:.0f}% of job skills covered", "green", pct=coverage)
    with c2:
        _render_metric_card("Missing Skills", str(missing), "Listed in the job, not in your resume", "red", pct=100 - coverage if jd_total else 0)
    with c3:
        _render_metric_card(
            "Additional Skills",
            str(additional),
            "Extra skills beyond the job listing",
            "purple",
            pct=(additional / (matched + additional) * 100.0) if (matched + additional) else 0,
        )

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
    st.markdown(
        '<div class="rm-skill-grid">'
        + _skill_column_html("Matched", skill_gap["matched_skills"], "pill-matched", "No matched skills.")
        + _skill_column_html("Missing", skill_gap["missing_skills"], "pill-missing", "No missing skills.")
        + _skill_column_html("Additional", skill_gap["additional_skills"], "pill-additional", "No additional skills.")
        + "</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
    ch1, ch2 = st.columns([1, 1], gap="medium")
    with ch1:
        _chart_card(_create_skill_donut_chart(skill_gap), "gap_donut")
    with ch2:
        with _card("keywords"):
            st.markdown('<div class="rm-card-title">Keyword coverage</div>', unsafe_allow_html=True)
            total_kw = keywords["total_target_keywords"]
            st.markdown(
                f'<div class="metric-sub">{len(keywords["matched_keywords"])} of {total_kw} target keywords found in your resume</div>'
                + _bar_html((len(keywords["matched_keywords"]) / total_kw * 100.0) if total_kw else 0)
                + "<div style='height:0.7rem'></div>",
                unsafe_allow_html=True,
            )
            st.markdown("**Matched keywords**")
            st.markdown(_pills_html(keywords["matched_keywords"], "pill-matched", "None", limit=18), unsafe_allow_html=True)
            st.markdown("**Missing keywords**")
            st.markdown(_pills_html(keywords["missing_keywords"], "pill-missing", "None", limit=18), unsafe_allow_html=True)
            with st.expander("See all keywords"):
                k1, k2 = st.columns(2)
                with k1:
                    _render_skill_pills(keywords["matched_keywords"], "pill-matched", "None")
                with k2:
                    _render_skill_pills(keywords["missing_keywords"], "pill-missing", "None")


def _factor_cards(items: List[str], negative: bool, empty: str) -> None:
    if not items:
        st.markdown(f'<span class="rm-empty">{html.escape(empty)}</span>', unsafe_allow_html=True)
        return
    cls = "rm-factor neg" if negative else "rm-factor"
    st.markdown("".join(f'<div class="{cls}">{html.escape(i)}</div>' for i in items), unsafe_allow_html=True)


def _tab_xai(match_res: Dict[str, Any], xai: Dict[str, Any]) -> None:
    st.markdown(
        f'<div class="rm-section-sub" style="margin-top:0.2rem;">This breakdown explains <b>why</b> your resume received a '
        f'<b>{xai["final_score"]:.2f}%</b> Job Match Score, using transparent calculations and verbatim resume evidence.</div>',
        unsafe_allow_html=True,
    )

    # 1. Contribution breakdown
    st.markdown('<div class="rm-card-title">Score contribution breakdown</div>', unsafe_allow_html=True)
    df_contrib = pd.DataFrame(xai["contribution_breakdown"])
    df_contrib.columns = ["Component", "Raw Score (%)", "Earned Points", "Missed Points", "Max Possible Points"]
    st.dataframe(df_contrib, width="stretch", hide_index=True)
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        _chart_card(_style_fig(create_contribution_breakdown_chart(xai), 330, 70, -0.3), "xai_contrib")
    with c2:
        _chart_card(_style_fig(create_section_relevance_chart(xai), 330, 48), "xai_section")

    # 2. Positive vs negative
    st.markdown('<div class="rm-section-title" style="margin-top:1.1rem;">What helped and what hurt</div>', unsafe_allow_html=True)
    pos, neg = st.columns(2, gap="medium")
    with pos:
        st.markdown("**Factors contributing positively**")
        _factor_cards(xai["positive_factors"], False, "No strong positive matching factors detected.")
    with neg:
        st.markdown("**Factors reducing the score**")
        _factor_cards(xai["negative_factors"], True, "No score-reducing factors detected.")

    # 3. Evidence
    st.markdown('<div class="rm-section-title" style="margin-top:1.1rem;">Supporting resume evidence</div>', unsafe_allow_html=True)
    evidence_map = xai.get("matched_skill_evidence", {})
    if evidence_map:
        blocks = []
        for skill, snippets in evidence_map.items():
            quotes = "".join(f'<div class="rm-quote">{html.escape(line)}</div>' for line in snippets)
            if not quotes:
                quotes = '<div class="rm-empty" style="margin-left:0.2rem;">Matched in your parsed skills list.</div>'
            blocks.append(f'<div class="rm-evid-skill"><span class="skill-pill pill-matched">{html.escape(skill)}</span>{quotes}</div>')
        with _card("evidence", height=340):
            st.markdown("".join(blocks), unsafe_allow_html=True)
    else:
        st.markdown('<span class="rm-empty">No matched skills to display evidence for.</span>', unsafe_allow_html=True)

    # 4. Missing skill explanations
    st.markdown('<div class="rm-section-title" style="margin-top:1.1rem;">Why skills count as missing</div>', unsafe_allow_html=True)
    missing_req = xai.get("missing_required_skills", [])
    missing_pref = xai.get("missing_preferred_skills", [])
    if missing_req or missing_pref:
        blocks = ""
        if missing_req:
            blocks += (
                '<div class="rm-why" style="display:block;"><b>Required skills</b> '
                "are explicitly demanded by the job description and were not found in your skills list "
                f"or anywhere in your resume text.{_pills_html(missing_req, 'pill-missing')}</div>"
            )
        if missing_pref:
            blocks += (
                '<div class="rm-why" style="display:block;"><b>Preferred skills</b> '
                "are bonus skills in the job description and were not found in your resume."
                f"{_pills_html(missing_pref, 'pill-missing')}</div>"
            )
        st.markdown(f'<div class="saas-card" style="height:auto;">{blocks}</div>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="rm-empty">No missing required or preferred skills.</span>', unsafe_allow_html=True)

    # 5. Semantic interpretation
    st.markdown('<div class="rm-section-title" style="margin-top:1.1rem;">Semantic similarity explained</div>', unsafe_allow_html=True)
    interp = xai["semantic_interpretation"]
    st.markdown(
        f'<div class="saas-card" style="height:auto;"><span class="skill-pill pill-additional" style="font-weight:700;">'
        f'{html.escape(interp["level"])}</span>{_list_html(interp["reasons"])}</div>',
        unsafe_allow_html=True,
    )

    # 6. Optional Gemini natural-language summary
    st.markdown('<div class="rm-section-title" style="margin-top:1.1rem;">Plain-English summary</div>', unsafe_allow_html=True)
    if st.button("Generate Plain-English XAI Summary", key="gen_xai_summary"):
        with st.spinner("Generating explanation from calculated XAI results..."):
            st.session_state.xai_gemini_summary = generate_gemini_xai_summary(match_res, xai)
    gem_xai = st.session_state.xai_gemini_summary
    if gem_xai:
        if gem_xai.get("success"):
            with _card("xai_summary"):
                st.markdown(gem_xai["summary"])
        else:
            st.warning(gem_xai.get("error", "Gemini explanation unavailable."))


def _rec_card(icon: str, title: str, body_html: str) -> None:
    st.markdown(
        f'<div class="rm-rec-card"><h4>{_icon(icon, 18)}{html.escape(title)}</h4>{body_html}</div>',
        unsafe_allow_html=True,
    )


def _rec_before_after_html(items: List[str]) -> str:
    """Side-by-side cards for 'Original / Improved' items; plain bullets for anything else."""
    pairs, plain = [], []
    for item in items:
        parsed = _parse_before_after(item)
        (pairs if parsed else plain).append(parsed or item)
    out = ""
    for before, after in pairs:
        out += (
            '<div class="rm-ba">'
            f'<div class="before"><small>Original</small>{html.escape(before)}</div>'
            f'<div class="after"><small>Improved</small>{html.escape(after)}</div>'
            "</div>"
        )
    if plain:
        out += _list_html(plain)
    return out or '<span class="rm-empty">No items returned for this category.</span>'


def _tab_recommendations() -> None:
    top, btn = st.columns([3, 1], gap="medium")
    with top:
        st.markdown(
            '<div class="rm-section-sub" style="margin-top:0.3rem;">Tailored, honest suggestions based strictly on your '
            "uploaded resume and the target job description. Nothing is invented.</div>",
            unsafe_allow_html=True,
        )
    with btn:
        if st.button("Generate Recommendations", type="primary", width="stretch", key="gen_recs"):
            with st.spinner("Consulting Gemini AI for personalized resume improvements..."):
                st.session_state.recommendations_data = generate_recommendations(
                    st.session_state.resume_data,
                    st.session_state.jd_data,
                    st.session_state.match_results,
                )

    rec = st.session_state.recommendations_data
    if rec is None:
        if get_gemini_api_key() is None:
            st.info(
                "Gemini API key is not configured yet. Add `GEMINI_API_KEY` to a local `.env` file "
                "to enable AI recommendations. All matching, XAI, and dashboard features work without it."
            )
        else:
            st.markdown(
                f'<div class="saas-card rm-empty-state"><div class="rm-feature-icon">{_icon("bulb", 22)}</div>'
                '<p style="color:#64748B;margin:0;">Click <b>Generate Recommendations</b> to get personalized suggestions.</p></div>',
                unsafe_allow_html=True,
            )
        return

    if not rec.get("success"):
        st.warning(rec.get("error", "Could not generate AI recommendations."))
        return

    keys = [
        "relevant_strengths",
        "skills_to_learn",
        "missing_keywords_to_add",
        "bullet_point_improvements",
        "project_description_improvements",
    ]
    if not any(rec.get(k) for k in keys):
        if rec.get("raw_text"):
            with _card("recs_raw"):
                st.markdown(rec["raw_text"])
        return

    def _rec_html(icon: str, title: str, body_html: str) -> str:
        return f'<div class="rm-rec-card"><h4>{_icon(icon, 18)}{html.escape(title)}</h4>{body_html}</div>'

    st.markdown(
        '<div class="rm-rec-grid">'
        + _rec_html("shield", "Relevant existing strengths", _list_html(rec.get("relevant_strengths", []), "No items returned."))
        + _rec_html("bulb", "Skills to improve or learn", _list_html(rec.get("skills_to_learn", []), "No items returned."))
        + "</div>",
        unsafe_allow_html=True,
    )
    _rec_card(
        "search",
        "Missing keywords to address",
        _pills_html(rec.get("missing_keywords_to_add", []), "pill-missing", "No items returned."),
    )
    _rec_card("file", "Resume bullet point improvements", _rec_before_after_html(rec.get("bullet_point_improvements", [])))
    _rec_card("layers", "Project description improvements", _rec_before_after_html(rec.get("project_description_improvements", [])))


def _tab_dashboard(match_res: Dict[str, Any], xai: Dict[str, Any]) -> None:
    scores = match_res["scores"]
    skill_gap = match_res["skill_gap"]
    matched = len(skill_gap["matched_skills"])
    missing = len(skill_gap["missing_skills"])

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        _render_metric_card("Final Match", f"{scores['final_match_score']:.1f}%", "Weighted combination", "teal", pct=scores["final_match_score"])
    with k2:
        _render_metric_card("Keyword", f"{scores['keyword_score']:.1f}%", f"+{scores['keyword_contribution']:.1f} points", pct=scores["keyword_score"])
    with k3:
        _render_metric_card("Semantic", f"{scores['semantic_similarity_score']:.1f}%", f"+{scores['semantic_contribution']:.1f} points", "purple", pct=scores["semantic_similarity_score"])
    with k4:
        _render_metric_card("Skills Matched", f"{matched}/{matched + missing}", f"{len(skill_gap['additional_skills'])} additional skills")

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        _chart_card(_create_skill_donut_chart(skill_gap), "dash_donut")
    with c2:
        _chart_card(_create_score_comparison_chart(scores), "dash_compare")
    _chart_card(_style_fig(create_contribution_breakdown_chart(xai), 300, 70, -0.3), "dash_contrib")

    summary_items = "".join(f"<li>{html.escape(line)}</li>" for line in _build_summary(match_res, xai))
    st.markdown(
        f'<div class="saas-card" style="height:auto;"><div class="rm-card-title">Analysis summary</div>'
        f'<ul class="rm-summary">{summary_items}</ul></div>',
        unsafe_allow_html=True,
    )
    st.caption(match_res["formula_note"])


def render_results() -> None:
    """Page 2: all analysis features grouped into tabs."""
    _page_header("Analysis Results", "Your match score, skill gaps, explanations, recommendations and dashboard in one place.")
    if not _ensure_ready_for_matching("results"):
        return

    match_res = st.session_state.match_results
    xai = st.session_state.xai_data

    tabs = st.tabs(
        [
            ":material/dashboard: Overview",
            ":material/psychology: Skill Gap",
            ":material/verified: Explainable AI",
            ":material/auto_awesome: AI Recommendations",
            ":material/monitoring: Dashboard",
        ]
    )
    with tabs[0]:
        _tab_overview(match_res, xai)
    with tabs[1]:
        _tab_skill_gap(match_res)
    with tabs[2]:
        _tab_xai(match_res, xai)
    with tabs[3]:
        _tab_recommendations()
    with tabs[4]:
        _tab_dashboard(match_res, xai)


# ---------------------------------------------------------------------------
# PAGE 3 — Download Report
# ---------------------------------------------------------------------------

def render_download_report() -> None:
    """Page 3: report preview and ReportLab PDF download."""
    _page_header("Download Report", "Review what your PDF contains, then download it.")
    if not _ensure_ready_for_matching("report"):
        return

    match_res = st.session_state.match_results
    xai = st.session_state.xai_data
    rec = st.session_state.recommendations_data
    scores = match_res["scores"]
    skill_gap = match_res["skill_gap"]
    rec_ready = bool(rec and rec.get("success"))

    try:
        pdf_bytes = generate_pdf_report(
            resume_data=st.session_state.resume_data,
            jd_data=st.session_state.jd_data,
            match_results=match_res,
            xai_data=xai,
            recommendations_data=rec,
        )
        pdf_error = None
    except Exception as exc:  # surface a clear message instead of crashing the page
        pdf_bytes, pdf_error = None, str(exc)

    main_col, side_col = st.columns([2, 1], gap="large")

    with main_col:
        band_cls, band_label = _score_band(scores["final_match_score"])
        st.markdown(
            f"""
            <div class="saas-card" style="height:auto;display:flex;align-items:center;gap:1.3rem;">
                <div class="rm-ring" style="--p:{scores['final_match_score']:.1f};width:104px;height:104px;flex:0 0 104px;">
                    <div class="rm-ring-inner" style="width:80px;height:80px;">
                        <span class="rm-ring-value" style="font-size:1.3rem;">{scores['final_match_score']:.0f}%</span>
                    </div>
                </div>
                <div>
                    <div class="rm-card-title">Report summary</div>
                    <div style="font-size:0.88rem;color:#475569;line-height:1.55;">
                        Resume: <b>{html.escape(st.session_state.resume_data['filename'])}</b><br>
                        Final Job Match Score <b>{scores['final_match_score']:.1f}%</b>
                        (keyword {scores['keyword_score']:.1f}% · semantic {scores['semantic_similarity_score']:.1f}%)
                        <span class="rm-band {band_cls}" style="margin:0 0 0 0.4rem;padding:0.12rem 0.6rem;">{band_label}</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:0.7rem'></div>", unsafe_allow_html=True)

        with _card("rep_skills"):
            st.markdown('<div class="rm-card-title">Skill analysis</div>', unsafe_allow_html=True)
            st.markdown(
                f'<span class="rm-count g">{len(skill_gap["matched_skills"])} matched</span> '
                f'<span class="rm-count r">{len(skill_gap["missing_skills"])} missing</span> '
                f'<span class="rm-count v">{len(skill_gap["additional_skills"])} additional</span>',
                unsafe_allow_html=True,
            )
            st.markdown(_pills_html(skill_gap["matched_skills"], "pill-matched", "No matched skills.", limit=10), unsafe_allow_html=True)
            st.markdown(_pills_html(skill_gap["missing_skills"], "pill-missing", "No missing skills.", limit=10), unsafe_allow_html=True)

        with _card("rep_xai"):
            st.markdown('<div class="rm-card-title">Explainable AI results</div>', unsafe_allow_html=True)
            _factor_cards(xai["positive_factors"][:3], False, "No strong positive factors.")
            _factor_cards(xai["negative_factors"][:3], True, "No score-reducing factors.")

        with _card("rep_recs"):
            st.markdown('<div class="rm-card-title">AI recommendations</div>', unsafe_allow_html=True)
            if rec_ready:
                preview = (rec.get("relevant_strengths") or [])[:2] + (rec.get("skills_to_learn") or [])[:2]
                st.markdown(_list_html(preview, "Recommendations were generated."), unsafe_allow_html=True)
            else:
                st.markdown(
                    '<span class="rm-empty">Not generated yet. Generate them on the Analysis Results page '
                    "(AI Recommendations tab) if you want them included in the PDF.</span>",
                    unsafe_allow_html=True,
                )

    with side_col:
        def _item(label: str, on: bool) -> str:
            return f'<li class="{"" if on else "off"}">{_icon("check", 18)}{html.escape(label)}</li>'

        st.markdown(
            f"""
            <div class="saas-card" style="height:auto;">
                <div class="rm-card-title">Included in your PDF</div>
                <ul class="rm-checklist">
                    {_item("Resume and job summary", True)}
                    {_item("Job Match Score breakdown", True)}
                    {_item("Skill gap analysis", True)}
                    {_item("Explainable AI results", True)}
                    {_item("AI recommendations", rec_ready)}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
        if pdf_bytes:
            st.download_button(
                label="Download PDF Report",
                data=pdf_bytes,
                file_name="resume_match_report.pdf",
                mime="application/pdf",
                type="primary",
                width="stretch",
                icon=":material/download:",
            )
            st.success("Your report is ready to download.")
        else:
            st.error(f"Could not generate the PDF report: {pdf_error}")
        if not rec_ready:
            st.info("Recommendations are optional. Generate them first to include them in the PDF.")


# ---------------------------------------------------------------------------
# Sidebar and main entrypoint
# ---------------------------------------------------------------------------

def _render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            f"""
            <div class="rm-brand">
                <div class="rm-brand-mark">{_icon("target", 22)}</div>
                <div>
                    <div class="rm-brand-name">Resume Matcher AI</div>
                    <div class="rm-brand-sub">Intelligent Resume Analysis</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        selected = st.radio(
            "Navigation",
            NAV_PAGES,
            format_func=lambda p: NAV_LABELS[p],
            key="nav_page",
            label_visibility="collapsed",
        )

        def _row(label: str, ok: bool, ok_text: str) -> str:
            cls, text = ("ok", ok_text) if ok else ("wait", "Pending")
            return f'<div class="rm-status-row"><span>{label}</span><span class="rm-dot {cls}">{text}</span></div>'

        st.markdown(
            '<div class="rm-status">'
            + _row("Resume", _resume_ok(), "Ready")
            + _row("Job description", _jd_ok(), "Ready")
            + _row("Analysis", _match_ok(), "Done")
            + "</div>",
            unsafe_allow_html=True,
        )

        with st.expander("Scoring weights"):
            new_kw_weight = st.slider(
                "Keyword Weight",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state.keyword_weight),
                step=0.05,
                help="Semantic weight automatically equals 1 - Keyword Weight.",
            )
            st.caption(f"Semantic Weight: {1.0 - new_kw_weight:.2f}")
            if abs(new_kw_weight - st.session_state.keyword_weight) > 1e-6:
                st.session_state.keyword_weight = new_kw_weight
                if st.session_state.match_results is not None:
                    _recompute_matching()
    return selected


def main() -> None:
    """Configure Streamlit page, sidebar navigation, and route to the selected page."""
    st.set_page_config(
        page_title="Resume Matcher AI",
        page_icon="📄",
        layout="wide",
    )
    _inject_custom_css()
    _init_session_state()

    # Apply a pending navigation request (set by buttons) before the nav widget is created.
    if "_goto" in st.session_state:
        st.session_state["nav_page"] = st.session_state.pop("_goto")

    selected_page = _render_sidebar()

    page_handlers = {
        "Home": render_home,
        "Analysis Results": render_results,
        "Download Report": render_download_report,
    }
    page_handlers[selected_page]()


if __name__ == "__main__":
    main()
