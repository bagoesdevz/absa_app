from __future__ import annotations

import html
from collections.abc import Iterable

import plotly.graph_objects as go
import streamlit as st


COLORS = {
    "background": "#10052F",
    "surface": "#2B2252",
    "surface_high": "#33285E",
    "surface_bright": "#3B2F68",
    "text": "#E3E0F8",
    "muted": "#A8A8B3",
    "primary": "#8A3FFC",
    "secondary": "#14D1FF",
    "positive": "#00E6B0",
    "negative": "#FF2D55",
    "neutral": "#A8A8B3",
    "warning": "#FFB238",
    "magenta": "#E92AF5",
}


def inject_theme() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');
        @import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:opsz,wght,FILL,GRAD@20..24,400,0,0');

        :root {
            --bg: #10052f;
            --surface: #2b2252;
            --surface-high: #33285e;
            --surface-bright: #3b2f68;
            --text: #e3e0f8;
            --muted: #a8a8b3;
            --primary: #8a3ffc;
            --secondary: #14d1ff;
            --positive: #00e6b0;
            --negative: #ff2d55;
            --warning: #ffb238;
        }

        html, body, .stApp, .stApp *, button, input, textarea, select {
            font-family: 'Poppins', sans-serif;
            letter-spacing: 0 !important;
        }

        .stApp {
            background: #10052f;
            color: var(--text);
        }

        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stHeader"] { height: 0; }
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        [data-testid="stStatusWidget"],
        [data-testid="stBaseButton-header"],
        [data-testid="stMainMenuButton"] {
            display: none !important;
        }
        .block-container {
            max-width: 1440px;
            padding: 1.25rem 2rem 2.5rem;
        }

        h1, h2, h3, h4, p { letter-spacing: 0 !important; }
        h1 { font-size: 2.15rem !important; font-weight: 700 !important; line-height: 1.2 !important; }
        h2 { font-size: 1.55rem !important; font-weight: 700 !important; line-height: 1.25 !important; }
        h3 { font-size: 1.18rem !important; font-weight: 650 !important; line-height: 1.3 !important; }

        [data-testid="stSidebar"] {
            background: #0c0327;
            border-right: 1px solid rgba(255,255,255,.07);
        }
        [data-testid="stSidebar"] > div:first-child { padding-top: 1.4rem; }
        [data-testid="stSidebar"] .stRadio > label { display: none; }
        [data-testid="stSidebar"] .stRadio div[role="radiogroup"] { gap: .35rem; }
        [data-testid="stSidebar"] .stRadio label {
            display: flex;
            align-items: center;
            gap: .7rem;
            padding: .72rem .9rem;
            border-radius: 8px;
            color: #bcb8cf;
            font-size: .84rem;
            font-weight: 600;
            transition: background .18s ease, color .18s ease;
        }
        [data-testid="stSidebar"] .stRadio label:hover {
            background: rgba(138,63,252,.12);
            color: #fff;
        }
        [data-testid="stSidebar"] .stRadio label:has(input:checked) {
            background: linear-gradient(135deg, #8a3ffc 0%, #168cff 100%);
            color: white;
            box-shadow: 0 0 18px rgba(138,63,252,.26);
        }
        [data-testid="stSidebar"] .stRadio label > div:first-child { display: none; }

        .brand-lockup { padding: .25rem .2rem 1.2rem; }
        .brand-name { font-size: 1.7rem; font-weight: 800; color: #f6f2ff; }
        .brand-name span { color: #4edcff; }
        .brand-subtitle {
            color: #77728c;
            font-size: .64rem;
            font-weight: 700;
            text-transform: uppercase;
            margin-top: .15rem;
        }
        .user-panel {
            background: #17172f;
            border: 1px solid rgba(255,255,255,.06);
            border-radius: 8px;
            padding: .8rem .9rem;
            margin: .1rem 0 1.1rem;
        }
        .user-panel strong { display: block; color: #f1edff; font-size: .82rem; }
        .user-panel span { color: #8e89a3; font-size: .62rem; font-weight: 700; text-transform: uppercase; }

        .page-header {
            display: flex;
            justify-content: space-between;
            align-items: end;
            gap: 1rem;
            padding-bottom: .75rem;
            margin-bottom: 1rem;
            border-bottom: 1px solid rgba(255,255,255,.08);
        }
        .page-eyebrow {
            color: #4edcff;
            font-size: .68rem;
            font-weight: 700;
            text-transform: uppercase;
        }
        .dashboard-heading {
            color: #f4f0ff;
            font-size: 2.1rem;
            font-weight: 750;
            line-height: 1.2;
            margin: .15rem 0 1rem;
        }
        .page-title { color: #f4f0ff; font-size: 2rem; font-weight: 700; line-height: 1.2; margin-top: .1rem; }
        .page-subtitle { color: #b4aec4; font-size: .88rem; line-height: 1.55; margin-top: .3rem; }
        .live-chip {
            border: 1px solid rgba(0,230,176,.28);
            background: rgba(0,230,176,.08);
            color: #5af1ce;
            border-radius: 999px;
            padding: .42rem .72rem;
            font-size: .66rem;
            font-weight: 700;
            white-space: nowrap;
        }

        .metric-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 1rem;
            margin-bottom: 1rem;
        }
        .metric-grid.compact {
            grid-template-columns: repeat(3, minmax(0, 1fr));
        }
        .metric-card {
            min-height: 126px;
            background: #2b2252;
            border: 1px solid rgba(255,255,255,.1);
            border-radius: 12px;
            padding: 1.05rem 1.2rem;
            position: relative;
            overflow: hidden;
        }
        .metric-card:not(.is-gradient)::after {
            content: '';
            position: absolute;
            left: 1.35rem;
            bottom: 0;
            width: 48px;
            height: 3px;
            background: var(--accent);
            border-radius: 3px 3px 0 0;
            box-shadow: 0 0 12px var(--accent);
        }
        .metric-label { color: #d3cede; font-size: .76rem; font-weight: 700; text-transform: uppercase; line-height: 1.25; }
        .metric-value { color: var(--accent); font-size: 2.15rem; font-weight: 800; margin: .38rem 0 .12rem; line-height: 1; }
        .metric-detail { color: #b8b2c5; font-size: .72rem; font-weight: 500; line-height: 1.45; }
        .metric-card.is-gradient { background: var(--card-bg, #2b2252); border: 0; box-shadow: 0 10px 26px rgba(5,0,35,.16); }
        .metric-card.is-gradient .metric-label,
        .metric-card.is-gradient .metric-detail { color: rgba(255,255,255,.8); }
        .metric-card.is-gradient .metric-value { color: #fff; text-shadow: 0 1px 2px rgba(0,0,0,.12); }

        [data-testid="stVerticalBlockBorderWrapper"] {
            background: #2b2252;
            border: 1px solid rgba(255,255,255,.08) !important;
            border-radius: 12px !important;
            box-shadow: none !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"] > div { padding: .15rem; }

        [data-testid="stLayoutWrapper"][height] > [data-testid="stVerticalBlock"] {
            background: #2b2252;
            border: 1px solid rgba(255,255,255,.08);
            border-radius: 12px;
            padding: 1rem;
            overflow: hidden;
        }

        .row-spacer { height: 8px; }

        .section-title { color: #f6f2ff; font-size: 1.18rem; font-weight: 700; line-height: 1.3; margin-bottom: .16rem; }
        .section-caption { color: #aaa4b8; font-size: .76rem; font-weight: 500; line-height: 1.45; margin-bottom: .5rem; }

        .priority-item {
            display: grid;
            grid-template-columns: 4px 1fr auto;
            gap: .8rem;
            align-items: center;
            background: #352a61;
            border-radius: 10px;
            padding: .75rem .85rem .75rem 0;
            margin-top: .6rem;
        }
        .priority-bar { height: 100%; min-height: 46px; background: var(--accent); border-radius: 0 4px 4px 0; box-shadow: 0 0 10px var(--accent); }
        .priority-name { color: #f6f2ff; font-size: .84rem; font-weight: 700; line-height: 1.3; }
        .priority-meta { color: #aaa4b8; font-size: .68rem; font-weight: 500; margin-top: .16rem; }
        .priority-score { color: var(--accent); font-size: 1.25rem; font-weight: 800; text-align: right; }
        .priority-score span { display: block; color: #8f8a9f; font-size: .52rem; font-weight: 600; text-transform: uppercase; }

        .aspect-card {
            background: #2b2252;
            border: 1px solid rgba(255,255,255,.1);
            border-top: 3px solid var(--accent);
            border-radius: 12px;
            padding: 1.1rem;
            min-height: 224px;
            margin-bottom: .8rem;
        }
        .aspect-card-header { min-height: 54px; }
        .aspect-name { color: #f6f2ff; font-size: 1.08rem; font-weight: 700; line-height: 1.35; }
        .status-chip {
            display: inline-block;
            margin-top: .35rem;
            padding: .22rem .48rem;
            border-radius: 4px;
            background: color-mix(in srgb, var(--accent) 16%, transparent);
            color: var(--accent);
            font-size: .56rem;
            font-weight: 800;
            text-transform: uppercase;
        }
        .aspect-body { display: flex; justify-content: space-between; align-items: center; margin: .9rem 0; }
        .donut {
            width: 72px;
            height: 72px;
            border-radius: 50%;
            background: conic-gradient(#00e6b0 0 var(--positive), #a8a8b3 var(--positive) var(--neutral), #ff2d55 var(--neutral) 100%);
            position: relative;
        }
        .donut::after { content: ''; position: absolute; inset: 9px; border-radius: 50%; background: #2b2252; }
        .aspect-score-label { color: #a6a1b5; font-size: .65rem; text-align: right; }
        .aspect-score { color: var(--accent); font-size: 2rem; font-weight: 800; text-shadow: 0 0 12px color-mix(in srgb, var(--accent) 40%, transparent); }
        .aspect-ratios { display: grid; grid-template-columns: repeat(3,1fr); gap: .45rem; }
        .ratio { background: #382d64; border-radius: 6px; padding: .45rem .2rem; text-align: center; font-size: .62rem; font-weight: 700; }
        .ratio.positive { color: #00e6b0; }
        .ratio.neutral { color: #b9b6c4; }
        .ratio.negative { color: #ff2d55; }

        .stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
            border: 0 !important;
            border-radius: 999px !important;
            background: linear-gradient(135deg, #8a3ffc, #168cff) !important;
            color: white !important;
            font-weight: 650 !important;
            min-height: 2.6rem;
            box-shadow: 0 0 14px rgba(138,63,252,.22);
        }
        .stButton > button:hover, .stDownloadButton > button:hover { filter: brightness(1.08); }

        .stTextInput input, .stDateInput input, .stSelectbox div[data-baseweb="select"] > div,
        .stMultiSelect div[data-baseweb="select"] > div {
            background: #32285c !important;
            border-color: rgba(255,255,255,.1) !important;
            border-radius: 8px !important;
            color: #e3e0f8 !important;
        }
        [data-testid="stFileUploaderDropzone"] {
            background: #2f2657;
            border: 1px dashed rgba(166,230,255,.28);
            border-radius: 12px;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid rgba(255,255,255,.08);
            border-radius: 12px;
            overflow: hidden;
        }
        [data-testid="stAlert"] { border-radius: 10px; }
        hr { border-color: rgba(255,255,255,.07) !important; }

        .login-brand { text-align: center; margin: 7vh 0 2rem; }
        .login-brand .brand-name { font-size: 2.35rem; }
        .login-tagline { color: #9b96aa; font-size: .78rem; margin-top: .45rem; }

        @media (max-width: 900px) {
            .block-container { padding: 1.2rem 1rem 5rem; }
            .page-header { align-items: start; flex-direction: column; }
            .page-title, .dashboard-heading { font-size: 1.65rem; }
            .metric-grid, .metric-grid.compact { grid-template-columns: repeat(2, minmax(0, 1fr)); }
            .metric-card { min-height: 118px; padding: 1rem; }
            .metric-value { font-size: 1.9rem; }
        }
        @media (max-width: 520px) {
            .metric-grid, .metric-grid.compact { grid-template-columns: 1fr; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str, eyebrow: str = "HealthAI Monitor") -> None:
    eyebrow_html = f'<div class="page-eyebrow">{html.escape(eyebrow)}</div>' if eyebrow else ""
    subtitle_html = f'<div class="page-subtitle">{html.escape(subtitle)}</div>' if subtitle else ""
    header_html = (
        '<div class="page-header"><div>'
        f'{eyebrow_html}<div class="page-title">{html.escape(title)}</div>{subtitle_html}'
        '</div><div class="live-chip">● DATA TERHUBUNG</div></div>'
    )
    st.markdown(
        header_html,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, detail: str, accent: str, background: str | None = None) -> str:
    gradient_class = " is-gradient" if background else ""
    background_style = f";--card-bg:{background};background:{background}" if background else ""
    return f"""
    <div class="metric-card{gradient_class}" style="--accent:{accent}{background_style}">
      <div class="metric-label">{html.escape(label)}</div>
      <div class="metric-value">{html.escape(value)}</div>
      <div class="metric-detail">{html.escape(detail)}</div>
    </div>
    """


def metric_grid(cards: Iterable[str], compact: bool = False) -> str:
    class_name = "metric-grid compact" if compact else "metric-grid"
    return f'<div class="{class_name}">{"".join(cards)}</div>'


def priority_item(name: str, score: float, status: str, accent: str) -> str:
    return f"""
    <div class="priority-item" style="--accent:{accent}">
      <div class="priority-bar"></div>
      <div><div class="priority-name">{html.escape(name)}</div><div class="priority-meta">{html.escape(status)}</div></div>
      <div class="priority-score">{score:.1f}<span>score</span></div>
    </div>
    """


def aspect_card(
    name: str,
    score: float,
    status: str,
    positive_pct: float,
    neutral_pct: float,
    negative_pct: float,
    accent: str,
) -> str:
    neutral_end = positive_pct + neutral_pct
    return f"""
    <div class="aspect-card" style="--accent:{accent};--positive:{positive_pct:.1f}%;--neutral:{neutral_end:.1f}%">
      <div class="aspect-card-header">
        <div class="aspect-name">{html.escape(name)}</div>
        <div class="status-chip">{html.escape(status)}</div>
      </div>
      <div class="aspect-body">
        <div class="donut"></div>
        <div><div class="aspect-score-label">Priority Score</div><div class="aspect-score">{score:.1f}</div></div>
      </div>
      <div class="aspect-ratios">
        <div class="ratio positive">{positive_pct:.0f}% Positif</div>
        <div class="ratio neutral">{neutral_pct:.0f}% Netral</div>
        <div class="ratio negative">{negative_pct:.0f}% Negatif</div>
      </div>
    </div>
    """


def style_plotly(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Poppins, sans-serif", color="#CFCADD", size=12),
        margin=dict(l=16, r=16, t=24, b=20),
        legend=dict(bgcolor="rgba(0,0,0,0)", title_text=""),
        hoverlabel=dict(bgcolor="#29283A", font_color="#FFFFFF"),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,.06)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,.06)", zeroline=False)
    return fig
