"""Enterprise Dark Design System & Lucide SVG Icons for NEXORA — AI Fraud Intelligence Center."""
from __future__ import annotations

import streamlit as st

# Core Enterprise Palette
BG_MAIN = "#0B1220"
BG_SIDEBAR = "#0F172A"
BG_CARD = "#151F30"
BG_CARD_HOVER = "#1B2840"
BORDER_SUBTLE = "rgba(148, 163, 184, 0.14)"
BORDER_ACCENT = "rgba(59, 130, 246, 0.35)"

PRIMARY_BLUE = "#3B82F6"
ACCENT_TEAL = "#14B8A6"
CRITICAL_RED = "#EF4444"
WARNING_AMBER = "#F59E0B"
SUCCESS_GREEN = "#10B981"

TEXT_PRIMARY = "#F1F5F9"
TEXT_SECONDARY = "#94A3B8"
TEXT_MUTED = "#64748B"

# Crisp inline Lucide SVG icons (zero external CDN dependency, works offline & in Docker)
_LUCIDE_PATHS: dict[str, str] = {
    "shield": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>',
    "layout-dashboard": '<rect width="7" height="9" x="3" y="3" rx="1"/><rect width="7" height="5" x="14" y="3" rx="1"/><rect width="7" height="9" x="14" y="12" rx="1"/><rect width="7" height="5" x="3" y="16" rx="1"/>',
    "credit-card": '<rect width="20" height="14" x="2" y="5" rx="2"/><line x1="2" x2="22" y1="10" y2="10"/>',
    "alert-triangle": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "bar-chart-3": '<path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>',
    "radar": '<path d="M19.07 4.93A10 10 0 0 0 6.99 3.34"/><path d="M4 6h.01"/><path d="M2.29 9.62A10 10 0 1 0 21.31 8.35"/><path d="M16.24 7.76A6 6 0 1 0 8.23 16.67"/><path d="M12 18h.01"/><path d="M17.99 11.66A6 6 0 0 1 15.77 16.67"/><circle cx="12" cy="12" r="2"/><path d="m13.41 10.59 5.66-5.66"/>',
    "activity": '<path d="M22 12h-2.48a2 2 0 0 0-1.93 1.46l-2.35 8.36a.25.25 0 0 1-.48 0L9.24 2.18a.25.25 0 0 0-.48 0l-2.35 8.36A2 2 0 0 1 4.49 12H2"/>',
    "cpu": '<rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/><path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/>',
    "server": '<rect width="20" height="8" x="2" y="2" rx="2" ry="2"/><rect width="20" height="8" x="2" y="14" rx="2" ry="2"/><line x1="6" x2="6.01" y1="6" y2="6"/><line x1="6" x2="6.01" y1="18" y2="18"/>',
    "trending-up": '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/>',
    "dollar-sign": '<line x1="12" x2="12" y1="2" y2="22"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/>',
    "zap": '<path d="M4 14a1 1 0 0 1-.78-1.63l9.9-10.2a.5.5 0 0 1 .86.46l-1.92 6.02A1 1 0 0 0 13 10h7a1 1 0 0 1 .78 1.63l-9.9 10.2a.5.5 0 0 1-.86-.46l1.92-6.02A1 1 0 0 0 11 14z"/>',
    "check-circle": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><path d="m9 11 3 3L22 4"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5V19A9 3 0 0 0 21 19V5"/><path d="M3 12A9 3 0 0 0 21 12"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    "refresh-cw": '<path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M8 16H3v5"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "layers": '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/><path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>',
}


def lucide_icon(name: str, size: int = 18, color: str = "currentColor", stroke_width: float = 1.9) -> str:
    """Return an inline Lucide SVG icon string."""
    inner = _LUCIDE_PATHS.get(name, _LUCIDE_PATHS["activity"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{stroke_width}" '
        f'stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;vertical-align:middle;">'
        f"{inner}</svg>"
    )


def inject_enterprise_css() -> None:
    """Inject the NEXORA — AI Fraud Intelligence Center premium dark design system CSS."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        /* === Global Canvas & Typography === */
        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            color: {TEXT_PRIMARY};
        }}

        .stApp {{
            background: radial-gradient(circle at 12% 0%, rgba(59, 130, 246, 0.08) 0%, transparent 42%),
                        radial-gradient(circle at 88% 8%, rgba(20, 184, 166, 0.06) 0%, transparent 38%),
                        {BG_MAIN};
            color: {TEXT_PRIMARY};
        }}

        /* Hide noisy default Streamlit chrome while keeping sidebar toggle */
        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}
        [data-testid="stToolbar"] {{right: 1.5rem;}}
        [data-testid="stDecoration"] {{display: none;}}

        .block-container {{
            padding-top: 1.4rem !important;
            padding-bottom: 2.2rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
            max-width: 1520px;
        }}

        /* === Premium Vertical Sidebar === */
        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #0D1526 0%, #09101D 100%) !important;
            border-right: 1px solid {BORDER_SUBTLE};
        }}
        [data-testid="stSidebar"] > div:first-child {{
            padding-top: 1.1rem;
        }}

        .adia-brand {{
            display: flex;
            align-items: center;
            gap: 11px;
            padding: 0.35rem 0.25rem 0.9rem 0.25rem;
            margin-bottom: 0.6rem;
            border-bottom: 1px solid {BORDER_SUBTLE};
        }}
        .adia-brand-badge {{
            width: 38px;
            height: 38px;
            border-radius: 10px;
            background: linear-gradient(135deg, {PRIMARY_BLUE} 0%, {ACCENT_TEAL} 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 4px 14px rgba(59, 130, 246, 0.32);
        }}
        .adia-brand-title {{
            font-size: 0.98rem;
            font-weight: 700;
            letter-spacing: -0.01em;
            color: {TEXT_PRIMARY};
            line-height: 1.15;
        }}
        .adia-brand-sub {{
            font-size: 0.72rem;
            color: {TEXT_SECONDARY};
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }}

        .nav-section-label {{
            font-size: 0.68rem;
            font-weight: 600;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: {TEXT_MUTED};
            margin: 0.75rem 0 0.35rem 0.35rem;
        }}

        /* Style sidebar navigation buttons */
        [data-testid="stSidebar"] .stButton > button {{
            width: 100%;
            text-align: left !important;
            justify-content: flex-start !important;
            background: transparent;
            color: {TEXT_SECONDARY};
            border: 1px solid transparent;
            border-radius: 9px;
            padding: 0.52rem 0.8rem;
            font-size: 0.86rem;
            font-weight: 500;
            transition: all 0.16s ease;
            margin-bottom: 2px;
        }}
        [data-testid="stSidebar"] .stButton > button:hover {{
            background: rgba(59, 130, 246, 0.10);
            color: {TEXT_PRIMARY};
            border-color: rgba(59, 130, 246, 0.22);
            transform: translateX(2px);
        }}
        [data-testid="stSidebar"] .stButton > button[kind="primary"] {{
            background: linear-gradient(90deg, rgba(59, 130, 246, 0.22) 0%, rgba(20, 184, 166, 0.10) 100%);
            color: #FFFFFF;
            border: 1px solid rgba(59, 130, 246, 0.45);
            border-left: 3px solid {PRIMARY_BLUE};
            font-weight: 600;
            box-shadow: 0 2px 10px rgba(59, 130, 246, 0.16);
        }}

        /* === Top Intelligence Center Header === */
        .adia-header {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            padding: 1.05rem 1.35rem;
            margin-bottom: 1.25rem;
            background: linear-gradient(135deg, rgba(21, 31, 48, 0.96) 0%, rgba(15, 23, 42, 0.92) 100%);
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 14px;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.26);
        }}
        .adia-header-title {{
            font-size: 1.38rem;
            font-weight: 700;
            color: {TEXT_PRIMARY};
            letter-spacing: -0.02em;
            margin: 0;
            display: flex;
            align-items: center;
            gap: 10px;
        }}
        .adia-header-sub {{
            font-size: 0.82rem;
            color: {TEXT_SECONDARY};
            margin-top: 3px;
        }}
        .adia-header-meta {{
            display: flex;
            align-items: center;
            gap: 12px;
            flex-wrap: wrap;
        }}

        /* Pulsing LIVE indicator */
        @keyframes pulse-live {{
            0% {{ box-shadow: 0 0 0 0 rgba(20, 184, 166, 0.7); }}
            70% {{ box-shadow: 0 0 0 8px rgba(20, 184, 166, 0); }}
            100% {{ box-shadow: 0 0 0 0 rgba(20, 184, 166, 0); }}
        }}
        .live-pill {{
            display: inline-flex;
            align-items: center;
            gap: 7px;
            padding: 5px 12px;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            background: rgba(20, 184, 166, 0.14);
            color: #2DD4BF;
            border: 1px solid rgba(20, 184, 166, 0.38);
        }}
        .live-pill.standby {{
            background: rgba(245, 158, 11, 0.14);
            color: #FBBF24;
            border-color: rgba(245, 158, 11, 0.35);
        }}
        .live-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: {ACCENT_TEAL};
            animation: pulse-live 1.8s infinite;
        }}
        .live-dot.standby {{
            background: {WARNING_AMBER};
            animation: none;
        }}
        .ts-pill {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 5px 11px;
            border-radius: 9px;
            font-size: 0.76rem;
            font-family: 'JetBrains Mono', monospace;
            color: {TEXT_SECONDARY};
            background: rgba(15, 23, 42, 0.75);
            border: 1px solid {BORDER_SUBTLE};
        }}

        /* === Enterprise KPI Cards === */
        .kpi-card {{
            background: {BG_CARD};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 13px;
            padding: 1rem 1.1rem;
            position: relative;
            overflow: hidden;
            transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
            min-height: 112px;
        }}
        .kpi-card:hover {{
            transform: translateY(-2px);
            border-color: {BORDER_ACCENT};
            box-shadow: 0 10px 26px rgba(0, 0, 0, 0.28);
        }}
        .kpi-card::before {{
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 2.5px;
            background: var(--kpi-accent, {PRIMARY_BLUE});
        }}
        .kpi-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.45rem;
        }}
        .kpi-label {{
            font-size: 0.73rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {TEXT_SECONDARY};
        }}
        .kpi-icon-box {{
            width: 30px;
            height: 30px;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid {BORDER_SUBTLE};
        }}
        .kpi-value {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {TEXT_PRIMARY};
            font-variant-numeric: tabular-nums;
            letter-spacing: -0.02em;
            line-height: 1.2;
        }}
        .kpi-sub {{
            font-size: 0.75rem;
            color: {TEXT_SECONDARY};
            margin-top: 0.32rem;
            display: flex;
            align-items: center;
            gap: 6px;
        }}

        /* === Surface Panels & Section Headers === */
        .section-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin: 1.15rem 0 0.65rem 0;
            padding-bottom: 0.45rem;
            border-bottom: 1px solid {BORDER_SUBTLE};
        }}
        .section-title {{
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 0.96rem;
            font-weight: 600;
            color: {TEXT_PRIMARY};
            letter-spacing: -0.01em;
        }}
        .section-sub {{
            font-size: 0.77rem;
            color: {TEXT_SECONDARY};
        }}

        .panel-card {{
            background: {BG_CARD};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 13px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.9rem;
        }}

        /* === Severity & Status Badges === */
        .badge {{
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 0.71rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            font-family: 'JetBrains Mono', monospace;
        }}
        .badge-critical {{
            background: rgba(239, 68, 68, 0.16);
            color: #F87171;
            border: 1px solid rgba(239, 68, 68, 0.40);
        }}
        .badge-suspect {{
            background: rgba(245, 158, 11, 0.16);
            color: #FBBF24;
            border: 1px solid rgba(245, 158, 11, 0.40);
        }}
        .badge-ok {{
            background: rgba(16, 185, 129, 0.15);
            color: #34D399;
            border: 1px solid rgba(16, 185, 129, 0.35);
        }}
        .badge-info {{
            background: rgba(59, 130, 246, 0.15);
            color: #60A5FA;
            border: 1px solid rgba(59, 130, 246, 0.35);
        }}
        .badge-muted {{
            background: rgba(148, 163, 184, 0.14);
            color: #CBD5E1;
            border: 1px solid rgba(148, 163, 184, 0.28);
        }}

        /* === Service Health Cards === */
        .service-card {{
            background: {BG_CARD};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 11px;
            padding: 0.85rem 1rem;
            transition: border-color 0.18s ease;
        }}
        .service-card:hover {{
            border-color: {BORDER_ACCENT};
        }}
        .service-card-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.35rem;
        }}
        .service-name {{
            font-size: 0.86rem;
            font-weight: 600;
            color: {TEXT_PRIMARY};
            display: flex;
            align-items: center;
            gap: 7px;
        }}
        .service-detail {{
            font-size: 0.74rem;
            color: {TEXT_SECONDARY};
            font-family: 'JetBrains Mono', monospace;
        }}

        /* === Alert Feed Item === */
        .alert-row {{
            background: {BG_CARD};
            border: 1px solid {BORDER_SUBTLE};
            border-left: 3px solid {CRITICAL_RED};
            border-radius: 10px;
            padding: 0.75rem 1rem;
            margin-bottom: 0.5rem;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            transition: background 0.15s ease;
        }}
        .alert-row:hover {{
            background: {BG_CARD_HOVER};
        }}
        .alert-row.suspect {{
            border-left-color: {WARNING_AMBER};
        }}
        .alert-row.normal {{
            border-left-color: {ACCENT_TEAL};
        }}
        .delta-pill {{
            display: inline-flex;
            align-items: center;
            gap: 3px;
            padding: 1px 7px;
            border-radius: 999px;
            font-size: 0.70rem;
            font-weight: 600;
            font-family: 'JetBrains Mono', monospace;
        }}
        .delta-up {{
            background: rgba(16, 185, 129, 0.14);
            color: #34D399;
            border: 1px solid rgba(16, 185, 129, 0.30);
        }}
        .delta-down {{
            background: rgba(239, 68, 68, 0.14);
            color: #F87171;
            border: 1px solid rgba(239, 68, 68, 0.30);
        }}
        .delta-warn {{
            background: rgba(245, 158, 11, 0.14);
            color: #FBBF24;
            border: 1px solid rgba(245, 158, 11, 0.30);
        }}
        .delta-flat {{
            background: rgba(148, 163, 184, 0.14);
            color: #CBD5E1;
            border: 1px solid rgba(148, 163, 184, 0.25);
        }}
        .alert-mono {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.82rem;
            color: {TEXT_PRIMARY};
        }}

        /* === Empty / Diagnostic State Panel === */
        .empty-state {{
            background: linear-gradient(135deg, rgba(21, 31, 48, 0.88) 0%, rgba(15, 23, 42, 0.92) 100%);
            border: 1px dashed rgba(148, 163, 184, 0.28);
            border-radius: 13px;
            padding: 1.5rem 1.75rem;
            margin: 0.6rem 0;
        }}
        .empty-state-title {{
            font-size: 0.98rem;
            font-weight: 600;
            color: {TEXT_PRIMARY};
            display: flex;
            align-items: center;
            gap: 9px;
            margin-bottom: 0.45rem;
        }}
        .empty-state-body {{
            font-size: 0.84rem;
            color: {TEXT_SECONDARY};
            line-height: 1.55;
        }}
        .empty-state code {{
            background: rgba(11, 18, 32, 0.85);
            color: #38BDF8;
            padding: 2px 6px;
            border-radius: 5px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.78rem;
        }}

        /* === Streamlit Native Widget Polish === */
        div[data-testid="stDataFrame"] {{
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 12px;
            overflow: hidden;
        }}
        div[data-testid="stExpander"] {{
            background: {BG_CARD};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 12px;
        }}
        .stSelectbox > div > div,
        .stTextInput > div > div > input,
        .stNumberInput > div > div > input {{
            background-color: #0F172A !important;
            border-color: {BORDER_SUBTLE} !important;
            color: {TEXT_PRIMARY} !important;
            border-radius: 8px !important;
        }}
        div[data-testid="stPlotlyChart"] {{
            background: {BG_CARD};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 13px;
            padding: 0.45rem 0.55rem 0.2rem 0.55rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
