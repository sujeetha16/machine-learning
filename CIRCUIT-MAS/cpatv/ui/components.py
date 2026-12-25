"""Reusable UI styling, navigation constants, and structured components for CIRCUIT-MAS v0.4."""

from __future__ import annotations

from typing import Dict

import streamlit as st

NAV_PAGES = (
    "01. OVERVIEW",
    "02. AGENT INTELLIGENCE",
    "03. CLAIM INVESTIGATION",
    "04. EVIDENCE NETWORK",
    "05. CORRELATION ANALYSIS",
    "06. VERIFICATION CONTROL",
    "07. INTERVENTION CENTER",
    "08. AUDIT & TRACEABILITY",
    "09. SYSTEM SETTINGS",
)

CLASSIFICATION_COLORS: Dict[str, str] = {
    "CONFIRMED_SHARED_ORIGIN": "#f59e0b",
    "POSSIBLE_SHARED_ORIGIN": "#a78bfa",
    "NO_SHARED_ORIGIN_OBSERVED": "#22d3ee",
    "INSUFFICIENT_PROVENANCE": "#ef4444",
}


def inject_enterprise_css() -> None:
    """Apply deep midnight-navy enterprise CSS with responsive spacing and zero title clipping."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #070b14;
            color: #e2e8f0;
            font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
        }
        .block-container {
            padding-top: 1.35rem !important;
            padding-bottom: 1.5rem !important;
            padding-left: 1.75rem !important;
            padding-right: 1.75rem !important;
            max-width: 100% !important;
        }
        [data-testid="stSidebar"] {
            background-color: #0b1120;
            border-right: 1px solid #1e293b;
        }
        [data-testid="stSidebar"] .block-container {
            padding-top: 1rem !important;
        }
        .cm-header {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            padding: 10px 16px;
            margin-bottom: 14px;
            background-color: #0d1322;
            border: 1px solid #1e293b;
            border-left: 3px solid #3b82f6;
            border-radius: 6px;
        }
        .cm-title-wrap {
            display: flex;
            flex-direction: column;
            gap: 2px;
        }
        .cm-title {
            font-size: 1.18rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            color: #f8fafc;
            line-height: 1.25;
        }
        .cm-subtitle {
            font-size: 0.80rem;
            color: #94a3b8;
            line-height: 1.25;
        }
        .cm-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            align-items: center;
        }
        .cm-pill {
            font-size: 0.72rem;
            font-weight: 600;
            padding: 3px 9px;
            border-radius: 4px;
            background-color: #111827;
            border: 1px solid #1e293b;
            color: #cbd5e1;
            white-space: nowrap;
        }
        .cm-pill-ok {
            border-color: #065f46;
            color: #34d399;
        }
        .cm-pill-accent {
            border-color: #1e40af;
            color: #60a5fa;
        }
        .cm-kpi {
            background-color: #0d1322;
            border: 1px solid #1e293b;
            border-radius: 6px;
            padding: 10px 12px;
        }
        .cm-kpi-label {
            font-size: 0.70rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94a3b8;
            margin-bottom: 4px;
        }
        .cm-kpi-val {
            font-size: 1.32rem;
            font-weight: 700;
            color: #f1f5f9;
        }
        .cm-panel-title {
            font-size: 0.82rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #22d3ee;
            margin-bottom: 6px;
            margin-top: 4px;
        }
        .cm-badge {
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 600;
            padding: 3px 8px;
            border-radius: 4px;
            border: 1px solid #334155;
            background-color: #111827;
        }
        .cm-flow-box {
            background-color: #0d1322;
            border: 1px solid #1e293b;
            border-radius: 6px;
            padding: 10px 12px;
            font-size: 0.82rem;
            color: #cbd5e1;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def inject_dark_theme_css() -> None:
    """Backward-compatible alias for inject_enterprise_css."""
    inject_enterprise_css()


def render_top_command_bar(
    health: str,
    execution_mode: str,
    workspace_label: str,
    session_status: str,
) -> None:
    """Render compact, non-clipping top command header."""
    st.markdown(
        f"""
        <div class="cm-header">
            <div class="cm-title-wrap">
                <div class="cm-title">CIRCUIT-MAS</div>
                <div class="cm-subtitle">Causal Intelligence &amp; Multi-Agent Control</div>
            </div>
            <div class="cm-pill-row">
                <span class="cm-pill cm-pill-ok">HEALTH: {health}</span>
                <span class="cm-pill cm-pill-accent">MODE: {execution_mode}</span>
                <span class="cm-pill">WORKSPACE: {workspace_label}</span>
                <span class="cm-pill">SESSION: {session_status}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_epistemic_expander() -> None:
    """Render compact expandable methodology & epistemic boundary panel."""
    with st.expander("Methodology & Epistemic Boundaries (Click to inspect)", expanded=False):
        st.markdown(
            "- `NO_SHARED_ORIGIN_OBSERVED` **IS NOT PROOF OF STATISTICAL INDEPENDENCE** — "
            "it indicates only that no shared ancestor was recorded in the current provenance graph.\n"
            "- Shared provenance lowers effective independent support; it does **not** prove a claim is false.\n"
            "- `VERIFY` denotes **VERIFICATION PLANNED / PENDING**; no claim is marked `VERIFIED` without a recorded verifier outcome.\n"
            "- Shared-secret HMAC proves message integrity within the local registry, **not** reasoning correctness or non-repudiation.\n"
            "- Historical V1–V4 and MP26–MP54 artifacts are isolated and read-only."
        )


def render_classification_badge(classification: str) -> str:
    color = CLASSIFICATION_COLORS.get(classification, "#94a3b8")
    return f'<span class="cm-badge" style="color:{color};border-color:{color};">{classification}</span>'
