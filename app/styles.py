"""Custom CSS styling for a responsive, operations-grade Streamlit dashboard."""

from __future__ import annotations


def build_dashboard_css() -> str:
    return """
<style>
    /* Base layout & typography */
    .stApp {
        background-color: #0B1220;
        color: #E2E8F0;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        padding-left: 1.75rem;
        padding-right: 1.75rem;
        max-width: 100%;
    }
    /* Header banner */
    .tv-hero {
        background: linear-gradient(135deg, #111A2E 0%, #0F172A 65%, #132238 100%);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
    }
    .tv-hero-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.01em;
    }
    .tv-hero-sub {
        font-size: 0.92rem;
        color: #94A3B8;
        margin: 0;
    }
    .tv-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-top: 0.6rem;
        background: rgba(34, 197, 94, 0.14);
        color: #4ADE80;
        border: 1px solid rgba(34, 197, 94, 0.35);
    }
    .tv-badge-warn {
        background: rgba(245, 158, 11, 0.14);
        color: #FBBF24;
        border: 1px solid rgba(245, 158, 11, 0.35);
    }
    /* KPI Cards */
    .tv-card {
        background: #111A2E;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.75rem;
    }
    .tv-card-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #94A3B8;
        margin-bottom: 0.25rem;
        word-break: normal;
        overflow-wrap: normal;
        white-space: normal;
    }
    .tv-card-value {
        font-size: clamp(0.95rem, 1.15vw, 1.32rem);
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.25;
        white-space: normal;
        overflow-wrap: anywhere;
    }
    .tv-card-sub {
        font-size: 0.78rem;
        color: #64748B;
        margin-top: 0.25rem;
    }
    /* Section card */
    .tv-section {
        background: #111A2E;
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
    }
    /* Prevent KPI metrics and buttons from truncating at desktop/narrow widths */
    [data-testid="stMetricValue"] {
        font-size: clamp(1.1rem, 1.4vw, 1.6rem) !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.84rem !important;
    }
    .stButton button, .stDownloadButton button {
        white-space: normal !important;
        line-height: 1.25 !important;
    }
    /* Responsive adjustments for mobile viewports */
    @media (max-width: 768px) {
        .block-container {
            padding-left: 0.75rem;
            padding-right: 0.75rem;
            padding-top: 3.35rem;
        }
        .tv-hero-title {
            font-size: 1.25rem;
        }
        .tv-card-value {
            font-size: 1.15rem;
        }
    }
</style>
"""
