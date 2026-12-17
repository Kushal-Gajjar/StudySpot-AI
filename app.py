"""
StudySpot AI — Room Occupancy Detection Using Machine Learning

Streamlit dashboard for historical room occupancy detection using the UCI
Room Occupancy Estimation dataset. Replays unseen recorded sensor readings
from 2018/01/10, predicts Empty vs. Occupied with an interpretable Decision Tree,
and compares four models trained strictly on December 2017 records.
"""

from __future__ import annotations

import base64
import html
import textwrap
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from model import (
    DATA_PATH,
    MAX_TREE_DEPTH,
    RANDOM_STATE,
    SENSOR_METADATA,
    TEST_DATE,
    predict_single_record,
    train_and_evaluate_models,
)

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="StudySpot AI — Room Occupancy Detection",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
:root {
    --navy: #0F2744;
    --navy-soft: #1E3A5F;
    --teal: #0D9488;
    --teal-dark: #0F766E;
    --teal-bg: #CCFBF1;
    --canvas: #F7F9FC;
    --surface: #FFFFFF;
    --border: #DCE5F0;
    --slate: #475569;
    --empty-text: #065F46;
    --empty-accent: #059669;
    --empty-bg: #ECFDF5;
    --empty-border: #A7F3D0;
    --occ-text: #9A3412;
    --occ-accent: #EA580C;
    --occ-bg: #FFF7ED;
    --occ-border: #FDBA74;
}

html, body, [class*="css"] {
    font-family: 'Segoe UI', 'Inter', system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--navy);
}

.stApp {
    background-color: var(--canvas);
}

.block-container {
    max-width: 1200px;
    padding-top: 1.4rem;
    padding-bottom: 2.5rem;
}

/* Header Banner */
.hero-shell {
    background: linear-gradient(135deg, #0F2744 0%, #163A5F 62%, #0F766E 100%);
    border-radius: 16px;
    padding: 1.35rem 1.75rem;
    color: #FFFFFF;
    margin-bottom: 1.1rem;
    box-shadow: 0 10px 26px -14px rgba(15, 39, 68, 0.45);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
}

.hero-title {
    margin: 0;
    font-size: 1.75rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #FFFFFF;
    line-height: 1.15;
}

.hero-sub {
    margin: 0.3rem 0 0 0;
    font-size: 0.96rem;
    color: #DBEAFE;
    max-width: 68ch;
    line-height: 1.45;
}

.replay-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.28);
    color: #FFFFFF;
    padding: 0.48rem 0.9rem;
    border-radius: 999px;
    font-size: 0.84rem;
    font-weight: 600;
    white-space: nowrap;
}

.replay-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #5EEAD4;
    display: inline-block;
}

/* Tabs */
div[data-testid="stTabs"] [data-baseweb="tab-list"] {
    gap: 0.5rem;
    background: #FFFFFF;
    padding: 0.4rem;
    border-radius: 12px;
    border: 1px solid var(--border);
    margin-bottom: 1rem;
}

div[data-testid="stTabs"] button[data-baseweb="tab"] {
    border-radius: 8px !important;
    padding: 0.52rem 1.2rem !important;
    font-weight: 600 !important;
    color: var(--slate) !important;
    border: none !important;
}

div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
    background-color: var(--navy) !important;
    color: #FFFFFF !important;
}

div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] p {
    color: #FFFFFF !important;
}

/* Cards */
.panel-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
    margin-bottom: 0.9rem;
}

.replay-meta-bar {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.7rem 1rem;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.6rem;
    margin-bottom: 0.7rem;
}

.mono-value, .sensor-main, .status-badge, .kpi-val {
    font-family: 'Cascadia Mono', 'Consolas', ui-monospace, SFMono-Regular, Menlo, monospace;
}

/* Sensor Cards */
.sensor-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.75rem;
    margin-bottom: 0.85rem;
}

.sensor-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 3px solid var(--teal);
    border-radius: 12px;
    padding: 0.8rem 0.95rem;
}

.sensor-card.wide {
    grid-column: span 2;
}

.sensor-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--slate);
    margin-bottom: 0.25rem;
}

.sensor-main {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 1.32rem;
    font-weight: 600;
    color: var(--navy);
    line-height: 1.2;
}

.sensor-sub {
    font-size: 0.76rem;
    color: #64748B;
    margin-top: 0.25rem;
    line-height: 1.35;
}

/* Status Banner */
.status-banner {
    border-radius: 14px;
    padding: 1rem 1.15rem;
    margin-top: 0.75rem;
    margin-bottom: 0.75rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.8rem;
}

.status-empty {
    background: var(--empty-bg);
    border: 1.5px solid var(--empty-border);
    color: var(--empty-text);
}

.status-occupied {
    background: var(--occ-bg);
    border: 1.5px solid var(--occ-border);
    color: var(--occ-text);
}

.status-title {
    font-size: 1.35rem;
    font-weight: 800;
    margin: 0;
    letter-spacing: -0.01em;
}

.status-caption {
    font-size: 0.86rem;
    margin: 0.2rem 0 0 0;
    opacity: 0.9;
}

.status-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    font-weight: 600;
    padding: 0.35rem 0.65rem;
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.75);
}

/* Reveal Box */
.reveal-box {
    border-radius: 12px;
    padding: 0.95rem 1.1rem;
    margin-top: 0.65rem;
    border: 1px solid var(--border);
}

.reveal-correct {
    background: #ECFDF5;
    border-color: #6EE7B7;
    color: #065F46;
}

.reveal-incorrect {
    background: #FEF2F2;
    border-color: #FCA5A5;
    color: #991B1B;
}

.reveal-box code {
    background: rgba(15, 39, 68, 0.08);
    padding: 0.08rem 0.32rem;
    border-radius: 4px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
}

/* Tree Path Steps */
.path-step {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-left: 3px solid var(--teal);
    border-radius: 8px;
    padding: 0.5rem 0.75rem;
    margin-bottom: 0.45rem;
    font-size: 0.86rem;
    color: var(--navy);
}

/* Model Comparison Strip (Tab 1) */
.compare-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.65rem;
    margin-top: 0.7rem;
    margin-bottom: 0.45rem;
}

.compare-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.75rem 0.9rem;
}

.compare-card.active-choice {
    border-color: var(--teal);
    box-shadow: 0 0 0 1px rgba(13, 148, 136, 0.25);
}

.compare-title {
    font-size: 0.78rem;
    font-weight: 700;
    color: var(--slate);
    margin-bottom: 0.2rem;
}

.compare-pred {
    font-size: 1.02rem;
    font-weight: 800;
}

.compare-meta {
    font-size: 0.76rem;
    color: #64748B;
    margin-top: 0.15rem;
}

/* Metric KPI Tiles */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin-bottom: 1rem;
}

.kpi-tile {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.85rem 1rem;
}

.kpi-label {
    font-size: 0.8rem;
    color: var(--slate);
    font-weight: 600;
}

.kpi-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.45rem;
    font-weight: 700;
    color: var(--navy);
    margin-top: 0.2rem;
}

.kpi-note {
    font-size: 0.76rem;
    color: #64748B;
    margin-top: 0.15rem;
}

@media (max-width: 768px) {
    .sensor-grid, .compare-grid {
        grid-template-columns: 1fr;
    }
    .sensor-card.wide {
        grid-column: span 1;
    }
    .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Data & Model Loader
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading UCI dataset and training Decision Tree models...")
def load_pipeline() -> dict[str, Any]:
    """Load the dataset, run the date-based split, and fit all four comparison models."""
    return train_and_evaluate_models(
        csv_path=DATA_PATH,
        max_depth=MAX_TREE_DEPTH,
        random_state=RANDOM_STATE,
    )


# ---------------------------------------------------------------------------
# Visual Room Illustration (Dynamic SVG)
# ---------------------------------------------------------------------------

def render_room_svg(record: pd.Series, prediction_label: str) -> str:
    """
    Generate a clean architectural study-room SVG whose lighting, occupancy cues,
    and environmental indicators reflect the predicted state and live sensor values.
    """
    is_occ = prediction_label == "Occupied"
    wall_bg = "#FFF9F4" if is_occ else "#F2FBF7"
    floor_bg = "#FDEEE3" if is_occ else "#E3F6EE"
    stroke_col = "#C2410C" if is_occ else "#0F766E"
    lamp_glow = "#FDBA74" if float(record["S1_Light"]) > 92 else "#E2E8F0"
    lamp_cone_opacity = "0.38" if float(record["S1_Light"]) > 92 else "0.0"

    temp_avg = np.mean([record["S1_Temp"], record["S2_Temp"], record["S3_Temp"], record["S4_Temp"]])
    sound_max = max(record["S1_Sound"], record["S2_Sound"], record["S3_Sound"], record["S4_Sound"])
    co2_val = float(record["S5_CO2"])
    motion_on = int(record["S6_PIR"]) == 1 or int(record["S7_PIR"]) == 1

    sound_color = "#EA580C" if sound_max > 0.25 else "#94A3B8"
    motion_color = "#0D9488" if motion_on else "#94A3B8"
    motion_text = "Motion Active" if motion_on else "No Motion"

    # Stylized person silhouette at desk when predicted Occupied
    occupant_svg = ""
    if is_occ:
        occupant_svg = """
        <g id="occupant">
            <circle cx="245" cy="148" r="16" fill="#0F2744"/>
            <path d="M220 198 C220 174, 270 174, 270 198 Z" fill="#0F2744"/>
            <rect x="218" y="182" width="38" height="22" rx="4" fill="#1E3A5F" opacity="0.25"/>
        </g>
        """
    else:
        occupant_svg = """
        <g id="empty-chair" opacity="0.55">
            <rect x="232" y="160" width="26" height="26" rx="6" fill="none" stroke="#0F766E" stroke-width="2.2"/>
            <line x1="245" y1="186" x2="245" y2="205" stroke="#0F766E" stroke-width="2.2"/>
        </g>
        """

    svg_html = f"""
    <div style="background:#FFFFFF; border:1px solid #DCE5F0; border-radius:14px; padding:0.75rem;">
      <svg viewBox="0 0 480 265" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Visual study room status illustration">
        <defs>
          <linearGradient id="lampBeam" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#F59E0B" stop-opacity="0.45"/>
            <stop offset="100%" stop-color="#FEF3C7" stop-opacity="0.0"/>
          </linearGradient>
        </defs>

        <!-- Room Frame -->
        <rect x="16" y="14" width="448" height="236" rx="14" fill="{wall_bg}" stroke="#CBD5E1" stroke-width="1.5"/>
        <!-- Floor Plane -->
        <path d="M18 198 L462 198 L462 236 Q462 248 450 248 L30 248 Q18 248 18 236 Z" fill="{floor_bg}"/>
        <line x1="18" y1="198" x2="462" y2="198" stroke="#CBD5E1" stroke-width="1.2"/>

        <!-- Window on Left Wall -->
        <rect x="44" y="54" width="82" height="92" rx="6" fill="#E0F2FE" stroke="#64748B" stroke-width="2"/>
        <line x1="85" y1="54" x2="85" y2="146" stroke="#64748B" stroke-width="1.5"/>
        <line x1="44" y1="100" x2="126" y2="100" stroke="#64748B" stroke-width="1.5"/>
        <text x="85" y="162" text-anchor="middle" font-size="10" fill="#475569" font-family="sans-serif">Room Window</text>

        <!-- Ceiling Light Pendant (S1_Light) -->
        <line x1="245" y1="14" x2="245" y2="46" stroke="#334155" stroke-width="2.5"/>
        <polygon points="210,74 280,74 345,198 145,198" fill="url(#lampBeam)" opacity="{lamp_cone_opacity}"/>
        <path d="M222 52 Q245 38 268 52 L274 64 L216 64 Z" fill="#0F2744"/>
        <circle cx="245" cy="66" r="8" fill="{lamp_glow}" stroke="#64748B" stroke-width="1"/>
        <text x="245" y="34" text-anchor="end" dx="-12" font-size="10" fill="#475569" font-family="monospace">S1_Light: {int(record['S1_Light'])} Lux</text>

        <!-- Study Desk & Laptop -->
        {occupant_svg}
        <rect x="172" y="186" width="146" height="12" rx="4" fill="#334155"/>
        <rect x="184" y="198" width="8" height="34" fill="#475569"/>
        <rect x="298" y="198" width="8" height="34" fill="#475569"/>
        <!-- Monitor/Laptop -->
        <rect x="225" y="165" width="40" height="21" rx="2" fill="#FFFFFF" stroke="#334155" stroke-width="2"/>

        <!-- Sensor Callout Badges on Right Wall -->
        <g transform="translate(345, 42)">
          <rect width="102" height="32" rx="8" fill="#FFFFFF" stroke="#DCE5F0"/>
          <text x="10" y="13" font-size="9" fill="#64748B" font-family="sans-serif">CO₂ Sensor (S5)</text>
          <text x="10" y="26" font-size="11" font-weight="bold" fill="#0F2744" font-family="monospace">{int(co2_val)} ppm</text>
        </g>

        <g transform="translate(345, 84)">
          <rect width="102" height="32" rx="8" fill="#FFFFFF" stroke="#DCE5F0"/>
          <text x="10" y="13" font-size="9" fill="#64748B" font-family="sans-serif">Avg Temp (S1–S4)</text>
          <text x="10" y="26" font-size="11" font-weight="bold" fill="#0F2744" font-family="monospace">{temp_avg:.1f} °C</text>
        </g>

        <g transform="translate(345, 126)">
          <rect width="102" height="32" rx="8" fill="#FFFFFF" stroke="{sound_color}"/>
          <text x="10" y="13" font-size="9" fill="#64748B" font-family="sans-serif">Peak Sound</text>
          <text x="10" y="26" font-size="11" font-weight="bold" fill="#0F2744" font-family="monospace">{sound_max:.2f} V</text>
        </g>

        <g transform="translate(345, 168)">
          <rect width="102" height="32" rx="8" fill="#FFFFFF" stroke="{motion_color}"/>
          <text x="10" y="13" font-size="9" fill="#64748B" font-family="sans-serif">PIR Motion</text>
          <text x="10" y="26" font-size="10.5" font-weight="bold" fill="{motion_color}" font-family="sans-serif">{motion_text}</text>
        </g>

        <!-- Room State Corner Tag -->
        <rect x="30" y="212" width="138" height="24" rx="12" fill="#FFFFFF" stroke="{stroke_col}" stroke-width="1.3"/>
        <circle cx="44" cy="224" r="5" fill="{stroke_col}"/>
        <text x="55" y="228" font-size="11" font-weight="bold" fill="{stroke_col}" font-family="sans-serif">{prediction_label.upper()}</text>
      </svg>
    </div>
    """
    cleaned = "\n".join(line.strip() for line in svg_html.splitlines() if line.strip())
    # Extract the <svg ...>...</svg> block and embed as a crisp data-URI image so
    # Streamlit's Markdown parser and sanitizer never alter or escape SVG elements.
    svg_start = cleaned.index("<svg")
    svg_end = cleaned.rindex("</svg>") + len("</svg>")
    svg_only = cleaned[svg_start:svg_end]
    encoded = base64.b64encode(svg_only.encode("utf-8")).decode("ascii")
    return (
        '<div style="background:#FFFFFF; border:1px solid #DCE5F0; border-radius:14px; padding:0.75rem;">'
        f'<img src="data:image/svg+xml;base64,{encoded}" '
        'alt="Visual study room status illustration" '
        'style="width:100%; height:auto; display:block; border-radius:10px;" />'
        "</div>"
    )


# ---------------------------------------------------------------------------
# Tab 1: Room Detection (Historical Sensor Replay)
# ---------------------------------------------------------------------------

def render_tab_detection(bundle: dict[str, Any]) -> None:
    test_df: pd.DataFrame = bundle["test_df"]
    model_d_entry = bundle["models"]["D"]
    model_c_entry = bundle["models"]["C"]
    total_records = len(test_df)

    # Initialize session state cleanly.
    if "record_idx" not in st.session_state:
        st.session_state.record_idx = 0
    if "revealed_idx" not in st.session_state:
        st.session_state.revealed_idx = None

    # Navigation callbacks keep slider and Previous/Next buttons synchronized.
    def go_prev() -> None:
        if st.session_state.record_idx > 0:
            st.session_state.record_idx -= 1
            st.session_state.revealed_idx = None

    def go_next() -> None:
        if st.session_state.record_idx < total_records - 1:
            st.session_state.record_idx += 1
            st.session_state.revealed_idx = None

    def on_slider_change() -> None:
        st.session_state.revealed_idx = None

    # Top test-date & timeline bar (no unnecessary single-option dropdown).
    current_row = test_df.iloc[st.session_state.record_idx]
    st.markdown(
        f"""
        <div class="replay-meta-bar">
            <div>
                <span style="font-weight:700; color:#0F2744;">Unseen Test Date:</span>
                <span class="mono-value" style="font-weight:600; color:#0F766E;">{TEST_DATE}</span>
                <span style="color:#64748B; font-size:0.88rem; margin-left:0.5rem;">
                    ({total_records} historical readings · {test_df['Time'].iloc[0]} to {test_df['Time'].iloc[-1]})
                </span>
            </div>
            <div style="font-size:0.85rem; color:#475569;">
                Reading <span class="mono-value" style="font-weight:700; color:#0F2744;">#{st.session_state.record_idx + 1} / {total_records}</span>
                &nbsp;·&nbsp; Time: <span class="mono-value" style="font-weight:700; color:#0F2744;">{html.escape(str(current_row['Time']))}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Interactive controls: Previous, Time Slider, Next.
    col_prev, col_slider, col_next = st.columns([1.2, 6.6, 1.2], vertical_alignment="center")
    with col_prev:
        st.button(
            "◀ Previous",
            on_click=go_prev,
            disabled=(st.session_state.record_idx == 0),
            width="stretch",
        )
    with col_slider:
        st.select_slider(
            "Select recorded timestamp (2018/01/10)",
            options=list(range(total_records)),
            key="record_idx",
            on_change=on_slider_change,
            format_func=lambda idx: f"{test_df['Time'].iloc[idx]} (Reading {idx + 1})",
            label_visibility="collapsed",
        )
    with col_next:
        st.button(
            "Next ▶",
            on_click=go_next,
            disabled=(st.session_state.record_idx == total_records - 1),
            width="stretch",
        )

    # Refresh current_row after controls
    idx = st.session_state.record_idx
    record = test_df.iloc[idx]

    # Model selector so evaluators can inspect All Sensors (D) or Without Light Sensors (C)
    selected_code = st.radio(
        "Active model displayed in Room View & Decision Path",
        options=["D", "C"],
        format_func=lambda c: (
            "Model D: All Sensors — Main (Jan 10 F1: 54.46%)"
            if c == "D"
            else "Model C: Without Light Sensors (Jan 10 F1: 96.68%)"
        ),
        horizontal=True,
        key="detection_model_choice",
    )

    # Run genuine ML predictions for BOTH models on the exact same recorded reading.
    try:
        result_d = predict_single_record(model_d_entry["estimator"], model_d_entry["features"], record)
        result_c = predict_single_record(model_c_entry["estimator"], model_c_entry["features"], record)
    except ValueError as err:
        st.error(f"Could not evaluate selected sensor record: {err}")
        return

    result = result_d if selected_code == "D" else result_c
    active_model_name = (
        f"Model D (All Sensors, max_depth={MAX_TREE_DEPTH})"
        if selected_code == "D"
        else f"Model C (Without Light Sensors, max_depth={MAX_TREE_DEPTH})"
    )
    active_features = model_d_entry["features"] if selected_code == "D" else model_c_entry["features"]
    pred_label = result["label"]
    is_occupied_pred = result["prediction"] == 1

    # Main 2-column room detection workspace
    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    with left_col:
        st.markdown(render_room_svg(record, pred_label), unsafe_allow_html=True)

        status_cls = "status-occupied" if is_occupied_pred else "status-empty"
        status_icon = "🟠" if is_occupied_pred else "🟢"
        st.markdown(
            f"""
            <div class="status-banner {status_cls}">
                <div>
                    <p class="status-title">{status_icon} Predicted {pred_label}</p>
                    <p class="status-caption">
                        Based on {active_model_name} trained on Dec 2017 data
                    </p>
                </div>
                <div class="status-badge">
                    Leaf purity: {result['confidence'] * 100:.1f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Reveal Actual Status workflow (resets automatically whenever record changes).
        if st.button("Reveal Actual Status", type="primary", width="stretch"):
            st.session_state.revealed_idx = idx

        if st.session_state.revealed_idx == idx:
            actual_count = int(record["Room_Occupancy_Count"])
            actual_binary = int(record["Occupied"])
            actual_label = "Occupied" if actual_binary == 1 else "Empty"
            is_correct = actual_binary == result["prediction"]
            d_correct = actual_binary == result_d["prediction"]
            c_correct = actual_binary == result_c["prediction"]

            box_cls = "reveal-correct" if is_correct else "reveal-incorrect"
            verdict_text = "Prediction Correct" if is_correct else "Prediction Incorrect"
            people_text = "person" if actual_count == 1 else "people"

            extra_note = ""
            if not d_correct and actual_binary == 1 and float(record["S1_Light"]) <= 92:
                extra_note = (
                    "<div style='margin-top:0.4rem; font-size:0.84rem;'>"
                    "<strong>Low-light observation:</strong> Recorded occupancy was positive while "
                    f"<code>S1_Light = {int(record['S1_Light'])} Lux &le; 92.00 Lux</code>. "
                    "The dataset confirms low light readings during occupancy here (exact physical cause unverified), "
                    "so Model D predicted Empty while Model C used sound and CO₂."
                    "</div>"
                )
            elif not is_correct and actual_binary == 0 and float(record["S1_Light"]) > 92 and selected_code == "D":
                extra_note = (
                    "<div style='margin-top:0.4rem; font-size:0.84rem;'>"
                    "<strong>Why this missed:</strong> Elevated light triggered the <code>S1_Light &gt; 92 Lux</code> rule "
                    "even though the room was empty."
                    "</div>"
                )

            d_status_word = "Correct" if d_correct else "Incorrect"
            c_status_word = "Correct" if c_correct else "Incorrect"
            st.markdown(
                f"""
                <div class="reveal-box {box_cls}">
                    <div style="font-weight:800; font-size:1.02rem;">{verdict_text} ({'Model ' + selected_code})</div>
                    <div style="margin-top:0.25rem; font-size:0.92rem;">
                        Actual Recorded Occupancy: <strong>{actual_label}</strong>
                        ({actual_count} {people_text}) at <span class="mono-value">{html.escape(str(record['Time']))}</span>
                    </div>
                    <div style="margin-top:0.3rem; font-size:0.84rem;">
                        <strong>All Sensors (D):</strong> {result_d['label']} ({d_status_word})
                        &nbsp;·&nbsp;
                        <strong>Without Light (C):</strong> {result_c['label']} ({c_status_word})
                    </div>
                    {extra_note}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.caption(
                "Click **Reveal Actual Status** to compare predictions with recorded ground truth. "
                "Try scrubbing across 15:26 (low-light occupied), 17:14 (high-light occupied), and 19:20 (empty) to inspect both models."
            )

    with right_col:
        st.markdown("#### Environmental Sensor Readings")

        temp_vals = [record["S1_Temp"], record["S2_Temp"], record["S3_Temp"], record["S4_Temp"]]
        light_vals = [record["S1_Light"], record["S2_Light"], record["S3_Light"], record["S4_Light"]]
        sound_vals = [record["S1_Sound"], record["S2_Sound"], record["S3_Sound"], record["S4_Sound"]]

        pir6 = int(record["S6_PIR"])
        pir7 = int(record["S7_PIR"])
        motion_status = "Detected" if (pir6 == 1 or pir7 == 1) else "None"

        st.markdown(
            f"""
            <div class="sensor-grid">
                <div class="sensor-card">
                    <div class="sensor-head"><span>🌡️ Temperature</span><span>°C</span></div>
                    <div class="sensor-main">{np.mean(temp_vals):.2f} °C</div>
                    <div class="sensor-sub">S1: {record['S1_Temp']:.2f} · S2: {record['S2_Temp']:.2f} · S3: {record['S3_Temp']:.2f} · S4: {record['S4_Temp']:.2f}</div>
                </div>
                <div class="sensor-card">
                    <div class="sensor-head"><span>💡 Illumination</span><span>Lux</span></div>
                    <div class="sensor-main">{int(record['S1_Light'])} Lux <span style="font-size:0.78rem; color:#64748B;">(S1)</span></div>
                    <div class="sensor-sub">S2: {int(record['S2_Light'])} · S3: {int(record['S3_Light'])} · S4: {int(record['S4_Light'])} Lux</div>
                </div>
                <div class="sensor-card">
                    <div class="sensor-head"><span>🔊 Sound Level</span><span>Volts (ADC)</span></div>
                    <div class="sensor-main">{max(sound_vals):.2f} V <span style="font-size:0.78rem; color:#64748B;">(Peak)</span></div>
                    <div class="sensor-sub">S1: {record['S1_Sound']:.2f} · S2: {record['S2_Sound']:.2f} · S3: {record['S3_Sound']:.2f} · S4: {record['S4_Sound']:.2f} V</div>
                </div>
                <div class="sensor-card">
                    <div class="sensor-head"><span>🫧 CO₂ Concentration</span><span>ppm</span></div>
                    <div class="sensor-main">{int(record['S5_CO2'])} ppm</div>
                    <div class="sensor-sub">25-step CO₂ slope: <span class="mono-value">{record['S5_CO2_Slope']:+.2f}</span> ppm/step</div>
                </div>
                <div class="sensor-card wide">
                    <div class="sensor-head"><span>🚶 Passive Infrared (PIR) Motion</span><span>Binary (0 / 1)</span></div>
                    <div class="sensor-main" style="font-size:1.12rem;">{motion_status}
                        <span style="font-size:0.85rem; font-weight:500; color:#475569; margin-left:0.5rem;">
                            (S6_PIR = {pir6}, S7_PIR = {pir7})
                        </span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Decision Tree Path Explanation
        st.markdown(f"#### Why Did Model {selected_code} Predict This?")
        steps_html = "".join(
            f"<div class='path-step'><strong>Step {i}:</strong> {html.escape(step['text'])}</div>"
            for i, step in enumerate(result["path_steps"], start=1)
        )
        st.markdown(
            steps_html
            + f"<div style='font-size:0.84rem; color:#475569; margin-top:0.25rem;'>"
            f"Reached leaf with <strong>{result['leaf_empty_samples']:,}</strong> Empty and "
            f"<strong>{result['leaf_occupied_samples']:,}</strong> Occupied training samples "
            f"→ <strong>Predicted {pred_label}</strong>."
            f"</div>",
            unsafe_allow_html=True,
        )

        # Side-by-side live comparison between Model D and Model C on this exact reading
        d_color = "#EA580C" if result_d["prediction"] == 1 else "#059669"
        c_color = "#EA580C" if result_c["prediction"] == 1 else "#059669"
        d_cls = "compare-card active-choice" if selected_code == "D" else "compare-card"
        c_cls = "compare-card active-choice" if selected_code == "C" else "compare-card"
        agree_note = (
            "Both models agree on this reading."
            if result_d["prediction"] == result_c["prediction"]
            else "Models disagree on this reading: Model D relies on S1_Light, while Model C uses sound and CO₂."
        )
        st.markdown(
            f"""
            <div style="margin-top:0.65rem;">
                <div style="font-size:0.9rem; font-weight:700; color:#0F2744;">Same-Reading Comparison: All Sensors vs. Without Light Sensors</div>
                <div class="compare-grid">
                    <div class="{d_cls}">
                        <div class="compare-title">Model D: All Sensors (Main)</div>
                        <div class="compare-pred" style="color:{d_color};">Predicted {result_d['label']}</div>
                        <div class="compare-meta">Leaf purity: {result_d['confidence']*100:.1f}% · Jan 10 F1: 54.46%</div>
                    </div>
                    <div class="{c_cls}">
                        <div class="compare-title">Model C: Without Light Sensors</div>
                        <div class="compare-pred" style="color:{c_color};">Predicted {result_c['label']}</div>
                        <div class="compare-meta">Leaf purity: {result_c['confidence']*100:.1f}% · Jan 10 F1: 96.68%</div>
                    </div>
                </div>
                <div style="font-size:0.8rem; color:#475569; margin-bottom:0.4rem;">{agree_note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander(f"Inspect raw sensor inputs used by Model {selected_code} ({len(active_features)} features)"):
            raw_rows = [
                {
                    "Sensor": col,
                    "Description": SENSOR_METADATA[col]["label"],
                    "Value": f"{record[col]:g}",
                    "Unit": SENSOR_METADATA[col]["unit"],
                }
                for col in active_features
            ]
            st.dataframe(pd.DataFrame(raw_rows), hide_index=True, width="stretch")

    # Compact timeline context chart (shows environmental signals across Jan 10 without spoiling labels)
    st.markdown("#### Sensor Timeline Across Unseen Test Date (2018/01/10)")
    fig_timeline = go.Figure()
    fig_timeline.add_trace(
        go.Scatter(
            x=test_df["Time"],
            y=test_df["S1_Light"],
            name="S1_Light (Lux)",
            line=dict(color="#0D9488", width=2),
        )
    )
    fig_timeline.add_trace(
        go.Scatter(
            x=test_df["Time"],
            y=test_df["S5_CO2"],
            name="S5_CO2 (ppm)",
            yaxis="y2",
            line=dict(color="#0F2744", width=1.8, dash="dot"),
        )
    )
    selected_time = str(record["Time"])
    fig_timeline.add_vline(x=selected_time, line_width=2, line_dash="dash", line_color="#EA580C")
    fig_timeline.update_layout(
        height=245,
        margin=dict(l=10, r=10, t=28, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(title="Time on 2018/01/10", nticks=10, gridcolor="#EEF2F7"),
        yaxis=dict(title="S1_Light (Lux)", gridcolor="#EEF2F7"),
        yaxis2=dict(title="S5_CO2 (ppm)", overlaying="y", side="right", showgrid=False),
    )
    st.plotly_chart(fig_timeline, width="stretch")


# ---------------------------------------------------------------------------
# Tab 2: Model Performance & Light-Sensor Experiment
# ---------------------------------------------------------------------------

def render_tab_performance(bundle: dict[str, Any]) -> None:
    audit = bundle["audit"]
    train_df = bundle["train_df"]
    test_df = bundle["test_df"]
    excluded_df = bundle["excluded_df"]
    results_df = bundle["results_df"]
    models = bundle["models"]

    # KPI summary strip
    train_occ = int(train_df["Occupied"].sum())
    train_emp = int((train_df["Occupied"] == 0).sum())
    test_occ = int(test_df["Occupied"].sum())
    test_emp = int((test_df["Occupied"] == 0).sum())
    main_m = models["D"]["metrics"]
    nolight_m = models["C"]["metrics"]

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-tile">
                <div class="kpi-label">Training Set (Dec 22–26, 2017)</div>
                <div class="kpi-val">{len(train_df):,}</div>
                <div class="kpi-note">{train_emp:,} Empty ({train_emp/len(train_df)*100:.1f}%) · {train_occ:,} Occupied</div>
            </div>
            <div class="kpi-tile">
                <div class="kpi-label">Unseen Test Set (Jan 10, 2018)</div>
                <div class="kpi-val">{len(test_df):,}</div>
                <div class="kpi-note">{test_emp:,} Empty ({test_emp/len(test_df)*100:.1f}%) · {test_occ:,} Occupied</div>
            </div>
            <div class="kpi-tile">
                <div class="kpi-label">Model D (All Sensors) F1 / Acc</div>
                <div class="kpi-val">{main_m['f1_score']*100:.1f}% / {main_m['accuracy']*100:.1f}%</div>
                <div class="kpi-note">Balanced Acc: {main_m['balanced_accuracy']*100:.1f}% · Recall: {main_m['recall']*100:.1f}%</div>
            </div>
            <div class="kpi-tile">
                <div class="kpi-label">Model C (No Light) F1 / Acc</div>
                <div class="kpi-val">{nolight_m['f1_score']*100:.1f}% / {nolight_m['accuracy']*100:.1f}%</div>
                <div class="kpi-note">Balanced Acc: {nolight_m['balanced_accuracy']*100:.1f}% · Recall: {nolight_m['recall']*100:.1f}%</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.success(
        "**Key Finding (Jan 10 Unseen Test):** Removing all four light sensors improved F1-score from "
        "**54.46%** (Model D: All Sensors) to **96.68%** (Model C: Without Light Sensors), while Balanced Accuracy "
        "rose from **68.71%** to **98.28%**."
    )
    st.info(
        f"**Chronological Split Integrity:** Models were fitted exclusively on **8,084 December 2017** records "
        f"(2017/12/22–2017/12/26) and tested on **997 unseen records from 2018/01/10** (both classes present). "
        f"**{len(excluded_df):,} records from 2018/01/11** were excluded because all readings on that date are Empty "
        "(no occupied examples), so it cannot evaluate occupied-class recall."
    )

    # Four-model comparison table
    st.markdown("#### Four-Model Comparison on Unseen Test Date (2018/01/10)")
    display_df = results_df.copy()
    for col in ["Accuracy", "Balanced Accuracy", "Precision", "Recall", "F1-Score"]:
        display_df[col] = (display_df[col] * 100).map(lambda v: f"{v:.2f}%")
    st.dataframe(
        display_df[["Model", "Features", "Accuracy", "Balanced Accuracy", "Precision", "Recall", "F1-Score", "TP", "FN", "FP", "TN"]],
        hide_index=True,
        width="stretch",
    )

    # Grouped bar chart of evaluation metrics
    melted = results_df.melt(
        id_vars=["Code", "Model"],
        value_vars=["Accuracy", "Balanced Accuracy", "Precision", "Recall", "F1-Score"],
        var_name="Metric",
        value_name="Score",
    )
    melted["Score_Pct"] = melted["Score"] * 100
    fig_cmp = px.bar(
        melted,
        x="Metric",
        y="Score_Pct",
        color="Code",
        barmode="group",
        color_discrete_map={
            "A": "#94A3B8",
            "B": "#F59E0B",
            "C": "#0D9488",
            "D": "#0F2744",
        },
        labels={"Score_Pct": "Score (%)", "Code": "Model"},
        title="Model A (Baseline) vs. B (Light Only) vs. C (No Light) vs. D (All Sensors)",
    )
    fig_cmp.update_layout(
        height=340,
        yaxis=dict(range=[0, 108], gridcolor="#EEF2F7"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="rgba(0,0,0,0)",
        legend_title_text="Model (A–D)",
    )
    st.plotly_chart(fig_cmp, width="stretch")

    # Confusion Matrix & Feature Importance side-by-side
    cm_col, imp_col = st.columns(2, gap="large")

    with cm_col:
        st.markdown("#### Confusion Matrix (Positive Class = Occupied)")
        selected_cm_code = st.radio(
            "Select model confusion matrix",
            options=["D", "C", "B", "A"],
            format_func=lambda c: models[c]["name"],
            horizontal=False,
        )
        cm = models[selected_cm_code]["metrics"]["confusion_matrix"]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Predicted Empty (0)", "Predicted Occupied (1)"],
                y=["Actual Empty (0)", "Actual Occupied (1)"],
                text=[[f"TN: {cm[0,0]}", f"FP: {cm[0,1]}"], [f"FN: {cm[1,0]}", f"TP: {cm[1,1]}"]],
                texttemplate="%{text}",
                textfont={"size": 15},
                colorscale=[[0, "#F1F5F9"], [1, "#0D9488"]],
                showscale=False,
            )
        )
        fig_cm.update_layout(
            height=300,
            margin=dict(l=10, r=10, t=20, b=10),
            yaxis=dict(autorange="reversed"),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_cm, width="stretch")

    with imp_col:
        st.markdown("#### Feature Importance (Gini Split Contribution)")
        imp_choice = st.radio(
            "Inspect feature importance for",
            options=["Model D (All Sensors)", "Model C (No Light Sensors)"],
            horizontal=True,
        )
        imp_df = (
            bundle["feature_importance_main"]
            if imp_choice.startswith("Model D")
            else bundle["feature_importance_no_light"]
        )
        top_imp = imp_df.head(6).sort_values("Importance", ascending=False).copy()
        top_imp["PctLabel"] = top_imp["Importance"].map(lambda v: f"{v * 100:.1f}%")
        fig_imp = px.bar(
            top_imp,
            x="Importance",
            y="Feature",
            orientation="h",
            color="Group",
            text="PctLabel",
            category_orders={"Feature": top_imp["Feature"].tolist()},
            color_discrete_map={
                "Light": "#F59E0B",
                "Sound": "#0D9488",
                "CO2": "#0F2744",
                "Temperature": "#64748B",
                "Motion": "#0284C7",
            },
        )
        fig_imp.update_traces(textposition="outside")
        fig_imp.update_layout(
            height=300,
            margin=dict(l=10, r=20, t=20, b=10),
            xaxis=dict(title="Normalized Gini Importance", range=[0, 1.16], gridcolor="#EEF2F7"),
            yaxis=dict(title=""),
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_imp, width="stretch")
        st.caption(
            "⚠️ **Careful interpretation:** Feature importance reflects how much each variable reduced Gini impurity "
            "inside the training tree—it **does not establish causation**. In fact, Model D's 99.8% reliance on "
            "`S1_Light` caused brittle generalization on January 10!"
        )

    # Dataset Breakdown by Date
    st.markdown("#### Dataset Size & Class Distribution by Date")
    date_df = audit["date_summary"].copy()
    date_df["Split"] = date_df["Date"].apply(
        lambda d: "Train (Dec 2017)"
        if d.startswith("2017/12")
        else ("Test (Primary)" if d == TEST_DATE else "Excluded (Single Class)")
    )
    st.dataframe(date_df, hide_index=True, width="stretch")

    # Honest Analytical Findings
    st.markdown("#### Honest Observations & Light-Sensor Experiment Analysis")
    st.markdown(
        """
        1. **Does the ML model beat the baseline?** Yes. The majority-class baseline (`DummyClassifier`) always predicts *Empty*, achieving **70.51% accuracy** only because 70.51% of Jan 10 records are empty—while scoring **0.00% F1** and **50.00% balanced accuracy**. Every Decision Tree model beats the baseline on balanced accuracy and F1-score.
        2. **Does one light sensor perform most of the work?** Yes—in December 2017 training data, overhead lighting (`S1_Light > 92 Lux`) separated occupied and empty rows almost perfectly. As a result, **Model D (All Sensors)** placed **99.84% importance** on `S1_Light` and produced identical predictions to **Model B (`S1_Light` only)**: **81.54% accuracy**, **100.00% precision**, **37.41% recall**, and **54.46% F1-score**.
        3. **What happens when all light sensors are removed (Model C)?** Removing all four light sensors **improved F1-score from 54.46% to 96.68%** on January 10 (**97.99% accuracy**, **98.28% balanced accuracy**, **94.48% precision**, **98.98% recall**). Forced to ignore the ceiling light shortcut, Model C relied on `S1_Sound` (80.4%), `S5_CO2_Slope` (11.9%), and `S5_CO2` (4.5%)—signals closely tied to human presence and activity.
        4. **Why did Model D miss 184 occupied readings on Jan 10?** Between **15:25:48 and 17:00:15** on Jan 10, occupancy was recorded while `S1_Light` remained low (**2–10 Lux**), before `S1_Light` rose to **114–149 Lux** from **17:00:46 to 17:56:56**. The dataset confirms low light readings during occupancy in that window, though the exact physical cause (such as ambient window illumination, dimmed lamps, or sensor placement) is unverified. Model D assumed `S1_Light <= 92` meant Empty. Conversely, **if lights remain on in an empty room**, a light-dominated tree would falsely predict *Occupied* (false positive).
        5. **Class imbalance & cross-date drift:** Overall dataset occupancy is **18.77%** (8,228 Empty vs. 1,901 Occupied across 10,129 rows), and Dec 24–26 + Jan 11 have **0 occupied records**. Accuracy alone can look deceptively high on empty-heavy days, which is why balanced accuracy, recall, F1-score, and confusion matrices are essential.
        """
    )


# ---------------------------------------------------------------------------
# Tab 3: About the Project
# ---------------------------------------------------------------------------

def render_tab_about(bundle: dict[str, Any]) -> None:
    col1, col2 = st.columns([1.25, 1.0], gap="large")

    with col1:
        st.markdown("#### Problem Statement & Project Objective")
        st.write(
            "Students frequently walk across campus only to find libraries and study rooms completely full, "
            "while building managers waste energy heating and lighting empty spaces. "
            "**StudySpot AI** demonstrates a privacy-preserving approach to **historical room occupancy detection**: "
            "predicting whether a room was *Empty* or *Occupied* purely from non-intrusive environmental sensors "
            "(temperature, light, sound, CO₂, and PIR motion) without cameras or microphones recording speech."
        )
        st.warning(
            "**Honest Scope Clarification:** This application replays historical sensor logs from the UCI repository. "
            "It **does not** monitor any room in real time, **does not** predict future room availability, "
            "**is not** connected to physical campus sensors, and **has not** been field-validated in university study rooms."
        )

        st.markdown("#### How a Decision Tree Works (In Simple Terms)")
        st.write(
            "A Decision Tree acts like a flowchart of simple yes/no threshold questions. "
            "During training on December 2017 records, Scikit-learn inspects each sensor reading and picks split thresholds "
            "(such as `S1_Light <= 92.00 Lux`) that best separate *Empty* from *Occupied* rows. "
            "Because we cap the tree depth at `max_depth = 4`, every single prediction can be traced step-by-step and explained clearly."
        )

        with st.expander("View exact Decision Tree rules learned by Model D (All Sensors) and Model C (No Light)"):
            st.markdown("**Model D (All Sensors — Main Model)**")
            st.code(bundle["main_tree_rules"], language="text")
            st.markdown("**Model C (No Light Sensors — Robustness Experiment)**")
            st.code(bundle["no_light_tree_rules"], language="text")

    with col2:
        st.markdown("#### Dataset Attribution & License")
        st.markdown(
            """
            - **Dataset:** Room Occupancy Estimation (UCI Machine Learning Repository, ID: 864)
            - **Records & Features:** 10,129 rows, 16 sensor features + Date, Time, and `Room_Occupancy_Count` (0–3 people)
            - **Data Quality Audit:** 0 missing values, 0 exact duplicate rows
            - **Authors:** Adarsh Pal Singh, Vivek Jain, Sachin Chaudhari, Frank Alexander Kraemer, Stefan Werner, and Vishal Garg (*2018 IEEE Globecom Workshops*)
            - **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)
            - **Official URL:** [UCI Room Occupancy Estimation (ID: 864)](https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation)
            """
        )

        st.markdown("#### Technology Stack")
        st.markdown(
            """
            - **Python & Data:** Python, Pandas, NumPy
            - **Machine Learning:** Scikit-learn (`DecisionTreeClassifier`, `DummyClassifier`)
            - **Dashboard & Charts:** Streamlit, Plotly
            - **Reporting & Testing:** ReportLab (PDF report), `pytest` (automated verification)
            """
        )

        st.markdown("#### Limitations & Future Improvements")
        st.markdown(
            """
            - **Shortcut learning on lighting:** Model D over-relies on `S1_Light`, failing when occupied periods occur under low `S1_Light` readings (or if lights stay on in an empty room).
            - **Single-room dataset:** Models trained in one test room may require calibration for different room sizes or climates.
            - **Future work:** Test lightweight ensembles or feature-regularized trees without light dominance, evaluate across multiple buildings, and add sliding-window temporal features safely.
            """
        )


# ---------------------------------------------------------------------------
# Application Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    st.markdown(
        """
        <div class="hero-shell">
            <div>
                <h1 class="hero-title">StudySpot AI</h1>
                <p class="hero-sub">
                    Historical Room Occupancy Detection Using Environmental Sensors &amp; Interpretable Machine Learning
                </p>
            </div>
            <div class="replay-pill">
                <span class="replay-dot"></span>
                Historical Sensor Replay · Offline UCI Benchmark
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        bundle = load_pipeline()
    except (FileNotFoundError, ValueError, AssertionError) as exc:
        st.error(f"Startup Error: {exc}")
        st.stop()

    tab_detect, tab_perf, tab_about = st.tabs(
        ["🏛️ Room Detection", "📊 Model Performance", "📘 About the Project"]
    )

    with tab_detect:
        render_tab_detection(bundle)
    with tab_perf:
        render_tab_performance(bundle)
    with tab_about:
        render_tab_about(bundle)


if __name__ == "__main__":
    main()
