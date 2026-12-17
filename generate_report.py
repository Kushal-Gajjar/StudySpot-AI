"""
StudySpot AI — Academic PDF Report Generator

Generates StudySpot_AI_Project_Report.pdf (4-6 pages) directly from verified
model evaluation results, matplotlib charts, and genuine UI screenshots.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from model import BASE_DIR, TEST_DATE, train_and_evaluate_models

REPORT_PATH = BASE_DIR / "StudySpot_AI_Project_Report.pdf"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"

NAVY = colors.HexColor("#0F2744")
TEAL = colors.HexColor("#0D9488")
TEAL_DARK = colors.HexColor("#0F766E")
LIGHT_BG = colors.HexColor("#F1F5F9")
SOFT_TEAL = colors.HexColor("#ECFDF5")
BORDER_COL = colors.HexColor("#CBD5E1")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")


class NumberedCanvas(canvas.Canvas):
    """Two-pass ReportLab canvas that adds clean academic headers and 'Page X of Y' footers."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(total_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, total_pages: int) -> None:
        page_num = self._pageNumber
        width, height = A4

        self.saveState()
        # Subtle top rule on pages 2+
        if page_num > 1:
            self.setStrokeColor(BORDER_COL)
            self.setLineWidth(0.6)
            self.line(0.65 * inch, height - 0.52 * inch, width - 0.65 * inch, height - 0.52 * inch)
            self.setFont("Helvetica-Bold", 8.5)
            self.setFillColor(NAVY)
            self.drawString(0.65 * inch, height - 0.43 * inch, "StudySpot AI — Room Occupancy Detection Using Machine Learning")
            self.setFont("Helvetica", 8.5)
            self.setFillColor(MUTED)
            self.drawRightString(width - 0.65 * inch, height - 0.43 * inch, "IBM SkillsBuild × BharatCares 2026")

        # Bottom footer on all pages
        self.setStrokeColor(BORDER_COL)
        self.setLineWidth(0.6)
        self.line(0.65 * inch, 0.58 * inch, width - 0.65 * inch, 0.58 * inch)
        self.setFont("Helvetica", 8.5)
        self.setFillColor(MUTED)
        self.drawString(0.65 * inch, 0.40 * inch, "Historical Sensor Replay Prototype · UCI Room Occupancy Estimation (CC BY 4.0)")
        self.setFont("Helvetica-Bold", 8.5)
        self.setFillColor(NAVY)
        self.drawRightString(width - 0.65 * inch, 0.40 * inch, f"Page {page_num} of {total_pages}")
        self.restoreState()


def _create_comparison_chart(bundle: dict[str, Any], out_path: Path) -> Path:
    """Create a crisp 2-panel Matplotlib figure of model metrics and feature importances."""
    results_df = bundle["results_df"]
    imp_d = bundle["feature_importance_main"].head(4)
    imp_c = bundle["feature_importance_no_light"].head(5)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6), dpi=220)

    # Panel 1: Grouped metric comparison
    ax = axes[0]
    metrics = ["Accuracy", "Balanced Accuracy", "Precision", "Recall", "F1-Score"]
    x = np.arange(len(metrics))
    width = 0.19
    palette = {"A": "#94A3B8", "B": "#F59E0B", "C": "#0D9488", "D": "#0F2744"}
    labels = {
        "A": "A: Baseline",
        "B": "B: S1_Light Only",
        "C": "C: No Light",
        "D": "D: All Sensors",
    }

    for idx, code in enumerate(["A", "B", "C", "D"]):
        row = results_df[results_df["Code"] == code].iloc[0]
        vals = [row[m] * 100.0 for m in metrics]
        ax.bar(x + (idx - 1.5) * width, vals, width=width, color=palette[code], label=labels[code])

    ax.set_xticks(x)
    ax.set_xticklabels(["Acc", "Bal Acc", "Prec", "Rec", "F1"], fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Score (%)", fontsize=8.5)
    ax.set_title(
        "Unseen Test Date (2018/01/10) Model Comparison",
        fontsize=9.5,
        fontweight="bold",
        color="#0F2744",
        pad=26,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(
        fontsize=7.4,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
        frameon=True,
        handlelength=1.4,
        columnspacing=0.9,
    )

    # Panel 2: Feature Importance comparison (Model D vs Model C)
    ax2 = axes[1]
    combined_labels = [
        f"D: {r['Feature']}" for _, r in imp_d.iloc[:2].iterrows()
    ] + [
        f"C: {r['Feature']}" for _, r in imp_c.iloc[:4].iterrows()
    ]
    combined_vals = list(imp_d.iloc[:2]["Importance"] * 100.0) + list(imp_c.iloc[:4]["Importance"] * 100.0)
    combined_colors = ["#0F2744", "#0F2744"] + ["#0D9488"] * 4

    y_pos = np.arange(len(combined_labels))
    bars = ax2.barh(y_pos, combined_vals, color=combined_colors, height=0.6)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(combined_labels, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 118)
    ax2.set_xlabel("Gini Split Importance (%)", fontsize=8.5)
    ax2.set_title("Top Feature Importance: Model D vs. Model C", fontsize=9.5, fontweight="bold", color="#0F2744")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, combined_vals):
        ax2.text(val + 2.0, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=7.5)

    plt.tight_layout(pad=1.2)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _scaled_image(img_path: Path, max_width: float, max_height: float) -> Image:
    """Scale an image proportionally to fit within max_width and max_height."""
    with PILImage.open(img_path) as im:
        w_px, h_px = im.size
    aspect = h_px / float(w_px)
    width = max_width
    height = width * aspect
    if height > max_height:
        height = max_height
        width = height / aspect
    return Image(str(img_path), width=width, height=height)


def generate_pdf_report() -> Path:
    bundle = train_and_evaluate_models()

    required_shots = [
        SCREENSHOTS_DIR / "02_empty_detection.png",
        SCREENSHOTS_DIR / "03_occupied_detection.png",
        SCREENSHOTS_DIR / "04_revealed_incorrect_low_light.png",
        SCREENSHOTS_DIR / "04b_model_c_comparison_same_reading.png",
        SCREENSHOTS_DIR / "05_model_performance.png",
        SCREENSHOTS_DIR / "05b_confusion_and_importance.png",
    ]
    for shot in required_shots:
        if not shot.exists():
            raise FileNotFoundError(f"Required real screenshot missing: {shot}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        chart_path = _create_comparison_chart(bundle, Path(tmp_dir) / "model_comparison_summary.png")
        return _build_pdf_document(bundle, chart_path)


def _build_pdf_document(bundle: dict[str, Any], chart_path: Path) -> Path:

    doc = SimpleDocTemplate(
        str(REPORT_PATH),
        pagesize=A4,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.72 * inch,
        title="StudySpot AI — Room Occupancy Detection Using Machine Learning",
    )

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle(
        "HeroTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=19,
        leading=23,
        textColor=colors.white,
        spaceAfter=4,
    )
    s_subtitle = ParagraphStyle(
        "HeroSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#DBEAFE"),
    )
    s_h2 = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12.5,
        leading=16,
        textColor=NAVY,
        spaceBefore=10,
        spaceAfter=4,
    )
    s_body = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13.5,
        textColor=SLATE,
        spaceAfter=5,
    )
    s_caption = ParagraphStyle(
        "Caption",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.4,
        leading=11,
        textColor=MUTED,
        alignment=TA_CENTER,
        spaceBefore=3,
        spaceAfter=7,
    )
    s_callout = ParagraphStyle(
        "Callout",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.2,
        leading=13,
        textColor=NAVY,
    )
    s_cell = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.4,
        leading=11.5,
        textColor=SLATE,
    )
    s_cell_head = ParagraphStyle(
        "TableCellHead",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=11.5,
        textColor=colors.white,
    )

    story: list[Any] = []
    usable_w = A4[0] - 1.3 * inch

    # ------------------------------------------------------------------
    # PAGE 1: Title Banner, Overview, Problem Statement, Objectives, Stack
    # ------------------------------------------------------------------
    banner_data = [
        [
            Paragraph("StudySpot AI", s_title),
        ],
        [
            Paragraph(
                "Room Occupancy Detection Using Machine Learning &amp; Environmental Sensors<br/>"
                "IBM SkillsBuild × BharatCares 3-Week Winter Training Program 2026 · Submission: 22 December 2026",
                s_subtitle,
            ),
        ],
    ]
    banner = Table(banner_data, colWidths=[usable_w])
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("LEFTPADDING", (0, 0), (-1, -1), 16),
                ("RIGHTPADDING", (0, 0), (-1, -1), 16),
                ("TOPPADDING", (0, 0), (0, 0), 14),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 14),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 10))

    story.append(Paragraph("1. Project Overview &amp; Problem Statement", s_h2))
    story.append(
        Paragraph(
            "Students on university campuses frequently lose productive study time walking between libraries and "
            "study rooms to locate free seating, while facility managers expend unnecessary HVAC and lighting energy "
            "on unoccupied rooms. Camera-based occupancy monitoring introduces privacy concerns and higher hardware costs. "
            "<b>StudySpot AI</b> addresses this challenge by using non-intrusive, low-cost environmental sensor readings "
            "(temperature, illumination, sound, CO<sub>2</sub> concentration, and passive infrared motion) to classify whether a room "
            "was <i>Empty</i> or <i>Occupied</i>.",
            s_body,
        )
    )

    scope_box = Table(
        [
            [
                Paragraph(
                    "<b>Scope &amp; Scientific Honesty Notice:</b> StudySpot AI is an offline <b>historical room occupancy detection</b> "
                    "prototype that replays recorded UCI benchmark sensor logs and compares Decision Tree predictions with actual "
                    "recorded labels. It does <b>not</b> monitor a physical room in real time, does <b>not</b> forecast future room "
                    "availability, is <b>not</b> wired to live campus hardware, and has <b>not</b> been field-tested inside university study rooms.",
                    s_callout,
                )
            ]
        ],
        colWidths=[usable_w],
    )
    scope_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFFBEB")),
                ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#F59E0B")),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(scope_box)

    story.append(Paragraph("2. Project Objectives &amp; Practical Applications", s_h2))
    story.append(
        Paragraph(
            "• <b>Binary Historical Classification:</b> Convert recorded occupancy counts into Empty (0 people) vs. Occupied (1+ people).<br/>"
            "• <b>Transparent Evaluation:</b> Evaluate an interpretable Decision Tree on a strictly unseen calendar date, compared fairly against a majority baseline and light-ablation models.<br/>"
            "• <b>Interactive Demonstration:</b> Provide a clean Streamlit dashboard for scrubbing historical timestamps, inspecting sensor readings, tracing exact tree rules, and revealing ground truth on demand.<br/>"
            "• <b>Smart-Building Relevance:</b> With appropriate multi-room calibration, similar pipelines can support university study-space occupancy indicators, library utilization analytics, and demand-controlled ventilation.",
            s_body,
        )
    )

    story.append(Paragraph("3. Technology Stack &amp; Offline Design", s_h2))
    stack_rows = [
        [Paragraph("Component", s_cell_head), Paragraph("Technology Used", s_cell_head), Paragraph("Role in StudySpot AI", s_cell_head)],
        [Paragraph("Language &amp; Data", s_cell), Paragraph("Python 3.15, Pandas, NumPy", s_cell), Paragraph("CSV loading, data audit, chronological splitting, feature validation", s_cell)],
        [Paragraph("Machine Learning", s_cell), Paragraph("Scikit-learn (DecisionTreeClassifier, DummyClassifier)", s_cell), Paragraph("Reproducible shallow trees (max_depth=4) and baseline comparison", s_cell)],
        [Paragraph("Interactive UI", s_cell), Paragraph("Streamlit, Plotly", s_cell), Paragraph("Responsive 3-tab dashboard, dynamic room SVG, interactive charts", s_cell)],
        [Paragraph("Reporting &amp; QA", s_cell), Paragraph("ReportLab, Matplotlib, pytest", s_cell), Paragraph("Automated PDF generation, leakage/edge-case tests, UI verification", s_cell)],
    ]
    stack_tbl = Table(stack_rows, colWidths=[1.35 * inch, 2.35 * inch, usable_w - 3.70 * inch])
    stack_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER_COL),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("PADDING", (0, 0), (-1, -1), 5.5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(stack_tbl)
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PAGE 2: Dataset Audit, Preprocessing, Chronological Evaluation Strategy
    # ------------------------------------------------------------------
    story.append(Paragraph("4. Dataset Description, Source &amp; Quality Audit", s_h2))
    story.append(
        Paragraph(
            "This project uses the real <b>Room Occupancy Estimation</b> dataset from the UCI Machine Learning Repository "
            "(ID: 864), collected by Adarsh Pal Singh, Vivek Jain, Sachin Chaudhari, Frank Alexander Kraemer, Stefan Werner, "
            "and Vishal Garg (<i>IEEE Globecom Workshops, 2018</i>) and shared under the <b>CC BY 4.0</b> license. "
            "Our automated audit of <code>data/Occupancy_Estimation.csv</code> confirmed <b>10,129 rows</b>, <b>19 columns</b>, "
            "<b>0 missing values</b>, and <b>0 duplicate rows</b>. Across the dataset, 8,228 readings (81.23%) are Empty (0 people) "
            "and 1,901 readings (18.77%) are Occupied (459 with 1 person, 748 with 2, and 694 with 3).",
            s_body,
        )
    )

    date_rows = [["Calendar Date", "Records", "Empty (0)", "Occupied (1+)", "Occupied %", "Role in Chronological Split"]]
    for _, r in bundle["audit"]["date_summary"].iterrows():
        d = str(r["Date"])
        role = (
            "Training (Dec 2017)"
            if d.startswith("2017/12")
            else ("Unseen Test Set" if d == TEST_DATE else "Excluded (100% Empty)")
        )
        date_rows.append([d, f"{int(r['records']):,}", f"{int(r['empty']):,}", f"{int(r['occupied']):,}", f"{r['occupied_pct']:.2f}%", role])

    date_tbl = Table(date_rows, colWidths=[1.15 * inch, 0.8 * inch, 0.85 * inch, 0.95 * inch, 0.9 * inch, usable_w - 4.65 * inch])
    date_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.4),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER_COL),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("PADDING", (0, 0), (-1, -1), 5),
                ("ALIGN", (1, 1), (4, -1), "RIGHT"),
            ]
        )
    )
    story.append(date_tbl)
    story.append(Spacer(1, 8))

    story.append(Paragraph("5. Preprocessing, Leakage Prevention &amp; Chronological Splitting", s_h2))
    story.append(
        Paragraph(
            "• <b>Target Encoding:</b> <code>Room_Occupancy_Count</code> was mapped to a binary target: 0 → Empty (0) and ≥1 → Occupied (1).<br/>"
            "• <b>Leakage Exclusion:</b> <code>Date</code>, <code>Time</code>, <code>Room_Occupancy_Count</code>, and <code>Occupied</code> were strictly excluded from all feature matrices. We also audited the derived <code>S5_CO2_Slope</code> column and confirmed it is a strictly backward-looking 25-sample linear regression slope (using no future readings or labels).<br/>"
            "• <b>Why Date-Based Splitting Matters:</b> Consecutive sensor rows (~30 seconds apart) are strongly autocorrelated. Random row splitting leaks near-identical neighbor readings into the test set and artificially inflates accuracy. Instead, we trained exclusively on <b>8,084 December 2017 records</b> and tested on <b>997 unseen records from 2018/01/10</b> (703 Empty, 294 Occupied).<br/>"
            "• <b>Why 2018/01/11 Was Excluded:</b> All 1,048 records on 2018/01/11 are Empty (no occupied examples), so it cannot evaluate occupied-class recall.",
            s_body,
        )
    )

    story.append(Paragraph("6. Interpretable Model Design", s_h2))
    story.append(
        Paragraph(
            "We chose a shallow <code>DecisionTreeClassifier(max_depth=4, random_state=42)</code> because its threshold rules "
            "can be inspected directly by students and building operators without black-box opacity. Four models were trained "
            "strictly on December 2017 data and compared on the exact same 997 unseen records from 2018/01/10: "
            "<b>Model A</b> (majority-class <code>DummyClassifier</code>), <b>Model B</b> (<code>S1_Light</code> only), "
            "<b>Model C</b> (12 non-light sensors: Temperature, Sound, CO<sub>2</sub>, PIR Motion), and <b>Model D</b> (all 16 sensors).",
            s_body,
        )
    )
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PAGE 3: Model Comparison Table, Charts, and Light-Sensor Findings
    # ------------------------------------------------------------------
    story.append(Paragraph("7. Experimental Results on Unseen Test Date (2018/01/10)", s_h2))
    res_rows = [["Model", "Feat.", "Accuracy", "Bal. Acc", "Precision", "Recall", "F1-Score", "TP / FN / FP / TN"]]
    for _, r in bundle["results_df"].iterrows():
        res_rows.append(
            [
                r["Model"],
                str(int(r["Features"])),
                f"{r['Accuracy']*100:.2f}%",
                f"{r['Balanced Accuracy']*100:.2f}%",
                f"{r['Precision']*100:.2f}%",
                f"{r['Recall']*100:.2f}%",
                f"{r['F1-Score']*100:.2f}%",
                f"{int(r['TP'])} / {int(r['FN'])} / {int(r['FP'])} / {int(r['TN'])}",
            ]
        )

    res_tbl = Table(
        res_rows,
        colWidths=[2.25 * inch, 0.42 * inch, 0.68 * inch, 0.66 * inch, 0.68 * inch, 0.62 * inch, 0.68 * inch, usable_w - 5.99 * inch],
    )
    res_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.0),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER_COL),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("PADDING", (0, 0), (-1, -1), 5),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ("BACKGROUND", (0, 3), (-1, 3), SOFT_TEAL),
            ]
        )
    )
    story.append(res_tbl)
    story.append(Spacer(1, 8))

    story.append(_scaled_image(chart_path, max_width=usable_w, max_height=2.65 * inch))
    story.append(Paragraph("Figure 1: Four-model unseen-date evaluation metrics (left) and Gini feature importances for Model D vs. Model C (right).", s_caption))

    story.append(Paragraph("8. Key Findings &amp; Explanation of the Light-Sensor Experiment", s_h2))
    story.append(
        Paragraph(
            "• <b>Baseline Comparison:</b> Because 70.51% of January 10 readings are Empty, Model A (always Empty) achieves 70.51% raw accuracy despite 0.00% Occupied recall and 50.00% balanced accuracy. All Decision Tree models beat the baseline.<br/>"
            "• <b>Single-Light Dominance in Model D:</b> In December 2017 training data, overhead lighting (<code>S1_Light &gt; 92.00 Lux</code>) separated empty and occupied rows almost perfectly. Consequently, Model D assigned <b>99.84% Gini importance</b> to <code>S1_Light</code> and produced identical test predictions to Model B (<code>S1_Light</code> only): 81.54% accuracy, 37.41% recall, and 54.46% F1-score.<br/>"
            "• <b>Key Finding — Removing Light Sensors Improved F1-Score from 54.46% to 96.68%:</b> Between <b>15:25:48 and 17:00:15</b> on January 10, occupancy was recorded while <code>S1_Light</code> stayed low (<b>2–10 Lux</b>), before rising to <b>114–149 Lux</b> from 17:00:46 to 17:56:56. The dataset confirms low light readings during occupancy in that window, though the exact physical cause is unverified. Model D missed all 184 low-light occupied readings. Forced to rely on non-light signals, <b>Model C achieved 97.99% accuracy and 96.68% F1-score</b> using <code>S1_Sound</code> (80.4%), <code>S5_CO2_Slope</code> (11.9%), and <code>S5_CO2</code> (4.5%).<br/>"
            "• <b>Feature Importance ≠ Causation:</b> Model D's 99.8% importance on <code>S1_Light</code> reflected training correlation rather than physical necessity. Similarly, if overhead lights stayed on in an empty room, a light-dominated tree would trigger false-positive Occupied alerts.",
            s_body,
        )
    )
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PAGE 4: Real Application Screenshots — Empty & Occupied Detection
    # ------------------------------------------------------------------
    story.append(Paragraph("9. Live Application Screenshots — Room Detection &amp; Reveal", s_h2))
    story.append(
        Paragraph(
            "Screenshots below were captured directly from the running StudySpot AI Streamlit application replaying unseen "
            "records from 2018/01/10.",
            s_body,
        )
    )

    shot_empty = SCREENSHOTS_DIR / "02_empty_detection.png"
    shot_occ = SCREENSHOTS_DIR / "03_occupied_detection.png"
    shot_miss = SCREENSHOTS_DIR / "04_revealed_incorrect_low_light.png"
    shot_comp = SCREENSHOTS_DIR / "04b_model_c_comparison_same_reading.png"

    story.append(_scaled_image(shot_empty, max_width=usable_w * 0.94, max_height=3.95 * inch))
    story.append(Paragraph("Figure 2: Empty room detection at 19:17:06 (Reading #449) with Revealed Actual Status confirming Empty (0 people).", s_caption))

    story.append(_scaled_image(shot_occ, max_width=usable_w * 0.94, max_height=3.95 * inch))
    story.append(Paragraph("Figure 3: Occupied room detection at 17:14:03 (Reading #210) showing illuminated pendant, occupant cue, and same-reading comparison.", s_caption))
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PAGE 5: Live Application Screenshots — Model D vs. Model C on Low-Light Reading
    # ------------------------------------------------------------------
    story.append(Paragraph("10. Same-Reading Comparison — Low-Light Occupied Case (Reading #2)", s_h2))
    story.append(_scaled_image(shot_miss, max_width=usable_w * 0.94, max_height=3.95 * inch))
    story.append(Paragraph("Figure 4: Model D (All Sensors) at 15:26:19 (Reading #2) — predicts Empty due to S1_Light = 10 Lux, missing Occupied (3 people).", s_caption))

    story.append(_scaled_image(shot_comp, max_width=usable_w * 0.94, max_height=3.95 * inch))
    story.append(Paragraph("Figure 5: Model C (Without Light Sensors) on the same Reading #2 — predicts Occupied correctly using S1_Sound and CO<sub>2</sub>.", s_caption))
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PAGE 6: Performance Dashboard Screenshots, Limitations, Conclusion, References
    # ------------------------------------------------------------------
    story.append(Paragraph("11. Model Performance Dashboard Screenshots", s_h2))
    shot_perf = SCREENSHOTS_DIR / "05_model_performance.png"
    shot_perf2 = SCREENSHOTS_DIR / "05b_confusion_and_importance.png"

    perf_pair = Table(
        [
            [
                _scaled_image(shot_perf, max_width=usable_w * 0.49, max_height=2.85 * inch),
                _scaled_image(shot_perf2, max_width=usable_w * 0.49, max_height=2.85 * inch),
            ],
            [
                Paragraph("Figure 6a: Dataset KPIs and 4-model comparison table.", s_caption),
                Paragraph("Figure 6b: Confusion matrix (Model D) &amp; Model C feature importance.", s_caption),
            ],
        ],
        colWidths=[usable_w * 0.5, usable_w * 0.5],
    )
    perf_pair.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("ALIGN", (0, 0), (-1, -1), "CENTER")]))
    story.append(perf_pair)
    story.append(Spacer(1, 6))

    story.append(Paragraph("12. Limitations, Conclusion &amp; Future Scope", s_h2))
    story.append(
        Paragraph(
            "<b>Limitations:</b> (1) Data were recorded in a single experimental room over 7 days (18.77% occupied overall), so thresholds may not transfer directly to larger lecture halls or libraries without local calibration. (2) Unconstrained trees greedily latch onto ceiling lighting (<code>S1_Light</code>), causing errors when occupied periods have low light readings or when lights remain on in empty rooms. (3) Performance shifts across dates due to changing environmental conditions, seating counts, and lighting behavior.<br/><br/>"
            "<b>Conclusion:</b> StudySpot AI demonstrates a complete, scientifically honest ML pipeline for historical room occupancy detection. Through strict chronological date-based evaluation and controlled ablation, the project reveals why relying solely on accuracy or raw all-sensor Gini importance can hide brittle shortcut learning—and shows that acoustic and CO<sub>2</sub> signals provide far more robust occupancy detection across lighting conditions.<br/><br/>"
            "<b>Future Scope:</b> Drop or regularize brittle lighting splits, evaluate multi-room datasets, test lightweight Random Forests with bounded complexity, and safely compute window-reset temporal trends per calendar day.",
            s_body,
        )
    )

    story.append(Paragraph("13. References", s_h2))
    story.append(
        Paragraph(
            "1. Singh, A. P., Jain, V., Chaudhari, S., Kraemer, F. A., Werner, S., &amp; Garg, V. (2018). "
            "<i>Machine Learning-Based Occupancy Estimation Using Multivariate Sensor Nodes</i>. IEEE Globecom Workshops (GC Wkshps).<br/>"
            "2. UCI Machine Learning Repository: <i>Room Occupancy Estimation Data Set (ID: 864)</i>, CC BY 4.0. "
            "https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation<br/>"
            "3. Pedregosa, F. et al. (2011). <i>Scikit-learn: Machine Learning in Python</i>. JMLR 12, pp. 2825–2830.<br/>"
            "4. Streamlit Inc. <i>Streamlit Documentation</i> &amp; ReportLab Open Source PDF Toolkit.",
            s_body,
        )
    )

    doc.build(story, canvasmaker=NumberedCanvas)
    return REPORT_PATH


if __name__ == "__main__":
    out = generate_pdf_report()
    print(f"Generated PDF report at: {out}")
