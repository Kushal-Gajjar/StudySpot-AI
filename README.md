# StudySpot AI — Room Occupancy Detection Using Machine Learning

> **Program:** IBM SkillsBuild × BharatCares 3-Week Winter Training Program 2026  
> **Scope Notice:** StudySpot AI is an offline **historical room occupancy detection** prototype. It replays recorded environmental sensor logs from the UCI Room Occupancy Estimation dataset and compares Decision Tree predictions against recorded labels. It does **not** monitor physical rooms in real time, predict future availability, connect to live campus hardware, or claim field validation in university study rooms.

---

## Project Overview

Finding an available study room on campus wastes student time, while heating and lighting empty rooms wastes building energy. Camera-based occupancy tracking raises privacy concerns and increases hardware cost. **StudySpot AI** explores a privacy-preserving alternative: detecting whether a room was **Empty** (`0` people) or **Occupied** (`1+` people) from non-intrusive environmental sensors (**temperature, illumination, sound, CO₂, and PIR motion**).

The project emphasizes **scientific honesty and explainability**:
- Uses a shallow, transparent **Decision Tree Classifier** (`max_depth=4`, `random_state=42`) so every prediction can be traced rule by rule.
- Evaluates chronologically by calendar date (**December 2017 training**, **10 January 2018 unseen test**) to eliminate time-series leakage.
- Compares four models fairly on the exact same test records, uncovering how ceiling light sensors create shortcut learning during training and why removing light sensors improved F1-score from **54.46% to 96.68%** on January 10.

---

## Key Features

- **Historical Sensor Replay (`Room Detection` tab):**
  - Displays unseen test date `2018/01/10` (`997` chronological readings from `15:25:48` to `23:59:58`).
  - Interactive time slider + **Previous / Next** controls with sensor timeline context.
  - **Same-reading model comparison:** Compare **Model D (All Sensors)** and **Model C (Without Light Sensors)** side by side on any recorded timestamp, and toggle which model drives the room view and Decision Tree explanation.
  - Dynamic architectural study-room SVG illustration reflecting predicted occupancy, ceiling light state, sound, CO₂, temperature, and motion.
  - Five formatted sensor cards with verified physical units (`°C`, `Lux`, `V`, `ppm`, `0/1`) plus an expandable raw 16-sensor table.
  - **Reveal Actual Status** button to compare the prediction with recorded occupancy (automatically resets whenever the selected reading changes).
  - Step-by-step Decision Tree path explanation for every single reading.
- **Honest Model Evaluation (`Model Performance` tab):**
  - Dataset audit, date-by-date class breakdown, and chronological split verification.
  - Side-by-side comparison table and grouped bar chart for Models A, B, C, and D.
  - Interactive confusion matrix and Gini feature importance charts (with explicit correlation vs. causation guidance).
- **Documentation & PDF Report:**
  - Clean 5-page academic report (`StudySpot_AI_Project_Report.pdf`) with embedded charts and genuine UI screenshots.
  - Student viva preparation guide (`EVALUATION_GUIDE.md`).

---

## Real Application Screenshots

### Room Detection — Empty & Occupied Predictions
| Empty Room Detection (`19:17:06`) | Occupied Room Detection (`17:14:03`) |
| :---: | :---: |
| ![Empty Room Detection](screenshots/02_empty_detection.png) | ![Occupied Room Detection](screenshots/03_occupied_detection.png) |

### Honest Failure Demonstration & Model Performance Dashboard
| Low-Light Occupied Missed by Model D (`15:26:19`) | Model Comparison Dashboard |
| :---: | :---: |
| ![Low-Light Occupied Comparison](screenshots/04_revealed_incorrect_low_light.png) | ![Model Performance Dashboard](screenshots/05_model_performance.png) |

---

## Dataset Source & Attribution

- **Dataset:** Room Occupancy Estimation Data Set (UCI Machine Learning Repository, ID: `864`)
- **Direct Archive:** https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation
- **Authors:** Adarsh Pal Singh, Vivek Jain, Sachin Chaudhari, Frank Alexander Kraemer, Stefan Werner, and Vishal Garg (*IEEE Globecom Workshops, 2018*)
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)
- **Verified Local File:** `data/Occupancy_Estimation.csv` (`10,129` rows, `19` columns, `0` missing values, `0` duplicate rows)

### Chronological Split Summary
- **Training Set (Dec 22–26, 2017):** `8,084` rows (`6,477` Empty, `1,607` Occupied)
- **Unseen Test Set (Jan 10, 2018):** `997` rows (`703` Empty, `294` Occupied — both classes present)
- **Excluded Date (Jan 11, 2018):** `1,048` rows (`1,048` Empty, `0` Occupied — excluded because it contains no occupied examples, so it cannot evaluate occupied-class recall)

---

## Actual Evaluation Results (Unseen Date: `2018/01/10`)

Positive class = **Occupied (`1+` people)**, `max_depth=4`, `random_state=42`.

| Model | Features | Accuracy | Balanced Acc. | Precision | Recall | F1-Score | TP / FN / FP / TN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A:** Majority-Class Baseline (`DummyClassifier`) | 16 | 70.51% | 50.00% | 0.00% | 0.00% | 0.00% | 0 / 294 / 0 / 703 |
| **B:** Decision Tree (`S1_Light` Only) | 1 | 81.54% | 68.71% | 100.00% | 37.41% | 54.46% | 110 / 184 / 0 / 703 |
| **C:** Decision Tree (No Light Sensors) | 12 | **97.99%** | **98.28%** | 94.48% | **98.98%** | **96.68%** | 291 / 3 / 17 / 686 |
| **D:** Decision Tree (All Sensors — Main) | 16 | 81.54% | 68.71% | 100.00% | 37.41% | 54.46% | 110 / 184 / 0 / 703 |

**Key Finding (54.46% → 96.68% F1-Score):** Removing all four light sensors improved the Decision Tree's unseen-date F1-score from **54.46%** (Model D: All Sensors) to **96.68%** (Model C: Without Light Sensors) on January 10, 2018. In December 2017 training data, overhead lighting (`S1_Light > 92 Lux`) separated occupied and empty rows almost perfectly, causing Model D to rely **99.84%** on `S1_Light` and behave identically to Model B. On January 10 between `15:25:48` and `17:00:15`, occupancy was recorded while `S1_Light` remained low (`2–10 Lux`; exact physical cause unverified in the dataset) before rising to `114–149 Lux` (`17:00:46–17:56:56`), causing Model D to miss 184 occupied readings. Removing light sensors forced **Model C** to rely on acoustic (`S1_Sound`: 80.4%) and CO₂ (`S5_CO2_Slope`: 11.9%, `S5_CO2`: 4.5%) patterns.

---

## Technology Stack

- **Python** (tested on Python 3.15; compatible with Python 3.12+)
- **Pandas & NumPy** — data loading, validation, and date-based splitting
- **Scikit-learn** — `DecisionTreeClassifier`, `DummyClassifier`, evaluation metrics
- **Streamlit & Plotly** — interactive UI dashboard and charts
- **ReportLab & Matplotlib** — automated academic PDF report generation
- **pytest** — automated leakage, split, metric, and error-handling tests

---

## Installation & Running on Windows

```powershell
# 1. Clone or open the StudySpot-AI folder
cd StudySpot-AI

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the Streamlit dashboard
python -m streamlit run app.py
```

Optional verification commands:
```powershell
# Run ML pipeline summary in terminal
python model.py

# Run automated pytest verification suite
python -m pytest -v

# Regenerate the PDF report
python generate_report.py
```

---

## Project Structure

```text
StudySpot-AI/
├── .streamlit/
│   └── config.toml                 # Clean light theme configuration
├── data/
│   └── Occupancy_Estimation.csv    # Real UCI dataset (10,129 rows)
├── screenshots/                    # Real screenshots captured from running app
├── tests/
│   └── test_studyspot.py           # Automated tests (splits, leakage, inputs, metrics)
├── app.py                          # Streamlit 3-tab dashboard & SVG room illustration
├── model.py                        # Dataset audit, chronological split & ML pipeline
├── generate_report.py              # ReportLab PDF report builder
├── requirements.txt                # Tested Python dependencies
├── StudySpot_AI_Project_Report.pdf # 5-page academic report
├── EVALUATION_GUIDE.md             # Beginner-friendly viva & demo guide
├── README.md
└── .gitignore
```

---

## Limitations & Future Scope

- **Single-Room Benchmark:** All readings come from one test room over seven days; thresholds require recalibration for larger libraries or lecture halls.
- **Lighting Shortcut Fragility:** Unregularized trees latch onto `S1_Light`, failing when occupancy occurs under low `S1_Light` readings (false negatives) and when lights remain on in empty rooms (false positives).
- **Future Work:** Evaluate regularized/light-excluded ensembles (`Model C` style), incorporate multi-room training data, and safely compute per-day reset temporal features.
