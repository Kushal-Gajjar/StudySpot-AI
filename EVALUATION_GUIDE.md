# StudySpot AI — Student Evaluation & Viva Preparation Guide

This guide explains every part of **StudySpot AI** in plain English so you can confidently demonstrate the app and answer evaluator questions without memorizing jargon.

---

## 1. 30-Second Project Introduction

> "Hello everyone. My project is **StudySpot AI**, a machine learning prototype for **historical room occupancy detection**. Using real environmental sensor data from the UCI repository—temperature, light, sound, CO₂, and motion—it detects whether a room was **Empty** or **Occupied** without using privacy-invasive cameras. To keep evaluation scientifically honest, I trained a small Decision Tree strictly on December 2017 records and tested it on an unseen day in January 2018. One of my key findings is that removing light sensors improved the Decision Tree's F1-score from **54.46% to 96.68%** on January 10, because the dataset contains occupied periods with low light readings where sound and CO₂ remain informative."

---

## 2. Two-Minute Live Demonstration Script

1. **Open Tab 1 (`Room Detection`) [20 sec]:**
   - Point to the top badge: *"Notice the label **Historical Sensor Replay**—this does not monitor a live room; it replays recorded readings from the unseen test date `2018/01/10`."*
   - Show the **Time Slider**, **Previous / Next** buttons, **Sensor Cards**, and the **Room Illustration** on the left.
2. **Demonstrate a Correct Empty Detection [25 sec]:**
   - Scrub the time slider to around **`19:17:06` (Reading #449)**.
   - Point out: `S1_Light = 0 Lux`, quiet sound (`0.09 V` peak), no PIR motion → green **Predicted Empty** banner.
   - Read the tree explanation: `S1_Light <= 92.00 Lux` and `S2_Temp <= 27.38 °C`.
   - Click **Reveal Actual Status** → confirms **Prediction Correct (Empty, 0 people)**.
3. **Demonstrate a Correct Occupied Detection [25 sec]:**
   - Scrub back to **`17:14:03` (Reading ~210)**.
   - Notice the room illustration lights up and shows a person at the desk (`S1_Light = 146 Lux`, `CO₂ = 815 ppm`, PIR motion active) → orange **Predicted Occupied**.
   - Click **Reveal Actual Status** → confirms **Prediction Correct (Occupied, 2 people)**.
4. **Compare All Sensors vs. Without Light Sensors on an Honest Failure Case [25 sec]:**
   - Scrub near the start (`15:26:19`, Reading #2).
   - Model D (All Sensors) predicts **Empty** because `S1_Light = 10 Lux <= 92.00 Lux`, while peak sound (`0.40 V` at S3) and PIR motion (`S7_PIR = 1`) are active.
   - Point out the **Same-Reading Comparison** box right below: **Model C (Without Light Sensors)** already predicts **Occupied** (`94.5%` leaf purity)! Toggle the active model radio to Model C to show its sound + CO₂ decision path.
   - Click **Reveal Actual Status** → confirms **Actual: Occupied (3 people)** (Model D: Incorrect · Model C: Correct). Explain: *"The dataset confirms low light readings (`2–10 Lux`) during occupied periods from `15:25:48` to `17:00:15`, though the exact physical cause is unverified—so relying on light fails while sound and CO₂ succeed."*
5. **Switch to Tab 2 (`Model Performance`) & Tab 3 (`About`) [25 sec]:**
   - Show the 4-model comparison table: highlight how **Model D (All Sensors)** tied **Model B (`S1_Light` only)** at `81.54%` accuracy / `54.46%` F1, while **Model C (No Light Sensors)** jumped to **`97.99%` accuracy / `96.68%` F1** using Sound + CO₂.
   - Briefly show Tab 3 (`About the Project`) with the UCI CC BY 4.0 attribution and limitations.

---

## 3. Explanation of Each Python File

| File | Purpose |
| :--- | :--- |
| [`model.py`](model.py) | Loads and audits the CSV, converts `Room_Occupancy_Count` to binary `Occupied`, splits strictly by calendar date, trains Models A–D, calculates metrics, and traces single-record decision paths. |
| [`app.py`](app.py) | Builds the 3-tab Streamlit UI, custom navy/teal CSS, dynamic SVG room illustration, interactive time slider, Reveal button with automatic reset, and Plotly charts. |
| [`generate_report.py`](generate_report.py) | Generates `StudySpot_AI_Project_Report.pdf` using ReportLab, embedding live metrics, a Matplotlib summary chart, and real UI screenshots. |
| [`tests/test_studyspot.py`](tests/test_studyspot.py) | Automated `pytest` suite verifying dataset counts, zero date overlap, zero target leakage, model comparisons, and error handling on invalid inputs. |

---

## 4. Important Functions & Code Sections Explained

### In `model.py`
- **`load_dataset(csv_path)`**: Checks that `data/Occupancy_Estimation.csv` exists, verifies all 19 columns are present and numeric (no NaN or infinite values), and creates `Occupied = (Room_Occupancy_Count >= 1).astype(int)`.
- **`audit_dataset(df)`**: Counts total rows (`10,129`), missing values (`0`), duplicates (`0`), and per-date occupancy breakdown.
- **`split_by_date(df)`**: Separates `2017/12/*` (`8,084` training rows), `2018/01/10` (`997` test rows), and `2018/01/11` (`1,048` excluded rows). Explicitly asserts `train_dates` and `test_dates` have zero overlap and that the test date contains both Empty (`0`) and Occupied (`1`) classes.
- **`get_feature_sets(df)`**: Builds three leakage-free feature lists (`all_sensors` = 16, `light_only` = `["S1_Light"]`, `no_light` = 12) while strictly excluding `Date`, `Time`, `Room_Occupancy_Count`, and `Occupied`.
- **`train_and_evaluate_models()`**: Fits Models A, B, C, and D **only** on December 2017 training data, evaluates all four on `2018/01/10`, and returns metrics, confusion matrices, and feature importances.
- **`predict_single_record(model, feature_columns, record)`**: Validates inputs (rejecting missing fields, `NaN`, or text strings), runs prediction, and walks `model.decision_path()` + `model.tree_` to generate plain-English rules like `S1_Light (Node 1 Light) = 10 Lux <= 92.00 Lux`.

### In `app.py`
- **`load_pipeline()`**: Uses `@st.cache_resource` so the dataset and models load once and stay snappy when moving the slider.
- **`render_room_svg(record, prediction_label)`**: Builds an architectural vector SVG room (window, pendant lamp, desk, occupant silhouette, and sensor badges) and embeds it as a clean data-URI image.
- **`render_tab_detection()`**: Manages `st.session_state.record_idx`, `st.session_state.revealed_idx`, and the **Model D vs. Model C** comparison selector. Whenever the slider or Previous/Next buttons move, `revealed_idx` resets to `None` so the ground-truth answer never carries over to the next reading.

---

## 5. How a Decision Tree Works (Everyday Example)

Imagine deciding whether to carry an umbrella before leaving home:
1. *Is it raining right now?* → If yes, take an umbrella.
2. *If no, are the clouds dark gray?* → If yes, take an umbrella; otherwise, leave it.

A **Decision Tree Classifier** works the exact same way! During training, it searches through sensor measurements (`S1_Light`, `S1_Sound`, `S5_CO2`, etc.) and picks simple threshold questions (`S1_Light <= 92.00 Lux`) that split Empty rows from Occupied rows as cleanly as possible. Setting `max_depth=4` limits the tree to at most 4 questions deep so humans can easily read every decision.

---

## 6. Key Methodological Concepts (For Viva)

- **Why this dataset & algorithm?**
  The UCI Room Occupancy Estimation dataset (`10,129` rows, 16 real sensors, 0 missing values, CC BY 4.0) is clean, well-documented, and realistic. A shallow Decision Tree runs in milliseconds on any CPU laptop and lets us explain *every single prediction* during evaluation.
- **Why is date-based testing important?**
  Sensor rows are recorded ~30 seconds apart. If you split rows randomly, the reading at `17:14:03` could land in training while `17:14:33` lands in testing—virtually identical numbers! Splitting by complete calendar days forces the model to generalize to a truly unseen day (`2018/01/10`), just like real deployment.
- **Why exclude `2018/01/11`?**
  All `1,048` readings on January 11 are Empty (no occupied examples), so it cannot evaluate occupied-class recall.
- **Why is a baseline (`DummyClassifier`) necessary?**
  On January 10, `70.51%` of readings are Empty. A "dumb" model that always guesses Empty gets `70.51%` accuracy without learning anything! Comparing against `DummyClassifier` proves our ML models actually learn occupancy patterns rather than exploiting class imbalance.
- **Metrics Explained (Positive Class = Occupied):**
  - **Accuracy:** Overall percentage of correct predictions (`(TP + TN) / Total`). Can be misleading when Empty dominates.
  - **Balanced Accuracy:** Average of Empty recall and Occupied recall (`0.5 * (TN/(TN+FP) + TP/(TP+FN))`). Treats both classes equally regardless of imbalance.
  - **Precision:** Out of all times the model predicted *Occupied*, how often was someone actually there? (`TP / (TP + FP)`). Model D got `100%` (zero false alarms).
  - **Recall:** Out of all times someone was actually in the room, how many did the model catch? (`TP / (TP + FN)`). Model D got only `37.41%` because it missed the 184 low-light occupied readings (`15:25:48–17:00:15`).
  - **F1-Score:** Harmonic mean of Precision and Recall (`2 * P * R / (P + R)`). Penalizes extreme trade-offs (Model D: `54.46%` vs. Model C: `96.68%`).
  - **Confusion Matrix:** 2×2 table showing True Negatives (`TN=703`), False Positives (`FP=0`), False Negatives (`FN=184`), and True Positives (`TP=110`) for Model D.

---

## 7. What the Light-Sensor Experiment Demonstrated

- **Model B (`S1_Light` only)** and **Model D (All 16 Sensors)** gave the **exact same test score** (`81.54%` accuracy, `54.46%` F1). Why? Because during December training, lights were almost always ON when occupied and OFF when empty, so the Decision Tree put **99.84% of its decision weight on `S1_Light`** and stopped growing early!
- **Model C (No Light Sensors)** removed all four light columns (`S1_Light`–`S4_Light`). Unable to use the ceiling-light shortcut, the tree learned genuine human presence signals: **sound (`S1_Sound`: 80.4%)**, **CO₂ trend (`S5_CO2_Slope`: 11.9%)**, and **CO₂ level (`S5_CO2`: 4.5%)**—jumping to **97.99% accuracy** and **96.68% F1-score**!
- **Lesson:** High feature importance in training does **not** prove causation or robustness.

---

## 8. Honest Limitations

1. **Historical replay only:** Not connected to live campus hardware and does not forecast future availability.
2. **Single-room data:** Recorded in one experimental room over 7 days; different rooms need local calibration.
3. **Shortcut learning on light:** Model D fails when occupied periods have low `S1_Light` readings (`<= 92.00 Lux`) and would misfire if lights remained on in an empty room.
4. **Class imbalance & date drift:** Only 18.77% of all rows are Occupied, and occupancy varies sharply across days (holiday dates Dec 24–26 and Jan 11 are 100% Empty).

---

## 9. 18 Likely Viva Questions & Simple Answers

1. **Q: What problem does StudySpot AI solve?**  
   A: It detects whether a room was empty or occupied from environmental sensor readings without using cameras, supporting campus study-space tracking and smart-building energy efficiency.
2. **Q: Is this monitoring a real room right now?**  
   A: No. It is a historical sensor replay prototype tested offline on the UCI Room Occupancy Estimation dataset.
3. **Q: Why did you convert `Room_Occupancy_Count` (0–3) into binary Empty vs. Occupied?**  
   A: For a clean, reliable student prototype, knowing whether a room is free (`0`) or taken (`1+`) is the primary question, and binary classification simplifies evaluation metrics and threshold interpretation.
4. **Q: What features are used, and did you exclude anything to avoid leakage?**  
   A: Only the 16 sensor readings (temperature, light, sound, CO₂, CO₂ slope, PIR motion). I strictly excluded `Date`, `Time`, `Room_Occupancy_Count`, and the binary target `Occupied`.
5. **Q: Is `S5_CO2_Slope` safe from future data leakage?**  
   A: Yes. I audited it in Python and verified it is an exact 25-sample backward-looking slope over past CO₂ readings, using zero future data or target labels.
6. **Q: Why didn't you use `train_test_split(..., shuffle=True)`?**  
   A: Sensor readings are taken ~30 seconds apart. Random shuffling puts nearly identical adjacent rows in both train and test sets, inflating accuracy dishonestly.
7. **Q: Why did you train on December 2017 and test on January 10, 2018?**  
   A: That gives a clean chronological split (`8,084` train rows, `997` unseen test rows) where the test day contains both Empty (`703`) and Occupied (`294`) classes.
8. **Q: Why was January 11, 2018 (`1,048` rows) excluded from testing?**  
   A: All `1,048` readings on January 11 are Empty (no occupied examples), so it cannot evaluate occupied-class recall.
9. **Q: Why choose a Decision Tree instead of a neural network?**  
   A: Decision Trees run instantaneously without a GPU, handle small tabular datasets well, and let us show the exact human-readable rules behind every prediction.
10. **Q: Why limit `max_depth=4` and set `random_state=42`?**  
    A: Limiting depth prevents overfitting and keeps the rule path easy to read; fixing `random_state=42` ensures exact reproducibility.
11. **Q: Why did Model A (`DummyClassifier`) score 70.51% accuracy yet 0% F1?**  
    A: Because 70.51% of January 10 rows are Empty. Guessing "Empty" every time gets 70.51% accuracy but catches zero Occupied readings (`Recall = 0`).
12. **Q: Why did Model D (All Sensors) tie Model B (`S1_Light` only) at 81.54% accuracy?**  
    A: In December training data, `S1_Light > 92 Lux` separated classes almost completely, so Model D put 99.84% of its decision weight on `S1_Light` and barely used other sensors.
13. **Q: Why did removing light sensors (Model C) boost F1-score from 54.46% to 96.68%?**  
    A: Between `15:25:48` and `17:00:15` on January 10, occupancy was recorded while `S1_Light` stayed low (`2–10 Lux`; physical cause unverified). Model C couldn't use the light shortcut, so it relied on `S1_Sound` and `S5_CO2` to detect those readings accurately.
14. **Q: Does high feature importance mean `S1_Light` causes occupancy?**  
    A: No! Feature importance only shows how strongly a feature split the training data. Correlation is not causation—leaving lights on in an empty room would fool Model D.
15. **Q: How does your app prove it doesn't hardcode predictions?**  
    A: Both `model.py` and `app.py` train real Scikit-learn trees at runtime, compute live predictions via `predict_single_record()`, and show genuine incorrect cases (like `15:26:19`) when you click Reveal Actual Status.
16. **Q: What does the Confusion Matrix of Model D show?**  
    A: `TN=703`, `FP=0` (never false-alarmed on empty rooms), `TP=110`, and `FN=184` (missed 184 low-light occupied readings).
17. **Q: Can this run offline on a normal laptop?**  
    A: Yes. Once dependencies and `data/Occupancy_Estimation.csv` are installed, it needs zero internet, zero GPU, and zero API keys.
18. **Q: How would you improve StudySpot AI in the future?**  
    A: Exclude or regularize brittle lighting features (like Model C), collect data across multiple study rooms, and test bounded ensembles like small Random Forests.

---

## 10. What to Say If the Model Makes a Wrong Prediction During the Demo

If you reveal a reading where the prediction is **Incorrect** (for example around `15:26`–`16:58` on `2018/01/10`), stay calm and turn it into your **strongest talking point**:

> *"This is actually an intentional strength of honest evaluation. Look at the sensors: peak sound is `0.40 V` (at S3) and PIR motion `S7_PIR` is `1`, while `S1_Light` is only `10 Lux`—the dataset confirms low light readings during occupancy here, though the exact physical cause is unverified. Because Model D over-relied on `S1_Light > 92 Lux` during December training, it predicted Empty. As shown right alongside it and on Tab 2, Model C (Without Light Sensors) detects this reading as Occupied and improves January 10 F1-score from **54.46% to 96.68%**!"*
