# Arabic Sarcasm Detection (ArSarcasm-v2)

An end-to-end Arabic NLP project for detecting sarcasm in Arabic tweets using the **ArSarcasm-v2** benchmark (WANLP 2021). This repository covers Phase 1: Comparative Study, Exploratory Data Analysis (EDA), Arabic Text Preprocessing, and Progressive Benchmarking across 5 modeling approaches, from Classical ML to Deep Learning and Arabic Transformers.

---

## 1. Problem Statement & Dataset

Sarcasm detection in Arabic social media is challenging due to figurative language (positive words expressing negative intent), dialectal diversity (MSA, Egyptian, Gulf, Levantine), noisy text, and severe class imbalance.

* **Dataset:** [ArSarcasm-v2](https://github.com/iabufarha/ArSarcasm-v2) (WANLP 2021)
* **Splits:** 12,548 training tweets (split 85% Train / 15% Stratified Validation, `seed=42`) and 3,000 official test tweets (held out strictly for final evaluation).
* **Columns:** `tweet` (input), `sarcasm` (`TRUE`/`FALSE` binary target), `sentiment`, `dialect`.
* **Primary Evaluation Metric:** **$F1_{\text{sarcastic}}$** (F1-score for the positive/sarcastic class), alongside Precision, Recall, Macro-F1, and Accuracy.

---

## 2. Repository Structure

```text
arabic-sarcasm-detection/
├── data/
│   ├── raw/                  # Original training_data.csv & testing_data.csv
│   └── processed/            # Unified cleaned splits (train_split, val_split, test_clean)
├── docs/
│   └── comparative_study.md  # Literature review & benchmark comparison table
├── notebooks/
│   ├── 01_eda_visuals.ipynb  # Data analysis & visualizations
│   ├── 02_logreg.ipynb       # Member 1: Logistic Regression
│   ├── 03_svm.ipynb          # Member 2: Linear SVM + Stylistic Features
│   ├── 04_rf_xgb.ipynb       # Member 3: Random Forest / XGBoost + Feature Importance
│   ├── 05_bilstm.ipynb       # Member 4: BiLSTM / BiGRU
│   └── 06_marbert.ipynb      # Member 5: MARBERTv2 Fine-tuning
├── results/
│   ├── figures/              # Saved EDA plots, confusion matrices, comparison charts
│   └── *.csv                 # Standardized per-model evaluation outputs
├── src/
│   ├── preprocessing.py      # Shared Arabic cleaning, normalization & stylistic features
│   └── evaluation.py         # Unified metrics calculation & confusion matrix plotting
├── requirements.txt
└── README.md
```

---

## 3. Work Breakdown & Pipeline Roles (5-Track Architecture)

Every track pairs a core pipeline responsibility with an independent modeling approach evaluated on the exact same splits:

| Track / Role | Pipeline Responsibility | Modeling Approach | Key Deliverables |
|---|---|---|---|
| **Track 1: Data & Repo Lead** | Repo setup, Arabic preprocessing pipeline, unified train/val/test splits | Logistic Regression (Word + Char TF-IDF) | `src/preprocessing.py`, `data/processed/`, `02_logreg.ipynb` |
| **Track 2: EDA & Visuals Lead** | Class imbalance, dialect, sentiment, length & emoji visualizations | Linear SVM (Word + Char TF-IDF + Extra Features) | `01_eda_visuals.ipynb`, `03_svm.ipynb` |
| **Track 3: Evaluation & Error Analysis** | Unified evaluation module & qualitative error analysis (FP/FN) | Random Forest / XGBoost (Word TF-IDF + Stylistic Features) | `src/evaluation.py`, `04_rf_xgb.ipynb` |
| **Track 4: Comparative Study Lead** | Literature review of published ArSarcasm-v2 approaches | Deep Learning (BiLSTM / BiGRU) | `docs/comparative_study.md`, `05_bilstm.ipynb` |
| **Track 5: Integration & Transformer Lead** | Final benchmark aggregation, comparison charts & report | Transformer (MARBERTv2) | `06_marbert.ipynb`, `results/final_comparison.csv` |

---

## 4. Integration Contract

To ensure fair benchmarking and zero merge conflicts:

* **Unified Data:** All models train on `data/processed/train_split.csv`, tune on `val_split.csv`, and report final scores on `test_clean.csv`.
* **Unified Evaluation:** All models use `src/evaluation.py` and export results to `results/<model>_results.csv` with the schema:
  `model, features, split, F1_sarc, P_sarc, R_sarc, F1_macro, Acc`

---

## 5. Results Summary (Phase 1)

*(To be populated as each track completes)*

| Model | Features | Val F1<sub>sarc</sub> | Test F1<sub>sarc</sub> | Test Macro-F1 |
|---|---|---|---|---|
| Logistic Regression | Word + Char TF-IDF | — | — | — |
| Linear SVM | Word + Char TF-IDF + Stylistic | — | — | — |
| Random Forest | Word TF-IDF + Stylistic | — | — | — |
| BiLSTM | Embeddings | — | — | — |
| MARBERTv2 | Contextual (Fine-tuned) | — | — | — |