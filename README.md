# Arabic Sarcasm Detection (ArSarcasm-v2)

An end-to-end, modular Arabic NLP pipeline for detecting sarcasm in Arabic tweets using the **ArSarcasm-v2** benchmark (WANLP 2021). This repository covers Exploratory Data Analysis (EDA), Arabic text preprocessing, stylistic feature engineering, literature benchmarking, and progressive modeling across **5 tracks**, from Classical Machine Learning to Deep Learning and Pre-trained Arabic Transformers.

---

## 1. Problem Statement & Dataset

Sarcasm detection in Arabic social media is challenging due to figurative language (positive surface words expressing negative intent), dialectal diversity (MSA, Egyptian, Gulf, Levantine), noisy orthography, and class imbalance.

- **Dataset:** [ArSarcasm-v2](https://github.com/iabufarha/ArSarcasm-v2) (WANLP 2021)
- **Splits:** 12,548 training tweets split into **85% Train / 15% Stratified Validation** (`seed=42`), plus **3,000 official test tweets** held out strictly for final evaluation.
- **Distribution Shift:** A notable class shift exists between splits: **17.3%** sarcastic in Train/Validation vs. **27.4%** sarcastic in Test.
- **Primary Evaluation Metric:** **$F1_{\text{sarcastic}}$** (F1-score for the positive/sarcastic class), reported alongside Precision, Recall, Macro-F1, and Accuracy.

---

## 2. Repository Structure

```text
arabic-sarcasm-detection/
├── data/
│   ├── raw/                             # Original training_data.csv & testing_data.csv
│   └── processed/                       # Unified cleaned splits (train_split, val_split, test_clean)
├── docs/
│   └── comparative_study.md             # Literature review & WANLP 2021 benchmark comparison
├── notebooks/
│   ├── 01_eda.ipynb                     # Track 2: Class shift, dialect, sentiment & stylistic EDA
│   ├── 02_logreg.ipynb                  # Track 1: Logistic Regression (Word / Char TF-IDF)
│   ├── 03_svm.ipynb                     # Track 2: Linear SVM + Stylistic Features
│   ├── 04_rf.ipynb                      # Track 3: Random Forest (TF-IDF & TruncatedSVD)
│   ├── 05_bilstm.ipynb                  # Track 4: Bidirectional LSTM (PyTorch)
│   ├── 06_marbert.ipynb                 # Track 5: MARBERTv2 Fine-Tuning (GPU / Colab)
│   └── 07_final_comparison.ipynb        # Track 5: Cross-track leaderboard & comparison charts
├── results/
│   ├── figures/                         # Saved EDA plots, confusion matrices & comparison chart
│   ├── all_models_comparison.csv        # Aggregated results across all 5 tracks
│   └── *_results.csv                    # Standardized per-model evaluation outputs
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                 # Arabic cleaning, normalization & stylistic feature extraction
│   └── evaluation.py                    # Unified metrics, CSV export & confusion matrix plotting
├── pyproject.toml                       # Project configuration & dependencies (uv)
├── uv.lock                              # Locked reproducible environment
└── README.md
```

---

## 3. Team Roles & 4-Track Modular Architecture

The project is organized into 4 balanced tracks across the team, ensuring every member owns both a core pipeline responsibility and a distinct modeling family evaluated on the exact same unified splits:

| Member / Track | Role & Core Pipeline Focus | Model Family | Key Deliverables |
|---|---|---|---|
| **Member 1 (Track 1)** | **Data, Baseline & Literature:** Arabic preprocessing, unified splits, evaluation utilities & WANLP 2021 comparative study | Logistic Regression (`tfidf_char`) | `src/preprocessing.py`, `src/evaluation.py`, `02_logreg.ipynb`, `docs/comparative_study.md` |
| **Member 2 (Track 2)** | **EDA & Feature Engineering:** Distribution shift analysis, dialect/sentiment EDA & stylistic feature extraction | Linear SVM (`tfidf_word+char+stylistic`) | `01_eda.ipynb`, `03_svm.ipynb` |
| **Member 3 (Track 3)** | **Tree Ensembles & Final Benchmarking:** Non-linear ensembles, dimensionality reduction (LSA), shift analysis & cross-track leaderboard | Random Forest (`tfidf_5k+stylistic`) | `04_rf.ipynb`, `07_final_comparison.ipynb` |
| **Member 4 (Track 4)** | **Deep Learning & Transformers:** Sequence modeling (scratch embeddings) vs. pre-trained Arabic Transformer fine-tuning | BiLSTM (`learned_emb`) & MARBERTv2 (`fine_tuned`) | `05_bilstm.ipynb`, `06_marbert.ipynb` |

> **Note on Branching (`feat/track5-marbert`):** While the project is divided into 4 primary team tracks, the MARBERTv2 fine-tuning and final cross-model benchmarking were developed on a dedicated shared branch (`feat/track5-marbert`) as a collaborative integration effort across all team members before merging into `main`.

---

## 4. Final Results & Benchmark Leaderboard

All models were trained on `train_split.csv` with class-imbalance handling (`class_weight="balanced"` / weighted loss), selected on `val_split.csv`, and evaluated once on `test_clean.csv`.

| Model | Best Feature Setup | Val F1<sub>sarc</sub> | Test F1<sub>sarc</sub> | Test P<sub>sarc</sub> | Test R<sub>sarc</sub> | Test Macro-F1 | Test Acc |
|---|---|---|---|---|---|---|---|
| **MARBERTv2** | `fine_tuned` | 0.6380 | **0.6286** | 0.5969 | 0.6638 | 0.7388 | 0.7853 |
| Random Forest | `tfidf_5k+stylistic` | 0.4739 | 0.5581 | 0.4208 | 0.8283 | 0.6279 | 0.6410 |
| Linear SVM | `tfidf_word+char+stylistic` | 0.5278 | 0.5147 | 0.5296 | 0.5006 | 0.6693 | 0.7417 |
| Logistic Regression | `tfidf_char` | 0.5217 | 0.5067 | 0.4703 | 0.5493 | 0.6493 | 0.7073 |
| BiLSTM | `learned_emb` | 0.5045 | 0.4403 | 0.4524 | 0.4287 | 0.6185 | 0.7017 |

---

## 5. Key Takeaways

1. **Pre-trained Arabic Transformers Dominate:** Fine-tuned MARBERTv2 outperformed the best classical model by **+11.4%** in Test $F1_{\text{sarc}}$ (0.6286 vs. 0.5147) and remained highly stable under the Train-to-Test distribution shift (0.6380 Val $\rightarrow$ 0.6286 Test).
2. **EDA-Driven Feature Engineering Works:** EDA revealed that sarcastic tweets contain nearly 2x more exclamation/question marks (20.2% vs. 11.4%) and average ~3 words longer (17.5 vs. 14.5). Adding these stylistic cues to Linear SVM boosted Test $F1_{\text{sarc}}$ by **+4.35%** (0.4712 $\rightarrow$ 0.5147).
3. **Distribution Shift Artifact in Random Forest:** Although Random Forest ranked 2nd on Test $F1_{\text{sarc}}$ (0.5581), this was driven by aggressive over-prediction of the sarcastic class (Recall 0.8283, Precision 0.4208), benefiting from the higher sarcasm ratio in Test. This is reflected in its lower Macro-F1 (0.6279) and Accuracy (64.1%). Linear SVM remains the strongest balanced classical model (Test Macro-F1 0.6693, Accuracy 74.17%).
4. **Why Scratch BiLSTM Lagged:** Training word embeddings from scratch on dialectal Arabic tweets suffers from out-of-vocabulary (OOV) sparsity, causing overfitting compared to character n-grams (`char_wb`) and pre-trained subword Transformers.

---

## 6. Reproducibility & Quickstart

This project uses [`uv`](https://github.com/astral-sh/uv) for fast, reproducible environment management:

```bash
# 1. Clone the repository
git clone https://github.com/nour-ayman/arabic-sarcasm-detection.git
cd arabic-sarcasm-detection

# 2. Create virtual environment & sync exact dependencies
uv sync

# 3. Run notebooks in order (01_eda.ipynb -> 07_final_comparison.ipynb)
# Note: 06_marbert.ipynb is designed to run on a T4 GPU (e.g., Google Colab).
```