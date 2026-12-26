# Arabic Sarcasm Detection: Phase 2 (Optimizing MARBERTv2)

Detecting sarcasm in Arabic tweets on the **ArSarcasm-v2** benchmark (WANLP 2021).

Phase 1 compared five models. Phase 2 takes the best one, **MARBERTv2**, and improves it part by part: data, loss, architecture and training. Each team member owns one part, and the improvements that hold up are combined into one final model.

> **Branches:** all Phase 2 work lives on `phase-2`. The complete Phase 1 project and its full README are on [`main`](https://github.com/nour-ayman/arabic-sarcasm-detection/tree/main).

---

## 1. Where Phase 1 Ended

The main metric is **F1 of the sarcastic class** (`F1_sarc`).

| Model | Val F1_sarc | Test F1_sarc | Test Macro-F1 | Test Acc |
|---|---|---|---|---|
| **MARBERTv2** | **0.6380** | **0.6286** | **0.7388** | **0.7853** |
| Linear SVM | 0.5278 | 0.5147 | 0.6693 | 0.7417 |
| Logistic Regression | 0.5217 | 0.5067 | 0.6493 | 0.7073 |
| BiLSTM | 0.5045 | 0.4403 | 0.6185 | 0.7017 |
| Random Forest | 0.4739 | 0.5581 | 0.6279 | 0.6410 |

MARBERTv2 leads on every metric above, on both validation and test, so it is the model we optimize.

**Phase 1 MARBERTv2 settings:** max length 96, batch size 32, learning rate 2e-5, weight decay 0.01, 4 epochs, 10% warmup, class-weighted cross-entropy, one seed (42).

---

## 2. What We Want to Fix

| Finding in Phase 1 | Why it matters | Owner |
|---|---|---|
| Cleaning removes `!`, digits, English words, and the `URL` / `USER` tokens it had just added | Our EDA showed `!` and `?` are sarcasm cues, but MARBERTv2 never sees `!` | 1 |
| 98 of 1,872 validation tweets (5%) also appear in train once links, symbols and spelling variants are ignored, and 23 test tweets do too | Scores can look better than they really are | 1 |
| Only 17.3% of training tweets are sarcastic, against 27.4% in test | The loss and the 0.5 decision threshold may not suit this imbalance | 2 |
| The sentiment labels are unused, yet 42% of negative training tweets are sarcastic against about 3% of the rest | Learning sentiment as a second task may help | 3 |
| Training loss fell from 0.50 to 0.12 while validation F1 stayed between 0.630 and 0.638 | The model overfits after the first epoch | 1 |

---

## 3. Team Roles

| # | Member | Part | What they try | What they deliver |
|---|---|---|---|---|
| 1 | **Nour El-Dine Ayman** | Preprocessing, training & ensemble | **Data:** fix the cleaning, remove overlap between splits, compare cleaning versions. **Training:** learning rate, dropout, epochs, early stopping, ensembling, error analysis | `data/processed_v2/`, best cleaning version, best training settings and the error analysis |
| 2 | **Noureen Zafan** | Loss & threshold | Weighted loss vs. focal loss vs. label smoothing, then tune the decision threshold | Best loss and best threshold |
| 3 | **Mohamed Samir** | Architecture | CLS vs. mean vs. last-4-layers pooling, sentiment as a second task | Best model architecture |

The shared code, the baseline and the final model belong to the whole team.

---

## 4. Experiment Rules

These keep everyone's results comparable:

1. **Same starting point.** Everyone starts from the new baseline: Phase 1 MARBERTv2 retrained on the fixed data.
2. **Change only your own part**, so we know what caused each gain.
3. **Validation and test tweets stay the same as in Phase 1.** Overlapping tweets are removed from train only.
4. **Run each experiment with 3 seeds** (42, 43, 44) and report the mean and standard deviation. Validation has only about 320 sarcastic tweets, so a small gain from one run can be luck.
5. **Choose using validation only.** The test set is used once, for the final model.
6. **Check the combination.** Improvements that work alone may not work together, so we add them one at a time.

---

## 5. Workflow

| Step | Task | Who | Status |
|---|---|---|---|
| 1 | Shared code: `config.py` and `train.py` | Everyone | To do |
| 2 | Fix the data and publish `processed_v2` | 1 | Done |
| 3 | Train the new baseline (3 seeds) | Everyone | To do |
| 4 | Run the experiments for each part | 1, 2, 3 in parallel | To do |
| 5 | Combine the best parts, then ensemble | Everyone, led by 1 | To do |
| 6 | Final test run and error analysis | Everyone, led by 1 | To do |

---

## 6. Phase 2 Results

Filled in as experiments finish. Validation scores are mean ± standard deviation over 3 seeds.

| Experiment | Val F1_sarc | Val Macro-F1 | Change vs. baseline |
|---|---|---|---|
| New baseline (fixed data) | – | – | – |
| Best preprocessing | – | – | – |
| Best loss + threshold | – | – | – |
| Best architecture | – | – | – |
| Best training settings | – | – | – |
| **Final combined model** | – | – | – |

**Final test result:** pending (Phase 1: `F1_sarc` 0.6286).

---

## 7. Folder Structure

Items marked *(planned)* are added during Phase 2. Numbers in brackets are the owners.

```text
arabic-sarcasm-detection/
├── data/
│   ├── raw/                            # Original dataset
│   ├── processed/                      # Phase 1 splits (do not edit)
│   └── processed_v2/                   # Fixed splits [1]
├── src/
│   ├── preprocessing.py                # Phase 1 cleaning (do not edit)
│   ├── evaluation.py                   # Shared metrics and plots
│   └── phase2/                         # (planned)
│       ├── config.py                   # Shared settings [all]
│       ├── train.py                    # Shared training loop [all]
│       ├── preprocessing_v2.py         # New cleaning [1]
│       ├── losses.py                   # Focal loss, label smoothing [2]
│       ├── threshold.py                # Threshold tuning [2]
│       ├── model.py                    # Pooling, sentiment task [3]
│       └── ensemble.py                 # Combining models [1]
├── notebooks/
│   ├── 01_eda.ipynb ... 07_final_comparison.ipynb   # Phase 1
│   └── phase2/                         # (planned)
│       ├── 00_baseline.ipynb           # [all]
│       ├── 01_preprocessing.ipynb      # [1]
│       ├── 02_loss_threshold.ipynb     # [2]
│       ├── 03_architecture.ipynb       # [3]
│       ├── 04_training_ensemble.ipynb  # [1]
│       └── 05_final_model.ipynb        # [all]
├── results/
│   ├── *.csv, figures/                 # Phase 1 results
│   └── phase2/                         # (planned) One CSV per part, plus figures
├── docs/
│   └── comparative_study.md            # Literature review
└── presentation/                       # Phase 1 slides
```

---

## 8. Getting Started

```bash
git clone -b phase-2 https://github.com/nour-ayman/arabic-sarcasm-detection.git
cd arabic-sarcasm-detection
uv sync
```

MARBERTv2 needs a GPU, so run the training notebooks on Google Colab (T4) and install the extra packages there:

```bash
pip install transformers accelerate
```

**Working on the same branch:**

- Run `git pull` before you start and `git push` when you finish.
- Edit only your own files. Agree with the team before changing `config.py` or `train.py`.
- Do not commit model weights (about 650 MB each). Save them to Google Drive.

---

## 9. Dataset

[ArSarcasm-v2](https://github.com/iabufarha/ArSarcasm-v2): 10,608 train, 1,872 validation and 3,000 official test tweets, labeled for sarcasm, sentiment and dialect. The fixed Phase 2 train split has 10,147 tweets, after removing overlapping, duplicate and conflicting ones. Validation and test are unchanged.
