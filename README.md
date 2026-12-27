# Arabic Sarcasm Detection: Phase 2 (Optimizing MARBERTv2)

Detecting sarcasm in Arabic tweets on the **ArSarcasm-v2** benchmark (WANLP 2021).

Phase 1 compared five models. Phase 2 takes the best one, **MARBERTv2**, and tries to improve it part by part: data, loss, architecture and training. Each team member owned one part, and the best candidates were combined and rechecked in one final experiment.

**Final result:** test `F1_sarc` **0.6326**, against 0.6286 in Phase 1. For reference, the best submission in the WANLP 2021 shared task on this dataset scored [0.6225](https://aclanthology.org/2021.wanlp-1.36).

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
4. **Screen first, then confirm.** The cleaning versions and the final candidates use 3 seeds (42, 43, 44). The loss, architecture and training experiments are quick screens with one seed (42). Validation has only about 320 sarcastic tweets, so a small gain from one run can be luck.
5. **Choose using validation only.** The test set is used once, for the final model.
6. **Check the combination.** Improvements that work alone may not work together, so we add them one at a time.

---

## 5. Results by Part

All scores in this section are on **validation**.

### Cleaning (3 seeds)

| Version | Val F1_sarc | Change |
|---|---|---|
| `clean_v1`: Phase 1 cleaning | 0.6399 ± 0.0047 | – |
| `clean_v2`: keeps `!`, digits, English, `URL` / `USER` | 0.6465 ± 0.0053 | +0.0066 |
| **`clean_v3`: same, and keeps the original letter forms (أ, ة, ى)** | **0.6522 ± 0.0053** | **+0.0123** |

`clean_v3` beat the Phase 1 cleaning with every seed, so all later experiments use it.

### Loss, architecture and training (screening, seed 42)

Each change is measured against the baseline trained in the same notebook, on the same GPU.

| Part | Experiment | Val F1_sarc | Change |
|---|---|---|---|
| Loss (T4 GPU) | Baseline | 0.6393 | – |
| | Focal + label smoothing | 0.6514 | +0.0121 |
| | Focal | 0.6512 | +0.0119 |
| | Label smoothing | 0.6487 | +0.0094 |
| Architecture (L4 GPU) | Baseline | 0.6483 | – |
| | **Sentiment as a second task** | **0.6613** | **+0.0130** |
| | Last-4-layers pooling | 0.6520 | +0.0037 |
| | Mean pooling | 0.6343 | -0.0140 |
| Training (L4 GPU) | Baseline | 0.6483 | – |
| | Learning rate 1e-5 | 0.6447 | -0.0036 |
| | Learning rate 3e-5 | 0.6435 | -0.0048 |
| | Dropout 0.2 | 0.6337 | -0.0146 |
| | Ensemble of the four training runs | 0.6475 | -0.0008 |

- The same baseline with the same seed scored 0.6393 on a T4 and 0.6483 on an L4, so gaps of about 0.01 can come from the hardware alone.
- Tuning the decision threshold did not help reliably, so we kept 0.5.
- The Phase 1 training settings were already the best of those we tried.

### Combining the best parts (3 seeds)

| Combination | Val F1_sarc |
|---|---|
| **Sentiment task (selected)** | **0.6521 ± 0.0090** |
| Sentiment task + focal loss | 0.6510 ± 0.0134 |
| Baseline | 0.6507 ± 0.0022 |

With three seeds the combinations are tied: the one-seed gain from the sentiment task did not hold up. We followed our rule and took the highest validation mean.

---

## 6. Final Test Result

The final model averages three MARBERTv2 models (seeds 42, 43, 44) trained with `clean_v3` and the sentiment task. It was selected on validation only.

| Metric (test) | Phase 1 | Phase 2 | Change |
|---|---|---|---|
| **F1_sarc** | 0.6286 | **0.6326** | +0.0040 |
| Precision | 0.5969 | 0.6104 | +0.0135 |
| Recall | 0.6638 | 0.6565 | -0.0073 |
| Macro-F1 | 0.7388 | 0.7435 | +0.0047 |
| Accuracy | 0.7853 | 0.7913 | +0.0060 |

The three models score 0.6331, 0.6024 and 0.6266 on their own, so the gain over Phase 1 is small and within normal variation.

![Confusion matrix of the final model on test](results/phase2/figures/cm_final_test.png)

**Where it does well and where it struggles** (test, dialects with at least 40 tweets):

| Dialect | Tweets | F1_sarc |
|---|---|---|
| Egyptian | 306 | 0.756 |
| MSA | 2,323 | 0.623 |
| Gulf | 322 | 0.477 |
| Levantine | 47 | 0.450 |

### Takeaways

1. **Data mattered most.** Better cleaning was the only change that improved validation F1 with every seed.
2. **MARBERTv2 was already near its limit here.** Changing the loss, pooling and training settings gave no gain we could confirm.
3. **One seed is not enough.** The sentiment task looked like +0.013 with one seed and about +0.001 with three.
4. **Next step: more data**, especially Gulf and Levantine tweets, where the model is weakest.

---

## 7. Folder Structure

Numbers in brackets are the owners.

```text
arabic-sarcasm-detection/
├── data/
│   ├── raw/                            # Original dataset
│   ├── processed/                      # Phase 1 splits (do not edit)
│   └── processed_v2/                   # Fixed splits [1]
├── src/
│   ├── preprocessing.py                # Phase 1 cleaning (do not edit)
│   ├── evaluation.py                   # Shared metrics and plots
│   └── phase2/
│       ├── config.py                   # Shared settings [all]
│       ├── train.py                    # Shared training loop [all]
│       ├── preprocessing_v2.py         # New cleaning [1]
│       ├── losses.py                   # Focal loss, label smoothing [2]
│       ├── threshold.py                # Threshold tuning [2]
│       ├── model.py                    # Pooling, sentiment task [3]
│       └── ensemble.py                 # Combining models [1]
├── notebooks/
│   ├── 01_eda.ipynb ... 07_final_comparison.ipynb   # Phase 1
│   └── phase2/
│       ├── 01_preprocessing.ipynb      # [1]
│       ├── 01b_cleaning_comparison.ipynb  # [1]
│       ├── 02_loss_threshold.ipynb     # [2]
│       ├── 03_architecture.ipynb       # [3]
│       ├── 04_training_ensemble.ipynb  # [1]
│       └── 05_final_model.ipynb        # [all]
├── results/
│   ├── *.csv, figures/                 # Phase 1 results
│   └── phase2/                         # One CSV per part, final results, test predictions, figures
├── app/                                # "Asdak Eh?" demo: play against the model or test your own tweet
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

MARBERTv2 needs a GPU, so run the training notebooks on Google Colab (T4 or L4) and install the extra packages there:

```bash
pip install transformers accelerate
```

**Working on the same branch:**

- Run `git pull` before you start and `git push` when you finish.
- Edit only your own files. Agree with the team before changing `config.py` or `train.py`.
- Do not commit model weights (about 650 MB each). Save them to Google Drive.

---

## 9. Demo App: Asdak Eh? (قصدك إيه؟)

A pixel-art game where Wezza the goose guesses whether a tweet is sarcastic. Play against the model on 48 real test tweets, or write your own tweet and get a live answer.

```bash
uv run python app/server.py
```

Live answers need the trained model file. See [`app/README.md`](app/README.md) for the steps.

---

## 10. Dataset

[ArSarcasm-v2](https://github.com/iabufarha/ArSarcasm-v2): 10,608 train, 1,872 validation and 3,000 official test tweets, labeled for sarcasm, sentiment and dialect. The fixed Phase 2 train split has 10,147 tweets, after removing overlapping, duplicate and conflicting ones. Validation and test are unchanged.
