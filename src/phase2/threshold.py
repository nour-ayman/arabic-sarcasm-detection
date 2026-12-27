"""Phase 2 - Role 2: choose the decision threshold using validation only."""
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

GRID = np.round(np.arange(0.10, 0.91, 0.01), 2)


# bengarrab kol threshold men 0.10 le 0.90 w benakhod a3la F1
def best_threshold(y_true, probs):
    scores = [f1_score(y_true, probs >= t, zero_division=0) for t in GRID]
    i = int(np.argmax(scores))
    return float(GRID[i]), float(scores[i])


# natega 3adla: benekhtar el threshold 3ala goz2 men el val w bene'eeso 3ala goz2 tany mashafhosh
def honest_f1(y_true, probs, n_splits=5, seed=42):
    y_true = np.asarray(y_true)
    preds = np.zeros(len(y_true), dtype=int)
    folds = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    for fit_idx, eval_idx in folds.split(probs, y_true):
        t, _ = best_threshold(y_true[fit_idx], probs[fit_idx])
        preds[eval_idx] = probs[eval_idx] >= t
    return float(f1_score(y_true, preds))
