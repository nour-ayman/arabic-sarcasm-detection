"""
Unified evaluation and visualization utilities for Arabic Sarcasm Detection.
Primary metric: F1 of the sarcastic class (pos_label=1).
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    confusion_matrix,
)


# function bethseb kol el metrics el matloba w terg3hom fi dictionary
def compute_metrics(y_true, y_pred, model_name: str, features: str, split: str) -> dict:
    return {
        "model": model_name,
        "features": features,
        "split": split,
        "F1_sarc": round(f1_score(y_true, y_pred, pos_label=1), 4),
        "P_sarc": round(precision_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "R_sarc": round(recall_score(y_true, y_pred, pos_label=1), 4),
        "F1_macro": round(f1_score(y_true, y_pred, average="macro"), 4),
        "Acc": round(accuracy_score(y_true, y_pred), 4),
    }


# function betaamel save le-natayeg el model fi results/<filename>.csv b nafs el format el mowahad
def save_results(rows: list[dict], filename: str, root_dir: Path = Path(".")) -> pd.DataFrame:
    results_dir = root_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    out_path = results_dir / filename
    df.to_csv(out_path, index=False)
    print(f"Saved results to {out_path}")
    return df


# function betrsem el confusion matrix w taamelha save ka-sora fi results/figures
def plot_confusion_matrix(
    y_true,
    y_pred,
    title: str,
    save_name: str | None = None,
    root_dir: Path = Path("."),
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Not Sarcastic (0)", "Sarcastic (1)"],
        yticklabels=["Not Sarcastic (0)", "Sarcastic (1)"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.tight_layout()

    if save_name:
        fig_dir = root_dir / "results" / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(fig_dir / save_name, dpi=150)

    plt.show()