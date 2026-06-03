from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np


def ensure_dirs(*paths: str) -> None:
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def plot_metric_bar(results_df, metric: str, title: str, output_path: str) -> None:
    plt.figure(figsize=(9, 5))
    bars = plt.bar(results_df["model"], results_df[metric], color="#3b82f6")
    plt.ylim(0, 1.05)
    plt.title(title)
    plt.ylabel(metric.replace("_", " ").title())
    plt.xlabel("Model")
    plt.xticks(rotation=20, ha="right")
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height + 0.02, f"{height:.3f}", ha="center")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, labels: Iterable[str], output_path: str) -> None:
    labels = list(labels)
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Best Model Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=30, ha="right")
    plt.yticks(tick_marks, labels)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    threshold = cm.max() / 2 if cm.size and cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > threshold else "black"
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", color=color)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
