import json
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

METRICS = ["precision", "recall", "f1", "accuracy", "mcc", "auc"]


def scores(y, probability, threshold=0.5):
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold")
    y = np.asarray(y)
    p = np.asarray(probability)
    if set(np.unique(y)) != {0, 1} or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Two classes and finite probabilities in [0,1] are required")
    tn, fp, fn, tp = map(
        int, confusion_matrix(y, p >= threshold, labels=[0, 1]).ravel()
    )
    denom = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "accuracy": (tp + tn) / len(y),
        "mcc": (tp * tn - fp * fn) / denom if denom else 0.0,
        "auc": roc_auc_score(y, p),
    }


def report(predictions, output, threshold=0.5):
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    if (
        predictions.record_id.duplicated().any()
        or predictions.groupby("PTID").fold.nunique().max() != 1
    ):
        raise ValueError("Duplicate record or participant in multiple evaluation folds")
    rows, matrices, curves = [], [], []
    grid = np.linspace(0, 1, 1001)
    for fold, df in predictions.groupby("fold"):
        result = scores(df.label, df.score, threshold)
        rows.append(dict(fold=int(fold), **result))
        matrix = confusion_matrix(
            df.label, df.score >= threshold, labels=[1, 0], normalize="true"
        )
        matrices.append(matrix)
        fpr, tpr, _ = roc_curve(df.label, df.score)
        curves.append(np.interp(grid, fpr, tpr))
    predictions.assign(prediction=(predictions.score >= threshold).astype(int)).to_csv(
        output / "predictions.csv", index=False
    )
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "folds.csv", index=False)
    pd.DataFrame(
        {
            "fpr": grid,
            **{f"fold_{i}": curve for i, curve in enumerate(curves, 1)},
            "mean_tpr": np.mean(curves, axis=0),
            "sd_tpr": np.std(curves, axis=0),
        }
    ).to_csv(output / "roc.csv", index=False)
    summary = {
        "threshold": threshold,
        "mean": frame[METRICS].mean().to_dict(),
        "sd": frame[METRICS].std(ddof=0).to_dict(),
        "class_order": [1, 0],
        "mean_row_normalized": np.mean(matrices, axis=0).tolist(),
    }
    (output / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary


def image_metrics(acquired, generated):
    return {
        "psnr": peak_signal_noise_ratio(acquired, generated, data_range=1.0),
        "ssim": structural_similarity(acquired, generated, data_range=1.0),
    }
