"""Метрика соревнования: macro ROC-AUC с пропуском видов без позитивов или без негативов."""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score


def macro_roc_auc(y_true: np.ndarray, y_pred: np.ndarray,
                  class_names: Optional[Sequence[str]] = None) -> Tuple[float, int, Dict[str, float]]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    assert y_true.shape == y_pred.shape, (y_true.shape, y_pred.shape)
    bad = ~np.isfinite(y_pred)
    if bad.any():
        rows = np.flatnonzero(bad.any(axis=1))
        raise ValueError(
            f"Предсказания содержат NaN/Inf: {int(np.isnan(y_pred).sum())} NaN, "
            f"{int(np.isinf(y_pred).sum())} Inf, затронуто строк {len(rows)} из {len(y_pred)} "
            f"(первые индексы: {rows[:10].tolist()}). ROC-AUC не определён; проверьте вход модели "
            f"(log-mel), loss и веса на NaN/Inf."
        )
    # ROC-AUC не зависит от порога 0.5: мягкие цели не ожидаются, но бинаризуем на всякий случай
    y_bin = (y_true > 0.5).astype(np.int8) if y_true.dtype.kind == "f" else y_true
    per_class: Dict[str, float] = {}
    aucs = []
    for j in range(y_true.shape[1]):
        col = y_bin[:, j]
        pos = int(col.sum())
        if pos == 0 or pos == len(col):
            continue
        a = float(roc_auc_score(col, y_pred[:, j]))
        aucs.append(a)
        per_class[str(class_names[j]) if class_names is not None else str(j)] = a
    score = float(np.mean(aucs)) if aucs else float("nan")
    return score, len(aucs), per_class
