"""Simplified metrics mimicking ``sklearn.metrics``."""
from __future__ import annotations

from typing import Iterable


def accuracy_score(y_true: Iterable[int], y_pred: Iterable[int]) -> float:
    y_true_list = list(y_true)
    y_pred_list = list(y_pred)
    if len(y_true_list) != len(y_pred_list):
        raise ValueError("y_true and y_pred must be of the same length")
    if not y_true_list:
        return 0.0
    matches = sum(int(a == b) for a, b in zip(y_true_list, y_pred_list))
    return matches / len(y_true_list)


__all__ = ["accuracy_score"]
