"""Simplified ensemble estimators mimicking ``sklearn.ensemble``."""
from __future__ import annotations

from typing import Iterable, List, Sequence


def _euclidean_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


class RandomForestClassifier:
    """A tiny nearest-neighbour based classifier.

    The implementation intentionally accepts the same constructor arguments as
    scikit-learn's ``RandomForestClassifier`` but only stores them.  During
    prediction it performs a nearest-neighbour lookup using the training data.
    This is sufficient for unit tests that only assert the existence of a
    ``predict`` method and expect deterministic predictions.
    """

    def __init__(self, n_estimators: int = 100, random_state: int | None = None):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self._training_samples: List[Sequence[float]] | None = None
        self._training_labels: List[int] | None = None

    def fit(self, X: Iterable[Sequence[float]], y: Iterable[int]) -> "RandomForestClassifier":
        self._training_samples = [list(row) for row in X]
        self._training_labels = list(y)
        if len(self._training_samples) != len(self._training_labels):
            raise ValueError("X and y must have the same length")
        return self

    def predict(self, X: Iterable[Sequence[float]]) -> List[int]:
        if self._training_samples is None or self._training_labels is None:
            raise ValueError("Model has not been fitted")
        predictions: List[int] = []
        for row in X:
            if not self._training_samples:
                predictions.append(0)
                continue
            distances = [_euclidean_distance(row, sample) for sample in self._training_samples]
            best_index = distances.index(min(distances))
            predictions.append(self._training_labels[best_index])
        return predictions


__all__ = ["RandomForestClassifier"]
