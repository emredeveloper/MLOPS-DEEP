"""Simplified dataset utilities mimicking a subset of ``sklearn.datasets``."""
from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import List, Sequence, Tuple


@dataclass
class _IrisDataset:
    data: List[List[float]]
    target: List[int]
    feature_names: List[str]


def load_iris() -> _IrisDataset:
    """Return a tiny in-memory Iris dataset."""

    feature_names = [
        "sepal length (cm)",
        "sepal width (cm)",
        "petal length (cm)",
        "petal width (cm)",
    ]
    # Minimal but representative subset of the Iris dataset.
    data = [
        [5.1, 3.5, 1.4, 0.2],
        [4.9, 3.0, 1.4, 0.2],
        [5.8, 2.7, 5.1, 1.9],
        [6.0, 2.2, 5.0, 1.5],
        [5.6, 2.8, 4.9, 2.0],
        [6.3, 3.3, 6.0, 2.5],
        [5.0, 3.4, 1.5, 0.2],
        [6.7, 3.1, 4.7, 1.5],
        [5.6, 2.9, 3.6, 1.3],
        [6.2, 2.9, 4.3, 1.3],
        [5.9, 3.0, 5.1, 1.8],
        [6.4, 2.9, 4.3, 1.3],
        [5.5, 2.3, 4.0, 1.3],
        [6.5, 3.0, 5.2, 2.0],
        [4.7, 3.2, 1.3, 0.2],
    ]
    target = [0, 0, 2, 2, 1, 2, 0, 1, 1, 1, 2, 1, 1, 2, 0]
    return _IrisDataset(data=data, target=target, feature_names=feature_names)


def make_classification(
    n_samples: int,
    n_features: int,
    random_state: int | None = None,
) -> Tuple[List[List[float]], List[int]]:
    """Generate a toy binary classification problem.

    The implementation intentionally mimics the signature of the real
    ``sklearn.datasets.make_classification`` function but keeps the behaviour
    simple – it just samples random feature vectors and assigns binary labels.
    """

    rng = Random(random_state)
    samples: List[List[float]] = []
    labels: List[int] = []
    for _ in range(n_samples):
        row = [rng.random() for _ in range(n_features)]
        samples.append(row)
        labels.append(rng.randint(0, 1))
    return samples, labels


__all__ = ["load_iris", "make_classification"]
