"""Simplified selection utilities mimicking ``sklearn.model_selection``."""
from __future__ import annotations

from random import Random
from typing import Iterable, List, Sequence, Tuple, TypeVar

T = TypeVar("T")


def _slice_sequence(values: Sequence[T], indices: Sequence[int]) -> List[T]:
    return [values[i] for i in indices]


def train_test_split(
    X: Sequence[T],
    y: Sequence[T],
    *,
    test_size: float = 0.25,
    random_state: int | None = None,
) -> Tuple[List[T], List[T], List[T], List[T]]:
    """Basic train/test split implementation."""

    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be between 0 and 1")
    if len(X) != len(y):
        raise ValueError("X and y must be of equal length")

    rng = Random(random_state)
    indices = list(range(len(X)))
    rng.shuffle(indices)
    test_count = max(1, int(len(X) * test_size))
    test_indices = indices[:test_count]
    train_indices = indices[test_count:]

    X_train = _slice_sequence(X, train_indices)
    X_test = _slice_sequence(X, test_indices)
    y_train = _slice_sequence(y, train_indices)
    y_test = _slice_sequence(y, test_indices)
    return X_train, X_test, y_train, y_test


__all__ = ["train_test_split"]
