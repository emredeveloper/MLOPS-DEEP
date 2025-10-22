"""Minimal joblib compatibility built on top of :mod:`pickle`."""
from __future__ import annotations

import pickle
from typing import Any


def dump(obj: Any, filename: str) -> None:
    with open(filename, "wb") as fh:
        pickle.dump(obj, fh)


def load(filename: str) -> Any:
    with open(filename, "rb") as fh:
        return pickle.load(fh)
