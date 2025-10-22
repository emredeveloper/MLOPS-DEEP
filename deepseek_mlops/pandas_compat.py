"""Compatibility layer for optional pandas dependency."""
from __future__ import annotations

import csv
import importlib.util
import types
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union


def _has_pandas() -> bool:
    """Return ``True`` when pandas is importable in the environment."""

    return importlib.util.find_spec("pandas") is not None


if _has_pandas():  # pragma: no cover - exercised implicitly when pandas exists
    import pandas as pd  # type: ignore
else:
    class _TypesModule:
        @staticmethod
        def is_numeric_dtype(values: Iterable[Any]) -> bool:
            try:
                for value in values:
                    if value is None:
                        continue
                    float(value)
                return True
            except (TypeError, ValueError):
                return False

    class _NullVector:
        def __init__(self, values: List[int]):
            self._values = values

        def sum(self) -> int:
            return sum(self._values)

    class _NullMatrix:
        def __init__(self, mask: List[List[int]]):
            self._mask = mask

        def sum(self) -> _NullVector:
            column_sums = [sum(column) for column in zip(*self._mask)] if self._mask else []
            return _NullVector(list(column_sums))

    class DataFrame:
        """Very small DataFrame stand-in backed by Python lists."""

        def __init__(
            self,
            data: Optional[Union[Sequence[Sequence[Any]], Dict[str, Iterable[Any]]]] = None,
            columns: Optional[Sequence[str]] = None,
        ) -> None:
            if isinstance(data, dict):
                column_order = list(columns) if columns is not None else list(data.keys())
                rows = list(zip(*[list(data[col]) for col in column_order])) if column_order else []
                cols = column_order
            elif data is None:
                rows = []
                cols = list(columns) if columns is not None else []
            else:
                rows = [list(row) for row in data]
                if columns is None:
                    cols = [f"col_{idx}" for idx in range(len(rows[0]) if rows else 0)]
                else:
                    cols = list(columns)
            if rows and len(rows[0]) != len(cols):
                raise ValueError("Number of columns does not match data shape")
            self._columns = cols
            self._data = [list(row) for row in rows]

        @property
        def columns(self) -> List[str]:
            return list(self._columns)

        @property
        def empty(self) -> bool:
            return not self._data

        def __len__(self) -> int:
            return len(self._data)

        def __iter__(self):
            return iter(self._data)

        def __getitem__(self, key: Union[int, str, Sequence[str]]):
            if isinstance(key, int):
                return list(self._data[key])
            if isinstance(key, str):
                idx = self._columns.index(key)
                return [row[idx] for row in self._data]
            selected_indices = [self._columns.index(col) for col in key]
            new_rows = [[row[i] for i in selected_indices] for row in self._data]
            new_columns = [self._columns[i] for i in selected_indices]
            return DataFrame(new_rows, new_columns)

        def __setitem__(self, key: str, values: Iterable[Any]) -> None:
            values_list = list(values)
            if self._data and len(values_list) != len(self._data):
                raise ValueError("Column length must match DataFrame length")
            if not self._data:
                self._data = [[value] for value in values_list]
                self._columns = [key]
                return
            if key in self._columns:
                idx = self._columns.index(key)
                for row, value in zip(self._data, values_list):
                    row[idx] = value
            else:
                self._columns.append(key)
                for row, value in zip(self._data, values_list):
                    row.append(value)

        def drop(self, columns: Sequence[str]):
            indices_to_drop = {self._columns.index(col) for col in columns}
            new_columns = [col for i, col in enumerate(self._columns) if i not in indices_to_drop]
            new_rows = [[value for i, value in enumerate(row) if i not in indices_to_drop] for row in self._data]
            return DataFrame(new_rows, new_columns)

        def isnull(self) -> _NullMatrix:
            mask: List[List[int]] = []
            for row in self._data:
                mask_row = []
                for value in row:
                    is_nan = isinstance(value, float) and value != value
                    mask_row.append(1 if value is None or is_nan else 0)
                mask.append(mask_row)
            return _NullMatrix(mask)

    def read_csv(path: Union[str, Path]) -> DataFrame:
        with open(path, "r", newline="") as fh:
            reader = csv.reader(fh)
            rows = list(reader)
        if not rows:
            return DataFrame()
        header, *data_rows = rows
        parsed_rows: List[List[Any]] = []
        for row in data_rows:
            parsed_row: List[Any] = []
            for value in row:
                try:
                    parsed_row.append(float(value))
                except ValueError:
                    parsed_row.append(value)
            parsed_rows.append(parsed_row)
        return DataFrame(parsed_rows, header)

    pd = types.SimpleNamespace(  # type: ignore
        DataFrame=DataFrame,
        read_csv=read_csv,
        api=types.SimpleNamespace(types=_TypesModule()),
    )

__all__ = ["pd"]
