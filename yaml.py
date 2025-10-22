"""Very small subset of PyYAML's ``safe_load`` functionality."""
from __future__ import annotations

from typing import Any, Dict


def safe_load(stream) -> Dict[str, Any]:
    if hasattr(stream, "read"):
        text = stream.read()
    else:
        text = str(stream)
    result: Dict[str, Any] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if value.startswith("\"") and value.endswith("\""):
            value = value[1:-1]
        else:
            lowered = value.lower()
            if lowered in {"true", "false"}:
                value = lowered == "true"
            else:
                try:
                    if "." in value:
                        value = float(value)
                    else:
                        value = int(value)
                except ValueError:
                    pass
        result[key] = value
    return result
