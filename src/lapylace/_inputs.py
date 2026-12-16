"""Row-aligned inputs outside the Formulaic design."""

import numpy as np
import pandas as pd


def aligned(data: pd.DataFrame, index: pd.Index, values, name: str) -> np.ndarray:
    if isinstance(values, str):
        if values not in data:
            raise ValueError(f"Missing {name} column {values!r}")
        values = data[values]
    array = np.asarray(values)
    if array.shape != (len(data),):
        raise ValueError(f"Provide one {name} per input row")
    if not index.equals(data.index):
        if not data.index.is_unique:
            raise ValueError(f"Use a unique index to align {name} after dropping missing rows")
        array = array[data.index.get_indexer(index)]
    return array


def log_offset(data, index, offset, exposure):
    if offset is not None and exposure is not None:
        raise ValueError("Specify only one of offset or exposure")
    raw = exposure is not None
    values = aligned(data, index, exposure if raw else offset, "exposure" if raw else "offset")
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("offset and exposure must be finite")
    if raw:
        if np.any(values <= 0):
            raise ValueError("exposure must be positive")
        return np.log(values)
    return values
