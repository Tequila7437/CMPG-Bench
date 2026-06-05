"""
Input schema validation for CMPG-Bench.

The user supplies one CSV or parquet table — one row per ground-truth object —
with the columns defined in docs/input_format.md.  This module validates that
table and computes the two derived spatial columns (distance, azimuth).
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd

# ── Required columns and their expected dtypes (broad; validated further below)
REQUIRED_COLUMNS = {
    "frame_id": None,           # str or int — any
    "obj_id": None,             # str or int — any
    "x": float,
    "y": float,
    "cam_detected": None,       # bool or int 0/1
    "lidar_detected": None,     # bool or int 0/1
    "category": str,
    "lidar_pts": int,
    "box_volume": float,
}

OPTIONAL_COLUMNS = {"visibility", "dataset"}


def validate_input(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalise the user-supplied detection-match table.

    Parameters
    ----------
    df : pd.DataFrame
        Raw input table. One row per GT object.

    Returns
    -------
    pd.DataFrame
        Cleaned table with correct dtypes, boolean detection flags, and the
        derived columns ``distance`` and ``azimuth`` (radians) added.

    Raises
    ------
    ValueError
        Clear message for any schema violation (missing columns, bad ranges,
        non-finite values, etc.).
    """
    df = df.copy()

    # 1. Required columns present?
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(
            f"Input table is missing required column(s): {sorted(missing)}.\n"
            f"See docs/input_format.md for the full column specification."
        )

    # 2. Numeric columns finite and in valid range
    for col in ("x", "y"):
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"Column '{col}' must be numeric.")
        if df[col].isna().any():
            raise ValueError(f"Column '{col}' contains NaN values.")
        if not np.isfinite(df[col].values).all():
            raise ValueError(f"Column '{col}' contains non-finite values.")

    if not pd.api.types.is_numeric_dtype(df["lidar_pts"]):
        raise ValueError("Column 'lidar_pts' must be numeric (integer count).")
    if (df["lidar_pts"] < 0).any():
        raise ValueError("Column 'lidar_pts' must be >= 0 (got negative values).")

    if not pd.api.types.is_numeric_dtype(df["box_volume"]):
        raise ValueError("Column 'box_volume' must be numeric.")
    if (df["box_volume"] <= 0).any():
        raise ValueError("Column 'box_volume' must be > 0.")

    # 3. Detection flags → bool
    for col in ("cam_detected", "lidar_detected"):
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            pass
        elif pd.api.types.is_numeric_dtype(s):
            unique_vals = set(s.dropna().unique())
            if not unique_vals.issubset({0, 1}):
                raise ValueError(
                    f"Column '{col}' must contain only 0/1 (or bool). "
                    f"Got unexpected values: {unique_vals - {0, 1}}"
                )
            df[col] = df[col].astype(bool)
        else:
            raise ValueError(
                f"Column '{col}' must be bool or integer 0/1, got dtype {s.dtype}."
            )

    # 4. category must be non-empty strings
    df["category"] = df["category"].astype(str)
    if df["category"].str.strip().eq("").any():
        raise ValueError("Column 'category' contains empty strings.")

    # 5. lidar_pts and box_volume dtype coercion
    df["lidar_pts"] = df["lidar_pts"].astype(int)
    df["box_volume"] = df["box_volume"].astype(float)

    # 6. Derive distance and azimuth (always recompute so callers don't need them)
    df["distance"] = np.sqrt(df["x"].values ** 2 + df["y"].values ** 2)
    df["azimuth"] = np.arctan2(df["y"].values, df["x"].values)

    return df


def load_csv(path: str, **kwargs) -> pd.DataFrame:
    """Load and validate a CSV input table.

    Parameters
    ----------
    path : str
        Path to the CSV file.
    **kwargs
        Forwarded to ``pandas.read_csv``.

    Returns
    -------
    pd.DataFrame
        Validated table with derived columns.
    """
    df = pd.read_csv(path, **kwargs)
    return validate_input(df)


def load_parquet(path: str, **kwargs) -> pd.DataFrame:
    """Load and validate a parquet input table.

    Parameters
    ----------
    path : str
        Path to the parquet file.
    **kwargs
        Forwarded to ``pandas.read_parquet``.

    Returns
    -------
    pd.DataFrame
        Validated table with derived columns.
    """
    df = pd.read_parquet(path, **kwargs)
    return validate_input(df)
