"""
Stage 1: Perception-state classification and attribute extraction.

Each ground-truth object is assigned one of four CMPG perception states
based on whether the camera-only detector and the LiDAR-only detector
individually matched it (by BEV IoU > τ, which the user has already computed
before providing this table).
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from cmpg.schema import validate_input

# Canonical label order used throughout the package
CMPG_STATES = ["BOTH", "CAM_ONLY", "LIDAR_ONLY", "NEITHER"]

# Default distance bin boundaries (metres)
DEFAULT_DIST_BOUNDARIES: Tuple[float, ...] = (10.0, 30.0, 50.0)
DEFAULT_DIST_LABELS = ["0-10m", "10-30m", "30-50m", "50+m"]


def classify_states(df: pd.DataFrame) -> pd.DataFrame:
    """Assign a CMPG perception state to every object.

    State is determined by the logical combination of ``cam_detected``
    and ``lidar_detected`` (paper Table II structure).

    States
    ------
    BOTH        : cam ∧ lidar
    CAM_ONLY    : cam ∧ ¬lidar
    LIDAR_ONLY  : ¬cam ∧ lidar
    NEITHER     : ¬cam ∧ ¬lidar

    Parameters
    ----------
    df : pd.DataFrame
        Validated input table (pass through ``validate_input`` first).

    Returns
    -------
    pd.DataFrame
        Original table with an added ``cmpg_state`` categorical column.
    """
    df = df.copy()

    cam = df["cam_detected"].astype(bool)
    lid = df["lidar_detected"].astype(bool)

    conditions = [
        cam & lid,
        cam & ~lid,
        ~cam & lid,
        ~cam & ~lid,
    ]
    df["cmpg_state"] = pd.Categorical(
        np.select(conditions, CMPG_STATES, default="NEITHER"),
        categories=CMPG_STATES,
        ordered=False,
    )
    return df


def extract_attributes(df: pd.DataFrame) -> pd.DataFrame:
    """Derive spatial and physical attributes from the raw input columns.

    Derived columns added (overwrites if already present from ``validate_input``):
    - ``distance``  : sqrt(x² + y²)  metres from ego vehicle
    - ``azimuth``   : atan2(y, x)    radians  (-π, π]
    - ``azimuth_deg``: same in degrees

    The columns ``lidar_pts``, ``box_volume``, ``category``, and ``visibility``
    (if present) are the attribute vector used by downstream stages.

    Parameters
    ----------
    df : pd.DataFrame
        Table that has already passed ``validate_input``.

    Returns
    -------
    pd.DataFrame
        Table with derived columns added/refreshed.
    """
    df = df.copy()
    df["distance"] = np.sqrt(df["x"].values ** 2 + df["y"].values ** 2)
    df["azimuth"] = np.arctan2(df["y"].values, df["x"].values)
    df["azimuth_deg"] = np.degrees(df["azimuth"].values)
    return df


def bin_distance(
    d: "np.ndarray | pd.Series",
    boundaries: Tuple[float, ...] = DEFAULT_DIST_BOUNDARIES,
    labels: Optional[Sequence[str]] = None,
) -> pd.Categorical:
    """Bin a distance array into named range labels.

    Parameters
    ----------
    d : array-like
        Distance values in metres.
    boundaries : tuple of float
        Cut points that define N+1 bins for N boundaries.
        Default ``(10, 30, 50)`` → four bins: [0-10, 10-30, 30-50, 50+].
    labels : sequence of str, optional
        Labels for each bin. Length must be ``len(boundaries) + 1``.
        Defaults to ``["0-{b0}m", "{b0}-{b1}m", ..., "{bn}+m"]``.

    Returns
    -------
    pd.Categorical
        Categorical series of bin labels.

    Examples
    --------
    >>> bin_distance(np.array([5., 15., 35., 60.]))
    ['0-10m', '10-30m', '30-50m', '50+m']
    Categories (4, object): ['0-10m' < '10-30m' < '30-50m' < '50+m']
    """
    boundaries = tuple(float(b) for b in boundaries)
    if labels is None:
        labels = []
        prev = 0
        for b in boundaries:
            labels.append(f"{int(prev)}-{int(b)}m")
            prev = b
        labels.append(f"{int(prev)}+m")

    if len(labels) != len(boundaries) + 1:
        raise ValueError(
            f"len(labels)={len(labels)} must equal len(boundaries)+1="
            f"{len(boundaries) + 1}"
        )

    bins = [-np.inf] + list(boundaries) + [np.inf]
    return pd.cut(
        pd.Series(d).astype(float),
        bins=bins,
        labels=labels,
        right=False,          # [left, right)
        include_lowest=True,
    ).astype(pd.CategoricalDtype(categories=labels, ordered=True))


def cmpg_distribution(
    df: pd.DataFrame,
    by: Optional[str] = None,
    dist_boundaries: Tuple[float, ...] = DEFAULT_DIST_BOUNDARIES,
) -> pd.DataFrame:
    """Compute the percentage breakdown of CMPG states.

    Reproduces the *structure* of paper Table II, but computed entirely from
    the user-supplied data.  No paper numbers are hardcoded.

    Parameters
    ----------
    df : pd.DataFrame
        Table with a ``cmpg_state`` column (call ``classify_states`` first).
    by : str, optional
        Column to group by.  Pass ``"category"`` for per-class breakdown or
        ``"dist_bin"`` for per-distance breakdown.  If ``None``, returns
        the overall distribution only.
    dist_boundaries : tuple of float
        Bin edges for distance grouping (used when ``by="dist_bin"``).

    Returns
    -------
    pd.DataFrame
        Rows = groups (or ``["Overall"]`` if ``by=None``).
        Columns = CMPG states + ``N`` (count).
        Each CMPG-state column sums to 100 within each row.

    Raises
    ------
    ValueError
        If ``cmpg_state`` column is missing.
    """
    if "cmpg_state" not in df.columns:
        raise ValueError(
            "Column 'cmpg_state' not found. Call classify_states(df) first."
        )

    df = df.copy()

    if by == "dist_bin":
        if "distance" not in df.columns:
            df = extract_attributes(df)
        df["dist_bin"] = bin_distance(df["distance"], dist_boundaries)
        group_col = "dist_bin"
    else:
        group_col = by

    def _pct_row(sub: pd.DataFrame, label) -> dict:
        n = len(sub)
        counts = sub["cmpg_state"].value_counts()
        row = {"group": label, "N": n}
        for state in CMPG_STATES:
            row[state] = 100.0 * counts.get(state, 0) / n if n > 0 else 0.0
        return row

    rows = [_pct_row(df, "Overall")]

    if group_col is not None:
        for label, grp in df.groupby(group_col, observed=True):
            rows.append(_pct_row(grp, label))

    result = pd.DataFrame(rows).set_index("group")
    return result
