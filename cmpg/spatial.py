"""
Stage 2a: BEV polar-grid MDS and Joint Coverage computation.

Partitions the bird's-eye-view plane into polar grid cells, then computes
per-cell modality recall rates, the Modality Dominance Score (MDS), and
Joint Coverage.

Paper equations implemented:
  eq. 1  R_C(g) = (N_BOTH + N_CAM) / N_total
  eq. 2  R_L(g) = (N_BOTH + N_LID) / N_total
  eq. 3  MDS(g) = R_C(g) - R_L(g)          ∈ [-1, 1]
  eq. 4  Cov(g) = 1 - N_NEI / N_total       ∈ [0, 1]
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from cmpg.classify import classify_states, extract_attributes, CMPG_STATES


def polar_grid(
    df: pd.DataFrame,
    n_radial: int = 6,
    n_angular: int = 12,
    max_range: float = 60.0,
    min_samples: int = 30,
) -> pd.DataFrame:
    """Bin objects into polar-grid cells and count CMPG states per cell.

    Cells with fewer than ``min_samples`` objects are dropped (documented
    design choice: under-filled cells produce statistically unreliable recall
    estimates; merging would obscure spatial structure, so we drop them).

    Parameters
    ----------
    df : pd.DataFrame
        Table with ``cmpg_state``, ``distance``, and ``azimuth`` columns.
        Run ``classify_states`` and ``extract_attributes`` first.
    n_radial : int
        Number of radial rings. Edges are linearly spaced from 0 to ``max_range``.
    n_angular : int
        Number of angular sectors. Edges span [-π, π).
    max_range : float
        Maximum range in metres. Objects beyond this are excluded.
    min_samples : int
        Minimum number of objects per cell to keep. Default 30 (paper value).

    Returns
    -------
    pd.DataFrame
        One row per valid cell with columns:
        ``r_idx, a_idx, r_lo, r_hi, a_lo, a_hi,
          N_BOTH, N_CAM, N_LID, N_NEI, N_total``.
    """
    required = {"cmpg_state", "distance", "azimuth"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing columns {missing}. Run classify_states + extract_attributes first."
        )

    df = df[df["distance"] <= max_range].copy()

    r_edges = np.linspace(0.0, max_range, n_radial + 1)
    a_edges = np.linspace(-np.pi, np.pi, n_angular + 1)

    r_idx = np.clip(
        np.digitize(df["distance"].values, r_edges) - 1, 0, n_radial - 1
    )
    # wrap azimuth to [-π, π)
    az = df["azimuth"].values
    az = np.where(az >= np.pi, az - 2 * np.pi, az)
    a_idx = np.clip(
        np.digitize(az, a_edges) - 1, 0, n_angular - 1
    )

    state = df["cmpg_state"].values

    records = []
    for ri in range(n_radial):
        for ai in range(n_angular):
            mask = (r_idx == ri) & (a_idx == ai)
            n_total = int(mask.sum())
            if n_total < min_samples:
                continue
            cell_states = state[mask]
            records.append(
                {
                    "r_idx": ri,
                    "a_idx": ai,
                    "r_lo": float(r_edges[ri]),
                    "r_hi": float(r_edges[ri + 1]),
                    "a_lo": float(a_edges[ai]),
                    "a_hi": float(a_edges[ai + 1]),
                    "N_BOTH": int((cell_states == "BOTH").sum()),
                    "N_CAM": int((cell_states == "CAM_ONLY").sum()),
                    "N_LID": int((cell_states == "LIDAR_ONLY").sum()),
                    "N_NEI": int((cell_states == "NEITHER").sum()),
                    "N_total": n_total,
                }
            )

    if not records:
        raise ValueError(
            "No cells passed the min_samples threshold. "
            "Try reducing n_radial/n_angular or min_samples, or supply more data."
        )

    return pd.DataFrame(records)


def compute_recalls(cell_table: pd.DataFrame) -> pd.DataFrame:
    """Add per-cell camera and LiDAR recall columns.

    Implements paper eq. 1 (R_C) and eq. 2 (R_L).

    Parameters
    ----------
    cell_table : pd.DataFrame
        Output of ``polar_grid``.

    Returns
    -------
    pd.DataFrame
        Same table with ``R_C`` and ``R_L`` columns added.
    """
    ct = cell_table.copy()
    nt = ct["N_total"].values.astype(float)
    ct["R_C"] = (ct["N_BOTH"].values + ct["N_CAM"].values) / nt   # eq. 1
    ct["R_L"] = (ct["N_BOTH"].values + ct["N_LID"].values) / nt   # eq. 2
    return ct


def compute_mds(cell_table: pd.DataFrame) -> pd.DataFrame:
    """Add the Modality Dominance Score column.

    Implements paper eq. 3: MDS(g) = R_C(g) − R_L(g) ∈ [-1, 1].

    Requires ``R_C`` and ``R_L`` to be present (call ``compute_recalls`` first).

    Parameters
    ----------
    cell_table : pd.DataFrame
        Cell table with ``R_C`` and ``R_L`` columns.

    Returns
    -------
    pd.DataFrame
        Same table with ``MDS`` column added.
    """
    ct = cell_table.copy()
    ct["MDS"] = ct["R_C"].values - ct["R_L"].values   # eq. 3
    return ct


def compute_coverage(cell_table: pd.DataFrame) -> pd.DataFrame:
    """Add the Joint Coverage column.

    Implements paper eq. 4: Cov(g) = 1 − N_NEI / N_total ∈ [0, 1].

    Parameters
    ----------
    cell_table : pd.DataFrame
        Cell table with ``N_NEI`` and ``N_total`` columns.

    Returns
    -------
    pd.DataFrame
        Same table with ``Cov`` column added.
    """
    ct = cell_table.copy()
    ct["Cov"] = 1.0 - ct["N_NEI"].values / ct["N_total"].values.astype(float)   # eq. 4
    return ct


def build_cell_table(
    df: pd.DataFrame,
    n_radial: int = 6,
    n_angular: int = 12,
    max_range: float = 60.0,
    min_samples: int = 30,
) -> pd.DataFrame:
    """Convenience wrapper: polar_grid → recalls → MDS → Cov in one call.

    Parameters
    ----------
    df : pd.DataFrame
        Classified + attribute-enriched table.
    n_radial, n_angular, max_range, min_samples
        Forwarded to ``polar_grid``.

    Returns
    -------
    pd.DataFrame
        Cell table with R_C, R_L, MDS, Cov columns.
    """
    ct = polar_grid(df, n_radial=n_radial, n_angular=n_angular,
                    max_range=max_range, min_samples=min_samples)
    ct = compute_recalls(ct)
    ct = compute_mds(ct)
    ct = compute_coverage(ct)
    return ct


def azimuthal_profile(
    df: pd.DataFrame,
    n_sectors: int = 8,
    max_range: float = 60.0,
    min_samples: int = 10,
) -> pd.DataFrame:
    """Mean MDS per angular sector for front/rear analysis.

    Parameters
    ----------
    df : pd.DataFrame
        Classified + attribute-enriched table.
    n_sectors : int
        Number of angular slices spanning [-π, π).
    max_range : float
        Objects beyond this range are excluded.
    min_samples : int
        Minimum objects per sector to include.

    Returns
    -------
    pd.DataFrame
        Columns: ``sector, a_center_deg, mean_MDS, mean_R_C, mean_R_L, N``.
    """
    df_in = df[df["distance"] <= max_range].copy()
    az = df_in["azimuth"].values
    a_edges = np.linspace(-np.pi, np.pi, n_sectors + 1)
    a_idx = np.clip(np.digitize(az, a_edges) - 1, 0, n_sectors - 1)

    records = []
    state = df_in["cmpg_state"].values
    for si in range(n_sectors):
        mask = a_idx == si
        n = int(mask.sum())
        if n < min_samples:
            continue
        s = state[mask]
        n_both = int((s == "BOTH").sum())
        n_cam = int((s == "CAM_ONLY").sum())
        n_lid = int((s == "LIDAR_ONLY").sum())
        r_c = (n_both + n_cam) / n
        r_l = (n_both + n_lid) / n
        records.append(
            {
                "sector": si,
                "a_lo_deg": float(np.degrees(a_edges[si])),
                "a_hi_deg": float(np.degrees(a_edges[si + 1])),
                "a_center_deg": float(np.degrees(0.5 * (a_edges[si] + a_edges[si + 1]))),
                "mean_R_C": r_c,
                "mean_R_L": r_l,
                "mean_MDS": r_c - r_l,
                "N": n,
            }
        )
    return pd.DataFrame(records)
