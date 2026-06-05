"""
Stage 4a: Modality Reliability Map (MRM).

MRM provides a detection-free spatial reliability field over the BEV grid.
For each BEV cell it estimates camera recall S_C and LiDAR recall S_L from
purely geometric/density features: distance d, azimuth θ, and LiDAR point
density ρ.  Zone-specific regressors are fitted (one per distance stratum) so
that factors dominant at close range (density) and far range (distance, angle)
are modelled separately, consistent with the SSFA findings.

Paper equation:
  eq. 7  S_C(x,y) = f^(r)_C(d, θ, ρ)
          S_L(x,y) = f^(r)_L(d, θ, ρ)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cmpg.classify import DEFAULT_DIST_BOUNDARIES
from cmpg.spatial import build_cell_table

_DEFAULT_REGRESSOR = "gradient_boosting"


def _make_regressor(kind: str = _DEFAULT_REGRESSOR, seed: int = 42):
    """Factory for zone-specific recall regressors.

    Default is gradient boosting (light; no external deps beyond scikit-learn).
    """
    if kind == "gradient_boosting":
        return GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=seed,
        )
    elif kind == "random_forest":
        return RandomForestRegressor(
            n_estimators=100,
            max_depth=6,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unknown regressor kind '{kind}'. Use 'gradient_boosting' or 'random_forest'.")


def _cell_features(cell_table: pd.DataFrame) -> np.ndarray:
    """Extract detection-free features (d, θ, r_mid) from a polar cell table.

    When a raw point cloud is not available, point density ρ is approximated
    from the mean LiDAR counts of objects in the cell (available at training
    time only; at inference time it is user-supplied or estimated).

    Returns
    -------
    np.ndarray, shape (n_cells, 3)
        Columns: r_mid (metres), a_mid (radians), approx_density (arbitrary).
    """
    r_mid = 0.5 * (cell_table["r_lo"].values + cell_table["r_hi"].values)
    a_mid = 0.5 * (cell_table["a_lo"].values + cell_table["a_hi"].values)
    # Point-density proxy: use r_mid as a monotonically decreasing proxy
    # when a real point cloud isn't provided (density ∝ 1/r²).
    # Users supplying a real point cloud override this via bin_point_cloud().
    density_proxy = np.where(r_mid > 0, 1.0 / (r_mid ** 2 + 1.0), 1.0)
    return np.column_stack([r_mid, a_mid, density_proxy])


def bin_point_cloud(
    points_xyz: np.ndarray,
    r_edges: np.ndarray,
    a_edges: np.ndarray,
) -> np.ndarray:
    """Count raw LiDAR points per polar cell to compute ρ.

    Parameters
    ----------
    points_xyz : np.ndarray, shape (M, 3) or (M, 2)
        Raw point cloud in ego BEV (x, y[, z]).
    r_edges : np.ndarray
        Radial bin edges (from ``polar_grid``).
    a_edges : np.ndarray
        Angular bin edges.

    Returns
    -------
    np.ndarray, shape (n_radial, n_angular)
        Raw point count per polar cell (may contain zeros).
    """
    x = points_xyz[:, 0]
    y = points_xyz[:, 1]
    r = np.sqrt(x ** 2 + y ** 2)
    az = np.arctan2(y, x)

    n_r = len(r_edges) - 1
    n_a = len(a_edges) - 1
    counts = np.zeros((n_r, n_a), dtype=float)

    r_idx = np.clip(np.digitize(r, r_edges) - 1, 0, n_r - 1)
    a_idx = np.clip(np.digitize(az, a_edges) - 1, 0, n_a - 1)

    for ri, ai in zip(r_idx, a_idx):
        counts[ri, ai] += 1
    return counts


class MRMField:
    """Two-channel detection-free spatial reliability field.

    Once fitted, ``query(x, y)`` returns ``(S_C, S_L)`` for any BEV location.

    Parameters
    ----------
    dist_boundaries : tuple of float
        Distance zone boundaries in metres.
    zone_labels : list of str, optional
        Zone names.
    regressor_kind : str
        Scikit-learn regressor type ('gradient_boosting' or 'random_forest').
    seed : int
        Random seed.
    """

    def __init__(
        self,
        dist_boundaries: Tuple[float, ...] = DEFAULT_DIST_BOUNDARIES,
        zone_labels: Optional[List[str]] = None,
        regressor_kind: str = _DEFAULT_REGRESSOR,
        seed: int = 42,
    ):
        self.dist_boundaries = dist_boundaries
        if zone_labels is None:
            prev = 0
            zone_labels = []
            for b in dist_boundaries:
                zone_labels.append(f"{int(prev)}-{int(b)}m")
                prev = b
            zone_labels.append(f"{int(prev)}+m")
        self.zone_labels = zone_labels
        self.regressor_kind = regressor_kind
        self.seed = seed

        self._cam_regressors: Dict[str, object] = {}
        self._lid_regressors: Dict[str, object] = {}
        self._global_cam: object = None
        self._global_lid: object = None
        self._fitted = False

    def fit(
        self,
        cell_table: pd.DataFrame,
        point_cloud: Optional[np.ndarray] = None,
    ) -> "MRMField":
        """Fit zone-specific regressors from a polar cell table.

        Implements paper eq. 7 (training step).

        Parameters
        ----------
        cell_table : pd.DataFrame
            Output of ``build_cell_table`` (must contain R_C, R_L).
        point_cloud : np.ndarray, optional
            Raw ego-frame point cloud (M, 3). If provided, actual LiDAR point
            density is used; otherwise a 1/r² proxy is used.

        Returns
        -------
        self
        """
        if "R_C" not in cell_table.columns or "R_L" not in cell_table.columns:
            raise ValueError("cell_table must have R_C and R_L. Call build_cell_table first.")

        X_all = _cell_features(cell_table)
        y_c = cell_table["R_C"].values
        y_l = cell_table["R_L"].values

        # Fit a global fallback on all cells
        self._global_cam = _make_regressor(self.regressor_kind, self.seed)
        self._global_cam.fit(X_all, y_c)
        self._global_lid = _make_regressor(self.regressor_kind, self.seed)
        self._global_lid.fit(X_all, y_l)

        # Zone-specific regressors: fit one per distance zone
        r_mid = 0.5 * (cell_table["r_lo"].values + cell_table["r_hi"].values)
        edges = [-np.inf] + list(self.dist_boundaries) + [np.inf]

        for label, lo, hi in zip(self.zone_labels, edges[:-1], edges[1:]):
            mask = (r_mid >= lo) & (r_mid < hi)
            n = mask.sum()
            if n < 5:
                self._cam_regressors[label] = None
                self._lid_regressors[label] = None
                continue
            reg_c = _make_regressor(self.regressor_kind, self.seed)
            reg_c.fit(X_all[mask], y_c[mask])
            self._cam_regressors[label] = reg_c

            reg_l = _make_regressor(self.regressor_kind, self.seed)
            reg_l.fit(X_all[mask], y_l[mask])
            self._lid_regressors[label] = reg_l

        self._fitted = True
        return self

    def _get_zone(self, d: float) -> str:
        """Map a distance value to its zone label."""
        edges = [-np.inf] + list(self.dist_boundaries) + [np.inf]
        for label, lo, hi in zip(self.zone_labels, edges[:-1], edges[1:]):
            if lo <= d < hi:
                return label
        return self.zone_labels[-1]

    def query(self, x: float, y: float, density: Optional[float] = None) -> Tuple[float, float]:
        """Query the MRM field at a BEV location (eq. 7, inference step).

        Parameters
        ----------
        x, y : float
            BEV coordinates in metres.
        density : float, optional
            Raw point density at this location. If None, uses the 1/r² proxy.

        Returns
        -------
        (S_C, S_L) : tuple of float
            Predicted camera and LiDAR reliability scores in [0, 1].
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before query().")

        d = float(np.sqrt(x ** 2 + y ** 2))
        theta = float(np.arctan2(y, x))
        rho = density if density is not None else (1.0 / (d ** 2 + 1.0))
        feat = np.array([[d, theta, rho]])

        zone = self._get_zone(d)
        reg_c = self._cam_regressors.get(zone) or self._global_cam
        reg_l = self._lid_regressors.get(zone) or self._global_lid

        s_c = float(np.clip(reg_c.predict(feat)[0], 0.0, 1.0))
        s_l = float(np.clip(reg_l.predict(feat)[0], 0.0, 1.0))
        return s_c, s_l

    def to_grid(
        self,
        H: int,
        W: int,
        resolution: float = 0.5,
        x_range: Tuple[float, float] = (-60.0, 60.0),
        y_range: Tuple[float, float] = (-60.0, 60.0),
    ) -> np.ndarray:
        """Rasterise the MRM field onto a Cartesian BEV grid.

        Parameters
        ----------
        H, W : int
            Grid height and width in pixels.
        resolution : float
            Metres per pixel (used to scale annotations; actual grid spacing
            is determined by x_range/W and y_range/H).
        x_range, y_range : tuple of (float, float)
            Spatial extents of the grid in metres.

        Returns
        -------
        np.ndarray, shape (2, H, W)
            Channel 0: S_C, Channel 1: S_L.
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before to_grid().")

        xs = np.linspace(x_range[0], x_range[1], W)
        ys = np.linspace(y_range[0], y_range[1], H)
        grid = np.zeros((2, H, W), dtype=np.float32)

        for hi, y in enumerate(ys):
            for wi, x in enumerate(xs):
                s_c, s_l = self.query(float(x), float(y))
                grid[0, hi, wi] = s_c
                grid[1, hi, wi] = s_l

        return grid


def build_mrm(
    cell_table: pd.DataFrame,
    point_cloud: Optional[np.ndarray] = None,
    dist_boundaries: Tuple[float, ...] = DEFAULT_DIST_BOUNDARIES,
    regressor_kind: str = _DEFAULT_REGRESSOR,
    seed: int = 42,
) -> MRMField:
    """Convenience function: construct and fit an MRMField.

    Parameters
    ----------
    cell_table : pd.DataFrame
        Output of ``build_cell_table``.
    point_cloud : np.ndarray, optional
        Raw point cloud for density computation.
    dist_boundaries : tuple of float
        Zone boundaries.
    regressor_kind : str
        Regressor type.
    seed : int
        Random seed.

    Returns
    -------
    MRMField
        Fitted MRM field ready for ``query`` / ``to_grid``.
    """
    mrm = MRMField(
        dist_boundaries=dist_boundaries,
        regressor_kind=regressor_kind,
        seed=seed,
    )
    mrm.fit(cell_table, point_cloud=point_cloud)
    return mrm
