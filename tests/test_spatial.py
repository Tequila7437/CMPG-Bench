"""Tests for cmpg.spatial — formula correctness on hand-checked toy inputs."""

import numpy as np
import pandas as pd
import pytest

from cmpg.schema import validate_input
from cmpg.classify import classify_states, extract_attributes
from cmpg.spatial import (
    polar_grid,
    compute_recalls,
    compute_mds,
    compute_coverage,
    build_cell_table,
    azimuthal_profile,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _single_cell_df(n_both, n_cam, n_lid, n_nei, r=5.0):
    """Build a DataFrame whose objects all fall in the same polar cell."""
    rows = (
        [{"cam_detected": True,  "lidar_detected": True}]  * n_both +
        [{"cam_detected": True,  "lidar_detected": False}] * n_cam  +
        [{"cam_detected": False, "lidar_detected": True}]  * n_lid  +
        [{"cam_detected": False, "lidar_detected": False}] * n_nei
    )
    n = len(rows)
    df = pd.DataFrame(rows)
    df["frame_id"] = 0
    df["obj_id"]   = np.arange(n)
    # All objects at same radius and same azimuth → same cell
    df["x"] = r
    df["y"] = 0.0
    df["category"]   = "car"
    df["lidar_pts"]  = 10
    df["box_volume"] = 5.0
    df = validate_input(df)
    df = classify_states(df)
    df = extract_attributes(df)
    return df


# ── Test polar_grid ───────────────────────────────────────────────────────────

def test_polar_grid_returns_dataframe():
    df = _single_cell_df(50, 0, 0, 0, r=5.0)
    ct = polar_grid(df, n_radial=2, n_angular=2, max_range=20.0, min_samples=1)
    assert isinstance(ct, pd.DataFrame)
    assert len(ct) >= 1


def test_polar_grid_min_samples_filter():
    # Only 5 objects → no cell should survive min_samples=30
    df = _single_cell_df(5, 0, 0, 0, r=5.0)
    with pytest.raises(ValueError, match="min_samples"):
        polar_grid(df, n_radial=2, n_angular=2, max_range=20.0, min_samples=30)


# ── Formula correctness on hand-checked toy cell ──────────────────────────────

def test_recall_formula_eq1_eq2():
    """
    Toy cell: N_BOTH=40, N_CAM=20, N_LID=10, N_NEI=30  → N_total=100
    R_C = (40+20)/100 = 0.60   (paper eq. 1)
    R_L = (40+10)/100 = 0.50   (paper eq. 2)
    """
    df = _single_cell_df(n_both=40, n_cam=20, n_lid=10, n_nei=30, r=5.0)
    ct = polar_grid(df, n_radial=2, n_angular=4, max_range=20.0, min_samples=1)
    ct = compute_recalls(ct)
    assert abs(ct["R_C"].iloc[0] - 0.60) < 1e-9
    assert abs(ct["R_L"].iloc[0] - 0.50) < 1e-9


def test_mds_formula_eq3():
    """
    Using the toy cell above: MDS = 0.60 - 0.50 = 0.10  (paper eq. 3)
    """
    df = _single_cell_df(n_both=40, n_cam=20, n_lid=10, n_nei=30, r=5.0)
    ct = polar_grid(df, n_radial=2, n_angular=4, max_range=20.0, min_samples=1)
    ct = compute_recalls(ct)
    ct = compute_mds(ct)
    assert abs(ct["MDS"].iloc[0] - 0.10) < 1e-9


def test_coverage_formula_eq4():
    """
    Using the toy cell: Cov = 1 - 30/100 = 0.70  (paper eq. 4)
    """
    df = _single_cell_df(n_both=40, n_cam=20, n_lid=10, n_nei=30, r=5.0)
    ct = polar_grid(df, n_radial=2, n_angular=4, max_range=20.0, min_samples=1)
    ct = compute_coverage(ct)
    assert abs(ct["Cov"].iloc[0] - 0.70) < 1e-9


def test_mds_range():
    """MDS must stay within [-1, 1]."""
    df = _single_cell_df(n_both=20, n_cam=60, n_lid=0, n_nei=20, r=5.0)
    ct = polar_grid(df, n_radial=2, n_angular=4, max_range=20.0, min_samples=1)
    ct = compute_recalls(ct)
    ct = compute_mds(ct)
    assert (ct["MDS"].values >= -1.0).all()
    assert (ct["MDS"].values <= 1.0).all()


def test_coverage_range():
    """Cov must stay within [0, 1]."""
    df = _single_cell_df(n_both=0, n_cam=0, n_lid=0, n_nei=100, r=5.0)
    ct = polar_grid(df, n_radial=2, n_angular=4, max_range=20.0, min_samples=1)
    ct = compute_coverage(ct)
    assert (ct["Cov"].values >= 0.0).all()
    assert (ct["Cov"].values <= 1.0).all()
    # all NEITHER → coverage == 0
    assert abs(ct["Cov"].iloc[0] - 0.0) < 1e-9


def test_build_cell_table_pipeline():
    """Convenience wrapper produces a table with all expected columns."""
    rng = np.random.default_rng(99)
    n = 500
    df = pd.DataFrame(
        {
            "frame_id": np.arange(n),
            "obj_id": np.arange(n),
            "x": rng.uniform(-50, 50, n),
            "y": rng.uniform(-50, 50, n),
            "cam_detected": rng.integers(0, 2, n),
            "lidar_detected": rng.integers(0, 2, n),
            "category": "car",
            "lidar_pts": 10,
            "box_volume": 5.0,
        }
    )
    df = validate_input(df)
    df = classify_states(df)
    df = extract_attributes(df)
    ct = build_cell_table(df, n_radial=3, n_angular=6, max_range=60.0, min_samples=1)
    for col in ("R_C", "R_L", "MDS", "Cov"):
        assert col in ct.columns
    assert (ct["R_C"].between(0, 1)).all()
    assert (ct["R_L"].between(0, 1)).all()
    assert (ct["MDS"].between(-1, 1)).all()
    assert (ct["Cov"].between(0, 1)).all()


def test_azimuthal_profile_columns():
    rng = np.random.default_rng(1)
    n = 300
    df = pd.DataFrame(
        {
            "frame_id": np.arange(n),
            "obj_id": np.arange(n),
            "x": rng.uniform(-40, 40, n),
            "y": rng.uniform(-40, 40, n),
            "cam_detected": rng.integers(0, 2, n),
            "lidar_detected": rng.integers(0, 2, n),
            "category": "car",
            "lidar_pts": 5,
            "box_volume": 3.0,
        }
    )
    df = validate_input(df)
    df = classify_states(df)
    df = extract_attributes(df)
    profile = azimuthal_profile(df, n_sectors=4, min_samples=1)
    assert "mean_MDS" in profile.columns
    assert (profile["mean_MDS"].between(-1, 1)).all()
