"""Tests for cmpg.mrm — reliability field output validity."""

import numpy as np
import pandas as pd
import pytest

from cmpg.schema import validate_input
from cmpg.classify import classify_states, extract_attributes
from cmpg.spatial import build_cell_table
from cmpg.mrm import build_mrm, MRMField, bin_point_cloud


# ── Fixtures ──────────────────────────────────────────────────────────────────

def make_cell_table(seed=0):
    rng = np.random.default_rng(seed)
    n = 1000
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
    ct = build_cell_table(df, n_radial=4, n_angular=8, max_range=55.0, min_samples=1)
    return ct


# ── build_mrm ─────────────────────────────────────────────────────────────────

def test_build_mrm_returns_fitted():
    ct = make_cell_table()
    mrm = build_mrm(ct)
    assert mrm._fitted


def test_mrm_query_returns_pair_in_unit_interval():
    ct = make_cell_table()
    mrm = build_mrm(ct)
    for x, y in [(0.0, 0.0), (10.0, 5.0), (-30.0, 20.0), (5.0, -45.0)]:
        s_c, s_l = mrm.query(x, y)
        assert 0.0 <= s_c <= 1.0, f"S_C={s_c} out of range at ({x},{y})"
        assert 0.0 <= s_l <= 1.0, f"S_L={s_l} out of range at ({x},{y})"


def test_mrm_unfitted_raises():
    mrm = MRMField()
    with pytest.raises(RuntimeError, match="fit"):
        mrm.query(0.0, 0.0)


# ── to_grid ───────────────────────────────────────────────────────────────────

def test_to_grid_shape():
    ct = make_cell_table()
    mrm = build_mrm(ct)
    grid = mrm.to_grid(H=10, W=10)
    assert grid.shape == (2, 10, 10)


def test_to_grid_values_in_unit_interval():
    ct = make_cell_table()
    mrm = build_mrm(ct)
    grid = mrm.to_grid(H=8, W=8)
    assert grid.min() >= 0.0
    assert grid.max() <= 1.0


def test_to_grid_requires_fit():
    mrm = MRMField()
    with pytest.raises(RuntimeError, match="fit"):
        mrm.to_grid(H=4, W=4)


# ── regressor variants ────────────────────────────────────────────────────────

def test_random_forest_regressor():
    ct = make_cell_table()
    mrm = build_mrm(ct, regressor_kind="random_forest")
    s_c, s_l = mrm.query(5.0, 5.0)
    assert 0.0 <= s_c <= 1.0
    assert 0.0 <= s_l <= 1.0


# ── bin_point_cloud ───────────────────────────────────────────────────────────

def test_bin_point_cloud():
    rng = np.random.default_rng(42)
    pts = rng.uniform(-50, 50, (500, 3))
    r_edges = np.linspace(0, 60, 5)
    a_edges = np.linspace(-np.pi, np.pi, 5)
    counts = bin_point_cloud(pts, r_edges, a_edges)
    assert counts.shape == (4, 4)
    assert counts.sum() <= 500   # all pts may not fall in range
    assert (counts >= 0).all()
