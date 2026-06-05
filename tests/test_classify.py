"""Tests for cmpg.classify and cmpg.schema."""

import numpy as np
import pandas as pd
import pytest

from cmpg.schema import validate_input
from cmpg.classify import (
    classify_states,
    extract_attributes,
    cmpg_distribution,
    bin_distance,
    CMPG_STATES,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def make_minimal_df(n: int = 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "frame_id": np.arange(n),
            "obj_id": np.arange(n),
            "x": rng.uniform(-50, 50, n),
            "y": rng.uniform(-50, 50, n),
            "cam_detected": rng.integers(0, 2, n),
            "lidar_detected": rng.integers(0, 2, n),
            "category": rng.choice(["car", "pedestrian", "truck"], n),
            "lidar_pts": rng.integers(0, 200, n),
            "box_volume": rng.uniform(0.5, 50.0, n),
        }
    )


# ── schema tests ──────────────────────────────────────────────────────────────

def test_validate_input_adds_derived_columns():
    df = make_minimal_df()
    out = validate_input(df)
    assert "distance" in out.columns
    assert "azimuth" in out.columns
    assert (out["distance"] >= 0).all()


def test_validate_input_rejects_missing_column():
    df = make_minimal_df().drop(columns=["box_volume"])
    with pytest.raises(ValueError, match="box_volume"):
        validate_input(df)


def test_validate_input_rejects_negative_lidar_pts():
    df = make_minimal_df()
    df.loc[0, "lidar_pts"] = -1
    with pytest.raises(ValueError, match="lidar_pts"):
        validate_input(df)


def test_validate_input_rejects_nonbinary_detection_flag():
    df = make_minimal_df()
    df["cam_detected"] = 2  # not 0/1
    with pytest.raises(ValueError, match="cam_detected"):
        validate_input(df)


# ── classify_states tests ─────────────────────────────────────────────────────

def test_classify_states_all_four():
    rows = [
        dict(cam_detected=True,  lidar_detected=True,  x=1.0, y=0.0),
        dict(cam_detected=True,  lidar_detected=False, x=1.0, y=0.0),
        dict(cam_detected=False, lidar_detected=True,  x=1.0, y=0.0),
        dict(cam_detected=False, lidar_detected=False, x=1.0, y=0.0),
    ]
    df = pd.DataFrame(rows)
    df["frame_id"] = 0
    df["obj_id"] = range(4)
    df["category"] = "car"
    df["lidar_pts"] = 10
    df["box_volume"] = 5.0
    df = validate_input(df)
    df = classify_states(df)
    assert list(df["cmpg_state"]) == ["BOTH", "CAM_ONLY", "LIDAR_ONLY", "NEITHER"]


def test_cmpg_state_is_categorical():
    df = validate_input(make_minimal_df())
    df = classify_states(df)
    assert isinstance(df["cmpg_state"].dtype, pd.CategoricalDtype)
    assert set(df["cmpg_state"].cat.categories) == set(CMPG_STATES)


# ── cmpg_distribution tests ───────────────────────────────────────────────────

def test_distribution_rows_sum_to_100():
    df = validate_input(make_minimal_df(n=200, seed=42))
    df = classify_states(df)
    dist = cmpg_distribution(df)
    state_cols = [c for c in dist.columns if c in CMPG_STATES]
    row_sums = dist[state_cols].sum(axis=1)
    np.testing.assert_allclose(row_sums.values, 100.0, atol=1e-9)


def test_distribution_by_category_rows_sum_to_100():
    df = validate_input(make_minimal_df(n=300, seed=7))
    df = classify_states(df)
    dist = cmpg_distribution(df, by="category")
    state_cols = [c for c in dist.columns if c in CMPG_STATES]
    row_sums = dist[state_cols].sum(axis=1)
    np.testing.assert_allclose(row_sums.values, 100.0, atol=1e-9)


def test_distribution_by_dist_bin_rows_sum_to_100():
    df = validate_input(make_minimal_df(n=500, seed=3))
    df = classify_states(df)
    dist = cmpg_distribution(df, by="dist_bin")
    state_cols = [c for c in dist.columns if c in CMPG_STATES]
    row_sums = dist[state_cols].sum(axis=1)
    np.testing.assert_allclose(row_sums.values, 100.0, atol=1e-9)


def test_distribution_requires_cmpg_state():
    df = validate_input(make_minimal_df())
    with pytest.raises(ValueError, match="cmpg_state"):
        cmpg_distribution(df)


# ── bin_distance tests ────────────────────────────────────────────────────────

def test_bin_distance_defaults():
    d = np.array([5.0, 15.0, 35.0, 60.0])
    bins = bin_distance(d)
    assert list(bins) == ["0-10m", "10-30m", "30-50m", "50+m"]


def test_bin_distance_custom_boundaries():
    d = np.array([3.0, 25.0, 75.0])
    bins = bin_distance(d, boundaries=(20.0, 50.0))
    assert list(bins) == ["0-20m", "20-50m", "50+m"]


def test_bin_distance_label_length_mismatch():
    with pytest.raises(ValueError):
        bin_distance(np.array([1.0]), boundaries=(10.0,), labels=["a", "b", "c"])
