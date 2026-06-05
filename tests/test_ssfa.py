"""Tests for cmpg.ssfa — Φ normalisation, faithfulness structure."""

import numpy as np
import pandas as pd
import pytest

from cmpg.schema import validate_input
from cmpg.classify import classify_states, extract_attributes


def make_df(n=800, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "frame_id": np.arange(n),
            "obj_id": np.arange(n),
            "x": rng.uniform(-50, 50, n),
            "y": rng.uniform(-50, 50, n),
            "cam_detected": rng.integers(0, 2, n),
            "lidar_detected": rng.integers(0, 2, n),
            "category": rng.choice(["car", "pedestrian"], n),
            "lidar_pts": rng.integers(1, 100, n),
            "box_volume": rng.uniform(1.0, 30.0, n),
        }
    )
    df = validate_input(df)
    df = classify_states(df)
    df = extract_attributes(df)
    return df


def train_model(df):
    from cmpg.predict import train_cmpg_classifier
    result = train_cmpg_classifier(df, n_folds=2, seed=42,
                                   lgb_params={"n_estimators": 50})
    return result["model"]


# ── Phi row-normalisation ──────────────────────────────────────────────────────

def test_phi_rows_sum_to_one():
    """Φ rows must sum to 1.0 after normalize=True (paper eq. 6)."""
    df = make_df()
    model = train_model(df)
    from cmpg.ssfa import SSFA
    ssfa = SSFA(max_background=200, seed=0)
    ssfa.fit(model, df)
    Phi = ssfa.transition_matrix(estimator="marginal", normalize=True)
    row_sums = Phi.sum(axis=1).values
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-6,
                               err_msg="Φ rows do not sum to 1 after normalisation")


def test_phi_unnormalised_nonnegative():
    """Raw (un-normalised) Φ entries must be ≥ 0 (they are mean absolute values)."""
    df = make_df()
    model = train_model(df)
    from cmpg.ssfa import SSFA
    ssfa = SSFA(max_background=200, seed=0)
    ssfa.fit(model, df)
    Phi = ssfa.transition_matrix(estimator="marginal", normalize=False)
    assert (Phi.values >= 0).all(), "Raw Φ entries must be non-negative"


def test_phi_shape():
    """Φ shape: rows = zones that have data, cols = features."""
    df = make_df()
    model = train_model(df)
    from cmpg.ssfa import SSFA
    from cmpg.predict import build_feature_matrix
    _, feat_names = build_feature_matrix(df)
    ssfa = SSFA(max_background=200, seed=0)
    ssfa.fit(model, df)
    Phi = ssfa.transition_matrix(normalize=True)
    assert Phi.shape[1] == len(feat_names)
    assert Phi.shape[0] <= 4   # at most 4 zones


# ── faithfulness ──────────────────────────────────────────────────────────────

def test_faithfulness_returns_dataframe():
    df = make_df()
    model = train_model(df)
    from cmpg.ssfa import SSFA
    ssfa = SSFA(max_background=200, seed=0)
    ssfa.fit(model, df)
    result = ssfa.faithfulness(top_k=2, estimators=("marginal",))
    assert isinstance(result, pd.DataFrame)
    assert "delta" in result.columns
    assert (result["delta"] >= 0).all()


# ── global SHAP ───────────────────────────────────────────────────────────────

def test_global_shap_shape():
    df = make_df()
    model = train_model(df)
    from cmpg.ssfa import SSFA
    from cmpg.predict import build_feature_matrix
    _, feat_names = build_feature_matrix(df)
    ssfa = SSFA(max_background=200, seed=0)
    ssfa.fit(model, df)
    imp, names = ssfa.global_shap()
    assert len(imp) == len(feat_names)
    assert (imp >= 0).all()


# ── fit-before-use guard ──────────────────────────────────────────────────────

def test_ssfa_requires_fit():
    from cmpg.ssfa import SSFA
    ssfa = SSFA()
    with pytest.raises(RuntimeError, match="fit"):
        ssfa.transition_matrix()
