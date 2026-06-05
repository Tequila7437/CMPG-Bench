"""Tests for cmpg.rules — especially lift = confidence / base_rate."""

import numpy as np
import pandas as pd
import pytest

from cmpg.schema import validate_input
from cmpg.classify import classify_states, extract_attributes
from cmpg.rules import discretize_df, mine_rules, top_rules, decision_table


# ── Fixtures ──────────────────────────────────────────────────────────────────

def make_df(seed=42):
    rng = np.random.default_rng(seed)
    n = 600
    df = pd.DataFrame(
        {
            "frame_id": np.arange(n),
            "obj_id": np.arange(n),
            "x": rng.uniform(-50, 50, n),
            "y": rng.uniform(-50, 50, n),
            "cam_detected": rng.integers(0, 2, n),
            "lidar_detected": rng.integers(0, 2, n),
            "category": rng.choice(["car", "pedestrian", "truck"], n),
            "lidar_pts": rng.integers(0, 100, n),
            "box_volume": rng.uniform(1.0, 40.0, n),
        }
    )
    df = validate_input(df)
    df = classify_states(df)
    df = extract_attributes(df)
    return df


# ── discretize_df ─────────────────────────────────────────────────────────────

def test_discretize_adds_columns():
    df = make_df()
    disc = discretize_df(df)
    for col in ("dist_bin", "pts_bin", "cat_bin", "state_item"):
        assert col in disc.columns


def test_state_item_format():
    df = make_df()
    disc = discretize_df(df)
    assert disc["state_item"].str.startswith("cmpg:").all()


# ── mine_rules ────────────────────────────────────────────────────────────────

def test_mine_rules_returns_dataframe():
    df = make_df()
    rules = mine_rules(df, min_support_factor=3, min_confidence=0.3)
    assert isinstance(rules, pd.DataFrame)


def test_mine_rules_consequent_is_cmpg_state():
    from cmpg.classify import CMPG_STATES
    df = make_df()
    rules = mine_rules(df, min_support_factor=3, min_confidence=0.3)
    if not rules.empty:
        assert rules["consequent_state"].isin(CMPG_STATES).all()


def test_mine_rules_lift_equals_conf_over_base_rate():
    """Verify lift = confidence / base_rate(consequent) for every returned rule."""
    df = make_df()
    rules = mine_rules(df, min_support_factor=3, min_confidence=0.3)
    if rules.empty:
        pytest.skip("No rules mined with this dataset — skip lift check")

    state_freq = df["cmpg_state"].value_counts(normalize=True)

    for _, row in rules.iterrows():
        base = state_freq.get(row["consequent_state"], np.nan)
        expected_lift = row["confidence"] / base
        assert abs(row["lift"] - expected_lift) < 1e-6, (
            f"lift mismatch for {row['consequent_state']}: "
            f"got {row['lift']:.6f}, expected {expected_lift:.6f}"
        )


def test_mine_rules_confidence_above_threshold():
    df = make_df()
    min_conf = 0.4
    rules = mine_rules(df, min_support_factor=3, min_confidence=min_conf)
    if not rules.empty:
        assert (rules["confidence"] >= min_conf - 1e-9).all()


# ── top_rules ─────────────────────────────────────────────────────────────────

def test_top_rules_length():
    df = make_df()
    rules = mine_rules(df, min_support_factor=3, min_confidence=0.3)
    if rules.empty:
        pytest.skip("No rules")
    top = top_rules(rules, k=3, sort_by="lift")
    assert len(top) <= 3


def test_top_rules_sorted_descending():
    df = make_df()
    rules = mine_rules(df, min_support_factor=3, min_confidence=0.3)
    if len(rules) < 2:
        pytest.skip("Too few rules")
    top = top_rules(rules, k=5, sort_by="lift")
    lifts = top["lift"].values
    assert (np.diff(lifts) <= 0).all(), "top_rules should be sorted descending by lift"


# ── decision_table ────────────────────────────────────────────────────────────

def test_decision_table_columns():
    df = make_df()
    rules = mine_rules(df, min_support_factor=3, min_confidence=0.3)
    if rules.empty:
        pytest.skip("No rules")
    dt = decision_table(rules)
    for col in ("pattern", "consequent_state", "confidence", "recommendation"):
        assert col in dt.columns
