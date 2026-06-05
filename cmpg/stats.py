"""
Statistical validation helpers.

Tests for association between CMPG states and object attributes, including
chi-square with Bonferroni correction, Kruskal-Wallis with eta-squared effect
size, and paired t-tests over seeds.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from cmpg.classify import CMPG_STATES


def chi_square_cramers_v(
    df: pd.DataFrame,
    attr: str,
    state_col: str = "cmpg_state",
    bonferroni_n: int = 1,
) -> Dict[str, float]:
    """Chi-square test of independence between a categorical attribute and CMPG state.

    Applies Bonferroni correction when testing multiple attributes simultaneously.

    Parameters
    ----------
    df : pd.DataFrame
        Table with ``state_col`` and ``attr`` columns.
    attr : str
        Categorical attribute column to test (e.g. ``"category"``).
    state_col : str
        Column containing CMPG state labels.
    bonferroni_n : int
        Number of simultaneous tests (for correction). Default 1 (no correction).

    Returns
    -------
    dict with keys:
        chi2 : float       — test statistic
        p    : float       — raw p-value
        p_corrected : float — Bonferroni-corrected p-value (= min(p*n, 1))
        dof  : int         — degrees of freedom
        cramers_v : float  — effect size ∈ [0, 1]
    """
    ct = pd.crosstab(df[attr], df[state_col])
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    n = ct.values.sum()
    k = min(ct.shape) - 1
    cramers_v = float(np.sqrt(chi2 / (n * k))) if (n > 0 and k > 0) else 0.0
    return {
        "chi2": float(chi2),
        "p": float(p),
        "p_corrected": float(min(p * bonferroni_n, 1.0)),
        "dof": int(dof),
        "cramers_v": cramers_v,
    }


def kruskal_wallis_eta2(
    df: pd.DataFrame,
    attr: str,
    state_col: str = "cmpg_state",
) -> Dict[str, float]:
    """Kruskal-Wallis H test with eta-squared effect size for a continuous attribute.

    Tests whether the distribution of ``attr`` differs significantly across
    CMPG states.  η² = (H - k + 1) / (N - k) where k = number of groups.

    Parameters
    ----------
    df : pd.DataFrame
        Table with ``state_col`` and ``attr`` columns.
    attr : str
        Continuous attribute column (e.g. ``"distance"``, ``"lidar_pts"``).
    state_col : str
        Column containing CMPG state labels.

    Returns
    -------
    dict with keys:
        H    : float — Kruskal-Wallis statistic
        p    : float — p-value
        eta2 : float — η² effect size
    """
    groups = [
        df.loc[df[state_col] == s, attr].dropna().values
        for s in CMPG_STATES
        if s in df[state_col].values
    ]
    groups = [g for g in groups if len(g) > 0]
    if len(groups) < 2:
        return {"H": float("nan"), "p": float("nan"), "eta2": float("nan")}

    h, p = stats.kruskal(*groups)
    n = sum(len(g) for g in groups)
    k = len(groups)
    eta2 = float((h - k + 1) / (n - k)) if n > k else 0.0
    return {"H": float(h), "p": float(p), "eta2": eta2}


def paired_t_test(
    results_a: Sequence[float],
    results_b: Sequence[float],
) -> Dict[str, float]:
    """Paired t-test between two sets of per-seed metric values.

    Suitable for comparing two methods when each produces one score per random
    seed (df = n_seeds − 1).  With n=5 seeds, df=4.

    Parameters
    ----------
    results_a : sequence of float
        Metric values (e.g. macro-F1) for method A, one per seed.
    results_b : sequence of float
        Metric values for method B, same seeds in the same order.

    Returns
    -------
    dict with keys:
        t : float  — paired t statistic
        p : float  — two-sided p-value
        df : int   — degrees of freedom (n_seeds - 1)
        mean_diff : float — mean(a) - mean(b)
    """
    a = np.asarray(results_a, dtype=float)
    b = np.asarray(results_b, dtype=float)
    if len(a) != len(b):
        raise ValueError("results_a and results_b must have the same length.")
    if len(a) < 2:
        raise ValueError("Need at least 2 seed results for a paired t-test.")
    t, p = stats.ttest_rel(a, b)
    return {
        "t": float(t),
        "p": float(p),
        "df": int(len(a) - 1),
        "mean_diff": float(np.mean(a) - np.mean(b)),
    }
