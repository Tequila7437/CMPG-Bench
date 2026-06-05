"""
Stage 2b: FP-Growth association rule mining targeting CMPG states.

Discretizes continuous attributes into semantic bins, runs FP-Growth,
and filters for rules whose consequent is a CMPG perception state.

Lift is computed as:  lift = confidence / base_rate(consequent)
where base_rate is the marginal frequency of that state in the dataset.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from cmpg.classify import CMPG_STATES, DEFAULT_DIST_BOUNDARIES

# Default LiDAR point-count bin boundaries
DEFAULT_PT_BOUNDARIES: Tuple[int, ...] = (5, 20, 50)
DEFAULT_PT_LABELS = ["v_sparse", "sparse", "dense", "v_dense"]


def discretize_df(
    df: pd.DataFrame,
    dist_boundaries: Tuple[float, ...] = DEFAULT_DIST_BOUNDARIES,
    pt_boundaries: Tuple[int, ...] = DEFAULT_PT_BOUNDARIES,
    dist_labels: Optional[Sequence[str]] = None,
    pt_labels: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Convert continuous attributes to semantic bin labels.

    Parameters
    ----------
    df : pd.DataFrame
        Classified + attribute-enriched table.
    dist_boundaries : tuple of float
        Distance cut points (metres). Default (10, 30, 50).
    pt_boundaries : tuple of int
        LiDAR point-count cut points. Default (5, 20, 50).
    dist_labels, pt_labels : sequences of str, optional
        Bin labels. Defaults to human-readable range strings.

    Returns
    -------
    pd.DataFrame
        Table with added string columns:
        ``dist_bin``, ``pts_bin``, ``category`` (unchanged),
        ``visibility_bin`` (if ``visibility`` column present).
    """
    df = df.copy()

    # Distance bins
    if dist_labels is None:
        prev = 0
        dist_labels = []
        for b in dist_boundaries:
            dist_labels.append(f"dist:{int(prev)}-{int(b)}m")
            prev = b
        dist_labels.append(f"dist:{int(prev)}+m")
    bins_d = [-np.inf] + list(dist_boundaries) + [np.inf]
    df["dist_bin"] = pd.cut(
        df["distance"], bins=bins_d, labels=dist_labels,
        right=False, include_lowest=True,
    ).astype(str)

    # LiDAR point-count bins
    if pt_labels is None:
        pt_labels = list(DEFAULT_PT_LABELS[: len(pt_boundaries) + 1])
    bins_p = [-np.inf] + list(pt_boundaries) + [np.inf]
    df["pts_bin"] = pd.cut(
        df["lidar_pts"], bins=bins_p, labels=pt_labels,
        right=False, include_lowest=True,
    ).astype(str)

    # Prefix category to avoid item collisions
    df["cat_bin"] = "cat:" + df["category"].astype(str)

    # Visibility (optional)
    if "visibility" in df.columns and df["visibility"].notna().any():
        df["vis_bin"] = "vis:" + df["visibility"].astype(str)

    # CMPG state item (consequent)
    df["state_item"] = "cmpg:" + df["cmpg_state"].astype(str)

    return df


def _build_transactions(disc_df: pd.DataFrame) -> list[list[str]]:
    """Convert discretised rows to transaction (item-set) lists."""
    item_cols = [c for c in ["dist_bin", "pts_bin", "cat_bin", "vis_bin"]
                 if c in disc_df.columns]
    item_cols.append("state_item")
    transactions = []
    for _, row in disc_df.iterrows():
        items = [str(row[c]) for c in item_cols if str(row[c]) not in ("nan", "None")]
        transactions.append(items)
    return transactions


def mine_rules(
    df: pd.DataFrame,
    min_support: Optional[float] = None,
    min_support_factor: float = 5.0,
    min_confidence: float = 0.5,
    dist_boundaries: Tuple[float, ...] = DEFAULT_DIST_BOUNDARIES,
    pt_boundaries: Tuple[int, ...] = DEFAULT_PT_BOUNDARIES,
) -> pd.DataFrame:
    """Run FP-Growth and return rules with a CMPG state as the sole consequent.

    Lift is computed as ``confidence / base_rate(consequent)`` where
    ``base_rate`` is the marginal proportion of that CMPG state in ``df``.

    Parameters
    ----------
    df : pd.DataFrame
        Classified + attribute-enriched table with ``cmpg_state`` column.
    min_support : float, optional
        Absolute min-support fraction in [0, 1].  If ``None``, computed as
        ``min_support_factor / len(df)`` (adaptive, paper default).
    min_support_factor : float
        Numerator for adaptive support: σ_min = factor / |R|. Default 5.
    min_confidence : float
        Minimum confidence threshold. Default 0.5.
    dist_boundaries, pt_boundaries
        Forwarded to ``discretize_df``.

    Returns
    -------
    pd.DataFrame
        Rules table with columns:
        ``antecedents, consequent_state, support, confidence, lift``.
        Sorted by lift descending.

    Raises
    ------
    ImportError
        If mlxtend is not installed.
    """
    try:
        from mlxtend.frequent_patterns import association_rules, fpgrowth
        from mlxtend.preprocessing import TransactionEncoder
    except ImportError:
        raise ImportError(
            "mlxtend is required for association rule mining. "
            "Install with: pip install mlxtend"
        )

    if min_support is None:
        min_support = min_support_factor / max(len(df), 1)

    disc_df = discretize_df(df, dist_boundaries=dist_boundaries,
                            pt_boundaries=pt_boundaries)
    transactions = _build_transactions(disc_df)

    te = TransactionEncoder()
    te_array = te.fit(transactions).transform(transactions)
    df_te = pd.DataFrame(te_array, columns=te.columns_)

    freq = fpgrowth(df_te, min_support=min_support, use_colnames=True)
    if freq.empty:
        return pd.DataFrame(
            columns=["antecedents", "consequent_state", "support", "confidence", "lift"]
        )

    rules_raw = association_rules(freq, metric="confidence",
                                  min_threshold=min_confidence,
                                  num_itemsets=len(freq))

    # Keep only rules whose consequent is a single CMPG state item
    state_items = {f"cmpg:{s}" for s in CMPG_STATES}

    def _is_cmpg_singleton(itemset) -> bool:
        items = set(itemset)
        return len(items) == 1 and items.issubset(state_items)

    def _no_cmpg_in_antecedent(itemset) -> bool:
        return not any(str(i).startswith("cmpg:") for i in itemset)

    cmpg_mask = (
        rules_raw["consequents"].apply(_is_cmpg_singleton)
        & rules_raw["antecedents"].apply(_no_cmpg_in_antecedent)
    )
    cmpg_rules = rules_raw[cmpg_mask].copy()

    if cmpg_rules.empty:
        return pd.DataFrame(
            columns=["antecedents", "consequent_state", "support", "confidence", "lift"]
        )

    # Recompute lift using base_rate = marginal state frequency in the data
    state_counts = df["cmpg_state"].value_counts(normalize=True)

    def _recompute_lift(row) -> float:
        state = list(row["consequents"])[0].replace("cmpg:", "")
        base = state_counts.get(state, 1e-9)
        return float(row["confidence"]) / base

    cmpg_rules["lift"] = cmpg_rules.apply(_recompute_lift, axis=1)
    cmpg_rules["consequent_state"] = cmpg_rules["consequents"].apply(
        lambda s: list(s)[0].replace("cmpg:", "")
    )

    result = cmpg_rules[
        ["antecedents", "consequent_state", "support", "confidence", "lift"]
    ].sort_values("lift", ascending=False).reset_index(drop=True)

    return result


def top_rules(
    rules: pd.DataFrame,
    k: int = 10,
    sort_by: str = "lift",
) -> pd.DataFrame:
    """Return the top-k rules sorted by a given metric.

    Reproduces the structure of paper Table III, computed from user data.

    Parameters
    ----------
    rules : pd.DataFrame
        Output of ``mine_rules``.
    k : int
        Number of rules to return.
    sort_by : str
        Column to sort by (``"lift"``, ``"confidence"``, or ``"support"``).

    Returns
    -------
    pd.DataFrame
        Top-k rules as a formatted table.
    """
    if sort_by not in rules.columns:
        raise ValueError(f"sort_by='{sort_by}' not found in rules columns.")
    return rules.sort_values(sort_by, ascending=False).head(k).reset_index(drop=True)


def decision_table(
    rules: pd.DataFrame,
    min_confidence: float = 0.5,
) -> pd.DataFrame:
    """Collapse rules into a compact 'trust which modality' decision table.

    For each antecedent pattern, identifies the highest-confidence CMPG-state
    rule and maps it to a modality recommendation:
      - BOTH / LIDAR_ONLY → trust LiDAR
      - CAM_ONLY           → trust Camera
      - NEITHER            → neither; flag for review

    Reproduces the structure of paper Table IV; thresholds are derived from
    the mined rules, not hardcoded.

    Parameters
    ----------
    rules : pd.DataFrame
        Output of ``mine_rules``.
    min_confidence : float
        Only include rules above this confidence.

    Returns
    -------
    pd.DataFrame
        Columns: ``pattern, best_state, confidence, recommendation``.
    """
    MODALITY = {
        "BOTH":       "Both",
        "CAM_ONLY":   "Camera",
        "LIDAR_ONLY": "LiDAR",
        "NEITHER":    "Neither — review",
    }
    filtered = rules[rules["confidence"] >= min_confidence].copy()
    filtered["pattern"] = filtered["antecedents"].apply(
        lambda s: ", ".join(sorted(str(i) for i in s))
    )
    idx = filtered.groupby("pattern")["confidence"].idxmax()
    best = filtered.loc[idx].copy()
    best["recommendation"] = best["consequent_state"].map(MODALITY)
    return best[["pattern", "consequent_state", "confidence", "recommendation"]].reset_index(drop=True)
