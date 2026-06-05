"""
Stage 3b: Spatially Stratified Feature Attribution (SSFA).

SSFA is SHAP attribution where the reference distribution is restricted to
objects from the same distance zone as the query object, instead of the global
background pool.  This prevents physically unrealistic counterfactuals (e.g.
a pedestrian at 45 m with 200 LiDAR points).

Paper equations:
  eq. 5  φ_k^(r)(j) = Σ_{S ⊆ F\\{k}} w_S · [E_r[f|a_{S∪k}] − E_r[f|a_S]]
            w_S = |S|! (K-|S|-1)! / K!     (standard Shapley weight)
            E_r[·] = expectation over R^(r) = {objects in zone r}

  eq. 6  Φ[r,k] = (1/|R^(r)|) Σ_{j ∈ R^(r)} |φ_k^(r)(j)|   (mean abs attribution)
            then row-normalised so each zone's attributes sum to 1.

Two estimator backends are provided to demonstrate estimator-orthogonality:
  - 'marginal'    : standard interventional SHAP via shap.TreeExplainer
                    with a zone-restricted background.
  - 'conditional' : dependence-aware; zone background is passed with
                    feature_perturbation='tree_path_dependent' (Aas et al. style).
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from cmpg.classify import CMPG_STATES, DEFAULT_DIST_BOUNDARIES
from cmpg.predict import build_feature_matrix, DEFAULT_FEATURES

EstimatorType = Literal["marginal", "conditional"]


class SSFA:
    """Spatially Stratified Feature Attribution for a fitted CMPG classifier.

    Parameters
    ----------
    dist_boundaries : tuple of float
        Zone boundaries in metres. Default (10, 30, 50) → 4 zones.
    zone_labels : list of str, optional
        Human-readable zone names. Defaults to range strings.
    max_background : int
        Maximum background samples per zone (sub-sampled for SHAP efficiency).
    seed : int
        Random seed for sub-sampling.
    """

    def __init__(
        self,
        dist_boundaries: Tuple[float, ...] = DEFAULT_DIST_BOUNDARIES,
        zone_labels: Optional[List[str]] = None,
        max_background: int = 5000,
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
        self.max_background = max_background
        self.rng = np.random.default_rng(seed)

        self._model = None
        self._X: Optional[np.ndarray] = None
        self._df: Optional[pd.DataFrame] = None
        self._feat_names: Optional[List[str]] = None
        self._zone_masks: Dict[str, np.ndarray] = {}

    def fit(
        self,
        model,
        df: pd.DataFrame,
        features: Optional[List[str]] = None,
    ) -> "SSFA":
        """Attach a trained CMPG classifier and the labelled dataset.

        Parameters
        ----------
        model
            Any fitted classifier with a ``predict_proba`` method.
            Designed for LightGBM ``LGBMClassifier`` but works with sklearn too.
        df : pd.DataFrame
            The same labelled table used for training (with ``cmpg_state``,
            ``distance``, and all feature columns).
        features : list of str, optional
            Feature columns. Defaults to the same set used in ``predict.py``.

        Returns
        -------
        self
        """
        self._model = model
        self._df = df.copy()
        self._X, self._feat_names = build_feature_matrix(df, features)

        dist = df["distance"].values
        bounds = list(self.dist_boundaries)
        edges = [-np.inf] + bounds + [np.inf]
        for label, lo, hi in zip(
            self.zone_labels, edges[:-1], edges[1:]
        ):
            self._zone_masks[label] = (dist >= lo) & (dist < hi)

        return self

    def _zone_background(self, label: str) -> np.ndarray:
        """Return (sub-sampled) background matrix for a zone."""
        mask = self._zone_masks.get(label, np.zeros(len(self._X), dtype=bool))
        X_zone = self._X[mask]
        if len(X_zone) > self.max_background:
            idx = self.rng.choice(len(X_zone), self.max_background, replace=False)
            X_zone = X_zone[idx]
        return X_zone

    def _compute_zone_shap(
        self,
        label: str,
        estimator: EstimatorType = "marginal",
    ) -> Optional[np.ndarray]:
        """Compute raw SHAP values for all objects in a zone.

        Returns
        -------
        np.ndarray, shape (n_zone, K)  — mean-absolute over classes already
        collapsed — or None if zone is empty.
        """
        try:
            import shap
        except ImportError:
            raise ImportError("shap is required: pip install shap")

        mask = self._zone_masks.get(label, np.zeros(len(self._X), dtype=bool))
        X_zone = self._X[mask]
        if len(X_zone) == 0:
            return None

        n_features = X_zone.shape[1]
        X_bg = self._zone_background(label)

        if estimator == "marginal":
            feature_perturbation = "interventional"
        elif estimator == "conditional":
            # Aas et al. style: tree-path-dependent perturbation
            feature_perturbation = "tree_path_dependent"
        else:
            raise ValueError(
                f"estimator must be 'marginal' or 'conditional', got '{estimator}'"
            )

        explainer = shap.TreeExplainer(
            self._model,
            data=X_bg,
            feature_perturbation=feature_perturbation,
        )
        sv = explainer.shap_values(X_zone, check_additivity=False)

        # Normalise to (n_zone, n_features) by averaging over the class axis.
        # SHAP may return: list of (n, K), or 3-D array in various orderings.
        if isinstance(sv, list):
            # list of n_class arrays each (n, K)
            sv_arr = np.stack(sv, axis=-1)  # → (n, K, n_class)
        else:
            sv_arr = np.asarray(sv)

        # Find the axis that equals n_features; collapse all others
        if sv_arr.ndim == 2:
            # (n, K) — single-output or already class-averaged
            return sv_arr  # shape (n, K)

        if sv_arr.ndim == 3:
            # Determine orientation: need axis where dim == n_features
            shapes = sv_arr.shape
            if shapes[1] == n_features:
                # (n, K, n_class) — correct orientation
                return np.abs(sv_arr).mean(axis=2)  # → (n, K)
            elif shapes[2] == n_features:
                # (n, n_class, K) — transpose first two axes
                sv_arr = sv_arr.transpose(0, 2, 1)  # → (n, K, n_class)
                return np.abs(sv_arr).mean(axis=2)
            elif shapes[0] == n_features:
                # (K, n, n_class) — uncommon
                sv_arr = sv_arr.transpose(1, 0, 2)  # → (n, K, n_class)
                return np.abs(sv_arr).mean(axis=2)
            else:
                # Fallback: average over axis 2
                return np.abs(sv_arr).mean(axis=2)

        # ndim > 3 — flatten extra dims then take mean abs
        return np.abs(sv_arr.reshape(sv_arr.shape[0], n_features, -1)).mean(axis=2)

    def transition_matrix(
        self,
        estimator: EstimatorType = "marginal",
        normalize: bool = True,
    ) -> pd.DataFrame:
        """Compute the SSFA attribution transition matrix Φ.

        Implements paper eq. 6:
          Φ[r,k] = (1/|R^(r)|) Σ_{j ∈ R^(r)} |φ_k^(r)(j)|
        then optionally row-normalises so each zone sums to 1 (paper default).

        Parameters
        ----------
        estimator : {'marginal', 'conditional'}
            SHAP estimator backend.
        normalize : bool
            If True (default), row-normalise Φ so each zone sums to 1.

        Returns
        -------
        pd.DataFrame
            Shape (n_zones, n_features). Rows = distance strata.
            Columns = feature names.
        """
        if self._model is None:
            raise RuntimeError("Call fit() before transition_matrix().")

        rows = {}
        for label in self.zone_labels:
            sv = self._compute_zone_shap(label, estimator=estimator)
            if sv is None:
                continue
            # sv is now (n_zone, K) with abs already taken if multi-class
            # eq. 6: mean over samples → shape (K,)
            mean_abs = np.abs(sv).mean(axis=0)   # (K,)
            rows[label] = mean_abs

        if not rows:
            raise RuntimeError("No zones had enough samples to compute SHAP values.")

        Phi = pd.DataFrame(rows, index=self._feat_names).T   # (zones, features)
        Phi = Phi.loc[[z for z in self.zone_labels if z in Phi.index]]

        if normalize:
            row_sums = Phi.sum(axis=1)
            row_sums = row_sums.replace(0, 1.0)   # avoid division by zero
            Phi = Phi.div(row_sums, axis=0)

        return Phi

    def global_shap(self) -> Tuple[np.ndarray, List[str]]:
        """Compute standard global SHAP importance (baseline comparison).

        Returns
        -------
        mean_abs_importance : np.ndarray, shape (K,)
        feature_names : list of str
        """
        try:
            import shap
        except ImportError:
            raise ImportError("shap is required: pip install shap")

        X_bg = self._X
        if len(X_bg) > self.max_background:
            idx = self.rng.choice(len(X_bg), self.max_background, replace=False)
            X_bg = X_bg[idx]

        explainer = shap.TreeExplainer(
            self._model, data=X_bg,
            feature_perturbation="interventional",
        )
        sv = explainer.shap_values(X_bg, check_additivity=False)
        # Reuse the same normalisation logic as _compute_zone_shap
        n_features = X_bg.shape[1]
        if isinstance(sv, list):
            sv_arr = np.stack(sv, axis=-1)
        else:
            sv_arr = np.asarray(sv)

        if sv_arr.ndim == 2:
            mean_abs = np.abs(sv_arr).mean(axis=0)
        elif sv_arr.ndim == 3:
            if sv_arr.shape[1] == n_features:
                mean_abs = np.abs(sv_arr).mean(axis=(0, 2))
            elif sv_arr.shape[2] == n_features:
                sv_arr = sv_arr.transpose(0, 2, 1)
                mean_abs = np.abs(sv_arr).mean(axis=(0, 2))
            else:
                mean_abs = np.abs(sv_arr).mean(axis=(0, 2))
        else:
            mean_abs = np.abs(sv_arr.reshape(sv_arr.shape[0], n_features, -1)).mean(axis=(0, 2))

        return mean_abs, list(self._feat_names)

    def faithfulness(
        self,
        top_k: int = 3,
        estimators: Sequence[EstimatorType] = ("marginal", "conditional"),
    ) -> pd.DataFrame:
        """Measure faithfulness by masking top-k features and tracking prediction shift.

        For each zone and each attribution method, replaces the method's top-k
        features with their zone-mean values and measures mean absolute change
        in the predicted class probability (the Δ metric of Table V).

        Parameters
        ----------
        top_k : int
            Number of top features to mask per method.
        estimators : sequence of str
            Attribution methods to compare.

        Returns
        -------
        pd.DataFrame
            Columns: ``zone, method, delta, N``.
        """
        if self._model is None:
            raise RuntimeError("Call fit() before faithfulness().")

        records = []

        # Precompute attributions for all methods
        phi_by_method: Dict[str, pd.DataFrame] = {}
        for est in estimators:
            phi_by_method[est] = self.transition_matrix(estimator=est, normalize=False)

        # Also include global SHAP
        g_imp, g_feat = self.global_shap()
        global_rank = [g_feat[i] for i in np.argsort(-g_imp)]

        for label in self.zone_labels:
            mask = self._zone_masks.get(label, np.zeros(len(self._X), dtype=bool))
            X_zone = self._X[mask]
            n = len(X_zone)
            if n == 0:
                continue

            zone_means = X_zone.mean(axis=0)
            p_orig = self._model.predict_proba(X_zone)

            def _delta(feat_indices: List[int]) -> float:
                Xm = X_zone.copy()
                for fi in feat_indices:
                    Xm[:, fi] = zone_means[fi]
                p_mask = self._model.predict_proba(Xm)
                return float(np.abs(p_orig - p_mask).mean())

            # Global SHAP baseline
            global_top_idx = [
                self._feat_names.index(f)
                for f in global_rank[:top_k]
                if f in self._feat_names
            ]
            records.append(
                {
                    "zone": label,
                    "method": "global_shap",
                    "delta": _delta(global_top_idx),
                    "N": n,
                }
            )

            # SSFA variants
            for est in estimators:
                phi = phi_by_method[est]
                if label not in phi.index:
                    continue
                row_vals = phi.loc[label]
                top_feats = list(row_vals.nlargest(top_k).index)
                top_idx = [
                    self._feat_names.index(f)
                    for f in top_feats
                    if f in self._feat_names
                ]
                records.append(
                    {
                        "zone": label,
                        "method": f"ssfa_{est}",
                        "delta": _delta(top_idx),
                        "N": n,
                    }
                )

        return pd.DataFrame(records)

    def rank_stability(
        self,
        estimator_a: EstimatorType = "marginal",
        estimator_b: EstimatorType = "conditional",
    ) -> pd.DataFrame:
        """Spearman ρ between SSFA feature rankings under two inner estimators.

        Tests the estimator-orthogonality claim: that the relative importance
        ordering is stable across different SHAP backends.

        Returns
        -------
        pd.DataFrame
            Columns: ``zone, spearman_rho, p_value``.
        """
        from scipy.stats import spearmanr

        phi_a = self.transition_matrix(estimator=estimator_a, normalize=False)
        phi_b = self.transition_matrix(estimator=estimator_b, normalize=False)

        records = []
        for label in self.zone_labels:
            if label not in phi_a.index or label not in phi_b.index:
                continue
            rho, p = spearmanr(phi_a.loc[label].values, phi_b.loc[label].values)
            records.append({"zone": label, "spearman_rho": float(rho), "p_value": float(p)})

        return pd.DataFrame(records)
