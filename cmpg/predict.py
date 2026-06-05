"""
Stage 3a: LightGBM 4-class CMPG state classifier.

Trains a LightGBM multiclass classifier on the object-level attribute vector
using scene-stratified 5-fold cross-validation so that no frame appears in
both train and validation (prevents intra-scene temporal leakage).

All hyperparameters are configurable; the defaults match the paper's settings
(num_leaves=255, lr=0.05, n_estimators up to 1000, early stopping patience 50,
class_weight='balanced').
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder

from cmpg.classify import CMPG_STATES

# ── Default LightGBM hyperparameters (paper values) ──────────────────────────
DEFAULT_LGB_PARAMS: Dict = {
    "objective": "multiclass",
    "num_class": 4,
    "num_leaves": 255,
    "learning_rate": 0.05,
    "n_estimators": 1000,
    "max_depth": -1,
    "class_weight": "balanced",
    "n_jobs": -1,
    "verbose": -1,
}
DEFAULT_EARLY_STOP = 50
DEFAULT_FEATURES = ["distance", "azimuth", "lidar_pts", "box_volume"]


def build_feature_matrix(
    df: pd.DataFrame,
    features: Optional[List[str]] = None,
    encode_category: bool = True,
) -> Tuple[np.ndarray, List[str]]:
    """Construct the numeric feature matrix from the CMPG DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Classified + attribute-enriched table.
    features : list of str, optional
        Subset of columns to use. Defaults to
        ``["distance", "azimuth", "lidar_pts", "box_volume"]``
        plus ``"category"`` (label-encoded) and ``"visibility"`` (if present).
    encode_category : bool
        If True, label-encode the ``"category"`` column.

    Returns
    -------
    X : np.ndarray, shape (N, K)
    feature_names : list of str
    """
    if features is None:
        features = list(DEFAULT_FEATURES)
        if encode_category:
            features = ["distance", "azimuth", "lidar_pts", "box_volume", "category"]
        if "visibility" in df.columns:
            features = features + ["visibility"]

    df_feat = df[features].copy()

    if encode_category and "category" in df_feat.columns:
        le = LabelEncoder()
        df_feat["category"] = le.fit_transform(
            df_feat["category"].astype(str).fillna("unknown")
        )

    df_feat = df_feat.fillna(0)
    return df_feat.values.astype(float), list(df_feat.columns)


def scene_stratified_kfold(
    df: pd.DataFrame,
    k: int = 5,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Generate scene-stratified k-fold splits.

    Objects from the same ``frame_id`` are always kept together in one fold,
    so no frame appears in both train and validation sets.  This prevents
    intra-scene temporal leakage.

    Uses sklearn's StratifiedGroupKFold (groups = frame_id,
    stratify = cmpg_state) so class balance is approximately maintained.

    Parameters
    ----------
    df : pd.DataFrame
        Table with ``frame_id`` and ``cmpg_state`` columns.
    k : int
        Number of folds.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    list of (train_indices, val_indices) tuples (integer position arrays).
    """
    groups = df["frame_id"].values
    labels = df["cmpg_state"].astype(str).values
    X_dummy = np.zeros((len(df), 1))

    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(sgkf.split(X_dummy, labels, groups=groups))


def train_cmpg_classifier(
    df: pd.DataFrame,
    features: Optional[List[str]] = None,
    lgb_params: Optional[Dict] = None,
    n_folds: int = 5,
    seed: int = 42,
    early_stopping_rounds: int = DEFAULT_EARLY_STOP,
) -> Dict:
    """Train a LightGBM 4-class CMPG classifier with scene-stratified CV.

    Parameters
    ----------
    df : pd.DataFrame
        Classified + attribute-enriched table with ``cmpg_state`` and
        ``frame_id`` columns.
    features : list of str, optional
        Feature columns. See ``build_feature_matrix`` for defaults.
    lgb_params : dict, optional
        LightGBM parameters to override the defaults.
    n_folds : int
        Number of CV folds. Default 5.
    seed : int
        Random seed for both the fold splitter and LightGBM.
    early_stopping_rounds : int
        Patience for early stopping. Default 50.

    Returns
    -------
    dict with keys:
        model         : final LGBMClassifier trained on all data
        fold_models   : list of per-fold models
        label_encoder : fitted LabelEncoder mapping string labels → int
        feature_names : list of feature column names
        cv_macro_f1   : mean macro-F1 across folds
        cv_macro_f1_std : std of macro-F1 across folds
        per_class_f1  : dict {state: mean_f1 ± std}
        oof_preds     : np.ndarray of out-of-fold predictions (integer labels)
    """
    try:
        import lightgbm as lgb
    except ImportError:
        raise ImportError("lightgbm is required: pip install lightgbm")

    params = dict(DEFAULT_LGB_PARAMS)
    if lgb_params:
        params.update(lgb_params)
    params["random_state"] = seed

    X, feat_names = build_feature_matrix(df, features)

    le = LabelEncoder().fit(CMPG_STATES)
    y = le.transform(df["cmpg_state"].astype(str))

    folds = scene_stratified_kfold(df, k=n_folds, seed=seed)
    fold_models: List = []
    fold_f1s: List[float] = []
    per_class_f1s: Dict[str, List[float]] = {s: [] for s in CMPG_STATES}
    oof_preds = np.full(len(df), -1, dtype=int)

    for fold_idx, (tr, va) in enumerate(folds):
        m = lgb.LGBMClassifier(**params)
        m.fit(
            X[tr], y[tr],
            eval_set=[(X[va], y[va])],
            callbacks=[
                lgb.early_stopping(early_stopping_rounds, verbose=False),
                lgb.log_evaluation(-1),
            ],
        )
        oof_preds[va] = m.predict(X[va])
        f1 = f1_score(y[va], oof_preds[va], average="macro", zero_division=0)
        fold_f1s.append(f1)

        per_f1 = f1_score(y[va], oof_preds[va], average=None,
                          labels=list(range(4)), zero_division=0)
        for i, state in enumerate(CMPG_STATES):
            per_class_f1s[state].append(float(per_f1[i]))

        fold_models.append(m)

    cv_f1 = float(np.mean(fold_f1s))
    cv_f1_std = float(np.std(fold_f1s))

    # Train final model on all data (same params, no early stopping)
    final_params = dict(params)
    final_params.pop("n_estimators", None)
    # Use median best iteration from folds
    best_iters = [m.best_iteration_ for m in fold_models if hasattr(m, "best_iteration_")]
    final_n_est = int(np.median(best_iters)) if best_iters else 200
    final_params["n_estimators"] = final_n_est

    final_model = lgb.LGBMClassifier(**final_params)
    final_model.fit(X, y, callbacks=[lgb.log_evaluation(-1)])

    return {
        "model": final_model,
        "fold_models": fold_models,
        "label_encoder": le,
        "feature_names": feat_names,
        "cv_macro_f1": cv_f1,
        "cv_macro_f1_std": cv_f1_std,
        "per_class_f1": {
            s: {"mean": float(np.mean(v)), "std": float(np.std(v))}
            for s, v in per_class_f1s.items()
        },
        "oof_preds": oof_preds,
    }


def train_zone_specific(
    df: pd.DataFrame,
    dist_boundaries: Tuple[float, ...] = (10.0, 30.0, 50.0),
    zone_labels: Optional[Sequence[str]] = None,
    features: Optional[List[str]] = None,
    lgb_params: Optional[Dict] = None,
    min_zone_samples: int = 50,
    seed: int = 42,
) -> Dict[str, object]:
    """Train one LightGBM classifier per distance zone.

    Used for the zone-F1 analysis and as inputs to the MRM regressor.

    Parameters
    ----------
    df : pd.DataFrame
        Classified + attribute-enriched table.
    dist_boundaries : tuple of float
        Zone boundaries in metres.
    zone_labels : list of str, optional
        Human-readable zone labels. Defaults to range strings.
    features : list of str, optional
        Feature columns (forwarded to ``build_feature_matrix``).
    lgb_params : dict, optional
        LightGBM hyperparameter overrides.
    min_zone_samples : int
        Zones with fewer samples use the global model as a fallback.
    seed : int
        Random seed.

    Returns
    -------
    dict mapping zone_label → fitted LGBMClassifier (or None if fallback).
    """
    try:
        import lightgbm as lgb
    except ImportError:
        raise ImportError("lightgbm is required: pip install lightgbm")

    from cmpg.classify import bin_distance, DEFAULT_DIST_BOUNDARIES

    if zone_labels is None:
        bounds = dist_boundaries
        prev = 0
        zone_labels = []
        for b in bounds:
            zone_labels.append(f"{int(prev)}-{int(b)}m")
            prev = b
        zone_labels.append(f"{int(prev)}+m")

    df = df.copy()
    df["_zone"] = bin_distance(df["distance"], boundaries=dist_boundaries)

    params = dict(DEFAULT_LGB_PARAMS)
    if lgb_params:
        params.update(lgb_params)
    params["random_state"] = seed
    params["n_estimators"] = 200
    params.pop("early_stopping_rounds", None)

    le = LabelEncoder().fit(CMPG_STATES)

    zone_models: Dict[str, object] = {}
    for label in zone_labels:
        mask = df["_zone"].astype(str) == label
        sub = df[mask]
        if len(sub) < min_zone_samples:
            zone_models[label] = None
            continue
        X_z, _ = build_feature_matrix(sub, features)
        y_z = le.transform(sub["cmpg_state"].astype(str))
        m = lgb.LGBMClassifier(**params)
        m.fit(X_z, y_z, callbacks=[lgb.log_evaluation(-1)])
        zone_models[label] = m

    return zone_models
