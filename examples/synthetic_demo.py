"""
Synthetic end-to-end CMPG pipeline demo.

══════════════════════════════════════════════════════════════════════════════
IMPORTANT DISCLAIMER
══════════════════════════════════════════════════════════════════════════════
This script generates SYNTHETIC data using simple probabilistic rules.
It is a stand-in / placeholder that exists solely to demonstrate the code
path and produce non-trivial outputs.

  - The synthetic data is NOT the paper's data.
  - The detection probabilities are NOT trained detectors.
  - The numbers produced by this demo are NOT the paper's results.

To run CMPG analysis on real data, produce a CSV/parquet table in the format
described in docs/input_format.md and point each pipeline step at your table.
See examples/adapters/README.md for instructions.
══════════════════════════════════════════════════════════════════════════════

Usage
-----
    python examples/synthetic_demo.py [--n-objects 3000] [--seed 42] [--outdir examples/output/]
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

# Make sure the package is importable when run from the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cmpg.schema import validate_input
from cmpg.classify import classify_states, extract_attributes, cmpg_distribution
from cmpg.spatial import build_cell_table
from cmpg.rules import mine_rules, top_rules
from cmpg.predict import train_cmpg_classifier
from cmpg.ssfa import SSFA
from cmpg.mrm import build_mrm
from cmpg.viz import plot_mds_coverage, plot_transition_matrix

warnings.filterwarnings("ignore")


# ── Synthetic data generator ──────────────────────────────────────────────────

CATEGORIES = ["car", "pedestrian", "truck", "bicycle", "traffic_cone"]
BOX_VOLUME_BY_CAT = {
    "car": (7.5, 1.5),
    "pedestrian": (0.3, 0.1),
    "truck": (30.0, 8.0),
    "bicycle": (1.0, 0.3),
    "traffic_cone": (0.05, 0.02),
}
N_FRAMES = 100


def generate_synthetic_dataset(n: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Generate a plausible synthetic detector-match table.

    All detection probabilities are explicit, transparent, and physically
    motivated — they are NOT trained models.  See inline comments.

    Parameters
    ----------
    n : int
        Number of GT objects to generate.
    seed : int
        Random seed.

    Returns
    -------
    pd.DataFrame
        Valid input table (columns per docs/input_format.md).
    """
    rng = np.random.default_rng(seed)

    # Assign objects to frames
    frame_ids = rng.integers(0, N_FRAMES, n)
    obj_ids = np.arange(n)

    # Sample positions from a BEV disc (realistic sensor coverage)
    angles = rng.uniform(-np.pi, np.pi, n)
    radii = rng.exponential(scale=25.0, size=n).clip(0.5, 70.0)
    x = radii * np.cos(angles)
    y = radii * np.sin(angles)

    # Sample categories
    categories = rng.choice(CATEGORIES, n, p=[0.45, 0.25, 0.12, 0.12, 0.06])

    # Box volumes (by category, with noise)
    box_volumes = np.array([
        rng.normal(BOX_VOLUME_BY_CAT[c][0], BOX_VOLUME_BY_CAT[c][1])
        for c in categories
    ]).clip(0.01)

    # LiDAR point counts: higher near ego, lower far; also higher for large objects
    lidar_pts_mean = (
        20.0 / (1 + 0.005 * radii ** 2)   # decay with distance
        * (box_volumes / 5.0 + 0.2)        # scale with object size
    ).clip(0)
    lidar_pts = rng.poisson(lidar_pts_mean).astype(int)

    # Visibility level (synthetic; 1-4 scale like nuScenes)
    visibility = rng.integers(1, 5, n)

    # ── Detection probabilities (simple transparent rules) ──────────────────
    # Camera detection: drops with distance, drops for small boxes, drops at night
    #   (Here: drop with distance² and box_volume, probabilistically)
    p_cam = (
        0.85
        * np.exp(-0.0008 * radii ** 2)          # distance decay
        * (1 - np.exp(-0.3 * box_volumes))       # size effect
        * (0.5 + 0.5 * (visibility >= 3))        # visibility
    ).clip(0.05, 0.95)

    # LiDAR detection: drops when lidar_pts is very low (sparse returns)
    p_lid = (
        0.90
        * (1 - np.exp(-0.15 * lidar_pts))       # point-count effect
        * np.exp(-0.0002 * radii ** 2)           # mild distance decay
    ).clip(0.05, 0.95)

    cam_detected = rng.uniform(0, 1, n) < p_cam
    lidar_detected = rng.uniform(0, 1, n) < p_lid

    df = pd.DataFrame(
        {
            "frame_id": frame_ids,
            "obj_id": obj_ids,
            "x": x,
            "y": y,
            "cam_detected": cam_detected.astype(int),
            "lidar_detected": lidar_detected.astype(int),
            "category": categories,
            "lidar_pts": lidar_pts,
            "box_volume": box_volumes,
            "visibility": visibility,
            "dataset": "synthetic",
        }
    )
    return df


# ── Pipeline runner ───────────────────────────────────────────────────────────

def run_pipeline(df: pd.DataFrame, outdir: str, seed: int = 42):
    os.makedirs(outdir, exist_ok=True)

    print("\n" + "=" * 60)
    print("  CMPG SYNTHETIC DEMO — NOT PAPER DATA OR RESULTS")
    print("=" * 60)

    # Stage 1 — Classify
    print("\n[Stage 1] Classifying CMPG states ...")
    df = validate_input(df)
    df = classify_states(df)
    df = extract_attributes(df)

    dist = cmpg_distribution(df)
    print("\nOverall CMPG distribution (synthetic data):")
    print(dist.to_string(float_format="%.1f"))

    dist_cat = cmpg_distribution(df, by="category")
    print("\nPer-category distribution (synthetic data):")
    print(dist_cat.to_string(float_format="%.1f"))

    # Stage 2a — Spatial
    print("\n[Stage 2a] Building polar grid and computing MDS / Coverage ...")
    ct = build_cell_table(df, n_radial=6, n_angular=12, max_range=60.0, min_samples=20)
    print(f"  Valid cells: {len(ct)}")
    print(f"  MDS  mean: {ct['MDS'].mean():.3f}  range: [{ct['MDS'].min():.3f}, {ct['MDS'].max():.3f}]")
    print(f"  Cov  mean: {ct['Cov'].mean():.3f}")

    mds_path = os.path.join(outdir, "mds_coverage.png")
    fig = plot_mds_coverage(ct, save_path=mds_path)
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"  Figure saved → {mds_path}")

    # Stage 2b — Rules
    print("\n[Stage 2b] Mining FP-Growth association rules ...")
    try:
        rules = mine_rules(df, min_support_factor=3.0, min_confidence=0.4)
        print(f"  Rules found: {len(rules)}")
        top = top_rules(rules, k=5)
        if not top.empty:
            print("  Top-5 rules by lift:")
            for _, row in top.iterrows():
                ant = ", ".join(sorted(str(x) for x in row["antecedents"]))
                print(
                    f"    {ant}  →  {row['consequent_state']}  "
                    f"(sup={row['support']:.3f}, conf={row['confidence']:.3f}, "
                    f"lift={row['lift']:.3f})"
                )
    except Exception as e:
        print(f"  Rules skipped: {e}")

    # Stage 3a — Train
    print("\n[Stage 3a] Training LightGBM classifier (2-fold CV for speed) ...")
    train_result = train_cmpg_classifier(
        df, n_folds=2, seed=seed,
        lgb_params={"n_estimators": 100}
    )
    print(f"  CV macro-F1: {train_result['cv_macro_f1']:.4f} ± {train_result['cv_macro_f1_std']:.4f}")
    for state, v in train_result["per_class_f1"].items():
        print(f"    {state:12s}  {v['mean']:.4f} ± {v['std']:.4f}")

    # Stage 3b — SSFA
    print("\n[Stage 3b] Computing SSFA attribution transition matrix ...")
    ssfa = SSFA(max_background=500, seed=seed)
    ssfa.fit(train_result["model"], df)
    Phi = ssfa.transition_matrix(estimator="marginal", normalize=True)
    print("\n  SSFA Φ (normalised):")
    print(Phi.to_string(float_format="%.3f"))

    ssfa_path = os.path.join(outdir, "ssfa_matrix.png")
    fig = plot_transition_matrix(Phi, save_path=ssfa_path)
    plt.close(fig)
    print(f"  Figure saved → {ssfa_path}")

    # Stage 4a — MRM
    print("\n[Stage 4a] Building Modality Reliability Map ...")
    mrm = build_mrm(ct, seed=seed)
    s_c, s_l = mrm.query(0.0, 0.0)
    print(f"  MRM at ego origin: S_C={s_c:.3f}  S_L={s_l:.3f}")

    mrm_path = os.path.join(outdir, "mrm_field.npy")
    grid = mrm.to_grid(H=32, W=32)
    import numpy
    numpy.save(mrm_path, grid)
    print(f"  MRM grid (2, 32, 32) saved → {mrm_path}")

    print("\n" + "=" * 60)
    print("  Demo complete. All outputs in:", outdir)
    print("  Remember: these are SYNTHETIC results, not paper numbers.")
    print("=" * 60)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-objects", type=int, default=3000, help="Number of synthetic GT objects.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--outdir", default="examples/output", help="Output directory for figures/arrays.")
    args = parser.parse_args()

    print(f"Generating {args.n_objects} synthetic objects (seed={args.seed}) ...")
    print("NOTE: This is synthetic data — NOT real detectors, NOT paper results.")
    df = generate_synthetic_dataset(n=args.n_objects, seed=args.seed)
    print(f"Dataset: {len(df)} rows, {df['frame_id'].nunique()} frames, {df['category'].nunique()} categories")

    # Save synthetic input so users can inspect the format
    csv_path = os.path.join(args.outdir, "synthetic_input.csv")
    os.makedirs(args.outdir, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"Synthetic input table saved → {csv_path}")

    run_pipeline(df, outdir=args.outdir, seed=args.seed)


if __name__ == "__main__":
    main()
