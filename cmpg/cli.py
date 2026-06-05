"""
Command-line interface for CMPG-Bench.

Entry point: ``cmpg`` (installed by pyproject.toml).

Sub-commands
------------
cmpg classify    --input objs.csv --out states.parquet
cmpg distribution --input states.parquet --by category
cmpg spatial     --input states.parquet --out mds_cov.png
cmpg rules       --input states.parquet --min-conf 0.5 --top 7
cmpg train       --input states.parquet --cv 5 --seed 0
cmpg ssfa        --input states.parquet --model model.pkl --out ssfa.png
cmpg mrm         --input states.parquet --out mrm_field.npy

None of these commands depend on any detector; all inputs are user-supplied
match-outcome tables (see docs/input_format.md).
"""

from __future__ import annotations

import argparse
import sys


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_df(path: str):
    import pandas as pd
    from cmpg.schema import validate_input

    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    return validate_input(df)


def _ensure_classified(df):
    from cmpg.classify import classify_states, extract_attributes

    if "cmpg_state" not in df.columns:
        df = classify_states(df)
    if "distance" not in df.columns:
        df = extract_attributes(df)
    return df


# ── Sub-command handlers ──────────────────────────────────────────────────────

def cmd_classify(args):
    import pandas as pd
    from cmpg.classify import classify_states, extract_attributes

    print(f"Loading {args.input} ...")
    df = _load_df(args.input)
    df = classify_states(df)
    df = extract_attributes(df)
    print(df["cmpg_state"].value_counts().to_string())

    if args.out:
        if args.out.endswith(".parquet"):
            df.to_parquet(args.out, index=False)
        else:
            df.to_csv(args.out, index=False)
        print(f"Saved → {args.out}")


def cmd_distribution(args):
    from cmpg.classify import cmpg_distribution

    df = _load_df(args.input)
    df = _ensure_classified(df)

    by = args.by if args.by != "none" else None
    dist = cmpg_distribution(df, by=by)
    print("\nCMPG Distribution (%):")
    print(dist.to_string(float_format="%.1f"))


def cmd_spatial(args):
    import matplotlib
    matplotlib.use("Agg")

    from cmpg.spatial import build_cell_table
    from cmpg.viz import plot_mds_coverage

    df = _load_df(args.input)
    df = _ensure_classified(df)

    print(f"Building polar grid (n_radial={args.n_radial}, n_angular={args.n_angular}) ...")
    ct = build_cell_table(
        df,
        n_radial=args.n_radial,
        n_angular=args.n_angular,
        max_range=args.max_range,
        min_samples=args.min_samples,
    )
    print(f"Valid cells: {len(ct)}")
    print(f"  MDS  range: [{ct['MDS'].min():.3f}, {ct['MDS'].max():.3f}]")
    print(f"  Cov  range: [{ct['Cov'].min():.3f}, {ct['Cov'].max():.3f}]")

    if args.out:
        fig = plot_mds_coverage(ct, max_range=args.max_range, save_path=args.out)
        import matplotlib.pyplot as plt
        plt.close(fig)
        print(f"Figure saved → {args.out}")


def cmd_rules(args):
    from cmpg.rules import mine_rules, top_rules

    df = _load_df(args.input)
    df = _ensure_classified(df)

    min_support = None if args.min_support == "auto" else float(args.min_support)
    print(f"Mining FP-Growth rules (min_conf={args.min_conf}, top={args.top}) ...")
    rules = mine_rules(
        df,
        min_support=min_support,
        min_support_factor=float(args.min_support_factor),
        min_confidence=args.min_conf,
    )
    print(f"Rules found: {len(rules)}")
    top = top_rules(rules, k=args.top)
    if top.empty:
        print("No rules met the thresholds.")
    else:
        for i, row in top.iterrows():
            ant = ", ".join(sorted(str(x) for x in row["antecedents"]))
            print(
                f"  [{i+1:2d}] {ant}  →  {row['consequent_state']:12s}"
                f"  sup={row['support']:.3f}  conf={row['confidence']:.3f}"
                f"  lift={row['lift']:.3f}"
            )


def cmd_train(args):
    import pickle
    from cmpg.predict import train_cmpg_classifier

    df = _load_df(args.input)
    df = _ensure_classified(df)

    print(f"Training LightGBM classifier (cv={args.cv}, seed={args.seed}) ...")
    result = train_cmpg_classifier(df, n_folds=args.cv, seed=args.seed)
    print(f"\nCV macro-F1: {result['cv_macro_f1']:.4f} ± {result['cv_macro_f1_std']:.4f}")
    print("Per-class F1:")
    for state, v in result["per_class_f1"].items():
        print(f"  {state:12s}  {v['mean']:.4f} ± {v['std']:.4f}")

    if args.out:
        with open(args.out, "wb") as f:
            pickle.dump(result, f)
        print(f"Model saved → {args.out}")


def cmd_ssfa(args):
    import pickle
    from cmpg.ssfa import SSFA
    from cmpg.viz import plot_transition_matrix
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = _load_df(args.input)
    df = _ensure_classified(df)

    with open(args.model, "rb") as f:
        result = pickle.load(f)
    model = result["model"]

    print(f"Computing SSFA (estimator={args.estimator}) ...")
    ssfa = SSFA(seed=args.seed)
    ssfa.fit(model, df)
    Phi = ssfa.transition_matrix(estimator=args.estimator, normalize=True)

    print("\nSSFA Transition Matrix Φ (normalised):")
    print(Phi.to_string(float_format="%.3f"))

    if args.out:
        fig = plot_transition_matrix(Phi, save_path=args.out)
        plt.close(fig)
        print(f"Figure saved → {args.out}")


def cmd_mrm(args):
    import numpy as np
    from cmpg.spatial import build_cell_table
    from cmpg.mrm import build_mrm

    df = _load_df(args.input)
    df = _ensure_classified(df)

    print("Building polar cell table ...")
    ct = build_cell_table(df, n_radial=6, n_angular=12, min_samples=10)
    print(f"Cells: {len(ct)}")

    point_cloud = None
    if args.pointcloud:
        try:
            point_cloud = np.load(args.pointcloud)
            print(f"Point cloud loaded: {point_cloud.shape}")
        except Exception as e:
            print(f"Warning: could not load point cloud ({e}); using density proxy.")

    print("Fitting MRM ...")
    mrm = build_mrm(ct, point_cloud=point_cloud)

    if args.out:
        grid = mrm.to_grid(H=64, W=64)
        np.save(args.out, grid)
        print(f"MRM grid (2, 64, 64) saved → {args.out}")

    s_c, s_l = mrm.query(0.0, 0.0)
    print(f"MRM at ego origin: S_C={s_c:.3f}  S_L={s_l:.3f}")


# ── Argument parser ───────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cmpg",
        description=(
            "CMPG-Bench: Cross-Modal Perception Gap analysis framework.\n"
            "All commands operate on user-supplied detector match-outcome tables.\n"
            "See docs/input_format.md for the input specification."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # classify
    p = sub.add_parser("classify", help="Assign CMPG states to each GT object.")
    p.add_argument("--input", required=True, help="CSV or parquet input table.")
    p.add_argument("--out", default=None, help="Output path (csv or parquet).")

    # distribution
    p = sub.add_parser("distribution", help="Print CMPG state distribution table.")
    p.add_argument("--input", required=True)
    p.add_argument("--by", default="none",
                   help="Group by column (category/dist_bin/none). Default: none.")

    # spatial
    p = sub.add_parser("spatial", help="Compute BEV MDS & Coverage, optionally save figure.")
    p.add_argument("--input", required=True)
    p.add_argument("--out", default=None, help="Output figure path (e.g. mds_cov.png).")
    p.add_argument("--n-radial", type=int, default=6)
    p.add_argument("--n-angular", type=int, default=12)
    p.add_argument("--max-range", type=float, default=60.0)
    p.add_argument("--min-samples", type=int, default=30)

    # rules
    p = sub.add_parser("rules", help="Mine FP-Growth association rules.")
    p.add_argument("--input", required=True)
    p.add_argument("--min-support", default="auto",
                   help="Absolute min-support fraction or 'auto' (default).")
    p.add_argument("--min-support-factor", type=float, default=5.0,
                   help="Factor for adaptive support: σ_min = factor / |R|.")
    p.add_argument("--min-conf", type=float, default=0.5)
    p.add_argument("--top", type=int, default=7)

    # train
    p = sub.add_parser("train", help="Train LightGBM 4-class classifier with scene-stratified CV.")
    p.add_argument("--input", required=True)
    p.add_argument("--cv", type=int, default=5, help="Number of CV folds.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="Save model pickle to this path.")

    # ssfa
    p = sub.add_parser("ssfa", help="Compute SSFA attribution transition matrix.")
    p.add_argument("--input", required=True)
    p.add_argument("--model", required=True, help="Path to model pickle (from 'cmpg train --out').")
    p.add_argument("--estimator", choices=["marginal", "conditional"], default="marginal")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="Output figure path (e.g. ssfa.png).")

    # mrm
    p = sub.add_parser("mrm", help="Build Modality Reliability Map field.")
    p.add_argument("--input", required=True)
    p.add_argument("--pointcloud", default=None, help="Optional .npy point cloud (M, 3).")
    p.add_argument("--out", default=None, help="Save MRM grid to .npy.")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    handlers = {
        "classify": cmd_classify,
        "distribution": cmd_distribution,
        "spatial": cmd_spatial,
        "rules": cmd_rules,
        "train": cmd_train,
        "ssfa": cmd_ssfa,
        "mrm": cmd_mrm,
    }
    handlers[args.command](args)


if __name__ == "__main__":
    main()
