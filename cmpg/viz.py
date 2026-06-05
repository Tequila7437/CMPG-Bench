"""
Visualisation helpers (matplotlib only — no seaborn dependency).

plot_mds_coverage  → two-panel BEV heatmap (mirrors paper Fig. 3 layout)
plot_transition_matrix → SSFA attribution heatmap (mirrors paper Fig. 4 layout)
"""

from __future__ import annotations

from typing import Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless environments
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_mds_coverage(
    cell_table: pd.DataFrame,
    max_range: float = 60.0,
    figsize: Tuple[float, float] = (14, 6),
    mds_percentile_clip: float = 95.0,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Two-panel BEV heatmap: MDS (left) and Joint Coverage (right).

    Mirrors the layout of paper Fig. 3.  All values are computed from the
    user-supplied data; no paper numbers are embedded.

    Each cell's BEV position is taken as the midpoint of its polar bin,
    converted to Cartesian for scatter-based pseudo-heatmap rendering.

    Parameters
    ----------
    cell_table : pd.DataFrame
        Output of ``build_cell_table`` — must include ``MDS``, ``Cov``,
        ``r_lo``, ``r_hi``, ``a_lo``, ``a_hi``.
    max_range : float
        Axis limits in metres.
    figsize : tuple
        Figure size.
    mds_percentile_clip : float
        Clip MDS colour range to this percentile (avoids outlier dominance).
    save_path : str, optional
        If given, save figure to this path (e.g. ``"mds_cov.png"``).

    Returns
    -------
    matplotlib.figure.Figure
    """
    from matplotlib.colors import TwoSlopeNorm

    ct = cell_table.copy()
    r_mid = 0.5 * (ct["r_lo"].values + ct["r_hi"].values)
    a_mid = 0.5 * (ct["a_lo"].values + ct["a_hi"].values)
    x = r_mid * np.cos(a_mid)
    y = r_mid * np.sin(a_mid)
    s = r_mid * (2 * np.pi / ct["a_hi"].sub(ct["a_lo"]).values) * 0.3
    s = np.clip(s, 20, 400)

    mds = ct["MDS"].values
    cov = ct["Cov"].values

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # MDS panel (blue = LiDAR-dominant; red = camera-dominant)
    vmax = float(np.nanpercentile(np.abs(mds), mds_percentile_clip))
    vmax = max(vmax, 0.01)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    sc1 = ax1.scatter(x, y, c=mds, cmap="RdBu", norm=norm, s=40, alpha=0.85)
    plt.colorbar(sc1, ax=ax1, shrink=0.75, label="MDS = R_C − R_L")
    for r in [20, 40]:
        ax1.add_patch(plt.Circle((0, 0), r, fill=False, color="gray",
                                 linestyle="--", alpha=0.4, lw=0.8))
    ax1.plot(0, 0, "g^", markersize=8, zorder=10, label="ego")
    ax1.set_xlim(-max_range, max_range)
    ax1.set_ylim(-max_range, max_range)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_title(
        "Modality Dominance Score (MDS)\n"
        "Blue = LiDAR-dominant  |  Red = Camera-dominant",
        fontsize=10,
        fontweight="bold",
    )
    ax1.set_aspect("equal")
    ax1.grid(True, alpha=0.2)

    # Coverage panel
    sc2 = ax2.scatter(x, y, c=cov, cmap="YlGn", vmin=0, vmax=1, s=40, alpha=0.85)
    plt.colorbar(sc2, ax=ax2, shrink=0.75, label="Joint Coverage = 1 − NEITHER/total")
    for r in [20, 40]:
        ax2.add_patch(plt.Circle((0, 0), r, fill=False, color="gray",
                                 linestyle="--", alpha=0.4, lw=0.8))
    ax2.plot(0, 0, "g^", markersize=8, zorder=10, label="ego")
    ax2.set_xlim(-max_range, max_range)
    ax2.set_ylim(-max_range, max_range)
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.set_title(
        "Joint Coverage\n"
        "White/Yellow = Low  |  Green = Full",
        fontsize=10,
        fontweight="bold",
    )
    ax2.set_aspect("equal")
    ax2.grid(True, alpha=0.2)

    plt.suptitle(
        "BEV Spatial Analysis — computed from user-supplied detector outputs",
        fontsize=11,
    )
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_transition_matrix(
    Phi: pd.DataFrame,
    highlight_top1: bool = True,
    figsize: Tuple[float, float] = (10, 4),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """SSFA attribution transition matrix heatmap.

    Mirrors the layout of paper Fig. 4.  Values are computed from user data.

    Parameters
    ----------
    Phi : pd.DataFrame
        Row-normalised Φ matrix from ``SSFA.transition_matrix(normalize=True)``.
        Rows = distance zones, columns = features.
    highlight_top1 : bool
        If True, draw a cyan rectangle around the top-1 feature per zone.
    figsize : tuple
        Figure size.
    save_path : str, optional
        If given, save figure to this path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    data = Phi.values.astype(float)
    im = ax.imshow(data, cmap="YlOrRd", vmin=0, vmax=data.max())
    plt.colorbar(im, ax=ax, shrink=0.8, label="Normalised attribution weight")

    ax.set_xticks(range(Phi.shape[1]))
    ax.set_xticklabels(Phi.columns, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(Phi.shape[0]))
    ax.set_yticklabels(Phi.index, fontsize=9)
    ax.set_xlabel("Feature", fontsize=10)
    ax.set_ylabel("Distance zone", fontsize=10)
    ax.set_title(
        "SSFA Attribution Transition Matrix Φ\n"
        "(row-normalised; computed from user data)",
        fontsize=10,
        fontweight="bold",
    )

    # Annotate each cell
    for ri in range(data.shape[0]):
        for ci in range(data.shape[1]):
            ax.text(
                ci, ri, f"{data[ri, ci]:.2f}",
                ha="center", va="center", fontsize=7,
                color="black" if data[ri, ci] < 0.5 * data.max() else "white",
            )

    # Highlight top-1 per zone
    if highlight_top1:
        for ri in range(data.shape[0]):
            ci_top = int(np.argmax(data[ri]))
            rect = mpatches.FancyBboxPatch(
                (ci_top - 0.45, ri - 0.45), 0.9, 0.9,
                boxstyle="round,pad=0.05",
                linewidth=2,
                edgecolor="cyan",
                facecolor="none",
            )
            ax.add_patch(rect)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
