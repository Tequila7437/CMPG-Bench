"""
CMPG Adapter Template.

Fill in the three functions below to convert YOUR detector's prediction files
into the CMPG input table (docs/input_format.md).

Usage (after filling in the functions):
    python template_adapter.py \\
        --cam-preds  /path/to/camera_predictions.json \\
        --lidar-preds /path/to/lidar_predictions.pkl  \\
        --gt          /path/to/ground_truth.json      \\
        --out         my_detections.csv

Then run the CMPG pipeline:
    cmpg classify --input my_detections.csv --out states.parquet
    cmpg distribution --input states.parquet --by category
    # ... (remaining pipeline steps)
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


# ── STEP 1: Load predictions ──────────────────────────────────────────────────

def load_camera_predictions(path: str) -> Dict[str, List[Dict]]:
    """Load camera-only detector predictions.

    Returns
    -------
    dict mapping frame_id → list of prediction dicts.
    Each prediction dict should have at minimum:
        'bbox_bev': (cx, cy, w, l, yaw)  — BEV box parameters
        'class':    str                   — class label
        'score':    float                 — detection confidence
    """
    raise NotImplementedError(
        "Fill in load_camera_predictions() for your detector format."
    )


def load_lidar_predictions(path: str) -> Dict[str, List[Dict]]:
    """Load LiDAR-only detector predictions.

    Same format as load_camera_predictions.
    """
    raise NotImplementedError(
        "Fill in load_lidar_predictions() for your detector format."
    )


def load_ground_truth(path: str) -> Dict[str, List[Dict]]:
    """Load ground-truth annotations.

    Returns
    -------
    dict mapping frame_id → list of GT dicts.
    Each GT dict should have at minimum:
        'bbox_bev': (cx, cy, w, l, yaw) — BEV box parameters
        'class':    str                  — class label
        'x', 'y':   float               — BEV centre in ego coordinates
        'lidar_pts': int                 — LiDAR point count
        'box_volume': float              — l·w·h volume
        'visibility': int (optional)
    """
    raise NotImplementedError(
        "Fill in load_ground_truth() for your dataset format."
    )


# ── STEP 2: BEV IoU ───────────────────────────────────────────────────────────

def bev_iou(box1: Tuple, box2: Tuple) -> float:
    """Compute BEV IoU between two boxes.

    Parameters
    ----------
    box1, box2 : tuple
        (cx, cy, w, l, yaw_radians)

    Returns
    -------
    float in [0, 1]
    """
    try:
        from shapely.geometry import Polygon

        def _corners(cx, cy, w, l, yaw):
            cos_y, sin_y = np.cos(yaw), np.sin(yaw)
            hw, hl = w / 2, l / 2
            pts = np.array([[-hw, -hl], [hw, -hl], [hw, hl], [-hw, hl]])
            rot = np.array([[cos_y, -sin_y], [sin_y, cos_y]])
            return pts @ rot.T + np.array([cx, cy])

        p1 = Polygon(_corners(*box1))
        p2 = Polygon(_corners(*box2))
        if not p1.is_valid or not p2.is_valid:
            return 0.0
        inter = p1.intersection(p2).area
        return inter / (p1.union(p2).area + 1e-9)

    except ImportError:
        # Fallback: axis-aligned approximation (less accurate)
        cx1, cy1, w1, l1, _ = box1
        cx2, cy2, w2, l2, _ = box2
        ix = max(0.0, min(cx1 + w1 / 2, cx2 + w2 / 2) - max(cx1 - w1 / 2, cx2 - w2 / 2))
        iy = max(0.0, min(cy1 + l1 / 2, cy2 + l2 / 2) - max(cy1 - l1 / 2, cy2 - l2 / 2))
        inter = ix * iy
        union = w1 * l1 + w2 * l2 - inter
        return float(inter / (union + 1e-9))


# ── STEP 3: Match and build the CMPG table ────────────────────────────────────

def match(
    gt_box: Tuple,
    predictions: List[Dict],
    gt_class: str,
    iou_threshold: float = 0.3,
    score_threshold: float = 0.0,
) -> bool:
    """Return True if any same-class prediction matches the GT box by BEV IoU.

    Parameters
    ----------
    gt_box : tuple
        (cx, cy, w, l, yaw_radians) of the ground-truth box.
    predictions : list of dict
        Predictions for the frame, each with keys ``'bbox_bev'``, ``'class'``,
        and optionally ``'score'``.
    gt_class : str
        The GT object's class label; only same-class predictions are considered.
    iou_threshold : float
        Positive-match threshold τ. Default 0.3.
    score_threshold : float
        Ignore predictions below this confidence score.

    Returns
    -------
    bool
        True if max BEV IoU against any qualifying prediction ≥ τ.
    """
    best = max(
        (
            bev_iou(gt_box, p["bbox_bev"])
            for p in predictions
            if p.get("class") == gt_class
            and p.get("score", 1.0) >= score_threshold
        ),
        default=0.0,
    )
    return best >= iou_threshold


def build_cmpg_table(
    gt_by_frame: Dict[str, List[Dict]],
    cam_preds_by_frame: Dict[str, List[Dict]],
    lidar_preds_by_frame: Dict[str, List[Dict]],
    iou_threshold: float = 0.3,
    score_threshold_cam: float = 0.3,
    score_threshold_lidar: float = 0.1,
) -> pd.DataFrame:
    """Match predictions against GT and produce the CMPG input table.

    Parameters
    ----------
    gt_by_frame : dict
        Ground truth, as returned by load_ground_truth().
    cam_preds_by_frame, lidar_preds_by_frame : dict
        Predictions, as returned by load_*_predictions().
    iou_threshold : float
        BEV IoU threshold τ for a positive match. Default 0.3.
    score_threshold_cam, score_threshold_lidar : float
        Minimum detection score to consider a prediction.

    Returns
    -------
    pd.DataFrame
        CMPG input table ready for validate_input().
    """
    rows = []

    for frame_id, gt_list in gt_by_frame.items():
        cam_preds = cam_preds_by_frame.get(str(frame_id), [])
        lidar_preds = lidar_preds_by_frame.get(str(frame_id), [])

        # Filter by score
        cam_preds = [p for p in cam_preds if p.get("score", 1.0) >= score_threshold_cam]
        lidar_preds = [p for p in lidar_preds if p.get("score", 1.0) >= score_threshold_lidar]

        for obj_id, gt in enumerate(gt_list):
            gt_box = gt["bbox_bev"]
            gt_cls = gt["class"]

            cam_detected   = int(match(gt_box, cam_preds,   gt_cls, iou_threshold, score_threshold_cam))
            lidar_detected = int(match(gt_box, lidar_preds, gt_cls, iou_threshold, score_threshold_lidar))

            rows.append(
                {
                    "frame_id": frame_id,
                    "obj_id": f"{frame_id}_{obj_id}",
                    "x": float(gt["x"]),
                    "y": float(gt["y"]),
                    "cam_detected": cam_detected,
                    "lidar_detected": lidar_detected,
                    "category": gt_cls,
                    "lidar_pts": int(gt.get("lidar_pts", 0)),
                    "box_volume": float(gt.get("box_volume", 1.0)),
                    "visibility": gt.get("visibility", None),
                }
            )

    return pd.DataFrame(rows)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cam-preds",   required=True)
    parser.add_argument("--lidar-preds", required=True)
    parser.add_argument("--gt",          required=True)
    parser.add_argument("--out",         default="my_detections.csv")
    parser.add_argument("--iou-thresh",  type=float, default=0.3)
    parser.add_argument("--score-thresh-cam",   type=float, default=0.3)
    parser.add_argument("--score-thresh-lidar", type=float, default=0.1)
    args = parser.parse_args()

    print("Loading ground truth ...")
    gt = load_ground_truth(args.gt)

    print("Loading camera predictions ...")
    cam = load_camera_predictions(args.cam_preds)

    print("Loading LiDAR predictions ...")
    lid = load_lidar_predictions(args.lidar_preds)

    print("Matching ...")
    df = build_cmpg_table(
        gt, cam, lid,
        iou_threshold=args.iou_thresh,
        score_threshold_cam=args.score_thresh_cam,
        score_threshold_lidar=args.score_thresh_lidar,
    )

    from cmpg.schema import validate_input
    df = validate_input(df)

    df.to_csv(args.out, index=False)
    print(f"Saved {len(df)} rows → {args.out}")


if __name__ == "__main__":
    main()
