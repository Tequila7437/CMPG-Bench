# Writing a Detector Adapter for CMPG-Bench

## What an adapter does

An adapter converts **your detector's raw prediction files** (bounding box JSON,
pickle, HDF5, …) into the standard CMPG input table described in
`docs/input_format.md`.

The adapter performs one job:

> For each ground-truth object, decide whether the camera-only detector
> matched it and whether the LiDAR-only detector matched it (by BEV IoU > τ),
> and write the result into a CSV with the documented columns.

Once you have that CSV, every CMPG analysis stage (classification → rules →
LightGBM → SSFA → MRM) runs without any further detector code.

---

## Matching logic (BEV IoU)

The standard CMPG matching protocol:

1. Run your **camera-only** detector (e.g. StreamPETR, Far3D, FCOS3D) and
   collect all per-frame predictions with class labels and 3-D bounding boxes.
2. Run your **LiDAR-only** detector (e.g. TransFusion-L, PointPillars) and
   collect predictions.
3. For each GT object in each frame:
   - Compute BEV IoU against all same-class camera predictions.  If the
     maximum IoU ≥ τ (default τ = 0.3), set `cam_detected = 1`.
   - Repeat for LiDAR predictions → `lidar_detected`.
4. Write one CSV row per GT object with all required columns.

```
BEV IoU = intersection_area(BEV_gt, BEV_pred) / union_area(BEV_gt, BEV_pred)
```

The threshold τ is configurable; we default to 0.3 (distance-based, not
volume-based) to match the paper.

---

## Using the template

Copy `template_adapter.py` to your project, fill in the three functions, and
run it to produce `my_detections.csv`.  Then:

```bash
cmpg classify --input my_detections.csv --out states.parquet
cmpg distribution --input states.parquet --by category
cmpg spatial --input states.parquet --out mds_cov.png
# … (remaining pipeline steps)
```

---

## Supported dataset formats (examples)

| Dataset | GT source | Camera pred format | LiDAR pred format |
|---|---|---|---|
| nuScenes | NuScenesEval JSON | Far3D / FCOS3D JSON | TransFusion-L / OpenPCDet pkl |
| KITTI | KITTI label .txt | MonoDETR .txt | PointRCNN .txt |
| Waymo | Waymo TFRecord | | |

For nuScenes, the existing code in the separate `cmpg_release/` directory
(which is NOT part of this package) shows how to load predictions and compute
BEV IoU using `shapely`.  You can adapt that logic here.

---

## Inserting PGSA into your fusion detector

Once you have the MRM field, integrate PGSA as follows:

```python
import torch
from cmpg.pgsa import PGSA
from cmpg.mrm import build_mrm

# --- one-time setup ---
mrm = build_mrm(cell_table)           # fitted MRM

pgsa = PGSA(channels=C).to(device)   # C = your BEV feature channels
                                       # (train jointly with your detector)

# --- inside your detector's forward() ---
S_C, S_L = mrm_to_tensors(mrm, batch_bev_grid)   # user-supplied helper

F_tilde_C, F_tilde_L = pgsa(F_C, F_L, S_C, S_L)
fused = your_detector.native_fusion(F_tilde_C, F_tilde_L)
```

For camera architectures whose image features are **not already in BEV**
(e.g. TransFusion-L's image branch), lift them to the shared BEV grid first
(e.g. BEVPool, view transformer, or deformable cross-attention) and then apply
PGSA.
