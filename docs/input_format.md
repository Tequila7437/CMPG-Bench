# CMPG-Bench Input Format

## Overview

CMPG-Bench requires **one table** — one row per ground-truth object — recording
whether each modality's detector matched that object.  This table is the only
thing the framework reads from a detector; all downstream analysis (classification,
rules, LightGBM, SSFA, MRM) runs on this table alone.

---

## Column specification

| Column | Type | Required | Description |
|---|---|---|---|
| `frame_id` | str or int | **yes** | Scene / frame identifier. Used for scene-stratified CV splits; objects from the same frame are always kept together. |
| `obj_id` | str or int | **yes** | Unique object ID within the frame. |
| `x` | float | **yes** | Object centre, longitudinal axis, ego BEV coordinates (metres). Forward = +x. |
| `y` | float | **yes** | Object centre, lateral axis, ego BEV coordinates (metres). Left = +y. |
| `cam_detected` | bool or int (0/1) | **yes** | Did the **camera-only** detector match this GT object at BEV IoU ≥ τ? |
| `lidar_detected` | bool or int (0/1) | **yes** | Did the **LiDAR-only** detector match this GT object at BEV IoU ≥ τ? |
| `category` | str | **yes** | Semantic class (e.g. `car`, `pedestrian`, `truck`, `bicycle`, `traffic_cone`). Must be non-empty. |
| `lidar_pts` | int | **yes** | Number of LiDAR points inside the GT 3-D box. Must be ≥ 0. |
| `box_volume` | float | **yes** | Bounding box volume l·w·h (cubic metres). Must be > 0. |
| `visibility` | int or str | optional | Observability level (dataset-specific). Nullable. |
| `dataset` | str | optional | Tag for cross-dataset analysis (`nuscenes` / `kitti` / `waymo` / …). |

### Derived columns (computed automatically)

The following columns are **not** required as input; they are computed by
`validate_input()` and `extract_attributes()`:

| Column | Formula |
|---|---|
| `distance` | √(x² + y²) — metres from ego |
| `azimuth` | atan2(y, x) — radians, (−π, π] |

---

## Validation rules

`cmpg.schema.validate_input(df)` raises a clear `ValueError` if any of the
following are violated:

- Any required column is missing.
- `x` or `y` contains NaN or non-finite values.
- `lidar_pts < 0`.
- `box_volume ≤ 0`.
- `cam_detected` or `lidar_detected` contains values other than 0 / 1 / True / False.
- `category` contains empty strings.

---

## Worked example

```python
import pandas as pd
from cmpg.schema import validate_input
from cmpg.classify import classify_states

df = pd.DataFrame({
    "frame_id":       ["scene_001", "scene_001", "scene_002"],
    "obj_id":         [0,           1,           0          ],
    "x":              [12.3,        -5.0,        30.1       ],
    "y":              [0.8,         14.2,        -2.3       ],
    "cam_detected":   [1,           0,           1          ],
    "lidar_detected": [1,           1,           0          ],
    "category":       ["car",       "pedestrian","truck"    ],
    "lidar_pts":      [45,          3,           120        ],
    "box_volume":     [8.2,         0.4,         28.0       ],
})

df = validate_input(df)  # adds distance, azimuth; validates types
df = classify_states(df) # adds cmpg_state column
print(df[["category", "distance", "cmpg_state"]])
```

Expected output:
```
      category   distance  cmpg_state
0          car  12.326...        BOTH
1   pedestrian  14.851...  LIDAR_ONLY
2        truck  30.188...    CAM_ONLY
```

---

## How to produce this table from your own detectors

### Step 1 — Run detectors separately

Run your camera-only detector and your LiDAR-only detector on the **same
validation set**.  Keep their prediction files separate.

Supported detectors (examples; any detector that outputs 3-D bounding boxes
works):

| Modality | Examples |
|---|---|
| Camera | StreamPETR, Far3D, FCOS3D, MonoDETR, BEVFormer |
| LiDAR | TransFusion-L, PointPillars, PointRCNN, CenterPoint |

### Step 2 — Match predictions against GT by BEV IoU

For each GT object `g` in each frame `f`:

```
cam_detected[g,f]   = max_{p ∈ cam_preds[f], class(p)==class(g)}  BEV_IoU(g, p) ≥ τ
lidar_detected[g,f] = max_{p ∈ lidar_preds[f], class(p)==class(g)} BEV_IoU(g, p) ≥ τ
```

Recommended threshold: **τ = 0.3** (paper default; also try 0.25 and 0.5 for
sensitivity analysis).

BEV IoU is the standard 2-D IoU of the ground-truth and prediction polygons
projected onto the BEV plane (ignoring height).  For axis-aligned boxes this
simplifies to the rectangle IoU.  For rotated boxes use `shapely.Polygon` or
equivalent.

### Step 3 — Fill in the remaining columns from the GT annotation

- `x`, `y` from the GT box centre, transformed to ego BEV coordinates.
- `lidar_pts` from your dataset's point-count annotation (nuScenes provides
  this directly; for KITTI/Waymo you can count points inside the GT box).
- `box_volume` = l · w · h from the GT box size.
- `category` from the GT label (map to a canonical string).
- `visibility` from the dataset's observability annotation (optional).

### Step 4 — Write and validate

```python
df.to_csv("my_detections.csv", index=False)
# Verify the table is valid before running the pipeline:
from cmpg.schema import validate_input
validate_input(pd.read_csv("my_detections.csv"))
```

### Using the adapter template

Copy `examples/adapters/template_adapter.py`, fill in `load_camera_predictions`,
`load_lidar_predictions`, and `load_ground_truth`, then run:

```bash
python examples/adapters/template_adapter.py \\
    --cam-preds  camera_preds.json \\
    --lidar-preds lidar_preds.pkl  \\
    --gt          gt_annotations.json \\
    --out         my_detections.csv
```

---

## Notes

- One row per **GT object** (not per prediction).  Predictions that don't match
  any GT are ignored; the CMPG label is a property of the GT object.
- If an object is detected by multiple predictions, take the highest-IoU match.
- If you have multiple detector pairs (e.g. StreamPETR + TransFusion-L and also
  FCOS3D + PointPillars), produce a separate table for each pair and run the
  pipeline independently.  The `dataset` column can tag each table for
  cross-dataset analysis.
