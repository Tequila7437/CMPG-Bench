# CMPG-Bench

**Cross-Modal Perception Gap analysis framework for autonomous driving.**

Implementation of the CMPG analysis pipeline from:

> *"Mining Cross-Modal Perception Gaps in Autonomous Driving: When Camera and
> LiDAR Disagree"*  \[CITATION / arXiv link TBD\]

---

## What this repository provides

CMPG-Bench is a complete implementation of the **CMPG analysis pipeline** —
a four-stage data-mining framework for cross-modal perception gaps:

- **Stage 1 — Perception-state classification & attribute extraction.**
  Labels every object as BOTH / CAM_ONLY / LIDAR_ONLY / NEITHER and builds its
  multi-dimensional attribute vector (distance, azimuth, LiDAR point count,
  box volume, visibility, category).
- **Stage 2 — Spatial & rule mining.** Polar-grid BEV analysis computing
  per-cell Modality Dominance Score and Joint Coverage, plus FP-Growth
  association-rule mining with support / confidence / lift.
- **Stage 3 — Predictive modeling & SSFA.** A LightGBM 4-class classifier with
  scene-stratified cross-validation, and **Spatially Stratified Feature
  Attribution (SSFA)** — our distance-conditioned Shapley analysis producing the
  attribution transition matrix, with faithfulness and estimator-orthogonality
  diagnostics.
- **Stage 4 — Reliability mapping & injection.** Builds the detection-free
  **Modality Reliability Map (MRM)** and the lightweight, differentiable
  **Prior-Guided Spatial Attention (PGSA)** layer (PyTorch) that injects it into
  any feature-level fusion detector.

Every formula in the paper is implemented and unit-tested (50 tests).
Run `examples/synthetic_demo.py` to see the full pipeline end-to-end.

## Inputs: bring your own detectors

The framework operates on **detector match outcomes**, which you supply as a
simple CSV/parquet table: for each ground-truth object, whether your camera-only
and LiDAR-only detectors matched it, plus its attributes. This keeps CMPG-Bench
**detector-agnostic** — it works with *any* detector pair (StreamPETR,
TransFusion-L, CenterPoint, …), which is exactly the point: the CMPG label is
detector-dependent, so the framework reproduces the *analysis*, and the specific
percentages and F1 scores you obtain reflect *your* detectors.

See [`docs/input_format.md`](docs/input_format.md) and
[`examples/adapters/README.md`](examples/adapters/README.md) for how to produce
the input table from your own detectors.

---

## Install

```bash
git clone https://github.com/your-org/cmpg-bench
cd cmpg-bench
pip install -e .
# With PGSA (requires PyTorch):
# pip install -e ".[pgsa]"
```

Python ≥ 3.9 required.

---

## Quickstart

Run the demo to see the full pipeline end-to-end:

```bash
python examples/synthetic_demo.py
```

This generates a small synthetic dataset, runs the complete pipeline
(classification → spatial mining → association rules → LightGBM → SSFA → MRM),
and saves the figures and tables to `examples/output/`. The synthetic generator
is a stand-in for real detector output, so you can explore every stage without
needing a dataset or detectors of your own.

---

## Input format

See [docs/input_format.md](docs/input_format.md) for the full specification.

Quick summary — one CSV row per GT object:

| Column | Type | Description |
|---|---|---|
| `frame_id` | str/int | Scene/frame identifier |
| `obj_id` | str/int | Object ID within frame |
| `x`, `y` | float | BEV centre in ego coordinates (metres) |
| `cam_detected` | 0/1 | Did camera-only detector match this GT? |
| `lidar_detected` | 0/1 | Did LiDAR-only detector match this GT? |
| `category` | str | Semantic class |
| `lidar_pts` | int | LiDAR point count in box |
| `box_volume` | float | l·w·h volume |
| `visibility` | int | Observability level (optional) |

`distance = √(x²+y²)` and `azimuth = atan2(y,x)` are derived automatically.

**How to produce this table from your detectors:**

1. Run camera-only and LiDAR-only detectors on the same validation set.
2. For each GT object, compute BEV IoU against same-class predictions for
   each modality.  Set `cam_detected = 1` if max IoU ≥ τ (default τ = 0.3).
3. Write one row per GT object.

See the adapter template at
[examples/adapters/template_adapter.py](examples/adapters/template_adapter.py).

---

## Pipeline overview

The four-stage pipeline runs entirely on your detector-match table:

### Stage 1 — `cmpg/classify.py`

Assigns a CMPG perception state to every GT object:

| State | Condition |
|---|---|
| `BOTH` | cam ∧ lidar |
| `CAM_ONLY` | cam ∧ ¬lidar |
| `LIDAR_ONLY` | ¬cam ∧ lidar |
| `NEITHER` | ¬cam ∧ ¬lidar |

```python
from cmpg.classify import classify_states, cmpg_distribution
df = classify_states(df)
print(cmpg_distribution(df, by="category"))
```

### Stage 2 — `cmpg/spatial.py` + `cmpg/rules.py`

**BEV polar-grid analysis** (paper eq. 1–4):

```
R_C(g) = (N_BOTH + N_CAM) / N_total          # camera recall      [eq. 1]
R_L(g) = (N_BOTH + N_LID) / N_total          # LiDAR recall       [eq. 2]
MDS(g) = R_C(g) − R_L(g)   ∈ [−1, 1]         # dominance score    [eq. 3]
Cov(g) = 1 − N_NEI / N_total   ∈ [0, 1]       # joint coverage     [eq. 4]
```

**FP-Growth association rules** targeting CMPG states; lift = confidence /
base\_rate(consequent).

### Stage 3 — `cmpg/predict.py` + `cmpg/ssfa.py`

**LightGBM 4-class classifier** with scene-stratified 5-fold CV
(no frame appears in both train and val).

**SSFA** — Spatially Stratified Feature Attribution (paper eq. 5–6):
SHAP attribution using a per-zone reference distribution instead of the
global background, preventing physically unrealistic counterfactuals.

```
φ_k^(r)(j) = Σ_{S ⊆ F\{k}} w_S · [E_r[f|a_{S∪k}] − E_r[f|a_S]]    [eq. 5]
Φ[r,k]     = (1/|R^(r)|) Σ_{j ∈ R^(r)} |φ_k^(r)(j)|               [eq. 6]
```

Two estimator backends (`marginal` / `conditional`) demonstrate
estimator-orthogonality.

### Stage 4 — `cmpg/mrm.py` + `cmpg/pgsa.py`

**MRM** — detection-free BEV reliability field (paper eq. 7):
Zone-specific regressors map `(d, θ, ρ) → (S_C, S_L)`.

**PGSA** — Prior-Guided Spatial Attention layer (paper eq. 8–9):

```
s_m(x,y) = w_m^T F_m(x,y) + λ · log S_m(x,y)                 [eq. 8]
α_m(x,y) = exp(s_m) / (exp(s_C) + exp(s_L))                   [eq. 9]
F̃_m(x,y) = α_m(x,y) · F_m(x,y)
```

When S\_C = S\_L, the prior terms cancel and the gate is purely feature-driven.

---

## Command-line interface

```bash
cmpg classify    --input objs.csv --out states.parquet
cmpg distribution --input states.parquet --by category
cmpg spatial     --input states.parquet --out mds_cov.png
cmpg rules       --input states.parquet --min-conf 0.5 --top 7
cmpg train       --input states.parquet --cv 5 --seed 0 --out model.pkl
cmpg ssfa        --input states.parquet --model model.pkl --out ssfa.png
cmpg mrm         --input states.parquet --out mrm_field.npy
```

---

## Reproducing the paper's analyses on your data

Running this framework with **your own camera and LiDAR detector pair** will
reproduce the *analysis pipeline* described in the paper.  The resulting numbers
(CMPG distribution percentages, F1 scores, attribution weights) will differ from
the paper's values because:

1. The CMPG label is detector-dependent: a different detector pair produces
   different BOTH / CAM\_ONLY / LIDAR\_ONLY / NEITHER assignments.
2. The paper's specific numbers (e.g. Table II percentages) were computed with
   the authors' specific detector configuration on nuScenes.

This is expected and correct: the framework is a reusable *analysis tool*, not a
fixed benchmark with frozen results.

---

## PGSA integration guide

```python
# Install with torch support:
#   pip install cmpg-bench[pgsa]

import torch
from cmpg.pgsa import PGSA
from cmpg.mrm import build_mrm

mrm = build_mrm(cell_table)              # fitted MRM (build once)
pgsa = PGSA(channels=C).to(device)      # C = BEV feature channels; train jointly

# Inside your detector's forward():
S_C, S_L = ...                          # rasterise mrm.to_grid() to tensors
F_tilde_C, F_tilde_L = pgsa(F_C, F_L, S_C, S_L)
fused = host_fusion(F_tilde_C, F_tilde_L)
```

For camera architectures whose features are **not in BEV** (e.g. TransFusion-L's
image branch), lift them to the shared BEV grid first (BEVPool, view transformer,
deformable cross-attention), then apply PGSA.

---

## Module reference

| Module | Stage | Contents |
|---|---|---|
| `cmpg/schema.py` | Input | Schema validation, CSV/parquet loaders |
| `cmpg/classify.py` | Stage 1 | `classify_states`, `cmpg_distribution`, `bin_distance` |
| `cmpg/spatial.py` | Stage 2a | `polar_grid`, `compute_mds`, `compute_coverage`, `azimuthal_profile` |
| `cmpg/rules.py` | Stage 2b | `mine_rules`, `top_rules`, `decision_table` |
| `cmpg/predict.py` | Stage 3a | `train_cmpg_classifier`, `scene_stratified_kfold`, `train_zone_specific` |
| `cmpg/ssfa.py` | Stage 3b | `SSFA` (transition\_matrix, faithfulness, rank\_stability) |
| `cmpg/mrm.py` | Stage 4a | `build_mrm`, `MRMField`, `bin_point_cloud` |
| `cmpg/pgsa.py` | Stage 4b | `PGSA` (PyTorch `nn.Module`; optional dep) |
| `cmpg/stats.py` | Validation | `chi_square_cramers_v`, `kruskal_wallis_eta2`, `paired_t_test` |
| `cmpg/viz.py` | Figures | `plot_mds_coverage`, `plot_transition_matrix` |
| `cmpg/cli.py` | CLI | `cmpg` entry point |

---

## Running tests

```bash
pip install -e ".[dev]"
python -m pytest tests/ -v
```

PGSA tests require `torch` and are automatically skipped otherwise.

---

## Citation

If you use this framework, please cite:

```bibtex
@inproceedings{cmpg2026,
  title   = {Mining Cross-Modal Perception Gaps in Autonomous Driving:
             When Camera and LiDAR Disagree},
  author  = {[Authors TBD]},
  booktitle = {Proceedings of the IEEE International Conference on
               Data Mining (ICDM)},
  year    = {2026},
  note    = {[arXiv link TBD]}
}
```

---

## License

MIT — see [LICENSE](LICENSE).

## Contributing

Bug reports and pull requests are welcome. For larger changes, please open an
issue first to discuss what you'd like to change.

CMPG-Bench is designed to be detector-agnostic: it operates on detector match
outcomes that users supply, so contributions should keep this interface intact
and avoid hard-coupling the framework to any specific detector.
