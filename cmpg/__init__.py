"""
CMPG-Bench: Cross-Modal Perception Gap analysis framework.

This package implements the CMPG analysis pipeline from:
  "Mining Cross-Modal Perception Gaps in Autonomous Driving:
   When Camera and LiDAR Disagree"  [CITATION/arXiv link TBD]

The framework labels ground-truth objects by their detection state
(BOTH / CAM_ONLY / LIDAR_ONLY / NEITHER) based on user-supplied detector
match outcomes, then mines spatial patterns, association rules, predictive
models, and spatially stratified feature attributions (SSFA).

**No detectors, no pretrained weights, and no paper-specific numbers
are included.** Users supply their own detector outputs via the documented
input table (see docs/input_format.md).
"""

__version__ = "0.1.0"

from cmpg.schema import validate_input
from cmpg.classify import classify_states, extract_attributes, cmpg_distribution

__all__ = [
    "validate_input",
    "classify_states",
    "extract_attributes",
    "cmpg_distribution",
]
