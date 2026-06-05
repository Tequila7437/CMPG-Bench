"""
Stage 4b: Prior-Guided Spatial Attention (PGSA) — PyTorch nn.Module.

PGSA reweights two BEV feature streams (camera and LiDAR) using the MRM
prior, then returns the reweighted streams to the host detector's native
fusion head.  The **host detector is the user's**; we provide only this layer.

Paper equations:
  eq. 8  s_m(x,y) = w_m^T F_m(x,y) + λ · log S_m(x,y)
  eq. 9  α_m(x,y) = exp(s_m) / (exp(s_C) + exp(s_L))   [2-way softmax]
          F̃_m(x,y) = α_m(x,y) · F_m(x,y)

Design notes
------------
- ``w_C``, ``w_L`` are implemented as 1×1 convolutions (per-channel projection
  that produces one scalar score per BEV cell).
- ``λ`` is a single learnable scalar initialised to 1.0.
- Compute cost is O(N_cells): only a per-cell 2-way softmax; no cross-cell
  attention.
- When ``S_C == S_L``, the ``λ·log S`` terms are identical and cancel in the
  softmax → the gate reduces to a purely feature-driven gate.

Integration guide
-----------------
Insert PGSA just before your detector's fusion operator::

    pgsa = PGSA(channels=C)           # C = number of BEV feature channels
    ...
    F_tilde_C, F_tilde_L = pgsa(F_C, F_L, S_C, S_L)
    fused = host_fusion(F_tilde_C, F_tilde_L)   # ← unchanged host fusion

For camera-branch architectures whose features are NOT already in BEV
(e.g. TransFusion-L's image branch), lift them to the shared BEV grid first
(e.g. via BEV pooling or a view-transformer), then apply PGSA.

Requires
--------
torch  (optional extra: ``pip install cmpg-bench[pgsa]``)
"""

from __future__ import annotations

from typing import Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    raise ImportError(
        "PyTorch is required for pgsa.py. "
        "Install with: pip install cmpg-bench[pgsa]  or  pip install torch"
    )


class PGSA(nn.Module):
    """Prior-Guided Spatial Attention layer (paper eq. 8–9).

    Parameters
    ----------
    channels : int
        Number of BEV feature channels (same for both modalities).
    eps : float
        Small constant added before ``log`` to avoid log(0).
    lambda_init : float
        Initial value for the learnable log-prior weight λ. Default 1.0.
    """

    def __init__(
        self,
        channels: int,
        eps: float = 1e-6,
        lambda_init: float = 1.0,
    ):
        super().__init__()
        # 1×1 convolutions: F_m (B, C, H, W) → s_m (B, 1, H, W)
        self.proj_cam = nn.Conv2d(channels, 1, kernel_size=1, bias=True)
        self.proj_lid = nn.Conv2d(channels, 1, kernel_size=1, bias=True)
        # Learnable scalar prior weight (eq. 8)
        self.log_lambda = nn.Parameter(torch.tensor(float(lambda_init)).log())
        self.eps = eps

    @property
    def lambda_(self) -> torch.Tensor:
        """λ (always positive via exp of the stored log-λ parameter)."""
        return self.log_lambda.exp()

    def forward(
        self,
        F_C: torch.Tensor,
        F_L: torch.Tensor,
        S_C: torch.Tensor,
        S_L: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply PGSA to two BEV feature maps guided by MRM prior.

        Parameters
        ----------
        F_C : torch.Tensor, shape (B, C, H, W)
            Camera BEV feature map.
        F_L : torch.Tensor, shape (B, C, H, W)
            LiDAR BEV feature map.
        S_C : torch.Tensor, shape (B, 1, H, W) or (1, 1, H, W)
            MRM camera reliability field.  Values in (0, 1].
        S_L : torch.Tensor, shape (B, 1, H, W) or (1, 1, H, W)
            MRM LiDAR reliability field.  Values in (0, 1].

        Returns
        -------
        F_tilde_C, F_tilde_L : torch.Tensor, each shape (B, C, H, W)
            Reweighted feature maps; pass directly to the host's fusion op.
        """
        # Eq. 8: score = feature projection + λ · log(prior)
        s_C = self.proj_cam(F_C) + self.lambda_ * torch.log(S_C.clamp(min=self.eps))
        s_L = self.proj_lid(F_L) + self.lambda_ * torch.log(S_L.clamp(min=self.eps))

        # Eq. 9: 2-way softmax over the {cam, lidar} dimension
        # stack → (B, 2, H, W); softmax over dim=1
        scores = torch.stack([s_C, s_L], dim=1).squeeze(2)   # (B, 2, H, W)
        alpha = F.softmax(scores, dim=1)                      # (B, 2, H, W)
        alpha_C = alpha[:, 0:1, :, :]                         # (B, 1, H, W)
        alpha_L = alpha[:, 1:2, :, :]                         # (B, 1, H, W)

        F_tilde_C = alpha_C * F_C
        F_tilde_L = alpha_L * F_L
        return F_tilde_C, F_tilde_L
