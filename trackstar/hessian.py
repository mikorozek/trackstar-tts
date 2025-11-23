"""
Hessian approximation for gradient-based influence methods.

Implements the autocorrelation matrix R and task-specific mixing
as described in TrackStar (Chang et al., 2024).
"""

import torch
from torch import Tensor


def compute_autocorrelation(projected_grads: Tensor) -> Tensor:
    """Compute autocorrelation matrix R = Φ^T Φ (Gauss-Newton Hessian approximation).

    Args:
        projected_grads: Projected gradient vectors [n_samples, proj_dim]

    Returns:
        Autocorrelation matrix R [proj_dim, proj_dim]
    """
    # R = Φ^T Φ where Φ is the matrix of projected gradients
    # Input: [n_samples × proj_dim]
    # Output: [proj_dim × proj_dim]
    return projected_grads.T @ projected_grads


def apply_hessian_correction(
    projected_grads: Tensor, R: Tensor, epsilon: float = 1e-5
) -> Tensor:
    """Apply R^(-1/2) correction to projected gradients.

    Computes R^(-1/2) via SVD decomposition and applies it to gradients.
    This downweights high-magnitude gradient components.

    Args:
        projected_grads: Projected gradients [n_samples, proj_dim] or [proj_dim]
        R: Autocorrelation/Hessian matrix [proj_dim, proj_dim]
        epsilon: Small constant for numerical stability (default: 1e-5)

    Returns:
        Corrected gradients with same shape as input
    """
    is_single = projected_grads.dim() == 1
    if is_single:
        projected_grads = projected_grads.unsqueeze(0)

    U, S, _ = torch.linalg.svd(R)

    S_inv_sqrt = torch.diag(1.0 / torch.sqrt(S + epsilon))

    R_inv_sqrt = U @ S_inv_sqrt @ U.T

    corrected = projected_grads @ R_inv_sqrt

    if is_single:
        corrected = corrected.squeeze(0)

    return corrected
