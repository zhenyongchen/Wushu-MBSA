"""Pang et al. Eqs. 6–8; caller is responsible for leakage-free RMSE inputs."""
import numpy as np


def adaptive_weights(rmse, k=30):
    errors = np.asarray(rmse, dtype=float)
    if errors.ndim != 1 or not len(errors) or not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("Expected finite, nonnegative RMSE vector")
    logits = k * (np.max(errors) - errors)
    logits -= np.max(logits)
    exponentials = np.exp(logits)
    return exponentials / exponentials.sum()


def integrate(predictions, rmse, k=30):
    p = np.asarray(predictions, dtype=float)
    weights = adaptive_weights(rmse, k)
    if p.shape[-1] != len(weights):
        raise ValueError("Last prediction axis must match models")
    return p @ weights, weights
