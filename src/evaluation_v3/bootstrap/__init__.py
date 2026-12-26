"""Vectorized moving-block bootstrap utilities for Evaluation Pipeline V3."""

from .mbb import (
    bootstrap_empirical_pvalues,
    draw_moving_block_indices,
    vectorized_bartlett_hac_wald,
)

__all__ = [
    "bootstrap_empirical_pvalues",
    "draw_moving_block_indices",
    "vectorized_bartlett_hac_wald",
]

