"""Evaluation metrics for scDRBench embeddings."""

from .ari import compute_ari, evaluate_ari_for_obsm
from .distance_correlation import compute_distance_correlation
from .emd import compute_emd
from .pairwise_distance_spearman import compute_pairwise_distance_spearman
from .silhouette import compute_silhouette
from .trustworthiness_continuity import compute_trustworthiness_continuity
from .evaluate import evaluate_adata, evaluate_h5ad_dir

__all__ = [
    "compute_ari",
    "evaluate_ari_for_obsm",
    "compute_distance_correlation",
    "compute_pairwise_distance_spearman",
    "compute_emd",
    "compute_silhouette",
    "compute_trustworthiness_continuity",
    "evaluate_adata",
    "evaluate_h5ad_dir",
]
