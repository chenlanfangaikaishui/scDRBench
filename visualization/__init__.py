"""Visualization helpers for scDRBench."""

from .plot_embedding import plot_embedding, plot_embedding_grid
from .plot_metrics import plot_metric_bar, plot_metric_box
from .rank_plot import plot_rank_heatmap, plot_aggregate_rank
from .run_plot import plot_results

__all__ = [
    "plot_embedding",
    "plot_embedding_grid",
    "plot_metric_bar",
    "plot_metric_box",
    "plot_rank_heatmap",
    "plot_aggregate_rank",
    "plot_results",
]
