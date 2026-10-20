"""Create publication-style candidate figures from merged scDRBench metrics.
All rendering is performed with Python/matplotlib.  SVG is the primary output
and keeps text editable; PDF and PNG are companion exports.
| Figure identifier | Figure |
|---|---|
| `rank_2d` | 2D rank overview |
| `rank_20d` | 20D rank overview |
| `raw_2d` | 2D raw metric panels |
| `raw_20d` | 20D raw metric panels |
| `dimension` | Output-dimension sensitivity |
| `tradeoff` | Structure preservation and biological utility |
| `native` | Method-specific dimension rank overview |
| `bars_2d` | Dataset-specific 2D bar plots |
| `bars_20d` | Dataset-specific 20D bar plots |
| `bars_default` | Dataset-specific bar plots at method-specific dimensions |
| `sim_heatmap_2d` | Simulated-data 2D raw metric heatmaps |
| `sim_heatmap_20d` | Simulated-data 20D raw metric heatmaps |
| `sim_heatmap_default` | Simulated-data raw metric heatmaps at method-specific dimensions |
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import warnings
import re

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parent / ".matplotlib_cache"),
)

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd


# Required publication/export settings.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 7
plt.rcParams["axes.linewidth"] = 0.7
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["legend.frameon"] = False
plt.rcParams["xtick.major.width"] = 0.6
plt.rcParams["ytick.major.width"] = 0.6


METHOD_LABEL = {
    "pca": "PCA",
    "tsne": "t-SNE",
    "umap": "UMAP",
    "phate": "PHATE",
    "pacmap": "PaCMAP",
    "localpacmap": "LocalMAP",
    "scvi": "scVI",
    "ldvae": "LDVAE",
    "cellvgae": "CellVGAE",
    "scgnn": "scGNN",
}

METHOD_COLOR = {
    "pca": "#676C73",
    "tsne": "#496D9B",
    "umap": "#3A8F85",
    "phate": "#826D9E",
    "pacmap": "#C9854B",
    "localpacmap": "#B39A45",
    "scvi": "#B86478",
    "ldvae": "#D190A2",
    "cellvgae": "#6F5A91",
    "scgnn": "#557A5B",
}

# Compute-only visual encoding.  Keep the original METHOD_COLOR unchanged so
# existing benchmark figures retain their established palette.  Computational
# resource panels use a higher-contrast palette plus distinct marker shapes so
# methods remain distinguishable even when their values are close.
COMPUTE_METHOD_COLOR = {
    "pca": "#1F77B4",
    "tsne": "#FF7F0E",
    "umap": "#2CA02C",
    "phate": "#D62728",
    "pacmap": "#9467BD",
    "localpacmap": "#8C564B",
    "scvi": "#E377C2",
    "ldvae": "#17BECF",
    "cellvgae": "#7F7F00",
    "scgnn": "#111111",
}

COMPUTE_METHOD_MARKER = {
    "pca": "o",
    "tsne": "s",
    "umap": "^",
    "phate": "D",
    "pacmap": "P",
    "localpacmap": "X",
    "scvi": "v",
    "ldvae": "<",
    "cellvgae": ">",
    "scgnn": "*",
}

DATASET_LABEL = {
    "BacherTCell_seurat": "Bacher T cell",
    "BaronPancreas_seurat": "Baron pancreas",
    "ZeiselBrain_seurat": "Zeisel brain",
    "BunisHSPC_seurat": "Bunis HSPC",
    "ZilionisLung_seurat": "Zilionis lung",
}

METRIC_ORDER = [
    "pairwise_distance_spearman",
    "EMD",
    "trustworthiness",
    "continuity",
    "ARI",
    "silhouette",
]

GLOBAL_STRUCTURE_METRICS = [
    "pairwise_distance_spearman",
    "EMD",
]

LOCAL_STRUCTURE_METRICS = [
    "trustworthiness",
    "continuity",
]

BIOLOGY_METRICS = [
    "ARI",
    "silhouette",
]

METRIC_LABEL = {
    "pairwise_distance_spearman": "Distance\nSpearman",
    "EMD": "EMD",
    "trustworthiness": "Trustworthiness",
    "continuity": "Continuity",
    "ARI": "ARI",
    "silhouette": "Silhouette",
}

HIGHER_IS_BETTER = {metric: metric != "EMD" for metric in METRIC_ORDER}
METHODS_2D = [
    "pca", "tsne", "umap", "phate", "pacmap", "localpacmap",
    "scvi", "ldvae", "cellvgae",
]
METHODS_REPRESENTATION = ["pca", "umap", "scvi", "ldvae", "cellvgae"]
METHODS_DEFAULT = [
    "pca", "tsne", "umap", "phate", "pacmap", "localpacmap",
    "scvi", "ldvae", "cellvgae", "scgnn",
]
DIM_ORDER = ["20D", "32D", "50D"]


def add_panel_label(ax: mpl.axes.Axes, label: str) -> None:
    ax.text(
        -0.12, 1.04, f"({str(label).strip().strip('()').upper()})", transform=ax.transAxes,
        fontsize=8, fontweight="bold", ha="left", va="bottom",
        gid="scdrbench-panel-label",
    )


def _clean_figure_title(value: str) -> str:
    """Use spaces, rather than vertical bars, in displayed titles only."""
    return re.sub(r"[ \t]*\|[ \t]*", "  ", value)


def _place_title_below_figure(fig: mpl.figure.Figure, *, centered: bool = False) -> None:
    """Place the existing overall title below axes, labels and legends.

    The plotting area and data are unchanged. Export with bbox_inches='tight'
    includes the bottom title even when it lies outside the original canvas.
    Measure without the title so repeated calls do not move it progressively.
    """
    for ax in fig.axes:
        for location in ('left', 'center', 'right'):
            title = ax.get_title(loc=location)
            if '|' in title:
                ax.set_title(_clean_figure_title(title), loc=location)
    title = getattr(fig, '_suptitle', None)
    if title is None or not title.get_text().strip():
        return
    content = _clean_figure_title(title.get_text())
    title.set_visible(False)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.get_tightbbox(renderer)  # Inches; includes external legends.
    if bounds is None:
        title.set_visible(True)
        return
    max_width = bounds.width * fig.dpi
    lines = []
    for paragraph in content.splitlines():
        current = ''
        for word in paragraph.split():
            candidate = f'{current} {word}'.strip()
            width, _, _ = renderer.get_text_width_height_descent(
                candidate, title.get_fontproperties(), ismath=False,
            )
            if current and width > max_width:
                lines.append(current)
                current = word
            else:
                current = candidate
        lines.append(current)
    title.set_text('\n'.join(lines))
    title.set_transform(fig.transFigure)
    title_x = bounds.x0 + bounds.width / 2 if centered else bounds.x0
    title.set_position((title_x / fig.get_figwidth(),
                        (bounds.y0 - 10 / 72) / fig.get_figheight()))
    title.set_horizontalalignment('center' if centered else 'left')
    title.set_multialignment('center' if centered else 'left')
    title.set_verticalalignment('top')
    title.set_in_layout(True)
    title.set_visible(True)


_COMPOSITE_CAPTURE = None  # Only active during the explicit composite workflow.


def save_figure(fig: mpl.figure.Figure, output_stem: Path, dpi: int = 400) -> None:
    # Apply the requested caption/panel style to the seven overview figures.
    centered_panel_stems = {
        'candidate_1_2D_rank_overview',
        'candidate_1_20D_rank_overview',
        'candidate_3_dimension_sensitivity',
        'candidate_4_structure_biology_tradeoff',
        'candidate_4_structure_biology_tradeoff_2D',
        'candidate_4_structure_biology_tradeoff_20D',
        'candidate_5_native_default_rank_overview',
    }
    raw_stems = {'candidate_2_2D_raw_metric_panels',
                 'candidate_2_20D_raw_metric_panels'}
    figure_name = output_stem.name
    if figure_name in centered_panel_stems | raw_stems:
        title = getattr(fig, '_suptitle', None)
        if title is not None:
            title.set_text(re.sub(r'\bCandidate\b', 'FIGURE', title.get_text()))
    # Normalize panel identifiers for every figure family, not only overviews.
    for ax in fig.axes:
        for label in ax.texts:
            if label.get_gid() == 'scdrbench-panel-label':
                label.set_text(f"({label.get_text().strip().strip('()').upper()})")
    if figure_name in centered_panel_stems:
        for ax in fig.axes:
            # Move the existing panel heading to the centre title slot while
            # retaining its font, colour and existing title padding.
            heading = next((item for item in (ax.title, ax._left_title, ax._right_title)
                            if item.get_text().strip()), None)
            if heading is None:
                continue
            content = _clean_figure_title(heading.get_text())
            font = heading.get_fontproperties().copy()
            color = heading.get_color()
            ax._left_title.set_text('')
            ax._right_title.set_text('')
            ax.title.set_text(content)
            ax.title.set_fontproperties(font)
            ax.title.set_color(color)
            ax.title.set_horizontalalignment('center')
    # A colourbar is not a separate scientific panel. Single-panel figures
    # should not carry an (A)/(B) identifier.
    panels = [ax for ax in fig.axes
              if ax.has_data() and ax.get_label() != '<colorbar>'
              and getattr(ax, '_colorbar', None) is None]
    if len(panels) == 1:
        for ax in fig.axes:
            for label in list(ax.texts):
                if label.get_gid() == 'scdrbench-panel-label':
                    label.remove()
    if _COMPOSITE_CAPTURE is not None:
        _COMPOSITE_CAPTURE(fig, output_stem)
        plt.close(fig)
        return
    # Overall captions stay left-aligned below every figure.
    _place_title_below_figure(fig, centered=False)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def load_metrics(input_root: Path) -> pd.DataFrame:
    files = sorted(input_root.rglob("*_metrics.csv"))
    if not files:
        raise FileNotFoundError(f"No *_metrics.csv files found below {input_root}")

    frames: list[pd.DataFrame] = []
    for path in files:
        frame = pd.read_csv(path)
        required = {"dataset", "method", "dimension", "metric", "value"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        frame = frame.copy()
        frame["source_table"] = str(path.relative_to(input_root))
        source_norm = frame["source_table"].str.replace("\\", "/", regex=False)
        frame["source_group"] = source_norm.str.split("/").str[0]
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True, sort=False)
    data = data.loc[data["metric"].isin(METRIC_ORDER)].copy()
    data["value"] = pd.to_numeric(data["value"], errors="coerce")
    data = data.dropna(subset=["value"])

    key = ["source_group", "dataset", "method", "dimension", "metric"]
    duplicates = data.duplicated(key, keep=False)
    if duplicates.any():
        warnings.warn(
            f"Dropping {int(duplicates.sum())} duplicated rows based on {key}",
            RuntimeWarning,
        )
        data = data.drop_duplicates(key, keep="first")

    data["dataset_label"] = data["dataset"].map(DATASET_LABEL).fillna(data["dataset"])
    data["method_label"] = data["method"].map(METHOD_LABEL).fillna(data["method"])
    data["metric_label"] = data["metric"].map(METRIC_LABEL).fillna(data["metric"])
    return add_within_dataset_ranks(data)


def add_within_dataset_ranks(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    result["rank"] = np.nan
    result["rank_score"] = np.nan
    group_cols = ["source_group", "dataset", "metric"]

    for (_, _, metric), index in result.groupby(group_cols).groups.items():
        ascending = not HIGHER_IS_BETTER[metric]
        values = result.loc[index, "value"]
        ranks = values.rank(method="average", ascending=ascending)
        n_methods = int(values.notna().sum())
        scores = (
            pd.Series(1.0, index=ranks.index)
            if n_methods <= 1
            else 1.0 - (ranks - 1.0) / (n_methods - 1.0)
        )
        result.loc[index, "rank"] = ranks
        result.loc[index, "rank_score"] = scores

    return result


def hierarchical_rank_scores(data: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Aggregate within-dataset rank scores through prespecified domains."""
    metric_scores = (
        data.pivot(index=group_cols, columns="metric", values="rank_score")
        .reindex(columns=METRIC_ORDER)
    )

    # The hierarchical aggregation gives equal weight to structure preservation
    # and biological utility, rather than equal weight to all six individual metrics.
    metric_scores["global_structure_score"] = metric_scores[
        GLOBAL_STRUCTURE_METRICS
    ].mean(axis=1, skipna=False)
    metric_scores["local_structure_score"] = metric_scores[
        LOCAL_STRUCTURE_METRICS
    ].mean(axis=1, skipna=False)

    # Structure score gives equal weight to global and local structure preservation.
    metric_scores["structure_score"] = metric_scores[
        ["global_structure_score", "local_structure_score"]
    ].mean(axis=1, skipna=False)
    metric_scores["biology_score"] = metric_scores[BIOLOGY_METRICS].mean(
        axis=1, skipna=False
    )
    metric_scores["overall_score"] = metric_scores[
        ["structure_score", "biology_score"]
    ].mean(axis=1, skipna=False)

    score_columns = [
        "global_structure_score",
        "local_structure_score",
        "structure_score",
        "biology_score",
        "overall_score",
    ]
    return metric_scores.loc[:, score_columns].reset_index()


def plot_rank_overview(
    data: pd.DataFrame,
    output_dir: Path,
    source_group: str,
    methods: list[str],
    title: str,
    output_stem: str,
) -> None:
    """Plot a rank-score heatmap and hierarchical cross-dataset profile."""
    d = data.loc[
        (data["source_group"] == source_group) & data["method"].isin(methods)
    ].copy()
    heat = d.pivot_table(
        index="method", columns="metric", values="rank_score", aggfunc="median"
    ).reindex(index=methods, columns=METRIC_ORDER)

    overall = hierarchical_rank_scores(d, ["dataset", "method"])
    overall = (
        overall.assign(method=lambda x: pd.Categorical(x["method"], methods, ordered=True))
        .sort_values("method")
    )

    # Use one shared layout for the 2D and 20D rank overviews.  The additional
    # height separates the suptitle, panel title and domain headers without
    # changing any plotted values.
    fig = plt.figure(figsize=(7.2, 4.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.75, 1], wspace=0.38)
    ax = fig.add_subplot(gs[0, 0])
    ax_profile = fig.add_subplot(gs[0, 1])

    cmap = LinearSegmentedColormap.from_list(
        "rank_blues", ["#F4F7FA", "#B8CAE0", "#345B87"]
    )
    image = ax.imshow(heat.values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(METRIC_ORDER)))
    ax.set_xticklabels([METRIC_LABEL[m] for m in METRIC_ORDER], rotation=35, ha="right")
    ax.set_yticks(np.arange(len(methods)))
    ax.set_yticklabels([METHOD_LABEL[m] for m in methods])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    # Separate the six metrics into three conceptual domains:
    # global structure, local structure, and biological utility.
    ax.axvline(1.5, color="white", lw=2.0)
    ax.axvline(3.5, color="white", lw=2.0)
    ax.text(1 / 6, 1.02, "Global structure", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=6.3, fontweight="bold")
    ax.text(1 / 2, 1.02, "Local structure", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=6.3, fontweight="bold")
    ax.text(5 / 6, 1.02, "Biological utility", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=6.3, fontweight="bold")
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            value = heat.iloc[i, j]
            if np.isfinite(value):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                        fontsize=5.7, color="white" if value > 0.62 else "#26323A")
    cbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.025)
    cbar.set_label("Median within-dataset rank score", fontsize=6.5)
    cbar.ax.tick_params(labelsize=6, length=2)
    ax.set_title("Performance landscape", loc="left", fontsize=8,
                 fontweight="bold", pad=20)
    add_panel_label(ax, "a")

    y_positions = np.arange(len(methods))[::-1]
    for y, method in zip(y_positions, methods):
        values = overall.loc[
            overall["method"].astype(str) == method, "overall_score"
        ].dropna().to_numpy()
        if not len(values):
            continue
        ax_profile.plot([values.min(), values.max()], [y, y], color="#CDD2D6", lw=1.2, zorder=1)
        jitter = np.linspace(-0.09, 0.09, len(values)) if len(values) > 1 else [0]
        ax_profile.scatter(values, y + jitter, s=13, facecolor="white",
                           edgecolor=METHOD_COLOR[method], linewidth=0.8, zorder=2)
        ax_profile.scatter(np.median(values), y, s=28, color=METHOD_COLOR[method],
                           edgecolor="white", linewidth=0.5, zorder=3)
    ax_profile.set_yticks(y_positions)
    ax_profile.set_yticklabels([METHOD_LABEL[m] for m in methods])
    ax_profile.set_xlim(-0.03, 1.03)
    ax_profile.set_xticks([0, 0.5, 1.0])
    ax_profile.set_xlabel("Overall performance rank score")
    ax_profile.set_title("Cross-dataset variation", loc="left", fontsize=8,
                         fontweight="bold", pad=20)
    ax_profile.spines["left"].set_visible(False)
    ax_profile.tick_params(axis="y", length=0)
    add_panel_label(ax_profile, "b")

    fig.suptitle(
        title,
        x=0.01, y=0.985, ha="left", fontsize=9, fontweight="bold",
    )
    fig.subplots_adjust(top=0.82, bottom=0.17, left=0.10, right=0.98)
    save_figure(fig, output_dir / output_stem)


def style_1_rank_heatmap(data: pd.DataFrame, output_dir: Path) -> None:
    """Create matched 2D and 20D rank overviews."""
    plot_rank_overview(
        data,
        output_dir,
        "2D",
        METHODS_2D,
        "Candidate 1 | 2D visualization benchmark",
        "candidate_1_2D_rank_overview",
    )
    plot_rank_overview(
        data,
        output_dir,
        "20D",
        METHODS_REPRESENTATION,
        "Candidate 1 | Primary 20D representation benchmark",
        "candidate_1_20D_rank_overview",
    )


def plot_raw_metric_panels(
    data: pd.DataFrame,
    output_dir: Path,
    source_group: str,
    methods: list[str],
    title: str,
    output_stem: str,
) -> None:
    """Plot raw metric values for one benchmark condition."""
    d = data.loc[
        (data["source_group"] == source_group) & data["method"].isin(methods)
    ].copy()

    # The 2D benchmark contains more methods, so it receives modestly more
    # width while retaining the same 2 x 3 template as the 20D benchmark.
    figure_width = 8.4 if len(methods) > 6 else 7.8
    fig, axes = plt.subplots(2, 3, figsize=(figure_width, 5.2))
    rng = np.random.default_rng(2025)

    for panel, (ax, metric) in enumerate(zip(axes.flat, METRIC_ORDER)):
        subset = d.loc[d["metric"] == metric]
        for x, method in enumerate(methods):
            values = subset.loc[subset["method"] == method, "value"].to_numpy()
            jitter = rng.uniform(-0.10, 0.10, len(values))
            ax.scatter(
                np.full(len(values), x) + jitter, values,
                s=16, facecolor="white", edgecolor=METHOD_COLOR[method],
                linewidth=0.7, alpha=0.95, zorder=2,
            )
            if len(values):
                med = float(np.median(values))
                ax.plot([x - 0.17, x + 0.17], [med, med],
                        color=METHOD_COLOR[method], lw=2.0, zorder=3)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(
            [METHOD_LABEL[m] for m in methods],
            rotation=40,
            ha="right",
            rotation_mode="anchor",
            fontsize=5.8,
        )
        # Encode performance direction compactly in the metric title instead of
        # repeating "higher/lower is better" inside every panel.
        direction = "↓" if metric == "EMD" else "↑"
        ax.set_title(
            f"{METRIC_LABEL[metric].replace(chr(10), ' ')} {direction}",
            loc="left", fontsize=7.5, fontweight="bold"
        )
        ax.margins(x=0.08, y=0.14)
        ax.tick_params(axis="x", length=0)
        add_panel_label(ax, chr(ord("a") + panel))

    fig.suptitle(
        title,
        x=0.01, y=0.985, ha="left", fontsize=9, fontweight="bold",
    )
    fig.subplots_adjust(
        top=0.90, bottom=0.14, left=0.075, right=0.985,
        hspace=0.72, wspace=0.30,
    )
    save_figure(fig, output_dir / output_stem)


def style_2_raw_metric_small_multiples(data: pd.DataFrame, output_dir: Path) -> None:
    """Create matched raw-metric panels for the 2D and 20D benchmarks."""
    plot_raw_metric_panels(
        data,
        output_dir,
        "2D",
        METHODS_2D,
        "Candidate 2 | Raw metrics in the 2D benchmark",
        "candidate_2_2D_raw_metric_panels",
    )
    plot_raw_metric_panels(
        data,
        output_dir,
        "20D",
        METHODS_REPRESENTATION,
        "Candidate 2 | Raw metrics in the primary 20D benchmark",
        "candidate_2_20D_raw_metric_panels",
    )


def style_3_dimension_sensitivity(data: pd.DataFrame, output_dir: Path) -> None:
    """Dimension sensitivity: score trajectories and rank-correlation heatmap."""
    d = data.loc[
        data["source_group"].isin(DIM_ORDER)
        & data["method"].isin(METHODS_REPRESENTATION)
    ].copy()
    dataset_score = hierarchical_rank_scores(
        d, ["source_group", "dataset", "method"]
    )
    summary = dataset_score.groupby(["source_group", "method"])["overall_score"].agg(
        median="median", q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75)
    ).reset_index()

    correlations = pd.DataFrame(index=METRIC_ORDER, columns=["32D vs 20D", "50D vs 20D"], dtype=float)
    for metric in METRIC_ORDER:
        metric_rows = []
        for dataset in sorted(d["dataset"].unique()):
            block = d.loc[(d["metric"] == metric) & (d["dataset"] == dataset)]
            pivot = block.pivot(index="method", columns="source_group", values="rank")
            pivot = pivot.reindex(METHODS_REPRESENTATION)
            for target in ["32D", "50D"]:
                pair = pivot[["20D", target]].dropna()
                # The columns already contain ranks, so Pearson correlation of
                # these rank vectors is the Spearman rank correlation.  Using
                # NumPy here also avoids an unnecessary SciPy dependency.
                left = pair["20D"].to_numpy(float)
                right = pair[target].to_numpy(float)
                corr = (
                    float(np.corrcoef(left, right)[0, 1])
                    if len(pair) > 1 and np.std(left) > 0 and np.std(right) > 0
                    else np.nan
                )
                metric_rows.append((target, corr))
        for target, label in [("32D", "32D vs 20D"), ("50D", "50D vs 20D")]:
            vals = [v for t, v in metric_rows if t == target and np.isfinite(v)]
            correlations.loc[metric, label] = np.median(vals) if vals else np.nan

    fig = plt.figure(figsize=(7.2, 3.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 0.85], wspace=0.42)
    ax = fig.add_subplot(gs[0, 0])
    ax_h = fig.add_subplot(gs[0, 1])
    x = np.arange(len(DIM_ORDER))

    for method in METHODS_REPRESENTATION:
        s = summary.loc[summary["method"] == method].set_index("source_group").reindex(DIM_ORDER)
        med = s["median"].to_numpy(float)
        lo = s["q25"].to_numpy(float)
        hi = s["q75"].to_numpy(float)
        ax.fill_between(x, lo, hi, color=METHOD_COLOR[method], alpha=0.22, linewidth=0)
        ax.plot(x, med, marker="o", ms=4.2, lw=1.7, color=METHOD_COLOR[method], label=METHOD_LABEL[method])
    ax.set_xticks(x)
    ax.set_xticklabels(DIM_ORDER)
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("Overall within-dataset rank score")
    ax.set_xlabel("Representation dimension")
    ax.set_title("Performance trajectory", loc="left", fontsize=8,
                 fontweight="bold", pad=8)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.20),
              fontsize=6, handlelength=1.5, columnspacing=1.0)
    add_panel_label(ax, "a")

    cmap = LinearSegmentedColormap.from_list("corr", ["#B24C4C", "#F7F7F7", "#385F8F"])
    img = ax_h.imshow(correlations.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    ax_h.set_xticks([0, 1])
    ax_h.set_xticklabels(correlations.columns, rotation=30, ha="right")
    ax_h.set_yticks(range(len(METRIC_ORDER)))
    ax_h.set_yticklabels([METRIC_LABEL[m].replace("\n", " ") for m in METRIC_ORDER])
    ax_h.tick_params(length=0)
    for spine in ax_h.spines.values():
        spine.set_visible(False)
    for i in range(correlations.shape[0]):
        for j in range(correlations.shape[1]):
            value = correlations.iloc[i, j]
            ax_h.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6,
                      color="white" if abs(value) > 0.55 else "#26323A")
    cbar = fig.colorbar(img, ax=ax_h, fraction=0.055, pad=0.04)
    cbar.set_label("Median Spearman rank correlation", fontsize=6.2)
    cbar.ax.tick_params(labelsize=5.7, length=2)
    ax_h.set_title("Ranking consistency vs 20D", loc="left", fontsize=8,
                   fontweight="bold", pad=8)
    ax_h.text(-0.30, 1.04, "(B)", transform=ax_h.transAxes,
              fontsize=8, fontweight="bold", ha="left", va="bottom",
              clip_on=False, gid="scdrbench-panel-label")

    fig.suptitle(
        "Candidate 3 | Dimensionality sensitivity in the representation benchmark",
        x=0.01, y=0.985, ha="left", fontsize=9, fontweight="bold",
    )
    fig.subplots_adjust(top=0.83, bottom=0.24, left=0.09, right=0.96)
    save_figure(fig, output_dir / "candidate_3_dimension_sensitivity")


def _tradeoff_table(data: pd.DataFrame, source_group: str, methods: list[str]) -> pd.DataFrame:
    d = data.loc[
        (data["source_group"] == source_group) & data["method"].isin(methods)
    ].copy()
    return hierarchical_rank_scores(d, ["dataset", "method"])


def style_4_tradeoff_map(data: pd.DataFrame, output_dir: Path) -> None:
    """Export separate, single-panel 2D and 20D trade-off figures."""
    panels = [
        ("2D", METHODS_2D, "2D visualization benchmark"),
        ("20D", METHODS_REPRESENTATION, "Primary 20D representation benchmark"),
    ]
    label_offsets = {
        ("2D", "pca"): (-4, -7),
        ("2D", "ldvae"): (-4, 6),
        ("2D", "umap"): (5, 2),
        ("20D", "pca"): (5, 5),
        ("20D", "ldvae"): (5, -2),
        ("20D", "scvi"): (5, 2),
    }

    for dimension, methods, title_text in panels:
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        table = _tradeoff_table(data, dimension, methods)
        for method in methods:
            points = table.loc[table["method"] == method]
            if points.empty:
                continue
            points = points.dropna(subset=["structure_score", "biology_score"])
            if points.empty:
                continue
            ax.scatter(points["structure_score"], points["biology_score"], s=13,
                       color=METHOD_COLOR[method], alpha=0.23, linewidth=0)
            x_med = float(points["structure_score"].median())
            y_med = float(points["biology_score"].median())
            ax.scatter(x_med, y_med, s=38, color=METHOD_COLOR[method],
                       edgecolor="white", linewidth=0.7, zorder=3)
            x_off, y_off = label_offsets.get(
                (dimension, method),
                (4 if x_med < 0.84 else -4, 2),
            )
            ha = "left" if x_off > 0 else "right"
            ax.annotate(METHOD_LABEL[method], (x_med, y_med), xytext=(x_off, y_off),
                        textcoords="offset points", ha=ha, va="bottom",
                        fontsize=5.7, color=METHOD_COLOR[method], fontweight="bold")
        ax.axvline(0.5, color="#C8CDD1", lw=0.7, ls="--", zorder=0)
        ax.axhline(0.5, color="#C8CDD1", lw=0.7, ls="--", zorder=0)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlabel("Structure-preservation rank score", labelpad=5)
        ax.set_title(title_text, loc="left", fontsize=8,
                     fontweight="bold", pad=8)
        ax.set_ylabel("Biological-utility rank score", labelpad=5)
        fig.suptitle(
            f"FIGURE 4  Structure preservation and biological utility  {dimension}",
            x=0.01, y=0.985, ha="left", fontsize=9, fontweight="bold",
        )
        fig.subplots_adjust(top=0.84, bottom=0.16, left=0.16, right=0.96)
        save_figure(fig, output_dir / f"candidate_4_structure_biology_tradeoff_{dimension}")



def _format_native_dimension(value: object) -> str | None:
    """Format a dimension value without hard-coding method defaults."""
    if pd.isna(value):
        return None
    if isinstance(value, (int, np.integer)):
        return f"{int(value)}D"
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return f"{int(value)}D"
    text = str(value).strip()
    if not text or text.lower() in {"method_default", "default", "native"}:
        return None
    if text.upper().endswith("D"):
        return text
    try:
        number = float(text)
        if number.is_integer():
            return f"{int(number)}D"
    except ValueError:
        pass
    return text


def _native_default_dimension_summary(
    native: pd.DataFrame,
    methods: list[str],
) -> pd.DataFrame:
    """Summarize observed native/default dimensions for each method."""
    if "actual_dimension" in native.columns:
        observed = native["actual_dimension"].where(
            native["actual_dimension"].notna(), native["dimension"]
        )
    else:
        observed = native["dimension"]
    native = native.copy()
    native["_observed_dimension"] = observed.map(_format_native_dimension)

    rows = []
    for method in methods:
        block = native.loc[native["method"] == method]
        dimensions = sorted(
            value for value in block["_observed_dimension"].dropna().unique()
        )
        if not dimensions:
            warnings.warn(
                f"Method {METHOD_LABEL.get(method, method)} has no readable "
                "native/default dimension.",
                RuntimeWarning,
            )
        if len(dimensions) > 1:
            warnings.warn(
                f"Method {METHOD_LABEL.get(method, method)} has multiple dimensions "
                f"in method_default: {dimensions}.",
                RuntimeWarning,
            )
        default_dimension = dimensions[0] if len(dimensions) == 1 else pd.NA
        rows.append({
            "method": method,
            "method_label": METHOD_LABEL.get(method, method),
            "default_dimension": default_dimension,
            "observed_dimensions": " | ".join(dimensions),
            "n_datasets": int(block["dataset"].nunique()),
            "n_metrics": int(block["metric"].nunique()),
            "n_rows": int(len(block)),
        })
    return pd.DataFrame(rows)


def native_default_rank_scores(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Build an independently ranked native/default-setting benchmark."""
    native = data.loc[data["source_group"] == "method_default"].copy()
    observed_methods = set(native["method"])
    methods = [method for method in METHODS_DEFAULT if method in observed_methods]
    missing_methods = [
        method for method in METHODS_DEFAULT if method not in observed_methods
    ]
    unexpected_methods = sorted(observed_methods.difference(METHODS_DEFAULT))
    if missing_methods:
        warnings.warn(
            "Native/default-setting benchmark is missing expected methods: "
            + ", ".join(missing_methods),
            RuntimeWarning,
        )
    if unexpected_methods:
        warnings.warn(
            "Native/default-setting benchmark contains unrecognized method keys: "
            + ", ".join(unexpected_methods),
            RuntimeWarning,
        )

    dimensions = _native_default_dimension_summary(native, methods)
    dimension_map = dict(
        zip(dimensions["method"], dimensions["default_dimension"])
    )
    native["default_dimension"] = native["method"].map(dimension_map)

    missing_combinations: list[tuple[str, str, str]] = []
    for dataset in sorted(native["dataset"].unique()):
        for method in methods:
            present = set(native.loc[
                (native["dataset"] == dataset) & (native["method"] == method),
                "metric",
            ])
            missing = [metric for metric in METRIC_ORDER if metric not in present]
            if missing:
                missing_combinations.extend(
                    (dataset, method, metric) for metric in missing
                )
                warnings.warn(
                    f"Native/default metrics missing for dataset={dataset}, "
                    f"method={method}: {missing}.",
                    RuntimeWarning,
                )

    for dataset in sorted(native["dataset"].unique()):
        for metric in METRIC_ORDER:
            n_methods = native.loc[
                (native["dataset"] == dataset) & (native["metric"] == metric),
                "method",
            ].nunique()
            if n_methods < len(methods):
                warnings.warn(
                    f"Native/default dataset={dataset}, metric={metric} has "
                    f"{n_methods} of {len(methods)} methods.",
                    RuntimeWarning,
                )

    native["rank"] = np.nan
    native["rank_score"] = np.nan
    for (dataset, metric), index in native.groupby(
        ["dataset", "metric"]
    ).groups.items():
        ascending = not HIGHER_IS_BETTER[metric]
        values = native.loc[index, "value"]
        ranks = values.rank(method="average", ascending=ascending)
        n_methods = int(values.notna().sum())
        scores = (
            pd.Series(1.0, index=ranks.index)
            if n_methods <= 1
            else 1.0 - (ranks - 1.0) / (n_methods - 1.0)
        )
        native.loc[index, "rank"] = ranks
        native.loc[index, "rank_score"] = scores

    n_rows = len(native)
    n_datasets = native["dataset"].nunique()
    n_methods = native["method"].nunique()
    n_metrics = native["metric"].nunique()
    expected_rows = n_datasets * len(METHODS_DEFAULT) * len(METRIC_ORDER)
    complete = (
        n_rows == expected_rows
        and n_methods == 10
        and n_metrics == 6
        and not missing_combinations
    )
    if n_rows != expected_rows:
        warnings.warn(
            f"Native/default-setting benchmark has {n_rows} rows; expected {expected_rows}.",
            RuntimeWarning,
        )
    print("Native/default-setting benchmark")
    print(f"Rows: {n_rows}")
    print(f"Datasets: {n_datasets}")
    print(f"Methods: {n_methods}")
    print(f"Metrics: {n_metrics}")
    print("Methods and dimensions:")
    for row in dimensions.itertuples(index=False):
        shown = row.observed_dimensions or "multiple/unknown"
        print(f"  {row.method_label}: {shown}")
    print(f"Expected rows: {n_datasets} × {len(METHODS_DEFAULT)} × {len(METRIC_ORDER)} = {expected_rows}")
    print(f"Observed rows: {n_rows}")
    print(f"Completeness check: {'PASS' if complete else 'WARNING'}")

    return native, dimensions, methods


def style_5_native_default_rank_overview(
    data: pd.DataFrame,
    output_dir: Path,
) -> list[str]:
    """Plot the independent native/default-setting benchmark."""
    native, dimensions, methods = native_default_rank_scores(data)
    if native.empty or not methods:
        warnings.warn(
            "Native/default-setting data are unavailable; Candidate 5 skipped.",
            RuntimeWarning,
        )
        return []

    metric_columns = [
        "dataset", "dataset_label", "method", "method_label",
        "default_dimension", "metric", "value", "rank", "rank_score",
    ]
    native.loc[:, metric_columns].to_csv(
        output_dir / "scdrbench_native_default_metric_rank_scores.csv",
        index=False,
        encoding="utf-8-sig",
    )
    dimensions.loc[:, [
        "method", "method_label", "default_dimension",
        "n_datasets", "n_metrics", "n_rows",
    ]].to_csv(
        output_dir / "scdrbench_native_default_dimensions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    overall = hierarchical_rank_scores(native, ["dataset", "method"])
    labels = native.loc[
        :, ["dataset", "dataset_label", "method", "method_label", "default_dimension"]
    ].drop_duplicates(["dataset", "method"])
    overall = overall.merge(
        labels,
        on=["dataset", "method"],
        how="left",
        validate="one_to_one",
    )
    overall.loc[:, [
        "dataset", "dataset_label", "method", "method_label", "default_dimension",
        "global_structure_score", "local_structure_score", "structure_score",
        "biology_score", "overall_score",
    ]].to_csv(
        output_dir / "scdrbench_native_default_rank_scores.csv",
        index=False,
        encoding="utf-8-sig",
    )

    dimension_map = dict(
        zip(dimensions["method"], dimensions["default_dimension"])
    )
    heat = native.pivot_table(
        index="method", columns="metric", values="rank_score", aggfunc="median"
    ).reindex(index=methods, columns=METRIC_ORDER)

    fig = plt.figure(figsize=(7.2, 4.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.75, 1], wspace=0.38)
    ax = fig.add_subplot(gs[0, 0])
    ax_profile = fig.add_subplot(gs[0, 1])

    cmap = LinearSegmentedColormap.from_list(
        "rank_blues_native", ["#F4F7FA", "#B8CAE0", "#345B87"]
    )
    image = ax.imshow(heat.values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(METRIC_ORDER)))
    ax.set_xticklabels(
        [METRIC_LABEL[metric] for metric in METRIC_ORDER],
        rotation=35,
        ha="right",
    )
    method_dimension_labels = []
    for method in methods:
        dimension = dimension_map.get(method)
        label = METHOD_LABEL.get(method, method)
        method_dimension_labels.append(
            f"{label} ({dimension})" if pd.notna(dimension) else label
        )
    ax.set_yticks(np.arange(len(methods)))
    ax.set_yticklabels(method_dimension_labels)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axvline(1.5, color="white", lw=2.0)
    ax.axvline(3.5, color="white", lw=2.0)
    ax.text(1 / 6, 1.02, "Global structure", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=6.3, fontweight="bold")
    ax.text(1 / 2, 1.02, "Local structure", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=6.3, fontweight="bold")
    ax.text(5 / 6, 1.02, "Biological utility", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=6.3, fontweight="bold")
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            value = heat.iloc[i, j]
            if np.isfinite(value):
                ax.text(
                    j, i, f"{value:.2f}", ha="center", va="center",
                    fontsize=5.7,
                    color="white" if value > 0.62 else "#26323A",
                )
    cbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.025)
    cbar.set_label("Median within-dataset rank score", fontsize=6.5)
    cbar.ax.tick_params(labelsize=6, length=2)
    ax.set_title(
        "Performance landscape",
        loc="left", fontsize=8, fontweight="bold", pad=20,
    )
    add_panel_label(ax, "a")

    y_positions = np.arange(len(methods))[::-1]
    for y, method in zip(y_positions, methods):
        values = overall.loc[
            overall["method"] == method, "overall_score"
        ].dropna().to_numpy()
        if not len(values):
            continue
        ax_profile.plot(
            [values.min(), values.max()], [y, y],
            color="#CDD2D6", lw=1.2, zorder=1,
        )
        jitter = np.linspace(-0.09, 0.09, len(values)) if len(values) > 1 else [0]
        ax_profile.scatter(
            values, y + jitter, s=13, facecolor="white",
            edgecolor=METHOD_COLOR[method], linewidth=0.8, zorder=2,
        )
        ax_profile.scatter(
            np.median(values), y, s=28, color=METHOD_COLOR[method],
            edgecolor="white", linewidth=0.5, zorder=3,
        )
    ax_profile.set_yticks(y_positions)
    ax_profile.set_yticklabels([METHOD_LABEL.get(method, method) for method in methods])
    ax_profile.set_xlim(-0.03, 1.03)
    ax_profile.set_xticks([0, 0.5, 1.0])
    ax_profile.set_xlabel("Overall performance rank score")
    ax_profile.set_title(
        "Cross-dataset variation",
        loc="left", fontsize=8, fontweight="bold", pad=20,
    )
    ax_profile.spines["left"].set_visible(False)
    ax_profile.tick_params(axis="y", length=0)
    add_panel_label(ax_profile, "b")

    fig.suptitle(
        "Candidate 5 | Native/default-setting benchmark",
        x=0.01, y=0.985, ha="left", fontsize=9, fontweight="bold",
    )
    fig.subplots_adjust(
        top=0.82, bottom=0.17, left=0.12, right=0.98,
    )
    save_figure(fig, output_dir / "candidate_5_native_default_rank_overview")
    return methods

def write_source_data(data: pd.DataFrame, output_dir: Path) -> None:
    columns = [
        "source_group", "dataset", "dataset_label", "method", "method_label", "dimension",
        "metric", "metric_label", "value", "rank", "rank_score", "source_table",
    ]
    data.loc[:, columns].to_csv(
        output_dir / "scdrbench_candidate_figures_source_data.csv",
        index=False,
        encoding="utf-8-sig",
    )

    formal = data.loc[data["source_group"].isin(["2D", *DIM_ORDER])].copy()
    hierarchical = hierarchical_rank_scores(
        formal, ["source_group", "dimension", "dataset", "method"]
    )
    labels = formal.loc[
        :, ["source_group", "dimension", "dataset", "method", "dataset_label", "method_label"]
    ].drop_duplicates(["source_group", "dimension", "dataset", "method"])
    hierarchical = hierarchical.merge(
        labels,
        on=["source_group", "dimension", "dataset", "method"],
        how="left",
        validate="one_to_one",
    )
    hierarchical = hierarchical.loc[:, [
        "source_group", "dimension", "dataset", "dataset_label", "method", "method_label",
        "global_structure_score", "local_structure_score", "structure_score",
        "biology_score", "overall_score",
    ]]
    hierarchical.to_csv(
        output_dir / "scdrbench_hierarchical_rank_scores.csv",
        index=False,
        encoding="utf-8-sig",
    )


def report_data_integrity(data: pd.DataFrame) -> None:
    """Print benchmark-condition coverage before plotting."""
    expected = {
        "2D": METHODS_2D,
        "20D": METHODS_REPRESENTATION,
        "32D": METHODS_REPRESENTATION,
        "50D": METHODS_REPRESENTATION,
        "method_default": METHODS_DEFAULT,
    }
    print("Source-group coverage:")
    for source_group in ["2D", "20D", "32D", "50D", "method_default"]:
        block = data.loc[data["source_group"] == source_group]
        methods = sorted(block["method"].unique())
        print(f"  {source_group}: {len(block)} rows; methods: {', '.join(methods) or 'none'}")

    for source_group in ["2D", "20D"]:
        observed = set(data.loc[data["source_group"] == source_group, "method"])
        missing = [method for method in expected[source_group] if method not in observed]
        print(
            f"{source_group} expected methods complete: {not missing}"
            + (f"; missing: {', '.join(missing)}" if missing else "")
        )

    missing_records: list[tuple[str, str, str, str]] = []
    incomplete_sets: list[tuple[str, str, str, list[str]]] = []
    for source_group, methods in expected.items():
        block = data.loc[
            (data["source_group"] == source_group)
            & data["method"].isin(methods)
        ]
        for dataset in sorted(block["dataset"].unique()):
            for method in methods:
                present = set(block.loc[
                    (block["dataset"] == dataset) & (block["method"] == method),
                    "metric",
                ])
                missing_metrics = [metric for metric in METRIC_ORDER if metric not in present]
                if missing_metrics:
                    incomplete_sets.append(
                        (source_group, dataset, method, missing_metrics)
                    )
                    missing_records.extend(
                        (source_group, dataset, method, metric)
                        for metric in missing_metrics
                    )
    print(f"Missing dataset-method-metric combinations: {len(missing_records)}")
    print(f"Dataset-method groups missing one or more of six metrics: {len(incomplete_sets)}")


SIMULATED_SCENARIO_FAMILIES = {
    'cell_number': (r'^cells?_', 'Cell number'),
    'dropout': (r'^dropout_', 'Dropout'),
    'gene_number': (r'^genes?_', 'Gene number'),
    'cell_type_number': (r'^clusters?_', 'Cell-type number'),
    # ``de.prob_`` is retained as a backward-compatible alias for the existing
    # scDRBench simulation files; ``de_prop_``/``deprop_`` are the canonical
    # spellings used by the plotting interface.
    'de_proportion': (r'^(?:de_prop|deprop|de\.prob)_', 'DE proportion'),
}


def classify_simulated_dataset(dataset):
    """Return the scenario-family key inferred from a case-insensitive prefix."""
    text = str(dataset).strip()
    for family, (pattern, _) in SIMULATED_SCENARIO_FAMILIES.items():
        if re.match(pattern, text, flags=re.IGNORECASE):
            return family
    return None


def infer_bar_data_type(dataset_names):
    """Infer real/simulated bar input and reject mixed or unrecognized IDs."""
    names = [str(name) for name in dataset_names]
    simulated = [name for name in names if classify_simulated_dataset(name) is not None]
    real = [name for name in names if name in DATASET_LABEL]
    unknown = [name for name in names if name not in simulated and name not in real]
    if simulated and real:
        raise ValueError(
            'Bar plots cannot mix real and simulated datasets in one run. '
            f'Real: {real}; simulated: {simulated}'
        )
    if unknown:
        recognized = 'real' if real else 'simulated' if simulated else 'neither real nor simulated'
        raise ValueError(
            f'Cannot classify bar datasets {unknown}; the remaining datasets are {recognized}. '
            'Add real IDs to DATASET_LABEL or use a supported simulated prefix.'
        )
    if simulated:
        return 'simulated'
    if real:
        return 'real'
    raise ValueError('Cannot infer bar data type from an empty dataset list.')


def extract_simulation_parameter_value(dataset):
    """Extract the numeric level after a recognized simulation-family prefix."""
    family = classify_simulated_dataset(dataset)
    if family is None:
        return None
    pattern = SIMULATED_SCENARIO_FAMILIES[family][0]
    remainder = re.sub(pattern, '', str(dataset).strip(), count=1, flags=re.IGNORECASE)
    match = re.search(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?', remainder)
    return float(match.group(0)) if match else None


def _natural_dataset_key(dataset):
    parts = re.split(r'([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)', str(dataset).lower())
    return tuple(float(part) if re.fullmatch(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?', part) else part
                 for part in parts)


def order_simulated_datasets(dataset_names):
    """Sort scenario levels numerically, falling back to natural-name order."""
    names = list(dict.fromkeys(str(name) for name in dataset_names))
    values = {name: extract_simulation_parameter_value(name) for name in names}
    if all(value is not None for value in values.values()):
        return sorted(names, key=lambda name: (values[name], _natural_dataset_key(name)))
    return sorted(names, key=_natural_dataset_key)


def pretty_scenario_family_name(family):
    if family not in SIMULATED_SCENARIO_FAMILIES:
        raise ValueError(f'Unknown simulated scenario family: {family}')
    return SIMULATED_SCENARIO_FAMILIES[family][1]


SIMULATION_HEATMAP_FAMILY_ORDER = [
    'cell_number',
    'dropout',
    'gene_number',
    'cell_type_number',
    'de_proportion',
]

SIMULATION_HEATMAP_FAMILY_LABEL = {
    'cell_number': 'Cell number',
    'dropout': 'Dropout',
    'gene_number': 'Gene number',
    'cell_type_number': 'Cell types',
    'de_proportion': 'DE proportion',
}

SIMULATION_HEATMAP_CMAP = {
    'pairwise_distance_spearman': 'Blues',
    'EMD': 'Reds_r',  # Lower raw EMD values are darker; values remain unchanged.
    'trustworthiness': 'Greens',
    'continuity': 'Purples',
    'ARI': 'Oranges',
    'silhouette': 'GnBu',
}


def format_simulation_parameter_label(value):
    """Format a scenario level compactly without changing its numeric value."""
    number = float(value)
    if np.isclose(number, round(number), rtol=0.0, atol=1e-10):
        integer = int(round(number))
        if abs(integer) >= 1000 and integer % 1000 == 0:
            return f'{integer // 1000}k'
        return str(integer)
    return f'{number:.6g}'


def get_simulation_scenario_order(dataset_names):
    """Return fixed-family, numeric-level scenario metadata and column order."""
    records = []
    names = list(dict.fromkeys(str(name) for name in dataset_names))
    for family in SIMULATION_HEATMAP_FAMILY_ORDER:
        family_names = [name for name in names if classify_simulated_dataset(name) == family]
        for dataset in order_simulated_datasets(family_names):
            value = extract_simulation_parameter_value(dataset)
            if value is None:
                print(f'WARNING: No numeric simulation parameter found: {dataset}')
                raise ValueError(
                    f'Cannot extract a numeric parameter level from simulated dataset {dataset!r}.'
                )
            records.append({
                'dataset': dataset,
                'scenario_family': family,
                'scenario_family_label': SIMULATION_HEATMAP_FAMILY_LABEL[family],
                'scenario_value': float(value),
                'scenario_label': format_simulation_parameter_label(value),
                'scenario_order': len(records) + 1,
            })
    return pd.DataFrame.from_records(records)


def infer_simulation_scenarios(dataset_names, figure_id):
    """Validate simulated-only input and return ordered scenario metadata."""
    names = list(dict.fromkeys(str(name) for name in dataset_names))
    if not names:
        raise ValueError(f'{figure_id} has no benchmark datasets to plot.')

    simulated = [name for name in names if classify_simulated_dataset(name) is not None]
    real = [name for name in names if name in DATASET_LABEL]
    unknown = [name for name in names if name not in simulated and name not in real]
    if unknown:
        for dataset in unknown:
            print(f'WARNING: Unrecognized simulated scenario: {dataset}')
        raise ValueError(
            f'{figure_id} contains unrecognized benchmark datasets; no datasets were omitted silently.'
        )
    if real and simulated:
        raise ValueError(
            f'{figure_id} requires simulated benchmark datasets; real and simulated datasets were mixed.'
        )
    if real:
        raise ValueError(
            f'{figure_id} requires simulated benchmark datasets; real datasets were detected.'
        )
    if not simulated:
        raise ValueError(f'{figure_id} requires simulated benchmark datasets.')

    scenario_table = get_simulation_scenario_order(simulated)
    if len(scenario_table) != len(simulated):
        raise ValueError(
            f'{figure_id} did not assign every simulated dataset to exactly one scenario family.'
        )

    print('Detected simulated benchmark datasets')
    print('Simulation scenarios:')
    for family in SIMULATION_HEATMAP_FAMILY_ORDER:
        count = int((scenario_table['scenario_family'] == family).sum())
        print(f'  {SIMULATION_HEATMAP_FAMILY_LABEL[family]}: {count}')
    print(f'Total scenarios: {len(scenario_table)}')
    return scenario_table


def build_simulation_heatmap_matrix(block, metric, methods, ordered_datasets, source_group):
    """Build a raw-value matrix with fixed methods and scenarios; never aggregate."""
    subset = block.loc[block['metric'] == metric, ['dataset', 'method', 'metric', 'value']].copy()
    duplicate_mask = subset.duplicated(['dataset', 'method', 'metric'], keep=False)
    if duplicate_mask.any():
        sample = subset.loc[duplicate_mask, ['dataset', 'method', 'metric']].head(10)
        raise ValueError(
            'Duplicate dataset x method x metric rows prevent an unambiguous heatmap:\n'
            + sample.to_string(index=False)
        )
    matrix = (
        subset.pivot(index='method', columns='dataset', values='value')
        .reindex(index=methods, columns=ordered_datasets)
    )
    missing = np.argwhere(~np.isfinite(matrix.to_numpy(dtype=float)))
    for method_index, dataset_index in missing:
        print(
            'WARNING: Missing heatmap value: '
            f'dimension={source_group}; dataset={ordered_datasets[dataset_index]}; '
            f'method={methods[method_index]}; metric={metric}'
        )
    return matrix


def add_heatmap_panel_label(ax, label):
    """Place the standard uppercase parenthesized label above a heatmap."""
    ax.text(
        -0.105, 1.17, f"({str(label).strip().strip('()').upper()})", transform=ax.transAxes,
        fontsize=8.5, fontweight='bold', ha='left', va='bottom',
        gid='scdrbench-panel-label',
    )


def plot_simulation_metric_heatmaps(
    data, output_dir, figure_id, source_group, methods, output_stem,
):
    """Plot six raw-metric heatmaps for one simulated benchmark task."""
    block = data.loc[
        (data['source_group'] == source_group)
        & data['method'].isin(methods)
        & data['metric'].isin(METRIC_ORDER)
    ].copy()
    if block.empty:
        raise ValueError(f'No rows are available for {figure_id} ({source_group}).')

    scenario_table = infer_simulation_scenarios(block['dataset'].astype(str), figure_id)
    ordered_datasets = scenario_table['dataset'].tolist()
    block = block.loc[block['dataset'].astype(str).isin(ordered_datasets)].copy()

    present_methods = set(block['method'].astype(str))
    for method in methods:
        if method not in present_methods:
            print(
                f'WARNING: Expected method missing from {figure_id}: '
                f'{METHOD_LABEL.get(method, method)}'
            )

    duplicate_mask = block.duplicated(['dataset', 'method', 'metric'], keep=False)
    if duplicate_mask.any():
        sample = block.loc[
            duplicate_mask, ['dataset', 'method', 'metric', 'source_table']
        ].head(10)
        raise ValueError(
            'Duplicate dataset x method x metric rows prevent an unambiguous heatmap:\n'
            + sample.to_string(index=False)
        )

    method_count = len(methods)
    figure_height = 8.6 if method_count <= 5 else 9.4
    fig, axes = plt.subplots(2, 3, figsize=(16.2, figure_height), squeeze=False)
    family_ranges = []
    for family in SIMULATION_HEATMAP_FAMILY_ORDER:
        positions = scenario_table.index[
            scenario_table['scenario_family'] == family
        ].to_numpy(dtype=int)
        if len(positions):
            family_ranges.append((family, int(positions.min()), int(positions.max())))

    for panel_index, metric in enumerate(METRIC_ORDER):
        ax = axes.flat[panel_index]
        matrix = build_simulation_heatmap_matrix(
            block, metric, methods, ordered_datasets, source_group,
        )
        values = matrix.to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        if len(finite):
            vmin = float(finite.min())
            vmax = float(finite.max())
            if np.isclose(vmin, vmax):
                padding = max(abs(vmin) * 0.05, 1e-6)
                vmin -= padding
                vmax += padding
        else:
            vmin, vmax = 0.0, 1.0

        cmap = plt.get_cmap(SIMULATION_HEATMAP_CMAP[metric]).copy()
        cmap.set_bad('#E6E6E6')
        image = ax.imshow(
            np.ma.masked_invalid(values),
            cmap=cmap, vmin=vmin, vmax=vmax,
            aspect='auto', interpolation='none',
        )
        # Display rounded values only; source data retains full precision.
        # Choose black/white text from the actual cell color, including Reds_r.
        for (row_index, column_index), value in np.ndenumerate(values):
            if not np.isfinite(value):
                continue
            rgb = np.asarray(cmap(image.norm(value))[:3])
            linear_rgb = np.where(
                rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4,
            )
            luminance = float(linear_rgb @ np.array([0.2126, 0.7152, 0.0722]))
            label = f'{value:.2f}'
            if label == '-0.00':
                label = '0.00'
            ax.text(
                column_index, row_index, label,
                ha='center', va='center', fontsize=4.5,
                color='white' if luminance < 0.179 else 'black',
            )
        ax.set_xticks(np.arange(len(ordered_datasets)))
        ax.set_xticklabels(
            scenario_table['scenario_label'].tolist(),
            rotation=90, ha='center', va='top', fontsize=5.6,
        )
        ax.set_yticks(np.arange(len(methods)))
        ax.set_yticklabels([METHOD_LABEL[method] for method in methods], fontsize=6.2)
        ax.tick_params(axis='both', which='major', length=0)
        ax.set_xticks(np.arange(-0.5, len(ordered_datasets), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(methods), 1), minor=True)
        ax.grid(which='minor', color='white', linewidth=0.3, alpha=0.80)
        ax.tick_params(which='minor', bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)

        for family, start, end in family_ranges:
            center = (start + end) / 2.0
            ax.text(
                center, 1.055, SIMULATION_HEATMAP_FAMILY_LABEL[family],
                transform=ax.get_xaxis_transform(), ha='center', va='bottom',
                fontsize=5.8, fontweight='bold', clip_on=False,
            )
            ax.plot(
                [start - 0.42, end + 0.42], [1.025, 1.025],
                transform=ax.get_xaxis_transform(), color='#AAB2B8',
                linewidth=0.55, clip_on=False,
            )
            if end < len(ordered_datasets) - 1:
                ax.axvline(end + 0.5, color='white', linewidth=1.8)

        direction = '↑' if HIGHER_IS_BETTER[metric] else '↓'
        title = METRIC_LABEL[metric].replace('\n', ' ')
        ax.set_title(
            f'{title} {direction}', loc='left', fontsize=7.5,
            fontweight='bold', y=1.145, pad=0,
        )
        add_heatmap_panel_label(ax, chr(97 + panel_index))
        colorbar = fig.colorbar(image, ax=ax, fraction=0.030, pad=0.018, aspect=25)
        colorbar.ax.tick_params(labelsize=5.5, width=0.45, length=2)
        colorbar.outline.set_linewidth(0.45)

    task_label = 'Native/default setting' if source_group == 'method_default' else source_group
    fig.suptitle(
        f'Simulated-data benchmark | {task_label}',
        fontsize=10, fontweight='bold', y=0.995,
    )
    fig.subplots_adjust(
        left=0.075, right=0.985, top=0.86, bottom=0.12,
        hspace=0.47, wspace=0.32,
    )
    save_figure(fig, output_dir / output_stem)

    scenario_metadata = scenario_table.set_index('dataset')
    source_data = block.copy()
    for column in [
        'scenario_family', 'scenario_value', 'scenario_label', 'scenario_order',
    ]:
        source_data[column] = source_data['dataset'].map(scenario_metadata[column])
    source_data['method_label'] = source_data['method'].map(METHOD_LABEL).fillna(
        source_data['method']
    )
    source_data['metric_label'] = source_data['metric'].map(
        lambda metric: METRIC_LABEL.get(metric, metric).replace('\n', ' ')
    )
    preferred = [
        'source_group', 'dataset', 'scenario_family', 'scenario_value',
        'scenario_label', 'scenario_order', 'method', 'method_label',
        'dimension', 'metric', 'metric_label', 'value', 'source_table',
        'rank', 'rank_score',
    ]
    columns = [column for column in preferred if column in source_data.columns]
    metric_order = {metric: index for index, metric in enumerate(METRIC_ORDER)}
    method_order = {method: index for index, method in enumerate(methods)}
    source_data['_metric_order'] = source_data['metric'].map(metric_order)
    source_data['_method_order'] = source_data['method'].map(method_order)
    source_data = source_data.sort_values(
        ['_metric_order', '_method_order', 'scenario_order'], kind='stable',
    )
    source_path = output_dir / f'{output_stem}_source_data.csv'
    source_data.loc[:, columns].to_csv(source_path, index=False, encoding='utf-8-sig')

    print(f'Methods: {len(methods)}')
    print(f'Metrics: {len(METRIC_ORDER)}')
    print(f'Scenarios: {len(ordered_datasets)}')
    print(f'Source data: {source_path}')


def _bar_source_columns(block):
    preferred = [
        'source_group', 'dataset', 'dataset_label', 'method', 'method_label',
        'dimension', 'metric', 'metric_label', 'value', 'rank', 'rank_score',
        'source_table',
    ]
    return [column for column in preferred if column in block.columns]


def plot_dataset_bar_group(
    block, output_dir, source_group, methods, metrics, datasets,
    data_type, scenario_family=None, skip_existing=False,
):
    """Draw one real-data or one scenario-family raw-metric bar figure."""
    if not datasets:
        raise ValueError('plot_dataset_bar_group requires at least one dataset.')
    group = block.loc[block.dataset.isin(datasets) & block.metric.isin(metrics)].copy()
    suffix = f'_{scenario_family}' if scenario_family else ''
    stem = f'dataset_bars_{source_group}{suffix}'
    exports = [output_dir / f'{stem}{extension}' for extension in ('.svg', '.pdf', '.png')]
    if skip_existing and all(path.exists() and path.stat().st_size > 0 for path in exports):
        print(f'SKIP {stem}: SVG, PDF and PNG already exist')
        return []

    n_columns = len(datasets)
    figure_width = min(13.5, max(6.6, 2.45 * n_columns + 1.15))
    figure_height = max(4.2, 2.05 * len(metrics) + 1.15)
    fig, axes = plt.subplots(
        len(metrics), n_columns, squeeze=False,
        figsize=(figure_width, figure_height),
    )
    for row, metric in enumerate(metrics):
        metric_values = group.loc[group.metric == metric, 'value'].to_numpy(dtype=float)
        metric_values = metric_values[np.isfinite(metric_values)]
        low = min(0.0, float(metric_values.min())) if len(metric_values) else 0.0
        high = max(0.0, float(metric_values.max())) if len(metric_values) else 1.0
        span = max(high - low, 0.1)
        x_limits = (low - span * 0.15, high + span * 0.18)
        for col, dataset in enumerate(datasets):
            ax = axes[row, col]
            subset = group.loc[(group.dataset == dataset) & (group.metric == metric)].copy()
            subset = subset.loc[np.isfinite(subset.value)].sort_values(
                'value', ascending=not HIGHER_IS_BETTER[metric], kind='stable')
            values_plot = subset['value'].to_numpy(dtype=float)
            methods_plot = subset['method'].astype(str).to_numpy()
            y = np.arange(len(values_plot), dtype=float)
            ax.barh(
                y, values_plot,
                color=[METHOD_COLOR[method] for method in methods_plot],
                height=0.72,
            )
            ax.set_yticks(y)
            ax.set_yticklabels([METHOD_LABEL[method] for method in methods_plot], fontsize=6.2)
            ax.set_ylim(len(methods) - 0.5, -0.5)
            ax.set_xlim(*x_limits)
            ax.axvline(0, color='#999999', lw=0.5)
            ax.set_axisbelow(True)
            ax.grid(axis='x', color='#E4E7EA', linewidth=0.5)
            ax.tick_params(axis='y', length=0)
            for position, value in zip(y, values_plot):
                number = float(value)
                ax.annotate(
                    f'{number:.3f}', (number, float(position)),
                    xytext=(3 if number >= 0 else -3, 0), textcoords='offset points',
                    ha='left' if number >= 0 else 'right', va='center', fontsize=5.7,
                )
            if len(values_plot) == 0:
                ax.text(.5, .5, 'No data', transform=ax.transAxes, ha='center')
            if row == 0:
                ax.set_title(DATASET_LABEL.get(dataset, dataset), fontsize=7.5, pad=9)
            direction = '↑' if HIGHER_IS_BETTER[metric] else '↓'
            ax.set_xlabel(METRIC_LABEL[metric].replace('\n', ' ') + ' ' + direction)
            if col == 0:
                ax.text(-.22, 1.08, f"({chr(65 + row)})", transform=ax.transAxes,
                        fontweight='bold', gid='scdrbench-panel-label')

    task_label = 'Native/default setting' if source_group == 'method_default' else source_group
    if data_type == 'simulated':
        title = f'Supplementary Figure Simulated-data benchmark | {task_label} | {pretty_scenario_family_name(scenario_family)}'
    else:
        title = f'Supplementary Figure Real-data benchmark | {task_label}'
    fig.suptitle(title, fontsize=9, fontweight='bold', y=.992)
    fig.subplots_adjust(left=.09, right=.985, top=.94, bottom=.06, hspace=.58, wspace=.52)
    save_figure(fig, output_dir / stem)

    columns = _bar_source_columns(group)
    group.loc[:, columns].to_csv(
        output_dir / f'{stem}_source_data.csv', index=False, encoding='utf-8-sig')
    return [str(path) for path in exports] + [str(output_dir / f'{stem}_source_data.csv')]


def plot_dataset_bars(
    data, output_dir, source_group, methods, metrics, datasets,
    skip_existing=False,
):
    """Split simulated scenario families while preserving one real-data figure."""
    block = data.loc[(data.source_group == source_group) & data.method.isin(methods)].copy()
    available = list(dict.fromkeys(block.dataset.astype(str)))
    selected = list(dict.fromkeys(str(dataset) for dataset in datasets)) if datasets else available
    unknown = set(selected) - set(available)
    if unknown:
        raise ValueError(f'Datasets unavailable in {source_group}: {sorted(unknown)}')
    if not selected:
        raise ValueError(f'No data for {source_group}')
    block = block.loc[block.dataset.astype(str).isin(selected) & block.metric.isin(metrics)].copy()
    if block.duplicated(['dataset', 'method', 'metric']).any():
        raise ValueError('Multiple values per dataset/method/metric; select one configuration.')

    data_type = infer_bar_data_type(selected)
    print(f'Detected bar data type: {data_type}')
    if data_type == 'real':
        ordered = [dataset for dataset in selected if dataset in available]
        return plot_dataset_bar_group(
            block, output_dir, source_group, methods, metrics, ordered,
            data_type='real', skip_existing=skip_existing,
        )

    families = {family: [] for family in SIMULATED_SCENARIO_FAMILIES}
    for dataset in selected:
        families[classify_simulated_dataset(dataset)].append(dataset)
    print('Scenario families:')
    for family in SIMULATED_SCENARIO_FAMILIES:
        print(f'  {pretty_scenario_family_name(family)}: {len(families[family])} datasets')

    outputs = []
    for family in SIMULATED_SCENARIO_FAMILIES:
        family_datasets = order_simulated_datasets(families[family])
        pretty = pretty_scenario_family_name(family)
        if not family_datasets:
            print(f"SKIP simulated scenario family '{pretty}': no datasets found")
            continue
        bar_key = {
            '2D': 'bars_2d',
            '20D': 'bars_20d',
            'method_default': 'bars_default',
        }[source_group]
        print(f'PLOT {bar_key} | {pretty}')
        outputs.extend(plot_dataset_bar_group(
            block, output_dir, source_group, methods, metrics, family_datasets,
            data_type='simulated', scenario_family=family,
            skip_existing=skip_existing,
        ))
    return outputs


# Extend this registry to add future figures to the same command-line interface.
FIGURE_STEMS = {
    'rank_2d': 'candidate_1_2D_rank_overview',
    'rank_20d': 'candidate_1_20D_rank_overview',
    'raw_2d': 'candidate_2_2D_raw_metric_panels',
    'raw_20d': 'candidate_2_20D_raw_metric_panels',
    'dimension': 'candidate_3_dimension_sensitivity',
    'tradeoff': 'candidate_4_structure_biology_tradeoff',
    'native': 'candidate_5_native_default_rank_overview',
    'bars_2d': 'dataset_bars_2D',
    'bars_20d': 'dataset_bars_20D',
    'bars_default': 'dataset_bars_method_default',
    'sim_heatmap_2d': 'simulated_heatmap_2D_raw_metrics',
    'sim_heatmap_20d': 'simulated_heatmap_20D_raw_metrics',
    'sim_heatmap_default': 'simulated_heatmap_native_default_raw_metrics',
}
LEGACY_FIGURES = list(FIGURE_STEMS)[:7]

COMPUTE_FIGURES = {
    'compute_real': ('real', ['2D', '20D'], 'candidate_6_real_data_computational_efficiency'),
    'compute_real_supp': ('real', ['20D','32D', '50D'], 'supp_real_data_computational_efficiency_20D_32D_50D'),
    'runtime_scaling': ('simulated', ['2D', '20D'], 'candidate_7_runtime_scalability'),
    'memory_scaling': ('simulated', ['2D', '20D'], 'candidate_8_memory_scalability'),
    'runtime_scaling_supp': ('simulated', ['20D','32D', '50D'], 'supp_runtime_scalability_20D_32D_50D'),
    'memory_scaling_supp': ('simulated', ['20D','32D', '50D'], 'supp_memory_scalability_20D_32D_50D'),
}
FIGURE_STEMS.update({key: value[2] for key, value in COMPUTE_FIGURES.items()})


SEED_STABILITY_FIGURES = {
    'seed_distribution': 'seed_stability_raw_metric_distributions',
    'seed_rank_consistency': 'seed_stability_rank_consistency',
}
FIGURE_STEMS.update(SEED_STABILITY_FIGURES)
SEED_DATASETS = ['DE_0.1', 'Dropout_0.8', 'Zeisel']
MODEL_SEEDS = [2021, 2022, 2023, 2024, 2025]
SEED_RUN_KEY = ['dataset_id', 'task', 'method', 'dimension', 'model_seed']
SEED_GROUP_KEY = ['dataset_id', 'task', 'method', 'dimension', 'metric']


def load_seed_table(path, required):
    if not path.is_file():
        raise FileNotFoundError(path)
    print('Seed input:', path.resolve())
    table = pd.read_csv(path)
    missing = set(required) - set(table.columns)
    if missing:
        raise ValueError(f'{path.name}: missing columns {sorted(missing)}')
    for col in ['dimension', 'model_seed']:
        if col in table:
            numbers = pd.to_numeric(table[col], errors='raise')
            if numbers.isna().any() or (numbers % 1 != 0).any():
                raise ValueError(f'Invalid integer column: {col}')
            table[col] = numbers.astype(int)
    return table


def load_seed_manifest(path):
    return load_seed_table(path, SEED_RUN_KEY + ['input_file', 'label_key', 'batch_key', 'data_type', 'parameter_values', 'study'])


def load_seed_metrics(path):
    return load_seed_table(path, SEED_RUN_KEY + ['metric', 'value'])


def load_seed_summary(path):
    return load_seed_table(path, SEED_GROUP_KEY + ['n_seeds', 'n_expected', 'complete', 'mean', 'sd', 'median', 'minimum', 'maximum', 'range'])


def validate_seed_stability_design(manifest, metrics):
    import itertools
    import json
    expected = set()
    for dataset, seed in itertools.product(SEED_DATASETS, MODEL_SEEDS):
        for task, dim, methods in [('visualization', 2, METHODS_2D), ('representation', 20, METHODS_REPRESENTATION), ('native', 128, ['scgnn'])]:
            expected.update((dataset, task, method, dim, seed) for method in methods)
    if manifest.duplicated(SEED_RUN_KEY).any():
        raise ValueError('Duplicate manifest keys')
    observed = set(manifest[SEED_RUN_KEY].itertuples(index=False, name=None))
    if observed != expected:
        raise ValueError(f'Manifest design mismatch: missing={sorted(expected-observed)}, unexpected={sorted(observed-expected)}')
    for _, block in manifest.groupby(SEED_RUN_KEY[:-1], dropna=False):
        for col in ['input_file', 'label_key', 'batch_key', 'data_type', 'parameter_values', 'study']:
            vals = block[col].fillna('').astype(str)
            if col in ['parameter_values', 'study']:
                vals = vals.map(lambda x: json.dumps(json.loads(x), sort_keys=True))
            if vals.nunique(dropna=False) != 1:
                raise ValueError(f'Non-seed setting varies: {col}, {block.iloc[0][SEED_RUN_KEY[:-1]].to_dict()}')
    key = SEED_RUN_KEY + ['metric']
    if metrics.duplicated(key).any():
        raise ValueError('Duplicate seed metric keys; aggregation is not allowed')
    metrics['value'] = pd.to_numeric(metrics['value'], errors='raise')
    expected_metrics = {row + (metric,) for row in expected for metric in METRIC_ORDER}
    actual = set(metrics[key].itertuples(index=False, name=None))
    if actual != expected_metrics or not np.isfinite(metrics.value).all():
        for group in sorted({(r[0], r[1], r[2], r[3], r[5]) for r in expected_metrics}):
            mask = (metrics[SEED_GROUP_KEY] == pd.Series(group, index=SEED_GROUP_KEY)).all(axis=1)
            block = metrics.loc[mask]
            if set(block.model_seed) != set(MODEL_SEEDS) or not np.isfinite(block.value).all():
                print('Missing or incomplete seed metrics:', dict(zip(SEED_GROUP_KEY, group)), 'observed seeds=', block.model_seed.tolist())
        raise ValueError(f'Seed metrics incomplete/invalid: rows={len(metrics)}, missing={len(expected_metrics-actual)}, unexpected={len(actual-expected_metrics)}')
    print(f'Seed stability manifest: Rows={len(manifest)}; datasets={SEED_DATASETS}; tasks=visualization, representation, native; seeds={MODEL_SEEDS}')
    print(f'Seed-level raw metrics: Rows={len(metrics)}; metrics=6; duplicate keys=0; incomplete five-seed combinations=0')


def validate_seed_metrics_against_summary(metrics, summary):
    grouped = metrics.groupby(SEED_GROUP_KEY).value
    calc = grouped.agg(n_seeds='count', mean='mean', sd='std', median='median', minimum='min', maximum='max')
    calc['range'] = calc.maximum - calc.minimum
    if summary.duplicated(SEED_GROUP_KEY).any():
        raise ValueError('Duplicate summary keys')
    supplied = summary.set_index(SEED_GROUP_KEY)
    if set(supplied.index) != set(calc.index):
        raise ValueError('Summary keys differ from raw metric groups')
    supplied = supplied.reindex(calc.index)
    if not supplied.complete.astype(str).str.lower().eq('true').all() or not supplied.n_expected.eq(5).all():
        raise ValueError('Summary is incomplete or n_expected differs from 5')
    for col in calc:
        if not np.allclose(calc[col], supplied[col], rtol=1e-7, atol=1e-10):
            if col == 'sd':
                population = grouped.std(ddof=0).reindex(calc.index)
                print('SD mismatch: summary matches ddof=0:', np.allclose(population, supplied.sd, rtol=1e-7, atol=1e-10))
            raise ValueError(f'Seed summary mismatch: {col}; expected sample SD ddof=1')
    print(f'Seed summary: Rows={len(summary)}; complete=True for all rows')
    print('Seed stability summary validation: PASS (SD ddof=1)')
    return calc.reset_index()


def seed_spread(ax, values, position, color):
    values = np.asarray(values, dtype=float)
    ax.plot([values.min(), values.max()], [position, position], color='#BFC3C7', lw=1, zorder=1)
    ax.scatter(values, position + np.linspace(-0.17, 0.17, len(values)), s=17, color=color, alpha=0.65, zorder=3)
    ax.scatter([np.median(values)], [position], marker='D', s=26, color='#202020', zorder=4)


def seed_exports_exist(output, stem):
    # Dots in dataset IDs are part of the filename, not extension suffixes.
    return all((output / (stem + ext)).is_file() and (output / (stem + ext)).stat().st_size > 0 for ext in ['.svg', '.pdf', '.png'])


def save_seed_figure(fig, output, stem):
    # save_figure uses with_suffix; protect decimal dataset IDs by supplying
    # a temporary suffix so names such as DE_0.1 survive unchanged.
    save_figure(fig, output / (stem + '.export'))


def plot_seed_distributions(metrics, output, skip_existing):
    specs = [(task, dim, methods, ds) for task, dim, methods in [('visualization', 2, METHODS_2D), ('representation', 20, METHODS_REPRESENTATION)] for ds in SEED_DATASETS]
    specs.append(('native', 128, ['scgnn'], None))
    for task, dim, methods, dataset in specs:
        native = task == 'native'
        stem = 'seed_stability_raw_metric_distributions_' + ('native_scGNN' if native else f'{dim}D_{dataset}')
        block = metrics.loc[(metrics.task == task) & (metrics.dimension == dim)].copy()
        if not native:
            block = block.loc[block.dataset_id == dataset].copy()
        block['method_label'] = block.method.map(METHOD_LABEL)
        block['metric_label'] = block.metric.map(METRIC_LABEL).str.replace('\n', ' ', regex=False)
        block.to_csv(output / (stem + '_source_data.csv'), index=False)
        if skip_existing and seed_exports_exist(output, stem):
            print('SKIP', stem)
            continue
        fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.8))
        categories = SEED_DATASETS if native else methods
        for i, metric in enumerate(METRIC_ORDER):
            ax = axes.flat[i]
            metric_block = block.loc[block.metric == metric]
            for j, category in enumerate(categories):
                rows = metric_block.loc[metric_block.dataset_id == category] if native else metric_block.loc[metric_block.method == category]
                seed_spread(ax, rows.sort_values('model_seed').value, j, METHOD_COLOR['scgnn' if native else category])
            ax.set_yticks(range(len(categories)))
            ax.set_yticklabels(categories if native else [METHOD_LABEL[m] for m in categories])
            ax.set_ylim(len(categories)-0.5, -0.5)
            if metric == 'EMD' and (metric_block.value > 0).all() and metric_block.value.max()/metric_block.value.min() > 10:
                ax.set_xscale('log')
                print(stem, 'EMD uses log scale')
            ax.margins(x=0.12)
            ax.grid(axis='x', color='#ECEFF1', lw=0.5)
            ax.set_title(METRIC_LABEL[metric].replace('\n',' ') + (' ↑' if HIGHER_IS_BETTER[metric] else ' ↓'), loc='left', fontsize=8)
            ax.set_xlabel('Raw metric value')
            add_panel_label(ax, chr(97+i))
        title = 'scGNN native 128D' if native else f'{dim}D {task} | {dataset}'
        fig.suptitle('Seed stability | ' + title, fontsize=10)
        fig.subplots_adjust(left=.10, right=.98, top=.90, bottom=.13, hspace=.47, wspace=.48)
        save_seed_figure(fig, output, stem)
        print('PLOT', stem)


def add_seed_specific_ranks(metrics):
    rows = metrics.loc[metrics.task.isin(['visualization', 'representation'])].copy()
    keys = ['dataset_id', 'task', 'dimension', 'model_seed', 'metric']
    rows['rank'] = rows.groupby(keys).value.transform(lambda s: s.rank(method='average', ascending=not HIGHER_IS_BETTER[rows.loc[s.index[0], 'metric']]))
    count = rows.task.map({'visualization': len(METHODS_2D), 'representation': len(METHODS_REPRESENTATION)})
    rows['rank_score'] = 1 - (rows['rank']-1)/(count-1)
    return rows


def seed_hierarchical_rank_scores(rows):
    scores = hierarchical_rank_scores(rows, ['dataset_id','task','dimension','model_seed','method'])
    scores['overall_rank'] = scores.groupby(['dataset_id','task','dimension','model_seed']).overall_score.rank(method='average', ascending=False)
    scores['method_label'] = scores.method.map(METHOD_LABEL)
    return scores


def plot_seed_rank_consistency(metrics, output, skip_existing):
    scores = seed_hierarchical_rank_scores(add_seed_specific_ranks(metrics))
    scores.to_csv(output/'seed_stability_method_rank_by_seed.csv', index=False)
    records = []
    for (task, dataset), block in scores.groupby(['task','dataset_id']):
        ranks = block.pivot(index='method', columns='model_seed', values='overall_rank').reindex(columns=MODEL_SEEDS)
        for first in MODEL_SEEDS:
            for second in MODEL_SEEDS:
                x, y = ranks[first].to_numpy(), ranks[second].to_numpy()
                rho = float(np.corrcoef(x,y)[0,1]) if np.std(x)>0 and np.std(y)>0 else np.nan
                if not np.isfinite(rho):
                    print(f'WARNING: undefined rank correlation: {task}, {dataset}, {first}, {second}')
                records.append(dict(task=task,dataset_id=dataset,seed_1=first,seed_2=second,spearman_rho=rho))
    pairs = pd.DataFrame(records)
    pairs.to_csv(output/'seed_stability_seed_pair_rank_correlations.csv',index=False)
    pooled = pairs.groupby(['task','seed_1','seed_2']).spearman_rho.agg(median_spearman_rho=lambda s: s.median() if s.notna().all() else np.nan, minimum_rho='min', maximum_rho='max', n_datasets='count').reset_index()
    pooled.to_csv(output/'seed_stability_seed_pair_rank_correlations_summary.csv',index=False)
    representative = scores.groupby(['task','method','model_seed']).overall_rank.median().unstack('model_seed').reindex(columns=MODEL_SEEDS)
    summary = representative.agg(['median','min','max'],axis=1).rename(columns={'median':'median_rank','min':'minimum_rank','max':'maximum_rank'})
    summary['rank_range'] = summary.maximum_rank-summary.minimum_rank
    for seed in MODEL_SEEDS:
        summary[f'rank_seed_{seed}'] = representative[seed]
    summary = summary.reset_index()
    summary['method_label'] = summary.method.map(METHOD_LABEL)
    summary.to_csv(output/'seed_stability_method_rank_summary.csv',index=False)
    stem = 'seed_stability_rank_consistency'
    if skip_existing and seed_exports_exist(output,stem):
        print('SKIP',stem)
        return
    fig = plt.figure(figsize=(10.0, 8.2))
    gs = fig.add_gridspec(2, 2, left=.09, right=.91, top=.90,
                         bottom=.08, hspace=.32, wspace=.38)
    axes = np.array([[fig.add_subplot(gs[row, col]) for col in range(2)]
                     for row in range(2)])
    for ax in axes.flat:
        ax.set_box_aspect(1)
    for col,(task,methods,label) in enumerate([('visualization',METHODS_2D,'2D visualization'),('representation',METHODS_REPRESENTATION,'20D representation')]):
        ax=axes[0,col]
        matrix=pooled.loc[pooled.task==task].pivot(index='seed_1',columns='seed_2',values='median_spearman_rho').reindex(index=MODEL_SEEDS,columns=MODEL_SEEDS)
        im=ax.imshow(np.ma.masked_invalid(matrix.to_numpy()),cmap='RdBu',vmin=-1,vmax=1,aspect='auto')
        for (i,j),value in np.ndenumerate(matrix.to_numpy()):
            ax.text(j,i,f'{value:.2f}' if np.isfinite(value) else 'NA',ha='center',va='center',color='white' if abs(value)>.65 else 'black',fontsize=8)
        ax.set_xticks(range(5),labels=MODEL_SEEDS); ax.set_yticks(range(5),labels=MODEL_SEEDS)
        ax.set_title(label+'\nCross-seed rank consistency',fontsize=9)
        # Use Axes-relative bounds directly.  Unlike percentage-based
        # mpl_toolkits inset_axes, this remains exactly heatmap-height across
        # Matplotlib versions and cannot spill into the lower panel.
        cax = ax.inset_axes([1.02, 0.0, 0.03, 1.0], transform=ax.transAxes)
        fig.colorbar(im,cax=cax).set_label('Median Spearman ρ')
        add_panel_label(ax,chr(97+col))
        ax=axes[1,col]
        for j,method in enumerate(methods):
            seed_spread(ax,representative.loc[(task,method)].to_numpy(),j,METHOD_COLOR[method])
        ax.set_yticks(range(len(methods)),labels=[METHOD_LABEL[m] for m in methods])
        ax.set_ylim(len(methods)-.5,-.5); ax.set_xlim(.7,len(methods)+.3)
        ax.set_xticks(range(1,len(methods)+1))
        ax.set_xlabel('Overall rank (lower is better)')
        ax.set_title(label+'\nMethod rank stability',fontsize=9)
        ax.grid(axis='x',color='#ECEFF1',lw=.5)
        add_panel_label(ax,chr(99+col))
    fig.suptitle('Seed stability of benchmark rankings',fontsize=11)
    fig.canvas.draw()
    for name, ax in zip('abcd', axes.flat):
        print(f'Layout {name}: {ax.get_position().bounds}')
    for col in range(2):
        top, bottom = (axes[row, col].get_position().bounds for row in range(2))
        if not np.allclose([top[0], top[2], top[3]],
                           [bottom[0], bottom[2], bottom[3]], atol=1e-10, rtol=0):
            raise RuntimeError('Seed rank panel alignment check failed')
    save_seed_figure(fig,output,stem)
    print('PLOT seed_rank_consistency; methods=9/5; datasets=3; seeds=5; native scGNN excluded')


def run_seed_stability(args, selected):
    base = Path(__file__).resolve().parent
    manifest = load_seed_manifest(args.seed_manifest_file or base/'seed_stability_manifest.csv')
    metrics = load_seed_metrics(args.seed_metrics_file or base/'seed_stability_metrics_long.csv')
    summary = load_seed_summary(args.seed_summary_file or base/'seed_stability_summary.csv')
    validate_seed_stability_design(manifest,metrics)
    validate_seed_metrics_against_summary(metrics,summary)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    if 'seed_distribution' in selected:
        plot_seed_distributions(metrics,args.output_dir,args.skip_existing)
    if 'seed_rank_consistency' in selected:
        plot_seed_rank_consistency(metrics,args.output_dir,args.skip_existing)
    return 0


FIGURE_STEMS['hp_profiles'] = 'hp_profile'
HP_DATASETS = ['DE_0.1', 'DE_0.01', 'Dropout_0.8', 'Cell_types_23', 'Zeisel']
HP_COLORS = dict(zip(HP_DATASETS, ['#4477AA', '#66AABB', '#CC6677', '#AA77AA', '#AA9933']))


def load_sensitivity_plan(path):
    import json
    if path is None:
        path = Path(__file__).resolve().parent / 'sensitivity_plan_resolved.json'
    path = Path(path).expanduser().resolve()
    print('Sensitivity plan:', path)
    with path.open(encoding='utf-8-sig') as handle:
        plan = json.load(handle)
    if [d['id'] for d in plan['datasets']] != HP_DATASETS:
        raise ValueError('Sensitivity plan must contain the five prescribed datasets in order: ' + str(HP_DATASETS))
    combinations = []
    for experiment in plan['experiments']:
        for dim in experiment['dimensions']:
            for parameter in experiment['parameters']:
                levels = sorted(float(x) for x in parameter['levels'])
                ref = float(parameter['reference'])
                if len(set(levels)) != len(levels) or ref not in levels or not np.isfinite(levels + [ref]).all():
                    raise ValueError('Invalid levels/reference: ' + str(parameter))
                combinations.append(dict(method=experiment['method'], dimension=int(dim),
                    parameter_name=parameter['name'], levels=levels, reference_value=ref,
                    reference_parameters={p['name']: p['reference'] for p in experiment['parameters']}))
    keys = [(c['method'], c['dimension'], c['parameter_name']) for c in combinations]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate profile combinations in plan')
    print('Detected hyperparameter profile combinations:', len(combinations))
    for c in combinations:
        print(f"  {c['dimension']}D | {c['method']} | {c['parameter_name']} | levels={c['levels']} | ref={c['reference_value']}")
    return combinations


def load_hyperparameter_sensitivity_data(root):
    """Read the library's long summary or original experiment-level outputs."""
    import json
    root = Path(root).expanduser().resolve()
    if root.is_file():
        paths = [root]
    else:
        paths = [p for p in [root/'sensitivity_metrics_long.csv', root/'summary'/'sensitivity_metrics_long.csv'] if p.is_file()]
    if len(paths) > 1:
        raise ValueError('Ambiguous sensitivity summaries; specify one CSV as --input-root')
    if paths:
        print('Sensitivity metrics:', paths[0])
        frame = pd.read_csv(paths[0])
        frame['source_file'] = str(paths[0])
        status_path = paths[0].parent / 'sensitivity_run_status.csv'
        if status_path.is_file():
            statuses = pd.read_csv(status_path)
            keys = ['dataset_id', 'method', 'dimension', 'config_id']
            if set(keys + ['status']).issubset(statuses) and set(keys).issubset(frame):
                if statuses.duplicated(keys).any():
                    raise ValueError('Duplicate run-status keys: ' + str(status_path))
                audit = frame[keys].drop_duplicates().merge(statuses[keys + ['status']], on=keys, how='left', validate='one_to_one')
                if not audit.status.eq('success').all():
                    raise ValueError('Metrics include failed or unverified runs: ' + str(audit.loc[~audit.status.eq('success')].to_dict('records')[:5]))
                print('Run-status audit:', status_path, statuses.status.value_counts().to_dict())
        for name in ['sensitivity_failures.csv', 'sensitivity_metric_errors.csv']:
            audit_path = paths[0].parent / name
            if audit_path.is_file():
                print('Audit table:', name, 'rows=', len(pd.read_csv(audit_path)))
    else:
        frames = []
        for config in sorted(root.rglob('experiment_config.json')):
            with config.open(encoding='utf-8-sig') as handle:
                metadata = json.load(handle)
            files = sorted(config.parent.glob('*_metrics.csv'))
            if not files and (config.parent/'metrics.csv').is_file():
                files = [config.parent/'metrics.csv']
            if len(files) > 1:
                raise ValueError(f'Ambiguous metrics files in {config.parent}')
            if not files:
                print('Missing run metrics:', config.parent)
                continue
            block = pd.read_csv(files[0])
            for key, value in metadata.items():
                block[key if key != 'parameter_values' else 'parameter_values_json'] = json.dumps(value) if isinstance(value, (dict, list)) else value
            frames.append(block)
        if not frames:
            raise FileNotFoundError(f'No sensitivity_metrics_long.csv or experiment_config.json with metrics found under {root}. Ordinary Outcome_metrics tables without parameter metadata are insufficient.')
        frame = pd.concat(frames, ignore_index=True)
    # In the library summary reference_value is a metric score, not a parameter level.
    if 'reference_value' in frame and 'reference_metric_value' not in frame:
        frame = frame.rename(columns={'reference_value': 'reference_metric_value'})
    for old, new in [('dataset_id', 'dataset'), ('varied_parameter', 'parameter_name'), ('varied_value', 'parameter_value'), ('raw_value', 'value')]:
        if new not in frame and old in frame:
            frame = frame.rename(columns={old: new})
    required = {'dataset', 'method', 'dimension', 'parameter_name', 'parameter_value', 'metric', 'value', 'is_reference'}
    if required - set(frame):
        raise ValueError('Missing sensitivity columns: ' + str(sorted(required-set(frame))))
    frame['dimension'] = pd.to_numeric(frame.dimension.astype(str).str.replace(r'[dD]$', '', regex=True), errors='raise')
    frame['is_reference'] = frame.is_reference.astype(str).str.lower().map({'true': True, 'false': False})
    if frame.is_reference.isna().any():
        raise ValueError('is_reference must contain true/false')
    frame['value'] = pd.to_numeric(frame.value, errors='raise')
    if set(frame.dataset) != set(HP_DATASETS):
        raise ValueError('Result dataset IDs differ from the five prescribed datasets: ' + str(sorted(set(frame.dataset))))
    print('Matched five datasets:', HP_DATASETS)
    return frame


def compute_reference_deltas(raw_value, reference_metric_value, metric):
    delta = raw_value - reference_metric_value
    return -delta if metric == 'EMD' else delta


def prepare_hyperparameter_profile_data(frame, combinations):
    """Expand shared OFAT reference rows; never impute missing observations."""
    import json
    records = []
    for c in combinations:
        block = frame.loc[frame.method.eq(c['method']) & frame.dimension.eq(c['dimension'])]
        for dataset in HP_DATASETS:
            for metric in METRIC_ORDER:
                group = block.loc[block.dataset.eq(dataset) & block.metric.eq(metric)]
                refs = group.loc[group.is_reference]
                # Allow per-parameter reference tables as well as the library's shared reference.
                if len(refs) > 1:
                    refs = refs.loc[refs.parameter_name.eq(c['parameter_name'])]
                if len(refs) != 1 or not np.isfinite(refs.value.iloc[0]):
                    raise ValueError(f'Missing/duplicate/nonfinite reference: {dataset}, {c}, {metric}')
                ref_score = float(refs.value.iloc[0])
                for level in c['levels']:
                    is_ref = level == c['reference_value']
                    candidates = refs if is_ref else group.loc[~group.is_reference & group.parameter_name.eq(c['parameter_name']) & pd.to_numeric(group.parameter_value, errors='coerce').eq(level)]
                    if len(candidates) != 1 or not np.isfinite(candidates.value.iloc[0]):
                        raise ValueError(f'Missing/duplicate/nonfinite observation: {dataset}, {c["method"]}, {c["dimension"]}D, {c["parameter_name"]}={level}, {metric}')
                    row = candidates.iloc[0]
                    if 'parameter_values_json' in candidates:
                        actual = json.loads(row.parameter_values_json)
                        expected = dict(c['reference_parameters'])
                        expected[c['parameter_name']] = level
                        if any(k not in actual or float(actual[k]) != float(v) for k, v in expected.items()):
                            raise ValueError('OFAT parameter configuration differs from plan: ' + str(actual))
                    raw = float(row.value)
                    if 'reference_metric_value' in candidates and not np.isclose(float(row.reference_metric_value), ref_score, rtol=1e-7, atol=1e-10):
                        raise ValueError('Supplied reference metric score differs from actual reference run')
                    records.append(dict(dimension=c['dimension'], task='native' if c['dimension']==128 else ('visualization' if c['dimension']==2 else 'representation'),
                        method=c['method'], parameter_name=c['parameter_name'], parameter_value=level,
                        reference_value=c['reference_value'], dataset=dataset, metric=metric,
                        raw_value=raw, reference_metric_value=ref_score,
                        delta_value=compute_reference_deltas(raw, ref_score, metric), is_reference=is_ref,
                        source_file=row.get('source_file', ''), config_id=row.get('config_id', ''),
                        experiment_dir=row.get('experiment_dir', ''), model_seed=row.get('dimred_seed', '')))
    return pd.DataFrame(records)


def plot_hyperparameter_profile(data, combination, output, skip_existing):
    c = combination
    stem = f"hp_profile_{c['dimension']}D_{c['method']}_{c['parameter_name']}"
    if skip_existing and seed_exports_exist(output, stem):
        print('SKIP', stem)
        return False
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for i, metric in enumerate(METRIC_ORDER):
        ax = axes.flat[i]
        block = data.loc[data.metric.eq(metric)]
        for dataset in HP_DATASETS:
            rows = block.loc[block.dataset.eq(dataset)].sort_values('parameter_value')
            ax.plot(rows.parameter_value, rows.delta_value, color=HP_COLORS[dataset], marker='o', ms=3, lw=.9, alpha=.8, label=dataset)
        medians = block.groupby('parameter_value').delta_value.median().reindex(c['levels'])
        ax.plot(medians.index, medians.values, color='#222222', marker='D', ms=4.5, lw=2, label='Median across datasets', zorder=5)
        ax.axhline(0, color='#777777', ls='--', lw=.8)
        ax.axvline(c['reference_value'], color='#777777', ls='--', lw=.8)
        ax.set_xticks(c['levels'], labels=[f'{v:g}' for v in c['levels']])
        ax.set_xlabel(c['parameter_name'])
        ax.set_ylabel('Improvement-oriented change')
        ax.set_title(METRIC_LABEL[metric].replace('\n', ' ') + (' ↑' if metric!='EMD' else ' ↓'), loc='left', fontsize=9)
        ax.grid(axis='y', color='#ECEFF1', lw=.5)
        ax.margins(x=.12, y=.15)
        add_panel_label(ax, chr(97+i))
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5,.045), ncol=3, fontsize=8)
    native = 'native ' if c['dimension']==128 else ''
    fig.suptitle(f"Hyperparameter response | {METHOD_LABEL.get(c['method'], c['method'])} | {native}{c['dimension']}D | {c['parameter_name']}", fontsize=12)
    fig.subplots_adjust(left=.085, right=.98, top=.90, bottom=.20, wspace=.4, hspace=.43)
    save_figure(fig, output/stem)
    print('PLOT', stem)
    return True


def plot_all_hyperparameter_profiles(args):
    if args.sensitivity_plan_json is None:
        root = Path(args.input_root).expanduser().resolve()
        directory = root.parent if root.is_file() else root
        candidates = [directory/'sensitivity_plan_resolved.json', directory.parent/'sensitivity_plan_resolved.json', Path(__file__).resolve().parent/'sensitivity_plan_resolved.json']
        args.sensitivity_plan_json = next((p for p in candidates if p.is_file()), None)
    combinations = load_sensitivity_plan(args.sensitivity_plan_json)
    selected = [c for c in combinations if
        (not args.hp_filter_methods or c['method'] in args.hp_filter_methods) and
        (not args.hp_filter_parameters or c['parameter_name'] in args.hp_filter_parameters) and
        (not args.hp_filter_dimensions or f"{c['dimension']}D" in args.hp_filter_dimensions)]
    if not selected:
        raise ValueError('No profile combinations match the filters')
    for values, known in [(args.hp_filter_methods, {c['method'] for c in combinations}), (args.hp_filter_parameters, {c['parameter_name'] for c in combinations}), (args.hp_filter_dimensions, {f"{c['dimension']}D" for c in combinations})]:
        if values and set(values)-known:
            raise ValueError('Unknown filter values: ' + str(sorted(set(values)-known)))
    frame = load_hyperparameter_sensitivity_data(args.input_root)
    data = prepare_hyperparameter_profile_data(frame, selected)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output_dir/'hyperparameter_response_profiles_source_data.csv', index=False)
    index, generated = [], 0
    for c in selected:
        block = data.loc[data.method.eq(c['method']) & data.dimension.eq(c['dimension']) & data.parameter_name.eq(c['parameter_name'])]
        stem = f"hp_profile_{c['dimension']}D_{c['method']}_{c['parameter_name']}"
        block.to_csv(args.output_dir/(stem+'_source_data.csv'), index=False)
        generated += plot_hyperparameter_profile(block, c, args.output_dir, args.skip_existing)
        index.append(dict(dimension=c['dimension'], method=c['method'], parameter_name=c['parameter_name'], output_stem=stem, n_levels=len(c['levels']), reference_value=c['reference_value']))
    pd.DataFrame(index).to_csv(args.output_dir/'hyperparameter_profile_index.csv', index=False)
    print(f'Generated {generated} hyperparameter profile figures; skipped {len(selected)-generated}.')
    return 0


def validate_cli_arguments(args):
    """Resolve selection and reject contradictory analysis/task/dimension options."""
    if args.analysis_type == 'hyperparameter' or 'hp_profiles' in (args.figures or []):
        if args.analysis_type not in (None, 'hyperparameter') or any(k not in ['all', 'hp_profiles'] for k in (args.figures or [])):
            raise ValueError('Do not mix hp_profiles with other analyses')
        if args.dimensions or args.data_type:
            raise ValueError('Use --hp-filter-dimensions; omit --dimensions and --data-type for hp_profiles')
        args.analysis_type = 'hyperparameter'
        return [] if 'hp_profiles' in args.exclude_figures else ['hp_profiles']
    seed_requested = any(k in SEED_STABILITY_FIGURES for k in (args.figures or []))
    if args.analysis_type == 'stability' or seed_requested:
        if args.analysis_type not in (None, 'stability'):
            raise ValueError('Seed figures require --analysis-type stability')
        args.analysis_type = 'stability'
        chosen = list(SEED_STABILITY_FIGURES) if not args.figures or args.figures == ['all'] else list(dict.fromkeys(args.figures))
        if any(k not in SEED_STABILITY_FIGURES for k in chosen):
            raise ValueError('Do not mix seed stability with performance/compute figures')
        if args.dimensions or args.data_type:
            raise ValueError('Stability uses all prescribed datasets/tasks; omit --dimensions and --data-type')
        return [k for k in chosen if k not in args.exclude_figures]
    compute = args.analysis_type == 'compute'
    if compute and args.data_type is None:
        raise ValueError('--analysis-type compute requires --data-type real or simulated')
    pool = [k for k, v in COMPUTE_FIGURES.items() if v[0] == args.data_type] if compute else [k for k in FIGURE_STEMS if k not in COMPUTE_FIGURES and k not in SEED_STABILITY_FIGURES and k != 'hp_profiles']
    default = ([k for k in pool if '_supp' not in k] if args.dimensions is None else pool) if compute else LEGACY_FIGURES
    selected = default if args.figures is None else (pool if 'all' in args.figures else list(dict.fromkeys(args.figures)))
    selected = [k for k in selected if k not in args.exclude_figures]
    for key in selected:
        if key in COMPUTE_FIGURES:
            dtype = COMPUTE_FIGURES[key][0]
            if args.data_type != dtype:
                raise ValueError(f'{key} requires --data-type {dtype}')
            if not compute:
                raise ValueError(f'{key} requires --analysis-type compute')
        elif compute:
            raise ValueError(f'{key} is a performance figure, incompatible with --analysis-type compute')
    dims = args.dimensions
    fixed = {'rank_2d': ['2D'], 'raw_2d': ['2D'], 'bars_2d': ['2D'],
             'sim_heatmap_2d': ['2D'],
             'rank_20d': ['20D'], 'raw_20d': ['20D'], 'bars_20d': ['20D'],
             'sim_heatmap_20d': ['20D'],
             'dimension': ['20D','32D','50D'], 'tradeoff': ['2D','20D']}
    if dims:
        kept = []
        for key in selected:
            required = COMPUTE_FIGURES[key][1] if key in COMPUTE_FIGURES else fixed.get(key, [])
            if not required or set(required).intersection(dims):
                if key in ('dimension', 'tradeoff') and not set(required).issubset(dims):
                    raise ValueError(f'{key} requires --dimensions {" ".join(required)}')
                kept.append(key)
        selected = kept
        if not selected:
            raise ValueError('No selected figures match --dimensions; native/default figures are controlled by name.')
    return selected


def _resource_field(frame, explicit, kind):
    patterns = {
        'runtime': r'runtime|elapsed|wall_time|time_seconds',
        'memory': r'memory|rss',
        'cells': r'^(n_cells|n_cells_total|cell_number|cell_count|ncell)$',
    }
    candidates = [c for c in frame if re.search(patterns[kind], c, re.I)
                  and not c.lower().endswith(('_unit', '_units'))]
    print(f'Possible {kind} fields: {candidates}')
    if explicit:
        if explicit not in frame:
            raise ValueError(f'Column {explicit!r} not found; available columns: {list(frame)}')
        return explicit
    if len(candidates) != 1:
        option = 'cell-count-column' if kind == 'cells' else kind + '-column'
        raise ValueError(f'Cannot uniquely identify {kind}; specify --{option}. Available columns: {list(frame)}')
    return candidates[0]


def _unit_values(frame, column, kind, explicit):
    unit_col = kind + '_unit'
    inferred = None
    suffixes = {'runtime': {'seconds':'seconds','sec':'seconds','s':'seconds','minutes':'minutes','min':'minutes','ms':'ms','hours':'hours'},
                'memory': {'gb':'GB','gib':'GiB','mb':'MB','mib':'MiB','kb':'KB','kib':'KiB','bytes':'bytes'}}[kind]
    for suffix, unit in suffixes.items():
        if column.lower().endswith('_' + suffix):
            inferred = unit
            break
    # scDRBench's batch logger divides GNU time RSS by 1024 but calls it MB.
    # Require an explicit unit for this historically ambiguous column name.
    if column == 'peak_rss_mb':
        inferred = None
    if explicit:
        units = pd.Series(explicit, index=frame.index)
    elif unit_col in frame:
        units = frame[unit_col].copy()
        if inferred:
            units = units.fillna(inferred)
    elif inferred:
        units = pd.Series(inferred, index=frame.index)
    else:
        raise ValueError(f'Unit unknown for {column}; provide --{kind}-unit. No unit is assumed.')
    factors = {'seconds':1., 's':1., 'sec':1., 'minutes':60., 'min':60., 'ms':.001, 'hours':3600.} if kind == 'runtime' else {'GB':1., 'GiB':2**30/1e9,'MB':1e6/1e9,'MiB':2**20/1e9,'KB':1e3/1e9,'KiB':2**10/1e9,'bytes':1e-9}
    numeric = pd.to_numeric(frame[column], errors='coerce')
    invalid = numeric.notna() & ~units.isin(factors)
    if invalid.any():
        raise ValueError(f'Unsupported/missing {kind} units: {units.loc[invalid].unique().tolist()}')
    return numeric * units.map(factors), units


def load_resource_data(args, selected):
    """Read run-level resources without substituting method time for total time."""
    paths = args.resource_files or sorted([*args.input_root.rglob('*.csv'), *args.input_root.rglob('*.tsv')])
    frames = []
    for path in paths:
        if not args.resource_files and (path.name.startswith('scdrbench_') or args.output_dir.resolve() in path.resolve().parents):
            continue
        table = pd.read_csv(path, sep='\t' if path.suffix.lower() == '.tsv' else ',')
        if not any(re.search(r'runtime|elapsed|wall_time|memory|rss', c, re.I) for c in table):
            continue
        table['resource_source_file'] = str(path)
        frames.append(table)
    if not frames:
        raise ValueError('No resource tables found. Supply run-level CSV/TSV using --resource-files.')
    frame = pd.concat(frames, ignore_index=True, sort=False)
    print('Possible runtime fields:', [c for c in frame if re.search(r'runtime|elapsed|wall_time|time_seconds', c, re.I) and not c.endswith('_unit')])
    print('Possible memory fields:', [c for c in frame if re.search(r'memory|rss', c, re.I) and not c.endswith('_unit')])
    if 'data_type' in frame:
        mapped = frame.data_type.astype(str).str.lower().map({'real':'real','realdata':'real','simulated':'simulated','simulation':'simulated'})
        if mapped.isna().any():
            raise ValueError('Missing/unknown data_type in resource rows; provide homogeneous resource files.')
        frame = frame.loc[mapped == args.data_type].copy()
    if frame.empty:
        raise ValueError(f'No resource records for data-type {args.data_type}')
    aliases = {'dataset':['dataset','dataset_name'], 'method':['method'], 'dimension':['dimension','dim']}
    out = pd.DataFrame(index=frame.index)
    for key, names in aliases.items():
        found = [c for c in names if c in frame]
        if not found:
            raise ValueError(f'Missing {key}; available columns: {list(frame)}')
        if len(found)>1 and not frame[found].astype(str).eq(frame[found[0]].astype(str), axis=0).all().all():
            raise ValueError(f'Conflicting {key} fields: {found}')
        out[key] = frame[found[0]]
    out['dimension'] = out.dimension.map(_format_native_dimension)

    # Normalize resource-log method names to canonical scDRBench method keys.
    method_aliases = {
        'pca': 'pca',
        'tsne': 'tsne',
        't-sne': 'tsne',
        'umap': 'umap',
        'phate': 'phate',
        'pacmap': 'pacmap',
        'localmap': 'localpacmap',
        'localpacmap': 'localpacmap',
        'scvi': 'scvi',
        'ldvae': 'ldvae',
        'cellvgae': 'cellvgae',
        'scgnn': 'scgnn',
    }
    raw_method = out['method'].astype(str).str.strip()
    normalized_method = raw_method.str.lower().map(method_aliases)
    if normalized_method.isna().any():
        bad_methods = sorted(raw_method.loc[normalized_method.isna()].unique().tolist())
        raise ValueError(
            'Unrecognized method names in resource file: ' + ', '.join(bad_methods)
        )
    out['method'] = normalized_method

    # Preserve cell counts for real-data figure labels when available. This is
    # descriptive only; real datasets are not treated as a controlled scaling analysis.
    if 'n_cells' in frame:
        out['n_cells'] = pd.to_numeric(frame['n_cells'], errors='coerce')

    needs_runtime = any('runtime' in k or k.startswith('compute_real') for k in selected)
    needs_memory = any('memory' in k or k.startswith('compute_real') for k in selected)
    for kind, needed in [('runtime', needs_runtime), ('memory', needs_memory)]:
        if not needed:
            continue
        col = _resource_field(frame, getattr(args, kind + '_column'), kind)
        # Method-stage fields are the intended resource measurements here:
        # they quantify the elapsed time and peak process-tree RSS of each
        # dimensionality-reduction method rather than the full external pipeline.
        vals, units = _unit_values(frame, col, kind, getattr(args, kind + '_unit'))
        target = 'runtime' if kind == 'runtime' else 'peak_memory'
        out[target] = vals
        out[kind + '_unit'] = 'seconds' if kind == 'runtime' else 'GB'
        out[kind + '_source_column'] = col
        out[kind + '_original_value'] = frame[col]
        out[kind + '_original_unit'] = units
        print(f'Using {kind}: {col}; source units {units.dropna().unique().tolist()}')
    out['status'] = frame['status'] if 'status' in frame else 'not_recorded'
    out['resource_source_file'] = frame['resource_source_file']
    repeats = [c for c in ['seed','replicate','repeat','run_id'] if c in frame]
    out['replicate_or_seed'] = frame[repeats].astype(str).agg('|'.join, axis=1) if repeats else pd.NA
    if args.data_type == 'simulated':
        auto_cells = not args.scenario_column
        if auto_cells:
            keep = out['dataset'].astype(str).str.match(r'(?i)^cells?_\d')
            if not keep.any():
                raise ValueError('No Cells_*/Cell_* datasets found for scalability. Use --scenario-column and --scenario-value for custom dataset names.')
            print(f'Automatic cell-number selection: kept {int(keep.sum())}/{len(out)} resource rows; excluded {int((~keep).sum())} other-scenario rows.')
            frame, out = frame.loc[keep].copy(), out.loc[keep].copy()
            print('Selected datasets:', ', '.join(sorted(out.dataset.astype(str).unique())))
        # Check only the dimensions/methods requested for these curves.
        requested_dims = set(args.dimensions or [d for k in selected for d in COMPUTE_FIGURES[k][1]])
        keep = out.dimension.isin(requested_dims) & out.apply(
            lambda row: row.method in (METHODS_2D if row.dimension == '2D' else METHODS_REPRESENTATION), axis=1)
        frame, out = frame.loc[keep].copy(), out.loc[keep].copy()
        cell = _resource_field(frame, args.cell_count_column, 'cells')
        out['n_cells'] = pd.to_numeric(frame[cell], errors='coerce')
        if out.n_cells.isna().any() or (out.n_cells <= 0).any():
            raise ValueError('Cell counts must be present and positive for every scaling record.')
        out['cell_count_source_column'] = cell
        groups = [['n_genes','gene_number','gene_count'], ['de_proportion','de_prob','DE'],
                  ['dropout','dropout_rate'], ['n_cell_types','cell_type_number','cell_types']]
        fixed = list(args.fixed_condition_columns or [])
        unverified = []
        if not fixed:
            for names in groups:
                found = [c for c in names if c in frame]
                if len(found) > 1:
                    raise ValueError(f'Ambiguous simulation condition columns: {found}; specify --fixed-condition-columns.')
                if found:
                    fixed.extend(found)
                elif auto_cells:
                    unverified.append(names[0])
                else:
                    raise ValueError(f'Cannot verify fixed simulation conditions {names}. Provide --fixed-condition-columns with controlling metadata columns.')
            if 'n_hvg' in frame:
                fixed.append('n_hvg')
        if args.scenario_column:
            if args.scenario_column not in frame:
                raise ValueError(f'Scenario column not found: {args.scenario_column}')
            scenario = frame[args.scenario_column]
            if args.scenario_value is not None:
                keep = scenario.astype(str) == args.scenario_value
                frame, out = frame.loc[keep], out.loc[keep]
                scenario = scenario.loc[keep]
            if scenario.isna().any() or scenario.nunique() != 1:
                raise ValueError('Select one controlled scenario using --scenario-value.')
            out['scenario'] = scenario
        else:
            out['scenario'] = 'cell_number' if auto_cells else 'fixed_conditions'
        for col in fixed:
            if col not in frame or frame[col].isna().any() or frame[col].nunique() != 1:
                raise ValueError(f'Simulation condition {col} is missing or varies. Select one fixed scenario.')
            out['condition_' + col] = frame[col]
        if unverified:
            print('WARNING: Simulation conditions not recorded and not verified: ' + ', '.join(unverified) + '. Confirm these using the simulation design; no values were inferred.')
        out['verified_condition_columns'] = ','.join(fixed)
        out['unverified_condition_columns'] = ','.join(unverified)
        out['scenario_selection'] = 'dataset_prefix' if auto_cells else 'explicit_scenario'
        print(f'Using cell count: {cell}; verified fixed conditions: {fixed}')
    if out.empty:
        raise ValueError('No resource records remain after scenario filtering.')
    dims = set(args.dimensions or [x for k in selected for x in COMPUTE_FIGURES[k][1]])
    out = out.loc[out.dimension.isin(dims)].copy()
    out = out.loc[out.apply(lambda r: r.method in (METHODS_2D if r.dimension == '2D' else METHODS_REPRESENTATION), axis=1)]
    if out.empty:
        raise ValueError('No resource records match the requested dimensions and methods.')
    keys = ['dataset','method','dimension','replicate_or_seed']
    if out.duplicated(keys, keep=False).any():
        raise ValueError('Duplicate run records found (possibly metric rows or combined + per-dataset logs). Use --resource-files to select nonoverlapping run tables.')
    if args.data_type == 'simulated':
        scale_keys = ['scenario','method','dimension','n_cells']
        repeated = out.duplicated(scale_keys, keep=False)
        if repeated.any() and out.loc[repeated,'replicate_or_seed'].isna().any():
            raise ValueError('Repeated cell-number levels require explicit seed/replicate/run_id metadata.')
        if out.duplicated(scale_keys + ['replicate_or_seed']).any():
            raise ValueError('Duplicate scalability replicate identifiers; select nonoverlapping run tables.')
    print('Run status counts:', out.status.fillna('missing').value_counts(dropna=False).to_dict())
    failures = ~out.status.astype(str).str.lower().isin(['success','completed','ok','not_recorded'])
    if failures.any():
        print('Failed/non-success records retained:\n' + out.loc[failures, ['dataset','method','dimension','status']].to_string(index=False))
    for value in ['runtime','peak_memory']:
        if value in out:
            print(f'{value}: {int((~np.isfinite(out[value]) | (out[value]<0)).sum())} invalid values retained in source data, omitted from plots')
    return out


def plot_compute(data, args, key, combined_scaling=False):
    """Plot computational-resource figures.

    Real-data panels place datasets on the y-axis and resource use on the x-axis.
    Runtime panels share one x-axis across dimensions, and peak-memory panels share
    another, so 2D and 20D are directly comparable within each resource measure.
    Methods are encoded by high-contrast colors and marker shapes.  If two or more
    methods have the same plotted resource value within the same dataset/panel,
    their overlapping markers are replaced by one star; the colored method lines
    still show which trajectories converge at that value.

    Simulated-data scalability panels retain the cell-count trajectory design.
    """
    dims = [
        d for d in COMPUTE_FIGURES[key][1]
        if args.dimensions is None or d in args.dimensions
    ]
    real = key.startswith('compute_real')
    values = (
        ['runtime', 'peak_memory']
        if real
        else ['runtime' if key.startswith('runtime') else 'peak_memory']
    )
    if combined_scaling:
        values = ['runtime', 'peak_memory']

    if real:
        # Share x by column: runtime 2D/20D use identical limits/ticks, and
        # peak-memory 2D/20D use identical limits/ticks.
        fig, axes = plt.subplots(
            len(dims), 2,
            squeeze=False,
            figsize=(7.8, 3.25 * len(dims) + 0.35),
            sharex='col',
            sharey='row',
        )

        # Decide the scale and limits once per resource column using all requested
        # dimensions. This guarantees visually aligned 2D-vs-20D comparisons.
        column_axis = {}
        requested = data.loc[data.dimension.isin(dims)].copy()
        for vi, value in enumerate(values):
            pooled = requested.loc[
                np.isfinite(requested[value]) & (requested[value] >= 0), value
            ].astype(float)
            positive = pooled.loc[pooled > 0]
            use_log = (
                len(positive) > 0
                and float(positive.max()) / float(positive.min()) > 10
            )
            if use_log:
                lo = float(positive.min())
                hi = float(positive.max())
                if hi > lo:
                    decades = np.log10(hi) - np.log10(lo)
                    pad = 10 ** max(0.08 * decades, 0.08)
                    xlim = (lo / pad, hi * pad)
                else:
                    xlim = (lo / 1.5, hi * 1.5)
            elif len(pooled):
                lo = float(pooled.min())
                hi = float(pooled.max())
                span = hi - lo
                if span <= 0:
                    span = max(abs(hi), 1.0) * 0.2
                xlim = (max(0.0, lo - 0.06 * span), hi + 0.10 * span)
            else:
                xlim = None
            column_axis[value] = {'log': use_log, 'xlim': xlim}
            for row in range(len(dims)):
                if use_log:
                    axes[row, vi].set_xscale('log')
                if xlim is not None:
                    axes[row, vi].set_xlim(*xlim)
            if use_log:
                print(
                    f'{key} {value}: shared log x-axis across '
                    f'{", ".join(dims)} because pooled max/min > 10'
                )
    elif combined_scaling:
        fig, axes = plt.subplots(
            len(dims), 2, squeeze=False, figsize=(7.8, 3.25 * len(dims) + 0.35),
            sharex=True, sharey='col',
        )
        pooled_runtime = data.loc[data.dimension.isin(dims), 'runtime']
        pooled_runtime = pooled_runtime[np.isfinite(pooled_runtime) & (pooled_runtime >= 0)]
        if len(pooled_runtime) and (pooled_runtime > 0).all() and pooled_runtime.max() / pooled_runtime.min() > 10:
            for ax in axes[:, 0]:
                ax.set_yscale('log')
        column_axis = {}
    else:
        fig, axes = plt.subplots(
            1, len(dims),
            squeeze=False,
            figsize=(7.2, 3.5),
        )
        column_axis = {}

    if not real and 'peak_memory' in values:
        # Pool positive memory values across dimensions so all memory panels
        # use the same logarithmic limits, including standalone memory figures.
        pooled_memory = data.loc[data.dimension.isin(dims), 'peak_memory']
        positive_memory = pooled_memory[np.isfinite(pooled_memory) & (pooled_memory > 0)]
        if positive_memory.empty:
            plt.close(fig)
            raise ValueError('Log memory plots require at least one positive finite peak-memory value.')
        low, high = float(positive_memory.min()), float(positive_memory.max())
        padding = max(0.05 * np.log10(high / low), 0.08)
        memory_axes = axes[:, 1] if combined_scaling else axes.flat
        for memory_ax in memory_axes:
            memory_ax.set_yscale('log', base=10)
            memory_ax.set_ylim(low / 10**padding, high * 10**padding)
        print(f'{key}: log10 peak-memory axis with shared limits across {", ".join(dims)}')

    tie_seen = False
    tie_records = []

    for di, dim in enumerate(dims):
        block = data.loc[data.dimension == dim].copy()
        if block.empty:
            plt.close(fig)
            raise ValueError(f'No resource data available for requested dimension {dim}')

        methods = METHODS_2D if dim == '2D' else METHODS_REPRESENTATION

        if real:
            # Order real datasets by cell count when available. This is descriptive
            # context only; formal scalability is assessed with simulated data.
            if 'n_cells' in block and block['n_cells'].notna().any():
                dataset_size = (
                    block.groupby('dataset', observed=True)['n_cells']
                    .median()
                    .sort_values(ascending=False)
                )
                datasets = dataset_size.index.tolist()
                dataset_labels = [
                    f"{DATASET_LABEL.get(ds, ds)}\n({int(round(dataset_size.loc[ds])):,} cells)"
                    for ds in datasets
                ]
            else:
                datasets = sorted(block['dataset'].dropna().unique().tolist())
                dataset_labels = [DATASET_LABEL.get(ds, ds) for ds in datasets]
            y_base = np.arange(len(datasets), dtype=float)

        for vi, value in enumerate(values):
            ax = axes[di, vi] if real or combined_scaling else axes[0, vi if len(dims) == 1 else di]
            valid = block.loc[np.isfinite(block[value]) & (block[value] >= 0)].copy()
            if not real and value == 'peak_memory':
                zero = valid[value] == 0
                if zero.any():
                    print(f'WARNING: {dim}: {int(zero.sum())} zero memory values cannot be shown on a log axis; retained in source data.')
                    # Preserve the cell-number position as a gap, not a tiny
                    # substituted value or a line joining across the zero.
                    valid.loc[zero, value] = np.nan

            if real:
                # If this resource column is logarithmic, zero cannot be plotted.
                # Retain it in source data but omit it from the panel.
                plot_valid = valid
                if column_axis[value]['log']:
                    zero_count = int((plot_valid[value] <= 0).sum())
                    if zero_count:
                        print(
                            f'{key} {dim} {value}: {zero_count} non-positive '
                            'values omitted from log-axis plotting'
                        )
                    plot_valid = plot_valid.loc[plot_valid[value] > 0].copy()

                # Collapse technical repeats within dataset/method before plotting.
                per_method = {}
                for method in methods:
                    b = plot_valid.loc[plot_valid.method == method]
                    if b.empty:
                        continue
                    per_method[method] = b.groupby(
                        'dataset', observed=True
                    )[value].median()

                # First draw one trajectory per method. Lines remain method-colored
                # even when two methods share an identical point value.
                for method, per_dataset in per_method.items():
                    xs, ys = [], []
                    for y, dataset in zip(y_base, datasets):
                        if dataset in per_dataset.index:
                            xs.append(float(per_dataset.loc[dataset]))
                            ys.append(float(y))
                    if len(xs) > 1:
                        ax.plot(
                            xs, ys,
                            color=COMPUTE_METHOD_COLOR[method],
                            linewidth=1.15,
                            alpha=0.48,
                            zorder=2,
                        )

                # Then draw markers dataset-by-dataset. Exact/effectively exact
                # duplicate values are represented by one star instead of stacked
                # method symbols.
                for y, dataset in zip(y_base, datasets):
                    points = []
                    for method in methods:
                        series = per_method.get(method)
                        if series is not None and dataset in series.index:
                            points.append((method, float(series.loc[dataset])))
                    if not points:
                        continue

                    groups = []
                    for method, x in points:
                        matched = False
                        for group in groups:
                            gx = group[0][1]
                            if np.isclose(x, gx, rtol=1e-12, atol=1e-12):
                                group.append((method, x))
                                matched = True
                                break
                        if not matched:
                            groups.append([(method, x)])

                    for group in groups:
                        if len(group) >= 2:
                            tie_seen = True
                            star_x = float(np.mean([x for _, x in group]))
                            ax.scatter(
                                [star_x], [y],
                                s=92,
                                marker='*',
                                color='#111111',
                                edgecolor='white',
                                linewidth=0.75,
                                alpha=1.0,
                                zorder=5,
                            )
                            tie_records.append({
                                'dimension': dim,
                                'metric': value,
                                'dataset': dataset,
                                'value': star_x,
                                'methods': ','.join(METHOD_LABEL[m] for m, _ in group),
                            })
                        else:
                            method, x = group[0]
                            ax.scatter(
                                [x], [y],
                                s=46,
                                color=COMPUTE_METHOD_COLOR[method],
                                marker=COMPUTE_METHOD_MARKER[method],
                                edgecolor='white',
                                linewidth=0.75,
                                alpha=0.98,
                                zorder=4,
                            )

                ax.set_yticks(y_base)
                ax.set_yticklabels(dataset_labels, fontsize=6.2)
                ax.set_ylim(len(datasets) - 0.5, -0.5)
                ax.tick_params(axis='y', length=0, pad=5)
                ax.grid(axis='y', color='#D6DADF', linewidth=0.70, zorder=0)
                ax.grid(axis='x', color='#ECEFF1', linewidth=0.45, zorder=0)
                ax.set_axisbelow(True)

                xlabel = 'Runtime (seconds)' if value == 'runtime' else 'Peak memory (GB)'
                ax.set_xlabel(xlabel, labelpad=6)
                ax.set_title(
                    f'{"Runtime" if value == "runtime" else "Peak memory"} | {dim}',
                    loc='left', fontsize=8, fontweight='bold', pad=8,
                )
                add_panel_label(ax, chr(97 + di * 2 + vi))

            else:
                for method in methods:
                    b = valid.loc[valid.method == method]
                    if b.empty:
                        continue
                    g = b.groupby('n_cells')[value]
                    summary = g.agg(['median', 'count'])
                    ax.plot(
                        summary.index,
                        summary['median'],
                        marker=COMPUTE_METHOD_MARKER[method], ms=4,
                        color=COMPUTE_METHOD_COLOR[method],
                        label=METHOD_LABEL[method],
                    )
                    if (summary['count'] > 1).any():
                        lo, hi = g.quantile(.25), g.quantile(.75)
                        ax.fill_between(
                            summary.index.to_numpy(float),
                            lo.to_numpy(float),
                            hi.to_numpy(float),
                            where=(summary['count'] > 1).to_numpy(),
                            color=COMPUTE_METHOD_COLOR[method],
                            alpha=.15,
                        )
                # Use the same observed cell-number levels across all panels.
                # Log spacing exposes small datasets without changing resource values.
                cell_levels = np.sort(data.loc[
                    data.dimension.isin(dims) & np.isfinite(data.n_cells)
                    & (data.n_cells > 0), 'n_cells'
                ].unique().astype(float))
                ax.set_xscale('log', base=10)
                ax.set_xticks(cell_levels)
                ax.set_xticklabels([
                    format_simulation_parameter_label(level) for level in cell_levels
                ])
                ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
                if len(cell_levels):
                    padding = max(0.05 * np.log10(cell_levels[-1] / cell_levels[0]), 0.08)
                    ax.set_xlim(cell_levels[0] / 10**padding,
                                cell_levels[-1] * 10**padding)
                ax.set_xlabel('Number of cells (log scale)')
                if not combined_scaling:
                    ax.legend(fontsize=5.5, ncol=2)
                if (
                    not combined_scaling and value == 'runtime'
                    and len(valid)
                    and (valid[value] > 0).all()
                    and valid[value].max() / valid[value].min() > 10
                ):
                    ax.set_yscale('log')
                    print(f'{key} {dim}: log runtime axis because max/min > 10')
                ax.set_ylabel(
                    'Runtime (seconds)' if value == 'runtime' else 'Peak memory (GB)'
                )
                ax.set_title(
                    f'{"Runtime" if value == "runtime" else "Peak memory"} | {dim}',
                    loc='left', fontsize=8, fontweight='bold',
                )
                add_panel_label(ax, chr(97 + di * 2 + vi) if combined_scaling else chr(97 + di))

    if real:
        # sharex='col' aligns the runtime panels (A/C) and the peak-memory
        # panels (B/D), but Matplotlib hides x tick labels on the upper row by
        # default. Re-enable the numeric tick labels on every panel so A, B, C
        # and D all retain their own visible x-axis values while still sharing
        # exactly the same scale within each column.
        for row in range(len(dims)):
            for col in range(2):
                axes[row, col].tick_params(
                    axis='x', which='both', labelbottom=True
                )
                plt.setp(axes[row, col].get_xticklabels(), visible=True)

        fig.suptitle(
            'Candidate 6 | Computational efficiency on real datasets',
            x=0.01, y=0.995, ha='left', fontsize=9, fontweight='bold',
        )

        # Build a stable figure-level legend independent of whether a method's
        # plotted marker was replaced by a tie star in any particular panel.
        present = set(data.loc[data.dimension.isin(dims), 'method'])
        ordered_methods = [m for m in METHODS_2D if m in present]
        handles = [
            mpl.lines.Line2D(
                [0], [0],
                color=COMPUTE_METHOD_COLOR[m],
                marker=COMPUTE_METHOD_MARKER[m],
                linewidth=1.0,
                markersize=5.5,
                markerfacecolor=COMPUTE_METHOD_COLOR[m],
                markeredgecolor='white',
                label=METHOD_LABEL[m],
            )
            for m in ordered_methods
        ]
        labels = [METHOD_LABEL[m] for m in ordered_methods]
        if tie_seen:
            handles.append(
                mpl.lines.Line2D(
                    [0], [0],
                    color='none',
                    marker='*',
                    markersize=8.5,
                    markerfacecolor='#111111',
                    markeredgecolor='#111111',
                    label='Identical values',
                )
            )
            labels.append('Identical values')

        if handles:
            fig.legend(
                handles,
                labels,
                loc='lower center',
                bbox_to_anchor=(0.5, 0.012),
                ncol=min(5, len(labels)),
                fontsize=6,
                handletextpad=0.35,
                columnspacing=1.15,
                frameon=False,
            )

        if tie_records:
            print('Identical plotted resource values represented by stars:')
            for rec in tie_records:
                print(
                    f"  {rec['dimension']} {rec['metric']} | {rec['dataset']} | "
                    f"{rec['value']:.12g} | {rec['methods']}"
                )

        fig.subplots_adjust(
            top=0.90 if len(dims) == 1 else 0.93,
            bottom=0.20 if len(dims) == 1 else 0.13,
            left=0.17,
            right=0.985,
            wspace=0.26,
            hspace=0.58,
        )
    elif combined_scaling:
        fig.suptitle('Computational scalability on simulated datasets',
                     x=0.01, y=0.995, ha='left', fontsize=9, fontweight='bold')
        handles_by_label = {}
        for ax in axes.flat:
            ax.tick_params(axis='x', labelbottom=True)
            ax.grid(color='#ECEFF1', linewidth=0.45)
            handles, labels = ax.get_legend_handles_labels()
            handles_by_label.update(zip(labels, handles))
        labels = [METHOD_LABEL[m] for m in METHODS_2D if METHOD_LABEL[m] in handles_by_label]
        if labels:
            fig.legend([handles_by_label[label] for label in labels], labels,
                       loc='lower center', bbox_to_anchor=(0.5, 0.012),
                       ncol=min(5, len(labels)), fontsize=6, frameon=False)
        fig.subplots_adjust(top=0.90, bottom=0.19 if len(dims) == 1 else 0.13,
                            left=0.10, right=0.985, wspace=0.30, hspace=0.58)
    else:
        fig.tight_layout(pad=1.8)

    stem = ('simulated_computational_scalability' + ('_supp' if key.endswith('_supp') else '')) if combined_scaling else FIGURE_STEMS[key]
    save_figure(fig, args.output_dir / stem)

def run_compute(args, selected):
    data = load_resource_data(args, selected)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    if args.data_type == 'real':
        paths = ['scdrbench_real_data_computational_efficiency.csv']
    else:
        paths = []
        if any(k.startswith('runtime') for k in selected):
            paths.append('scdrbench_runtime_scalability.csv')
        if any(k.startswith('memory') for k in selected):
            paths.append('scdrbench_memory_scalability.csv')
    for path in paths:
        data.to_csv(args.output_dir/path,index=False,encoding='utf-8-sig')
        print('Source data:',args.output_dir/path)
    handled = set()
    for suffix in ['', '_supp']:
        runtime_key, memory_key = 'runtime_scaling' + suffix, 'memory_scaling' + suffix
        if runtime_key in selected and memory_key in selected:
            print('PLOT combined scalability: rows = dimensions; columns = runtime, peak memory')
            plot_compute(data, args, runtime_key, combined_scaling=True)
            handled.update([runtime_key, memory_key])
    for key in selected:
        if key not in handled:
            plot_compute(data,args,key)
    return 0


COMPOSITE_KEYS = ('rank_all', 'rank_2d', 'rank_20d', 'raw_2d', 'raw_20d',
                  'dimension', 'tradeoff', 'tradeoff_all', 'native')


def load_composite_metrics(root):
    """Also accept the existing, full source-data export without re-running methods."""
    source = root if root.is_file() else root / 'scdrbench_candidate_figures_source_data.csv'
    if not source.is_file():
        return load_metrics(root)
    data = pd.read_csv(source)
    required = {'source_group', 'dataset', 'method', 'dimension', 'metric', 'value'}
    missing = required - set(data)
    if missing:
        raise ValueError(f'{source}: missing columns {sorted(missing)}')
    data = data[data.metric.isin(METRIC_ORDER)].copy()
    data['value'] = pd.to_numeric(data.value, errors='coerce')
    data = data.dropna(subset=['value'])
    if data.duplicated(['source_group', 'dataset', 'method', 'dimension', 'metric']).any():
        raise ValueError(f'{source}: duplicate metric records; supply one result per configuration.')
    data['dataset_label'] = data.dataset.map(DATASET_LABEL).fillna(data.dataset)
    data['method_label'] = data.method.map(METHOD_LABEL).fillna(data.method)
    data['metric_label'] = data.metric.map(METRIC_LABEL).fillna(data.metric)
    if 'source_table' not in data:
        data['source_table'] = source.name
    # Older shared exports omit actual_dimension. Recover only from an explicit
    # companion export, never by guessing the method's nominal default.
    companion = source.parent / 'scdrbench_native_default_metric_rank_scores.csv'
    if companion.is_file() and 'actual_dimension' not in data:
        native_meta = pd.read_csv(companion)
        if {'dataset', 'method', 'default_dimension'}.issubset(native_meta.columns):
            mapping = native_meta[['dataset', 'method', 'default_dimension']].drop_duplicates()
            if mapping.duplicated(['dataset', 'method']).any():
                raise ValueError(f'{companion}: conflicting native dimensions')
            mapping = mapping.rename(columns={'default_dimension': '_native_dimension'})
            data = data.merge(mapping, on=['dataset', 'method'], how='left', validate='many_to_one')
            data['actual_dimension'] = data.dimension.where(
                data.source_group != 'method_default', data['_native_dimension'])
            data = data.drop(columns='_native_dimension')
    return add_within_dataset_ranks(data)


def run_composite(args):
    """Regenerate matched analyses separately, then assemble vector PDF rows.

    Never pool real/simulated data when calculating ranks. Single-figure exports
    are untouched. PyMuPDF is imported only for this optional workflow.
    """
    import io
    import json
    import tempfile
    try:
        import pymupdf as fitz
    except ImportError:
        try:
            import fitz
        except ImportError as exc:
            raise ValueError('Composite export needs PyMuPDF: python -m pip install pymupdf') from exc
    if not hasattr(fitz, 'open'):
        raise ValueError('Install pymupdf, not the unrelated package named fitz.')
    if args.real_input_root is None or args.sim_input_root is None:
        raise ValueError('Composite requires --real-input-root and --sim-input-root (metrics roots).')
    if args.real_input_root.resolve() == args.sim_input_root.resolve():
        raise ValueError('Real and simulated inputs must be separate directories.')
    if args.figures or args.exclude_figures or args.input_root or args.data_type or args.dimensions:
        raise ValueError('Use --combine-figures and the two input roots; omit --figures, '
                         '--exclude-figures, --input-root, --data-type and --dimensions.')
    if args.composite_width_mm <= 0 or args.composite_dpi < 72:
        raise ValueError('Composite width must be positive and DPI at least 72.')
    if 'all' in args.combine_figures and len(args.combine_figures) > 1:
        raise ValueError('Use --combine-figures all alone, or list individual figure IDs.')
    selected = ([k for k in COMPOSITE_KEYS if k not in ('rank_2d', 'rank_20d')]
                if args.combine_figures == ['all'] else list(dict.fromkeys(args.combine_figures)))
    jobs = []
    for key in selected:
        for suffix in (['_2D', '_20D'] if key == 'tradeoff' else ['']):
            stem = args.output_dir / ('combined_' + key + suffix + '_sim_real')
            if args.skip_existing and all(stem.with_suffix(s).is_file() and
                    stem.with_suffix(s).stat().st_size > 0 for s in ('.pdf', '.svg', '.png', '.json')):
                print('SKIP', stem.name)
            else:
                jobs.append((key, suffix, stem))
    if not jobs:
        print('No composite figures to generate.')
        return 0
    data_by_type = {}
    for name, root in [('simulated', args.sim_input_root), ('real', args.real_input_root)]:
        frame = load_composite_metrics(root)
        if frame.empty:
            raise ValueError(f'No valid metric rows in {root}')
        if 'data_type' in frame:
            kinds = frame.data_type.astype(str).str.lower().map(
                {'simulation': 'simulated', 'simulated': 'simulated', 'realdata': 'real', 'real': 'real'})
            if kinds.isna().any() or not kinds.eq(name).all():
                raise ValueError(f'Unexpected or missing data_type in {name} input: {root}')
        data_by_type[name] = frame
        print(f'COMPOSITE input {name}: {frame.dataset.nunique()} datasets; {len(frame)} rows')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.write_source_data:
        for name, frame in data_by_type.items():
            dest = args.output_dir / ('source_' + name)
            dest.mkdir(exist_ok=True)
            write_source_data(frame, dest)

    global _COMPOSITE_CAPTURE
    for key, suffix, stem in jobs:
        rows, panel_index = [], 0
        groups = ['2D', '20D'] if key in ('rank_all', 'tradeoff_all') else [
            '2D' if key.endswith('_2d') else '20D' if key.endswith('_20d') else
            suffix.lstrip('_') if key == 'tradeoff' else
            'method_default' if key == 'native' else '20D / 32D / 50D']
        with tempfile.TemporaryDirectory(prefix='scdrbench_composite_') as temporary:
            for group in groups:
                for name in args.composite_order:
                    data = data_by_type[name]
                    required = DIM_ORDER if key == 'dimension' else [group]
                    absent = set(required) - set(data.source_group)
                    if absent:
                        raise ValueError(f'{key}: {name} input is missing groups {sorted(absent)}')
                    relevant = data[data.source_group.isin(required)]
                    header = (f'{group.replace("method_default", "Method-specific dimensions")}  '
                              f'{"Simulated" if name == "simulated" else "Real"} datasets '
                              f'(n = {relevant.dataset.nunique()})')

                    def capture(fig, original_stem):
                        nonlocal panel_index
                        if key in ('tradeoff', 'tradeoff_all') and not original_stem.name.endswith('_' + group):
                            return
                        if key.startswith('rank'):
                            fig.set_size_inches(7.2, 2.85 if group == '2D' else 1.95)
                        if fig._suptitle is not None:
                            fig._suptitle.remove()
                            fig._suptitle = None
                        panels = [ax for ax in fig.axes if ax.has_data()
                                  and ax.get_label() != '<colorbar>'
                                  and getattr(ax, '_colorbar', None) is None]
                        panels.sort(key=lambda ax: (-round(ax.get_position().y1, 2),
                                                    ax.get_position().x0))
                        if key.startswith('rank') and len(panels) == 2:
                            # Match row centres between the heatmap and scatter profile.
                            count = len(METHODS_2D if group == '2D' else METHODS_REPRESENTATION)
                            panels[1].set_ylim(-0.5, count - 0.5)
                            if key == 'rank_all':
                                if rows:
                                    for ax in panels:
                                        for location in ('left', 'center', 'right'):
                                            ax.set_title('', loc=location)
                                if not (group == groups[-1] and name == args.composite_order[-1]):
                                    panels[0].tick_params(axis='x', labelbottom=False)
                                    panels[1].set_xlabel('')
                        # Explain rank colors in the caption; retain the bar and ticks.
                        # This capture hook affects composites only, not standalone figures.
                        for cax in fig.axes:
                            if cax.get_ylabel() == 'Median within-dataset rank score':
                                cax.set_ylabel('')
                        letters = []
                        for ax in panels:
                            for txt in list(ax.texts):
                                if txt.get_gid() == 'scdrbench-panel-label':
                                    txt.remove()
                            letter = chr(65 + panel_index)
                            panel_index += 1
                            letters.append(letter)
                            # Position beyond tick labels, keeping the panel title separate.
                            fig.canvas.draw()
                            renderer = fig.canvas.get_renderer()
                            left = min([ax.bbox.x0] + [t.get_window_extent(renderer).x0
                                       for t in ax.get_yticklabels() if t.get_visible()])
                            x = (left - ax.bbox.x0 - 14) / ax.bbox.width
                            if key.startswith('raw'):
                                # Fixed column anchor, independent of tick-label widths.
                                x = -0.25
                            ax.text(x, 1.04, f'({letter})', transform=ax.transAxes,
                                    fontsize=8, fontweight='bold', va='bottom',
                                    ha='left' if key.startswith('raw') else 'right',
                                    clip_on=False, gid='scdrbench-panel-label')
                        buffer = io.BytesIO()
                        # Identical canvas bounds keep simulated/real raw grids aligned.
                        bounds = fig.bbox_inches if key.startswith('raw') else 'tight'
                        fig.savefig(buffer, format='pdf', bbox_inches=bounds, pad_inches=0.05)
                        rows.append((header, letters, buffer.getvalue()))

                    previous = _COMPOSITE_CAPTURE
                    _COMPOSITE_CAPTURE = capture
                    try:
                        temp = Path(temporary)
                        if key.startswith('rank'):
                            methods = METHODS_2D if group == '2D' else METHODS_REPRESENTATION
                            plot_rank_overview(data, temp, group, methods, '',
                                               f'candidate_1_{group}_rank_overview')
                        elif key.startswith('raw'):
                            methods = METHODS_2D if group == '2D' else METHODS_REPRESENTATION
                            plot_raw_metric_panels(data, temp, group, methods, '',
                                                  f'candidate_2_{group}_raw_metric_panels')
                        elif key == 'dimension':
                            style_3_dimension_sensitivity(data, temp)
                        elif key in ('tradeoff', 'tradeoff_all'):
                            style_4_tradeoff_map(data, temp)
                        else:
                            style_5_native_default_rank_overview(data, temp)
                    finally:
                        _COMPOSITE_CAPTURE = previous
            if len(rows) != len(groups) * 2:
                raise ValueError(f'{key}: a required plot was not produced; no incomplete composite saved.')
            documents = [fitz.open(stream=row[2], filetype='pdf') for row in rows]
            try:
                width = args.composite_width_mm * 72 / 25.4
                margin, heading, gap = 8, 19, 10
                side_by_side = key in ('tradeoff', 'tradeoff_all')
                row_width = (width - 2 * margin - gap) / 2 if side_by_side else width - 2 * margin
                heights = [row_width * doc[0].rect.height / doc[0].rect.width
                           for doc in documents]
                grid_heights = [max(heights[i:i + 2]) for i in range(0, len(heights), 2)]
                height = (2 * margin + sum(grid_heights) + len(grid_heights) * heading
                          + (len(grid_heights) - 1) * gap if side_by_side else
                          2 * margin + sum(heights) + len(rows) * heading + (len(rows) - 1) * gap)
                result = fitz.open()
                page = result.new_page(width=width, height=height)
                y = margin
                audit = []
                for row_index, ((header, letters, _), doc, h) in enumerate(zip(rows, documents, heights)):
                    left = margin + (row_index % 2) * (row_width + gap) if side_by_side else margin
                    if side_by_side:
                        grid_row = row_index // 2
                        y = margin + sum(heading + value + gap for value in grid_heights[:grid_row])
                    page.insert_text((left, y + 11), header, fontsize=8 if side_by_side else 9, fontname='hebo')
                    y += heading
                    page.show_pdf_page(fitz.Rect(left, y, left + row_width, y + h), doc, 0)
                    audit.append({'row': header, 'panels': letters})
                    y += h + gap
                result.save(str(stem.with_suffix('.pdf')), garbage=4, deflate=True)
                stem.with_suffix('.svg').write_text(page.get_svg_image(text_as_path=False), encoding='utf-8')
                page.get_pixmap(dpi=args.composite_dpi, alpha=False).save(str(stem.with_suffix('.png')))
                stem.with_suffix('.json').write_text(json.dumps({
                    'figure': stem.name, 'width_mm': args.composite_width_mm,
                    'height_mm': round(height * 25.4 / 72, 2), 'rows': audit,
                    'real_input_root': str(args.real_input_root),
                    'sim_input_root': str(args.sim_input_root),
                    'note': 'Ranks computed separately by dataset type and task. '
                            'Panel numbers restart for each composite. PDF assembly is vector-based.'
                }, ensure_ascii=False, indent=2), encoding='utf-8')
                result.close()
                print(f'PLOT {stem.name}: {panel_index} panels, '
                      f'{args.composite_width_mm:g} x {height * 25.4 / 72:.1f} mm')
                if height * 25.4 / 72 > 250:
                    warnings.warn('Composite exceeds 250 mm height; consider separate task figures.', RuntimeWarning)
            finally:
                for doc in documents:
                    doc.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument('--seed-manifest-file', type=Path)
    parser.add_argument('--seed-summary-file', type=Path)
    parser.add_argument('--seed-metrics-file', type=Path)
    parser.add_argument('--sensitivity-plan-json', type=Path)
    parser.add_argument('--hp-filter-methods', nargs='+')
    parser.add_argument('--hp-filter-parameters', nargs='+')
    parser.add_argument('--hp-filter-dimensions', nargs='+')
    parser.add_argument('--analysis-type', choices=['performance','compute','hyperparameter','stability','composite'], default=None)
    parser.add_argument('--real-input-root', type=Path, help='Real Outcome_metrics root for composite figures')
    parser.add_argument('--sim-input-root', type=Path, help='Simulated Outcome_metrics root for composite figures')
    parser.add_argument('--combine-figures', nargs='+', choices=['all', *COMPOSITE_KEYS], default=['rank_all'])
    parser.add_argument('--composite-order', nargs=2, choices=['simulated', 'real'], default=['simulated', 'real'])
    parser.add_argument('--composite-width-mm', type=float, default=180)
    parser.add_argument('--composite-dpi', type=int, default=600)
    parser.add_argument('--data-type', choices=['real','simulated'], default=None)
    parser.add_argument('--dimensions', nargs='+', choices=['2D','20D','32D','50D'], default=None)
    parser.add_argument('--resource-files', nargs='+', type=Path, help='Explicit nonoverlapping run-level CSV/TSV files')
    parser.add_argument('--runtime-column')
    parser.add_argument('--memory-column')
    parser.add_argument('--cell-count-column')
    parser.add_argument('--runtime-unit', choices=['seconds','minutes','ms','hours'])
    parser.add_argument('--memory-unit', choices=['GB','GiB','MB','MiB','KB','KiB','bytes'])
    parser.add_argument('--fixed-condition-columns', nargs='+', help='All simulation control columns held fixed, excluding cell count and replicate')
    parser.add_argument('--scenario-column')
    parser.add_argument('--scenario-value')
    parser.add_argument('--list-figures', action='store_true', help='List figure IDs and exit')
    parser.add_argument('--figures', nargs='+', choices=['all', *FIGURE_STEMS],
                        default=None, help='Select figures; omitted: original seven for performance, matching figures for compute')
    parser.add_argument('--exclude-figures', nargs='+', choices=list(FIGURE_STEMS), default=[])
    parser.add_argument('--skip-existing', action='store_true',
                        help='Skip when SVG, PDF and PNG already exist and are nonempty')
    parser.add_argument('--bar-metrics', nargs='+', choices=METRIC_ORDER,
                        default=list(METRIC_ORDER),
                        help='Metrics shown as rows in dataset bar figures; default: all six metrics')
    parser.add_argument('--bar-datasets', nargs='+', help='Exact dataset IDs in desired column order')
    parser.add_argument('--write-source-data', action='store_true',
                        help='Explicitly refresh the shared source-data tables')
    args = parser.parse_args()
    if args.analysis_type == 'composite':
        if args.list_figures:
            print('Composite IDs:', ' '.join(COMPOSITE_KEYS))
            return 0
        if args.output_dir is None:
            parser.error('--output-dir is required')
        if len(set(args.composite_order)) != 2:
            parser.error('--composite-order must contain simulated and real exactly once')
        try:
            return run_composite(args)
        except (ValueError, FileNotFoundError) as exc:
            parser.error(str(exc))
    if args.real_input_root is not None or args.sim_input_root is not None:
        parser.error('--real-input-root/--sim-input-root require --analysis-type composite')
    if args.list_figures:
        for key, stem in FIGURE_STEMS.items():
            print(f'{key:15s} {stem}')
        return 0
    try:
        selected = validate_cli_arguments(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.output_dir is None:
        parser.error('--output-dir is required')
    if args.analysis_type == 'stability':
        return run_seed_stability(args, selected)
    if args.analysis_type == 'hyperparameter':
        if not selected:
            return 0
        if args.input_root is None:
            parser.error('--input-root must point to sensitivity results or sensitivity_metrics_long.csv')
        try:
            return plot_all_hyperparameter_profiles(args)
        except (ValueError, FileNotFoundError) as exc:
            parser.error(str(exc))
    if args.input_root is None:
        parser.error('--input-root is required for performance/compute figures')
    if args.skip_existing:
        pending = []
        for key in selected:
            stem = FIGURE_STEMS[key]
            if key.startswith(('runtime_scaling', 'memory_scaling')):
                pair_suffix = '_supp' if key.endswith('_supp') else ''
                if all(k + pair_suffix in selected for k in ['runtime_scaling', 'memory_scaling']):
                    stem = 'simulated_computational_scalability' + pair_suffix
            stems = ([stem + '_2D', stem + '_20D'] if key == 'tradeoff' else [stem])
            paths = [args.output_dir / (name + suffix)
                     for name in stems for suffix in ['.svg', '.pdf', '.png']]
            if all(p.exists() and p.stat().st_size > 0 for p in paths):
                print(f'SKIP {key}: all {len(paths)} exports exist')
            else:
                pending.append(key)
        selected = pending
    if not selected and not args.write_source_data:
        print('No figures to generate.')
        return 0
    if args.analysis_type == 'compute':
        try:
            return run_compute(args, selected)
        except ValueError as exc:
            parser.error(str(exc))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = load_metrics(args.input_root)
    if args.data_type and 'data_type' in data:
        types = data.data_type.astype(str).str.lower().map({'real':'real','realdata':'real','simulated':'simulated','simulation':'simulated'})
        if types.isna().any():
            parser.error('Cannot verify --data-type: input contains missing/unknown data_type metadata.')
        data = data.loc[types == args.data_type].copy()
    report_data_integrity(data)
    if args.write_source_data or selected == LEGACY_FIGURES:
        write_source_data(data, args.output_dir)
    for key in selected:
        print(f'PLOT {key}')
        if key in ('rank_2d', 'rank_20d', 'raw_2d', 'raw_20d'):
            group = '2D' if key.endswith('_2d') else '20D'
            methods = METHODS_2D if group == '2D' else METHODS_REPRESENTATION
            if key.startswith('rank'):
                title = '2D visualization benchmark' if group == '2D' else 'Primary 20D representation benchmark'
                plot_rank_overview(data, args.output_dir, group, methods,
                                   'Candidate 1 | ' + title, FIGURE_STEMS[key])
            else:
                title = 'Raw metrics in the 2D benchmark' if group == '2D' else 'Raw metrics in the primary 20D benchmark'
                plot_raw_metric_panels(data, args.output_dir, group, methods,
                                       'Candidate 2 | ' + title, FIGURE_STEMS[key])
        elif key == 'dimension':
            style_3_dimension_sensitivity(data, args.output_dir)
        elif key == 'tradeoff':
            style_4_tradeoff_map(data, args.output_dir)
        elif key == 'native':
            style_5_native_default_rank_overview(data, args.output_dir)
        elif key.startswith('bars_'):
            group, methods = {'bars_2d': ('2D', METHODS_2D),
                              'bars_20d': ('20D', METHODS_REPRESENTATION),
                              'bars_default': ('method_default', METHODS_DEFAULT)}[key]
            plot_dataset_bars(data, args.output_dir, group, methods,
                              list(dict.fromkeys(args.bar_metrics)), args.bar_datasets,
                              skip_existing=args.skip_existing)
        elif key.startswith('sim_heatmap_'):
            group, methods = {
                'sim_heatmap_2d': ('2D', METHODS_2D),
                'sim_heatmap_20d': ('20D', METHODS_REPRESENTATION),
                'sim_heatmap_default': ('method_default', METHODS_DEFAULT),
            }[key]
            plot_simulation_metric_heatmaps(
                data, args.output_dir, key, group, methods, FIGURE_STEMS[key],
            )

    print(f"Loaded rows: {len(data)}")
    print(f"Datasets: {data['dataset'].nunique()}")
    print(f"Methods: {data['method'].nunique()}")
    print(f"Dimensions: {', '.join(sorted(data['dimension'].unique()))}")
    print(f"Output: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
