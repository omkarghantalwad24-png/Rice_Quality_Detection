"""
DhanyaDrishti AI — Phase 4: Exploratory Data Analysis
======================================================
Generates publication-quality EDA plots comparing Basmati vs Kolam morphology.

Rules:
- Plots are generated from the full 1000-image dataset (all splits).
- Physical mm distributions are restricted to calibrated images (N=918).
- Dimensionless features use the full dataset (N=1000).
- All plots saved to artifacts/phase4/eda_plots/.
- No test-set peeking for model tuning; EDA uses all data as it is descriptive.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend — safe for scripts
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

# Palette
COL_BASMATI = "#E8A838"
COL_KOLAM = "#4A9EBF"
PALETTE = {"Basmati": COL_BASMATI, "Kolam": COL_KOLAM}

FONT_FAMILY = "DejaVu Sans"
plt.rcParams.update({
    "font.family": FONT_FAMILY,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 10,
    "figure.dpi": 150,
})


def _save(fig: plt.Figure, path: Path, dpi: int = 150) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Saved => %s", path)


def _legend_patches() -> List[mpatches.Patch]:
    return [
        mpatches.Patch(color=COL_BASMATI, label="Basmati"),
        mpatches.Patch(color=COL_KOLAM, label="Kolam"),
    ]


# ---------------------------------------------------------------------------
# Plot 1: Distribution overview — key dimensionless features
# ---------------------------------------------------------------------------

def plot_shape_distributions(df: pd.DataFrame, out_dir: Path, dpi: int = 150) -> Path:
    """Violin + box plots for dimensionless shape features (N=1000)."""
    features = [
        ("aspect_ratio", "Aspect Ratio (Major/Minor)"),
        ("circularity", "Circularity (4πA/P²)"),
        ("solidity", "Solidity (A/ConvexHull)"),
        ("oriented_extent", "Oriented Extent"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    fig.patch.set_facecolor("#0F1117")
    fig.suptitle(
        "Shape Feature Distributions — Basmati vs Kolam (N=1,000)",
        fontsize=15, color="white", fontweight="bold", y=1.01
    )

    for ax, (col, label) in zip(axes, features):
        ax.set_facecolor("#1A1D2E")
        for spine in ax.spines.values():
            spine.set_edgecolor("#3A3D52")

        for i, (variety, color) in enumerate(PALETTE.items()):
            data = df[df["variety_label"] == variety][col].dropna().values
            parts = ax.violinplot(
                [data], positions=[i], widths=0.6, showmedians=False, showextrema=False
            )
            for pc in parts["bodies"]:
                pc.set_facecolor(color)
                pc.set_alpha(0.6)
                pc.set_edgecolor("white")
                pc.set_linewidth(0.8)
            # Boxplot overlay
            bp = ax.boxplot(
                [data], positions=[i], widths=0.22, patch_artist=True,
                medianprops=dict(color="white", linewidth=2),
                boxprops=dict(facecolor=color, alpha=0.85),
                whiskerprops=dict(color=color, linewidth=1.2),
                capprops=dict(color=color, linewidth=1.2),
                flierprops=dict(marker=".", markersize=2, color=color, alpha=0.4),
            )

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Basmati", "Kolam"], color="white")
        ax.set_title(label, color="white", fontsize=10)
        ax.tick_params(colors="white")
        ax.yaxis.label.set_color("white")

    plt.tight_layout()
    path = out_dir / "01_shape_distributions.png"
    _save(fig, path, dpi)
    return path


# ---------------------------------------------------------------------------
# Plot 2: Physical dimension scatter — Length vs Width
# ---------------------------------------------------------------------------

def plot_length_width_scatter(df: pd.DataFrame, out_dir: Path, dpi: int = 150) -> Path:
    """Scatter plot of major axis vs minor axis (calibrated images only)."""
    cal = df[df["calibration_status"] == "valid"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor("#0F1117")
    fig.suptitle(
        f"Grain Length vs Width — Calibrated Images (N={len(cal)})",
        fontsize=14, color="white", fontweight="bold"
    )

    # Left: mm scatter
    ax = axes[0]
    ax.set_facecolor("#1A1D2E")
    for spine in ax.spines.values():
        spine.set_edgecolor("#3A3D52")

    for variety, color in PALETTE.items():
        sub = cal[cal["variety_label"] == variety]
        ax.scatter(
            sub["minor_axis_mm"], sub["major_axis_mm"],
            c=color, alpha=0.55, s=18, label=variety, edgecolors="none"
        )

    ax.set_xlabel("Width (mm)", color="white")
    ax.set_ylabel("Length (mm)", color="white")
    ax.set_title("Physical Dimensions (mm)", color="white")
    ax.tick_params(colors="white")
    ax.legend(handles=_legend_patches(), framealpha=0.2, labelcolor="white")

    # Right: aspect ratio histogram
    ax2 = axes[1]
    ax2.set_facecolor("#1A1D2E")
    for spine in ax2.spines.values():
        spine.set_edgecolor("#3A3D52")

    for variety, color in PALETTE.items():
        sub = cal[cal["variety_label"] == variety]["aspect_ratio"].dropna()
        ax2.hist(sub, bins=30, color=color, alpha=0.72, label=variety, edgecolor="none")

    ax2.set_xlabel("Aspect Ratio (L/W)", color="white")
    ax2.set_ylabel("Count", color="white")
    ax2.set_title("Aspect Ratio Distribution", color="white")
    ax2.tick_params(colors="white")
    ax2.legend(handles=_legend_patches(), framealpha=0.2, labelcolor="white")

    plt.tight_layout()
    path = out_dir / "02_length_width_scatter.png"
    _save(fig, path, dpi)
    return path


# ---------------------------------------------------------------------------
# Plot 3: Physical measurement boxplots (calibrated only)
# ---------------------------------------------------------------------------

def plot_physical_boxplots(df: pd.DataFrame, out_dir: Path, dpi: int = 150) -> Path:
    """Side-by-side boxplots for physical mm features."""
    cal = df[df["calibration_status"] == "valid"].copy()

    phys_features = [
        ("major_axis_mm", "Length (mm)"),
        ("minor_axis_mm", "Width (mm)"),
        ("area_mm2", "Area (mm²)"),
        ("perimeter_mm", "Perimeter (mm)"),
        ("equivalent_diameter_mm", "Eq. Diameter (mm)"),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(20, 6))
    fig.patch.set_facecolor("#0F1117")
    fig.suptitle(
        f"Physical Measurement Distributions — Calibrated Images Only (N={len(cal)})",
        fontsize=13, color="white", fontweight="bold", y=1.02
    )

    for ax, (col, label) in zip(axes, phys_features):
        ax.set_facecolor("#1A1D2E")
        for spine in ax.spines.values():
            spine.set_edgecolor("#3A3D52")

        data_by_class = [
            cal[cal["variety_label"] == v][col].dropna().values
            for v in ["Basmati", "Kolam"]
        ]
        bp = ax.boxplot(
            data_by_class,
            patch_artist=True,
            medianprops=dict(color="white", linewidth=2.5),
            whiskerprops=dict(color="#AAAAAA", linewidth=1.2),
            capprops=dict(color="#AAAAAA", linewidth=1.2),
            flierprops=dict(marker=".", markersize=3, alpha=0.4),
            widths=0.5,
        )
        for patch, color in zip(bp["boxes"], [COL_BASMATI, COL_KOLAM]):
            patch.set_facecolor(color)
            patch.set_alpha(0.85)
        for flier, color in zip(bp["fliers"], [COL_BASMATI, COL_KOLAM]):
            flier.set_markerfacecolor(color)

        ax.set_xticklabels(["Basmati", "Kolam"], color="white", fontsize=9)
        ax.set_title(label, color="white", fontsize=10)
        ax.tick_params(colors="white")
        ax.yaxis.label.set_color("white")

    plt.tight_layout()
    path = out_dir / "03_physical_boxplots.png"
    _save(fig, path, dpi)
    return path


# ---------------------------------------------------------------------------
# Plot 4: Correlation heatmap per class
# ---------------------------------------------------------------------------

def plot_correlation_heatmaps(df: pd.DataFrame, out_dir: Path, dpi: int = 150) -> Path:
    """Correlation heatmap of key features, one panel per variety."""
    feature_cols = [
        "aspect_ratio", "circularity", "solidity",
        "oriented_extent", "area_px", "major_axis_px", "minor_axis_px"
    ]
    feature_labels = [
        "Aspect Ratio", "Circularity", "Solidity",
        "Oriented\nExtent", "Area (px)", "Length (px)", "Width (px)"
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor("#0F1117")
    fig.suptitle(
        "Feature Correlation Heatmaps by Variety (N=1,000)",
        fontsize=14, color="white", fontweight="bold"
    )

    for ax, (variety, color) in zip(axes, PALETTE.items()):
        ax.set_facecolor("#1A1D2E")
        sub = df[df["variety_label"] == variety][feature_cols].dropna()
        corr = sub.corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))

        sns.heatmap(
            corr,
            ax=ax,
            mask=mask,
            annot=True,
            fmt=".2f",
            cmap="RdYlGn",
            center=0,
            linewidths=0.5,
            linecolor="#2A2D3E",
            xticklabels=feature_labels,
            yticklabels=feature_labels,
            annot_kws={"size": 8},
            cbar_kws={"shrink": 0.85},
            vmin=-1,
            vmax=1,
        )
        ax.set_title(f"{variety} (N={len(sub)})", color=color, fontsize=12, fontweight="bold")
        ax.tick_params(colors="white", labelsize=8)
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        # Colorbar tick color
        cbar = ax.collections[0].colorbar
        cbar.ax.tick_params(colors="white")

    plt.tight_layout()
    path = out_dir / "04_correlation_heatmaps.png"
    _save(fig, path, dpi)
    return path


# ---------------------------------------------------------------------------
# Plot 5: Pairplot (key features)
# ---------------------------------------------------------------------------

def plot_pairplot(df: pd.DataFrame, out_dir: Path, dpi: int = 150) -> Path:
    """Seaborn pairplot of key shape features, coloured by variety."""
    cols = ["aspect_ratio", "circularity", "solidity", "oriented_extent", "variety_label"]
    sub = df[cols].dropna().copy()

    sns.set_style("dark")
    g = sns.pairplot(
        sub,
        hue="variety_label",
        palette=PALETTE,
        diag_kind="kde",
        plot_kws={"alpha": 0.5, "s": 12, "edgecolor": "none"},
        diag_kws={"fill": True, "alpha": 0.6},
        corner=True,
    )
    g.figure.suptitle(
        "Pairplot: Key Shape Features (N=1,000)",
        y=1.02, fontsize=14, fontweight="bold"
    )
    g.figure.set_facecolor("#0F1117")
    for ax in g.axes.flatten():
        if ax is not None:
            ax.set_facecolor("#1A1D2E")
            for spine in ax.spines.values():
                spine.set_edgecolor("#3A3D52")
            ax.tick_params(colors="white")
            ax.xaxis.label.set_color("white")
            ax.yaxis.label.set_color("white")

    # Legend
    for text in g._legend.get_texts():
        text.set_color("white")
    g._legend.get_frame().set_facecolor("#1A1D2E")
    g._legend.get_frame().set_edgecolor("#3A3D52")

    path = out_dir / "05_pairplot.png"
    g.figure.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="#0F1117")
    plt.close(g.figure)
    logger.info("Saved → %s", path)
    return path


# ---------------------------------------------------------------------------
# Plot 6: Summary statistics table visual
# ---------------------------------------------------------------------------

def plot_stats_table(df: pd.DataFrame, out_dir: Path, dpi: int = 150) -> Path:
    """Render a summary statistics table as a figure."""
    cal = df[df["calibration_status"] == "valid"]

    rows_data = []
    for variety in ["Basmati", "Kolam"]:
        sub = cal[cal["variety_label"] == variety]
        for col, label, unit in [
            ("major_axis_mm", "Length", "mm"),
            ("minor_axis_mm", "Width", "mm"),
            ("aspect_ratio", "Aspect Ratio", "—"),
            ("area_mm2", "Area", "mm²"),
            ("circularity", "Circularity", "—"),
            ("solidity", "Solidity", "—"),
        ]:
            vals = sub[col].dropna()
            rows_data.append({
                "Variety": variety,
                "Feature": f"{label} ({unit})",
                "N": len(vals),
                "Mean ± SD": f"{vals.mean():.3f} ± {vals.std():.3f}",
                "Median [IQR]": f"{vals.median():.3f} [{vals.quantile(0.25):.3f}–{vals.quantile(0.75):.3f}]",
                "Min": f"{vals.min():.3f}",
                "Max": f"{vals.max():.3f}",
            })

    table_df = pd.DataFrame(rows_data)

    fig_h = 0.45 * len(table_df) + 1.5
    fig, ax = plt.subplots(figsize=(16, max(fig_h, 4)))
    fig.patch.set_facecolor("#0F1117")
    ax.set_facecolor("#0F1117")
    ax.axis("off")

    col_labels = table_df.columns.tolist()
    cell_text = table_df.values.tolist()

    row_colors = []
    for r in range(len(table_df)):
        variety = table_df.iloc[r]["Variety"]
        base_color = "#2B2010" if variety == "Basmati" else "#0E2030"
        row_colors.append([base_color] * len(col_labels))

    tbl = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
        cellColours=row_colors,
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.6)

    # Header styling
    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#3A3D52")
        if row == 0:
            cell.set_facecolor("#1A1D2E")
            cell.get_text().set_color("#E8E8E8")
            cell.get_text().set_fontweight("bold")
        else:
            variety_name = table_df.iloc[row - 1]["Variety"]
            cell.get_text().set_color(COL_BASMATI if variety_name == "Basmati" else COL_KOLAM)

    ax.set_title(
        f"Summary Statistics — Calibrated Images (N={len(cal)})",
        color="white", fontsize=13, fontweight="bold", pad=18
    )

    path = out_dir / "06_summary_statistics_table.png"
    _save(fig, path, dpi)
    return path


# ---------------------------------------------------------------------------
# Plot 7: Feature importance proxy — between-class separation (Cohen's d)
# ---------------------------------------------------------------------------

def plot_cohens_d_bar(df: pd.DataFrame, out_dir: Path, dpi: int = 150) -> Path:
    """Bar chart of |Cohen's d| as a proxy for class-separating power per feature."""
    feature_cols = [
        ("aspect_ratio", "Aspect Ratio"),
        ("circularity", "Circularity"),
        ("solidity", "Solidity"),
        ("oriented_extent", "Oriented Extent"),
        ("area_px", "Area (px)"),
        ("major_axis_px", "Length (px)"),
        ("minor_axis_px", "Width (px)"),
        ("perimeter_px", "Perimeter (px)"),
        ("equivalent_diameter_px", "Eq. Diameter (px)"),
    ]

    def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
        pooled_std = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
        return abs(np.mean(a) - np.mean(b)) / (pooled_std + 1e-12)

    results = []
    bas = df[df["variety_label"] == "Basmati"]
    kol = df[df["variety_label"] == "Kolam"]
    for col, label in feature_cols:
        d = cohens_d(bas[col].dropna().values, kol[col].dropna().values)
        results.append((label, d))

    results.sort(key=lambda x: x[1], reverse=True)
    labels, ds = zip(*results)

    colors = [
        "#E8A838" if d > 2.0 else "#4A9EBF" if d > 1.0 else "#7A5F9B"
        for d in ds
    ]

    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor("#0F1117")
    ax.set_facecolor("#1A1D2E")
    for spine in ax.spines.values():
        spine.set_edgecolor("#3A3D52")

    bars = ax.barh(labels, ds, color=colors, edgecolor="#1A1D2E", height=0.6)
    for bar, d in zip(bars, ds):
        ax.text(
            bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
            f"{d:.2f}", va="center", ha="left", color="white", fontsize=9
        )

    ax.axvline(0.2, color="#AAAAAA", linestyle="--", linewidth=0.8, alpha=0.7, label="Small (d=0.2)")
    ax.axvline(0.5, color="#DDDD88", linestyle="--", linewidth=0.8, alpha=0.7, label="Medium (d=0.5)")
    ax.axvline(0.8, color="#AADDAA", linestyle="--", linewidth=0.8, alpha=0.7, label="Large (d=0.8)")

    ax.set_xlabel("|Cohen's d| (class separation)", color="white")
    ax.set_title(
        "Feature Discriminability — |Cohen's d| per Feature (N=1,000)",
        color="white", fontsize=13, fontweight="bold"
    )
    ax.tick_params(colors="white")
    ax.legend(framealpha=0.2, labelcolor="white", facecolor="#1A1D2E")
    ax.invert_yaxis()

    plt.tight_layout()
    path = out_dir / "07_cohens_d_separation.png"
    _save(fig, path, dpi)
    return path


# ---------------------------------------------------------------------------
# Plot 8: Split composition
# ---------------------------------------------------------------------------

def plot_split_composition(df: pd.DataFrame, out_dir: Path, dpi: int = 150) -> Path:
    """Stacked bar chart of train/val/test split composition."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor("#0F1117")
    fig.suptitle("Dataset Split Composition", fontsize=14, color="white", fontweight="bold")

    splits = ["train", "val", "test"]
    split_colors = ["#4A9EBF", "#E8A838", "#B04A8C"]

    # Left: by variety
    ax = axes[0]
    ax.set_facecolor("#1A1D2E")
    for spine in ax.spines.values():
        spine.set_edgecolor("#3A3D52")

    x = np.arange(2)
    bottoms = np.zeros(2)
    varieties = ["Basmati", "Kolam"]
    for split, sc in zip(splits, split_colors):
        counts = [len(df[(df["variety_label"] == v) & (df["split"] == split)]) for v in varieties]
        bars = ax.bar(x, counts, bottom=bottoms, color=sc, label=split.capitalize(), width=0.5)
        for bar, cnt in zip(bars, counts):
            if cnt > 20:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_y() + bar.get_height() / 2,
                    str(cnt), ha="center", va="center", color="white", fontsize=9
                )
        bottoms += np.array(counts)

    ax.set_xticks(x)
    ax.set_xticklabels(varieties, color="white")
    ax.set_ylabel("Image Count", color="white")
    ax.set_title("By Variety × Split", color="white")
    ax.tick_params(colors="white")
    ax.legend(framealpha=0.2, labelcolor="white", facecolor="#1A1D2E")

    # Right: calibration status per split
    ax2 = axes[1]
    ax2.set_facecolor("#1A1D2E")
    for spine in ax2.spines.values():
        spine.set_edgecolor("#3A3D52")

    x2 = np.arange(3)
    cal_counts = [len(df[(df["split"] == s) & (df["calibration_status"] == "valid")]) for s in splits]
    unc_counts = [len(df[(df["split"] == s) & (df["calibration_status"] == "uncertain")]) for s in splits]

    b1 = ax2.bar(x2, cal_counts, color=COL_BASMATI, label="Valid calibration", width=0.5)
    b2 = ax2.bar(x2, unc_counts, bottom=cal_counts, color="#6A4C93", label="Uncertain calibration", width=0.5)
    for bar, cnt in zip(b1, cal_counts):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() / 2,
                 str(cnt), ha="center", va="center", color="white", fontsize=9)
    for bar, cnt, bot in zip(b2, unc_counts, cal_counts):
        if cnt > 0:
            ax2.text(bar.get_x() + bar.get_width() / 2, bot + cnt / 2,
                     str(cnt), ha="center", va="center", color="white", fontsize=9)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([s.capitalize() for s in splits], color="white")
    ax2.set_ylabel("Image Count", color="white")
    ax2.set_title("Calibration Status per Split", color="white")
    ax2.tick_params(colors="white")
    ax2.legend(framealpha=0.2, labelcolor="white", facecolor="#1A1D2E")

    plt.tight_layout()
    path = out_dir / "08_split_composition.png"
    _save(fig, path, dpi)
    return path


# ---------------------------------------------------------------------------
# Plot 9: ML results comparison
# ---------------------------------------------------------------------------

def plot_ml_results(results_list: List[Dict], out_dir: Path, dpi: int = 150) -> Path:
    """
    Grouped bar chart comparing test balanced accuracy across models and feature sets.

    Args:
        results_list: List of result dicts from ml_results.json.
        out_dir: Output directory.
    """
    if not results_list:
        logger.warning("No ML results to plot.")
        return out_dir / "09_ml_comparison.png"

    df_r = pd.DataFrame(results_list)

    model_order = ["KNN", "SVM", "RandomForest"]
    fs_order = df_r["feature_set"].unique().tolist()
    model_colors = {"KNN": "#4A9EBF", "SVM": "#E8A838", "RandomForest": "#B04A8C"}
    model_labels = {"KNN": "KNN", "SVM": "SVM", "RandomForest": "Random Forest"}

    x = np.arange(len(fs_order))
    width = 0.22
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor("#0F1117")
    fig.suptitle(
        "Traditional ML Baseline Results",
        fontsize=15, color="white", fontweight="bold"
    )

    for ax_idx, (metric_key, metric_label) in enumerate([
        ("test_balanced_acc", "Test Balanced Accuracy"),
        ("test_macro_f1", "Test Macro F1"),
    ]):
        ax = axes[ax_idx]
        ax.set_facecolor("#1A1D2E")
        for spine in ax.spines.values():
            spine.set_edgecolor("#3A3D52")

        for i, model in enumerate(model_order):
            vals = []
            for fs in fs_order:
                row = df_r[(df_r["model"] == model) & (df_r["feature_set"] == fs)]
                vals.append(float(row[metric_key].values[0]) if len(row) > 0 else 0.0)

            offset = (i - 1) * width
            bars = ax.bar(
                x + offset, vals, width=width,
                color=model_colors[model], label=model_labels[model],
                edgecolor="#1A1D2E", alpha=0.9
            )
            for bar, val in zip(bars, vals):
                if val > 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.005,
                        f"{val:.3f}", ha="center", va="bottom",
                        color="white", fontsize=7, rotation=45
                    )

        ax.set_xticks(x)
        ax.set_xticklabels(
            [fs.replace("_", "\n") for fs in fs_order],
            color="white", fontsize=8
        )
        ax.set_ylabel(metric_label, color="white")
        ax.set_title(metric_label, color="white", fontsize=11)
        ax.set_ylim(0, 1.08)
        ax.axhline(0.5, color="#AAAAAA", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.tick_params(colors="white")
        ax.legend(framealpha=0.2, labelcolor="white", facecolor="#1A1D2E")

    plt.tight_layout()
    path = out_dir / "09_ml_comparison.png"
    _save(fig, path, dpi)
    return path


# ---------------------------------------------------------------------------
# Plot 10: Confusion matrices for best model per feature set
# ---------------------------------------------------------------------------

def plot_confusion_matrices(results_list: List[Dict], out_dir: Path, dpi: int = 150) -> Path:
    """Confusion matrices for best model in each feature set."""
    if not results_list:
        logger.warning("No ML results for confusion matrices.")
        return out_dir / "10_confusion_matrices.png"

    df_r = pd.DataFrame(results_list)
    # Best model per feature set (by test_balanced_acc)
    best_per_fs = (
        df_r.sort_values("test_balanced_acc", ascending=False)
        .groupby("feature_set")
        .first()
        .reset_index()
    )

    n_panels = len(best_per_fs)
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5))
    if n_panels == 1:
        axes = [axes]
    fig.patch.set_facecolor("#0F1117")
    fig.suptitle(
        "Confusion Matrices — Best Model per Feature Set (Test Split)",
        fontsize=14, color="white", fontweight="bold"
    )

    for ax, (_, row) in zip(axes, best_per_fs.iterrows()):
        cm = np.array(row["test_confusion_matrix"])
        model_name = row["model"]
        fs_name = row["feature_set"]
        bal_acc = row["test_balanced_acc"]

        # Normalise for display (but show raw counts in cells)
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

        ax.set_facecolor("#1A1D2E")
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Basmati", "Kolam"], color="white")
        ax.set_yticklabels(["Basmati", "Kolam"], color="white")
        ax.set_xlabel("Predicted", color="white")
        ax.set_ylabel("True", color="white")
        ax.set_title(
            f"{model_name}\n{fs_name}\nBal.Acc={bal_acc:.3f}",
            color="white", fontsize=9
        )

        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, f"{cm[i, j]}\n({cm_norm[i, j]:.2f})",
                    ha="center", va="center",
                    color="white" if cm_norm[i, j] < 0.6 else "black",
                    fontsize=10, fontweight="bold"
                )

    plt.tight_layout()
    path = out_dir / "10_confusion_matrices.png"
    _save(fig, path, dpi)
    return path


# ---------------------------------------------------------------------------
# Master EDA runner
# ---------------------------------------------------------------------------

class EDARunner:
    """Orchestrates all EDA plots."""

    def __init__(self, df: pd.DataFrame, out_dir: Path, dpi: int = 150):
        self.df = df
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = dpi
        self.generated_plots: List[Path] = []

    def run_all(self) -> List[Path]:
        """Run all EDA plots. Returns list of saved paths."""
        plots = [
            ("Shape distributions", plot_shape_distributions),
            ("Length vs width scatter", plot_length_width_scatter),
            ("Physical boxplots", plot_physical_boxplots),
            ("Correlation heatmaps", plot_correlation_heatmaps),
            ("Pairplot", plot_pairplot),
            ("Stats table", plot_stats_table),
            ("Cohen's d separation", plot_cohens_d_bar),
            ("Split composition", plot_split_composition),
        ]
        for name, fn in plots:
            try:
                logger.info("Generating EDA plot: %s …", name)
                path = fn(self.df, self.out_dir, self.dpi)
                self.generated_plots.append(path)
            except Exception as exc:
                logger.error("EDA plot '%s' failed: %s", name, exc, exc_info=True)

        return self.generated_plots

    def run_ml_plots(self, results_list: List[Dict]) -> List[Path]:
        """Generate post-training ML result plots."""
        ml_plots = []
        for name, fn in [
            ("ML comparison", plot_ml_results),
            ("Confusion matrices", plot_confusion_matrices),
        ]:
            try:
                logger.info("Generating ML plot: %s …", name)
                path = fn(results_list, self.out_dir, self.dpi)
                ml_plots.append(path)
            except Exception as exc:
                logger.error("ML plot '%s' failed: %s", name, exc_info=True)
        return ml_plots
