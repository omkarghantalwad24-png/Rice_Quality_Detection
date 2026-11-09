"""Phase 6.3 — Distribution Plotter.

Generates publication-grade Matplotlib figures:
1. Length histogram with Gaussian KDE overlay and mean/median markers.
2. Length vs. Width scatter diagram with aspect-ratio reference lines.
3. Length box plot with individual data points and outlier callouts.
4. Population comparison (sensitivity analysis) comparing Population A (N=46) vs Population B (N=45).

PIXEL-ONLY: All axes are labelled in pixels (px).
            No mm values are plotted or inferred.

KDE implementation uses scipy.stats.gaussian_kde (NOT seaborn, which is
unavailable in this environment due to a stdlib module shadowing conflict).

All output files are PNG (300 DPI) and written to paths supplied by the caller.
"""

from __future__ import annotations

import os
import pathlib
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe in sandbox
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker
import numpy as np

# scipy KDE — confirmed available (scipy 1.16.3)
from scipy.stats import gaussian_kde

from src.statistics.batch_stats import BatchLengthStatistics, GrainLengthRecord

# ── Colour palette ────────────────────────────────────────────────────────────
_C_BAR        = "#5B9BD5"   # histogram bars
_C_KDE        = "#2E75B6"   # KDE line
_C_MEAN       = "#C00000"   # mean vertical line
_C_MEDIAN     = "#ED7D31"   # median vertical line
_C_OUTLIER    = "#FF0000"   # outlier markers
_C_REVIEW     = "#FFD700"   # review-required markers (gold)
_C_SCATTER    = "#4472C4"   # scatter normal grains
_C_BOX        = "#9DC3E6"   # box fill
_C_GRID       = "#DDDDDD"   # grid lines

DISCLAIMER = (
    "This system reports image-derived morphological measurements and within-batch consistency.\n"
    "It does not provide certified commercial rice grades or determine moisture, aroma,\n"
    "cooking quality, nutritional value or chemical safety."
)

DPI = 300


class DistributionPlotter:
    """Generates Phase 6.3 distribution visualizations from batch statistics."""

    # ── Figure 1: Length Histogram + KDE ──────────────────────────────────────
    def plot_length_histogram(
        self,
        stats: BatchLengthStatistics,
        records: List[GrainLengthRecord],
        output_path: pathlib.Path,
        n_bins: int = 12,
    ) -> pathlib.Path:
        """Histogram of major_axis_px with KDE, mean, median, and outlier markers.

        Args:
            stats:       BatchLengthStatistics from BatchLengthStatsEngine.
            records:     Full list of accepted GrainLengthRecord (for outlier markers).
            output_path: Destination PNG path.
            n_bins:      Number of histogram bins (default 12, auto-adjusted for N<12).

        Returns:
            Resolved output path.
        """
        output_path = pathlib.Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        lengths = np.array(stats.length_values_px)
        n = len(lengths)
        n_bins = min(n_bins, max(5, n // 3))

        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")

        # -- Histogram --
        counts, bin_edges, patches = ax.hist(
            lengths,
            bins=n_bins,
            color=_C_BAR,
            edgecolor="white",
            linewidth=0.8,
            alpha=0.85,
            label=f"Grain count (N={n})",
            zorder=2,
        )

        # -- KDE (on secondary y-axis scaled to probability density) --
        ax2 = ax.twinx()
        if n >= 3:
            kde = gaussian_kde(lengths, bw_method="scott")
            x_kde = np.linspace(lengths.min() - 5, lengths.max() + 5, 400)
            y_kde = kde(x_kde)
            ax2.plot(x_kde, y_kde, color=_C_KDE, linewidth=2.0, label="KDE", zorder=4)
            ax2.set_ylabel("Probability Density", fontsize=10, color=_C_KDE)
            ax2.tick_params(axis="y", labelcolor=_C_KDE)
        else:
            ax2.set_visible(False)

        # -- Mean & Median vertical lines --
        if stats.mean_px is not None:
            ax.axvline(stats.mean_px, color=_C_MEAN, linewidth=1.8, linestyle="--",
                       label=f"Mean = {stats.mean_px:.2f} px", zorder=5)
        if stats.median_px is not None:
            ax.axvline(stats.median_px, color=_C_MEDIAN, linewidth=1.8, linestyle="-.",
                       label=f"Median = {stats.median_px:.2f} px", zorder=5)

        # -- Outlier tick markers on x-axis --
        if stats.outlier_lengths_px:
            ymin_scatter = ax.get_ylim()[1] * 0.02
            ax.scatter(
                stats.outlier_lengths_px,
                [ymin_scatter] * len(stats.outlier_lengths_px),
                marker="v", color=_C_OUTLIER, s=80, zorder=6,
                label=f"Outlier(s) for review (|L−μ|>{stats.outlier_sigma_threshold}σ): "
                      f"{stats.outlier_candidate_ids}",
            )

        # -- ±1σ and ±2σ shaded bands --
        if stats.mean_px is not None and stats.std_px is not None:
            ax.axvspan(stats.mean_px - stats.std_px,
                       stats.mean_px + stats.std_px,
                       alpha=0.06, color=_C_MEAN, label="±1σ", zorder=1)
            ax.axvspan(stats.mean_px - 2 * stats.std_px,
                       stats.mean_px + 2 * stats.std_px,
                       alpha=0.03, color=_C_MEAN, label="±2σ", zorder=1)

        # -- Statistics annotation box --
        if stats.mean_px is not None:
            cv_str = f"{stats.cv_percent:.2f}%" if stats.cv_percent is not None else "N/A"
            std_str = f"{stats.std_px:.2f} px" if stats.std_px is not None else "N/A"
            info = (
                f"N = {n}\n"
                f"Mean = {stats.mean_px:.2f} px\n"
                f"Median = {stats.median_px:.2f} px\n"
                f"Std = {std_str}\n"
                f"CV% = {cv_str}\n"
                f"IQR = {stats.iqr_px:.2f} px\n"
                f"Range = [{stats.min_px:.1f}, {stats.max_px:.1f}] px\n"
                f"Outliers = {stats.n_outliers}"
            )
            ax.text(
                0.98, 0.97, info,
                transform=ax.transAxes,
                fontsize=8.5, verticalalignment="top", horizontalalignment="right",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow",
                          edgecolor="#CCCCCC", alpha=0.95),
                zorder=7,
            )

        # -- Axes & Labels --
        ax.set_xlabel("Major Axis Length (px)", fontsize=12)
        ax.set_ylabel("Grain Count", fontsize=12)
        ax.set_title(
            "DhanyaDrishti AI — Phase 6.3\nBatch Grain Length Distribution (Pixel Units)",
            fontsize=13, fontweight="bold", pad=12,
        )
        ax.grid(axis="y", color=_C_GRID, linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)

        # Combine legends from both axes
        handles1, labels1 = ax.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(
            handles1 + handles2, labels1 + labels2,
            fontsize=8, loc="upper left", framealpha=0.9,
        )

        # -- Disclaimer --
        fig.text(
            0.5, -0.04, DISCLAIMER,
            ha="center", fontsize=6.5, color="#666666",
            style="italic", wrap=True,
        )

        # -- Calibration status note --
        fig.text(
            0.5, -0.08,
            f"Calibration: {stats.calibration_status} | "
            "Physical units withheld — pixel scale unconfirmed",
            ha="center", fontsize=7, color="#888888",
        )

        plt.tight_layout()
        fig.savefig(output_path, dpi=DPI, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return output_path.resolve()

    # ── Figure 2: Length vs. Width Scatter ────────────────────────────────────
    def plot_length_width_scatter(
        self,
        stats: BatchLengthStatistics,
        records: List[GrainLengthRecord],
        output_path: pathlib.Path,
        ar_reference_lines: Tuple[float, ...] = (2.0, 3.0, 4.0, 5.0),
    ) -> pathlib.Path:
        """Length vs. width scatter plot with aspect-ratio iso-lines and outlier callouts.

        Args:
            stats:               BatchLengthStatistics (for outlier IDs).
            records:             Full accepted grain records for (L, W) pairs.
            output_path:         Destination PNG path.
            ar_reference_lines:  Aspect-ratio values to draw as reference diagonals.

        Returns:
            Resolved output path.
        """
        output_path = pathlib.Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        outlier_set = set(stats.outlier_candidate_ids)
        review_set = {r.candidate_id for r in records if r.measurement_review_required}

        fig, ax = plt.subplots(figsize=(10, 7))
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")

        # Classify each point
        normal_L, normal_W = [], []
        outlier_L, outlier_W, outlier_labels = [], [], []
        review_L, review_W, review_labels = [], [], []

        for rec in records:
            L, W = rec.major_axis_px, rec.minor_axis_px
            is_out = rec.candidate_id in outlier_set
            is_rev = rec.candidate_id in review_set
            if is_out:
                outlier_L.append(L); outlier_W.append(W)
                outlier_labels.append(rec.candidate_id)
            elif is_rev:
                review_L.append(L); review_W.append(W)
                review_labels.append(rec.candidate_id)
            else:
                normal_L.append(L); normal_W.append(W)

        # -- Normal grains --
        ax.scatter(normal_L, normal_W, color=_C_SCATTER, s=45, alpha=0.75,
                   edgecolors="white", linewidths=0.5, zorder=3, label="MEASURED")

        # -- Review-required grains --
        if review_L:
            ax.scatter(review_L, review_W, color=_C_REVIEW, s=70, alpha=0.9,
                       edgecolors="#B8860B", linewidths=0.8, marker="D", zorder=5,
                       label="REVIEW_REQUIRED")
            for lbl, lx, lw in zip(review_labels, review_L, review_W):
                ax.annotate(lbl, (lx, lw), textcoords="offset points",
                            xytext=(4, 4), fontsize=6.5, color="#996600")

        # -- Morphological outliers --
        if outlier_L:
            ax.scatter(outlier_L, outlier_W, color=_C_OUTLIER, s=90, alpha=0.95,
                       edgecolors="#800000", linewidths=0.8, marker="^", zorder=6,
                       label=f"Outlier for review (>{stats.outlier_sigma_threshold}σ)")
            for lbl, lx, lw in zip(outlier_labels, outlier_L, outlier_W):
                ax.annotate(lbl, (lx, lw), textcoords="offset points",
                            xytext=(5, -10), fontsize=6.5, color="#800000",
                            fontweight="bold")

        # -- Aspect-ratio reference lines --
        all_L = [r.major_axis_px for r in records]
        x_max = max(all_L) * 1.08 if all_L else 100
        x_line = np.linspace(0, x_max, 200)
        ar_colours = ["#AAAAAA", "#888888", "#555555", "#333333"]
        for ar_val, col in zip(ar_reference_lines, ar_colours):
            y_line = x_line / ar_val
            ax.plot(x_line, y_line, linestyle="--", linewidth=0.9, color=col, alpha=0.55,
                    label=f"AR={ar_val:.1f}", zorder=2)

        # -- Axes --
        ax.set_xlabel("Major Axis Length — L (px)", fontsize=12)
        ax.set_ylabel("Minor Axis Width — W (px)", fontsize=12)
        ax.set_title(
            "DhanyaDrishti AI — Phase 6.3\nGrain Length vs. Width Scatter (Pixel Units)",
            fontsize=13, fontweight="bold", pad=12,
        )
        ax.grid(color=_C_GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.legend(fontsize=8, loc="upper left", framealpha=0.9)

        # -- Disclaimer & calibration note --
        fig.text(0.5, -0.04, DISCLAIMER,
                 ha="center", fontsize=6.5, color="#666666", style="italic")
        fig.text(
            0.5, -0.08,
            f"Calibration: {stats.calibration_status} | Physical units withheld",
            ha="center", fontsize=7, color="#888888",
        )

        plt.tight_layout()
        fig.savefig(output_path, dpi=DPI, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return output_path.resolve()

    # ── Figure 3: Box Plot ─────────────────────────────────────────────────────
    def plot_length_boxplot(
        self,
        stats: BatchLengthStatistics,
        records: List[GrainLengthRecord],
        output_path: pathlib.Path,
    ) -> pathlib.Path:
        """Box plot with individual jittered points and outlier callouts.

        Args:
            stats:       BatchLengthStatistics.
            records:     Full accepted grain records.
            output_path: Destination PNG path.

        Returns:
            Resolved output path.
        """
        output_path = pathlib.Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        lengths = np.array(stats.length_values_px)
        outlier_set = set(stats.outlier_candidate_ids)
        review_set = {r.candidate_id for r in records if r.measurement_review_required}

        fig, ax = plt.subplots(figsize=(7, 8))
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")

        # -- Box plot (whiskers = 1.5×IQR) --
        bp = ax.boxplot(
            lengths,
            orientation="vertical",
            patch_artist=True,
            widths=0.4,
            showfliers=False,   # manual outlier rendering below
            medianprops=dict(color=_C_MEDIAN, linewidth=2.0),
            whiskerprops=dict(color="#555555", linewidth=1.2),
            capprops=dict(color="#555555", linewidth=1.2),
            boxprops=dict(facecolor=_C_BOX, color="#555555", linewidth=1.2),
            zorder=3,
        )

        # -- Jittered individual points --
        rng = np.random.default_rng(seed=42)  # deterministic jitter
        n = len(lengths)
        jitter = rng.uniform(-0.12, 0.12, size=n)

        for rec, j in zip(records, jitter):
            L = rec.major_axis_px
            is_out = rec.candidate_id in outlier_set
            is_rev = rec.candidate_id in review_set
            if is_out:
                ax.scatter(1 + j, L, color=_C_OUTLIER, s=70, zorder=6,
                           edgecolors="#800000", linewidths=0.8, marker="^")
                ax.annotate(
                    rec.candidate_id,
                    (1 + j, L),
                    textcoords="offset points",
                    xytext=(10, 0), fontsize=6.5, color="#800000", fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color="#800000", lw=0.5),
                )
            elif is_rev:
                ax.scatter(1 + j, L, color=_C_REVIEW, s=60, zorder=5,
                           edgecolors="#B8860B", linewidths=0.8, marker="D")
                ax.annotate(
                    rec.candidate_id,
                    (1 + j, L),
                    textcoords="offset points",
                    xytext=(10, 0), fontsize=6.5, color="#996600",
                    arrowprops=dict(arrowstyle="-", color="#B8860B", lw=0.5),
                )
            else:
                ax.scatter(1 + j, L, color=_C_SCATTER, s=28, alpha=0.65,
                           edgecolors="white", linewidths=0.4, zorder=4)

        # -- Mean marker --
        if stats.mean_px is not None:
            ax.scatter([1], [stats.mean_px], marker="D", color=_C_MEAN,
                       s=60, zorder=7, label=f"Mean = {stats.mean_px:.2f} px")

        # -- Percentile annotations --
        if stats.q1_px is not None:
            for pct_val, pct_lbl in [
                (stats.q1_px, "Q1"), (stats.median_px, "Median"), (stats.q3_px, "Q3"),
                (stats.p5_px, "P5"), (stats.p95_px, "P95"),
            ]:
                if pct_val is not None:
                    ax.text(1.28, pct_val, f"{pct_lbl}={pct_val:.1f}", fontsize=7,
                            va="center", color="#444444")

        # -- Stat box --
        if stats.mean_px is not None:
            cv_str = f"{stats.cv_percent:.2f}%" if stats.cv_percent is not None else "N/A"
            std_str = f"{stats.std_px:.2f} px" if stats.std_px is not None else "N/A"
            info = (
                f"N = {stats.n_included_in_stats}\n"
                f"Mean  = {stats.mean_px:.2f} px\n"
                f"Std   = {std_str}\n"
                f"CV%   = {cv_str}\n"
                f"IQR   = {stats.iqr_px:.2f} px\n"
                f"Outliers = {stats.n_outliers}"
            )
            ax.text(
                0.02, 0.98, info,
                transform=ax.transAxes, fontsize=8.5,
                verticalalignment="top",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow",
                          edgecolor="#CCCCCC", alpha=0.95),
                zorder=8,
            )

        # -- Legend --
        legend_handles = [
            mpatches.Patch(color=_C_SCATTER, label="MEASURED"),
            mpatches.Patch(color=_C_REVIEW, label="REVIEW_REQUIRED"),
            mpatches.Patch(color=_C_OUTLIER, label=f"Outlier for review (>{stats.outlier_sigma_threshold}σ)"),
            mpatches.Patch(color=_C_MEAN, label="Mean"),
        ]
        ax.legend(handles=legend_handles, fontsize=8, loc="lower right", framealpha=0.9)

        # -- Axes --
        ax.set_xticks([])
        ax.set_ylabel("Major Axis Length (px)", fontsize=12)
        ax.set_title(
            "DhanyaDrishti AI — Phase 6.3\nGrain Length Box Plot (Pixel Units)",
            fontsize=13, fontweight="bold", pad=12,
        )
        ax.grid(axis="y", color=_C_GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)

        # -- Disclaimer --
        fig.text(0.5, -0.04, DISCLAIMER,
                 ha="center", fontsize=6.5, color="#666666", style="italic")
        fig.text(
            0.5, -0.08,
            f"Calibration: {stats.calibration_status} | Physical units withheld",
            ha="center", fontsize=7, color="#888888",
        )

        plt.tight_layout()
        fig.savefig(output_path, dpi=DPI, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return output_path.resolve()

    # ── Figure 4: Population Comparison (Sensitivity Analysis) ─────────────────
    def plot_population_comparison(
        self,
        stats_a: BatchLengthStatistics,
        stats_b: BatchLengthStatistics,
        output_path: pathlib.Path,
        n_bins: int = 12,
    ) -> pathlib.Path:
        """Compare Population A (all 46 grains) vs Population B (45 grains, excl. GRAIN_037).

        Clearly highlights that Population B is a sensitivity analysis subset,
        NOT an independent dataset.
        """
        output_path = pathlib.Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        lengths_a = np.array(stats_a.length_values_px)
        lengths_b = np.array(stats_b.length_values_px)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
        fig.patch.set_facecolor("white")
        ax1.set_facecolor("white")
        ax2.set_facecolor("white")

        # Common binning
        x_min = min(lengths_a.min(), lengths_b.min()) - 2.0
        x_max = max(lengths_a.max(), lengths_b.max()) + 2.0
        bin_edges = np.linspace(x_min, x_max, n_bins + 1)

        # -- Top Panel: Population A (Primary Batch) --
        ax1.hist(
            lengths_a,
            bins=bin_edges,
            color=_C_BAR,
            edgecolor="white",
            linewidth=0.8,
            alpha=0.85,
            label=f"Population A: All Eligible Grains (N={len(lengths_a)})",
            zorder=2,
        )
        x_eval = np.linspace(x_min, x_max, 400)
        if len(lengths_a) >= 3:
            kde_a = gaussian_kde(lengths_a, bw_method="scott")
            ax1_twin = ax1.twinx()
            ax1_twin.plot(x_eval, kde_a(x_eval), color=_C_KDE, linewidth=2.0, label="KDE (Density)", zorder=4)
            ax1_twin.set_ylabel("Probability Density", fontsize=9.5, color=_C_KDE)
            ax1_twin.tick_params(axis="y", labelcolor=_C_KDE)

        if stats_a.mean_px is not None:
            ax1.axvline(stats_a.mean_px, color=_C_MEAN, linewidth=1.8, linestyle="--",
                        label=f"Mean = {stats_a.mean_px:.2f} px")
        if stats_a.median_px is not None:
            ax1.axvline(stats_a.median_px, color=_C_MEDIAN, linewidth=1.8, linestyle="-.",
                        label=f"Median = {stats_a.median_px:.2f} px")

        ax1.set_ylabel("Grain Count", fontsize=11)
        ax1.set_title(
            "Population A: Primary Batch (All 46 Eligible Accepted Grains — Includes GRAIN_037)",
            fontsize=11.5, fontweight="bold", pad=8, loc="left",
        )
        ax1.grid(axis="y", color=_C_GRID, linewidth=0.5, zorder=0)
        ax1.set_axisbelow(True)

        info_a = (
            f"Population A (Primary)\n"
            f"N = {stats_a.n_included_in_stats}\n"
            f"Mean = {stats_a.mean_px:.2f} px\n"
            f"Median = {stats_a.median_px:.2f} px\n"
            f"Std = {stats_a.std_px:.2f} px\n"
            f"CV% = {stats_a.cv_percent:.2f}%\n"
            f"IQR = {stats_a.iqr_px:.2f} px\n"
            f"Outliers = {stats_a.n_outliers} ({stats_a.outlier_candidate_ids})"
        )
        ax1.text(
            0.98, 0.95, info_a,
            transform=ax1.transAxes, fontsize=8.0,
            verticalalignment="top", horizontalalignment="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#EBF1F5", edgecolor="#B0C4DE", alpha=0.95),
            zorder=8,
        )
        h1, l1 = ax1.get_legend_handles_labels()
        if len(lengths_a) >= 3:
            h1_t, l1_t = ax1_twin.get_legend_handles_labels()
            h1 += h1_t
            l1 += l1_t
        ax1.legend(h1, l1, fontsize=8, loc="upper left", framealpha=0.9)

        # -- Bottom Panel: Population B (Sensitivity Baseline) --
        _C_BAR_B = "#70AD47"  # soft green
        _C_KDE_B = "#385723"  # dark green
        ax2.hist(
            lengths_b,
            bins=bin_edges,
            color=_C_BAR_B,
            edgecolor="white",
            linewidth=0.8,
            alpha=0.85,
            label=f"Population B: Sensitivity Baseline (N={len(lengths_b)})",
            zorder=2,
        )
        if len(lengths_b) >= 3:
            kde_b = gaussian_kde(lengths_b, bw_method="scott")
            ax2_twin = ax2.twinx()
            ax2_twin.plot(x_eval, kde_b(x_eval), color=_C_KDE_B, linewidth=2.0, label="KDE (Density)", zorder=4)
            ax2_twin.set_ylabel("Probability Density", fontsize=9.5, color=_C_KDE_B)
            ax2_twin.tick_params(axis="y", labelcolor=_C_KDE_B)

        if stats_b.mean_px is not None:
            ax2.axvline(stats_b.mean_px, color=_C_MEAN, linewidth=1.8, linestyle="--",
                        label=f"Mean = {stats_b.mean_px:.2f} px")
        if stats_b.median_px is not None:
            ax2.axvline(stats_b.median_px, color=_C_MEDIAN, linewidth=1.8, linestyle="-.",
                        label=f"Median = {stats_b.median_px:.2f} px")

        ax2.set_xlabel("Major Axis Length — L (px)", fontsize=11.5)
        ax2.set_ylabel("Grain Count", fontsize=11)
        ax2.set_title(
            "Population B: Sensitivity Baseline (45 Grains — Excludes REVIEW_REQUIRED GRAIN_037)",
            fontsize=11.5, fontweight="bold", pad=8, loc="left",
        )
        ax2.grid(axis="y", color=_C_GRID, linewidth=0.5, zorder=0)
        ax2.set_axisbelow(True)

        delta_mean = stats_a.mean_px - stats_b.mean_px
        delta_std = stats_a.std_px - stats_b.std_px
        delta_cv = stats_a.cv_percent - stats_b.cv_percent
        info_b = (
            f"Population B (Sensitivity)\n"
            f"N = {stats_b.n_included_in_stats} (Excl. GRAIN_037)\n"
            f"Mean = {stats_b.mean_px:.2f} px (diff={delta_mean:+.2f} px)\n"
            f"Median = {stats_b.median_px:.2f} px\n"
            f"Std = {stats_b.std_px:.2f} px (diff={delta_std:+.2f} px)\n"
            f"CV% = {stats_b.cv_percent:.2f}% (diff={delta_cv:+.2f}%)\n"
            f"IQR = {stats_b.iqr_px:.2f} px\n"
            f"Outliers = {stats_b.n_outliers} ({stats_b.outlier_candidate_ids})"
        )
        ax2.text(
            0.98, 0.95, info_b,
            transform=ax2.transAxes, fontsize=8.0,
            verticalalignment="top", horizontalalignment="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#EAF2E8", edgecolor="#A3C293", alpha=0.95),
            zorder=8,
        )
        h2, l2 = ax2.get_legend_handles_labels()
        if len(lengths_b) >= 3:
            h2_t, l2_t = ax2_twin.get_legend_handles_labels()
            h2 += h2_t
            l2 += l2_t
        ax2.legend(h2, l2, fontsize=8, loc="upper left", framealpha=0.9)

        # Main Title & Subtitle banner
        fig.suptitle(
            "DhanyaDrishti AI — Phase 6.3: Batch Length Sensitivity Analysis (Pixel Units)\n"
            "CRITICAL NOTE: Population B is a sensitivity analysis subset of Population A, NOT an independent dataset.",
            fontsize=12, fontweight="bold", y=0.98,
        )

        # -- Disclaimer & Calibration status --
        fig.text(0.5, -0.01, DISCLAIMER,
                 ha="center", fontsize=6.5, color="#666666", style="italic")
        fig.text(
            0.5, -0.035,
            f"Calibration: {stats_a.calibration_status} | Physical units withheld — pixel scale unconfirmed | No commercial quality grading",
            ha="center", fontsize=7, color="#888888",
        )

        plt.tight_layout(rect=[0, 0.03, 1, 0.94])
        fig.savefig(output_path, dpi=DPI, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return output_path.resolve()
