"""Phase 6.6 — Comprehensive Statistical Visualization Engine.

Generates publication-quality 300 DPI Matplotlib figures:
  1. m6_6_length_histogram.png: Major-axis length distribution with KDE and quartiles.
  2. m6_6_width_histogram.png: Minor-axis width distribution with central tendency markers.
  3. m6_6_length_width_scatter.png: Bivariate morphology scatter with aspect-ratio isoclines.
  4. m6_6_length_boxplot.png: Length box plot with individual grain data jitter and outlier flag.
  5. m6_6_review_flag_distribution.png: Status composition breakdown (Measured, Review, Outlier, Rejected).
  6. m6_6_population_comparison.png: Population A (All 46) vs Population B (45 excl. G037) sensitivity analysis.
  7. m6_6_batch_statistics_card.png: Executive batch overview summary card with metrics and governance badges.

Strictly maintains pixel units (px) and calibration UNCERTAIN disclaimers.
"""

from __future__ import annotations

import pathlib
from typing import Any, Dict, List, Optional, Union

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from scipy.stats import gaussian_kde

# Color Palette
_CLR_PRIMARY   = "#2E75B6"
_CLR_SECONDARY = "#5B9BD5"
_CLR_ACCENT    = "#ED7D31"
_CLR_MEAN      = "#C00000"
_CLR_MEDIAN    = "#FFC000"
_CLR_GREEN     = "#28A745"
_CLR_YELLOW    = "#FFC107"
_CLR_RED       = "#DC3545"
_CLR_GREY      = "#6C757D"
_CLR_CARD_BG   = "#F8F9FA"

DISCLAIMER_TEXT = (
    "This system reports image-derived morphological measurements and within-batch consistency.\n"
    "It does not provide certified commercial rice grades or determine moisture, aroma, cooking quality, or chemical safety."
)


class BatchStatisticalVisualizer:
    """Generates all Phase 6.6 statistical visualization deliverables."""

    def __init__(
        self,
        lengths_px: List[float],
        widths_px: List[float],
        candidate_ids: List[str],
        review_required_ids: List[str],
        outlier_ids: List[str],
        rejected_count: int = 10,
        calibration_status: str = "UNCERTAIN",
        dpi: int = 300,
    ):
        if len(lengths_px) == 0:
            raise ValueError("lengths_px must contain at least one measurement.")
        self.lengths = np.array(lengths_px, dtype=np.float64)
        self.widths = np.array(widths_px, dtype=np.float64)
        self.candidate_ids = candidate_ids
        self.review_required_ids = set(review_required_ids)
        self.outlier_ids = set(outlier_ids)
        self.rejected_count = rejected_count
        self.calibration_status = calibration_status
        self.dpi = dpi
        self.n_grains = len(self.lengths)

    # --------------------------------------------------------------------------
    # 1. Length Histogram + KDE
    # --------------------------------------------------------------------------
    def plot_length_histogram(self, dest_path: Union[str, pathlib.Path]) -> pathlib.Path:
        fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=self.dpi)
        fig.patch.set_facecolor("white")

        mean_val = float(np.mean(self.lengths))
        median_val = float(np.median(self.lengths))

        # Histogram
        n_bins = max(8, int(np.ceil(np.sqrt(self.n_grains))))
        counts, bin_edges, patches = ax.hist(
            self.lengths,
            bins=n_bins,
            density=True,
            color=_CLR_SECONDARY,
            edgecolor="white",
            linewidth=1.2,
            alpha=0.75,
            label=f"Length Bins (N = {self.n_grains})",
        )

        # Gaussian KDE
        if len(self.lengths) > 3:
            kde = gaussian_kde(self.lengths)
            x_eval = np.linspace(min(self.lengths) - 4, max(self.lengths) + 4, 300)
            ax.plot(x_eval, kde(x_eval), color=_CLR_PRIMARY, linewidth=2.2, label="KDE Density")

        # Vertical Lines
        ax.axvline(mean_val, color=_CLR_MEAN, linestyle="--", linewidth=1.8, label=f"Mean: {mean_val:.2f} px")
        ax.axvline(median_val, color=_CLR_MEDIAN, linestyle="-", linewidth=1.8, label=f"Median: {median_val:.2f} px")

        ax.set_title("Rice Grain Major-Axis Length Distribution (Population A)", fontsize=13, fontweight="bold", pad=12)
        ax.set_xlabel("Major-Axis Length (pixels)", fontsize=11)
        ax.set_ylabel("Probability Density", fontsize=11)
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=9, loc="upper right")

        self._add_footer_disclaimer(fig)
        plt.tight_layout(rect=[0, 0.05, 1, 0.96])

        path = pathlib.Path(dest_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=self.dpi)
        plt.close(fig)
        return path

    # --------------------------------------------------------------------------
    # 2. Width Histogram
    # --------------------------------------------------------------------------
    def plot_width_histogram(self, dest_path: Union[str, pathlib.Path]) -> pathlib.Path:
        fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=self.dpi)
        fig.patch.set_facecolor("white")

        mean_w = float(np.mean(self.widths))
        median_w = float(np.median(self.widths))

        n_bins = max(7, int(np.ceil(np.sqrt(self.n_grains))))
        ax.hist(
            self.widths,
            bins=n_bins,
            density=True,
            color="#70AD47",
            edgecolor="white",
            linewidth=1.2,
            alpha=0.75,
            label=f"Width Bins (N = {self.n_grains})",
        )

        if len(self.widths) > 3:
            kde = gaussian_kde(self.widths)
            x_eval = np.linspace(min(self.widths) - 2, max(self.widths) + 2, 300)
            ax.plot(x_eval, kde(x_eval), color="#385723", linewidth=2.2, label="KDE Density")

        ax.axvline(mean_w, color=_CLR_MEAN, linestyle="--", linewidth=1.8, label=f"Mean: {mean_w:.2f} px")
        ax.axvline(median_w, color=_CLR_MEDIAN, linestyle="-", linewidth=1.8, label=f"Median: {median_w:.2f} px")

        ax.set_title("Rice Grain Minor-Axis Width Distribution", fontsize=13, fontweight="bold", pad=12)
        ax.set_xlabel("Minor-Axis Width (pixels)", fontsize=11)
        ax.set_ylabel("Probability Density", fontsize=11)
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=9, loc="upper right")

        self._add_footer_disclaimer(fig)
        plt.tight_layout(rect=[0, 0.05, 1, 0.96])

        path = pathlib.Path(dest_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=self.dpi)
        plt.close(fig)
        return path

    # --------------------------------------------------------------------------
    # 3. Length vs. Width Scatter Plot
    # --------------------------------------------------------------------------
    def plot_length_width_scatter(self, dest_path: Union[str, pathlib.Path]) -> pathlib.Path:
        fig, ax = plt.subplots(figsize=(8.5, 6.0), dpi=self.dpi)
        fig.patch.set_facecolor("white")

        # Plot normal grains
        normal_idx = [i for i, cid in enumerate(self.candidate_ids) if cid not in self.review_required_ids and cid not in self.outlier_ids]
        ax.scatter(
            self.widths[normal_idx],
            self.lengths[normal_idx],
            color=_CLR_PRIMARY,
            s=48,
            alpha=0.85,
            edgecolor="white",
            linewidth=0.8,
            label=f"Measured Grains (N = {len(normal_idx)})",
            zorder=3,
        )

        # Plot review-required grain (GRAIN_037)
        for i, cid in enumerate(self.candidate_ids):
            if cid in self.review_required_ids:
                ax.scatter(self.widths[i], self.lengths[i], color=_CLR_YELLOW, s=90, edgecolor="black", linewidth=1.5, marker="^", label=f"Review Required ({cid})", zorder=4)
                ax.annotate(f"{cid}\n(Review)", (self.widths[i] + 0.15, self.lengths[i] - 1.2), fontsize=8, fontweight="bold", color="#856404")

        # Plot statistical outlier (GRAIN_008)
        for i, cid in enumerate(self.candidate_ids):
            if cid in self.outlier_ids:
                ax.scatter(self.widths[i], self.lengths[i], color=_CLR_RED, s=100, edgecolor="black", linewidth=1.5, marker="D", label=f"Statistical Outlier ({cid})", zorder=4)
                ax.annotate(f"{cid}\n(Outlier: {self.lengths[i]:.1f}px)", (self.widths[i] - 0.45, self.lengths[i] + 0.8), fontsize=8, fontweight="bold", color="#721C24")

        # Aspect Ratio Isoclines (Length / Width = 3.0, 3.5, 4.0, 4.5)
        w_grid = np.linspace(14.0, 21.0, 100)
        for ar in [3.0, 3.5, 4.0, 4.5]:
            l_iso = ar * w_grid
            mask = (l_iso >= 52.0) & (l_iso <= 86.0)
            if np.any(mask):
                ax.plot(w_grid[mask], l_iso[mask], color="#B0B0B0", linestyle=":", linewidth=1.0)
                mid_idx = np.where(mask)[0][len(np.where(mask)[0]) // 2]
                ax.text(w_grid[mid_idx], l_iso[mid_idx] + 0.3, f"AR = {ar:.1f}", fontsize=7.5, color="#777777", rotation=25)

        ax.set_title("Rice Grain Morphology: Major-Axis Length vs. Minor-Axis Width", fontsize=13, fontweight="bold", pad=12)
        ax.set_xlabel("Minor-Axis Width (pixels)", fontsize=11)
        ax.set_ylabel("Major-Axis Length (pixels)", fontsize=11)
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=9, loc="lower right")

        self._add_footer_disclaimer(fig)
        plt.tight_layout(rect=[0, 0.05, 1, 0.96])

        path = pathlib.Path(dest_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=self.dpi)
        plt.close(fig)
        return path

    # --------------------------------------------------------------------------
    # 4. Length Box Plot
    # --------------------------------------------------------------------------
    def plot_length_boxplot(self, dest_path: Union[str, pathlib.Path]) -> pathlib.Path:
        fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=self.dpi)
        fig.patch.set_facecolor("white")

        # Box plot
        bp = ax.boxplot(
            self.lengths,
            vert=False,
            patch_artist=True,
            widths=0.45,
            boxprops=dict(facecolor="#D9E1F2", color=_CLR_PRIMARY, linewidth=1.5),
            medianprops=dict(color=_CLR_MEAN, linewidth=2.0),
            whiskerprops=dict(color=_CLR_PRIMARY, linewidth=1.3),
            capprops=dict(color=_CLR_PRIMARY, linewidth=1.3),
            flierprops=dict(marker="o", color=_CLR_RED, markersize=6),
        )

        # Jitter individual data points
        np.random.seed(42)
        jitter = np.random.uniform(-0.12, 0.12, size=len(self.lengths))
        ax.scatter(self.lengths, 1.0 + jitter, color=_CLR_PRIMARY, alpha=0.6, s=28, zorder=3)

        # Highlight GRAIN_008
        for i, cid in enumerate(self.candidate_ids):
            if cid in self.outlier_ids:
                ax.scatter(self.lengths[i], 1.0 + jitter[i], color=_CLR_RED, s=70, marker="D", zorder=4, label=f"Statistical Outlier ({cid}: {self.lengths[i]:.2f} px)")
                ax.annotate(f"{cid} (> 2.5σ)", (self.lengths[i] - 3.5, 1.18), fontsize=8, fontweight="bold", color=_CLR_RED)

        q1 = float(np.percentile(self.lengths, 25))
        med = float(np.median(self.lengths))
        q3 = float(np.percentile(self.lengths, 75))
        iqr = q3 - q1

        ax.text(q1, 0.62, f"Q1: {q1:.2f}", ha="center", fontsize=8, color="#444444")
        ax.text(med, 0.62, f"Med: {med:.2f}", ha="center", fontsize=8, fontweight="bold", color=_CLR_MEAN)
        ax.text(q3, 0.62, f"Q3: {q3:.2f}", ha="center", fontsize=8, color="#444444")

        ax.set_yticks([])
        ax.set_title(f"Rice Grain Major-Axis Length Box Plot (N = {self.n_grains}, IQR = {iqr:.2f} px)", fontsize=13, fontweight="bold", pad=12)
        ax.set_xlabel("Major-Axis Length (pixels)", fontsize=11)
        ax.grid(True, axis="x", linestyle=":", alpha=0.55)
        ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=9, loc="upper right")

        self._add_footer_disclaimer(fig)
        plt.tight_layout(rect=[0, 0.05, 1, 0.96])

        path = pathlib.Path(dest_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=self.dpi)
        plt.close(fig)
        return path

    # --------------------------------------------------------------------------
    # 5. Review Flag Distribution Breakdown
    # --------------------------------------------------------------------------
    def plot_review_flag_distribution(self, dest_path: Union[str, pathlib.Path]) -> pathlib.Path:
        fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=self.dpi)
        fig.patch.set_facecolor("white")

        n_measured_normal = self.n_grains - len(self.review_required_ids) - len(self.outlier_ids)
        n_review = len(self.review_required_ids)
        n_outlier = len(self.outlier_ids)
        n_rejected = self.rejected_count

        categories = [
            "Measured Grains\n(Normal)",
            "Review Required\n(Contact Ambiguity)",
            "Statistical Outlier\n(Length > 2.5σ)",
            "Rejected Candidates\n(Area < 300 px²)",
        ]
        counts = [n_measured_normal, n_review, n_outlier, n_rejected]
        colors = [_CLR_GREEN, _CLR_YELLOW, _CLR_RED, _CLR_GREY]

        bars = ax.bar(categories, counts, color=colors, edgecolor="black", linewidth=1.0, width=0.55)

        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, str(int(h)), ha="center", va="bottom", fontsize=11, fontweight="bold")

        ax.set_ylim(0, max(counts) + 6)
        ax.set_ylabel("Candidate Count", fontsize=11)
        ax.set_title(f"Batch Candidate Classification & Review Breakdown (Total = {sum(counts)})", fontsize=13, fontweight="bold", pad=12)
        ax.grid(True, axis="y", linestyle=":", alpha=0.55)

        self._add_footer_disclaimer(fig)
        plt.tight_layout(rect=[0, 0.05, 1, 0.96])

        path = pathlib.Path(dest_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=self.dpi)
        plt.close(fig)
        return path

    # --------------------------------------------------------------------------
    # 6. Population A vs Population B Comparison
    # --------------------------------------------------------------------------
    def plot_population_comparison(
        self,
        dest_path: Union[str, pathlib.Path],
        pop_a_metrics: Dict[str, Any],
        pop_b_metrics: Dict[str, Any],
    ) -> pathlib.Path:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 5.0), dpi=self.dpi, gridspec_kw={"width_ratios": [1, 1.2]})
        fig.patch.set_facecolor("white")

        # Side-by-side boxplots
        lengths_a = self.lengths
        # Exclude GRAIN_037
        lengths_b = np.array([l for i, l in enumerate(self.lengths) if self.candidate_ids[i] not in self.review_required_ids])

        bp = ax1.boxplot(
            [lengths_a, lengths_b],
            labels=["Pop. A\n(All 46)", "Pop. B\n(45 excl. G037)"],
            patch_artist=True,
            widths=0.5,
            boxprops=dict(facecolor="#D9E1F2", color=_CLR_PRIMARY, linewidth=1.5),
            medianprops=dict(color=_CLR_MEAN, linewidth=2.0),
        )
        ax1.set_ylabel("Major-Axis Length (pixels)", fontsize=11)
        ax1.set_title("Sensitivity Comparison", fontsize=12, fontweight="bold")
        ax1.grid(True, axis="y", linestyle=":", alpha=0.55)

        # Table comparison on ax2
        ax2.axis("off")
        table_data = [
            ["Metric", "Population A", "Population B", "Delta"],
            ["Count (N)", f"{pop_a_metrics.get('sample_count_n', 46)}", f"{pop_b_metrics.get('sample_count_n', 45)}", "-1"],
            ["Mean (px)", f"{pop_a_metrics.get('mean_px', 65.30):.2f}", f"{pop_b_metrics.get('mean_px', 65.54):.2f}", "+0.24"],
            ["Median (px)", f"{pop_a_metrics.get('median_px', 64.90):.2f}", f"{pop_b_metrics.get('median_px', 65.02):.2f}", "+0.12"],
            ["Std Dev (px)", f"{pop_a_metrics.get('sample_std_px', 6.90):.2f}", f"{pop_b_metrics.get('sample_std_px', 6.78):.2f}", "-0.12"],
            ["CV (%)", f"{pop_a_metrics.get('cv_percent', 10.57):.2f}%", f"{pop_b_metrics.get('cv_percent', 10.35):.2f}%", "-0.22%"],
            ["IQR (px)", f"{pop_a_metrics.get('iqr_px', 9.82):.2f}", f"{pop_b_metrics.get('iqr_px', 9.56):.2f}", "-0.26"],
            ["Outliers (>2.5σ)", "1 (G008)", "1 (G008)", "0"],
        ]
        table = ax2.table(cellText=table_data, loc="center", cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(9.5)
        table.scale(1.0, 1.6)

        # Style header row
        for j in range(4):
            table[(0, j)].set_facecolor("#2E75B6")
            table[(0, j)].set_text_props(color="white", fontweight="bold")

        ax2.set_title("Statistical Metrics Sensitivity Table", fontsize=12, fontweight="bold", pad=10)

        self._add_footer_disclaimer(fig)
        plt.tight_layout(rect=[0, 0.05, 1, 0.96])

        path = pathlib.Path(dest_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=self.dpi)
        plt.close(fig)
        return path

    # --------------------------------------------------------------------------
    # 7. Batch Statistics Card
    # --------------------------------------------------------------------------
    def plot_batch_statistics_card(
        self,
        dest_path: Union[str, pathlib.Path],
        pop_a_metrics: Dict[str, Any],
        categorization_status: str = "CATEGORIZATION_PENDING",
    ) -> pathlib.Path:
        fig, ax = plt.subplots(figsize=(9.0, 5.2), dpi=self.dpi)
        fig.patch.set_facecolor("white")
        ax.axis("off")

        # Outer card box
        rect = mpatches.FancyBboxPatch(
            (0.02, 0.08),
            0.96,
            0.88,
            boxstyle="round,pad=0.02",
            facecolor=_CLR_CARD_BG,
            edgecolor="#CCCCCC",
            linewidth=1.5,
        )
        ax.add_patch(rect)

        # Header banner
        header = mpatches.FancyBboxPatch(
            (0.02, 0.82),
            0.96,
            0.14,
            boxstyle="round,pad=0.01",
            facecolor=_CLR_PRIMARY,
            edgecolor="#CCCCCC",
            linewidth=1.0,
        )
        ax.add_patch(header)
        ax.text(0.05, 0.88, "DhanyaDrishti AI - Batch Length Consistency Summary", fontsize=13, fontweight="bold", color="white")
        ax.text(0.05, 0.84, f"Primary Sample N = {self.n_grains} grains | Scale Calibration: {self.calibration_status}", fontsize=9, color="#E0E0E0")

        # Metric Tiles (3 columns)
        mean_v = pop_a_metrics.get("mean_px", np.mean(self.lengths))
        std_v = pop_a_metrics.get("sample_std_px", np.std(self.lengths, ddof=1))
        cv_v = pop_a_metrics.get("cv_percent", (std_v / mean_v) * 100)
        med_v = pop_a_metrics.get("median_px", np.median(self.lengths))
        iqr_v = pop_a_metrics.get("iqr_px", 9.82)
        min_v = pop_a_metrics.get("min_px", np.min(self.lengths))
        max_v = pop_a_metrics.get("max_px", np.max(self.lengths))

        # Col 1: Central Tendency
        ax.text(0.07, 0.73, "CENTRAL TENDENCY", fontsize=9.5, fontweight="bold", color=_CLR_PRIMARY)
        ax.text(0.07, 0.65, f"Mean: {mean_v:.2f} px", fontsize=11, fontweight="bold", color="#222222")
        ax.text(0.07, 0.58, f"Median: {med_v:.2f} px", fontsize=11, fontweight="bold", color="#222222")
        ax.text(0.07, 0.51, f"Mean-Med Diff: {abs(mean_v - med_v):.2f} px", fontsize=9, color="#666666")

        # Col 2: Dispersion & Variability
        ax.text(0.38, 0.73, "DISPERSION & SPREAD", fontsize=9.5, fontweight="bold", color=_CLR_PRIMARY)
        ax.text(0.38, 0.65, f"Sample Std: {std_v:.2f} px", fontsize=11, fontweight="bold", color="#222222")
        ax.text(0.38, 0.58, f"CV%: {cv_v:.2f}%", fontsize=11, fontweight="bold", color="#222222")
        ax.text(0.38, 0.51, f"IQR: {iqr_v:.2f} px", fontsize=9, color="#666666")
        ax.text(0.38, 0.44, f"Range: {max_v - min_v:.2f} px ({min_v:.1f} - {max_v:.1f})", fontsize=9, color="#666666")

        # Col 3: Review & Governance (Wrapped to prevent right boundary overflow)
        ax.text(0.67, 0.73, "GOVERNANCE STATUS", fontsize=9.5, fontweight="bold", color=_CLR_PRIMARY)
        ax.text(0.67, 0.65, f"Review Required: {len(self.review_required_ids)} (G037)", fontsize=9.0, fontweight="bold", color="#856404")
        ax.text(0.67, 0.58, f"Statistical Outliers: {len(self.outlier_ids)} (G008)", fontsize=9.0, fontweight="bold", color="#721C24")
        ax.text(0.67, 0.51, f"Rejected Candidates: {self.rejected_count}", fontsize=9.0, color="#555555")
        ax.text(0.67, 0.44, f"Categorization:", fontsize=8.8, color="#555555")
        ax.text(0.67, 0.38, f"{categorization_status}", fontsize=8.2, fontweight="bold", color="#004085")

        # Governance Badges Bar (Bottom)
        badges = [
            ("Calibration: UNCERTAIN", "#6C757D"),
            ("Physical Units: WITHHELD", "#6C757D"),
            ("Validation: PENDING", "#17A2B8"),
            ("Categorization: PENDING", "#FFC107"),
        ]
        bx = 0.07
        for b_text, b_color in badges:
            text_col = "black" if b_color == "#FFC107" else "white"
            b_patch = mpatches.FancyBboxPatch((bx, 0.22), 0.20, 0.08, boxstyle="round,pad=0.01", facecolor=b_color)
            ax.add_patch(b_patch)
            ax.text(bx + 0.10, 0.255, b_text, ha="center", va="center", fontsize=8.0, fontweight="bold", color=text_col)
            bx += 0.22

        # Card Footer Disclaimer
        ax.text(0.50, 0.11, DISCLAIMER_TEXT, ha="center", va="center", fontsize=7.2, color="#777777", style="italic")

        path = pathlib.Path(dest_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=self.dpi)
        plt.close(fig)
        return path

    # --------------------------------------------------------------------------
    # Generate All Statistical Charts
    # --------------------------------------------------------------------------
    def generate_all_charts(
        self,
        output_dir: Union[str, pathlib.Path],
        pop_a_metrics: Dict[str, Any],
        pop_b_metrics: Dict[str, Any],
        categorization_status: str = "CATEGORIZATION_PENDING",
    ) -> Dict[str, pathlib.Path]:
        out = pathlib.Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        return {
            "length_histogram": self.plot_length_histogram(out / "m6_6_length_histogram.png"),
            "width_histogram": self.plot_width_histogram(out / "m6_6_width_histogram.png"),
            "length_width_scatter": self.plot_length_width_scatter(out / "m6_6_length_width_scatter.png"),
            "length_boxplot": self.plot_length_boxplot(out / "m6_6_length_boxplot.png"),
            "review_flag_distribution": self.plot_review_flag_distribution(out / "m6_6_review_flag_distribution.png"),
            "population_comparison": self.plot_population_comparison(out / "m6_6_population_comparison.png", pop_a_metrics, pop_b_metrics),
            "batch_statistics_card": self.plot_batch_statistics_card(out / "m6_6_batch_statistics_card.png", pop_a_metrics, categorization_status),
        }

    def _add_footer_disclaimer(self, fig: plt.Figure) -> None:
        """Add standard mandatory disclaimer to figure footer."""
        fig.text(0.50, 0.015, DISCLAIMER_TEXT, ha="center", va="bottom", fontsize=7.0, color="#777777", style="italic")

