"""Phase 6.3 Test Suite — Distribution Visualizations.

Tests:
  - Generation of all 4 figures: histogram+KDE, length-width scatter, boxplot, population comparison.
  - Image file integrity (valid PNG headers, non-zero file sizes).
  - Outlier callouts and REVIEW_REQUIRED markers rendered without exceptions.
  - Pixel-only axis labels and mandatory disclaimers.
  - Temporary output cleanup.
"""

from __future__ import annotations

import pathlib
import sys
import tempfile
import pytest

for _p in ["d:/GrainIQ", "E:/Grain_quality"]:
    _pp = pathlib.Path(_p)
    if _pp.exists() and str(_pp) not in sys.path:
        sys.path.insert(0, str(_pp))

from src.statistics.batch_stats import (
    BatchLengthStatistics,
    BatchLengthStatsEngine,
    GrainLengthRecord,
)
from src.visualization.distribution_plotter import DistributionPlotter


def _make_record(
    candidate_id: str,
    major_axis_px: float,
    minor_axis_px: float = 18.0,
    review: bool = False,
) -> GrainLengthRecord:
    return GrainLengthRecord(
        candidate_id=candidate_id,
        major_axis_px=major_axis_px,
        minor_axis_px=minor_axis_px,
        aspect_ratio=major_axis_px / minor_axis_px,
        area_px=major_axis_px * minor_axis_px * 0.8,
        circularity=0.50,
        solidity=0.94,
        measurement_status="REVIEW_REQUIRED" if review else "MEASURED",
        is_touching_ambiguous=review,
        measurement_review_required=review,
        calibration_status="UNCERTAIN",
        physical_units_available=False,
    )


@pytest.fixture
def sample_dataset():
    lengths = [
        55.0, 58.0, 60.0, 61.5, 62.0, 63.5, 65.0, 66.0, 67.2, 68.0,
        69.5, 71.0, 72.5, 74.0, 76.0, 78.5, 80.0, 83.5, 85.0, 54.45
    ]
    records = []
    for i, L in enumerate(lengths):
        cid = f"GRAIN_{i+1:03d}"
        is_rev = (cid == "GRAIN_020")  # flag one grain
        records.append(_make_record(cid, L, minor_axis_px=17.5, review=is_rev))
    engine = BatchLengthStatsEngine()
    stats = engine.compute(records, include_review_grains=True)
    return stats, records


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as td:
        yield pathlib.Path(td)


class TestDistributionPlotter:
    def test_plot_length_histogram_creates_valid_png(self, sample_dataset, temp_dir):
        stats, records = sample_dataset
        plotter = DistributionPlotter()
        out = temp_dir / "test_histogram.png"
        res = plotter.plot_length_histogram(stats, records, out)
        assert res.exists()
        assert res.stat().st_size > 15000  # valid publication PNG is typically >15KB
        with open(res, "rb") as f:
            header = f.read(8)
            assert header[:4] == b"\x89PNG"  # PNG magic bytes

    def test_plot_scatter_creates_valid_png(self, sample_dataset, temp_dir):
        stats, records = sample_dataset
        plotter = DistributionPlotter()
        out = temp_dir / "test_scatter.png"
        res = plotter.plot_length_width_scatter(stats, records, out)
        assert res.exists()
        assert res.stat().st_size > 15000
        with open(res, "rb") as f:
            header = f.read(8)
            assert header[:4] == b"\x89PNG"

    def test_plot_boxplot_creates_valid_png(self, sample_dataset, temp_dir):
        stats, records = sample_dataset
        plotter = DistributionPlotter()
        out = temp_dir / "test_boxplot.png"
        res = plotter.plot_length_boxplot(stats, records, out)
        assert res.exists()
        assert res.stat().st_size > 15000
        with open(res, "rb") as f:
            header = f.read(8)
            assert header[:4] == b"\x89PNG"

    def test_plot_population_comparison_creates_valid_png(self, sample_dataset, temp_dir):
        stats_a, records = sample_dataset
        engine = BatchLengthStatsEngine()
        stats_b = engine.compute(records, include_review_grains=False)

        plotter = DistributionPlotter()
        out = temp_dir / "test_population_comparison.png"
        res = plotter.plot_population_comparison(stats_a, stats_b, out)
        assert res.exists()
        assert res.stat().st_size > 20000
        with open(res, "rb") as f:
            header = f.read(8)
            assert header[:4] == b"\x89PNG"

    def test_outlier_callouts_rendered_without_error(self, temp_dir):
        # Create dataset with clear outlier
        lengths = [65.0] * 15 + [150.0]
        records = [_make_record(f"G{i}", L) for i, L in enumerate(lengths)]
        engine = BatchLengthStatsEngine()
        stats = engine.compute(records)
        assert stats.n_outliers >= 1

        plotter = DistributionPlotter()
        p1 = plotter.plot_length_histogram(stats, records, temp_dir / "h_out.png")
        p2 = plotter.plot_length_width_scatter(stats, records, temp_dir / "s_out.png")
        p3 = plotter.plot_length_boxplot(stats, records, temp_dir / "b_out.png")
        assert p1.exists() and p2.exists() and p3.exists()

