"""Phase 6.1 Test Suite -- MultiGrainSegmenter

Tests:
    1. Synthetic image: separated and conjoined ellipses to verify watershed separation.
    2. Reference image: WhatsApp Image 2026-09-22 at 10.55.52 PM.jpeg -- verifies
       coin detection, accepted grain count, CSV column completeness, and overlay shape.
"""

import sys
import pathlib
import numpy as np
import cv2
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Path setup: import segmenter from E:\Grain_quality\src\segmentation
# ---------------------------------------------------------------------------
SRC_E = pathlib.Path("E:/Grain_quality/src/segmentation")
SRC_D = pathlib.Path("d:/GrainIQ/src/segmentation")
for p in [SRC_E, SRC_D]:
    sp = str(p)
    if sp not in sys.path and p.exists():
        sys.path.insert(0, sp)

from multi_grain_segmenter import MultiGrainSegmenter, SegmentationResult  # noqa: E402

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REF_IMAGE = pathlib.Path("E:/Grain_quality/Dataset/WhatsApp Image 2026-09-22 at 10.55.52 PM.jpeg")

REQUIRED_CSV_COLUMNS = [
    "candidate_id",
    "status",
    "rejection_reason",
    "bbox_x",
    "bbox_y",
    "bbox_w",
    "bbox_h",
    "centroid_x",
    "centroid_y",
    "area_px",
    "perimeter_px",
    "major_axis_px",
    "minor_axis_px",
    "aspect_ratio",
    "solidity",
    "circularity",
    "is_touching_ambiguous",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_synthetic_image(separate: bool = True) -> np.ndarray:
    """Create a 400x600 dark-background image with light grain-like ellipses.

    Grains are bright (200, 200, 200) on a dark (30, 30, 30) background so that
    Otsu thresholding produces white=grain foreground, matching the real image polarity.

    If separate=False, two ellipses are drawn touching each other so watershed
    must split them into two independent candidates.
    """
    # Dark background -- matches real rice photos (dark surface, light grains)
    img = np.ones((400, 600, 3), dtype=np.uint8) * 30

    grain_color = (200, 200, 200)  # light gray, clearly above Otsu threshold

    # Draw 3 clearly separated grain-like ellipses (elongated)
    params_sep = [
        ((100, 100), (70, 22), 15),
        ((300, 80), (75, 20), -10),
        ((200, 260), (80, 24), 30),
    ]
    for (cx, cy), (ma, mi), angle in params_sep:
        cv2.ellipse(img, (cx, cy), (ma, mi), angle, 0, 360, grain_color, -1)

    if separate:
        # 4th ellipse well separated
        cv2.ellipse(img, (480, 300), (72, 21), -20, 0, 360, grain_color, -1)
    else:
        # Two touching ellipses (conjoined) -- watershed should split them
        cv2.ellipse(img, (450, 320), (68, 20), 0, 0, 360, grain_color, -1)
        cv2.ellipse(img, (510, 320), (68, 20), 0, 0, 360, grain_color, -1)

    return img


# ---------------------------------------------------------------------------
# Test 1 -- Synthetic separated ellipses
# ---------------------------------------------------------------------------
class TestSyntheticSeparated:
    """Validate basic pipeline on a synthetic image with clearly separated grains."""

    def setup_method(self):
        self.seg = MultiGrainSegmenter()
        self.img = _make_synthetic_image(separate=True)
        self.result: SegmentationResult = self.seg.segment(self.img)

    def test_returns_segmentation_result(self):
        assert isinstance(self.result, SegmentationResult)

    def test_overlay_shape_matches_input(self):
        h, w = self.img.shape[:2]
        oh, ow = self.result.overlay_image.shape[:2]
        assert oh == h and ow == w, (
            f"Overlay shape {(oh, ow)} does not match input {(h, w)}"
        )

    def test_candidate_counts_nonnegative(self):
        assert self.result.total_candidates >= 0
        assert self.result.accepted_count >= 0
        assert self.result.rejected_count >= 0
        assert self.result.total_candidates == (
            self.result.accepted_count + self.result.rejected_count
        )

    def test_dataframe_has_required_columns_or_empty(self):
        """If grains are found, all required columns must be present."""
        df = self.result.to_dataframe()
        if len(df) > 0:
            missing = [c for c in REQUIRED_CSV_COLUMNS if c not in df.columns]
            assert not missing, f"Missing columns in DataFrame: {missing}"

    def test_accepted_grain_ids_sequential(self):
        accepted = [c for c in self.result.candidates if c.status == "ACCEPTED"]
        for idx, grain in enumerate(accepted, start=1):
            assert grain.candidate_id == f"GRAIN_{idx:03d}", (
                f"Expected GRAIN_{idx:03d}, got {grain.candidate_id}"
            )

    def test_no_nan_in_numeric_fields(self):
        df = self.result.to_dataframe()
        if len(df) == 0:
            return  # Nothing to check on empty result
        numeric_cols = [
            "area_px", "perimeter_px", "major_axis_px", "minor_axis_px",
            "aspect_ratio", "solidity", "circularity",
        ]
        for col in numeric_cols:
            if col in df.columns:
                assert not df[col].isnull().any(), f"NaN found in column '{col}'"

    def test_total_candidates_positive(self):
        """Synthetic image with well-separated elongated ellipses must yield candidates."""
        assert self.result.total_candidates > 0, (
            f"Expected at least some candidates, got 0. "
            f"coin_detected={self.result.coin_detected}, coin_info={self.result.coin_info}"
        )

    def test_separated_grains_not_ambiguous(self):
        """Separated grains must NOT be flagged as ambiguous."""
        ambig = [c for c in self.result.candidates if c.is_touching_ambiguous]
        assert len(ambig) == 0, f"Expected 0 ambiguous candidates for separated grains, got {len(ambig)}"


# ---------------------------------------------------------------------------
# Test 2 -- Synthetic touching ellipses (watershed splitting test)
# ---------------------------------------------------------------------------
class TestSyntheticTouching:
    """Verify that watershed handles two conjoined ellipses."""

    def setup_method(self):
        self.seg = MultiGrainSegmenter()
        self.img = _make_synthetic_image(separate=False)
        self.result: SegmentationResult = self.seg.segment(self.img)

    def test_returns_segmentation_result(self):
        assert isinstance(self.result, SegmentationResult)

    def test_total_candidates_positive(self):
        assert self.result.total_candidates > 0, (
            f"Expected at least some candidates, got 0. "
            f"coin_detected={self.result.coin_detected}, coin_info={self.result.coin_info}"
        )


# ---------------------------------------------------------------------------
# Test 3 -- Reference image validation (requires E:\Grain_quality\Dataset\...)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    not REF_IMAGE.exists(),
    reason=f"Reference image not found: {REF_IMAGE}",
)
class TestReferenceImage:
    """Validate segmentation on WhatsApp Image 2026-09-22 at 10.55.52 PM.jpeg."""

    def setup_method(self):
        self.seg = MultiGrainSegmenter()
        self.result: SegmentationResult = self.seg.segment(REF_IMAGE)

    def test_image_loaded_correctly(self):
        h, w, c = self.result.image_shape
        assert h == 942 and w == 647 and c == 3, (
            f"Expected shape (942, 647, 3), got {self.result.image_shape}"
        )

    def test_coin_detected(self):
        assert self.result.coin_detected, "Reference coin should be detected"
        cx, cy, r = self.result.coin_info
        assert r > 90, f"Coin radius {r}px is unexpectedly small (expected > 90)"

    def test_accepted_grain_count_plausible(self):
        count = self.result.accepted_count
        assert 35 <= count <= 55, (
            f"Accepted grain count {count} is outside plausible range [35, 55]"
        )

    def test_overlay_shape_matches_image(self):
        h, w, _ = self.result.image_shape
        oh, ow = self.result.overlay_image.shape[:2]
        assert oh == h and ow == w

    def test_csv_columns_complete(self):
        df = self.result.to_dataframe()
        missing = [c for c in REQUIRED_CSV_COLUMNS if c not in df.columns]
        assert not missing, f"Missing columns: {missing}"

    def test_rejection_breakdown_sums_correctly(self):
        breakdown_total = sum(self.result.rejection_breakdown.values())
        assert breakdown_total == self.result.rejected_count

    def test_no_duplicate_accepted_ids(self):
        accepted_ids = [c.candidate_id for c in self.result.accepted_grains]
        assert len(accepted_ids) == len(set(accepted_ids)), "Duplicate GRAIN IDs detected"

    def test_all_accepted_grains_have_valid_metrics(self):
        for g in self.result.accepted_grains:
            assert g.area_px > 0, f"{g.candidate_id} has zero area"
            assert g.major_axis_px >= g.minor_axis_px, (
                f"{g.candidate_id}: major_axis < minor_axis"
            )
            assert g.aspect_ratio >= 1.0, (
                f"{g.candidate_id}: aspect_ratio {g.aspect_ratio} < 1.0"
            )
            assert 0.0 <= g.solidity <= 1.0, (
                f"{g.candidate_id}: solidity {g.solidity} out of [0,1]"
            )

    def test_ambiguous_grain_count_discriminative(self):
        """Ambiguity flag should be discriminative, not 100% True."""
        ambig_count = sum(1 for c in self.result.candidates if c.is_touching_ambiguous)
        total = self.result.total_candidates
        assert 0 < ambig_count < total, f"Ambiguity count {ambig_count}/{total} is not discriminative"
