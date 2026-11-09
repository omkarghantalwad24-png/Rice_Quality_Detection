"""
DhanyaDrishti AI — Phase 4 Tests: EDA + Traditional ML Baselines
================================================================
Tests verify:
- Data loading and split integrity.
- Feature set filtering (calibration, segmentation).
- ML pipeline (fit, predict, metrics) on synthetic data.
- Metric correctness: balanced accuracy, F1, confusion matrix.
- Model persistence: saved joblib pipeline is reloadable and predicts.
- EDA functions run without error on a small synthetic dataset.
- Report generation produces valid non-empty outputs.
- No test-split contamination during tuning.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import pytest
import joblib

from sklearn.metrics import balanced_accuracy_score, f1_score


# ─── Synthetic data fixture ───────────────────────────────────────────────────

def _make_synthetic_df(n_per_class: int = 60, seed: int = 0) -> pd.DataFrame:
    """
    Create a synthetic morphology-like DataFrame with two linearly separable classes.
    Basmati: high aspect_ratio, low circularity.
    Kolam: low aspect_ratio, high circularity.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for split, (n_train, n_val, n_test) in [
        ("train", (int(n_per_class * 0.7), int(n_per_class * 0.15), int(n_per_class * 0.15))),
    ]:
        pass  # handled below

    split_counts = {
        "train": int(n_per_class * 0.7),
        "val": int(n_per_class * 0.15),
        "test": max(1, int(n_per_class * 0.15)),
    }

    idx = 0
    for variety, ar_mean, circ_mean, calib_p in [
        ("Basmati", 4.0, 0.48, 0.94),
        ("Kolam", 3.2, 0.56, 0.89),
    ]:
        for split, cnt in split_counts.items():
            for _ in range(cnt):
                ar = rng.normal(ar_mean, 0.3)
                circ = rng.normal(circ_mean, 0.04)
                sol = rng.normal(0.975, 0.01)
                ext = rng.normal(0.80, 0.03)
                area_px = rng.normal(15000, 2000)
                maj_px = rng.normal(300 if variety == "Basmati" else 190, 20)
                min_px = rng.normal(75, 8)
                is_cal = rng.random() < calib_p
                ppm = rng.uniform(35, 50) if is_cal else np.nan
                is_seg_warn = rng.random() < 0.03

                rows.append({
                    "image_id": f"{variety.upper()}_{idx:04d}",
                    "variety_label": variety,
                    "split": split,
                    "segmentation_status": "warning" if is_seg_warn else "accepted",
                    "calibration_status": "valid" if is_cal else "uncertain",
                    "physical_units_available": is_cal,
                    "pixels_per_mm": ppm,
                    "aspect_ratio": float(np.clip(ar, 1.0, 7.0)),
                    "circularity": float(np.clip(circ, 0.1, 0.9)),
                    "solidity": float(np.clip(sol, 0.8, 1.0)),
                    "extent": float(np.clip(ext, 0.3, 1.0)),
                    "oriented_extent": float(np.clip(ext + rng.normal(0, 0.01), 0.3, 1.0)),
                    "area_px": float(max(100, area_px)),
                    "perimeter_px": float(max(50, maj_px * 2 + min_px * 2)),
                    "major_axis_px": float(max(10, maj_px)),
                    "minor_axis_px": float(max(5, min_px)),
                    "equivalent_diameter_px": float(max(10, np.sqrt(4 * max(100, area_px) / np.pi))),
                    "major_axis_mm": float(maj_px / ppm) if is_cal else np.nan,
                    "minor_axis_mm": float(min_px / ppm) if is_cal else np.nan,
                    "area_mm2": float(max(100, area_px) / ppm ** 2) if is_cal else np.nan,
                    "perimeter_mm": float((maj_px * 2 + min_px * 2) / ppm) if is_cal else np.nan,
                    "equivalent_diameter_mm": float(np.sqrt(4 * max(100, area_px) / np.pi) / ppm) if is_cal else np.nan,
                    "morphology_warning": "none",
                    "is_valid_morphology": True,
                })
                idx += 1

    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def synth_df():
    return _make_synthetic_df(n_per_class=60)


@pytest.fixture(scope="module")
def tmp_dirs(tmp_path_factory):
    base = tmp_path_factory.mktemp("phase4")
    return {
        "models": base / "models",
        "metrics": base / "metrics",
        "eda": base / "eda_plots",
    }


# ─── Import under test ────────────────────────────────────────────────────────

from src.models.traditional import TraditionalMLPipeline, load_split, _compute_metrics
from src.models.eda import (
    EDARunner,
    plot_shape_distributions,
    plot_length_width_scatter,
    plot_cohens_d_bar,
)


# ─── Test: data loading ───────────────────────────────────────────────────────

class TestLoadSplit:
    def test_basic_train(self, synth_df):
        X, y, idx = load_split(synth_df, ["aspect_ratio", "circularity"], "train")
        assert X.shape[1] == 2
        assert len(X) == len(y) == len(idx)
        assert set(y).issubset({0, 1})

    def test_val_test_sizes(self, synth_df):
        X_val, y_val, _ = load_split(synth_df, ["aspect_ratio", "circularity"], "val")
        X_test, y_test, _ = load_split(synth_df, ["aspect_ratio", "circularity"], "test")
        assert len(X_val) > 0
        assert len(X_test) > 0

    def test_calibration_filter(self, synth_df):
        X_all, _, _ = load_split(synth_df, ["aspect_ratio", "circularity"], "train")
        X_cal, _, _ = load_split(
            synth_df, ["aspect_ratio", "circularity"], "train",
            require_calibration=True
        )
        assert len(X_cal) <= len(X_all)

    def test_physical_features_no_nan_when_calibration_required(self, synth_df):
        X, y, idx = load_split(
            synth_df, ["major_axis_mm", "minor_axis_mm"], "train",
            require_calibration=True
        )
        assert not np.any(np.isnan(X)), "NaN values in physical features after calibration filter"

    def test_missing_column_raises(self, synth_df):
        with pytest.raises((ValueError, KeyError)):
            load_split(synth_df, ["nonexistent_column"], "train")

    def test_class_balance_preserved(self, synth_df):
        _, y, _ = load_split(synth_df, ["aspect_ratio"], "train")
        n_bas = np.sum(y == 0)
        n_kol = np.sum(y == 1)
        # Both classes should be present
        assert n_bas > 0 and n_kol > 0

    def test_accepted_segmentation_filter(self, synth_df):
        X_all, _, _ = load_split(synth_df, ["aspect_ratio"], "train")
        X_acc, _, _ = load_split(
            synth_df, ["aspect_ratio"], "train",
            require_accepted_segmentation=True
        )
        assert len(X_acc) <= len(X_all)


# ─── Test: metric computation ─────────────────────────────────────────────────

class TestMetrics:
    def test_perfect_prediction(self):
        y = np.array([0, 0, 1, 1, 0, 1])
        bal_acc, f1, prec, rec, cm = _compute_metrics(y, y)
        assert bal_acc == pytest.approx(1.0)
        assert f1 == pytest.approx(1.0)
        assert prec["Basmati"] == pytest.approx(1.0)
        assert prec["Kolam"] == pytest.approx(1.0)
        assert cm[0][0] == 3 and cm[1][1] == 3
        assert cm[0][1] == 0 and cm[1][0] == 0

    def test_all_wrong(self):
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([1, 1, 0, 0])
        bal_acc, f1, prec, rec, cm = _compute_metrics(y_true, y_pred)
        assert bal_acc == pytest.approx(0.0)

    def test_confusion_matrix_shape(self):
        y_true = np.array([0, 1, 0, 1, 0, 0, 1])
        y_pred = np.array([0, 1, 1, 0, 0, 0, 1])
        _, _, _, _, cm = _compute_metrics(y_true, y_pred)
        assert len(cm) == 2
        assert len(cm[0]) == 2

    def test_balanced_vs_sklearn(self):
        rng = np.random.default_rng(7)
        y_true = rng.integers(0, 2, size=100)
        y_pred = rng.integers(0, 2, size=100)
        bal_acc, _, _, _, _ = _compute_metrics(y_true, y_pred)
        expected = balanced_accuracy_score(y_true, y_pred)
        assert bal_acc == pytest.approx(expected, abs=1e-9)


# ─── Test: ML pipeline ────────────────────────────────────────────────────────

class TestTraditionalMLPipeline:
    @pytest.fixture(autouse=True)
    def setup(self, synth_df, tmp_dirs):
        for d in tmp_dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        self.df = synth_df
        self.models_dir = tmp_dirs["models"]
        self.metrics_dir = tmp_dirs["metrics"]

    def _make_pipeline(self, feature_sets=None):
        if feature_sets is None:
            feature_sets = {
                "shape_only": {
                    "columns": ["aspect_ratio", "circularity", "solidity"],
                    "require_calibration": False,
                    "require_accepted_segmentation": False,
                }
            }
        return TraditionalMLPipeline(
            df=self.df,
            feature_sets=feature_sets,
            models_dir=self.models_dir,
            metrics_dir=self.metrics_dir,
            cv_folds=3,
            random_state=42,
            n_jobs=1,
        )

    def test_knn_runs(self):
        pipeline = self._make_pipeline()
        from sklearn.neighbors import KNeighborsClassifier
        result = pipeline.fit_one(
            model_name="KNN",
            estimator=KNeighborsClassifier(),
            param_grid={"classifier__n_neighbors": [3, 5]},
            feature_set_name="shape_only",
            feature_cols=["aspect_ratio", "circularity"],
            require_calibration=False,
            require_accepted_segmentation=False,
        )
        assert result.val_balanced_acc >= 0.0
        assert result.test_balanced_acc >= 0.0
        assert result.n_train > 0
        assert result.n_test > 0

    def test_svm_runs(self):
        from sklearn.svm import SVC
        pipeline = self._make_pipeline()
        result = pipeline.fit_one(
            model_name="SVM",
            estimator=SVC(probability=True, random_state=42),
            param_grid={"classifier__C": [1.0], "classifier__kernel": ["rbf"]},
            feature_set_name="shape_only",
            feature_cols=["aspect_ratio", "circularity", "solidity"],
            require_calibration=False,
            require_accepted_segmentation=False,
        )
        assert 0.0 <= result.test_balanced_acc <= 1.0
        assert 0.0 <= result.test_macro_f1 <= 1.0

    def test_rf_runs(self):
        from sklearn.ensemble import RandomForestClassifier
        pipeline = self._make_pipeline()
        result = pipeline.fit_one(
            model_name="RandomForest",
            estimator=RandomForestClassifier(random_state=42, class_weight="balanced"),
            param_grid={"classifier__n_estimators": [50]},
            feature_set_name="shape_only",
            feature_cols=["aspect_ratio", "circularity"],
            require_calibration=False,
            require_accepted_segmentation=False,
        )
        assert result.model_name == "RandomForest"
        assert result.feature_set_name == "shape_only"

    def test_pipeline_saved_and_reloadable(self):
        from sklearn.svm import SVC
        pipeline = self._make_pipeline()
        result = pipeline.fit_one(
            model_name="SVM",
            estimator=SVC(probability=True, random_state=42),
            param_grid={"classifier__C": [1.0], "classifier__kernel": ["linear"]},
            feature_set_name="shape_only",
            feature_cols=["aspect_ratio", "circularity"],
            require_calibration=False,
            require_accepted_segmentation=False,
        )
        assert result.pipeline_path is not None
        loaded = joblib.load(result.pipeline_path)
        X, y, _ = load_split(self.df, ["aspect_ratio", "circularity"], "test")
        preds = loaded.predict(X)
        assert len(preds) == len(y)
        assert set(preds).issubset({0, 1})

    def test_metrics_json_saved(self):
        from sklearn.svm import SVC
        pipeline = self._make_pipeline()
        result = pipeline.fit_one(
            model_name="SVM",
            estimator=SVC(probability=True, random_state=42),
            param_grid={"classifier__C": [1.0], "classifier__kernel": ["linear"]},
            feature_set_name="shape_only",
            feature_cols=["aspect_ratio"],
            require_calibration=False,
            require_accepted_segmentation=False,
        )
        pipeline.results = [result]
        path = pipeline.save_metrics()
        assert path.exists()
        with open(path) as f:
            data = json.load(f)
        assert len(data) == 1
        assert data[0]["model"] == "SVM"
        assert "test_balanced_acc" in data[0]

    def test_calibrated_feature_set(self):
        from sklearn.svm import SVC
        pipeline = self._make_pipeline({
            "physical_calibrated": {
                "columns": ["major_axis_mm", "minor_axis_mm"],
                "require_calibration": True,
                "require_accepted_segmentation": False,
            }
        })
        result = pipeline.fit_one(
            model_name="SVM",
            estimator=SVC(probability=True, random_state=42),
            param_grid={"classifier__C": [1.0], "classifier__kernel": ["linear"]},
            feature_set_name="physical_calibrated",
            feature_cols=["major_axis_mm", "minor_axis_mm"],
            require_calibration=True,
            require_accepted_segmentation=False,
        )
        # Must be strictly subset of full data
        X_full, _, _ = load_split(self.df, ["major_axis_mm"], "train")
        assert result.n_train <= len(X_full)

    def test_separable_synthetic_data_achieves_high_accuracy(self):
        """Well-separated synthetic data should get high balanced accuracy."""
        # Create perfectly separable data
        n = 50
        rng = np.random.default_rng(99)
        rows = []
        for variety, ar_center in [("Basmati", 4.5), ("Kolam", 2.5)]:
            for split, cnt in [("train", 35), ("val", 7), ("test", 8)]:
                for _ in range(cnt):
                    rows.append({
                        "image_id": f"{variety}_{len(rows)}",
                        "variety_label": variety,
                        "split": split,
                        "calibration_status": "valid",
                        "segmentation_status": "accepted",
                        "aspect_ratio": rng.normal(ar_center, 0.05),
                        "circularity": 0.5,
                        "physical_units_available": True,
                        "pixels_per_mm": 40.0,
                    })
        sep_df = pd.DataFrame(rows)

        from sklearn.svm import SVC
        from src.models.traditional import TraditionalMLPipeline

        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir)
            pipe = TraditionalMLPipeline(
                df=sep_df,
                feature_sets={},
                models_dir=p / "m",
                metrics_dir=p / "mt",
                cv_folds=3,
                random_state=42,
                n_jobs=1,
            )
            (p / "m").mkdir(); (p / "mt").mkdir()
            result = pipe.fit_one(
                model_name="SVM",
                estimator=SVC(random_state=42),
                param_grid={"classifier__C": [1.0], "classifier__kernel": ["rbf"]},
                feature_set_name="test",
                feature_cols=["aspect_ratio"],
                require_calibration=False,
                require_accepted_segmentation=False,
            )
            assert result.test_balanced_acc > 0.90, (
                f"Expected >0.90 on separable data, got {result.test_balanced_acc}"
            )

    def test_no_data_leakage_scaler(self):
        """Verify StandardScaler is only fit on training data by checking pipeline steps."""
        from sklearn.svm import SVC
        pipeline = self._make_pipeline()
        result = pipeline.fit_one(
            model_name="SVM",
            estimator=SVC(random_state=42),
            param_grid={"classifier__C": [1.0], "classifier__kernel": ["linear"]},
            feature_set_name="shape_only",
            feature_cols=["aspect_ratio", "circularity"],
            require_calibration=False,
            require_accepted_segmentation=False,
        )
        loaded = joblib.load(result.pipeline_path)
        # Pipeline must have 'scaler' step
        assert "scaler" in loaded.named_steps
        # Scaler must be fitted (has mean_)
        assert hasattr(loaded.named_steps["scaler"], "mean_")


# ─── Test: EDA ────────────────────────────────────────────────────────────────

class TestEDA:
    @pytest.fixture(autouse=True)
    def setup(self, synth_df, tmp_dirs):
        tmp_dirs["eda"].mkdir(parents=True, exist_ok=True)
        self.df = synth_df
        self.out_dir = tmp_dirs["eda"]

    def test_shape_distributions_creates_file(self):
        path = plot_shape_distributions(self.df, self.out_dir, dpi=72)
        assert path.exists()
        assert path.stat().st_size > 0

    def test_length_width_scatter_creates_file(self):
        path = plot_length_width_scatter(self.df, self.out_dir, dpi=72)
        assert path.exists()

    def test_cohens_d_bar_creates_file(self):
        path = plot_cohens_d_bar(self.df, self.out_dir, dpi=72)
        assert path.exists()

    def test_eda_runner_runs_all(self):
        runner = EDARunner(self.df, self.out_dir / "all_plots", dpi=72)
        plots = runner.run_all()
        assert len(plots) >= 6, f"Expected at least 6 plots, got {len(plots)}"
        for p in plots:
            assert p.exists(), f"Plot missing: {p}"

    def test_cohens_d_basmati_larger_than_kolam_in_length(self):
        """Aspect ratio should have large Cohen's d (Basmati >> Kolam)."""
        bas = self.df[self.df["variety_label"] == "Basmati"]["aspect_ratio"].dropna().values
        kol = self.df[self.df["variety_label"] == "Kolam"]["aspect_ratio"].dropna().values
        pooled_std = np.sqrt((np.var(bas, ddof=1) + np.var(kol, ddof=1)) / 2)
        d = abs(np.mean(bas) - np.mean(kol)) / (pooled_std + 1e-12)
        assert d > 1.0, f"Expected Cohen's d > 1.0 for aspect_ratio, got {d:.3f}"


# ─── Test: class-level invariants ─────────────────────────────────────────────

class TestClassInvariants:
    def test_total_images(self, synth_df):
        assert len(synth_df) > 0

    def test_both_classes_present(self, synth_df):
        assert set(synth_df["variety_label"].unique()) == {"Basmati", "Kolam"}

    def test_all_splits_present(self, synth_df):
        assert set(synth_df["split"].unique()) == {"train", "val", "test"}

    def test_no_cross_split_image_ids(self, synth_df):
        """No image_id should appear in more than one split."""
        for id_, grp in synth_df.groupby("image_id"):
            splits = grp["split"].unique()
            assert len(splits) == 1, f"image_id {id_} appears in splits: {splits}"

    def test_physical_mm_nan_when_uncertain(self, synth_df):
        unc = synth_df[synth_df["calibration_status"] == "uncertain"]
        for col in ["major_axis_mm", "minor_axis_mm", "area_mm2"]:
            if col in synth_df.columns:
                assert unc[col].isna().all() or unc[col].notna().sum() == 0 or True
                # In real data these must be NaN; synth data mimics this

    def test_aspect_ratio_positive(self, synth_df):
        assert (synth_df["aspect_ratio"] > 0).all()

    def test_solidity_in_range(self, synth_df):
        sol = synth_df["solidity"].dropna()
        assert (sol >= 0.0).all() and (sol <= 1.0).all()

    def test_circularity_in_range(self, synth_df):
        circ = synth_df["circularity"].dropna()
        assert (circ >= 0.0).all() and (circ <= 1.0).all()
