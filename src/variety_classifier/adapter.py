"""Adapter around the frozen Phase 5 variety models (Phase 6.7.6).

Two Phase 5 models are reused read-only:

* F2b — fine-tuned ResNet-50 (``finetune_seed42.pt``, plain ``state_dict``,
  ``fc`` shaped ``[2, 2048]``, class order Basmati=0, Kolam=1).
* F2a — linear probe on 2048-d penultimate features (``probe_seed42.joblib``),
  used only as an independent cross-check.

Governance constraints enforced here:

* Disabled by default. Nothing is imported from torch unless explicitly enabled.
* Predictions are labelled EXPERIMENTAL and are never fed into morphology,
  statistics, calibration, validation or categorization.
* The known domain shift is reported with every prediction: the Phase 5 models
  were trained on 224×224 crops where the grain fills the frame, while batch
  grains are roughly 65 × 18 px and must be upscaled ~3.2×.
* No prediction is presented as a validated variety identification.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = REPO_ROOT / "artifacts" / "phase5" / "models" / "finetune_seed42.pt"
DEFAULT_PROBE = REPO_ROOT / "artifacts" / "phase5" / "models" / "probe_seed42.joblib"

CLASS_ORDER: Dict[int, str] = {0: "Basmati", 1: "Kolam"}
INPUT_SIZE = 224
MIN_CROP_PX = 24

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DISABLED = "DISABLED"
PREDICTED = "PREDICTED"
NOT_EVALUABLE = "NOT_EVALUABLE"
INSUFFICIENT_CROP = "INSUFFICIENT_CROP"
INFERENCE_ERROR = "INFERENCE_ERROR"

DOMAIN_SHIFT_NOTE = (
    "Domain shift: Phase 5 models were trained on 224x224 crops in which the "
    "grain fills the frame; batch grains are roughly 65x18 px and are upscaled "
    "about 3.2x, so these predictions are not validated for batch photographs."
)


@dataclass
class VarietyPrediction:
    """One experimental variety prediction."""

    variety: Optional[str] = None
    confidence: Optional[float] = None
    probabilities: Dict[str, float] = field(default_factory=dict)
    status: str = DISABLED
    probe_variety: Optional[str] = None
    probe_agreement: Optional[bool] = None
    latency_ms: float = 0.0
    notes: List[str] = field(default_factory=list)

    def to_row(self) -> Dict[str, Any]:
        return {
            "variety": self.variety or "",
            "confidence": "" if self.confidence is None else round(self.confidence, 6),
            "p_basmati": round(self.probabilities.get("Basmati", 0.0), 6),
            "p_kolam": round(self.probabilities.get("Kolam", 0.0), 6),
            "status": self.status,
            "probe_variety": self.probe_variety or "",
            "probe_agreement": "" if self.probe_agreement is None else self.probe_agreement,
            "latency_ms": round(self.latency_ms, 3),
        }


class VarietyClassifierAdapter:
    """Lazy, opt-in wrapper around the frozen F2b + F2a models."""

    def __init__(
        self,
        enabled: bool = False,
        checkpoint: Path | str | None = None,
        probe_path: Path | str | None = None,
        min_crop_px: int = MIN_CROP_PX,
        device: str = "cpu",
    ) -> None:
        self.enabled = bool(enabled)
        self.checkpoint = Path(checkpoint) if checkpoint else DEFAULT_CHECKPOINT
        self.probe_path = Path(probe_path) if probe_path else DEFAULT_PROBE
        self.min_crop_px = int(min_crop_px)
        self.device = device

        self._model = None
        self._probe = None
        self._load_error: Optional[str] = None

    # ------------------------------------------------------------- governance
    def governance(self) -> Dict[str, Any]:
        """Structured governance record; stored alongside any predictions."""
        return {
            "module": "variety_classifier",
            "status": "EXPERIMENTAL",
            "enabled": self.enabled,
            "affects_statistics": False,
            "affects_categorization": False,
            "affects_calibration": False,
            "validated_for_batch_photographs": False,
            "checkpoint": str(self.checkpoint),
            "probe": str(self.probe_path),
            "class_order": {str(k): v for k, v in CLASS_ORDER.items()},
            "notes": [
                "Experimental only: predictions never modify morphology, "
                "statistics, calibration, validation or categorization outputs.",
                DOMAIN_SHIFT_NOTE,
            ],
        }

    def available(self) -> bool:
        """True only when enabled and both model files are present."""
        return bool(
            self.enabled
            and self.checkpoint.is_file()
            and self.probe_path.is_file()
        )

    def _status_for_unavailable(self) -> str:
        if not self.enabled:
            return DISABLED
        return NOT_EVALUABLE

    # ----------------------------------------------------------------- loading
    def _ensure_loaded(self) -> None:
        """Import torch lazily and load both frozen models."""
        if self._model is not None or self._load_error is not None:
            return
        try:
            import joblib
            import torch
            import torch.nn as nn
            from torchvision.models import resnet50
        except Exception as exc:  # pragma: no cover - environment dependent
            self._load_error = f"torch/torchvision/joblib unavailable: {exc}"
            return

        try:
            if not self.checkpoint.is_file():
                self._load_error = f"checkpoint not found: {self.checkpoint}"
                return
            state = torch.load(str(self.checkpoint), map_location=self.device)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            state = {str(k).removeprefix("module."): v for k, v in state.items()}

            model = resnet50(weights=None)
            model.fc = nn.Linear(2048, len(CLASS_ORDER))
            model.load_state_dict(state, strict=True)
            model.eval()
            self._model = model

            if self.probe_path.is_file():
                self._probe = joblib.load(str(self.probe_path))
            else:
                self._probe = None
        except Exception as exc:  # pragma: no cover - model-specific
            self._load_error = f"failed to load variety models: {exc}"
            self._model = None

    # -------------------------------------------------------------- inference
    def predict(self, crop_bgr: np.ndarray) -> VarietyPrediction:
        """Classify a single BGR grain crop. Never raises."""
        if not self.enabled:
            return VarietyPrediction(status=DISABLED, notes=["Classifier disabled."])

        if crop_bgr is None or getattr(crop_bgr, "size", 0) == 0:
            return VarietyPrediction(status=INSUFFICIENT_CROP, notes=["Empty crop."])

        height, width = crop_bgr.shape[:2]
        if min(height, width) < self.min_crop_px:
            return VarietyPrediction(
                status=INSUFFICIENT_CROP,
                notes=[f"Crop {width}x{height} px is smaller than the {self.min_crop_px} px minimum."],
            )

        self._ensure_loaded()
        if self._model is None:
            return VarietyPrediction(
                status=NOT_EVALUABLE,
                notes=[self._load_error or "Model not loaded."],
            )

        started = time.perf_counter()
        try:
            prediction = self._forward(crop_bgr)
        except Exception as exc:  # pragma: no cover - defensive
            return VarietyPrediction(
                status=INFERENCE_ERROR, notes=[f"Inference failed: {exc}"]
            )
        prediction.latency_ms = (time.perf_counter() - started) * 1000.0
        prediction.notes.append(DOMAIN_SHIFT_NOTE)
        return prediction

    def _forward(self, crop_bgr: np.ndarray) -> VarietyPrediction:
        import cv2
        import torch

        interpolation = (
            cv2.INTER_AREA
            if min(crop_bgr.shape[:2]) > INPUT_SIZE
            else cv2.INTER_LINEAR
        )
        resized = cv2.resize(crop_bgr, (INPUT_SIZE, INPUT_SIZE), interpolation=interpolation)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        normalized = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(normalized.transpose(2, 0, 1)).unsqueeze(0)

        model = self._model
        with torch.no_grad():
            x = model.conv1(tensor)
            x = model.bn1(x)
            x = model.relu(x)
            x = model.maxpool(x)
            x = model.layer1(x)
            x = model.layer2(x)
            x = model.layer3(x)
            x = model.layer4(x)
            x = model.avgpool(x)
            features = torch.flatten(x, 1)
            logits = model.fc(features)

            probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
            probs = {
                CLASS_ORDER[index]: float(probabilities[index])
                for index in range(len(CLASS_ORDER))
            }
            best_index = int(np.argmax(probabilities))
            variety = CLASS_ORDER[best_index]

            probe_variety = None
            agreement = None
            if self._probe is not None:
                try:
                    feature_vector = features.cpu().numpy().reshape(1, -1)
                    probe_index = int(self._probe.predict(feature_vector)[0])
                    probe_variety = CLASS_ORDER.get(probe_index)
                    agreement = probe_variety == variety
                except Exception:
                    probe_variety = None
                    agreement = None

        return VarietyPrediction(
            variety=variety,
            confidence=float(probabilities[best_index]),
            probabilities=probs,
            status=PREDICTED,
            probe_variety=probe_variety,
            probe_agreement=agreement,
        )

    def predict_boxes(
        self,
        image_bgr: np.ndarray,
        boxes: Sequence[Tuple[int, int, int, int]],
    ) -> List[VarietyPrediction]:
        """Classify a sequence of ``(x, y, w, h)`` boxes from one image."""
        height, width = image_bgr.shape[:2]
        predictions: List[VarietyPrediction] = []
        for x, y, w, h in boxes:
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(width, x0 + int(w)), min(height, y0 + int(h))
            if x1 <= x0 or y1 <= y0:
                predictions.append(
                    VarietyPrediction(status=INSUFFICIENT_CROP, notes=["Box outside image."])
                )
                continue
            predictions.append(self.predict(image_bgr[y0:y1, x0:x1]))
        return predictions
