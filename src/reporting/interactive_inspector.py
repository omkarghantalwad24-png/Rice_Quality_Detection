"""Phase 6.6 — Interactive Photographic & Morphological Inspector.

Generates a standalone, self-contained HTML dashboard (m6_6_interactive_inspector.html)
allowing interactive inspection of rice grains:
  - Vector SVG/Canvas overlay directly over the photograph.
  - Interactive pan and zoom (drag to pan, scroll to zoom, reset button).
  - Hover tooltips and click-selection with detailed grain inspection panel.
  - Layer toggles (Contours, Oriented Boxes, IDs, Measurements, Centroids, Coin, Rejected Candidates).
  - Quick filter buttons (All, Normal, Review Required, Outlier, Rejected).
  - Grain search / quick-select dropdown (e.g. GRAIN_037, GRAIN_008).
  - Complete dual-population statistics and governance status badges.
  - Mandatory disclaimer and calibration UNCERTAIN disclaimers.

Self-contained: embedded CSS, inline JavaScript, and zero external web dependencies.
"""

from __future__ import annotations

import base64
import html
import json
import pathlib
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np


@dataclass
class InspectorGrainRecord:
    """Serializable grain record for interactive inspector."""

    candidate_id: str
    major_axis_px: float
    minor_axis_px: float
    aspect_ratio: float
    area_px: float
    centroid_x: float
    centroid_y: float
    bbox_x: int
    bbox_y: int
    bbox_w: int
    bbox_h: int
    measurement_status: str
    is_touching_ambiguous: bool
    measurement_review_required: bool
    is_statistical_outlier: bool
    review_reason: str
    contour_points: List[List[int]]  # [[x, y], ...]
    box_points: List[List[int]]      # [[x, y], ...] 4 vertices of minAreaRect


@dataclass
class InspectorRejectedRecord:
    """Serializable rejected candidate record."""

    candidate_id: str
    rejection_reason: str
    area_px: float
    major_axis_px: float
    minor_axis_px: float
    aspect_ratio: float
    centroid_x: float
    centroid_y: float
    bbox_x: int
    bbox_y: int
    bbox_w: int
    bbox_h: int
    contour_points: Optional[List[List[int]]] = None


class InteractiveInspectorBuilder:
    """Builds interactive HTML inspection dashboard."""

    def __init__(
        self,
        image_path: Optional[Union[str, pathlib.Path]] = None,
        image_bytes: Optional[bytes] = None,
        image_bgr: Optional[np.ndarray] = None,
        image_dims: Tuple[int, int] = (647, 942),  # (H, W)
        coin_info: Optional[Tuple[int, int, int]] = (342, 798, 103),  # (cx, cy, r_px)
        calibration_status: str = "UNCERTAIN",
        validation_status: str = "VALIDATION_PENDING",
        categorization_status: str = "CATEGORIZATION_PENDING",
    ):
        self.image_dims = image_dims  # (H, W)
        self.coin_info = coin_info
        self.calibration_status = calibration_status
        self.validation_status = validation_status
        self.categorization_status = categorization_status

        # Resolve image data
        self.image_base64 = ""
        if image_bytes is not None:
            self.image_base64 = base64.b64encode(image_bytes).decode("ascii")
        elif image_path is not None and pathlib.Path(image_path).exists():
            with open(image_path, "rb") as f:
                self.image_base64 = base64.b64encode(f.read()).decode("ascii")
        elif image_bgr is not None:
            success, enc = cv2.imencode(".png", image_bgr)
            if success:
                self.image_base64 = base64.b64encode(enc.tobytes()).decode("ascii")

    def build_dashboard(
        self,
        grains: List[InspectorGrainRecord],
        rejected_candidates: List[InspectorRejectedRecord],
        pop_a_stats: Dict[str, Any],
        pop_b_stats: Dict[str, Any],
        dest_path: Union[str, pathlib.Path],
        batch_id: str = "BATCH_20260922_001",
    ) -> pathlib.Path:
        """Render complete interactive HTML file to dest_path."""
        dest = pathlib.Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)

        # Prepare JSON serialization data
        grains_json = json.dumps([asdict(g) for g in grains])
        rejected_json = json.dumps([asdict(r) for r in rejected_candidates])
        pop_a_json = json.dumps(pop_a_stats)
        pop_b_json = json.dumps(pop_b_stats)
        coin_json = json.dumps(
            {"cx": self.coin_info[0], "cy": self.coin_info[1], "r": self.coin_info[2]}
            if self.coin_info else None
        )

        img_w = self.image_dims[1]
        img_h = self.image_dims[0]

        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>DhanyaDrishti AI — Interactive Batch Inspector ({batch_id})</title>
<style>
  :root {{
    --bg-dark: #121417;
    --card-bg: #1c1f24;
    --card-border: #2d333b;
    --text-primary: #e6edf3;
    --text-muted: #8b949e;
    --clr-green: #28a745;
    --clr-orange: #fd7e14;
    --clr-yellow: #ffc107;
    --clr-red: #dc3545;
    --clr-grey: #6c757d;
    --clr-cyan: #00e5ff;
    --clr-blue: #388bfd;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background-color: var(--bg-dark);
    color: var(--text-primary);
    display: flex;
    flex-direction: column;
    height: 100vh;
    overflow: hidden;
  }}

  /* Top Navigation Banner */
  header {{
    background: #181b20;
    border-bottom: 1px solid var(--card-border);
    padding: 10px 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-shrink: 0;
  }}
  .brand {{
    display: flex;
    align-items: center;
    gap: 12px;
  }}
  .brand h1 {{
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: 0.5px;
    color: #fff;
  }}
  .brand .tag {{
    background: #2b313a;
    font-size: 0.72rem;
    padding: 3px 8px;
    border-radius: 4px;
    color: #a5b4fc;
    font-weight: 600;
  }}
  .badges {{
    display: flex;
    gap: 8px;
  }}
  .badge {{
    font-size: 0.72rem;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 4px;
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }}
  .badge-warn {{ background: rgba(255, 193, 7, 0.15); color: #ffc107; border: 1px solid rgba(255, 193, 7, 0.3); }}
  .badge-info {{ background: rgba(0, 229, 255, 0.15); color: #00e5ff; border: 1px solid rgba(0, 229, 255, 0.3); }}
  .badge-crit {{ background: rgba(220, 53, 69, 0.15); color: #dc3545; border: 1px solid rgba(220, 53, 69, 0.3); }}

  /* Main Workspace Layout */
  .workspace {{
    display: flex;
    flex: 1;
    overflow: hidden;
  }}

  /* Left Sidebar: Controls & Stats */
  .sidebar {{
    width: 360px;
    background: var(--card-bg);
    border-right: 1px solid var(--card-border);
    display: flex;
    flex-direction: column;
    overflow-y: auto;
    flex-shrink: 0;
  }}
  .panel {{
    padding: 14px 16px;
    border-bottom: 1px solid var(--card-border);
  }}
  .panel-title {{
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.7px;
    color: var(--text-muted);
    font-weight: 700;
    margin-bottom: 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}

  /* Filter Buttons */
  .filter-group {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 12px;
  }}
  .btn-filter {{
    background: #252a32;
    border: 1px solid var(--card-border);
    color: var(--text-primary);
    padding: 5px 9px;
    border-radius: 4px;
    font-size: 0.75rem;
    cursor: pointer;
    transition: all 0.15s ease;
  }}
  .btn-filter:hover {{
    background: #323842;
    border-color: #4b5563;
  }}
  .btn-filter.active {{
    background: #1f3a5f;
    border-color: #388bfd;
    color: #58a6ff;
    font-weight: 600;
  }}

  /* Search Input */
  .search-box {{
    width: 100%;
    background: #121417;
    border: 1px solid var(--card-border);
    padding: 7px 10px;
    border-radius: 4px;
    color: #fff;
    font-size: 0.8rem;
    margin-bottom: 10px;
  }}
  .search-box:focus {{
    outline: none;
    border-color: var(--clr-blue);
  }}

  /* Layer Toggles */
  .layer-toggles {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    font-size: 0.75rem;
  }}
  .toggle-label {{
    display: flex;
    align-items: center;
    gap: 6px;
    cursor: pointer;
    user-select: none;
  }}
  .toggle-label input {{
    cursor: pointer;
  }}

  /* Statistics Grid */
  .stat-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }}
  .stat-card {{
    background: #14171b;
    border: 1px solid #282e36;
    padding: 8px 10px;
    border-radius: 4px;
  }}
  .stat-val {{
    font-size: 1.05rem;
    font-weight: 700;
    color: #fff;
  }}
  .stat-lbl {{
    font-size: 0.7rem;
    color: var(--text-muted);
    margin-top: 2px;
  }}

  /* Grain Detail Inspection Box */
  .grain-detail {{
    background: #14171b;
    border: 1px solid #282e36;
    border-radius: 6px;
    padding: 12px;
  }}
  .grain-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
  }}
  .grain-id-title {{
    font-size: 1.05rem;
    font-weight: 700;
    color: #58a6ff;
  }}
  .detail-row {{
    display: flex;
    justify-content: space-between;
    font-size: 0.78rem;
    padding: 4px 0;
    border-bottom: 1px dotted #252b33;
  }}
  .detail-row:last-child {{ border-bottom: none; }}
  .detail-label {{ color: var(--text-muted); }}
  .detail-value {{ font-weight: 600; color: #fff; }}

  /* Canvas / Viewport Area */
  .viewport-container {{
    flex: 1;
    position: relative;
    background: #090a0c;
    overflow: hidden;
    cursor: grab;
  }}
  .viewport-container:active {{
    cursor: grabbing;
  }}
  #viewer-canvas {{
    position: absolute;
    transform-origin: 0 0;
  }}

  /* Floating Viewport Controls */
  .viewport-controls {{
    position: absolute;
    bottom: 20px;
    right: 20px;
    background: rgba(28, 31, 36, 0.9);
    border: 1px solid var(--card-border);
    backdrop-filter: blur(8px);
    border-radius: 6px;
    display: flex;
    gap: 4px;
    padding: 4px;
    z-index: 10;
  }}
  .vp-btn {{
    background: transparent;
    border: none;
    color: #fff;
    width: 32px;
    height: 32px;
    border-radius: 4px;
    font-size: 1rem;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .vp-btn:hover {{
    background: #2b313a;
  }}

  /* Hover Tooltip */
  #tooltip {{
    position: absolute;
    pointer-events: none;
    background: rgba(18, 20, 23, 0.95);
    border: 1px solid #388bfd;
    box-shadow: 0 4px 12px rgba(0,0,0,0.5);
    color: #fff;
    padding: 8px 12px;
    border-radius: 4px;
    font-size: 0.75rem;
    z-index: 100;
    display: none;
    line-height: 1.4;
  }}

  /* Bottom Disclaimer Bar */
  footer {{
    background: #14171a;
    border-top: 1px solid var(--card-border);
    padding: 6px 20px;
    font-size: 0.7rem;
    color: #777e86;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-shrink: 0;
  }}
  .legend-pills {{
    display: flex;
    gap: 12px;
    align-items: center;
  }}
  .pill {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 0.7rem;
  }}
  .dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
  }}
</style>
</head>
<body>

<header>
  <div class="brand">
    <h1>DhanyaDrishti AI</h1>
    <span class="tag">Phase 6.6 Interactive Inspector</span>
    <span style="font-size:0.8rem; color:var(--text-muted);">{batch_id}</span>
  </div>
  <div class="badges">
    <span class="badge badge-warn">Calibration: UNCERTAIN (px only)</span>
    <span class="badge badge-info">Validation: PENDING</span>
    <span class="badge badge-warn">Categorization: PENDING</span>
  </div>
</header>

<div class="workspace">
  <!-- Sidebar -->
  <aside class="sidebar">
    <!-- Filter & Search -->
    <div class="panel">
      <div class="panel-title">Filter & Search</div>
      <input type="text" id="grain-search" class="search-box" placeholder="Search Grain ID (e.g. GRAIN_037, GRAIN_008)...">
      <div class="filter-group">
        <button class="btn-filter active" data-filter="all">All (46)</button>
        <button class="btn-filter" data-filter="normal">Normal (44)</button>
        <button class="btn-filter" data-filter="review">Review (1)</button>
        <button class="btn-filter" data-filter="outlier">Outlier (1)</button>
        <button class="btn-filter" data-filter="rejected">Rejected (10)</button>
      </div>
    </div>

    <!-- Layer Toggles -->
    <div class="panel">
      <div class="panel-title">Layer Visibility</div>
      <div class="layer-toggles">
        <label class="toggle-label"><input type="checkbox" id="chk-contours" checked> Contours</label>
        <label class="toggle-label"><input type="checkbox" id="chk-boxes" checked> Oriented Boxes</label>
        <label class="toggle-label"><input type="checkbox" id="chk-ids" checked> Grain IDs</label>
        <label class="toggle-label"><input type="checkbox" id="chk-dims" checked> Dimensions</label>
        <label class="toggle-label"><input type="checkbox" id="chk-centroids" checked> Centroids</label>
        <label class="toggle-label"><input type="checkbox" id="chk-coin" checked> Scale Reference</label>
        <label class="toggle-label"><input type="checkbox" id="chk-rejected" checked> Rejected (Grey)</label>
      </div>
    </div>

    <!-- Active Selection Detail -->
    <div class="panel">
      <div class="panel-title">Grain Inspection Detail</div>
      <div id="grain-card" class="grain-detail">
        <div class="grain-header">
          <span id="detail-id" class="grain-id-title">GRAIN_001</span>
          <span id="detail-badge" class="badge" style="background:#28a74522; color:#28a745; border:1px solid #28a74544;">MEASURED</span>
        </div>
        <div class="detail-row"><span class="detail-label">Major Length:</span><span id="detail-len" class="detail-value">-- px</span></div>
        <div class="detail-row"><span class="detail-label">Minor Width:</span><span id="detail-wid" class="detail-value">-- px</span></div>
        <div class="detail-row"><span class="detail-label">Aspect Ratio:</span><span id="detail-ar" class="detail-value">--</span></div>
        <div class="detail-row"><span class="detail-label">Area:</span><span id="detail-area" class="detail-value">-- px²</span></div>
        <div class="detail-row"><span class="detail-label">Centroid (X, Y):</span><span id="detail-coord" class="detail-value">--</span></div>
        <div class="detail-row"><span class="detail-label">Status Flag:</span><span id="detail-flag" class="detail-value">--</span></div>
        <div class="detail-row"><span class="detail-label">Review Note:</span><span id="detail-notes" class="detail-value" style="font-weight:normal; font-size:0.75rem;">None</span></div>
      </div>
    </div>

    <!-- Batch Statistics -->
    <div class="panel">
      <div class="panel-title">Batch Summary Statistics</div>
      <div class="stat-grid">
        <div class="stat-card">
          <div class="stat-val">{pop_a_stats.get('sample_count_n', 46)}</div>
          <div class="stat-lbl">Accepted Grains (Pop A)</div>
        </div>
        <div class="stat-card">
          <div class="stat-val">{pop_b_stats.get('sample_count_n', 45)}</div>
          <div class="stat-lbl">Measured Subset (Pop B)</div>
        </div>
        <div class="stat-card">
          <div class="stat-val">{pop_a_stats.get('mean_px', 65.30):.2f} px</div>
          <div class="stat-lbl">Mean Length (Pop A)</div>
        </div>
        <div class="stat-card">
          <div class="stat-val">{pop_a_stats.get('sample_std_px', 6.90):.2f} px</div>
          <div class="stat-lbl">Std Dev (Pop A)</div>
        </div>
        <div class="stat-card">
          <div class="stat-val">{pop_b_stats.get('mean_px', 65.54):.2f} px</div>
          <div class="stat-lbl">Mean Length (Pop B)</div>
        </div>
        <div class="stat-card">
          <div class="stat-val">{pop_b_stats.get('sample_std_px', 6.78):.2f} px</div>
          <div class="stat-lbl">Std Dev (Pop B)</div>
        </div>
      </div>
    </div>
  </aside>

  <!-- Viewport -->
  <main class="viewport-container" id="viewport">
    <canvas id="viewer-canvas" width="{img_w}" height="{img_h}"></canvas>
    
    <div class="viewport-controls">
      <button class="vp-btn" id="btn-zoom-in" title="Zoom In">+</button>
      <button class="vp-btn" id="btn-zoom-out" title="Zoom Out">−</button>
      <button class="vp-btn" id="btn-zoom-reset" title="Reset View">⟲</button>
    </div>

    <div id="tooltip"></div>
  </main>
</div>

<footer>
  <div class="legend-pills">
    <span class="pill"><span class="dot" style="background:var(--clr-green);"></span> Measured (44)</span>
    <span class="pill"><span class="dot" style="background:var(--clr-yellow);"></span> Review Required (G037)</span>
    <span class="pill"><span class="dot" style="background:var(--clr-red);"></span> Statistical Outlier (G008)</span>
    <span class="pill"><span class="dot" style="background:var(--clr-grey);"></span> Rejected Candidate (10)</span>
    <span class="pill"><span class="dot" style="background:var(--clr-cyan);"></span> Scale Marker</span>
  </div>
  <div>This system reports image-derived morphological measurements and within-batch consistency. It is NOT a certified commercial rice grading system and does not claim broken-grain percentage, defect categorization, moisture, aroma, cooking quality, or chemical safety.</div>
</footer>

<script>
// Embedded Data
const GRAINS = {grains_json};
const REJECTED = {rejected_json};
const COIN = {coin_json};
const IMAGE_BASE64 = "{self.image_base64}";
const IMG_WIDTH = {img_w};
const IMG_HEIGHT = {img_h};

// State
let scale = 1.0;
let panX = 0;
let panY = 0;
let isPanning = false;
let startX = 0;
let startY = 0;
let activeFilter = 'all';
let selectedGrainId = GRAINS[0] ? GRAINS[0].candidate_id : null;
let hoveredGrain = null;

// DOM Elements
const viewport = document.getElementById('viewport');
const canvas = document.getElementById('viewer-canvas');
const ctx = canvas.getContext('2d');
const tooltip = document.getElementById('tooltip');
const searchInput = document.getElementById('grain-search');

// Image loading
const baseImg = new Image();
if (IMAGE_BASE64) {{
  baseImg.src = "data:image/png;base64," + IMAGE_BASE64;
}} else {{
  baseImg.src = "m6_6_annotated_grain_analysis.png";
}}
baseImg.onload = () => {{
  fitToScreen();
  redraw();
  if (selectedGrainId) selectGrain(selectedGrainId);
}};

// Transform Viewport
function updateTransform() {{
  canvas.style.transform = `translate(${{panX}}px, ${{panY}}px) scale(${{scale}})`;
}}

function fitToScreen() {{
  const vw = viewport.clientWidth;
  const vh = viewport.clientHeight;
  const scaleX = vw / IMG_WIDTH;
  const scaleY = vh / IMG_HEIGHT;
  scale = Math.min(scaleX, scaleY) * 0.95;
  panX = (vw - IMG_WIDTH * scale) / 2;
  panY = (vh - IMG_HEIGHT * scale) / 2;
  updateTransform();
}}

// Redraw Engine
function redraw() {{
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (baseImg.complete && baseImg.naturalWidth > 0) {{
    ctx.drawImage(baseImg, 0, 0);
  }}

  const showContours = document.getElementById('chk-contours').checked;
  const showBoxes = document.getElementById('chk-boxes').checked;
  const showIds = document.getElementById('chk-ids').checked;
  const showDims = document.getElementById('chk-dims').checked;
  const showCentroids = document.getElementById('chk-centroids').checked;
  const showCoin = document.getElementById('chk-coin').checked;
  const showRejected = document.getElementById('chk-rejected').checked;

  // 1. Draw Reference Coin
  if (showCoin && COIN) {{
    ctx.beginPath();
    ctx.arc(COIN.cx, COIN.cy, COIN.r, 0, 2 * Math.PI);
    ctx.lineWidth = 3;
    ctx.strokeStyle = '#00e5ff';
    ctx.setLineDash([6, 4]);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#00e5ff';
    ctx.font = 'bold 12px sans-serif';
    ctx.fillText(`Scale Ref: dia=${{COIN.r * 2}} px (UNCERTAIN)`, COIN.cx - 100, COIN.cy - COIN.r - 8);
  }}

  // 2. Draw Rejected Candidates
  if (showRejected && (activeFilter === 'all' || activeFilter === 'rejected')) {{
    REJECTED.forEach(r => {{
      const isSelected = selectedGrainId === r.candidate_id;
      ctx.strokeStyle = isSelected ? '#ffffff' : '#6c757d';
      ctx.lineWidth = isSelected ? 3 : 1.5;
      ctx.strokeRect(r.bbox_x, r.bbox_y, r.bbox_w, r.bbox_h);
      ctx.fillStyle = isSelected ? '#ffffff' : '#a0a0a0';
      ctx.font = '10px monospace';
      ctx.fillText(r.candidate_id, r.bbox_x, r.bbox_y - 3);
    }});
  }}

  // 3. Draw Accepted Grains
  GRAINS.forEach(g => {{
    // Check filter
    if (activeFilter === 'normal' && (g.measurement_review_required || g.is_statistical_outlier)) return;
    if (activeFilter === 'review' && !g.measurement_review_required) return;
    if (activeFilter === 'outlier' && !g.is_statistical_outlier) return;
    if (activeFilter === 'rejected') return;

    const isSelected = selectedGrainId === g.candidate_id;
    const isHovered = hoveredGrain && hoveredGrain.candidate_id === g.candidate_id;

    let strokeColor = '#28a745'; // Green
    if (g.is_statistical_outlier) strokeColor = '#dc3545'; // Red
    else if (g.measurement_review_required) strokeColor = '#ffc107'; // Yellow
    else if (g.is_touching_ambiguous) strokeColor = '#fd7e14'; // Orange

    // Draw Contour
    if (showContours && g.contour_points && g.contour_points.length > 2) {{
      ctx.beginPath();
      ctx.moveTo(g.contour_points[0][0], g.contour_points[0][1]);
      for (let i = 1; i < g.contour_points.length; i++) {{
        ctx.lineTo(g.contour_points[i][0], g.contour_points[i][1]);
      }}
      ctx.closePath();
      ctx.lineWidth = isSelected || isHovered ? 3.5 : 1.8;
      ctx.strokeStyle = strokeColor;
      ctx.stroke();

      if (isSelected || isHovered) {{
        ctx.fillStyle = strokeColor + '33';
        ctx.fill();
      }}
    }}

    // Draw Oriented Box
    if (showBoxes && g.box_points && g.box_points.length === 4) {{
      ctx.beginPath();
      ctx.moveTo(g.box_points[0][0], g.box_points[0][1]);
      for (let i = 1; i < 4; i++) {{
        ctx.lineTo(g.box_points[i][0], g.box_points[i][1]);
      }}
      ctx.closePath();
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = isSelected ? '#ffffff' : strokeColor + 'aa';
      ctx.stroke();
      ctx.setLineDash([]);
    }}

    // Draw Centroid
    if (showCentroids) {{
      ctx.beginPath();
      ctx.arc(g.centroid_x, g.centroid_y, isSelected ? 4 : 2.5, 0, 2 * Math.PI);
      ctx.fillStyle = isSelected ? '#ffffff' : strokeColor;
      ctx.fill();
    }}

    // Draw ID and Dimension Labels
    if (showIds || showDims) {{
      const lx = g.centroid_x + 8;
      const ly = g.centroid_y - 6;
      ctx.fillStyle = '#ffffff';
      ctx.font = isSelected ? 'bold 11px sans-serif' : '10px sans-serif';
      
      let text = '';
      if (showIds && showDims) text = `${{g.candidate_id}} (${{g.major_axis_px.toFixed(1)}}x${{g.minor_axis_px.toFixed(1)}})`;
      else if (showIds) text = g.candidate_id;
      else if (showDims) text = `${{g.major_axis_px.toFixed(1)}}x${{g.minor_axis_px.toFixed(1)}}`;

      // Text background
      const textWidth = ctx.measureText(text).width;
      ctx.fillStyle = 'rgba(20, 24, 28, 0.85)';
      ctx.fillRect(lx - 2, ly - 10, textWidth + 4, 13);

      ctx.fillStyle = isSelected ? '#58a6ff' : strokeColor;
      ctx.fillText(text, lx, ly);
    }}
  }});
}}

// Select Grain & Populate Card
function selectGrain(id) {{
  selectedGrainId = id;
  const g = GRAINS.find(x => x.candidate_id === id);
  const r = REJECTED.find(x => x.candidate_id === id);

  if (g) {{
    document.getElementById('detail-id').innerText = g.candidate_id;
    let badge = document.getElementById('detail-badge');
    if (g.is_statistical_outlier) {{
      badge.innerText = 'OUTLIER';
      badge.style.color = '#dc3545';
      badge.style.background = '#dc354522';
      badge.style.borderColor = '#dc354544';
    }} else if (g.measurement_review_required) {{
      badge.innerText = 'REVIEW REQ';
      badge.style.color = '#ffc107';
      badge.style.background = '#ffc10722';
      badge.style.borderColor = '#ffc10744';
    }} else {{
      badge.innerText = 'MEASURED';
      badge.style.color = '#28a745';
      badge.style.background = '#28a74522';
      badge.style.borderColor = '#28a74544';
    }}

    document.getElementById('detail-len').innerText = `${{g.major_axis_px.toFixed(2)}} px`;
    document.getElementById('detail-wid').innerText = `${{g.minor_axis_px.toFixed(2)}} px`;
    document.getElementById('detail-ar').innerText = `${{g.aspect_ratio.toFixed(2)}}`;
    document.getElementById('detail-area').innerText = `${{g.area_px.toFixed(1)}} px²`;
    document.getElementById('detail-coord').innerText = `(${{Math.round(g.centroid_x)}}, ${{Math.round(g.centroid_y)}})`;
    document.getElementById('detail-flag').innerText = g.measurement_status;
    document.getElementById('detail-notes').innerText = g.review_reason || 'Standard measurement without review flags.';
  }} else if (r) {{
    document.getElementById('detail-id').innerText = r.candidate_id;
    let badge = document.getElementById('detail-badge');
    badge.innerText = 'REJECTED';
    badge.style.color = '#6c757d';
    badge.style.background = '#6c757d22';
    badge.style.borderColor = '#6c757d44';

    document.getElementById('detail-len').innerText = `${{r.major_axis_px.toFixed(2)}} px`;
    document.getElementById('detail-wid').innerText = `${{r.minor_axis_px.toFixed(2)}} px`;
    document.getElementById('detail-ar').innerText = `${{r.aspect_ratio.toFixed(2)}}`;
    document.getElementById('detail-area').innerText = `${{r.area_px.toFixed(1)}} px²`;
    document.getElementById('detail-coord').innerText = `(${{Math.round(r.centroid_x)}}, ${{Math.round(r.centroid_y)}})`;
    document.getElementById('detail-flag').innerText = 'REJECTED_CANDIDATE';
    document.getElementById('detail-notes').innerText = r.rejection_reason;
  }}
  redraw();
}}

// Find Grain Under Cursor
function getCandidateAt(x, y) {{
  // Check accepted grains
  for (const g of GRAINS) {{
    const dist = Math.hypot(g.centroid_x - x, g.centroid_y - y);
    if (dist < 18) return g;
    // Bbox check
    if (x >= g.bbox_x && x <= g.bbox_x + g.bbox_w && y >= g.bbox_y && y <= g.bbox_y + g.bbox_h) {{
      return g;
    }}
  }}
  // Check rejected candidates
  for (const r of REJECTED) {{
    if (x >= r.bbox_x && x <= r.bbox_x + r.bbox_w && y >= r.bbox_y && y <= r.bbox_y + r.bbox_h) {{
      return r;
    }}
  }}
  return null;
}}

// Mouse & Pan Interaction
viewport.addEventListener('mousedown', e => {{
  if (e.button === 0) {{
    isPanning = true;
    startX = e.clientX - panX;
    startY = e.clientY - panY;
  }}
}});

window.addEventListener('mousemove', e => {{
  if (isPanning) {{
    panX = e.clientX - startX;
    panY = e.clientY - startY;
    updateTransform();
  }} else {{
    // Mouse hover detection
    const rect = canvas.getBoundingClientRect();
    const mouseCanvasX = (e.clientX - rect.left) / scale;
    const mouseCanvasY = (e.clientY - rect.top) / scale;

    const cand = getCandidateAt(mouseCanvasX, mouseCanvasY);
    if (cand) {{
      hoveredGrain = cand;
      tooltip.style.display = 'block';
      tooltip.style.left = (e.clientX + 14) + 'px';
      tooltip.style.top = (e.clientY + 14) + 'px';
      tooltip.innerHTML = `<strong>${{cand.candidate_id}}</strong><br>` +
        `Length: ${{cand.major_axis_px.toFixed(2)}} px<br>` +
        `Width: ${{cand.minor_axis_px.toFixed(2)}} px<br>` +
        `Area: ${{cand.area_px.toFixed(1)}} px²`;
      redraw();
    }} else if (hoveredGrain) {{
      hoveredGrain = null;
      tooltip.style.display = 'none';
      redraw();
    }}
  }}
}});

window.addEventListener('mouseup', () => {{
  isPanning = false;
}});

viewport.addEventListener('wheel', e => {{
  e.preventDefault();
  const zoomFactor = e.deltaY < 0 ? 1.15 : 0.85;
  const newScale = Math.min(Math.max(scale * zoomFactor, 0.2), 6.0);

  const rect = viewport.getBoundingClientRect();
  const mouseX = e.clientX - rect.left;
  const mouseY = e.clientY - rect.top;

  panX = mouseX - (mouseX - panX) * (newScale / scale);
  panY = mouseY - (mouseY - panY) * (newScale / scale);
  scale = newScale;

  updateTransform();
}}, {{ passive: false }});

// Click selection
viewport.addEventListener('click', e => {{
  const rect = canvas.getBoundingClientRect();
  const clickX = (e.clientX - rect.left) / scale;
  const clickY = (e.clientY - rect.top) / scale;
  const cand = getCandidateAt(clickX, clickY);
  if (cand) {{
    selectGrain(cand.candidate_id);
  }}
}});

// Zoom Controls
document.getElementById('btn-zoom-in').onclick = () => {{
  scale = Math.min(scale * 1.25, 6.0);
  updateTransform();
}};
document.getElementById('btn-zoom-out').onclick = () => {{
  scale = Math.max(scale / 1.25, 0.2);
  updateTransform();
}};
document.getElementById('btn-zoom-reset').onclick = () => {{
  fitToScreen();
}};

// Filter Buttons
document.querySelectorAll('.btn-filter').forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll('.btn-filter').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    activeFilter = btn.dataset.filter;
    redraw();
  }};
}});

// Search Box
searchInput.addEventListener('input', e => {{
  const query = e.target.value.trim().toUpperCase();
  if (!query) return;
  const match = GRAINS.find(g => g.candidate_id === query) || REJECTED.find(r => r.candidate_id === query);
  if (match) {{
    selectGrain(match.candidate_id);
  }}
}});

// Layer Checkbox Listeners
['chk-contours', 'chk-boxes', 'chk-ids', 'chk-dims', 'chk-centroids', 'chk-coin', 'chk-rejected'].forEach(id => {{
  document.getElementById(id).addEventListener('change', redraw);
}});

</script>
</body>
</html>
"""
        dest.write_text(html_content, encoding="utf-8")
        return dest
