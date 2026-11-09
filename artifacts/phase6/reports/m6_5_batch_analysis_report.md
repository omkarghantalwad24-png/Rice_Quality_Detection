# DhanyaDrishti AI — Phase 6.5 Batch Analysis & Quality Categorization Report

**Batch Identifier:** `BATCH_20260922_DEV_IMAGE`  
**Report Generated:** 2026-11-07T19:00:11.089461  
**Pipeline Milestone:** Phase 6.5 — Batch Quality Categorization & Export Engine  
**Project Workspaces:** Primary `D:\GrainIQ`, Secondary `E:\Grain_quality`  
**Configuration Version:** `1.0.0` (Status: `PENDING_APPROVAL`)  

---

## 1. Executive Summary

This report documents the batch-level morphological analysis, consistency evaluation, and descriptive categorization for batch `BATCH_20260922_DEV_IMAGE`.

All computations are based strictly on frozen upstream outputs from Phase 6.1 (segmentation), Phase 6.2 (morphology extraction), Phase 6.3 (batch statistics), and Phase 6.4 (validation framework).

### Key Findings
1. **Batch Consistency Profile:** The sample exhibits a mean major-axis length of **65.2972 px** and median length of **64.895 px** with a sample standard deviation of **6.9036 px** ($	ext{CV} = 10.5726\%$).
2. **Categorization Status:** **`CATEGORIZATION_PENDING`** (`UNASSIGNED_PENDING_APPROVAL`). Categorization thresholds have not been formally approved by the user or an external standard; all statistics are reported descriptively without speculative commercial grading.
3. **Physical Scale Gating:** Calibration status remains **`UNCERTAIN`**. In strict adherence to governance policy, physical millimetre conversion is withheld, and all metrics are presented in pixels (`px`).
4. **Metrological Validation Status:** Ground-truth caliper validation remains **`VALIDATION_PENDING`**.

---

## 2. Batch Overview

| Metric Description | Value | Notes |
| :--- | :---: | :--- |
| **Total Candidates Detected** | **56** | Initial segmentation contours in Phase 6.1 |
| **Accepted Grain Candidates** | **46** | Assigned sequential IDs (`GRAIN_001`–`GRAIN_046`) |
| **Rejected Candidates** | **10** | Filtered by area/aspect ratio (`REJ_001`–`REJ_010`, all `REJECT_TOO_SMALL`) |
| **Successfully Measured Grains** | **45** | Clear boundary contours, status `MEASURED` |
| **Review-Required Grains** | **1** | Flagged for boundary contact (`GRAIN_037`, touching-ambiguous) |
| **Statistical Length Outliers** | **1** | Deviating $> +2.5\sigma$ from batch mean (`GRAIN_008`) |
| **Calibration Status** | **`UNCERTAIN`** | Detected scale object (206.0 px); diameter unconfirmed |
| **Empirical Validation Status** | **`VALIDATION_PENDING`** | Awaiting independent caliper measurement dataset |

---

## 3. Length Consistency Analysis

Measurements are presented for both **Population A** (all 46 accepted grains) and **Population B** (45 measured grains excluding touching-ambiguous `GRAIN_037`) to demonstrate sensitivity:

| Statistical Metric | Population A (All 46 Accepted Grains) | Population B (Sensitivity: 45 Measured Grains) | Unit |
| :--- | :---: | :---: | :---: |
| **Sample Size ($N$)** | **46** | **45** | grains |
| **Sample Mean ($\mu$)** | **65.2972** | **65.5382** | px |
| **Sample Median ($M$)** | **64.895** | **65.02** | px |
| **Sample Std Dev ($s$, $ddof=1$)** | **6.9036** | **6.783** | px |
| **Coefficient of Variation ($	ext{CV}\%$)** | **10.5726%** | **10.3498%** | % |
| **Minimum Length** | 54.45 | 54.64 | px |
| **Maximum Length** | 83.81 | 83.81 | px |
| **Range ($\max - \min$)** | 29.36 | 29.17 | px |
| **First Quartile ($Q_1$, 25th)** | 60.3125 | 60.77 | px |
| **Third Quartile ($Q_3$, 75th)** | 70.1275 | 70.33 | px |
| **Interquartile Range ($	ext{IQR}$)** | 9.815 | 9.56 | px |
| **5th Percentile ($P_5$)** | 56.0 | 56.09 | px |
| **95th Percentile ($P_{95}$)** | 79.0275 | 79.122 | px |
| **Statistical Outliers ($> 2.5\sigma$)** | 1 (`GRAIN_008`) | 1 (`GRAIN_008`) | count |

---

## 4. Width and Morphology Analysis

| Metric | Sample Mean | Sample Median | Description |
| :--- | :---: | :---: | :--- |
| **Minor Axis Width** | **17.75 px** | **17.53 px** | Minimum enclosing rectangle width |
| **Aspect Ratio ($	ext{Length} / 	ext{Width}$)** | **3.694** | **3.636** | Longitudinal elongation factor |
| **Mean Projected Area** | **916.3 px²** | **910.5 px²** | Pixel area enclosed by grain contour |
| **Mean Circularity ($4\pi A / P^2$)** | **0.4954** | — | Form factor reflecting slender geometry |
| **Mean Solidity ($A / A_{\text{hull}}$)** | **0.9427** | — | Boundary convexity profile |

---

## 5. Grain Review & Outlier Information

### 5.1 Measurement Review Required Grains
- **`GRAIN_037`**: Major axis = $54.45\text{ px}$, Minor axis = $15.56\text{ px}$, Aspect ratio = $3.50$.
  - *Reason:* Touches watershed segmentation partition boundary ridge in Phase 6.1. Its measurement is geometrically valid but flagged for visual review in Phase 6.4.

### 5.2 Statistical Length Outliers
- **`GRAIN_008`**: Major axis = $83.81\text{ px}$ ($> \mu + 2.5\sigma = 82.56\text{ px}$).
  - *Interpretation:* Atypical length within the batch sample. Flagged for review; **strictly NOT classified as a defective or broken grain**.

### 5.3 Rejected Candidates Summary
- **10 candidates** (`REJ_001`–`REJ_010`) were rejected during initial segmentation under rule `REJECT_TOO_SMALL` ($\text{Area} < 300\text{ px}$).
- Their areas range from $14.0\text{ px}^2$ to $208.0\text{ px}^2$.
- These rejected candidates are recorded in the candidate register for audit completeness and are excluded from batch intact-grain morphology statistics.

---

## 6. Categorization Engine Assessment

### Operational Categorization Result
- **Status:** **`CATEGORIZATION_PENDING`**
- **Category ID:** `UNASSIGNED_PENDING_APPROVAL`
- **Display Name:** `Categorization Pending (Unapproved Thresholds)`
- **Explanation:** Observed batch length CV is 10.57% (N = 46). No empirical consistency thresholds have been approved. All batch statistics are reported descriptively without speculative commercial grading.

### Threshold Governance & Pending Authorizations
In accordance with Version 2.2 of the approved plan, the system does not assert arbitrary commercial "good/bad" consistency thresholds. The candidate thresholds documented below remain in status **`PROPOSED_UNAPPROVED`** pending formal user authorization:

| Metric | Rule Target | Value | Operator | Status |
| :--- | :--- | :---: | :---: | :---: |
| Batch Length $	ext{CV}\%$ | Consistent tier threshold | $10.0\%$ | $\le$ | `PROPOSED_UNAPPROVED` |
| Batch Length $	ext{CV}\%$ | High variability tier threshold | $15.0\%$ | $>$ | `PROPOSED_UNAPPROVED` |
| Minimum Sample Size | Batch evaluation gating | $30$ | $\ge$ | `PROPOSED_UNAPPROVED` |
| Review Grain Fraction | Measurement review tolerance | $10\%$ | $\le$ | `PROPOSED_UNAPPROVED` |
| Outlier Fraction | $2.5\sigma$ Outlier tolerance | $5\%$ | $\le$ | `PROPOSED_UNAPPROVED` |

---

## 7. Calibration and Validation Disclaimers

> [!IMPORTANT]
> **Strict Scale Gating Disclaimer:**  
> Scale calibration status for this image is **`UNCERTAIN`** (reference coin detected at $206.0	ext{ px}$, but physical diameter is unconfirmed). No conversion to physical millimetres has been performed. All metrics are expressed strictly in pixels.

> [!NOTE]
> **Metrological Validation Status:**  
> Empirical validation against independent manual digital vernier caliper measurements is currently **`VALIDATION_PENDING`**. Automated accuracy cannot be claimed until certified caliper ground truth is collected.

> [!CAUTION]
> **Mandatory Disclaimer:**  
> This system reports image-derived morphological measurements and within-batch consistency. It does not provide certified commercial rice grades or determine moisture, aroma, cooking quality, nutritional value or chemical safety.
