# 51st place solution

id 672944 | votes 1 | PhysioNet - Digitization of ECG Images

# 3-Stage Pipeline with Robust Signal Extraction

First of all, thanks to the organizers for hosting this rerun of the ECG digitization challenge. Here is an overview of our team's approach.

## Overview
Our solution breaks the problem down into three distinct sub-tasks:
1.  **Stage 0: ROI Extraction & Orientation:** Locating the ECG chart and correcting perspective.
2.  **Stage 1: Rectification:** Unwarping the image to correct non-linear paper deformations.
3.  **Stage 2: Segmentation:** Predicting the probability map of the signal trace.

**Key Improvement:** The critical difference in our final submission lies in our **Signal Extraction (Post-processing)** strategy (`fill_pro.py`), where we replaced simple peak detection with Gaussian smoothing and advanced interpolation to handle broken signal lines and noise.

---

## 1. Preprocessing & Source Classification
We noticed that the test set contains images from various sources (scanners, photos, different resolutions). Applying the same preprocessing to all images hurts performance.

*   **Source Classifier:** We trained an `EfficientNet-B2` to classify the image "source" (12 classes).
*   **Adaptive Preprocessing:** Based on the predicted source ID, we apply specific OpenCV operations:
    *   **CLAHE:** For low-contrast images.
    *   **Gray-world White Balance:** For photos with color casts.
    *   **Bilateral/Median Filtering:** For noisy scans.
    *   **Background Removal:** Using morphological opening (Lab color space) to remove uneven lighting.

## 2. The Pipeline Architecture

### Stage 0: Global Alignment (Homography)
*   **Model:** ResNet34 Encoder.
*   **Task:** Predicts keypoints (corners/anchors) and orientation.
*   **Action:** We calculate a Homography matrix to warp the input image into a standard coordinate system. This handles rotation and perspective distortion.

### Stage 1: Fine-Grained Rectification
*   **Model:** U-Net style architecture.
*   **Task:** Detects the grid lines (horizontal and vertical) and grid intersections.
*   **Action:** We use the predicted grid points to create a dense flow map. Using `torch.nn.functional.grid_sample`, we "unwarp" the image. This is crucial for photos of paper that is curved or folded, ensuring the time-axis is linear.

### Stage 2: 1D Signal Segmentation
*   **Model:** ResNet34 Encoder + `CoordUnetDecoder`.
*   **Feature:** We inject Coordinate Convolutions (`CoordConv`) in the decoder to help the model understand the spatial position of the signals (since ECG leads have fixed positions).
*   **Output:** A probability map (Heatmap) of the signal trace.

---

## 3. The "Secret Sauce": Robust Signal Extraction (`fill_pro`)

In the baseline approach, extracting the time series from the Stage 2 heatmap was done via a simple `argmax`. However, this fails when:
1.  The ink is faded (missing signal).
2.  There is noise (salt-and-pepper artifacts).
3.  The line is jagged.

We implemented a robust extraction algorithm (`fill_pro.py`) that significantly improved our SNR score.

### A. Gaussian Probability Smoothing
Before extracting the coordinates, we apply a Gaussian Blur to the probability map output by the model.

*   **Why:** The raw pixel predictions can be noisy. Blurring aggregates local evidence, making the `argmax` (peak detection) much more stable and continuous.
*   **Parameters:** We tuned `sigma=0.29` and `threshold=0.11` for the best leaderboard performance.

### B. Handling Signal Gaps (Interpolation vs. Zero-Filling)
The baseline approach filled missing data (where model confidence < threshold) with the `zero_mv` (isoelectric line). This causes massive penalties in the SNR metric because a missing peak is treated as a flat line (high error).

We replaced this with **Linear/Spline Interpolation**.

*   **Impact:** If a QRS complex has a gap in the middle due to poor scanning, interpolation connects the dots, preserving the shape much better than dropping to zero.

### C. Einthoven's Law Correction
We apply a physics-based constraint for the limb leads. According to Einthoven's Law, Lead II should equal Lead I + Lead III. We calculate the error between the measured leads and distribute this error to correct the signals.

This post-processing step ensures the extracted signals are electrically consistent, acting as a powerful regularizer against noise in any single lead.

---

## 4. Summary of Parameters
For the final submission, we used the following configuration in `fill_pro`:
*   **Smoothing:** Gaussian (`sigma=0.29`).
*   **Interpolation:** Linear (`scipy.interpolate.interp1d`).
*   **Threshold:** `0.11` (Pixels with probability below this are treated as missing and interpolated).
*   **Post-Smoothing:** Savitzky-Golay filter (`window=7`, `poly=2`) applied to the final 1D series to remove high-frequency digitization noise.