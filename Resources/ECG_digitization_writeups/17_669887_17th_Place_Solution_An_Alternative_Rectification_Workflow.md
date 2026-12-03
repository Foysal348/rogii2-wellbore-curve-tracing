# 17th Place Solution: An Alternative Rectification Workflow

id 669887 | votes 12 | PhysioNet - Digitization of ECG Images

Thanks to the organizers and Kaggle staff for this fun competition. I also want to thank @hengck23 for the multi-stage pipeline idea. My solution follows that framework but uses a different implementation for image rectification, which is the main part I want to share here.

## Summary of Solution
* Single-fold model pipeline (no ensemble).
* Final submission takes approximately < 1.5 hour to run.
* Hardware: All models were trained on a single RTX 4080 GPU (16GB).

### Pipeline Stages:
1.  **Homography Transform** (Non-ML)
2.  **Grid-Level Rectification**
3.  **Line Intensity Segmentation**
4.  **Signal Extraction** (from predicted intensity maps)


## 1. Homography Transformation
It seems many teams addressed this stage with an ML model, I implemented a solution utilizing **OpenCV** only:
* **Keypoint Detection:** I masked a common template and detected **SIFT keypoints** from both the template and the target image. The text headers at the top of the plots are actually useful for alignment.
* **Matching:** Keypoints were matched and filtered using **RANSAC** with a large pixel error threshold for warped paper.
* **Alignment:** Applied the resulting Homography Transform (cv2.perspectiveTransform) to align the image to the template plane at a consistent scale.


<div align="center">
  <p><strong>Template Mask</strong></p>
  <img src="https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3964695%2Fe52b6ddc5cfcbcf889784608aa5d8fe2%2Ftemplate.png?generation=1769271432651110&alt=media" width="400">
</div>

| Detected Keypoints & Matching | Homography-rectified image with overlaid template grid points |
| :---: | :---: |
| <img src="https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3964695%2Fd004b7d7eb1f304e4dab469bc9b73cdd%2Foutput.png?generation=1769271314756734&alt=media" width="600"> | <img src="https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3964695%2F2cdd06c301b32255fb4d136901e5f420%2Fplane_transformed_with_grid.png?generation=1769287934983286&alt=media" width="400"> |

## 2. Grid-Level Rectification
This stage focuses on detecting grid points at a sub-pixel level and matching them to the template grid:
* **Model & Inference:** I trained a segmentation model to predict grid point probabilities. During inference, I used the monai sliding window function to predict at the original resolution, subsequently deriving coordinates via **weighted local probabilities** to achieve sub-pixel accuracy.
* **Generalization:** Strong augmentation on '0001' images enabled the model to generalize well to other types. Consequently, labels were simply extracted as integer grid points from the '0001' set, requiring no further label generation.
* **Filtering:** I also predicted a channel for the **line mask probability**. This is used to filter out false-positive grid points that often appear close to the signal lines.
* **Grid Assembly:** After Homography Transformation, many points align closely with the template. I used these to build a structured grid and matched the detected points accordingly.
* **Rectification:**  PyTorch's grid_sample with bilinear interpolation to perform the final non-rigid warp.

<img src="https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3964695%2F1043ab97808af33ede4982f38095c931%2Fpredicted_gridpoints.png?generation=1769286441688794&alt=media" width="800">
<img src="https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3964695%2F3f5c63d512aa0040b05bf098ade21004%2Ffilter_gridpoints.png?generation=1769286349015949&alt=media" width="800">
<img src="https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3964695%2F5e60d97902e9c3b0493cbc37f165cb87%2Fgrid_alignment.png?generation=1769286832445608&alt=media" width="800">

## 3. Line Pixel Segmentation
* **Ground Truth:** Masks were generated from a modified `ecg-image-kit` plotting function, where probability is calculated based on pixel intensity.
* **Training:** I trained the segmentation model using a 512-pixel window on the grid rectified images.
* **Inference:** Applied **sliding window prediction** to process the full (1700 x 2200) image.


## 4. Signal Extraction
I built a regression model to predict sub-pixel level coordinates directly from the segmentation mask.

### Model Architecture
```
Input: (B, 1440, 1968)                   # [Batch, Height, Width]
---------------------------------------------------------------------------
1. Vertical 2D Conv Encoder (Collapse Height)
   (B, 1, 1440, 1968)  -->  (B, 512, 1968)  # Height is squashed to 1
2. CNN & Transformer with ROPE (Mix Context)
   (B, 512, 1968)      -->  (B, 512, 1968)  # Temporal/Lead mixing (no shape change)
3. Refinement (Skip Connection)
   (B, 1024, 1968)     -->  (B, 512, 1968)  # Merge original + mixed features
4. Upsampling (Double Width)
   (B, 512, 1968)      -->  (B, 256, 3936)  # Pixel Shuffle
5. Heatmap & Soft-Argmax (Final Projection)
   (B, 256, 3936)      -->  (B, 4, 256, 3936) # Split into 4 Leads & 256 Bins
---------------------------------------------------------------------------
Final Output: (B, 4, 3936)               # [Batch, Leads, Y-Coordinates]
```

### Training & Performance
Two losses were used: **MSE loss** for the predicted y-coordinates and **SNR loss** for the converted signal values.

* **Pre-training:** The model was pre-trained on ground truth masks from the PTB-XL dataset. Validation SNR reached **30dB** when using competition ground truth line intensity as input. This stage took ~10 hours to converge on a single GPU.
* **Fine-tuning:** I fine-tuned the model on the predicted line probability masks. Fine-tuning required only a few epochs before overfitting.
* **Results:** Local Validation Performance dropped to **~25-26dB** during fine-tuning, primarily limited by the quality of the predicted probability masks from the previous stage.