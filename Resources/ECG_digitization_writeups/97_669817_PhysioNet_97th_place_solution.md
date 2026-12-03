# PhysioNet | 97th place solution

id 669817 | votes 5 | PhysioNet - Digitization of ECG Images

# Acknowledgements
I would like to thank [PhysioNet](https://www.kaggle.com/competitions/physionet-ecg-image-digitization) and Kaggle for organizing this competition. This was my first medal, so it is especially memorable for me.
I would also like to give special thanks to [@hengck](https://www.kaggle.com/hengck23) for sharing the overall pipeline. Thanks to hengck’s well-organized pipeline, the code released toward the end of the competition was easy to read, making experimentation and iteration much smoother.

---
# Summary
- This solution is based on hengck’s pipeline:<br>
Stage 0 (alignment) -> Stage 1 (grid rectification) -> Stage 2 (Net3 signal extraction)
- For each image segment type (e.g., “0001”, “0003”, …), I explored different preprocessing methods and applied improvements that enhance the weaknesses of each image type.
- Preprocessing was applied at two points: before Stage 0 and before Stage 2.
- The submission code can be found [here](https://www.kaggle.com/code/sasaleaf/physionet-97th-place-solution-cleaning-image).

| Segment        | Baseline preprocessing (before stage0)       | Changes before stage0                                                                  | Changes before stage2  | My score   | Gain vs baseline |
| -------------- | -------------------------------------------- | -------------------------------------------------------------------------------------- | ---------------------- | ---------- | ---------------- |
| CV “0001”      | -                                            |                                                                                        |                        | 21.103     | +0               |
| CV “0003”      | Contrast correction                          |                                                                                        |                        | 19.816     | +0               |
| CV “0004”      | -                                            |                                                                                        | + Color grid lines red | 18.237     | +0.766           |
| CV “0005”      | Illumination correction, contrast correction |                                                                                        |                        | 20.612     | +0               |
| CV “0006”      | Bilateral blur, illumination correction      | + Stronger bilateral filtering for moiré removal<br>+ Stronger illumination correction |                        | 18.293     | +2.115           |
| CV “0009”      | Illumination correction, median blur         | + Contrast correction<br>- Median blur                                                 |                        | 19.044     | +0.430           |
| CV “0010”      | Illumination correction, contrast correction |                                                                                        |                        | 20.428     | +0               |
| CV “0011”      | Contrast correction                          |                                                                                        |                        | 19.671     | +0               |
| CV “0012”      | -                                            |                                                                                        | + Color grid lines red | 17.532     | +1.208           |
| **CV Mean**    |                                              |                                                                                        |                        | **19.415** | **+0.502**       |
| **Public LB**  |                                              |                                                                                        |                        | **18.47**  | **+0.26**        |
| **Private LB** |                                              |                                                                                        |                        | **18.325** | **+0.242**       |

- The LB comparison is for reference only, as an [alejopaullier's model](https://www.kaggle.com/code/alejopaullier/physionet-image-multi-class-train) was used to classify image types.
- CV scores were computed using 50 training samples (sort=False).
- The baseline is based on [tonylica’s code](https://www.kaggle.com/code/tonylica/physionet-ecg-streamlined-inference).

---
# Processing by Image Type
## 0001
- Using the public baseline, this image type achieved the highest score among all types, so I did not apply any modifications and used this score as the target.

## 0003, 0011
- I tried stain removal preprocessing, but it did not improve the score. I believe hengck’s model was designed to perform well even on noise-augmented data.
- Since these types already had relatively high scores, I did not spend much time further optimizing them.

## 0004, 0012
- Although the only difference between “0004” and “0003” is whether the image is color, there was a score gap of more than 2, so I believed improvement was possible.
- I tried applying the same preprocessing used for the color versions (“0003”, “0011”) in the baseline, but both CV and LB scores decreased.
- I then focused on the fact that the key difference from “0003” and “0011” was whether the grid lines were red.
  - Overlaying a fixed red grid mask had almost no effect.
  - **Detecting thin black lines and converting them to red** (assuming they correspond to grid lines) improved the CV score by about +1 for both “0004” and “0012”, and also improved the LB score.
![](https://www.googleapis.com/download/storage/v1/b/kaggle-forum-message-attachments/o/inbox%2F11715915%2Fda30da983319f96bced87d5bd5f797a8%2Fpseudo_red_grid.png?generation=1769260054934989&alt=media)

## 0005, 0009, 0010
- I attempted several improvements for “0005” and “0010”, but could not surpass the baseline.
- Since their baseline scores were already high (second only to “0001”), I did not explore them extensively.
- Applying the preprocessing used for “0005” and “0010” to the similar type “0009” resulted in slight improvements in both CV and LB scores.

## 0006
- The original images contain moiré patterns where colors change periodically every few pixels. When applying projective transformation at Stage 1, these periodic stripe patterns were amplified.
- To address this, I strengthened **the bilateral filter to remove moiré patterns** while preserving grid lines and signal lines.
- Combined with the original illumination correction that removes spatial color variation, this led to about +2 improvements in CV, and also improved the LB score.
![](https://www.googleapis.com/download/storage/v1/b/kaggle-forum-message-attachments/o/inbox%2F11715915%2F0be85d8bc5ce0ec3861663b26392ae36%2Fmoire_removed.png?generation=1769260035287814&alt=media)