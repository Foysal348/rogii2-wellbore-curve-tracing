# 🥉PhysioNet 98th place solution Training+Inference

id 669620 | votes 6 | PhysioNet - Digitization of ECG Images

TRANING + INFERENCE CODE --> https://www.kaggle.com/code/kirderf/physionet-98th-place-solution-training-inference

End-to-end summary (final 98th place solution)
Pipeline overview (training → inference):

Train source-suffix classifier on training images to predict the acquisition source (0001–0012).
Inference on test images: optional source‑aware preprocessing → Stage 0 (alignment) → Stage 1 (grid rectification) → Stage 2 (Net3 signal extraction) → submission CSV.

Key results: Public 18.44 / Private 18.33 (98th place).

Why it works (high level):

Stage 0/1 explicitly correct camera geometry and grid alignment, which is the dominant error source in this competition.
Stage 2 (Net3) focuses on waveform extraction once the geometry is consistent.
Source‑aware preprocessing reduces grid/lead distortion on out‑of‑distribution sources, improving SNR and lead consistency.

Why eca_nfnet_l0 works well here:

Strong texture + edge sensitivity for ECG grids and lead patterns, with stable feature scales (NFNet design).
ECA attention improves channel selection without heavy overhead, which helps distinguish subtle source‑style differences.
Performs well at small resolution (256) with high class imbalance (source classes), making it efficient and accurate for the classifier.
Data flow (simplified): test.png → source classifier → preprocess_by_source → stage0 → stage1 → stage2 → series → submission.csv