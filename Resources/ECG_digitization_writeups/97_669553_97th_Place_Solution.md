# 97th Place Solution

id 669553 | votes 8 | PhysioNet - Digitization of ECG Images

Thanks to the organizers for this fun competition. This is our writeup for **PhysioNet - Digitization of ECG Images**. We did not train new models. We focused on a clean inference pipeline and a small ensemble that is stable on many kinds of ECG scans.

## Overview

The competition gives an ECG image and asks us to output the ECG signal values in a CSV file. Our approach follows a simple idea: first make the image “clean and aligned”, then extract wave pixels, then convert pixels into signal values. After that, we run the same pipeline three times with small variations and average the results.

## Pipeline Architecture

Our solution uses a 3-stage pipeline and runs it with 3 different input views.

```text
ECG image
  -> Stage 0: alignment (rotation / position)
  -> Stage 1: grid rectification (make the paper grid straight)
  -> Stage 2: waveform digitization (predict waveform pixels)
  -> pixel-to-signal conversion (mv_to_pixel, zero_mv)
  -> optional signal smoothing + simple ECG constraint
  -> build submission rows (id, value)
```

## Stage 0 / Stage 1 (Preprocessing)

For Stage 0 and Stage 1 we reuse public weights. Stage 0 normalizes the image geometry, and Stage 1 rectifies the ECG grid. This helps Stage 2 see a consistent layout.

In this notebook we keep all models in eval mode and use AMP (`autocast`) for faster inference.

## Stage 2 (Digitization)

Stage 2 predicts waveform pixels for the 4 ECG rows. In our code this model is `Net3`, which uses a `resnet34` encoder and a UNet-style decoder. We apply `sigmoid` to the model output and convert it to a waveform using `pixel_to_series`.

To convert pixels into mV values, we use the `zero_mv` reference lines and a pixel-to-mV scale. We use two close scales (78.5 and 78.8) as a small diversity trick.

## Three Branches (Input diversity)

We run the full pipeline three times per image. The goal is to make three reasonable predictions that are not identical.

Branch A uses a grayscale-based enhancement. We convert the image to grayscale, denoise it, and apply CLAHE to increase contrast. This can make faint traces easier to see.

Branch B uses the original image without extra preprocessing. This baseline is usually the most stable.

Branch C uses an HSV-based enhancement. We denoise the V channel and apply CLAHE with an adaptive clip limit. This often helps on scans with uneven lighting.

## Signal Refinement (Post-processing)

We apply light post-processing on some branches.

First, we sometimes use Savitzky–Golay smoothing (`savgol_filter`, window 7, poly 2). This reduces small noise but keeps most wave shape.

Second, we sometimes apply a simple ECG rule (Einthoven’s law). Lead II is close to Lead I plus Lead III. We compute the error and distribute it with `alpha = 0.33`. The notebook handles length mismatch safely, so this step does not crash.

We do not force the same post-processing on every branch. Keeping differences between branches is important for the ensemble.

## Building the Submission

The pipeline produces a 4-row signal layout. Each row contains multiple leads placed next to each other, so we split each row into segments and map them back to the standard 12-lead names. We also use the long rhythm strip (Lead II) as the full-length Lead II signal.

For each lead in `test.csv`, we make sure the signal length matches `number_of_rows`. If lengths differ, we resample with `np.interp`. We then write three intermediate files (`submission_a.csv`, `submission_b.csv`, `submission_c.csv`).

## Ensemble Strategy

We combine the three intermediate submissions with a weighted average (after aligning by `id`). These are the weights used in the notebook:

| Branch | Preprocess         | Savgol | Einthoven (dw) | mv_to_pixel | Weight |
| ------ | ------------------ | ------ | -------------- | ----------: | -----: |
| A      | grayscale guidance | yes    | yes            |        78.5 |  0.325 |
| B      | none (baseline)    | no     | no             |        78.5 |  0.350 |
| C      | change color (HSV) | yes    | yes            |        78.8 |  0.325 |

## What Worked

1. Using a clean and stable 3-stage pipeline (align -> rectify -> digitize) was a strong baseline.
2. Keeping one branch as “no preprocess” (Branch B) helped a lot on hard scans where heavy enhancement can hurt.
3. Using two different preprocessing styles (grayscale guidance and HSV change) gave useful diversity.
4. Light refinement (Savgol + Einthoven) helped on some cases, but we only applied it to some branches to keep diversity.
5. A simple weighted average was enough to improve stability without making the notebook complex.

## What Didn’t Work (for us)

We did not train models end-to-end in this solution. We stayed close to the public weights and focused on inference.

We also found that using too much post-processing everywhere can reduce diversity. For example, if all branches are smoothed in the same way, the final average can become less robust on sharp peaks.

Finally, we did not build a large ensemble of many different models. We aimed for a fast notebook that is easy to run and share.

## Reproducibility / Environment

This solution was designed to run as a Kaggle notebook with GPU (we used a single GPU setup). The notebook removes TensorFlow to avoid package conflicts and uses AMP (`autocast`) for faster inference. Running the notebook top to bottom will produce `submission.csv`.

## Acknowledgements

Thanks to the organizers and to the Kaggle community. Our pipeline is built on top of public notebooks and public weights, which made a strong baseline possible.
