# 31th Place Solution

Authors: Maciej Sypetkowski, Priyanshu Jain, Natalia Jaśkowska, KW, TS | votes 1 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/733711

## V171 — Takumi

V171, the model I developed, combines a particle-filter-based physical baseline with a residual deep learning model using TCNs and a Transformer.

Its weight in our final ensemble was:

$$
w_{\mathrm{V171}} = 0.1602264876517654
$$

| Metric | RMSE |
|---|---:|
| Raw OOF CV | 7.3150 |
| Projected OOF CV | **7.3136** |
| Public LB | **5.741** |
| Private LB | **7.775** |

### Particle Filter Baseline

We first estimated TVT by matching the GR log of each horizontal well against its corresponding type-well GR profile using a particle filter.

Before calculating the observation likelihood, we applied a three-point median filter to the type-well GR profile. We also tested mean and Gaussian smoothing, but the median filter performed best.

Unlike ordinary averaging, the median filter removes isolated spikes and measurement errors without excessively blurring sharp geological markers. This made it particularly suitable for GR-profile matching.

In a standalone particle-filter evaluation, the three-point median filter improved RMSE from **9.7865** without smoothing to **9.3029**.

### Self-Referencing with the Known Section

In addition to the type-well profile, we used the known section of each horizontal well as a well-specific GR reference.

We constructed a GR–TVT profile from the known $(TVT_{\mathrm{input}}, GR)$ pairs and blended it with the type-well profile:

$$
GR_{\mathrm{ref}}(t)
=
w(t)GR_{\mathrm{self}}(t)
+
\left(1-w(t)\right)GR_{\mathrm{typewell}}(t)
$$

The self-reference was given a larger weight where sufficient well-specific information was available. Outside its coverage, the model smoothly fell back to the type-well profile.

Because the self-reference comes from the same well and measurement environment, it is more robust to well-specific GR calibration and scale differences. It is also leakage-free because only the known section, which is available for both training and test wells, is used.

### Forward–Backward Smoothing

A forward particle filter processes the evaluation interval sequentially from heel to toe and therefore cannot use observations from later positions.

To incorporate information from the entire evaluation interval, we also calculated a forward–backward smoothed estimate.

Directly replacing the forward particle-filter prediction with the smoothed prediction was not consistently effective. It improved some difficult wells but could degrade wells that were already predicted accurately.

Therefore, V171 retained the forward particle filter as its baseline and provided the difference between the forward–backward estimate and the forward estimate as an additional input to the neural network:

$$
\Delta_i
=
TVT^{FB}_i-TVT^{PF}_i
$$

This allowed the model to learn when and where the smoothed estimate should be trusted instead of applying it unconditionally.

### Decomposing the Smoothing Correction

One of the most important ideas in V171 was not to pass the forward–backward correction as a single raw channel.

We first calculated the median correction over the evaluation interval of each well:

$$
\mathrm{level}
=
\operatorname{median}_{i\in\mathrm{eval}}(\Delta_i)
$$

We then removed this well-level median from each row:

$$
\mathrm{deviation}_i
=
\Delta_i-\mathrm{level}
$$

The `level` feature represents the overall magnitude and direction of the correction for the entire well. The `deviation` feature represents local departures from that well-level correction.

The original correction can be reconstructed as:

$$
\mathrm{level}+\mathrm{deviation}_i=\Delta_i
$$

Therefore, this decomposition preserves all information contained in the original correction while presenting it in a form that is easier for the neural network to use.

The model can separately learn decisions such as:

- whether the entire well should be shifted;
- whether the forward–backward correction should be mostly ignored;
- whether only a narrow local interval should be corrected.

Compared with providing the raw forward–backward correction as one channel, this decomposition improved projected OOF RMSE from **7.3462** to **7.3136**. It also reduced RMSE from **3.186** to **2.798** in the easiest-well quartile while approximately maintaining performance on the most difficult wells.

Using only `level` or only `deviation` could not reproduce the same performance. Both the well-level correction and the local structure were necessary.

### Spatial Information from Neighboring Wells

To include geological information unavailable from the target well alone, we estimated formation surfaces using neighboring training wells.

We fitted a quadratic surface to formation-top observations from nearby wells and calibrated its vertical offset using the known section of the target well. The model received:

- the difference between the surface-based TVT estimate and the particle-filter baseline;
- the surface fitting error;
- the distance to neighboring wells;
- the estimated surface curvature.

A major challenge was the difference between the spatial distributions of the CV and test wells. Under ordinary random cross-validation, neighboring training wells can be relatively close to a validation well. The test wells, however, may be located farther from the training wells.

A model trained only with dense spatial information can therefore overfit CV by placing too much confidence in neighboring wells.

To address this, we created surface features after excluding neighboring wells within radii of **0**, **2,500**, **5,000**, and **10,000 ft**. During training, an exclusion radius was randomly sampled for each batch.

This spatial augmentation exposed the model to both information-rich and spatially sparse conditions. It encouraged the model to trust the interpolated surface when neighboring information was reliable and fall back toward the particle-filter baseline when the nearest training wells were far away.

### Residual Learning with TCNs and a Transformer

The neural network did not predict absolute TVT directly. Instead, it learned the residual from the particle-filter baseline:

$$
r_i
=
TVT^{\mathrm{true}}_i-TVT^{PF}_i
$$

The final prediction was:

$$
\widehat{TVT}_i
=
TVT^{PF}_i+\widehat{r}_i
$$

This separation gave the two components distinct roles:

- the particle filter estimated the absolute geological position and the overall trajectory;
- the neural network learned relatively small corrections to the physical baseline.

This was more stable than predicting TVT directly and helped reduce accumulated drift toward the toe.

Each well was represented as an MD-ordered sequence of up to **160 tokens**. The token features included:

- MD, Z, and GR;
- forward differences of MD, Z, and GR;
- geometric trajectory rates;
- the particle-filter trajectory;
- the `level` and `deviation` components of the forward–backward correction;
- the formation-surface estimate;
- surface confidence and neighboring-well distance features.

The sequence model used the following architecture:

$$
\mathrm{TCN}
\rightarrow
\mathrm{Transformer}
\rightarrow
\mathrm{TCN}
$$

The first dilated TCN captured local patterns at multiple scales. The Transformer modeled long-range dependencies across the entire well. The second TCN refined the resulting residual trajectory at a local level.

In addition to the main residual objective, we used auxiliary losses for the first derivative, second derivative, and toe-endpoint residual. These objectives encouraged smooth trajectories and improved endpoint behavior.

### Summary

The main ideas behind V171 were:

- three-point median smoothing of the type-well GR profile;
- a self-referencing particle filter using the known section of each horizontal well;
- forward–backward smoothing used as a learnable correction rather than a fixed replacement;
- decomposition of the smoothing correction into well-level `level` and row-level `deviation`;
- spatial augmentation to reduce overfitting to the CV well distribution;
- residual learning with a TCN–Transformer–TCN architecture.

V171 achieved a projected OOF CV RMSE of **7.3136**, a Public LB score of **5.741**, and a Private LB score of **7.775**. Its weight in the final ensemble was **0.1602264876517654**.


---

## GeoFM Rate-Integrated Models — KW

I explored approaches designed to produce **complementary error patterns** for the ensemble rather than optimizing standalone CV alone.

I developed two closely related GeoFM models. Both used a TCN–Transformer sequence encoder and predicted the local TVT rate, `dTVT/dMD`, instead of directly predicting absolute TVT. The final trajectory was reconstructed by integrating the predicted rate from the last known TVT.

The two models shared almost the same backbone. Their main difference was how geological information from the paired and nearby type wells was represented.

During development, the best standalone GeoFM output achieved an OOF RMSE of approximately **7.413** using the direct `tvt_pred` / cost-gain output. However, for the final ensemble, we prioritized prediction diversity rather than standalone CV alone. The rate-integrated outputs had weaker individual RMSE but **provided more complementary error patterns relative to the existing ensemble members**.

| Model / Output                                 | Target / Role                                             | Loss                           | Architecture                                                          |   OOF RMSE | Global prior weight |
| ---------------------------------------------- | --------------------------------------------------------- | ------------------------------ | --------------------------------------------------------------------- | ---------: | ------------------: |
| **GeoFM v0.1 — best standalone**               | Direct `tvt_pred` / cost-gain, not used in final ensemble | Multi-task Huber               | TCN + Transformer + joint Type-Well memory Cross-Attention            | **~7.413** |                   — |
| **GeoFM v0.1 — ensemble output**               | Integrated `dTVT/dMD`                                     | Multi-task Huber, rate-primary | TCN + Transformer + joint Type-Well memory Cross-Attention            |  **8.294** |           **0.116** |
| **Dual-self-neighbor GeoFM — ensemble output** | Integrated `dTVT/dMD`                                     | Same                           | TCN + Transformer + separate paired / neighbor memory Cross-Attention |  **8.188** |           **0.061** |

The primary objective was a masked Huber loss on local `dTVT/dMD`, while integrated TVT and several trajectory-related quantities were used as auxiliary objectives.

### Type-Well Memory with Cross-Attention

In addition to the paired type well, we used spatially nearby type wells as geological context. Their XYZ positions, GR, TVT, and related features were compressed into a geological memory and accessed from the horizontal-well representation through Cross-Attention.

In **GeoFM v0.1**, the paired and nearby type-well information was compressed jointly.

For diversity, the **Dual-self-neighbor GeoFM** separated the paired type well and neighboring type wells during memory compression before combining them through Cross-Attention.

### Masked-GR Pretraining

Before supervised training, we randomly masked GR points and continuous spans and trained the encoder to reconstruct them.

The overall model flow was:

```text
Horizontal well + paired / nearby Type Wells + physical features
                              |
                         TCN + Transformer
                              |
                       Type-Well memory
                         /          \
                  GeoFM v0.1      Dual GeoFM
                  joint memory   paired / neighbor
                                 separate memories
                         \          /
                        Cross-Attention
                              |
                             TCN
                              |
                       predict dTVT/dMD
                              |
                integrate from last known TVT
                              |
                       final TVT curve

                   + masked-GR pretraining
```

Although the models produced several prediction heads, the outputs selected for our final ensemble were the **pure rate-integrated trajectories**, `tvt_pred_rate_integrated`.

The main motivation was **ensemble diversity**. Although our best standalone GeoFM output reached approximately **7.413 OOF RMSE**, the rate-integrated predictions provided more complementary error patterns relative to the other ensemble members. For this reason, **despite their lower standalone accuracy**, we selected the **8.294** and **8.188** rate-integrated outputs for the final ensemble, and both retained non-zero weights in the final eight-model pool.


---

## Dynamic Ensemble — KW

Our final model pool contained eight predictions with different architectures and error characteristics.

A standard linear ensemble assigns the same model weights to every well and every position:

$$
TVT_i^{\mathrm{fixed}}
=
\sum_{k=1}^{8} w_k TVT_{i,k}
$$

However, we found that the relative strength of each model was **position-dependent**. A model that worked well close to Prediction Start was not necessarily the best model farther along the lateral.

We therefore developed a **segment-wise Dynamic Ensemble** that adapted the model weights along each well.

### Segment-Wise Model Ranking

Each prediction interval was divided into **16 relative-position segments**:

```text
PS |-- segment 1 --|-- segment 2 --| ... |-- segment 16 --| Toe
        weights w1       weights w2              weights w16
```

For each segment, we constructed features using only the eight candidate predictions. These included:

- local trajectory trends;
- disagreement and spread between models;
- pairwise differences between candidate predictions;
- relative position within the well.

An **ExtraTrees regressor** then predicted the relative error rank of the eight models for each segment:

$$
r_{s,k}^{\mathrm{pred}}
=
f_{ET}(x_s)_k
$$

where `s` denotes the segment and `k` denotes the candidate model.

The final configuration used **16 segments and 576 prediction-derived features**.

Importantly, the Dynamic Ensemble did **not predict a new TVT trajectory directly**. Instead, it learned which of the existing candidate trajectories was more likely to be reliable at each part of the well.

### From Model Rank to Ensemble Weight

The predicted ranks were converted into dynamic weights using SoftMax:

$$
d_{s,k}
=
\mathrm{SoftMax}\left(-r_{s,k}^{\mathrm{pred}}/T\right)
$$

A model predicted to have a better rank therefore received a larger weight in that segment.

To make the ensemble more robust, we retained the global linear ensemble as a prior and mixed it with the dynamic weights:

$$
w_{s,k}
=
(1-\alpha)w_k^{\mathrm{prior}}
+
\alpha d_{s,k}
$$

We used:

$$
\alpha = 0.5,
\qquad
T = 0.12
$$

Thus, **50% of the final weight came from the global ensemble prior and 50% from the position-dependent model ranking**.

The final prediction was:

$$
TVT_i^{\mathrm{dynamic}}
=
\sum_{k=1}^{8} w_{s(i),k} TVT_{i,k}
$$

where `s(i)` denotes the segment containing row `i`.

The key idea was to model **position-dependent reliability** rather than using a single global weight for each model.

### Validation

Because the ensemble model itself can overfit OOF predictions, we evaluated the full procedure using a **five-fold outer split by well**. For each fold, the ExtraTrees rank model was trained without the held-out wells and evaluated on those untouched wells.

| Metric | Score |
|---|---:|
| Fixed eight-model OOF RMSE | **6.0253** |
| **Dynamic Ensemble OOF RMSE** | **5.8795** |
| OOF improvement | **−0.1458 ft (−2.42%)** |
| **Private LB** | **6.763** |

Overall, the Dynamic Ensemble improved OOF RMSE from **6.0253 to 5.8795**, corresponding to a **0.1458 ft (2.42%) improvement** over the fixed linear blend.

The final Dynamic Ensemble achieved a **Private LB score of 6.763** and was used for our final submission.