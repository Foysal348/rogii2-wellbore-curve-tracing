# PB 352th Sol. |  2Stage CNN/LSTM/Transformer/LGB

Authors: yukiZ | votes 2 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/733162

I would like to express my gratitude to the organizers for hosting this competition.

Although I initially viewed this as a simple regression problem, I thoroughly enjoyed the process as I delved deeper, expanding my domain knowledge and exploring a wider range of solution strategies. I found it particularly engaging to tackle the highly challenging case of "91b301ce"—which yielded an OOF RMSE of 7.9061 yet showed an RMSE of 33.72288—as it really made me think about the best approach to take.

```
While I wouldn't say I am not a domain expert, I found this to be a fascinating area of ​​the field. Drilling operations like this—which penetrate the Buda Limestone, pass through the Lower Eagle Ford Shale (EGFDL), and seem poised to break through the Upper Eagle Ford Shale (EGFDU)—raise compelling business questions, such as whether the target "pay zone" was successfully reached.
```

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3802145%2F9b064416679709fd1417ea3b111550f5%2F91b301ce.png?generation=1785986516190998&alt=media)




# 🔶TLDR
My strategy for this competition was to build a Two-Stage "Virtual Geosteering" architecture. Given the complex stratigraphic cross-cutting (e.g., unintended drops into the BUDA layer) and physics tracker failures caused by severe sensor noise, I believed that directly predicting TVT with a single model was insufficient. Therefore, I designed a pipeline that explicitly predicts tracker confidence (Stage 1) and utilizes a massively diverse multi-objective ensemble (Stage 2) to robustly navigate the drill trajectory.

* **[1. Data Prep & FE]**
Extracting over 190 robust features by combining physics-based trackers (Particle Filter, Beam Search, NCC) and 3D spatial geometry (Formation Plane KNN, Dip Field, Tortuosity).

* **[2. CV Strategy]**
Implementing a Stratified Group K-Fold based on KMeans clustering of well-level target statistics (mean, std, length) to ensure a uniform distribution of difficulty across folds.

* **[3. Stage 1: Meta-Classifier]**
Training a dedicated LGBM classifier to predict the error probability (5 ordinal bins) of the physics trackers using specialized meta-features (e.g., bimodal cost ratio, divergence rate), isolating these sensitive features from Stage 2.

* **[4. Stage 2: Multi-Objective Ensemble]**
A massive ensemble of 24 LGBM variants—diversified by 7 target views (Relative Depth, Absolute Depth, SG/Butterworth filters) and various loss functions (L1, L2, Huber, Quantile)—alongside 3 PyTorch Deep Sequence models (1D-CNN, Bi-LSTM, Transformer), optimally blended via SLSQP.

* **[5. Inference & Post-Process]**Final trajectory refinement using a robust IRLS Cauchy polyfit, coupled with a depth-dependent "Isolation Hedge" that dynamically falls back to the Particle Filter's prior in highly uncertain, isolated zones.


# 🔶(0)Overall pipeline

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3802145%2F805c24407dcbfd253363b77edc033718%2Fmermaid-diagram-2026-08-06-120230.png?generation=1785985406387928&alt=media)

# 🔶**[1. Data Prep & FE]**
* **[Context & Challenges]**
     * The nature of this competition goes beyond standard tabular data; it is fundamentally a 1D-SLAM (Simultaneous Localization and Mapping) problem for a drill navigating subsurface space. The most significant hurdles were severe sensor noise (GR gain/level fluctuations), sudden stratigraphic cross-cutting (fault jumps), and the collapse of physics trackers caused by the drill "porpoising" out of the target pay zone (e.g., EGFDL).

* **[Ingenuity & Key Approaches]**
     * I engineered a robust set of over 190 features. The following three approaches were particularly impactful:
     * Physics Trackers Multiplexing: Instead of relying on a single algorithm, I ran multiple trackers in parallel—Particle Filter (run_pf_ancc, run_pf_z), 7 variants of Beam Search with varying rigidities (BEAMS), and Multi-scale NCC (Normalized Cross-Correlation). By comparing them, I extracted the "tracker disagreement" (tracker_agreement_std) to gauge local uncertainty.
     * Spatial Structure Modeling (Spatial Imputers): I used KNN to estimate the Formation Planes from neighboring wells. Most notably, I implemented a DipField class to extract the expected local stratigraphic dip  from adjacent trajectories, integrating it as a prior into the Particle Filter to ensure spatial continuity.
     * 3D Borehole Geometry: Rather than just looking at depth, I modeled the "bending" of the drill path by introducing 2nd and 3rd-order geometric meta-features like Tortuosity (path-to-chord ratio), Azimuth, and Dogleg Severity (DLS).

# 🔶**[2. CV Strategy]**
* **[Context & Challenges]**
     * Because the evaluation length and trajectory difficulty varied drastically across wells, a standard GroupKFold resulted in highly skewed target distributions among folds. This caused a complete lack of correlation between Local CV and the Public LB, making it tempting (but dangerous) to overfit the LB.

* **[Ingenuity & Key Approaches]**
     * To solve this, I implemented a KMeans-based Stratified Group K-Fold:
     * Extracted target statistics for each well (target_mean, target_std, eval_len) and standardized them.
     * Clustered the wells into 15 difficulty/characteristic strata using KMeans.
     * Conducted "Seed Hunting" by simulating splits across 100 random seeds to find the single best_seed that minimized the variance of the target means across all folds. This stabilized the CV, making it highly reliable.

# 🔶**[3. Stage 1: Meta-Classifier]**
* **[Context & Challenges]**
     * The model needed to know when the physics trackers were getting lost. However, feeding noisy derivative features (like local dip or GR gradients) directly into the final Stage 2 regressor caused severe data leakage and overfitting, destabilizing the predictions.

* **[Ingenuity & Key Approaches]**
     * I adopted a Two-Stage architecture with Strict Encapsulation / Isolation:
     * Isolating Meta-Features: I computed highly sensitive metrics like GR zero-crossings (complexity), divergence from the Typewell (OOD detection), apparent tracker dip (pf_implied_dip), and the algorithm's internal struggle (pf_std_gradient). These were stored in df_s1_extra, used only during Stage 1 training/inference, and completely hidden from Stage 2.
     * Target Discretization: Instead of predicting the exact residual of the tracker, I binned the pf_ancc_d errors into 5 ordinal bins (e.g., safe zone within ±5ft, critical misses beyond ±15ft). Stage 1 was trained as an LGBM Classifier. I then passed only the calibrated 5D probability distributions to Stage 2, enabling safe and robust "Dynamic Routing".

# 🔶**[4. Stage 2: Multi-Objective Ensemble]**
* **[Context & Challenges]**
     * Even with error probabilities from Stage 1, a single regressor (with a single loss function) struggles to simultaneously resolve conflicting uncertainties: massive fault jumps, macro regional dips, and micro porpoising. A single model tends to compromise, predicting a "safe median" that fails to capture the true trajectory.

* **[Ingenuity & Key Approaches]**
     * The crown jewel of this solution is the Massively Diverse 24 LGBM + 3 PyTorch Ensemble:
     * Target Diversification (7 Views): I prepared 7 different interpretations of the ground truth: TVT (relative depth), absolute depth , damped absolute depth , and signal-processed variants (Savitzky-Golay, Butterworth) to explicitly remove high-frequency noise.
     * Loss Function Diversity: For the targets above, I trained 24 parallel LGBM variants utilizing L2 (captures mean), L1 (robust to fault jumps), Huber (outlier resistant), and Quantile regressions (0.25/0.50/0.75 for upper/lower uncertainty bounds).
     * Deep Sequence Models: To overcome the limitations of tabular GBDT models, I built PyTorch models that take sequential context into account: 1D-CNN (local waveform extraction), Bi-LSTM (context tracking), and a Transformer Encoder (global attention).
     * SLSQP Blend & Overcoming GR Gain: The models were optimally blended using SLSQP to maximize the spatial LSO (Leave-Space-Out) score. Right before Stage 2, I also injected a "Local Z-Score MACD" feature (gr_z_mismatch_macd_10_100) that effectively eradicates the GR level/gain problem, allowing the models to evaluate waveform shape mismatch purely.

# 🔶**[5. Inference & Post-Process]**
* **[Context & Challenges]**
     * While the ensemble pushed the accuracy to its limits, ML models are notoriously prone to "non-physical hallucinations" (erratic, impossible trajectories)—especially near the "toe" of the well or in spatially isolated regions where no neighboring well data is available.

* **[Ingenuity & Key Approaches]**
     * I applied two layers of domain-knowledge-based safeguards at the very end:
     * IRLS Cauchy Polyfit (Robust Global Trend): I applied a 4th-order polynomial fit to the predicted absolute trajectory using Iteratively Reweighted Least Squares (IRLS) with a Cauchy weight function. By gently ramping the predictions toward this robust trend near the end of the well, I suppressed unrealistic drill curves.
     * Depth-Dependent Explicit Isolation Hedge: I combined spatial isolation (isolation_score) with the drilling progression (md_t / md_max). Once the model enters a highly uncertain, unmapped region, this mechanism dynamically forces a fallback (hedging) to the purely mathematical Particle Filter prior (pf_t). The philosophy here was simple: "When the ML goes blind, trust the physics."