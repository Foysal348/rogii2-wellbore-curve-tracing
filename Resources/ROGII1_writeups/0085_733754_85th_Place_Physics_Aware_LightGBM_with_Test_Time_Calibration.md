# 85th Place - Physics-Aware LightGBM with Test-Time Calibration

Authors: Myo Min Htet(wnp)🇲🇲, karnezz, Zejun_, SpeedSci, Mirza Yasir Abdullah Baig | votes 1 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/733754

Hi everyone,

Our main idea was to treat this problem as more than a standard tabular regression task. Instead of predicting TVT directly from the raw well measurements, we first generated multiple physically and geologically meaningful trajectory candidates, and then used LightGBM to learn when each candidate should be trusted.

The overall pipeline was:

Well Data → Geological/Physics Candidates → Feature Engineering → LightGBM → Structural Post-Processing → Test-Time Calibration

Most of our improvements came from feature engineering and geological priors rather than from increasing model complexity.

1-Feature Engineering

Feature engineering was the most important part of our solution.

We combined several groups of information:

Well trajectory features: MD, X/Y/Z, inclination, azimuth, curvature and local geometry.
Known TVT prefix features: recent trend, slope, curvature, prefix length and distance from the prediction start.
Horizontal GR features: rolling statistics, lag differences, autocorrelation, local range, skewness and kurtosis.
Typewell features: GR similarity, offset matching, matching confidence and local GR gradients.
Spatial geology features: neighboring wells, structural surfaces, local formation dip and spatial distance.
Physics-based candidates: several independently generated TVT trajectories from particle filtering, GR matching, dip estimation and structural methods.

Instead of relying only on the original columns, LightGBM received a large collection of engineered geological features and trajectory hypotheses.

2-GR and Typewell Matching

GR was one of the most useful signals in our pipeline.

We compared the revealed horizontal-well GR with different shifted sections of the corresponding typewell GR.

Rather than keeping only the best match, we also generated features describing:

the strength of the best match;
the margin between the best and alternative matches;
GR calibration quality;
GR self-similarity;
typewell GR gradient information.

This was useful because GR matching can be ambiguous. Similar geological patterns may appear at several TVT locations, so knowing the confidence and ambiguity of an alignment was almost as important as knowing the best alignment itself.

3-Multiple Geological Trajectory Candidates

A major part of our approach was generating several possible TVT trajectories instead of forcing one physical method to solve every well.

Particle Filtering

We used particle filters to track possible TVT paths based on the known prefix, horizontal GR, typewell GR and local trajectory dynamics.

Besides the predicted path itself, we also extracted uncertainty, likelihood and variation between different PF runs.

The smoothed PF trajectory was especially useful as an additional geological hypothesis.

Spatial and Dip-Based Candidates

We also used neighboring wells to estimate local geological structure and formation dip.

These features described how the geological surface was expected to move along the horizontal-well trajectory and included information such as:

structural trend;
local dip;
distance to neighboring observations;
confidence of the spatial estimate;
relationship between well direction and geological dip.

We explicitly excluded the current well from its own spatial neighborhood to avoid target leakage.

4-Candidate Agreement

One of the key ideas in our solution was to let LightGBM decide which geological candidate to trust.

For each row, we compared multiple TVT candidates and calculated features such as:

median;
standard deviation;
MAD and IQR;
trimmed mean;
central candidate mean;
number of candidates close to the consensus;
deviation of important candidates from the candidate median.

This gave the model a simple representation of prediction uncertainty.

When PF, GR matching and spatial candidates agreed with each other, the prediction was generally more reliable. When the candidates strongly disagreed, LightGBM could learn to behave more conservatively.

Instead of manually selecting a single “best” physical method, we treated each method as a hypothesis and allowed LightGBM to learn how much confidence to place in it.

5-LightGBM Training

LightGBM was our main learned model.

We used GroupKFold by well for validation, since randomly splitting individual rows would cause strong leakage between training and validation samples from the same well.

We tested several LightGBM capacities and regularization settings, but we did not perform an extremely large hyperparameter search.

In our experiments, improving the geological features and candidate trajectories was usually more valuable than aggressively tuning the LightGBM parameters.

The final inference pipeline used models trained across grouped folds to improve stability.

6-Structural Post-Processing

Raw LightGBM predictions can contain local noise or gradually develop unrealistic drift over long hidden sections.

To reduce this problem, we applied well-level structural post-processing.

The main components were:

robust polynomial fitting;
long-window Savitzky-Golay smoothing;
gradually increasing smoothing strength with distance from the prediction boundary;
horizon-based corrections using reliable physics candidates.

A key detail was that we performed the smoothing in a structural representation using both TVT and well depth, rather than simply applying a smoothing filter directly to the predicted TVT.

This helped preserve local accuracy while keeping the long-range trajectory geologically reasonable.

7-Test-Time Prefix Calibration

Another important part of our inference pipeline was test-time calibration using the revealed TVT prefix.

For each test well, we temporarily masked the last part of the known TVT prefix and reran our prediction pipeline.

Because the real TVT of this masked section was already available, we could compare the predicted and actual values and estimate whether the model had a well-specific systematic bias.

We then applied a conservative version of this estimated bias to the actual hidden section.

Samples closer to the real prediction boundary were given more importance because they were generally more representative of the upcoming hidden interval.

This procedure used only information already available at inference time and did not require access to the hidden TVT labels.

8-Physics Consensus

In addition to the LightGBM prediction, we maintained a separate physics-based trajectory.

This branch combined several independent geological candidates, including:

particle-filter trajectories;
dip-based estimates;
structural-field estimates;
candidate consensus;
GR-based registration;
local TVT slope and curvature.

Instead of simply averaging these trajectories, we used a robust consensus so that candidates strongly disagreeing with the others received less influence.

The final prediction was still dominated by LightGBM, while the physics branch acted as an additional geological constraint.

We also tried XGB and CTB. XGB performed similarly to LGB, while CTB was weaker—We couldn't implement blending due to timeout in the end.

Written by SpeedSci. Special thanks to Myo Min Htet (wnp) 🇲🇲 for his invaluable contributions.

Thanks to ROGII and the organizers for this interesting competition, and congratulations to all participants!