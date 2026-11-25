# 301st Place (Silver, Solo) — Small changes, difficult validation

Authors: Akira Imae | votes 1 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/745959

**ROGII — Wellbore Geology Prediction · 301st / 6,125 teams · Silver · solo · public 6.350 / private 8.570**

A strong public particle-filter (PF) pipeline carried much of this solution. Averaging its feature draws and adding a simple drift calibration produced useful submission results. Neighbor features looked promising offline but barely moved the public score, and an extra neural model failed my blend test. The hardest part was deciding which improvements to trust.

I worked from late May to the August deadline, using Claude and Codex agents for implementation, analysis, and review. My contribution was integrating public assets, adding spatial blending and calibration, and testing the resulting pipelines. The final sequence model and the pretrained models underneath it came from other participants.

![Public foundations and my additions to the two final submissions.](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F21958437%2F1177f1fb7f5e0608999c464732a1e5b6%2Frogii-cover.png?generation=1791209251795054&alt=media)

*Figure 1. Public assets in blue; my changes and integration in orange. The public sequence model entered one final branch.*

## The starting point

The task was to predict true vertical thickness (TVT) along the unknown part of a horizontal well. We had a known TVT prefix, the well trajectory, measured depth, gamma-ray measurements, and a reference typewell. There were 773 training wells; the metric was root mean squared error (RMSE) in feet, lower being better. Public scores came from the visible leaderboard; private scores were revealed after the deadline.

The representation `U = TVT + Z` helped organize the problem: estimate the formation surface along the well, then subtract its known Z coordinate. The observed prefix anchors the estimate.

My final pipeline descended directly from **hjyact's [Ultimate PF-Config Strategy | A Reproducible Score](https://www.kaggle.com/code/hjyact/ultimate-pf-config-strategy-a-reproducible-score)**. Earlier, I used **hujile's [ROGII maybe you like](https://www.kaggle.com/code/hujile/rogii-maybe-you-like)** as a working baseline.

The public parent already combined PF candidate paths, a rule for choosing among those paths, pretrained predictions, smoothing, and prefix calibration. It also included reconstruction from matching training-well contact data, guarded by a compatibility check on the known prefix. These mechanisms were inherited.

## Small changes that stayed

I added a spatial component that jointly estimated a formation surface and well-specific offsets, then aligned the query well using its prefix. The final spatial blend used weight 0.20 on supported rows with neighbor distance below 600 ft. I did not isolate its private-score contribution.

Two further changes were simple enough to explain in a few lines:

| Change | Observed public RMSE |
|---|---:|
| Average more PF feature draws (`PF_REPS`): 1 → 4 | 6.503 → 6.467 |
| Apply drift calibration | 6.467 → 6.381 |

The PF feature routines were defined separately in two branches. I added seed wrappers at both definitions and averaged four draws; patching only one definition would leave the other branch unchanged.

Drift calibration expanded the predicted displacement from the last known TVT:

`TVT_corrected = TVT_last + 1.11 × (TVT_predicted − TVT_last)`

A five-fold calibration check on saved out-of-fold (OOF) predictions from the spatial-blend base, repeated across ten seeds, fitted the coefficient on the training wells and evaluated it on the held-out wells. Its mean RMSE change was **−0.078044**, with a seed standard deviation of **0.003892**. I fixed **1.11** before the public probe.

The deployment base included later changes, so this was not an end-to-end validation of the final submission. The table also describes individual submitted runs: another run of the same drift-calibration source scored **6.467**. The observed gains came with a reproducibility problem that I never fully resolved.

## Where local gains misled me

The neighbor-feature experiments were an early warning. I retrained a learned branch with additional spatial features, then inserted it into the same submission pipeline:

| Learned-branch variant | Branch OOF RMSE, after postprocessing | Full submission public RMSE |
|---|---:|---:|
| Retrained baseline | 9.275 | 7.250 |
| Add surface estimates transferred from neighboring wells | 9.036 | 7.262 |
| Also add joint surface-and-well-offset features | 8.974 | 7.249 |

![Neighbor features improve branch OOF RMSE, while full-submission public scores remain almost unchanged.](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F21958437%2Ffd7ac33dc17fc7b5930a263854e5a079%2Frogii-neighbor-validation.png?generation=1791209271117050&alt=media)

*Figure 2. Branch validation and full-submission public scores measure different predictors. Both panels use the same RMSE scale.*

The OOF column measures the learned branch; the public column includes its mixture with PF and the downstream corrections. The branch improved, but the full submission barely changed. This feature experiment was separate from the later direct spatial blend.

**An earlier spatial blend, weighted by neighbor distance, made the lesson more complicated.** It improved development-set RMSE by **0.748 ft**, but scored **7.093** on public against my then-best **6.576**. That comparator was a different public-model blend; this candidate's actual parent was the earlier PF pipeline. After the reveal, the candidate scored **8.668** on private, while that public-best comparator scored **9.476**. It had failed my public benchmark, yet the private ordering reversed. A public rejection was a much narrower conclusion than my notes initially suggested.

**An additional neural trajectory model failed a more direct blend test.** I fitted a blend weight on five spatial blocks and evaluated it on the sixth, rotating the held-out block. Pooled RMSE worsened from **10.567 to 10.779**, a change of **+0.212 ft**. The well-bootstrap 95% interval was **[+0.031, +0.434]**, keeping the fitted weights fixed during resampling. I dropped that member in that configuration.

The tabular experiments used five-fold GroupKFold by well; this neural test used six spatial blocks. Those splits ask different generalization questions. I would now establish the split and full inference path earlier, before treating a local improvement as evidence for deployment.

## The final two submissions

The final branches shared the public foundation and my spatial/PF changes:

- **Calibration + public sequence model** combined drift calibration with iwance's public model for predicting shifts along the well sequence. I used its published temperature, scaling, and clipping settings, and fixed my own aggregation rule: normalize per checkpoint, calculate each expected shift, average the five shifts, then scale and clip. The extra image-based trajectory correction at the end was disabled.
- **Fixed PF path (no drift calibration)** replaced the candidate-path selection rule's output with an already-computed, likelihood-weighted average of PF paths (weighting scale 5; `pf_scale_5` in the notebook), keeping downstream corrections and leaving drift calibration off.

The public sequence model's screening used checkpoints and calibration selected on their validation folds, and a base that differed from production. It helped motivate the integration, but did not give an untouched OOF estimate of the final pipeline. Its individual contribution to the hidden result remains unmeasured.

| Candidate | Final selection | Public RMSE | Private RMSE |
|---|---|---:|---:|
| Calibration + public sequence model | Selected | 6.350 | 8.570 |
| Fixed PF path (no drift calibration) | Selected | 6.436 | 8.942 |
| Drift calibration | Earlier frozen choice | 6.381 | 8.779 |
| Feature averaging (no drift calibration) | Earlier frozen choice | 6.467 | 8.865 |

![Submission scores over time, with the two selected candidates and two earlier choices enlarged.](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F21958437%2F180a982cb90b721ee8a4aa9499d158e9%2Frogii-submission-history-v2.png?generation=1791210930994077&alt=media)

*Figure 3. All 152 scored submissions, with a linear 6–15 ft upper panel and best-so-far step lines. Four runs above the range (eight scores) are marked at the upper edge and listed with dates and actual scores; the final four candidates are enlarged below. Private scores are retrospective; they were unavailable when choosing submissions.*

Kaggle used the better private score of my two selected submissions. Each submission contained model combinations; the final pair was not averaged into another prediction file.

I changed the earlier frozen pair to pursue Silver while keeping one branch without drift calibration. A review had recommended the calibration-plus-sequence candidate together with the drift-calibration candidate; retaining a pair with calibration on and off was my additional condition. The fixed-path candidate had missed my preregistered public adoption threshold, so its selection was a judgment call. I also knew that a repeat of the same sequence-model script version had scored **6.467**, against **6.350** for the selected run.

The chosen pair's best private score was **8.570**, versus **8.779** for the earlier pair: **0.209** better on this split. I had no calibrated estimate of the probability of Silver when making that choice.

## What I would carry forward

Claude and Codex agents worked in parallel on implementation, alternative models, and review. Shared experiment logs, decision notes, and handover files let a new session continue from earlier work. I set priorities and made the final selection.

The notes needed review too. An early rejection of a model that scored candidate formation levels and slopes involved flawed candidate ranges and a faulty reconstruction check using known targets. The corrected learning experiment still failed its test, but the original rejection had not tested the intended mechanism. Recording a failed run without its scope can close a useful direction prematurely.

For the next competition, I would keep three habits:

- **Evaluate an addition inside its intended pipeline.** A better component can disappear inside an existing blend.
- **Keep the comparator attached to every score.** A branch OOF score, a matched control, and a current leaderboard best answer different questions.
- **Write down exactly what failed.** The implementation, the split, and the tested configuration belong beside the result, so the next agent can build on it.

Thanks to the organizers and to the authors who shared their work. In addition to the notebooks linked above, I used these public assets:

| Author | Asset | Role |
|---|---|---|
| ravaghi | [Wellbore Geology Prediction \| Artifacts](https://www.kaggle.com/datasets/ravaghi/wellbore-geology-prediction-artifacts) | Pretrained ridge/boosting assets |
| fleongg (fle3n) | [rogii-claude-models-pub](https://www.kaggle.com/datasets/fleongg/rogii-claude-models-pub) | Pretrained learned-trajectory branch |
| pilkwang | [ROGII Model Package](https://www.kaggle.com/datasets/pilkwang/rogii-model-package) | Inherited correction models |
| iwance | [ROGII Sequence Shift Scorer Trial 88 V1](https://www.kaggle.com/datasets/iwance/rogii-sequence-shift-trial88-v1) | Sequence model and checkpoints |
| phongnguyn23021656 | [koolbox offline](https://www.kaggle.com/datasets/phongnguyn23021656/koolbox-offline) | Offline dependency distribution |
