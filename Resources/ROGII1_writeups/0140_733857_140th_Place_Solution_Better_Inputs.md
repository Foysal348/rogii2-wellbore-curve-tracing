# 140th Place Solution: Better Inputs

Authors: Sergei, Kenneth Lie | votes 4 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/733857

###**Kenneth Lie · Team Deep Dark Learning**

Hi everyone! My teammate ([Sergei](https://www.kaggle.com/mehailove)) and I ([Kenneth](https://www.kaggle.com/kennethlie16)) finished the competition at **140th** with private RMSE **7.900** and earned our first kaggle silver medal! 

This writeup covers the solution I developed, which reached a private RMSE of **7.900**

What I think: once I had a decent base, improving input representations helped much more than swapping to a fancier model. The public leaderboard was quite noisy, so I trusted grouped OOF more than public scores.

---

# **TL;DR**
- V13 produced the PF + GRU/WARP base path used by later versions.
- The final model ended with CatBoost, but it worked on top of paths and clues made by PF, GRU/WARP, and nearby wells.
- V63 fixed PF rate decay.
- V67 introduced nearby-well surface transfer.
- V72 was the main breakthrough because it gave ordinary tree models much better inputs.
- V96 added typewell-family and multi-scale gamma-ray features. Its CatBoost model scored **7.900 private** and earned the medal.

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F29106156%2F42dd4eb9146635885cbfbbe7bd0bcdf5%2Fscore-progression.png?generation=1786178834153290&alt=media)

| Short summary | OOF RMSE | Public LB | Private LB |
| --- | --- | --- | --- |
| PF + GRU/WARP base (V13) | 8.856 | 8.062 | 9.685 |
| Persistent-rate PF blend (V63) | 8.395 | -- | -- |
| Nearby-well surface transfer (V67) | 7.676 | -- | -- |
| Nearby-well paths + row trees (V72) | 7.383 | 7.536 | 8.199 |
| Fixed lateral-GR/PF blend (V82) | 7.244 | -- | -- |
| Typewell families + CatBoost (V96) | 7.133 | 7.526 | **7.900** |

---

# **How I Validated**
- Five folds grouped by complete well: **773 wells** and **3,783,989 hidden-tail rows** scored together.
- Any labeled donor feature excluded wells from the validation fold.
- I kept changes only when the gain was stable across folds and complete-well bootstrap samples. Tree corrections were scored after the same smoothing and filling used at test time.

---

# **EDA that improved my score**
1. **`surface = TVT + Z` is much smoother than raw TVT.** Once I predicted the surface, I could recover TVT with `TVT = surface - Z`.
2. **Most errors were slow drift.** V72 RMSE grew from about **3.0 ft** in the first eighth of the hidden tail to about **10.7 ft** in the last eighth.
3. **Gamma-ray patterns repeat.** A very good local GR match can still point to the wrong rock layer.
4. **Nearby wells can share the same surface shape.** Copying their raw TVT is unsafe, so I rotated each donor into the query well's drilling direction and shifted it using only the visible prefix.
5. **The well's own visible GR can be sharper than the typewell GR** when the path returns to a TVT range already covered by the visible prefix.

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F29106156%2F6b79c57d079e213d178e72e6db9ef892%2Fsurface-space.png?generation=1786181529093370&alt=media)

---

# **Final Pipeline**

## **1. V13: particle filter + GRU/WARP base**
V13's particle-filter paths started from the last visible TVT point. They moved through the smoother `TVT + Z` surface and were scored against the reference typewell GR. V13 then used bidirectional GRUs, WARP trend models, GR/typewell score maps, and a learned posterior model to improve those starting paths. Its OOF RMSE was **8.856**.



## **2. V63: stop the PF rate from fading**
EDA showed that the visible-prefix structural slope predicted the hidden-tail slope with **0.884-0.930 correlation**. The old PF multiplied its structural rate by 0.998 at every station, slowly pulling the dip toward zero. V63 changed that rate factor to 1.0.

Its nested OOF score was **8.395**. 

The frozen blend used by later stages was:

`V63 = V13 + 0.325 * (persistent_PF - V13)`

That fixed blend scored **8.382 OOF**.



## **3. V67: nearby-well surface transfer**
V67 built **36 surface candidates** from labeled `TVT + Z` surfaces in nearby training wells. Each donor surface was rotated into the query well's drilling direction and shifted to match the visible prefix.

The best donor path was poor alone, at **15.035 OOF**, but a small blend with V63 was strongly complementary. V67 scored **7.676 nested OOF**; its frozen fixed blend scored **7.640**. This finding led directly to V72.



## **4. V72: the main breakthrough**
V72 asked the tree models to predict a small correction around that V67 base. Its inputs included:

- all 36 nearby-well paths and their surface rates.
- 40 PF paths from the earlier feature set.
- differences and spread between candidates.
- raw and prefix-adjusted typewell mismatch.
- donor distance and support.

The target at each sampled row was `target = (true_TVT - V67_base) / 20`

The prediction was multiplied by 20, smoothed across five sampled points, anchored to zero at the last visible point just before the hidden tail, filled across every hidden row, and added at 50% strength:

`V72 = V67_base + 0.50 * smooth(predicted_correction)`

The training table had **237,577 rows and 726 features**. LightGBM scored 7.383, CatBoost 7.408, XGBoost 7.393, and their equal blend scored **7.383 OOF**. The models were close to each other, so most of the gain came from the new inputs. 

V72 scored **8.199 private**. This was the biggest jump in the whole project.



## **5. V82: use the well's own visible GR**
I built a `GR(TVT)` reference from the visible part of the horizontal well. I used it only inside TVT ranges that were already covered by the visible prefix. Near the edges, its weight faded smoothly. Outside that range, the method went back to the prefix-adjusted typewell reference.

The original fold-by-fold choice scored **7.271 OOF**. I then froze one simple formula based on the middle setting chosen across the folds:

`V82 = V72 + 0.175 * (lateral_PF - V72)`

That fixed formula scored **7.244 OOF** and became the base for later work. The lateral PF path was weak by itself, but its small correction helped V72.



## **6. V96: typewell families + CatBoost**
V96 added inputs:

- 57 typewell-family similarity scores;
- 64 ordered samples from the visible prefix, including GR, TVT, `TVT + Z`, X, Y, and Z;
- 64 ordered samples from the supplied future GR;
- 65 typewell-GR samples around the last visible TVT;
- multi-scale normalized cross-correlation, beam paths, rolling GR, lags, changes, and mismatch grids.

The final table had **237,577 rows and 1,684 features**.

I used folds 1-2 to choose CatBoost. Then I locked that choice and tested it once on untouched folds 3-5. Their pooled RMSE improved from **7.302 to 7.166**, and all 5,000 whole-well bootstrap checks favored the change. The all-five CatBoost score was **7.133 OOF**

V96 scored **7.526 public** and **7.900 private**. 

---

## **What did not work for me**
- PF and beam paths were useful as extra choices, but weak on their own.
- My transformers, extra GRUs, U-Nets did not beat the tabular pipeline.
- Direct TVT copying, nearby-well averaging, and special rules for hard wells all failed my grouped validation.

---

## **A Quick Note**
I used Codex as my coding and research assistant.

Thanks to everyone who shared ideas in the discussions, especially the threads about [the well's own GR repeating](https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/698825), [why tabular inputs mattered](https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/717573), and [where the strongest signal might come from](https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/726465).