# 544th / Bronze — Hybrid PF + GBM blend

Authors: quzhihang | votes 2 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/733218

Full write-up with methodology and negative results is in this discussion post:
https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/733212

**TL;DR** — Convex blend of two independent pipelines (128-seed particle filter + multi-scale NCC typewell matching, with LightGBM/CatBoost + Ridge on top). Final: public 7.764 / private 9.064 → **private rank 544 / 6191 (bronze)**.

The key takeaway: we climbed ~2400 places from public to private purely by keeping everything **fold-safe** and refusing public-LB-only overfitting tricks. The far-tail extrapolation is a **routing wall** — a per-well oracle reaches 6.43 (silver), but the headroom is unreachable because in the far tail no inference-available signal indicates which direction the truth lies. Details and the full table of failed approaches are in the post above.