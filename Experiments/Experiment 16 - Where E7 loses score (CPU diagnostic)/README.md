# Experiment 16: where E7 loses score (CPU diagnostic, 2026-12-06)

No model was trained and nothing was submitted. Two measurements on the E7 val maps (`foysalemonshanto/rogii2-e7-full`)
decide the next experiment.

## Step 1: score loss by stage (44 val wells with a local b12 GT mask)
Script: `Claude Notebooks/e7_where.py` (per-well output in the csv files next to it).

**Scores on the same 44 wells:**

| what | score | DEV | CONFIRM |
|---|---|---|---|
| FIN (E7 final decoder) | 0.677 | 0.716 | 0.594 |
| CR + filter B, keep 0.15 | 0.757 | 0.769 | 0.731 |
| CR + perfect filter | 0.784 | 0.794 | 0.764 |
| E7 mask + perfect grouping | **0.888** | 0.912 | 0.835 |
| GT mask + perfect grouping | 0.932 | 0.956 | 0.883 |

- **Grouping (turning mask pixels into curves) is the big loss:** about 0.10 between the perfect filter and perfect
  grouping on the same E7 mask.
- **A better mask is worth less:** about 0.044 between the E7 mask and the GT mask.

**GT pixels within 3 px of each stage:**

| mask | skeleton | skeleton + ridge | CR points (all) | CR points (perfect filter) | FIN points |
|---|---|---|---|---|---|
| 0.971 | 0.946 | 0.958 | 0.907 | 0.850 | 0.837 |

The E7 skeleton already keeps 0.946 of the GT pixels (host maps: 0.89–0.93). This is why the ridge gave little on E7
(E14).

**Missed GT curves.** Each (curve, 1600-row window) with at least 200 px:

| set | ok | merged with another curve | fragment | none |
|---|---|---|---|---|
| CR, perfect filter | 0.556 | **0.204** | 0.125 | 0.115 |
| CRR, perfect filter | 0.578 | **0.244** | 0.096 | 0.082 |
| FIN | 0.440 | **0.289** | 0.116 | 0.155 |

Merging into another curve is the largest miss type for all three decoders.

## Step 3: 3-way window selector (FIN / CR+B / CRR+B), 90 val wells
Inputs: E14 `sel` (CRR) and `sel-cr` (CR) windows. `sel-cr` reproduces E10 (0.7457 vs 0.7460).

**Oracle (best source chosen per window):**

| sources | score |
|---|---|
| FIN or CR | 0.767 |
| FIN or CRR | 0.769 |
| all three | 0.780 |

**Simple 3-way rule.** It uses the two out-of-fold predictions with no margins tuned: use CRR when
pred(FIN−CR) > pred(FIN−CRR), then use FIN if the chosen prediction is > 0.

- Score: 0.7519 vs E10 0.7459.
- Paired gain +0.006, CI90 [+0.001, +0.011], P 0.97.
- DEV +0.004, CONFIRM +0.008; 59 wells win, 27 lose.

Verdict: **NO** under the rule, because the gain is below +0.010 and the local→LB optimism is about 0.04. It is kept as
a cheap add-on if a later experiment makes the CR side stronger.

## Decision
The next experiment should attack the "merged" grouping errors. The best candidate is the instance-embedding head
(Experiment 15), which needs a GPU run.
