# 109th place - DP assisted by Kriging

Authors: Vineet K Reddy | votes 0 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/733303

First up, congratulations to the winners.
And, thanks to the hosts and Kaggle.

Following is my solution:

================

# 1. Premise

## 1.1 Goal

The target is to predict True Vertical Thickness (TVT) along the **lateral** portion of an oil wellbore path. Here, TVT is not thickness as used in everyday terms. Rather, TVT is the gap (measured along the vertical axis) between the wellbore and a reference geological surface (See Figure 1.1). TVT indicates to as to where in the geological column the wellbore is in, and helps with positioning the wellbore in the desired layer (e.g., shale) of the geological column.

#### Figure 1.1: Schematic
![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F21007039%2F7b97dcd833a33f5469e2bef7c49073ad%2FScreenshot%20From%202026-08-07%2016-38-25.png?generation=1786101077703986&alt=media)

## 1.2 Data used for test wells

\\(\mathbf{MD}\\) - array containing the measured distance along the wellbore path.

\\(\mathbf{X}, \mathbf{Y}\\) - arrays containing the plan view coordinates of the wellbore.

\\(\mathbf{Z}\\) - array containing the vertical position of the wellbore.

\\(\mathbf{GR}\\) - array containing the logged Gamma Ray emission reading. This is a measure of radioactivity.

The reference TVT vs GR table

\\({TVT}_0\\) - For test wells, TVT is provided for a short segment at the start. \\(TVT_0\\) is the TVT at the last of these known points.

\\({dTVTdMD}_0\\) - This is the slope of TVT at the last known point.

## 1.3 Additional data used for training wells

\\(\mathbf{Z^{EGFDU}}\\) - array containing the vertical position of Eagle Ford Upper formation's top boundary.

\\(\mathbf{TVT}\\) - array containing the TVT for the entire path.

## 1.4 Framing the problem

In a world where the TVT vs GR relation is strictly monotonic (and noise free), one can predict the TVT given GR just by looking up the reference TVT vs GR table. However, TVT vs GR relation is a non-monotonic relation; so a single GR level can point to multiple candidate TVT levels, and we need additional **constraints** to identify the right TVT level from the multiple candidates.

The first such **constraint** is **continuity**. I.e., \\(TVT_{i+1}\\) cannot be too far away from \\(TVT_{i}\\), where \\(i\\) is the index of points along the wellbore path.

Another such **constraint** comes from the fact that the reference surface (from which \\(\mathbf{TVT}\\) is measured) is a geological surface, and is mostly **smooth**. Let \\(\mathrm{V}\\)  denotes the vertical position of this reference surface. The relation between \\(\mathbf{TVT, V, Z}\\) is visually depicted in Figure 1.1 and can be expressed as:
$$\mathbf{TVT} = \mathbf{Z} - \mathbf{V}$$
I chose to incorporate this smoothness constraint by solving for \\(\mathrm{V}\\) instead of \\(\mathbf{TVT}\\) and then recover \\(\mathbf{TVT}\\) using the above relation.

**Bottomline**: The search is for a **continuous** and **smooth** path \\(\mathbf{V}\\) that best explains the observed Gamma Ray log \\(\mathbf{GR}\\).

# 2. Method

## 2.1 Dynamic Programming (DP)

I split the wellbore path into **segments** of equal length \\(L\\) (e.g., \\(L=100\\) ft). The motivation is that evaluating \\(\mathbf{GR}\\) match over a segment of (say 100 ft) is more robust than doing it at point level. The point level evaluations can be noisy and short stretches of poor GR signal can easily divert the search off the correct path.

I assumed that the path \\(\mathbf{V}\\) is **linear** within each segment. This piece-wise linear path is controlled by the nodal values \\(V_j\\) (see Figure 2.1). 

#### Figure 2.1: Schematic of the DP search
![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F21007039%2F0c33074fbbeaeb81ed15717e462d342c%2FScreenshot%20From%202026-08-07%2017-13-37.png?generation=1786103045254877&alt=media)

To make the problem amenable to DP, I made the approximation that the nodal values \\(V_j\\) take discrete levels bounded on both sides (as illustrated by the green points in Figure 2.1). Let \\(j\\) index the segments and \\(k\\) index the points within a segment. For segment \\(j\\), the cost \\(c_j\\)used in the DP search is the weighted sum
$$c_j = m_j + \lambda * ds_j,$$
where \\(m_j\\), called **GR-misfit**, is a distance between (a) the Gamma Ray log \\(\mathbf{\hat{GR}}\\) obtained by interpolating the reference TVT vs GR table onto the candidate path and (b) the observed Gamma Ray \\(\mathbf{GR}\\). This is defined as:

$$m_j= \Sigma_{k=0}^{L-1} (\textrm{abs}(GR_k - \hat{GR}_k))^{\beta}$$

And, \\(ds_j\\) is the **Change in slope** between adjacent segments (a proxy for **smoothness**) defined as:
$$ds_j = \left(\dfrac{V_{j+1}-2V_{j}+V_{j-1}}{L}\right)^2$$

Since **change in slope** \\(ds_j\\) depends \\(V_{j-1}, V_j, V_{j+1}\\), 2nd order DP is needed.


The upper and lower **bounds** of the discrete levels that \\(V_i\\) can take are primarily determined by Kriging (described in next section) with a fallback alternative.
- **Kriging bounds**: Predict the bounds by Kriging from training wells (See next section). This leads to:
$$ V_j\in \mathrm{np.linspace}\left({\mu_j^{Krig}-2\sigma_j^{Krig}},{{\mu_j^{Krig}}+{2\sigma_j^{Krig}}},n_{Vlevels}\right) $$
- **TVT-limit bounds** (the fallback): Assume that \\(abs(TVT_j - TVT_0) \leq 100\\) ft. This leads to:
$$ V_j\in \mathrm{np.linspace}\left(Z_j-TVT_0-100, Z_j-TVT_0+100, n_{Vlevels}\right) $$

**A side note on a major computational optimization**: I had filtered the raw \\(\mathbf{GR}\\) log by Savitzky Golay filter (window=51, polyorder=3). This unintentionally gave rise to a major computational optimization (courtesy Claude). The application of the filter meant that adjacent entries of \\(\mathbf{GR}\\) are highly correlated, so the sum in **GR-misfit** \\(m_j\\) equation could be calculated with a stride of 23 without significant loss of accuracy. This meant each DP pass took around 1 seconds per well (when using \\(201 V_j\\) levels) and around 3 seconds per well (when using \\(401 V_j\\) levels), including calculating few diagnostics to help with blending later on.


## 2.2 Kriging

I fit a Kriging model for the Eagle Ford top surface using \\(\mathbf{X}, \mathbf{Y}, \mathbf{Z^{EGFDU}}\\) from the training wells. This Kriged model is used to query for the Eagle Ford top surface at the \\(\mathbf{X}, \mathbf{Y}\\) along the test wells. This helps as the reference and Eagle Ford top surfaces are parallel. I.e.:
$$ V_i = Z^{EGFDU}_i - C \ \ \forall i,$$
where \\(C\\) is a constant for a given test well. And this well-level constant \\(C\\) is determined using the last point of the test well with known TVT.

This was not perfect though, as the Eagle Ford Formation tops of different wells are vertically offset from one another. It appears that the offsets are small for most wells but there exist a few outlier wells with vastly different vertical offset, and they break the Kriging, **but only locally**. Importantly, this issue is easy to detect and leaves its signature in the Kriged path. For a test well, if the neighbor training wells from which Kriging pulls the data are consistent with each other, the Kriged path looks smooth. Else, prominent steps appear in the Kriged path. If the Kriged path is smooth, I blend the V-paths predicted using **Kriging bounds** and V-paths predicted by **TVT-limit bounds**. Otherwise, I fallback to V-paths predicted by **TVT-limit bounds**.

## 2.3 Ensemble

For each test well, I generated an ensemble of around 120 V-paths by running DP with various values of the following hyper-parameters, and blended them with few hand-crafted rules.
1. \\(L\\) - length of the segments in DP; Range: 75 to 200 ft.
2. \\(\lambda\\) - the weighing factor between GR-misfit and curvature costs; Range: 1e2 to 1e5
3. \\(\beta\\) - the exponent in the GR-misfit calculation; Range:1. to 3.
4. \\(n_{Vlevels}\\) - the number of discrete levels that $V_i$ takes; Either 201 or 401
5. V_level bound setting: either "Kriging" or "TVT-limit"

Figure 2.2 shows the ensemble of paths predicted for three of the wells (one each of good, decent and poor results). Also shown are the true paths and the final predictions obtained by blending the ensemble.

#### Figure 2.2: Results
![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F21007039%2F33c7248d7270f7319fe7013ab546de50%2Fresults.png?generation=1786100058855274&alt=media)

## 2.4 Local and Kaggle scores of few of the final variants

| Variant | LOO CV on 773 training wells | Public LB | Private LB |
| --- | --- | --- | --- |
| 2i | 6.35 | 7.33 | 8.04 |
| 2f | 6.38 | 7.36 | 8.15 |
| 5i | 6.51 | 8.09 | 7.47 |
| 5h | 6.47 | 8.24 | 7.51 |
| 2i & 5i | 6.31 | 7.59 | 7.70 |
| 2f & 5f | 6.31 | 7.59 | 7.746 |

================

**Things I wish I could have tried out** 

- *An alternative to the piece-wise linearity, I attempted to model the path \\(\mathbf{V}\\) within each segment using Finite Element beam shape functions (which are cubic), but did not have the time to see it through. The advantage would have been that the cubic functions allow for the segments to be much longer (around 500 to 1000 ft), and this improve the robustness of GR mismatch evaluation.*

- *A more principled filtering and blending of the ensemble, probably by training a GBM on path level metrics*
