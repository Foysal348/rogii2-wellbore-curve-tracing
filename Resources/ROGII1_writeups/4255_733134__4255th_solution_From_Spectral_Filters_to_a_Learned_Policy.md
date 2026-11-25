# [4255th solution] From Spectral Filters to a Learned Policy

Authors: WOOSUNG YOON | votes 2 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/733134

## 1. Problem Formulation

### 1.1 Setup

A horizontal well advances through a rock layer nobody can see, steered by measurements that arrive as it goes. Let s denote arc position along the well, with vertical coordinate Z(s), gamma ray GR(s), and true vertical thickness T(s). Depth and gamma ray are observed over the full trajectory, while TVT stops partway; the task is to recover it beyond that point, scored by pooled RMSE over the unobserved interval.

$$
\mathrm{RMSE}=\sqrt{\frac{1}{|\mathcal I_{\mathrm{miss}}|}\sum_{i\in\mathcal I_{\mathrm{miss}}}\big[\widehat T(s_i)-T(s_i)\big]^{2}}
$$

The prediction is anchored at one end and open at the other. Nothing downstream pins it back, so an early error in slope carries into every prediction that follows, and what matters is the geometry of the path — its slope, curvature, and long-range trend — rather than any single value along it.

Every version predicts the combined variable Q rather than TVT directly, since depth stays observed ahead and TVT then follows by subtraction. Of the two sign conventions, the sum showed smaller variation and was used throughout.

$$
Q(s)=T(s)+Z(s),
\qquad
T(s)=Q(s)-Z(s)
$$

### 1.2 Core Assumption

The premise is that the well trajectory was not determined independently of the formation: a well steered to stay within a target layer records, in its rises, falls, and curvature, indirect evidence of that layer's shape. Since Z(s) remains observed after TVT is withheld, that evidence survives into the future interval, which is what makes prediction there possible at all.

## 2. Results

| Version | Private RMSE | Public RMSE | Approach |
| --- | ---: | ---: | --- |
| Version 1 | **15.565** | 18.004 | Gaussian multi-band decomposition and spectral transfer functions |
| Version 2 | **13.413** | 13.982 | Low-dimensional spline paths with an error critic |
| Version 3 | **12.060** | 13.487 | PPO actor–critic sequential path generation |
| Version 4 | **12.016** | 13.440 | OOF-based selection, shrinkage, and ensembling of greedy rollouts |

Both splits rank the four versions in the same order. The four restate one problem in turn as signal processing, function approximation, sequential decision making, and statistical calibration.

---

## 3. Version 1: Multi-Scale Spectral Transfer

### 3.1 Gaussian Multi-Band Decomposition

The depth signal carries short-range wobble and long-range drift at once, and these need not influence TVT in the same way. Gaussian smoothing separates them by spatial scale.

$$
g_\ell(u)=\frac{1}{\ell\sqrt{2\pi}}\exp\left(-\frac{u^{2}}{2\ell^{2}}\right)
$$

$$
(\mathcal S_\ell Z)(s)=(g_\ell*Z)(s)
$$

By the convolution theorem, smoothing becomes multiplication in the frequency domain.

$$
\widehat{\mathcal S_\ell Z}(\omega)=\exp\left(-\frac{\ell^{2}\omega^{2}}{2}\right)\widehat Z(\omega)
$$

Large ω marks components that vary rapidly over short distances, and the Gaussian factor attenuates exactly those, so the operator is a low-pass filter whose width ℓ sets what survives. Three scales ℓ₁ < ℓ₂ < ℓ₃ give four bands, each a difference of successive smoothings.

$$
B_1=Z-\mathcal S_{\ell_1}Z,
\qquad
B_2=\mathcal S_{\ell_1}Z-\mathcal S_{\ell_2}Z
$$

$$
B_3=\mathcal S_{\ell_2}Z-\mathcal S_{\ell_3}Z,
\qquad
B_4=\mathcal S_{\ell_3}Z
$$

The intermediate terms cancel, so the decomposition reconstructs the path exactly.

$$
Z=B_1+B_2+B_3+B_4
$$

The first band holds short-range wobble, the middle two hold intermediate variation, and the fourth holds long-range trend. Together they read one trajectory at four zoom levels, from its finest wobble up to its overall drift, so each scale can be tied to TVT on its own terms.

### 3.2 Band-Wise Response and Transfer Function

Each band is taken to drive a change in TVT through its slope and curvature, captured by a derivative operator and a curvature operator non-dimensionalized by the band length.

$$
\mathcal D_j=L_j\frac{d}{ds},
\qquad
\mathcal C_j=-L_j^{2}\frac{d^{2}}{ds^{2}}
$$

The band-wise response reads as a linear operator relation.

$$
\big(I+\lambda_j\mathcal D_j+\kappa_j\mathcal C_j\big)\Delta T_j
=\big(\mu_j\mathcal D_j+\eta_j\mathcal C_j\big)B_j
$$

On the right, the two gains set how strongly slope and curvature reach TVT. On the left, the lag coefficient allows a spatial offset between input and response, and the damping coefficient limits amplification of short-range variation.

In the frequency domain the first derivative becomes multiplication by iω and the negated second derivative by the square of ω. Writing q for the frequency scaled by band length, the differential equation becomes algebraic.

$$
\big(1+i\lambda_jq_j+\kappa_jq_j^{2}\big)\widehat{\Delta T}_j
=\big(i\mu_jq_j+\eta_jq_j^{2}\big)\widehat B_j
$$

Solving for the ratio gives the band-wise transfer function.

$$
\boxed{\;
H_j(\omega)=\frac{\widehat{\Delta T}_j(\omega)}{\widehat B_j(\omega)}
=\frac{i\mu_jq_j+\eta_jq_j^{2}}{1+i\lambda_jq_j+\kappa_jq_j^{2}}\;}
$$

It is a rule for how much of each spatial frequency passes through to TVT and how its phase shifts on the way. The total change sums the band responses back in the spatial domain.

$$
\Delta T(s)=\sum_j\mathcal F^{-1}\left[H_j(\omega)\widehat B_j(\omega)\right]
$$

The transformer outputs the per-well transfer coefficients rather than TVT itself. Version 1 decomposes depth by spatial scale and links the slope and curvature of each scale to TVT through a frequency response.

---

## 4. Version 2: Low-Dimensional Paths and an Error Critic

Both versions predict coefficients rather than the path itself. In Version 1 those coefficients parameterize a filter acting on depth; here they parameterize the path directly.

The whole future Q path is written over a normalized position t running from zero to one, with terms for long-range trend, coupling to future depth, and local non-linear shape.

$$
q_\theta(t)=\beta_0\,t+\beta_z\,z^{\mathrm{rel}}(t)+\sum_{k=1}^{14}\beta_k\widetilde N_k(t)
$$

The absolute path and TVT follow from the last observed value and the scale factor, so sixteen numbers stand in for a future sequence of length M: the search space shrinks, and smoothness is built into the representation.

$$
Q_\theta(t)=Q_0+S_T\,q_\theta(t),
\qquad
T_\theta(t)=Q_\theta(t)-Z(t)
$$

A separate critic takes the observed well features and a candidate parameter vector, and predicts the error that candidate would incur on the true future.

$$
\widehat E_\psi(X,\theta)\approx E(\theta),
\qquad
\theta^\star=\arg\min_\theta\widehat E_\psi(X,\theta)
$$

Version 1 judged candidates by their fit inside the observed interval; Version 2 trains the judge on the true hidden interval of the training wells. The low-dimensional path and the split between generation and evaluation are what change here.

---

## 5. Version 3: Actor–Critic Path Generation

Version 2 fixed a whole path at once and scored it when finished. Version 3 chooses one segment at a time, and the critic scores the choice rather than the result.

$$
x_j\;\xrightarrow{\;\pi_\varphi\;}\;a_j\;\longrightarrow\;x_{j+1}=\Phi(x_j,a_j)
$$

The state holds the current interval's features together with the path change accumulated so far. From it the actor combines a typewell reference point, a retrieved source trajectory, and its own accumulated correction into the next control point, with a mixing coefficient between zero and one setting how far the source is followed.

$$
c_j=b_j+d_j+m_j\,(p_j-b_j)
$$

Each segment earns a reward for improving on a base path, and the advantage — the discounted reward collected from that point on, less what the critic expected — trains the actor under PPO.

$$
r_j\approx E_j^{\mathrm{base}}-E_j^{\mathrm{agent}},
\qquad
A_j=\sum_{\tau=j}^{J-1}\gamma^{\tau-j}r_\tau-V_\psi(x_j)
$$

---

## 6. Version 4: Calibration of Greedy Inference

Version 4 adds no generator. Submissions used a single greedy rollout per fold, so what separates this version from the last is what happens after inference.

Each fold keeps whichever of the actor path and a conservative base path did better on out-of-fold validation.

$$
T_f^{\mathrm{selected}}=\arg\min_{T\in\{T_f^{\mathrm{agent}},\;T_f^{\mathrm{base}}\}}\mathrm{RMSE}_{\mathrm{OOF}}(T)
$$

The selected path is then pulled back toward the last value actually measured, trading a little bias for reduced variance over a long extrapolation.

$$
T_f^{\mathrm{calibrated}}(s)=T_0+\alpha_f\big[T_f^{\mathrm{selected}}(s)-T_0\big]
$$

The calibrated folds are finally averaged with weights proportional to the inverse square of each fold's out-of-fold RMSE.

---

## 7. Conclusion

The four versions changed the shape of the question more than the size of the model: a linear system in the frequency domain, then a low-dimensional function space, then a sequence of decisions, then an estimator to be calibrated. Each step altered how the path is represented, what counts as a good path, or how one is chosen, and the score improved across all four.