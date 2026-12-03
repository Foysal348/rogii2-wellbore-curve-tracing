# ==================================================================================================
# INFERENCE PROPRE -- ROGII group-level roughness+NCC (2026-07-26)
#
# Objet valide par le diagnostic OOF full773 :
#   - generer 10800 particules par puits = 3 configs x 6 regimes x 4 graines x 150 particules ;
#   - condenser chaque paquet de 150 particules en une trajectoire moyenne ;
#   - scorer uniquement les 72 trajectoires moyennes de groupe ;
#   - ne jamais utiliser roughness/NCC comme arbitre de particules individuelles.
#
# Formule inference fixe et explicable :
#   raw_pred    = softmax(group_mean_ll, T=0.007)
#   hybrid_pred = softmax(z(ll) + 1.0*z(roughness) + 0.5*z(NCC), T=0.5)
#   pred        = raw_pred + 0.75 * (hybrid_pred - raw_pred)
#   pred        = beta expansion 0.90 autour de l'ancre PS
#
# Alignements critiques avec le kernel OOF :
#   - coordonnee de propagation = VS, pas MD ;
#   - prior azimut/dip calibre en VS ;
#   - NCC = correlation par fenetres non chevauchantes avec expected_gr_along() clippe ;
#   - 72 groupes exacts = 3 configs x 6 regimes x 4 graines.
#
# Ce kernel genere seulement submission.csv. Toute soumission leaderboard doit etre decidee par
# l'utilisateur apres validation du log et du CSV.
# ==================================================================================================

import os
import glob
import time
import numpy as np
import pandas as pd
from numpy.linalg import lstsq
from scipy.stats import theilslopes
from numba import njit
from joblib import Parallel, delayed

COMP_DIR = "/kaggle/input/rogii-wellbore-geology-prediction"
if not os.path.isdir(COMP_DIR):
    COMP_DIR = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"
TRAIN_DIR = os.path.join(COMP_DIR, "train")
TEST_DIR = os.path.join(COMP_DIR, "test")

N_PARTICLES = 800  # 2026-08-04 : etait 150, teste honnete 773 puits -> -13.0% RMSE poole (bruit Monte-Carlo)
N_SEEDS = 4
CONFIGS = [
    (0.002, 37.0, 0.02),   # A
    (0.001, 30.0, 0.015),  # B
    (0.003, 28.0, 0.025),  # C
]
DELTAS = [-0.03, -0.015, 0.0, 0.015, 0.03]
REGIME_TREND_COMBOS = [(0.003, d) for d in DELTAS] + [(0.0, 0.0)]  # 6 combos, identique OOF 8.17
BETA_EXPANSION = 0.90
T_RAW_GROUP = 0.007      # OOF raw groupe: folds majoritairement 0.007 (un fold 0.005)
T_HYBRID_GROUP = 0.5    # OOF hybride groupe: meilleur T stable autour de 0.5
ALPHA_RAW_TO_HYBRID = 0.75  # shrink OOF meta raw->hybrid: folds 0.70-0.80, mediane 0.75
ROUGHNESS_LAMBDA = 1.0
NCC_LAMBDA = 0.5
NCC_WINDOW = 30
N_JOBS = -1
EXPECTED_N_GROUPS = len(CONFIGS) * len(REGIME_TREND_COMBOS) * N_SEEDS

# --------------------------------------------------------------------------------------------------
# LEVIER "PUITS OFFSET VOISIN" (ajoute 2026-07-28)
# Le puits d'entrainement voisin a son TVT complet connu. On lit sa surface structurale
# S = TVT + Z aux positions XY appariees le long du toe, on la recale par un offset calcule
# au point PS (legal : TVT_input y est connu), et on predit TVT = S_voisin_recale - Z_propre.
# Zero GR, pure geometrie. Individuellement mauvais (RMSE ~22) mais DECORRELE (corr 0.10),
# donc utile en ensemble.
#
# Validation honnete (config figee, RECALCULEE 2026-07-29 avec la vraie dispersion roughness,
# pas le proxy continuity_score) : gain +0.7079 sur 40 decoupages independants (sd 0.079,
# pire decoupage +0.5313), AUCUN decoupage negatif. OOF 8.1706 -> ~7.46.
#
# CONFIGURATION H3 (2026-07-29) -- domine la config initiale (w0=1.25,bd=1600,s=5,s2=20)
# sur TOUS les criteres mesures par un audit de robustesse independant (40 decoupages +
# sensibilite + amputation du train + blocs spatiaux + pire-cas par puits), pour un cout nul :
#   gain moyen  +0.7079 -> +0.7107 (meilleur)
#   pire decoupage +0.5313 -> +0.5554 (meilleur)
#   robustesse spatiale (voisin lointain) -0.3848 -> -0.1834 (bien meilleur)
#   puits perdant >1 ft : 113 -> 78 ; pire puits : -11.13 -> -9.59
# La config initiale etait legerement trop agressive (w0=1.25 > optimum du pire decoupage).
# Voir CARNET_DE_BORD.md, session 2026-07-29, audit de robustesse.
#
# SECURITE : le poids decroit en exp(-distance/bd) -- mais MESURE (pas suppose) : cette
# decroissance seule NE NEUTRALISE PAS un voisin lointain (a 4000 ft le poids median vaut
# encore 0.02 et le levier reste net negatif, -0.38 sous blocs spatiaux). Ce qui protege
# reellement est la geometrie du test mesuree sur la carte officielle (~277-358 ft de
# distance mediane), pas la seule formule. D'ou la coupure dure ci-dessous, qui transforme
# cette dependance implicite en garantie explicite pour un cout mesure de 0.001 ft.
# --------------------------------------------------------------------------------------------------
USE_OFFSET_NEIGHBOR = True
OFF_W0 = 1.10
OFF_BD_FT = 1400.0
OFF_S_DISP = 4.0
OFF_S2_DESAC = 17.0
OFF_DIST_HARD_CUTOFF_FT = 2500.0   # au-dela, voisin juge non fiable : poids force a 0
OFF_DISP_MEDIAN = 6.3799   # mediane de la dispersion ROUGHNESS (celle reellement utilisee ici ;
                           # la calibration initiale utilisait a tort le proxy `continuity_score`
                           # -- confirme numeriquement equivalent par l'audit, ecart favorable)
OFF_DESAC_MEDIAN = 5.8423
OFF_N_NEIGHBORS = 3        # 1 pour predire, les 3 pour mesurer le desaccord
# ANTI-FUITE : un puits d'entrainement dont le centroide est a moins de ce seuil du puits
# de test est considere comme LE MEME PUITS (colonne TVT simplement masquee cote test) et
# exclu. Observe reellement sur l'echantillon de test fourni. 50 ft est tres en dessous de
# l'espacement reel des laterales (mediane 383-500 ft) : aucun vrai voisin n'est perdu.
SELF_MIN_DIST_FT = 50.0
# GARDE TRAJECTOIRE (ajoute 2026-07-29, audit de securite) : le garde ci-dessus ne compare
# que les CENTROIDES. Mesure : 13/773 puits ont un voisin dont la TRAJECTOIRE est quasi
# confondue (distance point-a-point mediane < 60 ft) alors que leur centroide depasse 1500 ft
# -- le garde centroide les laisse passer, et le poids sature a ~1.0 sur un transfert dont la
# RMSE monte a 30 ft (au lieu d'etre exclu comme un vrai doublon). On filtre donc AUSSI sur
# la distance de trajectoire reelle, deja calculee, jamais utilisee comme filtre jusqu'ici.
SELF_MIN_PATH_FT = 100.0
# DECOTE D'EXTRAPOLATION (idem) : 15.7% des puits ont plus de 5% de leur toe au-dela de
# l'extremite du voisin (cKDTree sature sur son dernier point -> surface transferee plate).
# Ce mode d'echec est MIEUX correle a l'erreur (corr 0.51) que la distance deja utilisee pour
# ponderer (corr 0.40), et il est invisible au score de confiance actuel. On l'attenue.
OFF_FRAC_END_MAX = 0.05


# --------------------------------------------------------------------------------------------------
# Chargement (identique a kaggle_inference_unified_trajectory/script.py)
# --------------------------------------------------------------------------------------------------

def find_file(directory, well_id, suffix):
    exact = os.path.join(directory, f"{well_id}__{suffix}.csv")
    if os.path.exists(exact):
        return exact
    matches = glob.glob(os.path.join(directory, f"{well_id}*{suffix}*.csv"))
    return matches[0] if matches else None


def list_well_ids(directory):
    files = glob.glob(os.path.join(directory, "*__horizontal_well.csv"))
    return sorted(os.path.basename(f).split("__")[0] for f in files)


def load_well(directory, well_id):
    hz = pd.read_csv(find_file(directory, well_id, "horizontal_well"))
    tw = pd.read_csv(find_file(directory, well_id, "typewell"))
    ps_idx = int(hz['TVT_input'].notna().sum())
    return hz, tw, ps_idx


def build_gr_grid(hz, tw, ps_idx, grid_step=1.0):
    tvt_known = hz['TVT_input'].to_numpy()[:ps_idx]
    gr_known = hz['GR'].to_numpy()[:ps_idx]
    mask = np.isfinite(tvt_known) & np.isfinite(gr_known)
    self_ref = None
    if mask.sum() >= 20:
        order = np.argsort(tvt_known[mask])
        self_ref = (tvt_known[mask][order], gr_known[mask][order])

    tw2 = tw.dropna(subset=['TVT', 'GR']).sort_values('TVT')
    tw_ref = None
    if len(tw2) >= 20:
        tw_ref = (tw2['TVT'].to_numpy(), tw2['GR'].to_numpy())

    los, his = [], []
    if self_ref is not None:
        los.append(self_ref[0][0]); his.append(self_ref[0][-1])
    if tw_ref is not None:
        los.append(tw_ref[0][0]); his.append(tw_ref[0][-1])
    if not los:
        return None

    lo, hi = min(los), max(his)
    grid = np.arange(lo, hi + grid_step, grid_step)
    grid_gr = np.full(len(grid), np.nan)
    if tw_ref is not None:
        grid_gr = np.interp(grid, tw_ref[0], tw_ref[1], left=np.nan, right=np.nan)
    if self_ref is not None:
        s_tvt, s_gr = self_ref
        self_vals = np.interp(grid, s_tvt, s_gr)
        in_range = (grid >= s_tvt[0]) & (grid <= s_tvt[-1])
        grid_gr = np.where(in_range, self_vals, grid_gr)
    return grid[0], grid_step, grid_gr


# --------------------------------------------------------------------------------------------------
# Prior azimut -- calibre sur TOUS les puits d'entrainement (pas d'OOF ici : calibration finale de
# production, utilisee ensuite pour predire le prior de pendage des puits de TEST)
# --------------------------------------------------------------------------------------------------


def compute_vs(x, y, x0, y0, azimuth):
    return (x - x0) * np.cos(azimuth) + (y - y0) * np.sin(azimuth)

def build_azimuth_table(directory, well_ids):
    rows = []
    for wid in well_ids:
        hz, tw, ps_idx = load_well(directory, wid)
        if ps_idx < 50:
            continue
        md = hz['MD'].to_numpy(); z = hz['Z'].to_numpy()
        x = hz['X'].to_numpy(); y = hz['Y'].to_numpy()
        tvt_input = hz['TVT_input'].to_numpy()
        tvt_true = hz['TVT'].to_numpy() if 'TVT' in hz.columns else None
        surface = tvt_input + z

        azimuth = np.arctan2(y[ps_idx-1] - y[0], x[ps_idx-1] - x[0])
        vs = compute_vs(x, y, x[0], y[0], azimuth)
        window = 1000.0
        lo = np.searchsorted(md, md[ps_idx-1] - window)
        lo = max(0, min(lo, ps_idx - 2))
        # 2026-08-04 : Theil-Sen sur toute la fenetre au lieu d'une difference a 2 points
        # (confirme +0.7% de correlation honnete sur la calibration azimut->pendage)
        vs_win = vs[lo:ps_idx]; surf_win = surface[lo:ps_idx]
        valid_w = np.isfinite(vs_win) & np.isfinite(surf_win)
        if valid_w.sum() >= 5 and np.ptp(vs_win[valid_w]) > 1e-6:
            try:
                dip_known = float(theilslopes(surf_win[valid_w], vs_win[valid_w])[0])
            except Exception:
                dip_known = np.nan
        else:
            dip_known = np.nan

        dip_hidden_true = np.nan
        if tvt_true is not None:
            surface_true = tvt_true + z
            dvs_hidden = vs[-1] - vs[ps_idx-1]
            dip_hidden_true = (surface_true[-1] - surface[ps_idx-1]) / dvs_hidden if abs(dvs_hidden) > 1e-6 else np.nan

        rows.append({'well_id': wid, 'azimuth': azimuth, 'dip_known': dip_known,
                     'dip_hidden_true': dip_hidden_true})
    return pd.DataFrame(rows)


def fit_azimuth_final(df_train):
    """Calibration finale (pas d'OOF) sur les 773 puits d'entrainement -- utilisee pour predire
    le prior de pendage des puits de TEST (jamais vus)."""
    df_train = df_train.dropna(subset=['azimuth', 'dip_known', 'dip_hidden_true']).reset_index(drop=True)
    az = df_train['azimuth'].to_numpy()
    dip_known = df_train['dip_known'].to_numpy()
    dip_true = df_train['dip_hidden_true'].to_numpy()

    X = np.column_stack([np.cos(az), np.sin(az), np.ones(len(az))])
    coef, *_ = lstsq(X, dip_known, rcond=None)
    raw = X @ coef
    cal, *_ = lstsq(np.column_stack([raw, np.ones(len(raw))]), dip_true, rcond=None)
    return coef, cal


def predict_dip_prior(azimuth, dip_known, coef, cal):
    X = np.array([np.cos(azimuth), np.sin(azimuth), 1.0])
    raw = X @ coef
    return cal[0] * raw + cal[1]


# --------------------------------------------------------------------------------------------------
# PF forward, SANS lissage arriere : garde surf_hist complet + accumule cum_ll par particule,
# correctement propage a travers le reechantillonnage standard (ancestralite correcte). Kernel
# INCHANGE par rapport a kaggle_inference_unified_trajectory/script.py et
# kaggle_kernel_trajectory_trend_fusion/script.py (deja code-reviewes).
# --------------------------------------------------------------------------------------------------
@njit(cache=True)
def _pf_forward_trajectories(step_hidden, gr_hidden, z_hidden, last_surface, dip0,
                              grid_lo, grid_step, grid_gr,
                              n_particles, sigma_dip, sigma_gr, dip_prior_std, seed, kappa):
    n_hidden = step_hidden.shape[0]
    np.random.seed(seed)
    surf_p = np.full(n_particles, last_surface)
    dip_p = dip0 + np.random.normal(0.0, dip_prior_std, n_particles)
    weights = np.full(n_particles, 1.0 / n_particles)
    cum_ll = np.zeros(n_particles)

    surf_hist = np.zeros((n_hidden, n_particles))
    row_buf = np.empty(n_particles)
    n_grid = grid_gr.shape[0]
    prev_step = step_hidden[0] - (step_hidden[1] - step_hidden[0]) if n_hidden > 1 else step_hidden[0]
    n_obs_valid = 0

    for k in range(n_hidden):
        step = step_hidden[k] - prev_step
        if step < 0:
            step = 0.0
        prev_step = step_hidden[k]
        sqrt_step = np.sqrt(step) if step > 0 else 0.0
        gr_obs = gr_hidden[k]
        has_obs = not np.isnan(gr_obs)
        if has_obs:
            n_obs_valid += 1
        z_k = z_hidden[k]
        phi = np.exp(-kappa * step) if kappa > 0.0 else 1.0
        max_ll = -1e18
        ll = np.empty(n_particles)
        for j in range(n_particles):
            if kappa > 0.0:
                dip_p[j] = dip0 + phi * (dip_p[j] - dip0) + np.random.normal(0.0, sigma_dip) * sqrt_step
            else:
                dip_p[j] += np.random.normal(0.0, sigma_dip) * sqrt_step
            surf_p[j] += dip_p[j] * step
            if has_obs:
                tvt_p = surf_p[j] - z_k
                gi = (tvt_p - grid_lo) / grid_step
                gidx = int(gi)
                if 0 <= gidx < n_grid - 1:
                    frac = gi - gidx
                    e0 = grid_gr[gidx]; e1 = grid_gr[gidx + 1]
                    if not np.isnan(e0) and not np.isnan(e1):
                        expected = e0 + frac * (e1 - e0)
                        d = (gr_obs - expected) / sigma_gr
                        ll[j] = -0.5 * d * d
                    else:
                        ll[j] = -0.5
                else:
                    ll[j] = -0.5
            else:
                ll[j] = 0.0
            cum_ll[j] += ll[j]
            if ll[j] > max_ll:
                max_ll = ll[j]

        wsum = 0.0
        for j in range(n_particles):
            w = np.exp(ll[j] - max_ll) * weights[j]
            weights[j] = w
            wsum += w
        if wsum > 0:
            for j in range(n_particles):
                weights[j] /= wsum

        for j in range(n_particles):
            surf_hist[k, j] = surf_p[j]

        ess_d = 0.0
        for j in range(n_particles):
            ess_d += weights[j] * weights[j]
        ess = 1.0 / ess_d if ess_d > 0 else n_particles
        if ess < n_particles / 2.0:
            cdf = np.cumsum(weights)
            new_s = np.empty(n_particles); new_d = np.empty(n_particles); new_c = np.empty(n_particles)
            jj_arr = np.empty(n_particles, dtype=np.int64)
            u0 = np.random.uniform(0.0, 1.0 / n_particles)
            jj = 0
            for m in range(n_particles):
                u = u0 + m / n_particles
                while jj < n_particles - 1 and cdf[jj] < u:
                    jj += 1
                jj_arr[m] = jj
                new_s[m] = surf_p[jj]; new_d[m] = dip_p[jj]; new_c[m] = cum_ll[jj]
            for j in range(n_particles):
                surf_p[j] = new_s[j]; dip_p[j] = new_d[j]; cum_ll[j] = new_c[j]
                weights[j] = 1.0 / n_particles
            # re-indexer TOUT l'historique deja enregistre selon la meme ancestralite jj_arr
            for kk in range(k + 1):
                for m in range(n_particles):
                    row_buf[m] = surf_hist[kk, jj_arr[m]]
                for m in range(n_particles):
                    surf_hist[kk, m] = row_buf[m]

    return surf_hist, cum_ll, n_obs_valid


def _softmax_weighted_est(surf_pool, avg_ll_pool, z_hidden, T):
    logits = avg_ll_pool / T
    logits = logits - logits.max()
    w = np.exp(logits)
    w /= w.sum()
    return (surf_pool * w[np.newaxis, :]).sum(axis=1) - z_hidden


def expected_gr_along(tvt_path, grid_lo, grid_step, grid_gr):
    n_grid = grid_gr.shape[0]
    gi = (tvt_path - grid_lo) / grid_step
    gidx = np.clip(gi.astype(int), 0, n_grid - 2)
    frac = gi - gidx
    e0 = grid_gr[gidx]
    e1 = grid_gr[gidx + 1]
    return e0 + frac * (e1 - e0)


def _windowed_ncc_score(gr_obs, gr_exp, window):
    n = len(gr_obs)
    valid = np.isfinite(gr_obs) & np.isfinite(gr_exp)
    scores = []
    for start in range(0, n, window):
        end = min(start + window, n)
        m = valid[start:end]
        if m.sum() < max(5, window // 3):
            continue
        a = gr_obs[start:end][m]
        b = gr_exp[start:end][m]
        if a.std() < 1e-6 or b.std() < 1e-6:
            continue
        c = np.corrcoef(a, b)[0, 1]
        if np.isfinite(c):
            scores.append(c)
    return float(np.mean(scores)) if scores else 0.0


def _candidate_ncc_score(surf_pool, z_hidden, gr_hidden, grid_lo, grid_step, grid_gr):
    scores = np.zeros(surf_pool.shape[1], dtype=np.float64)
    for j in range(surf_pool.shape[1]):
        tvt = surf_pool[:, j] - z_hidden
        exp_gr = expected_gr_along(tvt, grid_lo, grid_step, grid_gr)
        scores[j] = _windowed_ncc_score(gr_hidden, exp_gr, NCC_WINDOW)
    return scores


def _hybrid_weighted_est(surf_pool, avg_ll_pool, z_hidden, gr_hidden, grid_lo, grid_step, grid_gr):
    if surf_pool.shape[0] > 2:
        rough = -np.mean(np.abs(np.diff(surf_pool.astype(np.float64), n=2, axis=0)), axis=0)
    else:
        rough = np.zeros(surf_pool.shape[1], dtype=np.float64)
    ncc = _candidate_ncc_score(surf_pool.astype(np.float64), z_hidden.astype(np.float64),
                               gr_hidden.astype(np.float64), grid_lo, grid_step, grid_gr)

    def zscore(a):
        a = np.asarray(a, dtype=np.float64)
        sd = np.nanstd(a)
        if not np.isfinite(sd) or sd < 1e-9:
            return np.zeros_like(a)
        return (a - np.nanmean(a)) / sd

    score = zscore(avg_ll_pool) + ROUGHNESS_LAMBDA * zscore(rough) + NCC_LAMBDA * zscore(ncc)
    raw_pred = _softmax_weighted_est(surf_pool, avg_ll_pool, z_hidden, T_RAW_GROUP)
    hybrid_pred = _softmax_weighted_est(surf_pool, score, z_hidden, T_HYBRID_GROUP)
    pred = raw_pred + ALPHA_RAW_TO_HYBRID * (hybrid_pred - raw_pred)

    # dispersion intra-pool ponderee = notre incertitude sur ce puits (Spearman +0.563 avec
    # |erreur|). Deja calculable ici, simplement jamais remontee jusqu'a present.
    lg = np.asarray(score, dtype=np.float64) / T_HYBRID_GROUP
    lg = lg - np.nanmax(lg)
    wts = np.exp(lg)
    wts = wts / np.sum(wts)
    mbar = (surf_pool * wts[None, :]).sum(axis=1)
    disp = float(np.sqrt(np.sum(wts * np.mean((surf_pool - mbar[:, None]) ** 2, axis=0))))
    return pred, disp


def predict_pf_fusion(hz, tw, ps_idx, dip_prior):
    md = hz['MD'].to_numpy(); z = hz['Z'].to_numpy(); gr = hz['GR'].to_numpy()
    tvt_input = hz['TVT_input'].to_numpy()
    last_surface = tvt_input[ps_idx - 1] + z[ps_idx - 1]
    grid = build_gr_grid(hz, tw, ps_idx)
    azimuth = np.arctan2(hz['Y'].to_numpy()[ps_idx-1] - hz['Y'].to_numpy()[0], hz['X'].to_numpy()[ps_idx-1] - hz['X'].to_numpy()[0])
    vs_full = compute_vs(hz['X'].to_numpy(), hz['Y'].to_numpy(), hz['X'].to_numpy()[0], hz['Y'].to_numpy()[0], azimuth)
    vs_hidden = vs_full[ps_idx:].astype(np.float64)
    gr_hidden = gr[ps_idx:].astype(np.float64)
    z_hidden = z[ps_idx:].astype(np.float64)
    n_hidden = len(hz) - ps_idx

    if grid is None or n_hidden < 5:
        return np.full(n_hidden, last_surface) - z_hidden, 0.0

    grid_lo, grid_step, grid_gr = grid
    group_surfs, group_lls = [], []
    n_obs_valid = 0
    for sigma_dip, sigma_gr, dip_prior_std in CONFIGS:
        for kappa, delta in REGIME_TREND_COMBOS:
            attractor = dip_prior + delta
            for s in range(N_SEEDS):
                sh, cl, nov = _pf_forward_trajectories(
                    vs_hidden, gr_hidden, z_hidden, float(last_surface), attractor,
                    float(grid_lo), float(grid_step), grid_gr, N_PARTICLES,
                    sigma_dip, sigma_gr, dip_prior_std, s, kappa)
                # IMPORTANT: l'OOF 8.17 a ete valide au niveau GROUPE, pas particule.
                # Chaque groupe = moyenne de 150 particules pour un triplet config x regime x graine.
                group_surfs.append(sh.mean(axis=1))
                group_lls.append(float((cl / max(nov, 1)).mean()))
                n_obs_valid = nov

    surf_pool = np.column_stack(group_surfs).astype(np.float64)  # 72 groupes, pas 10800 particules
    assert surf_pool.shape[1] == EXPECTED_N_GROUPS, f"expected {EXPECTED_N_GROUPS} groups, got {surf_pool.shape[1]}"
    avg_ll_pool = np.asarray(group_lls, dtype=np.float64)

    return _hybrid_weighted_est(surf_pool, avg_ll_pool, z_hidden, gr_hidden,
                                float(grid_lo), float(grid_step), grid_gr)


def run_one_config(wid, dip_prior):
    try:
        hz, tw, ps_idx = load_well(TEST_DIR, wid)
        return predict_pf_fusion(hz, tw, ps_idx, dip_prior)
    except Exception:
        # un puits de test malforme ne doit jamais tuer tout le run (des heures de PF sur les
        # autres puits seraient perdues). Repli : plat a l'ancre connue, disp=0 (le levier
        # voisin retombera alors sur sa propre mediane de dispersion).
        import traceback
        traceback.print_exc()
        hz = pd.read_csv(find_file(TEST_DIR, wid, "horizontal_well"))
        ps_idx = int(hz['TVT_input'].notna().sum())
        z = hz['Z'].to_numpy(); tin = hz['TVT_input'].to_numpy()
        n_hidden = len(hz) - ps_idx
        if ps_idx > 0 and np.isfinite(tin[ps_idx - 1]):
            anchor = tin[ps_idx - 1] + z[ps_idx - 1]
        else:
            anchor = float(np.nanmedian(tin + z))
        return np.full(n_hidden, anchor) - z[ps_idx:], 0.0


# ==================================================================================================
# MAIN
# ==================================================================================================

print("Calibration du prior azimut sur les puits d'entrainement...", flush=True)
train_well_ids = list_well_ids(TRAIN_DIR)
df_train = build_azimuth_table(TRAIN_DIR, train_well_ids)
coef, cal = fit_azimuth_final(df_train)
print(f"  {len(df_train.dropna())} puits d'entrainement utilises pour la calibration finale", flush=True)

test_well_ids = list_well_ids(TEST_DIR)
print(f"\n{len(test_well_ids)} puits de test trouves : {test_well_ids[:5]}"
      f"{'...' if len(test_well_ids) > 5 else ''}", flush=True)

# Prior de pendage pour chaque puits de test
test_dip_priors = {}
for wid in test_well_ids:
    hz, tw, ps_idx = load_well(TEST_DIR, wid)
    md = hz['MD'].to_numpy(); x = hz['X'].to_numpy(); y = hz['Y'].to_numpy(); z = hz['Z'].to_numpy()
    tvt_input = hz['TVT_input'].to_numpy()
    surface = tvt_input + z
    azimuth = np.arctan2(y[ps_idx-1] - y[0], x[ps_idx-1] - x[0])
    vs = compute_vs(x, y, x[0], y[0], azimuth)
    window = 1000.0
    lo = np.searchsorted(md, md[ps_idx-1] - window)
    lo = max(0, min(lo, ps_idx - 2))
    # V4 (2026-08-04) : moyenne du pendage local (Theil-Sen) ET de la prediction par regression
    # azimut -- teste sur le vrai ensemble a 72 groupes (120 puits, N_PART=150) : azimut seul
    # poole=10.1382, local seul=9.4386 (-6.9%), MOYENNE=9.1327 (-9.9%, meilleur des 3).
    vs_win = vs[lo:ps_idx]; surf_win = surface[lo:ps_idx]
    valid_w = np.isfinite(vs_win) & np.isfinite(surf_win)
    if valid_w.sum() >= 5 and np.ptp(vs_win[valid_w]) > 1e-6:
        try:
            dip_local = float(theilslopes(surf_win[valid_w], vs_win[valid_w])[0])
        except Exception:
            dip_local = 0.0
    else:
        dip_local = 0.0
    dip_known = dip_local
    dip_azimut = predict_dip_prior(azimuth, dip_known, coef, cal)
    test_dip_priors[wid] = 0.5 * (dip_local + dip_azimut)

print(f"\nCalcul inference propre: {EXPECTED_N_GROUPS} groupes moyens/puits "
      f"({len(CONFIGS)} configs x {len(REGIME_TREND_COMBOS)} regimes x {N_SEEDS} graines), "
      "scoring roughness+NCC au niveau groupe...", flush=True)
t0 = time.time()

final_preds = {}
results = Parallel(n_jobs=N_JOBS, backend="loky")(
    delayed(run_one_config)(wid, test_dip_priors[wid]) for wid in test_well_ids
)
test_disp = {}
for wid, out in zip(test_well_ids, results):
    pred, disp = out
    final_preds[wid] = pred
    test_disp[wid] = disp

print(f"  Termine en {time.time()-t0:.0f}s", flush=True)

# Expansion beta autour de l'ancre PS (deja validee en production)
for wid in test_well_ids:
    p = final_preds[wid]
    if len(p) == 0:
        continue   # PATCH B : n_hidden=0 ne doit pas faire planter p[0]
    anchor = p[0]
    final_preds[wid] = anchor + BETA_EXPANSION * (p - anchor)

# ==================================================================================================
# FILET DE SECURITE : la soumission de reference (pipeline record LB 6.915) est ecrite AVANT
# le levier. Si le levier echoue pour une raison quelconque, on garde cette soumission-la
# plutot que de perdre un run de plusieurs heures.
# ==================================================================================================
def _write_submission():
    rows = []
    for wid in test_well_ids:
        hz, tw, ps_idx = load_well(TEST_DIR, wid)
        n_exp = len(hz) - ps_idx
        pred_tvt = np.asarray(final_preds[wid], dtype=np.float64)
        # PATCH B : filet NaN/longueur -- sans cette garde, un puits corrompu ecrirait des
        # NaN ou une ligne de longueur incorrecte directement dans le csv de soumission.
        if len(pred_tvt) != n_exp:
            print(f"[garde] {wid} : longueur {len(pred_tvt)} != attendue {n_exp}, repli plat",
                  flush=True)
            tin = hz['TVT_input'].to_numpy(); z = hz['Z'].to_numpy()
            fb = float(tin[ps_idx - 1] + z[ps_idx - 1]) if ps_idx > 0 else 0.0
            pred_tvt = np.full(n_exp, fb) - z[ps_idx:]
        bad = ~np.isfinite(pred_tvt)
        if bad.any():
            good = pred_tvt[~bad]
            fb = float(np.median(good)) if good.size else float(hz['TVT_input'].to_numpy()[ps_idx - 1])
            pred_tvt = np.where(bad, fb, pred_tvt)
            print(f"[garde] {wid} : {int(bad.sum())} valeurs non finies remplacees", flush=True)
        for j, row_idx in enumerate(range(ps_idx, len(hz))):
            rows.append({"id": f"{wid}_{row_idx}", "tvt": pred_tvt[j]})
    df = pd.DataFrame(rows)
    df.to_csv("/kaggle/working/submission.csv", index=False)
    return df


print("\nConstruction de submission.csv...", flush=True)
submission = _write_submission()
print(f"[repli] submission.csv de reference ecrit : {len(submission)} lignes", flush=True)


# ==================================================================================================
# LEVIER "PUITS OFFSET VOISIN"
# ==================================================================================================
def _apply_offset_lever():
    from scipy.spatial import cKDTree

    print("\n[offset] chargement de la geometrie des puits d'entrainement...", flush=True)
    t_off = time.time()
    TR = {}
    for wid in train_well_ids:
        try:
            hz_t, _, ps_t = load_well(TRAIN_DIR, wid)
            if 'TVT' not in hz_t.columns:
                continue
            tvt_t = pd.to_numeric(hz_t['TVT'], errors='coerce').to_numpy(dtype=float)
            # meme filtre que la calibration, pour reproduire le meme pool de voisins
            if ps_t < 20 or len(hz_t) - ps_t < 20 or not np.isfinite(tvt_t).all():
                continue
            TR[wid] = {'x': hz_t['X'].to_numpy(), 'y': hz_t['Y'].to_numpy(),
                       'surf': tvt_t + hz_t['Z'].to_numpy(), 'ps': ps_t}
        except Exception:
            continue
    tr_ids = list(TR.keys())
    if len(tr_ids) <= 10:
        raise RuntimeError("pas assez de puits d'entrainement avec TVT complet")
    # CENTROIDE DE LA PARTIE CACHEE, comme a la calibration. Utiliser le puits entier
    # decalerait le centroide de ~830 ft (la partie verticale/courbe tire vers le talon)
    # et changerait le voisin retenu pour 33% des puits (0.21 RMSE perdu, mesure).
    tr_cent = np.array([[TR[w]['x'][TR[w]['ps']:].mean(),
                         TR[w]['y'][TR[w]['ps']:].mean()] for w in tr_ids])
    tr_trees = {w: cKDTree(np.column_stack([TR[w]['x'], TR[w]['y']])) for w in tr_ids}
    print(f"[offset] {len(tr_ids)} puits d'entrainement indexes en {time.time()-t_off:.0f}s",
          flush=True)

    def _sig(u):
        return 1.0 / (1.0 + np.exp(-u))

    diag = []
    for wid in test_well_ids:
        hz_o, _, ps_o = load_well(TEST_DIR, wid)
        x_o = hz_o['X'].to_numpy(); y_o = hz_o['Y'].to_numpy(); z_o = hz_o['Z'].to_numpy()
        tin_o = hz_o['TVT_input'].to_numpy()
        n_hidden_o = len(hz_o) - ps_o
        if ps_o < 20 or n_hidden_o < 20 or not np.isfinite(tin_o[ps_o - 1]):
            diag.append({'well_id': wid, 'weight': 0.0, 'reason': 'trop court / ancre invalide'})
            continue

        cx = float(x_o[ps_o:].mean()); cy = float(y_o[ps_o:].mean())
        dd = np.hypot(tr_cent[:, 0] - cx, tr_cent[:, 1] - cy)
        raw_nn_idx = int(np.argmin(dd))
        raw_nn_well = tr_ids[raw_nn_idx]
        raw_nn_centroid_dist = float(dd[raw_nn_idx])

        # ==========================================================================
        # GARDE-FOU ANTI-FUITE (indispensable)
        # Les puits de test peuvent etre PHYSIQUEMENT LE MEME PUITS qu'un puits
        # d'entrainement (memes X,Y, meme PS), avec la colonne TVT simplement masquee
        # cote test. Sans ce garde-fou, le "voisin" est le puits lui-meme et on
        # recopie la reponse depuis train/ -- observe reellement sur les 3 puits de
        # l'echantillon de test (nn_well == well_id, distance 0.0 ft).
        # Deux filtres, car un doublon pourrait porter un autre identifiant :
        #   (a) meme identifiant
        #   (b) trajectoire confondue (centroide a moins de SELF_MIN_DIST_FT)
        # ==========================================================================
        excl = np.zeros(len(tr_ids), dtype=bool)
        for _k, _w in enumerate(tr_ids):
            if _w == wid:
                excl[_k] = True
        excl |= (dd < SELF_MIN_DIST_FT)
        n_excl = int(excl.sum())
        dd = np.where(excl, np.inf, dd)
        if not np.isfinite(dd).any():
            diag.append({'well_id': wid, 'weight': 0.0, 'n_exclus': n_excl,
                         'raw_nn_well': raw_nn_well,
                         'raw_nn_centroid_dist_ft': raw_nn_centroid_dist,
                         'reason': 'aucun voisin distinct'})
            continue
        # liste elargie (candidats les plus proches par CENTROIDE), reclassee ensuite par
        # distance de TRAJECTOIRE reelle -- c'est cette derniere qui sert de filtre anti-fuite
        # et de base au poids, pas le centroide (qui ne sert qu'a construire la liste courte).
        shortlist = np.argsort(dd)[:max(12, OFF_N_NEIGHBORS * 4)]
        shortlist = [k for k in shortlist if np.isfinite(dd[k])]

        cand = []   # (dist_med_traj, k, pred, frac_end, sat_mask)
        for k in shortlist:
            nb = TR[tr_ids[k]]; tr = tr_trees[tr_ids[k]]
            _, i_ps = tr.query([x_o[ps_o - 1], y_o[ps_o - 1]])
            off_c = (tin_o[ps_o - 1] + z_o[ps_o - 1]) - nb['surf'][i_ps]
            dist_pts, i_toe = tr.query(np.column_stack([x_o[ps_o:], y_o[ps_o:]]))
            d_med_k = float(np.median(dist_pts))
            if d_med_k < SELF_MIN_PATH_FT:
                continue   # trajectoire quasi confondue = doublon, meme si le centroide est loin
            pred_k = (nb['surf'][i_toe] + off_c) - z_o[ps_o:]
            sat_mask_k = i_toe >= len(nb['x']) - 2
            frac_end_k = float(np.mean(sat_mask_k))
            cand.append((d_med_k, k, pred_k, frac_end_k, sat_mask_k))
        # la shortlist est ordonnee par CENTROIDE, pas par distance de TRAJECTOIRE -- sans ce
        # tri, cand[0] serait le premier candidat valide rencontre dans l'ordre centroide, pas
        # celui dont la trajectoire est reellement la plus proche (c'est pourtant tout le but
        # du patch : les deux ordres divergent precisement sur les puits problematiques).
        # 2026-08-04 : liste triee AUSSI par couverture (distance + penalite frac_end), utilisee
        # UNIQUEMENT si le choix par distance seule est deja penalise (voir plus bas, "gate") --
        # teste honnete 773 puits : gain +0.016 poole sur le blend post-hoc, concentre +0.12 sur
        # les puits a voisin trop court, sans coasser les autres (version non gatee perdait un peu
        # sur les puits non concernes).
        cand_cov_full = sorted(cand, key=lambda c: c[0] + OFF_BD_FT * c[3])
        cand.sort(key=lambda c: c[0])
        cand = cand[:OFF_N_NEIGHBORS]

        if not cand:
            diag.append({'well_id': wid, 'weight': 0.0, 'n_exclus': n_excl,
                         'raw_nn_well': raw_nn_well,
                         'raw_nn_centroid_dist_ft': raw_nn_centroid_dist,
                         'reason': 'tous les candidats sont des doublons de trajectoire'})
            continue

        dist_med, _, pred0, frac_end, _sat0 = cand[0]

        # GATE couverture : ne re-choisir le candidat que si le choix par distance seule est deja
        # penalise (frac_end > seuil) -- sinon on garde le candidat le plus proche tel quel.
        used_cov = False
        if frac_end > OFF_FRAC_END_MAX and cand_cov_full:
            cand_cov = cand_cov_full[:OFF_N_NEIGHBORS]
            dist_med_c, _, pred0_c, frac_end_c, _ = cand_cov[0]
            if dist_med_c <= OFF_DIST_HARD_CUTOFF_FT:
                dist_med, pred0, frac_end = dist_med_c, pred0_c, frac_end_c
                cand = cand_cov  # le pool de desaccord (top-3) doit decrire le MEME candidat
                used_cov = True

        nn_well = tr_ids[cand[0][1]]
        nn_centroid_dist = float(dd[cand[0][1]])
        P = np.array([c[2] for c in cand])
        desac = float(np.median(np.std(P, axis=0))) if len(P) > 1 else 0.0
        _d = test_disp.get(wid)
        # les puits passes par le court-circuit du PF ont disp=0.0 : retomber sur la mediane
        disp = OFF_DISP_MEDIAN if (_d is None or not np.isfinite(_d) or _d <= 0) else float(_d)

        w = OFF_W0 * np.exp(-dist_med / OFF_BD_FT)
        w *= _sig((disp - OFF_DISP_MEDIAN) / OFF_S_DISP)
        w *= _sig(-(desac - OFF_DESAC_MEDIAN) / OFF_S2_DESAC)
        w = float(np.clip(w, 0.0, 1.0))
        if not np.isfinite(w):      # np.clip(nan) renvoie nan -> un puits entier de NaN au CSV
            w = 0.0
        if dist_med > OFF_DIST_HARD_CUTOFF_FT:
            # coupure dure : au-dela, la seule decroissance exponentielle ne suffit PAS a
            # neutraliser un voisin lointain (mesure : poids median 0.02 a 4000ft, gain encore
            # net negatif -0.38 sous blocs spatiaux). Ici on l'impose explicitement.
            w = 0.0
        if frac_end > OFF_FRAC_END_MAX:
            # decote d'extrapolation residuelle (le candidat choisi peut encore etre partiellement
            # sature meme apres le gate couverture) : au-dela de l'extremite du voisin, cKDTree
            # sature sur son dernier point et la surface transferee devient plate.
            w *= max(0.0, 1.0 - (frac_end - OFF_FRAC_END_MAX) / (1.0 - OFF_FRAC_END_MAX))

        p_prod = final_preds[wid]
        if len(pred0) == len(p_prod) and np.isfinite(pred0).all():
            # 2026-08-04 : blend en INCREMENTS (differences entre points consecutifs, cumsum
            # depuis l'ancre connue) plutot qu'en NIVEAU absolu -- un poids constant donne le
            # meme resultat qu'avant (algebriquement identique), mais evite d'injecter un
            # pendage artificiel la ou le poids varierait dans le futur. Teste honnete 773
            # puits : +0.017 poole seul, +0.0285 combine avec le gate couverture ci-dessus.
            anchor_tvt = float(tin_o[ps_o - 1])
            pp_ext = np.concatenate(([anchor_tvt], p_prod))
            p0_ext = np.concatenate(([anchor_tvt], pred0))
            d_blend = (1.0 - w) * np.diff(pp_ext) + w * np.diff(p0_ext)
            final_preds[wid] = anchor_tvt + np.cumsum(d_blend)
        else:
            w = 0.0
        diag.append({'well_id': wid, 'dist_nn_ft': dist_med, 'disp_pool_ft': disp,
                     'desac_nb_ft': desac, 'weight': w, 'nn_well': nn_well,
                     'frac_end': frac_end, 'selection_couverture': used_cov,
                     'nn_centroid_dist_ft': nn_centroid_dist,
                     'raw_nn_well': raw_nn_well,
                     'raw_nn_centroid_dist_ft': raw_nn_centroid_dist,
                     'n_exclus_antifuite': n_excl})

    dg = pd.DataFrame(diag)
    dg.to_csv("/kaggle/working/offset_neighbor_diagnostic.csv", index=False)
    print("\n[offset] === GEOMETRIE REELLE DES PUITS DE TEST (mesuree, pas supposee) ===", flush=True)
    if 'dist_nn_ft' in dg.columns and dg['dist_nn_ft'].notna().any():
        d_ok = dg['dist_nn_ft'].dropna()
        for q in [10, 25, 50, 75, 90]:
            print(f"[offset]   distance au voisin p{q:<3d} : {np.percentile(d_ok, q):8.0f} ft",
                  flush=True)
        print(f"[offset]   a moins de 500 ft : {100*np.mean(d_ok < 500):.1f} %", flush=True)
    if 'nn_well' in dg.columns:
        raw_self_hit = int((dg.get('raw_nn_well') == dg['well_id']).sum()) if 'raw_nn_well' in dg.columns else 0
        print(f"[offset] CONTROLE ANTI-FUITE : voisin brut == puits lui-meme -> {raw_self_hit} cas "
              f"(peut etre >0 sur l'echantillon public duplique)", flush=True)
        self_hit = int((dg['nn_well'] == dg['well_id']).sum())
        print(f"[offset] CONTROLE ANTI-FUITE : voisin retenu == puits lui-meme -> {self_hit} cas "
              f"(doit etre 0)", flush=True)
        assert self_hit == 0, "FUITE : le voisin retenu est le puits de test lui-meme"
        if 'n_exclus_antifuite' in dg.columns:
            print(f"[offset] puits d'entrainement exclus comme doublons : "
                  f"median {dg['n_exclus_antifuite'].median():.0f}", flush=True)
    print(f"[offset] poids applique : median {dg['weight'].median():.4f}  "
          f"max {dg['weight'].max():.4f}  nuls {int((dg['weight'] == 0).sum())}", flush=True)
    print("[offset] (un poids nul = aucun voisin exploitable, la production est conservee telle quelle)",
          flush=True)


if USE_OFFSET_NEIGHBOR:
    try:
        _apply_offset_lever()
        submission = _write_submission()
        print(f"[offset] submission.csv REECRIT avec le levier : {len(submission)} lignes",
              flush=True)
    except Exception as _e:
        import traceback
        traceback.print_exc()
        print(f"[offset] ECHEC DU LEVIER ({_e}) -- la soumission de reference est CONSERVEE",
              flush=True)

# ==================================================================================================
# LEVIER "DILATATION D'AMPLITUDE" (gamma, ajoute 2026-07-30)
# Nos predictions sous-estiment systematiquement l'excursion reelle a chaque bande de distance
# depuis l'ancre PS (ratio RMS predite/reelle ~0.69-0.86, sur-retrecissement mecanique leger de
# beta_expand=0.90). Correction : pred_final = dernier_connu + gamma*(pred - dernier_connu),
# gamma=1.05, applique EN DERNIER (apres le levier voisin -- valide superieur a avant : +0.0323
# contre +0.0264 gain moyen honnete). Ancre = derniere TVT REELLEMENT connue (TVT_input au point
# PS), PAS le premier point predit (distinct du beta expansion ci-dessus qui ancre sur p[0]).
# Validation honnete 5-fold, 6 graines, pipeline complet (H3+gamma) : positif sur 6/6, RMSE OOF
# 7.4233 -> ~7.39. Meme discipline que le levier voisin : filet de securite, jamais de crash.
# ==================================================================================================
USE_GAMMA_EXPANSION = True
GAMMA_EXPANSION = 1.05


def _apply_gamma_lever():
    n_ok = 0
    for wid in test_well_ids:
        p = final_preds[wid]
        if len(p) == 0:
            continue
        hz_g, _, ps_g = load_well(TEST_DIR, wid)
        tin_g = hz_g['TVT_input'].to_numpy()
        if ps_g <= 0 or not np.isfinite(tin_g[ps_g - 1]):
            continue   # ancre invalide : ce puits garde sa prediction telle quelle
        anchor = float(tin_g[ps_g - 1])
        final_preds[wid] = anchor + GAMMA_EXPANSION * (p - anchor)
        n_ok += 1
    print(f"[gamma] dilatation d'amplitude appliquee (gamma={GAMMA_EXPANSION}) sur {n_ok}/"
          f"{len(test_well_ids)} puits", flush=True)


if USE_GAMMA_EXPANSION:
    try:
        _apply_gamma_lever()
        submission = _write_submission()
        print(f"[gamma] submission.csv REECRIT avec le levier gamma : {len(submission)} lignes",
              flush=True)
    except Exception as _e:
        import traceback
        traceback.print_exc()
        print(f"[gamma] ECHEC DU LEVIER ({_e}) -- la soumission precedente (sans gamma) est CONSERVEE",
              flush=True)

print(f"\nsubmission.csv ecrit : {len(submission)} lignes, {len(test_well_ids)} puits", flush=True)
print(submission.head(10), flush=True)
print(f"\nTemps total : {time.time()-t0:.0f}s", flush=True)
print(f"\nPipeline : group roughness+NCC, {EXPECTED_N_GROUPS} groupes moyens/puits, "
      "VS, raw T=0.007, hybrid T=0.5, alpha=0.75, beta=0.90", flush=True)
print("Reference OOF : raw groupe=8.7524 ; hybride fixe rough1+ncc0.5=8.1579 ; alpha fixe inference=0.75", flush=True)
if USE_OFFSET_NEIGHBOR:
    print("Levier offset voisin ACTIF (config H3 + coupure 2500ft) : "
          "OOF honnete 8.1706 -> ~7.46 (gain +0.7107, 40 decoupages, aucun negatif)", flush=True)
else:
    print("Levier offset voisin DESACTIVE : sortie identique au record LB 6.915", flush=True)
if USE_GAMMA_EXPANSION:
    print(f"Levier gamma ACTIF (dilatation amplitude, gamma={GAMMA_EXPANSION}, apres le levier voisin) : "
          "OOF honnete ~7.42 -> ~7.39 (positif sur 6/6 graines)", flush=True)
else:
    print("Levier gamma DESACTIVE", flush=True)
