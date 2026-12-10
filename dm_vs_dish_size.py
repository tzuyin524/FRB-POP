#!/usr/bin/env python3
"""
DM percentiles (25%, median, 75%) of the detected FRB population vs dish diameter.

Ported from DM_comparison_mc_fluence_DM.ipynb (single-dish "d0" branch).
Only the dish diameter D changes (5, 6, ..., 300 m, step 1 m); every other
telescope parameter is fixed to the values below.

Tsky is frequency dependent: it is read from TSKY_CSV (columns: freq_MHz, Tsky)
and taken at the n_comp channel centres (exact lookup when the csv has those
frequencies, linear interpolation otherwise).

Fixes (same as in frb_sim.py / DM_comparison_mc_3tel.ipynb):
  bug 3 : the band is n_comp sub-bands of BW/n_comp at the channel centres,
          S/N summed / sqrt(n_comp)  (was n_comp+1 points incl. band edges,
          i.e. 17/16 of the real bandwidth).
  bug 1 : L_min(z) uses exactly the detection loop's on-axis S/N
          (same sub-bands, per-channel Tsys, spectral shape, w_obs), times
          LMIN_SAFETY = 0.9, so it never lies above the true threshold.
  also  : z-bins where L_min is beyond the luminosity function (phi(L) = 0
          for every L >= L_min) are skipped: they were dropped before too,
          after 10000 useless draws with NaN luminosities.

Output (in OUT_DIR): DM_percentiles_vs_dish_size.csv
        columns: dish_size, DM_25, DM_median, DM_75, N_FRB, alpha
        N_FRB : weighted number of detected FRBs (sum of the per-z weights)
        alpha : slope of the cumulative logN(>SNR)-logSNR relation, N(>SNR) ~ SNR^alpha,
                measured on SNR >= SNR_SLOPE_MIN (completeness region only; the
                detection threshold itself stays at SNR_threshold). Weighted
                maximum-likelihood power-law slope (Euclidean expectation: -1.5).
        plus one logN-logSNR plot per dish size: logN_logSNR_D###m.png
Run:    python dm_vs_dish_size.py            (uses all CPU cores)
"""
import os
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from multiprocessing import Pool
from scipy.integrate import cumulative_trapezoid as cumtrapz
from scipy.interpolate import interp1d
from astropy.cosmology import FlatLambdaCDM

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
DIAMETERS = np.arange(5, 300, 1)          # 5, 6, ..., 300 m
OUT_DIR = "/home/thsu/FRB_population/DM_dish_size"
# OUT_DIR = "/home/thsu/FRB_population/DM_dish_size/lowL_test_25m"
OUT_CSV = os.path.join(OUT_DIR, "DM_percentiles_vs_dish_size_L*1e11_alpha1.2.csv")
SNR_SLOPE_MIN = 10.0                      # logN-logSNR slope measured for SNR >= this
MAKE_PLOTS = True
TSKY_CSV = "/home/thsu/FRB_population/Beams_Tskys/DM_median_Tsky_centres.csv"   # columns: freq_MHz,Tsky (16 channel centres)

PARAMS = dict(eta=0.7, Trec=22, BW=320e6, nu_cen=1.3e9,
              n_comp=16, n_chan=2048, tsamp=1e-4)
alpha_intrinsic = 0.0                     # flat spectrum
WI_INTRINSIC = 1e-3                       # intrinsic width 1 ms (times (1+z))

USE_COSMOLOGY = USE_SFR = USE_SMEARING = USE_SPECTRAL_INDEX = USE_BEAM = True

k_B = 1.38e-23
c = 3.0e8
Np = 2
SNR_threshold = 8
TARGET_DETECTIONS = 10
BATCH_SIZE = 4096
MAX_ITER = 10000
SEED = 42
LMIN_SAFETY = 0.9                         # L_min set 10% below the exact on-axis threshold

# luminosity function (Schechter)
L_STAR, ALPHA_SCH = 1e11, -1.2
L_MIN_SCH, L_MAX_SCH = 1e6, 1e16

# redshift grid
dz, z_min, z_max = 0.001, 0.01, 5.0
z_array = np.arange(z_min, z_max, dz)

fscale = 100 * 1e-7
cosmo = FlatLambdaCDM(H0=70, Om0=0.3)

# ----------------------------------------------------------------------------
# Quantities independent of dish size (computed once)
# ----------------------------------------------------------------------------
def schechter(L, L_star, alpha):
    x = L / L_star
    return x ** alpha * np.exp(-x)

_Lg = np.logspace(np.log10(L_MIN_SCH), np.log10(L_MAX_SCH), 5000)
_cdf = cumtrapz(schechter(_Lg, L_STAR, ALPHA_SCH), _Lg, initial=0)
_cdf /= _cdf[-1]
_cdf_interp = interp1d(_Lg, _cdf, bounds_error=False, fill_value=(0.0, 1.0))

def truncated_sampler(L_min):
    Lg = np.logspace(np.log10(L_min), np.log10(L_MAX_SCH), 2000)
    cdf = cumtrapz(schechter(Lg, L_STAR, ALPHA_SCH), Lg, initial=0)
    cdf /= cdf[-1]
    return interp1d(cdf, Lg, bounds_error=False, fill_value=(L_min, L_MAX_SCH))

def _cosmo_tables():
    zmin_, zmax_ = z_array - 0.5 * dz, z_array + 0.5 * dz
    dl = cosmo.luminosity_distance(z_array).value * 1000.0               # kpc
    dt = (cosmo.age(zmin_).value - cosmo.age(zmax_).value) * 1e9          # yr
    vol = cosmo.comoving_volume(zmax_).value - cosmo.comoving_volume(zmin_).value  # Mpc^3 (all sky)
    psi = 0.015 * (1 + z_array) ** 2.7 / (1 + ((1 + z_array) / 2.9) ** 5.6)
    return dl, dt, vol, psi

DL, DT, VOL_ALLSKY, PSI = _cosmo_tables()

P = PARAMS
nu0 = P["nu_cen"]; BW = P["BW"]; n_comp = P["n_comp"]
Trec = P["Trec"]
BW_comp = BW / n_comp
nu_min = nu0 - BW / 2
nu_array = nu_min + (np.arange(n_comp) + 0.5) * BW_comp   # n_comp channel centres (bug-3 fix)
BW_chan = BW / P["n_chan"]
freq_powers_scatter = np.array([(nu_min * BW_comp * (i + 1)) ** (-4) for i in range(n_comp)])
nu_scaling = (nu_array / nu0) ** alpha_intrinsic

# frequency-dependent Tsky at the channel centres (exact when the csv has those
# frequencies; linear interpolation otherwise, values outside the range clamped)
_tsky_df = pd.read_csv(TSKY_CSV).sort_values("freq_MHz")
_tsky_f = _tsky_df["freq_MHz"].to_numpy(dtype=float)
_tsky_t = _tsky_df["Tsky"].to_numpy(dtype=float)
if np.any(~np.isfinite(_tsky_t)):
    raise ValueError(f"{TSKY_CSV}: Tsky column has empty / non-numeric values")
if len(_tsky_f) != len(nu_array) or not np.allclose(_tsky_f, nu_array / 1e6, rtol=1e-3):
    print(f"WARNING: {TSKY_CSV} frequencies differ from the channel centres; interpolating")
Tsky_nu = np.interp(nu_array / 1e6, _tsky_f, _tsky_t)
Tsys_nu = Trec + Tsky_nu                                   # (n_comp,)
# on-axis S/N per unit S0, without G0 and sqrt(BW_comp * w_obs * Np):
# exactly the detection loop's sum over sub-bands / sqrt(n_comp)   (bug-1 fix)
BAND_SUM = np.sum(nu_scaling / Tsys_nu) / np.sqrt(n_comp)

# per-z observed-width factor (independent of D)
DMs = 1000.0 * z_array
wi_z = WI_INTRINSIC * (1 + z_array)
w_DM = 8.3e-6 * DMs * (BW_chan / 1e6) / (nu0 / 1e9) ** 3
# w_scat = np.array([
#     np.sqrt(np.mean((1.9e-7 * d ** 1.5 * (1 + d ** 3 * 3.55e-5) * 3 * freq_powers_scatter * 1e-3) ** 2))
#     for d in DMs])
w_scat = 0
w_samp = P["tsamp"]          # same convention as the notebook
w_obs = np.sqrt(wi_z ** 2 + w_DM ** 2 + w_scat ** 2 + w_samp ** 2) if USE_SMEARING else wi_z
z_factor = (1 + z_array) ** (-1 - alpha_intrinsic)
S_SNR_CONST = np.sqrt(BW_comp * w_obs[:, None] * Np) / Tsys_nu[None, :]   # (n_z, n_freq)

# ----------------------------------------------------------------------------
def weighted_percentiles(x, w, qs):
    o = np.argsort(x)
    x, w = x[o], w[o]
    cw = np.cumsum(w) - 0.5 * w
    cw /= w.sum()
    return np.interp(qs, cw, x)

def fit_alpha(snr, w, s0=SNR_SLOPE_MIN):
    """Weighted MLE slope alpha of N(>S) ~ S^alpha for S >= s0 (alpha is negative)."""
    m = snr >= s0
    if m.sum() < 2:
        return np.nan
    denom = np.sum(w[m] * np.log(snr[m] / s0))
    return -w[m].sum() / denom if denom > 0 else np.nan

def plot_lognlogs(D, snr, w, alpha, path):
    o = np.argsort(snr)[::-1]                    # descending SNR
    s, n_gt = snr[o], np.cumsum(w[o])            # N(>=SNR)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.loglog(s, n_gt, ".", ms=2, color="k", label="simulated")
    ax.axvline(SNR_SLOPE_MIN, color="gray", ls=":")
    if np.isfinite(alpha):
        n0 = n_gt[np.searchsorted(-s, -SNR_SLOPE_MIN, side="right") - 1]
        x = np.logspace(np.log10(SNR_SLOPE_MIN), np.log10(s.max()), 50)
        ax.loglog(x, n0 * (x / SNR_SLOPE_MIN) ** alpha, "r-",
                  label=fr"$\alpha$ = {alpha:.2f} (SNR$\geq${SNR_SLOPE_MIN:g})")
    ax.set_xlabel("SNR")
    ax.set_ylabel("N(>SNR)  [weighted]")
    ax.set_title(f"D = {D} m")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def run_one(D):
    """Return (D, DM25, DM50, DM75, N_FRB, alpha) for dish diameter D [m]."""
    rng = np.random.RandomState(SEED)
    G0 = np.pi * D * D / 4 * P["eta"] / 2.0 / k_B * 1e-26
    coeff = (D ** 2 * 2.355 ** 2) / (2 * 1.22 ** 2 * c ** 2)
    theta_max = 2 * 1.22 * c / D / nu_min
    theta_hp = np.sqrt(np.log(2) / (coeff * nu0 ** 2))
    area_deg2 = np.pi * (2.0 * np.degrees(1.22 * (c / nu_min) / D)) ** 2
    sky_frac = area_deg2 / (4.0 * np.pi * (180.0 / np.pi) ** 2)

    # L_min(z) from the detection loop's own on-axis S/N (bug-1 fix):
    #   SNR = S0 * G0 * sqrt(BW_comp * w_obs * Np) * BAND_SUM,  S0 = L / (DL^2 z_factor) * (wi_z / w_obs)
    snr_per_S0 = G0 * np.sqrt(BW_comp * w_obs * Np) * BAND_SUM                 # (n_z,)
    S0_min = SNR_threshold / snr_per_S0
    L_min_all = np.clip(LMIN_SAFETY * S0_min * DL ** 2 * z_factor * (w_obs / wi_z),
                        L_MIN_SCH, L_MAX_SCH)

    cache, dm_out, w_out = {}, [], []
    snr_all, wsnr_all = [], []
    for i, z in enumerate(z_array):
        L_min = L_min_all[i]
        # beyond the luminosity function: phi(L) = 0 for all L >= L_min, nothing detectable
        if not np.any(schechter(np.array([L_min, L_MAX_SCH]), L_STAR, ALPHA_SCH) > 0) \
                or _cdf_interp(L_min) >= 1.0:
            continue
        if L_min not in cache:
            cache[L_min] = truncated_sampler(L_min)
        sampler = cache[L_min]

        n_gen, n_det = 0, 0
        snr_z = []
        while n_det < TARGET_DETECTIONS and n_gen < MAX_ITER:
            n = min(BATCH_SIZE, MAX_ITER - n_gen)
            theta_b = theta_max * np.sqrt(rng.random_sample(n))
            angle_ok = theta_b <= 4.0 * theta_hp
            lum = np.asarray(sampler(rng.uniform(0, 1, n)), dtype=float)
            S0 = lum / (DL[i] ** 2 * z_factor[i]) * (wi_z[i] / w_obs[i])
            S_nu = S0[:, None] * nu_scaling[None, :]
            th = np.where(angle_ok, theta_b, 0.0) if USE_BEAM else np.zeros(n)
            G_nu = G0 * np.exp(-coeff * th[:, None] ** 2 * nu_array[None, :] ** 2)
            snr = (S_nu * G_nu * S_SNR_CONST[i][None, :]).sum(axis=1) / np.sqrt(n_comp)
            hits = np.where(angle_ok & (snr > SNR_threshold))[0]
            need = TARGET_DETECTIONS - n_det
            snr_z.append(snr[hits[:need]])
            if len(hits) >= need:
                n_gen += int(hits[need - 1]) + 1
                n_det = TARGET_DETECTIONS
            else:
                n_gen += n
                n_det += len(hits)

        if n_det == TARGET_DETECTIONS:
            rate = n_det / n_gen
            N_ratio = 1.0 - _cdf_interp(L_min)
            n_frb = PSI[i] * VOL_ALLSKY[i] * sky_frac * DT[i] * fscale
            w_z = rate * N_ratio * n_frb
            dm_out.append(DMs[i])
            w_out.append(w_z)
            # each of the TARGET_DETECTIONS detected events carries an equal share of w_z
            snr_all.append(np.concatenate(snr_z))
            wsnr_all.append(np.full(TARGET_DETECTIONS, w_z / TARGET_DETECTIONS))

    if not w_out or sum(w_out) <= 0:
        return D, np.nan, np.nan, np.nan, 0.0, np.nan
    q = weighted_percentiles(np.array(dm_out), np.array(w_out), [0.25, 0.5, 0.75])
    n_frb_total = float(np.sum(w_out))

    snr_all = np.concatenate(snr_all)
    wsnr_all = np.concatenate(wsnr_all)
    alpha = fit_alpha(snr_all, wsnr_all)
    if MAKE_PLOTS:
        plot_lognlogs(D, snr_all, wsnr_all, alpha,
                      os.path.join(OUT_DIR, f"logN_logSNR_D{D:03d}m.png"))
    return D, q[0], q[1], q[2], n_frb_total, alpha

if __name__ == "__main__":
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    nproc = os.cpu_count() or 1
    print(f"Running {len(DIAMETERS)} dish sizes on {nproc} processes ...")
    rows = []
    with Pool(nproc) as pool:
        for r in pool.imap(run_one, DIAMETERS):
            rows.append(r)
            if len(rows) % 10 == 0:
                print(f"  {len(rows)}/{len(DIAMETERS)} done  ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows, columns=["dish_size", "DM_25", "DM_median", "DM_75", "N_FRB", "alpha"])
    df["dish_size"] = df["dish_size"].astype(int)
    df.to_csv(OUT_CSV, index=False)
    print(f"Saved {OUT_CSV} in {time.time()-t0:.0f}s")