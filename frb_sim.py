#!/usr/bin/env python
"""
frb_sim.py -- Monte Carlo population of detected FRBs for 3 mock telescopes.

Physics is the main cell of DM_comparison_mc_3tel.ipynb, with:
  * bug-3 fix : 16 sub-bands at channel centres, S/N summed / sqrt(n_comp)
  * bug-1 fix : L_min(z) from the SAME S/N expression as the detection loop
  * inferred spectral index per detected FRB (from DM_comparison_mc_alpha.ipynb)

Examples
--------
  python frb_sim.py --out base                         # cosmo on, SFR on, alpha 0, L* 1e13
  python frb_sim.py --cosmo off --out cosmo_off
  python frb_sim.py --sfr off --out sfr_off
  python frb_sim.py --alpha -1.5 --out alpha_m1p5
  python frb_sim.py --lstar 3e13 --tel 25d0 --out test25 --dz 0.01

Output (in --outdir, default /home/thsu/FRB_population/DM_distribution_3tel)
------
  <out>.csv   one row per detected (simulated) FRB, all telescopes; column `weight`
              is that FRB's share of the expected number of detections (sum of
              `weight` for one telescope = n_frb). Columns `weight_sfr_on` and
              `weight_sfr_off` hold both SFR weightings, so ONE run already gives
              the SFR on/off comparison.
  <out>.json  the arguments used and a per-telescope summary.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from astropy.cosmology import FlatLambdaCDM
from scipy.interpolate import interp1d

try:                                   # SciPy >= 1.6
    from scipy.integrate import cumulative_trapezoid as cumtrapz
except ImportError:                    # older SciPy
    from scipy.integrate import cumtrapz

# ============================================================================
# COMMAND-LINE ARGUMENTS  (python frb_sim.py -h lists them with defaults)
# ============================================================================
DEFAULT_OUTDIR = "/home/thsu/FRB_population/DM_distribution_3tel"
DEFAULT_TSKY = "/home/thsu/FRB_population/Beams_Tskys/DM_median_Tsky_centres.csv"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Monte Carlo DM distribution of detected FRBs.",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # --- output ---
    ap.add_argument("--out", required=True,
                    help="output name; writes <outdir>/<out>.csv and <outdir>/<out>.json "
                         "(a path in --out, e.g. runs/base, is taken relative to --outdir; "
                         "an absolute path ignores --outdir)")
    ap.add_argument("--outdir", default=DEFAULT_OUTDIR, help="output folder (created if missing)")
    # --- what to simulate ---
    ap.add_argument("--tel", nargs="+", default=["d0", "5d0", "25d0"],
                    choices=["d0", "5d0", "25d0"], help="telescopes to simulate")
    ap.add_argument("--sfr", choices=["on", "off"], default="on",
                    help="which SFR weighting goes in column `weight` (both are always saved)")
    ap.add_argument("--cosmo", choices=["on", "off"], default="on",
                    help="on: FlatLambdaCDM(70, 0.3); off: Euclidean distances/volumes")
    ap.add_argument("--alpha", type=float, default=0.0, help="intrinsic spectral index")
    ap.add_argument("--lstar", type=float, default=1e13, help="Schechter L* (Jy kpc^2)")
    ap.add_argument("--lalpha", type=float, default=-1.2,
                    help="Schechter faint-end slope (phi ~ L^lalpha exp(-L/L*))")
    ap.add_argument("--lmin", type=float, default=1e6, help="lowest L of the luminosity function (L_MIN_SCH)")
    ap.add_argument("--lmax", type=float, default=1e16, help="highest L of the luminosity function (L_MAX_SCH)")
    ap.add_argument("--lf", choices=["schechter", "std"], default="schechter",
                    help="luminosity function")
    ap.add_argument("--lstd", type=float, default=1e12, help="standard-candle L (only with --lf std)")
    # --- detection and rate ---
    ap.add_argument("--snr", type=float, default=8.0, help="S/N detection threshold (SNR_threshold)")
    ap.add_argument("--fscale", type=float, default=1e-5, help="FRB rate scaling factor (fscale)")
    ap.add_argument("--max-iter", type=int, default=10000,
                    help="max draws per z-bin to find the target detections (MAX_ITERATIONS)")
    ap.add_argument("--tsky", default=DEFAULT_TSKY,
                    help="csv with columns freq_MHz, Tsky")
    ap.add_argument("--zmin", type=float, default=0.01)
    ap.add_argument("--zmax", type=float, default=5.0)
    ap.add_argument("--dz", type=float, default=0.001)
    ap.add_argument("--seed", type=int, default=42, help="seed (same for each telescope)")
    ap.add_argument("--alpha-noise", action="store_true",
                    help="add N(0,1) noise to each channel S/N before fitting alpha_inf")
    ap.add_argument("--noise-seed", type=int, default=123)
    ap.add_argument("--no-spectral-index", action="store_true",
                    help="drop the (1+z)^(1+alpha) flux factor and spectral shape")
    ap.add_argument("--no-smearing", action="store_true")
    ap.add_argument("--no-beam", action="store_true")
    ap.add_argument("--nproc", type=int, default=3, help="parallel processes (one per telescope)")
    return ap.parse_args(argv)



# ============================================================================
# FIXED SETTINGS (edit here if you need to change them)
# ============================================================================
TELESCOPE_PARAMS = {
    "d0":   {"D": 12,  "eta": 0.7, "Trec": 22, "BW": 320e6, "nu_cen": 1.3e9,
             "n_comp": 16, "n_chan": 2048, "tsamp": 1e-4},
    "5d0":  {"D": 60,  "eta": 0.7, "Trec": 22, "BW": 320e6, "nu_cen": 1.3e9,
             "n_comp": 16, "n_chan": 2048, "tsamp": 1e-4},
    "25d0": {"D": 300, "eta": 0.7, "Trec": 22, "BW": 320e6, "nu_cen": 1.3e9,
             "n_comp": 16, "n_chan": 2048, "tsamp": 1e-4},
}
k_B = 1.38e-23
c = 3.0e8
Np = 2

TARGET_DETECTIONS = 10
BATCH_SIZE = 4096
LMIN_SAFETY = 0.9          # L_min set 10% below the exact threshold

cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
DH_Mpc = 299792.458 / cosmo.H0.value


# ============================================================================
# HELPERS
# ============================================================================
def schechter_function(L, L_star, alpha, phi_star=1.0):
    x = L / L_star
    return phi_star * x ** alpha * np.exp(-x)


def create_truncated_schechter_sampler(L_min, L_max, L_star, alpha):
    L_grid = np.logspace(np.log10(L_min), np.log10(L_max), 2000)
    phi_grid = schechter_function(L_grid, L_star, alpha)
    cdf = cumtrapz(phi_grid, L_grid, initial=0)
    cdf = cdf / cdf[-1]
    return interp1d(cdf, L_grid, kind="linear", bounds_error=False,
                    fill_value=(L_min, L_max))


def infer_spectral_index(nu, snr_spectrum, nu0, add_noise=False, rng=None):
    """Weighted log-log fit of per-channel S/N vs frequency (unit S/N error).
    Returns (alpha, sigma_alpha), each shape (m,); NaN where the fit fails."""
    snr = np.atleast_2d(np.asarray(snr_spectrum, dtype=float)).copy()
    if add_noise:
        snr = snr + rng.normal(size=snr.shape)
    ok = snr > 0
    snr_safe = np.where(ok, snr, 1.0)
    x = np.log10(nu / nu0)[None, :] * np.ones_like(snr)
    y = np.log10(snr_safe)
    w = np.where(ok, (snr_safe * np.log(10.0)) ** 2, 0.0)
    S, Sx, Sy = w.sum(1), (w * x).sum(1), (w * y).sum(1)
    Sxx, Sxy = (w * x * x).sum(1), (w * x * y).sum(1)
    den = S * Sxx - Sx ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = (S * Sxy - Sx * Sy) / den
        sigma = np.sqrt(S / den)
    bad = (ok.sum(1) < 3) | ~np.isfinite(slope)
    slope[bad] = np.nan
    sigma[bad] = np.nan
    return slope, sigma


def load_tsky(path):
    df = pd.read_csv(path).sort_values("freq_MHz")
    f = df["freq_MHz"].to_numpy(dtype=float) * 1e6
    t = df["Tsky"].to_numpy(dtype=float)
    if np.any(~np.isfinite(t)):
        raise ValueError(f"{path}: Tsky column has empty / non-numeric values")
    return f, t


# ============================================================================
# ONE TELESCOPE
# ============================================================================
def simulate_telescope(tel_key, a):
    """a: dict of run settings (from argparse). Returns a DataFrame of detected FRBs."""
    use_cosmo = a["cosmo"] == "on"
    use_si = not a["no_spectral_index"]
    use_smear = not a["no_smearing"]
    use_beam = not a["no_beam"]
    lf = a["lf"]
    alpha_int = a["alpha"]
    L_STAR = a["lstar"]
    ALPHA_SCH = a["lalpha"]
    L_MIN_SCH = a["lmin"]
    L_MAX_SCH = a["lmax"]
    fscale = a["fscale"]
    SNR_threshold = a["snr"]
    MAX_ITERATIONS = a["max_iter"]
    L_std = a["lstd"]

    z_array = np.arange(a["zmin"], a["zmax"], a["dz"])
    dz = a["dz"]

    tsky_f, tsky_t = load_tsky(a["tsky"])

    # Schechter CDF for N_ratio (built once)
    _Lg = np.logspace(np.log10(L_MIN_SCH), np.log10(L_MAX_SCH), 5000)
    _cdf = cumtrapz(schechter_function(_Lg, L_STAR, ALPHA_SCH), _Lg, initial=0)
    _cdf /= _cdf[-1]
    _cdf_interp = interp1d(_Lg, _cdf, kind="linear", bounds_error=False, fill_value=(0.0, 1.0))

    def n_ratio_for(L_min_z):
        if lf == "std":
            return 1.0 if L_std >= L_min_z else 0.0
        return float(1.0 - _cdf_interp(L_min_z))

    p = TELESCOPE_PARAMS[tel_key]
    D = p["D"]
    rng = np.random.RandomState(a["seed"])          # same stream as np.random.seed(seed)
    rng_noise = np.random.default_rng(a["noise_seed"])

    nu0 = nu_cen = p["nu_cen"]
    Trec = p["Trec"]
    BW = p["BW"]
    n_comp = p["n_comp"]
    BW_comp = BW / n_comp
    nu_min = nu0 - BW / 2
    BW_chan = BW / p["n_chan"]
    nu_array = nu_min + (np.arange(n_comp) + 0.5) * BW_comp          # channel centres
    if len(tsky_f) != len(nu_array) or not np.allclose(tsky_f, nu_array, rtol=1e-3):
        print(f"  [{tel_key}] WARNING: Tsky csv frequencies differ from channel centres; interpolating",
              flush=True)
    Tsky_arr = np.interp(nu_array, tsky_f, tsky_t)

    theta_max = 2 * 1.22 * c / D / nu_min
    fwhm_deg = 1.22 * (c / nu_min) / D * (180 / np.pi)
    area_tel = np.pi * (2.0 * fwhm_deg) ** 2
    G0 = np.pi * D * D / 4 * p["eta"] / 2.0 / k_B * 1e-26

    def w_obs_of(z):
        DM_ = 1000 * z
        wi = 0.001 * (1 + z)
        if use_smear:
            w_DM_ = 8.3e-6 * DM_ * (BW_chan / 1e6) / ((nu_cen / 1e9) ** 3)
            w_scatter_ = 0.0
            w_samp_ = p["tsamp"]
        else:
            w_DM_ = w_scatter_ = w_samp_ = 0.0
        return np.sqrt(wi ** 2 + w_DM_ ** 2 + w_scatter_ ** 2 + w_samp_ ** 2), wi

    def dl_kpc(z):
        return (cosmo.luminosity_distance(z).value * 1000.0) if use_cosmo else (DH_Mpc * z * 1000.0)

    def zfac(z):
        return (1 + z) ** (-1 - alpha_int) if use_si else 1.0

    nu_scaling = (nu_array / nu0) ** alpha_int if use_si else np.ones_like(nu_array)
    band_sum = np.sum(nu_scaling / (Trec + Tsky_arr)) / np.sqrt(n_comp)

    # --- L_min(z): same S/N expression as the detection loop, on-axis ---
    L_min_by_z = {}
    for z in z_array:
        w_obs_z, wi_z_ = w_obs_of(z)
        snr_per_S0 = G0 * np.sqrt(BW_comp * w_obs_z * Np) * band_sum
        L_min = (SNR_threshold / snr_per_S0) * (dl_kpc(z) ** 2 * zfac(z)) * (w_obs_z / wi_z_)
        L_min_by_z[z] = np.clip(LMIN_SAFETY * L_min, L_MIN_SCH, L_MAX_SCH)

    C_beam = (D ** 2 * 2.355 ** 2) / (2 * 1.22 ** 2 * c ** 2)
    theta_hp = np.sqrt(np.log(2) / (C_beam * nu0 ** 2))

    rows = []
    n_bins_kept = n_bins_dropped = n_bins_beyond_lf = 0
    dropped_upper = 0.0
    t0 = time.time()
    for z_idx, z in enumerate(z_array):
        zlo, zhi = z - 0.5 * dz, z + 0.5 * dz
        L_min_z = L_min_by_z[z]
        if lf == "std":
            if L_min_z > L_std:
                break
            sampler = None
        else:
            # Beyond the luminosity function (L_min so far above L* that phi(L)
            # underflows to 0): no FRB here can be detected, the bin adds nothing.
            phi_top = schechter_function(np.array([L_min_z, L_MAX_SCH]), L_STAR, ALPHA_SCH)
            if not np.any(phi_top > 0) or n_ratio_for(L_min_z) <= 0:
                n_bins_beyond_lf += 1
                continue
            sampler = create_truncated_schechter_sampler(L_min_z, L_MAX_SCH, L_STAR, ALPHA_SCH)

        DM = 1000 * z
        w_obs, wi_z = w_obs_of(z)
        S_SNR_CONST = np.sqrt(BW_comp * w_obs * Np) / (Trec + Tsky_arr)
        dl = dl_kpc(z)
        z_factor = zfac(z)

        n_generated = 0
        detected = []
        while len(detected) < TARGET_DETECTIONS and n_generated < MAX_ITERATIONS:
            n = min(BATCH_SIZE, MAX_ITERATIONS - n_generated)
            theta_b = theta_max * np.sqrt(rng.random_sample(n))
            angle_ok = theta_b <= 4.0 * theta_hp
            u_b = rng.uniform(0, 1, n)
            lum_b = np.full(n, L_std, dtype=float) if lf == "std" else np.asarray(sampler(u_b), dtype=float)
            S0_b = (lum_b / (dl ** 2 * z_factor)) * (wi_z / w_obs)
            S_nu_b = S0_b[:, None] * nu_scaling[None, :]
            theta_g = np.where(angle_ok, theta_b, 0.0) if use_beam else np.zeros(n)
            G_nu_b = G0 * np.exp(-(C_beam * theta_g[:, None] ** 2) * nu_array[None, :] ** 2)
            gain_ratio_b = np.exp(-C_beam * theta_b ** 2 * nu0 ** 2) if use_beam else np.ones(n)
            snr_spec_b = S_nu_b * G_nu_b * S_SNR_CONST
            snr_b = snr_spec_b.sum(axis=1) / np.sqrt(n_comp)

            hits = np.where(angle_ok & (snr_b > SNR_threshold))[0]
            need = TARGET_DETECTIONS - len(detected)
            if len(hits) >= need:
                hits_used = hits[:need]
                n_generated += int(hits_used[-1]) + 1
            else:
                hits_used = hits
                n_generated += n

            if len(hits_used):
                a_inf, a_err = infer_spectral_index(nu_array, snr_spec_b[hits_used], nu0,
                                                    a["alpha_noise"], rng_noise)
            for j, i in enumerate(hits_used):
                fl = (lum_b[i] / (dl ** 2 * z_factor)) * (wi_z * 1000.0)
                detected.append((lum_b[i], fl, gain_ratio_b[i], snr_b[i], a_inf[j], a_err[j]))

        N_ratio = n_ratio_for(L_min_z)
        if use_cosmo:
            dt = (cosmo.age(zlo).value - cosmo.age(zhi).value) * 1e9
            dvol = (cosmo.comoving_volume(zhi).value - cosmo.comoving_volume(zlo).value) \
                * (area_tel / (4.0 * np.pi * ((180.0 / np.pi) ** 2)))
        else:
            r_Mpc = DH_Mpc * z
            dr_Mpc = DH_Mpc * dz
            dvol = (r_Mpc ** 2) * dr_Mpc * area_tel * (np.pi / 180.0) ** 2
            dt = dr_Mpc * 3.0857e22 / c / (3600.0 * 24.0 * 365.0)

        psi_on = 0.015 * ((1 + z) ** 2.7) / (1 + ((1 + z) / 2.9) ** 5.6)
        psi_off = 0.015
        psi_use = psi_on if a["sfr"] == "on" else psi_off

        if len(detected) != TARGET_DETECTIONS:
            # Fewer than TARGET detections in MAX_ITERATIONS draws: the bin is left out.
            # Its true count is below this bound (detection rate < TARGET/MAX_ITERATIONS).
            n_bins_dropped += 1
            dropped_upper += psi_use * (TARGET_DETECTIONS / MAX_ITERATIONS) * N_ratio * dvol * dt * fscale
            continue
        n_bins_kept += 1

        detection_rate = TARGET_DETECTIONS / n_generated
        base = detection_rate * N_ratio * dvol * dt * fscale
        w_on = psi_on * base / TARGET_DETECTIONS
        w_off = psi_off * base / TARGET_DETECTIONS
        w_use = w_on if a["sfr"] == "on" else w_off

        for lum, fl, gr, snr_d, ai, ae in detected:
            rows.append((tel_key, D, z, DM, lum, lum * gr, gr, fl, fl * gr, snr_d, ai, ae,
                         w_use, w_on, w_off, detection_rate, N_ratio, dvol, dt, L_min_z))

        if z_idx % max(1, len(z_array) // 10) == 0:
            print(f"  [{tel_key}] z={z:.3f}  n_bin={w_use * TARGET_DETECTIONS:.3g}  "
                  f"({time.time() - t0:.0f} s)", flush=True)

    cols = ["tel", "D_m", "z", "DM", "L_true", "L_inferred", "gain_ratio", "fluence_Jyms",
            "fluence_obs_Jyms", "snr", "alpha_inf", "alpha_err", "weight", "weight_sfr_on",
            "weight_sfr_off", "detection_rate", "N_ratio", "dvol_Mpc3", "dt_yr", "L_min"]
    df = pd.DataFrame(rows, columns=cols)
    print(f"  [{tel_key}] done: {n_bins_kept} z-bins kept, {n_bins_dropped} dropped "
          f"(<{TARGET_DETECTIONS} detections in {MAX_ITERATIONS} draws), "
          f"{n_bins_beyond_lf} beyond the LF; "
          f"n_frb = {df['weight'].sum():.2f}, dropped bins < {dropped_upper:.3g}  "
          f"({time.time() - t0:.0f} s)", flush=True)
    return df, {"bins_kept": n_bins_kept, "bins_dropped": n_bins_dropped,
                "bins_beyond_lf": n_bins_beyond_lf,
                "dropped_bins_n_frb_upper_bound": float(dropped_upper),
                "n_frb": float(df["weight"].sum()),
                "n_frb_sfr_on": float(df["weight_sfr_on"].sum()),
                "n_frb_sfr_off": float(df["weight_sfr_off"].sum())}


def _job(args):
    return simulate_telescope(*args)


def main(argv=None):
    args = parse_args(argv)
    a = vars(args)
    os.makedirs(args.outdir, exist_ok=True)
    out_base = os.path.join(args.outdir, args.out)
    os.makedirs(os.path.dirname(out_base) or ".", exist_ok=True)
    print(f"frb_sim: {a}", flush=True)
    load_tsky(a["tsky"])                       # fail early if the csv is unusable

    jobs = [(t, a) for t in a["tel"]]
    if a["nproc"] > 1 and len(jobs) > 1:
        with Pool(min(a["nproc"], len(jobs))) as pool:
            out = pool.map(_job, jobs)
    else:
        out = [_job(j) for j in jobs]

    df = pd.concat([o[0] for o in out], ignore_index=True)
    df.to_csv(f"{out_base}.csv", index=False, float_format="%.10g")
    meta = {"args": a, "summary": {t: o[1] for t, o in zip(a["tel"], out)},
            "fixed": {"TARGET_DETECTIONS": TARGET_DETECTIONS, "BATCH_SIZE": BATCH_SIZE, "LMIN_SAFETY": LMIN_SAFETY,
                      "telescopes": TELESCOPE_PARAMS, "cosmology": "FlatLambdaCDM(H0=70, Om0=0.3)"}}
    with open(f"{out_base}.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"wrote {out_base}.csv ({len(df)} rows) and {out_base}.json", flush=True)


if __name__ == "__main__":
    main()
