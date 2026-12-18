#!/usr/bin/env python
"""
frbpoppy_3tel_detfrac.py -- DM distribution of detected FRBs for the 3 mock telescopes
(d0 = 12 m, 5d0 = 60 m, 25d0 = 300 m) with frbpoppy (Gardenier+2019, TRASAL/frbpoppy),
set up to match frb_sim.py as closely as frbpoppy allows.

Run it in the Python env where frbpoppy is installed (frbpoppy pins numpy<1.21,
astropy<5, scipy<1.10, so use Python 3.8 in a conda env of its own).

  python frbpoppy_3tel_detfrac.py --out fp_base
  python frbpoppy_3tel_detfrac.py --sfr off --out fp_sfr_off
  python frbpoppy_3tel_detfrac.py --alpha -1.5 --out fp_alpha_m1p5
  python frbpoppy_3tel_detfrac.py --tel d0 --ndet 2000 --out fp_test      # quick check

Output: <outdir>/<out>.csv, one row per detected FRB, with columns that match
frb_sim.py where they mean the same thing (tel, D_m, z, DM, L_true [Jy kpc^2],
snr, gain_ratio, fluence_obs_Jyms, weight), plus L_bol_erg_s.
`weight` = that FRB's share of the expected detections per year of
on-sky time, in frbpoppy's own rate model (psi(z) dV, with the 1/(1+z) time
dilation that frbpoppy applies). It is NOT the same normalisation as frb_sim's
`weight` (see the dt note in the plan): compare PDFs first.

Mapping frb_sim -> frbpoppy (checked against the frbpoppy source):
  * cosmology    : set_dist(H_0=70, W_m=0.3, W_v=0.7)
  * SFR on / off : set_dist(model='sfr') / set_dist(model='vol_co')   (Madau & Dickinson 2014)
  * DM           : DM_IGM = 1000 z exactly (ioka slope=1000, std=0), no MW, no host
  * width        : 1 ms intrinsic (constant), w_arr = (1+z) ms; frbpoppy adds
                   DM smearing over bw_chan and t_samp in quadrature, like frb_sim
  * scattering   : off (SurveyPopulation(scat=False)), as w_scatter = 0 in frb_sim
  * spectrum     : constant spectral index alpha; frbpoppy's k-correction
                   (1+z)^(alpha-1)/D_co^2 = (1+z)^(1+alpha)/D_L^2, same as frb_sim
  * luminosity   : frbpoppy has no Schechter LF, so lum_func is replaced by an
                   inverse-CDF Schechter sampler in L [Jy kpc^2], converted to
                   frbpoppy's L_bol [erg/s] over the emission band (see L_BOL_PER_JYKPC2)
  * S/N          : radiometer eq. with gain G = eta*pi*D^2/4/(2k), beta = 1,
                   n_pol = 2, BW from --fmin/--fmax, S/N >= 8
  * T_sys        : survey named 'perfect_*' -> frbpoppy sets T_sky = 0 and
                   T_sys = T_rec; T_rec is set to the effective 22 K + Tsky(nu)
                   of the Tsky csv, weighted the way frb_sim's channel sum weights it
  * beam         : frbpoppy Gaussian, FWHM = 1.22 c/(D nu_cen); frbpoppy uses one
                   beam at nu_cen (frb_sim scales it per sub-band: small at 320 MHz BW,
                   NOT small for 856-1712 MHz, where the FWHM changes by a factor 2)
  * band         : --fmin/--fmax (MHz), --nchan; default 1140-1460 MHz, 2048 channels.
                   L [Jy kpc^2] is defined at nu_cen = (fmin+fmax)/2, as in frb_sim.

Also writes <out>_gen.csv: per telescope and DM bin (--dm-bin wide), the number of
GENERATED FRBs (n_gen) and sum of 1/(1+z) over them (n_gen_dil). frbpoppy throws away
detected FRBs with probability z/(1+z) ('late', time dilation), so the S/N-only detection
fraction is n_det / n_gen_dil. Generated FRBs are spread uniformly out to max_offset_deg
(n_sidelobes=2 -> ~3.24 FWHM) and only over the part lf_fraction of the LF; both columns
are in the file so the plotting script can convert to a common definition.
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

if not hasattr(np, "warnings"):          # frbpoppy calls np.warnings (gone in numpy >= 1.24)
    np.warnings = warnings

from frbpoppy import CosmicPopulation, Survey, SurveyPopulation
try:                                   # SciPy >= 1.6
    from scipy.integrate import cumulative_trapezoid as cumtrapz
except ImportError:
    from scipy.integrate import cumtrapz
from scipy.interpolate import interp1d

DEFAULT_OUTDIR = "/home/thsu/FRB_population/DM_distribution_3tel"
DEFAULT_TSKY = "/home/thsu/FRB_population/Beams_Tskys/DM_median_Tsky_centres.csv"

TEL = {"d0": 12.0, "5d0": 60.0, "25d0": 300.0}
ETA, TREC, N_COMP, TSAMP_MS, NPOL = 0.7, 22.0, 16, 0.1, 2


def band_of(a):
    """(BW [Hz], nu_cen [Hz], n_chan) from --fmin/--fmax/--nchan."""
    return (a.fmax - a.fmin) * 1e6, 0.5 * (a.fmin + a.fmax) * 1e6, a.nchan
k_B, c = 1.38e-23, 3.0e8
JY_KPC2 = 1e-23 * (3.0857e21) ** 2          # erg s^-1 Hz^-1 per (Jy kpc^2)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--outdir", default=DEFAULT_OUTDIR)
    ap.add_argument("--tel", nargs="+", default=list(TEL), choices=list(TEL))
    ap.add_argument("--sfr", choices=["on", "off"], default="on")
    ap.add_argument("--alpha", type=float, default=0.0, help="spectral index")
    ap.add_argument("--lstar", type=float, default=1e13, help="Schechter L* (Jy kpc^2)")
    ap.add_argument("--lalpha", type=float, default=-1.2, help="Schechter faint-end slope of dN/dL")
    ap.add_argument("--lmin", type=float, default=1e6, help="Jy kpc^2")
    ap.add_argument("--lmax", type=float, default=1e16, help="Jy kpc^2")
    ap.add_argument("--lfloor-frac", type=float, default=0.5,
                    help="draw L only above this x (lowest L detectable on-axis at zmin); "
                         "fainter FRBs can never be detected, so this changes speed, not the result")
    ap.add_argument("--emin", type=float, default=100e6, help="emission band low (Hz), set_emission_range")
    ap.add_argument("--emax", type=float, default=10e9, help="emission band high (Hz)")
    ap.add_argument("--snr", type=float, default=8.0)
    ap.add_argument("--fscale", type=float, default=1e-5)
    ap.add_argument("--zmin", type=float, default=0.01)
    ap.add_argument("--zmax", type=float, default=5.0)
    ap.add_argument("--zmax-tel", nargs="*", default=[], metavar="TEL=Z",
                    help="per-telescope z_max for the generated population, e.g. d0=1.5: a small "
                         "dish detects nothing at high z, so this only saves time; DM bins above "
                         "1000*Z then have no frbpoppy points")
    ap.add_argument("--tsky", default=DEFAULT_TSKY)
    ap.add_argument("--tsky-fcol", default="freq_MHz", help="frequency column (MHz) in --tsky")
    ap.add_argument("--tsky-tcol", default="Tsky", help="sky temperature column (K) in --tsky")
    ap.add_argument("--fmin", type=float, default=1140.0, help="bottom of the band (MHz)")
    ap.add_argument("--fmax", type=float, default=1460.0, help="top of the band (MHz)")
    ap.add_argument("--nchan", type=int, default=2048, help="channels (DM-smearing width)")
    ap.add_argument("--dm-bin", type=float, default=10.0,
                    help="DM bin width of the generated-FRB histogram in <out>_gen.csv")
    ap.add_argument("--ndet", type=int, default=20000, help="stop once this many FRBs are detected")
    ap.add_argument("--chunk", type=int, default=2_000_000, help="cosmic sources per chunk")
    ap.add_argument("--max-chunks", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def l_bol_per_jykpc2(alpha, f_lo, f_hi, nu0):
    """L_bol [erg/s] per L [Jy kpc^2] = S D^2 with S_nu = S0 (nu/nu0)^alpha, integrated
    over frbpoppy's emission band [f_lo, f_hi]. This is the inverse of
    Survey.calc_s_peak, so frbpoppy gives the same band-mean S as frb_sim."""
    if abs(alpha + 1) < 1e-10:
        band = nu0 * np.log(f_hi / f_lo)
    else:
        band = nu0 ** (-alpha) * (f_hi ** (alpha + 1) - f_lo ** (alpha + 1)) / (alpha + 1)
    return 4 * np.pi * JY_KPC2 * band


def t_sys_eff(a, alpha):
    """Single T_sys that gives frb_sim's S/N: frb_sim sums S_i/(Trec+Tsky_i) over the 16
    sub-bands; frbpoppy uses band-mean S / T_sys. Equal when T_sys = sum(S_i)/sum(S_i/T_i)."""
    BW, NU_CEN, _ = band_of(a)
    df = pd.read_csv(a.tsky)
    for col in (a.tsky_fcol, a.tsky_tcol):
        if col not in df.columns:
            raise ValueError(f"{a.tsky}: no column '{col}'; columns are {list(df.columns)}")
    df = df.sort_values(a.tsky_fcol)
    f = df[a.tsky_fcol].to_numpy(dtype=float) * 1e6
    nu = NU_CEN - BW / 2 + (np.arange(N_COMP) + 0.5) * BW / N_COMP
    if nu[0] < f[0] * (1 - 1e-3) or nu[-1] > f[-1] * (1 + 1e-3):
        raise ValueError(f"{a.tsky}: Tsky covers {f[0] / 1e6:.2f}-{f[-1] / 1e6:.2f} MHz but the "
                         f"sub-band centres run {nu[0] / 1e6:.2f}-{nu[-1] / 1e6:.2f} MHz")
    T = TREC + np.interp(nu, f, df[a.tsky_tcol].to_numpy(dtype=float))
    s = (nu / NU_CEN) ** alpha
    return float(s.sum() / (s / T).sum())


def schechter_sampler(lo, hi, lstar, lalpha):
    Lg = np.logspace(np.log10(lo), np.log10(hi), 5000)
    phi = (Lg / lstar) ** lalpha * np.exp(-Lg / lstar)
    cdf = cumtrapz(phi, Lg, initial=0)
    tot = cdf[-1]
    return interp1d(cdf / tot, Lg, bounds_error=False, fill_value=(lo, hi)), tot


def make_survey(tel, a, T_sys):
    BW, NU_CEN, N_CHAN = band_of(a)
    D = TEL[tel]
    s = Survey("perfect")                 # full-sky template; parameters overwritten below
    s.name = f"perfect_{tel}"             # 'perfect*' -> T_sky = 0, T_sys = T_rec
    s.gain = ETA * np.pi * D ** 2 / 4 / (2 * k_B) * 1e-26     # K/Jy, = G0 of frb_sim
    s.beta = 1.0
    s.T_rec = T_sys
    s.central_freq = NU_CEN / 1e6         # MHz
    s.bw = BW / 1e6                       # MHz
    s.bw_chan = BW / N_CHAN / 1e6         # MHz
    s.n_pol = NPOL
    s.t_samp = TSAMP_MS                   # ms
    s.snr_limit = a.snr
    fwhm_deg = np.degrees(1.22 * c / NU_CEN / D)
    # n_sidelobes=2 -> FRBs placed out to arcsin(FWHM*10.17/pi) ~ 3.24 FWHM (frbpoppy
    # calc_max_offset); frb_sim detects out to 2 FWHM. The Gaussian is 1.5e-5 at 2 FWHM.
    s.set_beam(model="gaussian", size=np.pi * (fwhm_deg / 2) ** 2, n_sidelobes=2)
    return s, fwhm_deg


def l_detect_min(tel, a, T_sys, lbol_per):
    """Lowest L [Jy kpc^2] detectable on-axis at zmin (frb_sim's L_min(z) at zmin)."""
    from astropy.cosmology import FlatLambdaCDM
    BW, NU_CEN, N_CHAN = band_of(a)
    z = a.zmin
    D = TEL[tel]
    G = ETA * np.pi * D ** 2 / 4 / (2 * k_B) * 1e-26
    wi = 1e-3 * (1 + z)
    w_dm = 8.3e-6 * 1000 * z * (BW / N_CHAN / 1e6) / (NU_CEN / 1e9) ** 3
    w = np.sqrt(wi ** 2 + w_dm ** 2 + (TSAMP_MS * 1e-3) ** 2)
    S_min = a.snr * T_sys / (G * np.sqrt(NPOL * BW * w)) * (w / wi)
    dl = FlatLambdaCDM(70, 0.3).luminosity_distance(z).value * 1e3
    return S_min * dl ** 2 * (1 + z) ** (-1 - a.alpha)


def zmax_of(tel, a):
    for item in a.zmax_tel:
        k, v = item.split("=")
        if k == tel:
            return min(float(v), a.zmax)
    return a.zmax


def run_tel(tel, a):
    zmax = zmax_of(tel, a)
    T_sys = t_sys_eff(a, a.alpha)
    lbol_per = l_bol_per_jykpc2(a.alpha, a.emin, a.emax, band_of(a)[1])
    survey, fwhm_deg = make_survey(tel, a, T_sys)

    floor = max(a.lmin, a.lfloor_frac * l_detect_min(tel, a, T_sys, lbol_per))
    sampler, _ = schechter_sampler(floor, a.lmax, a.lstar, a.lalpha)
    _, tot_full = schechter_sampler(a.lmin, a.lmax, a.lstar, a.lalpha)
    _, tot_cut = schechter_sampler(floor, a.lmax, a.lstar, a.lalpha)
    f_lf = tot_cut / tot_full                       # fraction of the LF that is drawn

    print(f"[{tel}] z_max={zmax:g}  G={survey.gain:.4g} K/Jy  T_sys={T_sys:.2f} K  FWHM={fwhm_deg:.4g} deg  "
          f"L_bol/L={lbol_per:.4g}  L floor={floor:.3g} Jy kpc^2 (LF fraction {f_lf:.3g})", flush=True)

    det, n_gen = [], 0
    dm_edges = np.arange(0.0, 1000.0 * a.zmax + a.dm_bin, a.dm_bin)
    h_gen = np.zeros(len(dm_edges) - 1)            # generated FRBs (z >= zmin) per DM bin
    h_gen_dil = np.zeros(len(dm_edges) - 1)        # same, weighted by 1/(1+z)
    for i in range(a.max_chunks):
        pop = CosmicPopulation(a.chunk, generate=False, name=f"cosmic_{tel}")
        pop.set_dist(model="sfr" if a.sfr == "on" else "vol_co", z_max=zmax,
                     H_0=70.0, W_m=0.3, W_v=0.7)
        pop.set_dm_igm(model="ioka", slope=1000, std=0)
        pop.set_dm(mw=False, igm=True, host=False)
        pop.set_emission_range(low=a.emin, high=a.emax)
        pop.set_w(model="constant", value=1.0)              # ms, rest frame
        pop.set_si(model="constant", value=a.alpha)
        pop.set_lum(model="constant", value=1.0)            # placeholder, replaced next line
        pop.lum_func = lambda shape: sampler(np.random.random(shape)) * lbol_per
        pop.generate()
        zg = np.asarray(pop.frbs.z, dtype=float)
        mg = zg >= a.zmin
        dmg = np.asarray(pop.frbs.dm, dtype=float)[mg]
        h_gen += np.histogram(dmg, dm_edges)[0]
        h_gen_dil += np.histogram(dmg, dm_edges, weights=1.0 / (1.0 + zg[mg]))[0]

        sp = SurveyPopulation(pop, survey, scat=False, scin=False, mute=True)
        f = sp.frbs
        n_gen += a.chunk
        keep = f.z >= a.zmin
        L = f.lum_bol[keep] / lbol_per
        det.append(pd.DataFrame({
            "tel": tel, "D_m": TEL[tel], "z": f.z[keep], "DM": f.dm[keep],
            "L_true": L, "L_bol_erg_s": f.lum_bol[keep],
            "gain_ratio": f.int_pro[keep], "L_inferred": L * f.int_pro[keep],
            "fluence_obs_Jyms": f.fluence[keep], "snr": f.snr[keep],
            "offset_deg": f.offset[keep]}))
        n_det = sum(len(d) for d in det)
        print(f"  [{tel}] chunk {i + 1}: {n_det} detected / {n_gen:.3g} generated", flush=True)
        if n_det >= a.ndet:
            break

    df = pd.concat(det, ignore_index=True)

    # Expected detections per year, frbpoppy's rate model:
    #   N = fscale * int psi(z) dV (all sky, zmin..zmax) [per yr] * f_lf * (Omega_beam/4pi) * n_det/n_gen
    # psi = Madau-Dickinson incl. the 0.015 of frb_sim; frbpoppy already removed 1/(1+z) (its 'late' FRBs).
    from astropy.cosmology import FlatLambdaCDM
    cos = FlatLambdaCDM(70, 0.3)
    zfull = np.linspace(0, zmax, 4000)                                  # frbpoppy draws from z=0
    psi_f = 0.015 * (1 + zfull) ** 2.7 / (1 + ((1 + zfull) / 2.9) ** 5.6) if a.sfr == "on" else 0.015 + 0 * zfull
    N_all = a.fscale * np.trapz(psi_f * cos.differential_comoving_volume(zfull).value * 4 * np.pi, zfull)
    omega_frac = survey.beam_size / (4 * np.pi * (180 / np.pi) ** 2)
    df["weight"] = N_all * f_lf * omega_frac / n_gen
    summary = {"z_max": zmax, "n_gen": n_gen, "n_det": len(df), "T_sys": T_sys, "gain_K_per_Jy": survey.gain,
               "beam_size_deg2": survey.beam_size, "L_floor": floor, "lf_fraction": f_lf,
               "n_frb_per_yr": float(df["weight"].sum()),
               "fwhm_deg": float(survey.fwhm), "max_offset_deg": float(survey.max_offset)}
    gen = pd.DataFrame({"tel": tel, "D_m": TEL[tel], "DM_lo": dm_edges[:-1], "DM_hi": dm_edges[1:],
                        "n_gen": h_gen, "n_gen_dil": h_gen_dil, "lf_fraction": f_lf,
                        "fwhm_deg": float(survey.fwhm), "max_offset_deg": float(survey.max_offset)})
    print(f"[{tel}] done: {summary}", flush=True)
    return df, summary, gen


def main(argv=None):
    a = parse_args(argv)
    np.random.seed(a.seed)                  # frbpoppy draws from the global numpy RNG
    os.makedirs(a.outdir, exist_ok=True)
    out_base = os.path.join(a.outdir, a.out)
    res = [run_tel(t, a) for t in a.tel]
    df = pd.concat([r[0] for r in res], ignore_index=True)
    df.to_csv(f"{out_base}.csv", index=False, float_format="%.10g")
    pd.concat([r[2] for r in res], ignore_index=True).to_csv(
        f"{out_base}_gen.csv", index=False, float_format="%.10g")
    pd.Series({"args": vars(a), "summary": {t: r[1] for t, r in zip(a.tel, res)}}).to_json(
        f"{out_base}.json", indent=1, default_handler=str)
    print(f"wrote {out_base}.csv ({len(df)} rows), {out_base}_gen.csv, {out_base}.json")


if __name__ == "__main__":
    sys.exit(main())
