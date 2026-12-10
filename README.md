# FRB DM-distribution pipeline

Two files:

- `frb_sim.py`: runs the simulation from the command line and writes `<out>.csv` and `<out>.json`.
- `frb_sim_plots.ipynb`: reads those CSVs and draws the 3-telescope DM distribution and the four comparison figures. Put your paths in its first cell.

The physics is the main cell of `DM_comparison_mc_3tel.ipynb` with these changes:
- 16 channel centres (bug 3).
- `L_min(z)` from the detection loop's own S/N, so it is never above the detection threshold (bug 1).
- Spectral-index fitting from `DM_comparison_mc_alpha.ipynb`.
- The `dt` weighting (bug 2) is unchanged. Each row stores `detection_rate`, `N_ratio`, `dvol_Mpc3` and `dt_yr`, so you can re-weight later without re-running.

## The four runs

```bash
python frb_sim.py --out 3tel                  # cosmo on, SFR on, alpha 0, L* 1e13
python frb_sim.py --cosmo off --out cosmo_off
python frb_sim.py --alpha -1.5 --out alpha_m1p5
python frb_sim.py --alpha -3   --out alpha_m3
```

Files go to `--outdir`, by default `/home/thsu/FRB_population/DM_distribution_3tel`, which is created if it is missing.
`--out` can include sub-folders (`--out lstar3e13/3tel` writes into `DM_distribution_3tel/lstar3e13/`).
An absolute `--out` ignores `--outdir`.

You don't need a separate SFR-off run. Every CSV holds both `weight_sfr_on` and `weight_sfr_off` from the same draws.
`--sfr off` only changes which of them is copied into `weight`.

Each run uses one process per telescope (`--nproc 3`). For a quick test, add `--dz 0.02`.
`python frb_sim.py -h` lists every option:

| option | default | meaning |
|---|---|---|
| `--out` | (required) | output name; writes `<outdir>/<out>.csv`, `<outdir>/<out>.json` |
| `--outdir` | `/home/thsu/FRB_population/DM_distribution_3tel` | output folder |
| `--tel` | `d0 5d0 25d0` | telescopes to run |
| `--sfr on/off` | on | which SFR weighting goes in `weight` |
| `--cosmo on/off` | on | FlatLambdaCDM(70, 0.3), or Euclidean distances and volumes |
| `--alpha` | 0 | intrinsic spectral index |
| `--lstar` | 1e13 | Schechter L* (Jy kpc²) |
| `--lalpha` | −1.2 | Schechter faint-end slope |
| `--lmin`, `--lmax` | 1e6, 1e16 | luminosity range of the LF (L_MIN_SCH, L_MAX_SCH) |
| `--snr` | 8 | S/N detection threshold |
| `--fscale` | 1e-5 | FRB rate scaling factor |
| `--max-iter` | 10000 | max draws per z-bin to find 10 detections |
| `--lf schechter/std`, `--lstd` | schechter, 1e12 | luminosity function |
| `--tsky` | `/home/thsu/FRB_population/DM_median_Tsky_centres.csv` | csv with `freq_MHz, Tsky` at the 16 channel centres |
| `--zmin --zmax --dz` | 0.01, 5.0, 0.001 | redshift grid |
| `--seed` | 42 | same seed for each telescope, as in the notebook |
| `--alpha-noise`, `--noise-seed` | off, 123 | add N(0,1) to each channel S/N before fitting α |
| `--no-spectral-index`, `--no-smearing`, `--no-beam` | | switch those effects off |

The arguments are defined at the top of `frb_sim.py`, right after the imports. The settings that stay fixed come after them: telescope parameters, cosmology, 10 detections per bin, batch size and the `L_min` safety factor 0.9.

## CSV columns (one row per detected FRB)

| column | meaning |
|---|---|
| `tel`, `D_m` | telescope key, dish diameter |
| `z`, `DM` | redshift bin centre, DM = 1000 z |
| `L_true`, `L_inferred` | true L; L × off-axis gain ratio (what an on-axis calibration infers) |
| `gain_ratio` | G(θ, ν₀)/G₀ |
| `fluence_Jyms`, `fluence_obs_Jyms` | true fluence; fluence × gain ratio |
| `snr` | band-summed S/N at detection |
| `alpha_inf`, `alpha_err` | fitted spectral index and its error (NaN if the fit fails) |
| `weight` | this FRB's share of the expected detections. The sum over one telescope is n_frb |
| `weight_sfr_on`, `weight_sfr_off` | the same, for both SFR weightings |
| `detection_rate`, `N_ratio`, `dvol_Mpc3`, `dt_yr`, `L_min` | the z-bin's factors: `weight` = ψ(z) × detection_rate × N_ratio × dvol × dt × fscale / 10 |

## Bins left out

The `.json` file counts two kinds of redshift bins that are left out:

- **"beyond the LF"**: `L_min` is so far above L* that φ(L) is 0, so these bins contribute nothing.
- **"dropped"**: fewer than 10 detections were found in `--max-iter` draws. For these, `dropped_bins_n_frb_upper_bound` gives an upper limit on what they could add.

In tests both were negligible: the largest bound was 0.5 FRBs, out of 1.6 × 10⁵.

## Check

On a coarse grid (dz = 0.05), with the same seed and Tsky, `frb_sim.py` gives the same per-bin `n_total_population` as the notebook's fixed main cell. The largest relative difference is 4 × 10⁻¹⁰, which comes from rounding when the CSV is written.
