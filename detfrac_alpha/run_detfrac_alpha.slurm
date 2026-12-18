#!/bin/bash
# Detection fraction N_det/N_gen vs intrinsic spectral index, frb_sim vs frbpoppy.
# 8-task array: tasks 0-3 = frb_sim, alpha = 0,-1,-2,-3; tasks 4-7 = frbpoppy, same alphas.
# Band 856-1712 MHz, 4096 channels, MeerKAT Tsky; both codes generate FRBs out to 3.24 FWHM(nu_cen).
#   sbatch run_detfrac_alpha.slurm
# then, when all 8 are done:
#   python detfrac_vs_alpha.py      (defaults match OUTDIR below; else add --indir/--outdir)
#SBATCH --job-name=detfrac_alpha
#SBATCH --array=0-7
#SBATCH --cpus-per-task=3
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
mkdir -p logs

CODE=/home/thsu/FRB_population/detfrac_alpha    # where frb_sim_detfrac.py, frbpoppy_3tel_detfrac.py live
OUTDIR=/home/thsu/FRB_population/DM_distribution_3tel
TSKY=/home/thsu/FRB_population/MeerKat_beams/beam_parameters.csv
TSKY_FCOL=freq_MHz                                 # <- set to the column names in that csv
TSKY_TCOL=Tsky
CONDA=/fred/oz341/thsu/miniforge3
ENV=frbpoppy                                       # one env for frb_sim, frbpoppy and the plot

ALPHAS=(0 -1 -2 -3)
i=${SLURM_ARRAY_TASK_ID}
a=${ALPHAS[$((i % 4))]}
t=${a/-/m}                                         # -2 -> m2 (the tag detfrac_vs_alpha.py expects)
BAND="--fmin 856 --fmax 1712 --nchan 4096 --tsky $TSKY --tsky-fcol $TSKY_FCOL --tsky-tcol $TSKY_TCOL"

# same environment set-up as for the earlier frbpoppy runs
module purge 2>/dev/null || true
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
set +u                                             # conda's activate scripts use unset variables
source "$CONDA/etc/profile.d/conda.sh"
conda activate "$ENV"
set -u
python -c "import sys, numpy; print('python', sys.version.split()[0], sys.executable, '| numpy', numpy.__version__)"

if (( i < 4 )); then
    # 3.24 FWHM cone = frbpoppy's n_sidelobes=2 radius. The bigger cone lowers the hit rate per
    # draw, so allow 1e5 draws per z-bin (bins with < 10 hits still count, with their partial
    # counts, in the detection fraction).
    python "$CODE/frb_sim_detfrac.py" $BAND --alpha "$a" --theta-max-fwhm 3.24 --max-iter 100000 \
        --nproc 3 --outdir "$OUTDIR" --out "dfa_sim_a$t"
else
    # Full z range for every telescope (N_gen must cover z = zmin..zmax). frbpoppy makes ~1e6
    # sources/s; d0 detects ~1e-6 of them, so 5000 detections (1.4 % error) take ~4e9 sources
    # (~1 h); --max-chunks is only a cap.
    python "$CODE/frbpoppy_3tel_detfrac.py" $BAND --alpha "$a" --ndet 5000 --max-chunks 2500 \
        --outdir "$OUTDIR" --out "dfa_fp_a$t"
fi
