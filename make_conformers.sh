#!/bin/bash
#BSUB -q hpc
#BSUB -J cyp_conformers
#BSUB -n 8
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=2GB]"
#BSUB -W 04:00
#BSUB -o outputs/cyp_conformers_%J.out
#BSUB -e outputs/cyp_conformers_%J.err
set -euo pipefail

# Submit from the starter directory. Set up this venv BEFORE submitting.
cd "${LS_SUBCWD:?Submit using bsub from the starter directory}"
source "${CYP_VENV:-$PWD/.venv}/bin/activate"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# Generate K conformers per molecule into data/conformers_K (run prepare_data.sh first).
# Splits are not changed. Rerunning reuses existing files. Choose K with: bsub -env "K=5" < make_conformers.sh
python -u make_conformers.py --data data --num-conformers "${K:-5}" --workers 8
