#!/bin/bash
#SBATCH --job-name=lf_sweep
#SBATCH --partition=all
#SBATCH --array=0-63%32
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/%u/lf_sweeps/logs/%x_%A_%a.out
# Each array task runs its 1/64 share of every study listed in STUDIES (resumable).
# Submit from ~/lf_sweep/tools/sim_check:   sbatch run_sweeps.sbatch
# Only some studies:                        sbatch --export=ALL,STUDIES="margin" run_sweeps.sbatch
module load python/3.10.18
source ~/venvs/lf/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export TMPDIR=${SLURM_TMPDIR:-/tmp}
OUT=/scratch/$USER/lf_sweeps
NT=${SLURM_ARRAY_TASK_COUNT:-64}
cd ~/lf_sweep/tools/sim_check
for s in ${STUDIES:-margin converge robust}; do
  python3 sweep.py "$s" --task "$SLURM_ARRAY_TASK_ID" --ntasks "$NT" --out "$OUT"
done
