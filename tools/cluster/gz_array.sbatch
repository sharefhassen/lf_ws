#!/bin/bash
#SBATCH --job-name=lf_gz
#SBATCH --partition=all
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --time=00:40:00
#SBATCH --output=/project/%u/lf_results/logs/%x_%A_%a.out
# One Gazebo run per array task. Submit from /project/$USER/lf_ws/tools/cluster:
#   N=$(wc -l < cells.txt)
#   sbatch --array=0-$((N-1))%48 --export=ALL,CELLS=$PWD/cells.txt gz_array.sbatch
# %48 = at most 48 runs at once (192 cores, under the 256-core fair-use limit).
module purge
module load apptainer/1.3.6
SIF=${SIF:-/project/$USER/containers/lf_gazebo_sbx}   # sandbox: compute nodes cannot mount .sif
echo "task $SLURM_ARRAY_TASK_ID on $(hostname) $(date)"
apptainer exec --cleanenv --bind /project/$USER,/tmp \
  --env USER=$USER,SLURM_JOB_ID=$SLURM_JOB_ID,DURATION=${DURATION:-300} \
  "$SIF" bash /project/$USER/lf_ws/tools/cluster/run_cell.sh "$CELLS" "$SLURM_ARRAY_TASK_ID"
