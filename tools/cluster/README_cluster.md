# Gazebo runs on the KFUPM HPC cluster

Files: lf_gazebo.def (container recipe), make_cells.py (run list), run_cell.sh (one isolated run),
gz_array.sbatch (SLURM array, throttled). Results land in /project/$USER/lf_results/<PHASE>/...
in the same layout as ~/lf_ws/results, so tools/aggregate_phase1.py works on them unchanged.

Isolation per run: private TMPDIR/HOME/ROS_LOG_DIR, a ROS_DOMAIN_ID locked per node
(/tmp/lf_rosdomain_<id>), ROS_LOCALHOST_ONLY=1, Gazebo port 11345+id, launch in its own process
group and only that group is killed. No killall/pkill: other jobs on the node are never touched.

1. Laptop: build the image once (~20-40 min, ~4 GB). Needs apptainer:
     sudo add-apt-repository -y ppa:apptainer/ppa && sudo apt update && sudo apt install -y apptainer
     cd ~/lf_ws/tools/cluster && sudo apptainer build lf_gazebo.sif lf_gazebo.def
2. Laptop: copy image and workspace source to /project:
     ssh g202523090@hpcmaster-1.kfupm.edu.sa 'mkdir -p /project/$USER/containers /project/$USER/lf_ws /project/$USER/lf_results/logs'
     rsync -avP ~/lf_ws/tools/cluster/lf_gazebo.sif g202523090@hpcmaster-1.kfupm.edu.sa:/project/g202523090/containers/
     rsync -avP --exclude build --exclude install --exclude log --exclude results ~/lf_ws/src ~/lf_ws/tools \
           g202523090@hpcmaster-1.kfupm.edu.sa:/project/g202523090/lf_ws/
3. Cluster (login node, ~1 min): build lf_ws against the image
     module load apptainer/1.3.6
     cd /project/$USER/lf_ws && apptainer exec --bind /project/$USER /project/$USER/containers/lf_gazebo.sif \
         bash -c "source /opt/ros/humble/setup.bash && colcon build --packages-select lf_leader_ctrl"
4. Cluster: smoke test, one 60 s run in an interactive job
     srun --partition=all --cpus-per-task=4 --mem=6G --time=00:20:00 --pty bash
     module load apptainer/1.3.6 && cd /project/$USER/lf_ws/tools/cluster
     PHASE=smoke OBSTS=none SHAPES=v NS=1 CTRLS=nkf python3 make_cells.py > smoke.txt
     DURATION=60 apptainer exec --cleanenv --bind /project/$USER,/tmp --env USER=$USER \
         /project/$USER/containers/lf_gazebo.sif bash run_cell.sh $PWD/smoke.txt 0
     exit
5. Cluster: an array (example: laptop-equivalence check, 12 runs)
     cd /project/$USER/lf_ws/tools/cluster
     PHASE=equiv OBSTS="none offset" SHAPES=v NS=4 CTRLS="nkf ptsmc" REPEATS=3 python3 make_cells.py > cells.txt
     N=$(wc -l < cells.txt); sbatch --array=0-$((N-1))%48 --export=ALL,CELLS=$PWD/cells.txt gz_array.sbatch

Code changes later: rsync src again and re-run step 3 (no image rebuild).
