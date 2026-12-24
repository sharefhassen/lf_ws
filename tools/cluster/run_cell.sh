#!/usr/bin/env bash
# run_cell.sh -- one Gazebo run inside the container, isolated from other runs on the node.
# Called by gz_array.sbatch:  apptainer exec ... bash run_cell.sh <cells.txt> <line index (0-based)>
set -u
CELLS=$1; IDX=$2
LINE=$(sed -n "$((IDX + 1))p" "$CELLS")
[ -z "$LINE" ] && { echo "no line $IDX in $CELLS"; exit 1; }
IFS='|' read -r PHASE obst shape n ctrl rep EXTRA <<< "$LINE"

WS=${WS:-/project/$USER/lf_ws}
RESULTS=${RESULTS:-/project/$USER/lf_results}
DURATION=${DURATION:-300}; SPAWN_LAG=${SPAWN_LAG:-0.8}; TRAJ=${TRAJ:-circle}
PKG=$WS/src/lf_leader_ctrl; EVAL=$PKG/lf_leader_ctrl/evaluation
cell="$RESULTS/$PHASE/$obst/${shape}_N${n}/$ctrl/rep$rep"
tag="${PHASE}_${TRAJ}_${obst}_${shape}_N${n}_${ctrl}_rep${rep}"
P2=0; case "$EXTRA" in *faults:=*) P2=1;; esac       # Phase 2 run: the supervisor writes the results
if [ $P2 = 1 ] && ls "$cell"/phase2_*_metrics.json >/dev/null 2>&1; then echo "[skip] $tag"; exit 0; fi
if [ -s "$cell/report_settling.txt" ]; then echo "[skip] $tag"; exit 0; fi
mkdir -p "$cell"

# ---- isolation: private tmp/home/log dirs, a ROS domain and Gazebo port nobody else on this node uses
TASKDIR=$(mktemp -d "/tmp/lf_${SLURM_JOB_ID:-x}_${IDX}_XXXX")
DOM=""
for id in $(seq 1 100); do
  lock="/tmp/lf_rosdomain_$id"
  if mkdir "$lock" 2>/dev/null; then echo $$ > "$lock/pid"; DOM=$id; break; fi
  # reclaim a lock whose owner died (e.g. a task killed at its time limit)
  owner=$(cat "$lock/pid" 2>/dev/null || echo 0)
  if [ "$owner" != 0 ] && ! kill -0 "$owner" 2>/dev/null; then
    rm -rf "$lock"; if mkdir "$lock" 2>/dev/null; then echo $$ > "$lock/pid"; DOM=$id; break; fi
  fi
done
[ -z "$DOM" ] && { echo "no free ROS domain on $(hostname)"; exit 1; }
PGID=""
finish() {
  [ -n "$PGID" ] && kill -9 -- "-$PGID" 2>/dev/null     # only OUR process group, never killall
  rm -rf "/tmp/lf_rosdomain_$DOM" "$TASKDIR"
}
trap finish EXIT
export TMPDIR=$TASKDIR HOME=$TASKDIR ROS_LOG_DIR=$TASKDIR/roslog
export ROS_DOMAIN_ID=$DOM ROS_LOCALHOST_ONLY=1 GAZEBO_MASTER_URI=http://localhost:$((11345 + DOM))
export GAZEBO_MODEL_DATABASE_URI="" TURTLEBOT3_MODEL=burger PYTHONUNBUFFERED=1

set +u                                   # ROS setup scripts read unset variables
source /usr/share/gazebo/setup.sh        # model:// paths (ground_plane, sun): without it robots fall
source /opt/ros/humble/setup.bash
source "$WS/install/setup.bash"
set -u
BUILD_ID=$(cd "$PKG" && find lf_leader_ctrl launch -name '*.py' -print0 | sort -z | xargs -0 cat | md5sum | cut -c1-12)

if [ "$obst" = "lag" ]; then scen="obstacles:=none spawn_lag:=$SPAWN_LAG"; else scen="obstacles:=$obst"; fi
cmd="ros2 launch lf_leader_ctrl formation_n.launch.py n_followers:=$n shape:=$shape \
controller_type:=$ctrl $scen trajectory:=$TRAJ gui:=false \
duration:=$DURATION seed:=$rep results_dir:=$cell log_tag:=$tag $EXTRA"
echo "=== $tag on $(hostname) domain=$DOM build=$BUILD_ID"

setsid bash -c "exec $cmd" > "$cell/launch.log" 2>&1 &
LPID=$!; PGID=$LPID
limit=$((DURATION * 4 + 180)); t=0
while kill -0 "$LPID" 2>/dev/null && [ $t -lt $limit ]; do sleep 5; t=$((t + 5)); done
kill -INT -- "-$PGID" 2>/dev/null; sleep 5; kill -9 -- "-$PGID" 2>/dev/null; PGID=""

if [ $P2 = 1 ]; then
  if ! ls "$cell"/phase2_*_metrics.json >/dev/null 2>&1; then echo "FAILED $tag"; exit 2; fi
  { echo "tag: $tag"; echo "date: $(date -Iseconds)"; echo "build_id: $BUILD_ID"
    echo "duration_s: $DURATION"; echo "command: $cmd"; echo "host: $(hostname) domain: $DOM"
    grep "\[formation_n\]" "$cell/launch.log"; } > "$cell/run_config.txt"
  echo "ok $tag"; exit 0
fi
csv=$(ls -t "$cell"/experiment_*.csv 2>/dev/null | head -1)
if [ -z "$csv" ] || ! grep -q "Run complete" "$cell/launch.log"; then echo "FAILED $tag"; exit 2; fi
if grep -q "DUPLICATE PUBLISHERS" "$cell/launch.log"; then
  rm -rf "${cell}_invalid"; mv "$cell" "${cell}_invalid"; echo "INVALID $tag"; exit 3
fi
{
  echo "tag: $tag"; echo "date: $(date -Iseconds)"; echo "build_id: $BUILD_ID"
  echo "duration_s: $DURATION"; echo "command: $cmd"; echo "host: $(hostname) domain: $DOM"
  grep "\[formation_n\]" "$cell/launch.log"
} > "$cell/run_config.txt"
python3 "$EVAL/settling_time_analyzer.py" "$csv" > "$cell/report_settling.txt" 2>&1
echo "ok $tag"
