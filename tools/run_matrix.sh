#!/usr/bin/env bash
# run_matrix.sh -- batch-run the Phase 1 benchmark headless, one Gazebo session per cell.
#
#   cd ~/lf_ws && source install/setup.bash
#   bash tools/run_matrix.sh                 # full matrix
#   DRY_RUN=1 bash tools/run_matrix.sh       # print the plan only
#   SHAPES="v" NS="2 4" CTRLS="ptsmc" OBSTS="none" bash tools/run_matrix.sh   # a subset
#
# Each cell -> results/<PHASE>/<obst>/<shape>_N<n>/<ctrl>/rep<k>/
#   *.csv, report_settling.txt, plots/*.png + summary .txt, run_config.txt
# Re-running skips cells that already have report_settling.txt (safe to resume).
set -u

PHASE=${PHASE:-phase1}
SHAPES=${SHAPES:-"v row column"}
NS=${NS:-"1 2 3 4 5 7"}
CTRLS=${CTRLS:-"nkf ptsmc"}
OBSTS=${OBSTS:-"none offset lag"}   # offset = Set B-style obstacles; lag = no obstacles, followers start SPAWN_LAG m behind
SPAWN_LAG=${SPAWN_LAG:-0.8}   # 0.8 m at <=0.1 m/s closing speed: >=8 s, inside PTSMC T1 = 12 s
REPEATS=${REPEATS:-1}
DURATION=${DURATION:-300}          # sim seconds per run (after all robots have odometry)
TRAJ=${TRAJ:-circle}
EXTRA_ARGS=${EXTRA_ARGS:-""}       # e.g. "traj_size:=4.5 v_lead:=0.10" or future controller flags
DRY_RUN=${DRY_RUN:-0}

WS=${WS:-$HOME/lf_ws}
OUT_ROOT=$WS/results/$PHASE
PKG=$WS/src/lf_leader_ctrl
EVAL=$PKG/lf_leader_ctrl/evaluation

# fingerprint of the controller/launch source, so every run records exactly which build it used
BUILD_ID=$(cd "$PKG" && find lf_leader_ctrl launch -name '*.py' -print0 | sort -z | xargs -0 cat | md5sum | cut -c1-12)

# Kill EVERYTHING from a previous run: Gazebo plus any of our ROS nodes that outlived their
# launch. A leftover controller keeps publishing to the same cmd_vel topic and fights the next
# run's controller (cause of the Phase 1 leader/follower oscillation outliers).
cleanup() {
  killall -9 gzserver gzclient >/dev/null 2>&1
  pkill -9 -f "lib/lf_leader_ctrl/" >/dev/null 2>&1
  pkill -9 -f "robot_state_publisher" >/dev/null 2>&1
  pkill -9 -f "spawn_entity.py" >/dev/null 2>&1
  sleep 3
  local left; left=$(pgrep -fa "lib/lf_leader_ctrl/|gzserver" | wc -l)
  if [ "$left" -gt 0 ]; then echo "    WARNING: $left stray process(es) survived cleanup"; fi
}

total=0; done_n=0; failed=()
for obst in $OBSTS; do for shape in $SHAPES; do for n in $NS; do for ctrl in $CTRLS; do
for rep in $(seq 1 "$REPEATS"); do
  total=$((total+1))
  cell="$OUT_ROOT/$obst/${shape}_N${n}/$ctrl/rep$rep"
  tag="${PHASE}_${TRAJ}_${obst}_${shape}_N${n}_${ctrl}_rep${rep}"
  if [ -s "$cell/report_settling.txt" ]; then
    echo "[skip] $tag (already done)"; done_n=$((done_n+1)); continue
  fi
  if [ "$obst" = "lag" ]; then scen="obstacles:=none spawn_lag:=$SPAWN_LAG"; else scen="obstacles:=$obst"; fi
  cmd="ros2 launch lf_leader_ctrl formation_n.launch.py n_followers:=$n shape:=$shape \
controller_type:=$ctrl $scen trajectory:=$TRAJ gui:=false \
duration:=$DURATION seed:=$rep results_dir:=$cell log_tag:=$tag $EXTRA_ARGS"
  echo "=== [$total] $tag"
  if [ "$DRY_RUN" = "1" ]; then echo "    $cmd"; continue; fi

  mkdir -p "$cell"
  cleanup
  # wall-clock guard: spawn time + duration / RTF (RTF can drop well below 1 for large N)
  timeout $((DURATION * 4 + 180)) bash -c "$cmd" > "$cell/launch.log" 2>&1
  cleanup

  csv=$(ls -t "$cell"/experiment_*.csv 2>/dev/null | head -1)
  if [ -z "$csv" ] || ! grep -q "Run complete" "$cell/launch.log"; then
    echo "    FAILED (see $cell/launch.log)"; failed+=("$tag"); continue
  fi
  if grep -q "DUPLICATE PUBLISHERS" "$cell/launch.log"; then
    echo "    INVALID: duplicate cmd_vel publishers (moved to ${cell}_invalid, will re-run)"
    rm -rf "${cell}_invalid"; mv "$cell" "${cell}_invalid"; failed+=("$tag (duplicate publishers)"); continue
  fi
  {
    echo "tag: $tag"; echo "date: $(date -Iseconds)"; echo "build_id: $BUILD_ID"
    echo "duration_s: $DURATION"; echo "command: $cmd"
    grep "\[formation_n\]" "$cell/launch.log"
  } > "$cell/run_config.txt"
  python3 "$EVAL/settling_time_analyzer.py" "$csv" > "$cell/report_settling.txt" 2>&1
  world=$(grep -o "world: [^ ]*\.world" "$cell/launch.log" | head -1 | cut -d' ' -f2)
  python3 "$EVAL/performance_plotter.py" "$csv" ${world:+--world "$world"} --save "$cell/plots" >/dev/null 2>&1
  done_n=$((done_n+1))
  echo "    ok -> $cell"
done; done; done; done; done

echo; echo "Finished: $done_n / $total cells done. build_id=$BUILD_ID"
if [ ${#failed[@]} -gt 0 ]; then printf 'FAILED: %s\n' "${failed[@]}"; fi
