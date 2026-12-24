#!/usr/bin/env bash
# Record Gazebo + RViz screen videos (and CSVs) for one controller over the benchmark set.
# usage: CTRL=nkf bash tools/record_set.sh        (CTRL = nkf | ptsmc | kanayama | mpc)
# optional: TRAJS="circle bernoulli" SHAPES="v column row" OBSTS="none path lanes" LAYERS="apf cbf bas" N=4
#   none  = free space; path = obstacles in front of the leader; lanes = obstacles in the follower lanes
#   circle R = 4.5 m (300 s); lemniscate of Bernoulli a = 13 m (feasible for every shape, N = 1-7; 720 s)
set -u
CTRL=${CTRL:-nkf}; N=${N:-4}
TRAJS=${TRAJS:-"circle bernoulli"}; SHAPES=${SHAPES:-"v column row"}
OBSTS=${OBSTS:-"none path lanes"};  LAYERS=${LAYERS:-"apf cbf bas"}
OUT=~/lf_videos/$CTRL; mkdir -p "$OUT"
cd ~/lf_ws && set +u && source install/setup.bash && set -u && export TURTLEBOT3_MODEL=burger
CAP="leader_hold:=0.3 leader_hold_mode:=approach leader_hold_source:=leader"
layer_args() {
  case $1 in
    apf) echo "safety:=apf $CAP leader_hold_after:=2" ;;
    cbf) echo "safety:=cbf safety_margin:=0.28 detour:=true $CAP leader_hold_after:=0" ;;
    bas) echo "safety:=bas safety_margin:=0.28 detour:=true $CAP leader_hold_after:=2" ;;
  esac
}
for traj in $TRAJS; do
  if [ "$traj" = circle ]; then TA="trajectory:=circle traj_size:=4.5"; DUR=300
  else                          TA="trajectory:=bernoulli traj_size:=13.0"; DUR=720; fi
  for shape in $SHAPES; do
    for obst in $OBSTS; do
      [ "$obst" = lanes ] && [ "$shape" = column ] && continue     # column followers drive the leader's path
      layers=$LAYERS; [ "$obst" = none ] && layers=apf             # no obstacles: the layer does nothing
      for layer in $layers; do
        tag="${CTRL}_${traj}_${shape}_${obst}_${layer}_N${N}"
        [ -f "$OUT/$tag.mp4" ] && { echo "skip $tag"; continue; }
        echo "=== $tag  ($DUR s sim time)"
        ros2 launch lf_leader_ctrl formation_n.launch.py controller_type:=$CTRL shape:=$shape n_followers:=$N \
          $TA obstacles:=$obst $(layer_args $layer) duration:=$DUR log_tag:=$tag > "$OUT/$tag.log" 2>&1 &
        LP=$!
        sleep 12
        rviz2 -d src/lf_leader_ctrl/rviz/formation_n.rviz --ros-args -p use_sim_time:=true > /dev/null 2>&1 &
        RP=$!
        sleep 6
        wmctrl -r "Gazebo" -e 0,0,0,960,1040 2>/dev/null
        wmctrl -r "RViz"   -e 0,960,0,960,1040 2>/dev/null
        RES=$(xdpyinfo | awk '/dimensions/{print $2}')
        ffmpeg -loglevel error -y -f x11grab -video_size $RES -framerate 15 -i $DISPLAY \
          -c:v libx264 -preset veryfast -crf 28 -pix_fmt yuv420p "$OUT/$tag.mp4" &
        FP=$!
        wait $LP
        kill -INT $FP; wait $FP 2>/dev/null
        kill $RP 2>/dev/null; pkill -f gzserver; pkill -f gzclient; sleep 5
      done
    done
  done
done
echo "done: $(ls $OUT/*.mp4 2>/dev/null | wc -l) videos in $OUT"
python3 tools/sim_check/check_v_passage.py results/*${CTRL}_*.csv 2>/dev/null | tee "$OUT/summary.txt"
