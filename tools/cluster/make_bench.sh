#!/usr/bin/env bash
# Paper 1 benchmark cells: every controller x safety layer x layout x shape x N x repeat.
# usage: CTRLS="nkf ptsmc" TRAJ=circle bash make_bench.sh > cells_bench_circle.txt
#        CTRLS="nkf ptsmc" TRAJ=bernoulli bash make_bench.sh > cells_bench_lem.txt
# env: NS (circle "1 3 5 7", bernoulli "1 3 4 5 7"), REPEATS (3), LAYERS ("apf cbf bas"), OBSTS ("none path lanes")
set -e
CTRLS=${CTRLS:-"nkf ptsmc"}; TRAJ=${TRAJ:-circle}; REPEATS=${REPEATS:-3}
LAYERS=${LAYERS:-"apf cbf bas"}; OBSTS=${OBSTS:-"none path lanes"}
if [ "$TRAJ" = circle ]; then TA="trajectory:=circle traj_size:=4.5"; NS=${NS:-"1 3 5 7"}; T=c
else TA="trajectory:=bernoulli traj_size:=13.0"; NS=${NS:-"1 3 5 7"}; T=l; fi
CAP="leader_hold:=0.3 leader_hold_mode:=approach leader_hold_source:=leader"
cd "$(dirname "$0")"
for o in $OBSTS; do
  ls=$LAYERS; [ "$o" = none ] && ls=apf
  for l in $ls; do
    case $l in
      apf) LA="safety:=apf $CAP leader_hold_after:=2" ;;
      cbf) LA="safety:=cbf safety_margin:=0.28 detour:=true $CAP leader_hold_after:=0" ;;
      bas) LA="safety:=bas safety_margin:=0.28 detour:=true $CAP leader_hold_after:=2" ;;
    esac
    PHASE=bench_${T}_${l} OBSTS=$o SHAPES="v row column" NS="$NS" CTRLS="$CTRLS" REPEATS=$REPEATS \
      EXTRA_ARGS="$TA $LA" python3 make_cells.py
  done
done
