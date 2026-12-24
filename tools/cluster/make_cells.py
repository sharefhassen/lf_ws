#!/usr/bin/env python3
"""Write the cell list for a cluster Gazebo array (same matrix and env vars as run_matrix.sh).

    PHASE=phase1b_ffgate OBSTS=offset CTRLS=ptsmc REPEATS=3 EXTRA_ARGS="ff_gate:=avoid" \
        python3 make_cells.py > cells_ffgate.txt
One line per run: PHASE|obst|shape|n|ctrl|rep|EXTRA_ARGS
lanes x column is skipped (no follower-only obstacle exists for a column).
"""
import os
E = os.environ.get
phase = E("PHASE", "phase1")
shapes, ns, ctrls = E("SHAPES", "v row column").split(), E("NS", "1 2 3 4 5 7").split(), E("CTRLS", "nkf ptsmc").split()
obsts, reps, extra = E("OBSTS", "none offset lag").split(), int(E("REPEATS", "1")), E("EXTRA_ARGS", "")
for o in obsts:
    for s in shapes:
        if o == "lanes" and s == "column":     # column followers drive the leader's own path
            continue
        for n in ns:
            for c in ctrls:
                for r in range(1, reps + 1):
                    print(f"{phase}|{o}|{s}|{n}|{c}|{r}|{extra}")
