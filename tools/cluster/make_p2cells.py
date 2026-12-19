#!/usr/bin/env python3
"""Cell list for the Phase 2 Gazebo check (one line per run, same format as make_cells.py).

    python3 make_p2cells.py > cells_p2.txt
    env: SCENS (default all six), POLICIES ("none succession hungarian"), SHAPES, CTRLS,
         OBSTS ("none offset"), N (4), TF (60 = time of the first fault), REPEATS (2), PREFIX (p2),
         HANDOVERS ("staged direct"; only for succession/hungarian, policy none has no handover)
PHASE = <PREFIX>_<scenario>_<policy>_<handover>, so every combination gets its own result tree.
Fault scenarios = the stand-in study's (tools/sim_check/sweep.py, FAULT_SCEN).
"""
import os
E = os.environ.get
SCEN = {"F1_leader_stop": "stop@{0}:0", "F3a_rank1_stop": "stop@{0}:1", "F3b_last_stop": "stop@{0}:4",
        "F4_seq_2_1_0": "stop@{0}:2,stop@{1}:1,stop@{2}:0", "F5_leader_silent": "silent@{0}:0",
        "F7_rank1_act04": "act@{0}:1:0.4"}
scens = E("SCENS", " ".join(SCEN)).split()
pols = E("POLICIES", "none succession hungarian").split()
shapes, ctrls = E("SHAPES", "v row column").split(), E("CTRLS", "nkf ptsmc").split()
obsts, n, tf = E("OBSTS", "none offset").split(), int(E("N", "4")), float(E("TF", "60"))
reps, prefix = int(E("REPEATS", "2")), E("PREFIX", "p2")
hos = E("HANDOVERS", "staged direct").split()
for sc in scens:
    faults = SCEN[sc].format(int(tf), int(tf + 50), int(tf + 100))
    for pol in pols:
        for ho in (["staged"] if pol == "none" else hos):
            for o in obsts:
                for s in shapes:
                    for c in ctrls:
                        for r in range(1, reps + 1):
                            print(f"{prefix}_{sc}_{pol}_{ho}|{o}|{s}|{n}|{c}|{r}|"
                                  f"faults:={faults} policy:={pol} handover:={ho}")
