#!/usr/bin/env python3
"""Collect Phase 2 Gazebo runs (formation_supervisor output) into runs.csv + summary.md.

    python3 tools/aggregate_phase2.py --root /project/$USER/lf_results --prefix p2 --out p2_summary
Run tree: <root>/<prefix>_<scenario>_<policy>/<obst>/<shape>_N<n>/<ctrl>/rep<r>/phase2_*_metrics.json
"""
import argparse
import glob
import json
import os
import re

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.expanduser("~/lf_results"))
ap.add_argument("--prefix", default="p2")
ap.add_argument("--out", default=None)
a = ap.parse_args()
out = a.out or os.path.join(a.root, f"{a.prefix}_summary")
os.makedirs(out, exist_ok=True)
rows = []
pat = re.compile(rf"{re.escape(a.prefix)}_(F\w+?)_(none|succession|hungarian)(?:_(staged|direct))?/(\w+)/(\w+)_N(\d+)/(\w+)/rep(\d+)/")
for f in sorted(glob.glob(os.path.join(a.root, f"{a.prefix}_*", "*", "*", "*", "rep*", "phase2_*_metrics.json"))):
    m = pat.search(f.replace(a.root.rstrip("/") + "/", ""))
    if not m:
        continue
    d = json.load(open(f))
    r = dict(scen=m.group(1), policy=m.group(2), handover=m.group(3) or "direct", obst=m.group(4),
             shape=m.group(5), N=int(m.group(6)), ctrl=m.group(7), rep=int(m.group(8)), file=f)
    for k, v in d.items():
        if k not in ("events", "policy", "tag"):
            r[k] = v
    r["n_reassign"] = sum(1 for e in d["events"] if e[1] == "reassign")
    # recovery = first time after the last role change from which the error stays < 0.20 m for
    # 30 s (the supervisor's own recovery_s needs it to stay low to the END of the run, which the
    # lap-2 pass of the dead robot breaks in 2-lap runs)
    tr = f.replace("_metrics.json", "_trace.csv")
    try:
        T = pd.read_csv(tr)
        flt = [e[0] for e in d["events"] if str(e[1]).startswith("fault")]
        chg = [e[0] for e in d["events"] if e[1] in ("reassign", "handover_start") or str(e[1]).startswith("fault")]
        if flt:
            t_last, rec = max(chg), None
            tt, em = T.t.values, T.err_max.fillna(9.0).values
            for k in range(len(tt)):
                if tt[k] < t_last:
                    continue
                win = (tt >= tt[k]) & (tt <= tt[k] + 30.0)
                if tt[-1] - tt[k] >= 30.0 and (em[win] < 0.20).all():
                    rec = round(float(tt[k] - min(flt)), 1)
                    break
            r["recovery30_s"] = rec
    except Exception:
        r["recovery30_s"] = None
    rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(out, "runs.csv"), index=False)
print(f"{len(df)} runs -> {out}/runs.csv")
if len(df):
    md = ["# Phase 2 failure handling (Gazebo, formation_supervisor)\n",
          "mission_ok = a live leader moves at >= 80 % of path speed and the formation RMS of the last 60 s "
          "< 0.20 m (no orphans)\n"]
    for obst, g in df.groupby("obst"):
        agg = g.groupby(["scen", "policy", "handover", "ctrl"]).agg(
            runs=("mission_ok", "size"), mission_ok=("mission_ok", "mean"), recovery_med=("recovery30_s", "median"),
            peak_med=("peak_err_after_fault_m", "median"), min_sep=("min_sep_after_fault_m", "min"),
            collisions=("collision", "sum"), rms60_med=("rms_last60_m", "median"),
            dist_failed_min=("min_dist_to_failed_m", "min"), handover_med=("handover_s", "median")).reset_index()
        md += [f"## obstacles = {obst}\n", agg.to_markdown(index=False, floatfmt=".3g"), "\n"]
    lat = df.explode("detect_latency_s").dropna(subset=["detect_latency_s"])
    md += ["## Detection latency [s]\n",
           lat.groupby("scen").detect_latency_s.agg(["min", "median", "max"]).to_markdown(floatfmt=".2f"), "\n"]
    fd = df[df.false_detections.astype(str) != "[]"] if "false_detections" in df.columns else df.iloc[:0]
    md += [f"False detections (a healthy robot flagged): {len(fd)} runs\n"]
    open(os.path.join(out, "summary.md"), "w").write("\n".join(md))
    print("\n".join(md))
