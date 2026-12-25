#!/usr/bin/env python3
"""
aggregate_phase1.py -- turn the run_matrix.sh result tree into tables and figures.

    python3 ~/lf_ws/tools/aggregate_phase1.py                 # ~/lf_ws/results/phase1
    python3 ~/lf_ws/tools/aggregate_phase1.py --root <dir>    # another tree

Reads every  <root>/<obst>/<shape>_N<n>/<ctrl>/rep<k>/experiment_*.csv  and writes
<root>/summary/:
  runs.csv           one row per run, every metric
  cells.csv          mean / std over repeats per (scenario, shape, N, controller)
  tables.md          human-readable comparison tables per scenario
  tables.tex         the same as LaTeX (booktabs)
  fig_*.png / .pdf   figures (NKF vs PTSMC vs N, one panel per shape)

Metrics are computed from the CSVs directly (not from report_settling.txt), with the
same rules as settling_time_analyzer.py:
  - rows before every robot's first odometry AND every follower's first error are dropped
  - settling = error stays < 0.20 m to the end, final in-band stretch >= 30 s
  - "late" window = t >= 60 s (initial transient excluded)
"""
import argparse
import glob
import math
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.normpath(os.path.join(HERE, "..", "src", "lf_leader_ctrl"))
sys.path.insert(0, PKG)
from lf_leader_ctrl.common.benchmark import OBSTACLE_PRESETS, obstacles_on_path, obstacle_placements  # noqa: E402

THRESH, HOLD, MIN_TAIL, LATE = 0.20, 5.0, 30.0, 60.0
R_ROBOT = 0.105                       # TurtleBot3 Burger footprint radius
W_SAT = 1.45                          # |w_cmd| counted as saturated (wmax = 1.5)
KX, V_LEAD = 1.4, 0.10                # NKF steady-state lag prediction v_L / k_x
SCENARIOS = {"none": "No obstacles", "offset": "Obstacles (offset)", "lag": "Initial lag 0.8 m",
             "path": "Obstacles (head-on)", "lanes": "Obstacles (follower lanes)"}
SHAPES = {"v": "V-shape", "row": "Row", "column": "Column"}
CTRL = {"nkf": "NKF", "kanayama": "Kanayama", "ptsmc": "SMC", "mpc": "MPC"}   # ptsmc = SMC in the paper
# validated categorical slots 1-4 (dataviz reference palette, light mode)
STYLE = {"nkf": dict(color="#257de0", marker="o", ls="-"),
         "kanayama": dict(color="#1aa37a", marker="^", ls="-."),
         "ptsmc": dict(color="#f47230", marker="s", ls="--"),
         "mpc": dict(color="#8a56d4", marker="D", ls=":")}


# ------------------------------------------------------------------ metrics
def settling(t, e):
    above = np.nonzero(~(e < THRESH))[0]
    k = 0 if len(above) == 0 else above[-1] + 1
    if k >= len(t) or t[-1] - t[k] < max(HOLD, MIN_TAIL):
        return np.nan
    return float(t[k])


def follower_ids(df):
    out = []
    for c in df.columns:
        m = re.fullmatch(r"robot(\d+)_error", c)
        if m:
            out.append(int(m.group(1)))
    return sorted(out)


def trim(df, ids):
    names = ["leader"] + [f"robot{i}" for i in ids]
    have = np.ones(len(df), dtype=bool)
    for n in names:
        have &= (df[f"{n}_x"] != 0) | (df[f"{n}_y"] != 0)
    for i in ids:
        have &= df[f"robot{i}_error"] != 0
    if not have.any():
        return None
    return df.iloc[int(np.argmax(have)):].reset_index(drop=True)


def run_obstacles(cell_dir):
    """Obstacle circles of a run, recomputed from its recorded launch arguments."""
    cfg = os.path.join(cell_dir, "run_config.txt")
    text = open(cfg).read() if os.path.exists(cfg) else ""
    m = re.search(r"obstacles:=(\w+)", text)
    preset = m.group(1) if m else "none"
    curve = (re.search(r"trajectory:=(\w+)", text) or re.search(r"\| (\w+) size=", text))
    curve = curve.group(1) if curve else "circle"
    size = re.search(r"size=([\d.]+)", text)
    size = float(size.group(1)) if size else 4.5
    if preset not in OBSTACLE_PRESETS:
        return []
    return obstacles_on_path(curve, size, obstacle_placements(preset, curve))


def metrics(csv_path, cell_dir):
    df = pd.read_csv(csv_path)
    ids = follower_ids(df)
    df = trim(df, ids)
    if df is None or len(df) < 50:
        return None
    t = (df["time"] - df["time"].iloc[0]).to_numpy()
    late = t >= LATE
    dt = np.median(np.diff(t))
    out = {"duration_s": round(float(t[-1]), 1), "followers": len(ids)}

    rms, ss, peak, sett, tvw, tvv, sat = [], [], [], [], [], [], []
    for i in ids:
        e = df[f"robot{i}_error"].to_numpy()
        rms.append(math.sqrt(np.mean(e[late] ** 2)) if late.any() else np.nan)
        ss.append(float(np.mean(e[t >= t[-1] - 60.0])))
        peak.append(float(e[late].max()) if late.any() else np.nan)
        sett.append(settling(t, e))
        w = df[f"robot{i}_cmd_w"].to_numpy()[late]
        v = df[f"robot{i}_cmd_v"].to_numpy()[late]
        span = max(len(w) * dt, 1e-9)
        tvw.append(np.abs(np.diff(w)).sum() / span)
        tvv.append(np.abs(np.diff(v)).sum() / span)
        sat.append(float(np.mean(np.abs(w) >= W_SAT)))
    out.update({
        "rms_late_m": float(np.mean(rms)), "rms_worst_m": float(np.max(rms)),
        "ss_err_m": float(np.mean(ss)), "peak_err_m": float(np.max(peak)),
        "settling_s": float(np.max(sett)) if not np.isnan(sett).any() else np.nan,
        "settled_frac": float(np.mean(~np.isnan(sett))),
        "tv_w_rad_s2": float(np.mean(tvw)), "tv_v_m_s2": float(np.mean(tvv)),
        "w_sat_frac": float(np.mean(sat)),
    })

    names = ["leader"] + [f"robot{i}" for i in ids]
    P = {n: df[[f"{n}_x", f"{n}_y"]].to_numpy() for n in names}
    sep = min(float(np.min(np.hypot(*(P[a] - P[b]).T)))
              for k, a in enumerate(names) for b in names[k + 1:]) if len(names) > 1 else np.nan
    out["min_sep_m"] = sep
    obs = run_obstacles(cell_dir)
    out["min_obs_clear_m"] = (min(float(np.min(np.hypot(P[n][:, 0] - ox, P[n][:, 1] - oy))) - r - R_ROBOT
                                  for n in names for ox, oy, r in obs) if obs else np.nan)
    out["leader_rms_m"] = float(math.sqrt(np.mean(df["leader_error"].to_numpy() ** 2)))
    return out


# ------------------------------------------------------------------ collection
def collect(root):
    rows = []
    pat = os.path.join(root, "*", "*_N*", "*", "rep*", "experiment_*.csv")
    for csv_path in sorted(glob.glob(pat)):
        cell = os.path.dirname(csv_path)
        rep_dir, ctrl_dir = cell, os.path.dirname(cell)
        sn_dir, obst_dir = os.path.dirname(ctrl_dir), os.path.dirname(os.path.dirname(ctrl_dir))
        m = re.fullmatch(r"(\w+)_N(\d+)", os.path.basename(sn_dir))
        if not m:
            continue
        rec = {"scenario": os.path.basename(obst_dir), "shape": m.group(1), "N": int(m.group(2)),
               "ctrl": os.path.basename(ctrl_dir), "rep": os.path.basename(rep_dir), "csv": csv_path}
        try:
            mm = metrics(csv_path, cell)
        except Exception as ex:                       # keep going, report the bad run
            print(f"  ! {csv_path}: {ex}", file=sys.stderr)
            continue
        if mm is None:
            print(f"  ! {csv_path}: no usable rows", file=sys.stderr)
            continue
        rec.update(mm)
        rows.append(rec)
    return pd.DataFrame(rows)


METRICS = ["rms_late_m", "rms_worst_m", "ss_err_m", "peak_err_m", "settling_s", "settled_frac",
           "tv_w_rad_s2", "tv_v_m_s2", "w_sat_frac", "min_sep_m", "min_obs_clear_m", "leader_rms_m"]


def cells(runs):
    g = runs.groupby(["scenario", "shape", "N", "ctrl"])
    mean = g[METRICS].mean()
    std = g[METRICS].std().add_suffix("_std")
    n = g.size().rename("reps")
    return pd.concat([mean, std, n], axis=1).reset_index()


# ------------------------------------------------------------------ tables
TABLE_COLS = {
    "none":   [("rms_late_m", "RMS [m]", 3), ("ss_err_m", "steady [m]", 3), ("peak_err_m", "peak [m]", 2),
               ("tv_w_rad_s2", "TV(ω) [rad/s²]", 2)],
    "lag":    [("settling_s", "settling [s]", 1), ("rms_late_m", "RMS [m]", 3), ("peak_err_m", "peak [m]", 2),
               ("min_sep_m", "min sep [m]", 2)],
    "offset": [("rms_late_m", "RMS [m]", 3), ("peak_err_m", "peak [m]", 2), ("min_sep_m", "min sep [m]", 2),
               ("min_obs_clear_m", "obs clear [m]", 2), ("w_sat_frac", "ω sat [%]", 1)],
}
TABLE_COLS["path"] = TABLE_COLS["offset"]


def fmt(v, nd, pct=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{100 * v:.{nd}f}" if pct else f"{v:.{nd}f}"


def tables(c, out_md, out_tex):
    md, tex = ["# Phase 1 results", "",
               f"NKF steady-state lag predicted by v_L/k_x = {V_LEAD}/{KX} = {V_LEAD / KX:.3f} m.", ""], []
    for scen in [s for s in SCENARIOS if s in set(c.scenario)]:
        cols = TABLE_COLS.get(scen, TABLE_COLS["offset"])
        sub = c[c.scenario == scen]
        ctrls = [k for k in CTRL if k in set(sub.ctrl)]
        md += [f"## {SCENARIOS[scen]}", ""]
        head = "| shape | N | " + " | ".join(" | ".join(f"{lab} {CTRL[k]}" for k in ctrls) for _, lab, _ in cols) + " |"
        md += [head, "|" + "---|" * (2 + len(ctrls) * len(cols))]
        tex += [r"\begin{table}[t]\centering\small",
                rf"\caption{{{SCENARIOS[scen]}. {' / '.join(CTRL[k] for k in ctrls)}; mean over repeats.}}",
                r"\begin{tabular}{ll" + "r" * len(ctrls) * len(cols) + "}", r"\toprule",
                "Shape & $N$ & " + " & ".join(rf"\multicolumn{{{len(ctrls)}}}{{c}}{{{lab}}}" for _, lab, _ in cols)
                + r" \\", " & & " + " & ".join(" & ".join(CTRL[k] for k in ctrls) for _ in cols) + r" \\", r"\midrule"]
        for shape in [s for s in SHAPES if s in set(sub["shape"])]:
            for n in sorted(sub[sub["shape"] == shape].N.unique()):
                vals = []
                for key, _, nd in cols:
                    for ctrl in ctrls:
                        r = sub[(sub["shape"] == shape) & (sub.N == n) & (sub.ctrl == ctrl)]
                        v = r[key].iloc[0] if len(r) else np.nan
                        vals.append(fmt(v, nd, pct=key == "w_sat_frac"))
                md.append(f"| {SHAPES[shape]} | {n} | " + " | ".join(vals) + " |")
                tex.append(f"{SHAPES[shape]} & {n} & " + " & ".join(vals).replace("—", "--") + r" \\")
            tex.append(r"\addlinespace")
        md.append("")
        tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    open(out_md, "w").write("\n".join(md) + "\n")
    open(out_tex, "w").write("\n".join(tex).replace("ω", r"$\omega$").replace("²", r"$^2$")
                             .replace("%", r"\%") + "\n")


# ------------------------------------------------------------------ figures
def figure(c, scen, key, ylabel, fname, out_dir, logy=False, ref=None, ymin=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sub = c[c.scenario == scen]
    shapes = [s for s in SHAPES if s in set(sub["shape"])]
    if not shapes or sub[key].notna().sum() == 0:
        return None
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#333333",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, axes = plt.subplots(1, len(shapes), figsize=(2.5 * len(shapes) + 0.6, 2.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, shape in zip(axes, shapes):
        for ctrl in [k for k in CTRL if k in set(sub.ctrl)]:
            d = sub[(sub["shape"] == shape) & (sub.ctrl == ctrl)].sort_values("N")
            if d.empty:
                continue
            st = STYLE[ctrl]
            ax.errorbar(d.N, d[key], yerr=d.get(f"{key}_std"), color=st["color"], marker=st["marker"],
                        ls=st["ls"], lw=2, ms=6, capsize=2, mec="white", mew=1.0, label=CTRL[ctrl])
        if ref is not None:
            ax.axhline(ref[0], color="#9c9c9c", lw=1, ls=":", zorder=0)
            ax.text(max(sub.N), ref[0] * 1.08, ref[1], fontsize=7, color="#666666",
                    va="bottom", ha="right")
        ax.set_title(SHAPES[shape], fontsize=9, color="#333333")
        ax.set_xlabel("followers N")
        ax.set_xticks(sorted(sub.N.unique()))
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        if logy:
            ax.set_yscale("log")
        elif ymin is not None:
            ax.set_ylim(bottom=ymin)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle(SCENARIOS[scen], fontsize=10, color="#222222", x=0.01, ha="left")
    fig.tight_layout()
    paths = []
    for ext in ("png", "pdf"):
        p = os.path.join(out_dir, f"{fname}.{ext}")
        fig.savefig(p, dpi=200, facecolor="white")
        paths.append(p)
    plt.close(fig)
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/lf_ws/results/phase1"))
    args = ap.parse_args()
    out = os.path.join(args.root, "summary")
    os.makedirs(out, exist_ok=True)

    runs = collect(args.root)
    if runs.empty:
        sys.exit(f"No runs found under {args.root}")
    runs.to_csv(os.path.join(out, "runs.csv"), index=False)
    c = cells(runs)
    c.to_csv(os.path.join(out, "cells.csv"), index=False)
    tables(c, os.path.join(out, "tables.md"), os.path.join(out, "tables.tex"))

    made = []
    made += figure(c, "none", "rms_late_m", "RMS formation error [m]", "fig_none_rms", out, logy=True,
                   ref=(V_LEAD / KX, r"$v_L/k_x$")) or []
    made += figure(c, "lag", "settling_s", "formation settling time [s]", "fig_lag_settling", out) or []
    for scen in ("offset", "path"):
        made += figure(c, scen, "rms_late_m", "RMS formation error [m]", f"fig_{scen}_rms", out) or []
        made += figure(c, scen, "min_sep_m", "min inter-robot distance [m]", f"fig_{scen}_sep", out,
                       ref=(2 * R_ROBOT, "contact (2 r)"), ymin=0.0) or []

    print(f"{len(runs)} runs, {len(c)} cells -> {out}")
    missing = runs.groupby(["scenario"]).size().to_dict()
    print("runs per scenario:", missing)
    for p in made:
        if p.endswith(".png"):
            print("  figure:", p)
    print("  tables:", os.path.join(out, "tables.md"), "|", os.path.join(out, "tables.tex"))


if __name__ == "__main__":
    main()
