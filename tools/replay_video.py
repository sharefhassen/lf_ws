#!/usr/bin/env python3
"""Render a logged run (CSV) to an MP4, without Gazebo.

Top view: reference path, obstacles, robots (TB3 footprint + heading), trails, formation links
and the station each follower is chasing (x). Right panel: per-robot error with a moving cursor.

    python3 tools/replay_video.py results/phase1b/offset/v_N5/ptsmc/rep1
    python3 tools/replay_video.py <cell_dir> --speed 5 --t0 0 --t1 120 --out my.mp4

Safe to run while the matrix runs: it reads files only (use `nice -n 19`).
"""
import argparse
import glob
import math
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402
from matplotlib.animation import FuncAnimation, FFMpegWriter            # noqa: E402
from matplotlib.patches import Circle                                   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "src", "lf_leader_ctrl")))
sys.path.insert(0, HERE)
from lf_leader_ctrl.common.formation import formation_table, station_pose   # noqa: E402
from aggregate_phase1 import run_obstacles, follower_ids, trim, R_ROBOT   # noqa: E402

LEADER_C = "#222222"
# validated categorical order (dataviz reference palette), followers 1..7
PAL = ["#257de0", "#f47230", "#2fa26b", "#a35ce0", "#d14b6a", "#1aa3a3", "#b8860b"]


def parse_config(cell):
    text = open(os.path.join(cell, "run_config.txt")).read()
    m = re.search(r"\] (\w+)/(\w+) N=(\d+) spacing=([\d.]+)", text)
    shape, topo, n, sp = m.group(1), m.group(2), int(m.group(3)), float(m.group(4))
    ctrl = re.search(r"controller_type:=(\w+)", text).group(1)
    tag = re.search(r"tag: (\S+)", text)
    return shape, topo, n, sp, ctrl, (tag.group(1) if tag else os.path.basename(cell))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cell")
    ap.add_argument("--speed", type=float, default=10.0, help="playback speed (x sim time)")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--trail", type=float, default=30.0, help="trail length [s sim]")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dpi", type=int, default=110)
    a = ap.parse_args()

    cell = os.path.abspath(a.cell)
    csv = sorted(glob.glob(os.path.join(cell, "*.csv")))[0]
    shape, topo, n, sp, ctrl, tag = parse_config(cell)
    table = formation_table(shape, n, sp, sp, topo)
    obst = run_obstacles(cell)

    df = pd.read_csv(csv).drop_duplicates("time")
    ids = follower_ids(df)
    df = trim(df, ids)
    t = (df.time - df.time.iloc[0]).to_numpy()
    t1 = a.t1 if a.t1 is not None else t[-1]
    names = ["leader"] + [f"robot{i}" for i in ids]
    X = {k: df[f"{k}_x"].to_numpy() for k in names}
    Y = {k: df[f"{k}_y"].to_numpy() for k in names}
    TH = {k: df[f"{k}_theta"].to_numpy() for k in names}
    E = {k: df[f"{k}_error"].to_numpy() for k in names}
    col = {"leader": LEADER_C, **{f"robot{i}": PAL[(i - 1) % len(PAL)] for i in ids}}
    parent = {r["id"]: r["parent"] for r in table}
    pname = lambda p: "leader" if p == 0 else f"robot{p}"                     # noqa: E731

    frame_dt = a.speed / a.fps
    ftimes = np.arange(a.t0, t1, frame_dt)
    idx = np.clip(np.searchsorted(t, ftimes), 0, len(t) - 1)

    fig = plt.figure(figsize=(12.8, 7.2))
    ax = fig.add_axes([0.04, 0.07, 0.52, 0.86])
    ae = fig.add_axes([0.62, 0.10, 0.36, 0.78])
    allx = np.concatenate([X[k] for k in names]); ally = np.concatenate([Y[k] for k in names])
    pad = 0.8
    ax.set_xlim(allx.min() - pad, allx.max() + pad); ax.set_ylim(ally.min() - pad, ally.max() + pad)
    ax.set_aspect("equal"); ax.grid(alpha=0.25, lw=0.5)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.plot(df.leader_desired_x, df.leader_desired_y, color="#bbbbbb", lw=1, ls="--", zorder=0, label="reference")
    for (ox, oy, r) in obst:
        ax.add_patch(Circle((ox, oy), r, color="#555555", zorder=1))
        ax.add_patch(Circle((ox, oy), r + R_ROBOT, fill=False, ls=":", color="#555555", lw=0.8, zorder=1))

    trails, bodies, heads, links, stations = {}, {}, {}, {}, {}
    for k in names:
        trails[k], = ax.plot([], [], color=col[k], lw=1.2, alpha=0.7, zorder=2)
        bodies[k] = ax.add_patch(Circle((0, 0), R_ROBOT, color=col[k], alpha=0.9, zorder=4))
        heads[k], = ax.plot([], [], color="white", lw=1.6, zorder=5)
    for i in ids:
        links[i], = ax.plot([], [], color="#999999", lw=0.8, ls="-", zorder=3)
        stations[i], = ax.plot([], [], marker="x", ms=7, mew=1.5, color=col[f"robot{i}"], ls="", zorder=3)
    title = ax.set_title("", fontsize=11, loc="left")

    m = (t >= a.t0) & (t <= t1)
    for k in names:
        lab = "leader" if k == "leader" else f"F{k[5:]}"
        ae.plot(t[m], E[k][m], color=col[k], lw=1.1, label=lab)
    ae.set_yscale("symlog", linthresh=0.01)
    ae.set_xlim(a.t0, t1); ae.set_xlabel("t [s]"); ae.set_ylabel("tracking / formation error [m]")
    ae.axhline(0.20, color="#888888", lw=0.8, ls=":")
    ae.grid(alpha=0.25, lw=0.5)
    ae.legend(ncol=8, fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, handlelength=1.2)
    fig.text(0.62, 0.95, f"{tag}   ({ctrl.upper()}, {shape}/{topo}, N={n})", fontsize=10)
    cursor = ae.axvline(a.t0, color="#d00000", lw=1)

    def draw(f):
        j = idx[f]
        j0 = np.searchsorted(t, t[j] - a.trail)
        for k in names:
            trails[k].set_data(X[k][j0:j + 1], Y[k][j0:j + 1])
            bodies[k].center = (X[k][j], Y[k][j])
            heads[k].set_data([X[k][j], X[k][j] + 0.11 * math.cos(TH[k][j])],
                              [Y[k][j], Y[k][j] + 0.11 * math.sin(TH[k][j])])
        for r in table:
            i, p = r["id"], pname(r["parent"])
            sx, sy = station_pose((X[p][j], Y[p][j], TH[p][j]), r["d"], r["L"], r["side"])[:2]
            stations[i].set_data([sx], [sy])
            links[i].set_data([X[p][j], X[f"robot{i}"][j]], [Y[p][j], Y[f"robot{i}"][j]])
        dmin = min((math.hypot(X[u][j] - X[w][j], Y[u][j] - Y[w][j])
                    for ui, u in enumerate(names) for w in names[ui + 1:]), default=float("nan"))
        title.set_text(f"t = {t[j]:6.1f} s   x{a.speed:g}   min separation {dmin:.2f} m")
        cursor.set_xdata([t[j], t[j]])
        return []

    out = a.out or os.path.join(cell, f"{tag}.mp4")
    anim = FuncAnimation(fig, draw, frames=len(ftimes), blit=False)
    anim.save(out, writer=FFMpegWriter(fps=a.fps, bitrate=2500,
                                       extra_args=["-pix_fmt", "yuv420p", "-preset", "veryfast"]), dpi=a.dpi)
    print(f"wrote {out}  ({len(ftimes)} frames, {len(ftimes) / a.fps:.0f} s)")


if __name__ == "__main__":
    main()
