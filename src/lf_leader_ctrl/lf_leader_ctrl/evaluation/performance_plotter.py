#!/usr/bin/env python3
"""
performance_plotter.py -- plots + text summary for a performance_logger CSV (any N).

    ros2 run lf_leader_ctrl performance_plotter results/experiment_X.csv
    ros2 run lf_leader_ctrl performance_plotter results/experiment_X.csv \
        --world /tmp/lf_circle_4.5_path.world --save results/frozen/.../plots

--world   draw obstacles from that SDF world (default: the Set B formation_world)
--save    write PNGs into the folder instead of opening windows

Followers are detected from the robot{i}_* columns, so Set B (2 followers)
and N-agent CSVs both work.
"""
import argparse
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.patches import Circle

SET_B_OBSTACLES = [(1.6, 1.2, 0.15), (-2.2, 1.5, 0.15), (-1.6, -1.2, 0.15), (2.2, -1.5, 0.15)]


def follower_ids(df):
    ids = []
    for c in df.columns:
        if c.startswith("robot") and c.endswith("_error"):
            try:
                ids.append(int(c[len("robot"):-len("_error")]))
            except ValueError:
                pass
    return sorted(ids)


def load_obstacles(world_file):
    """Static cylinders (x, y, r) from an SDF world."""
    if not world_file:
        return SET_B_OBSTACLES
    obs = []
    for model in ET.parse(world_file).getroot().iter("model"):
        pose, radius = model.find("pose"), model.find(".//cylinder/radius")
        if pose is None or radius is None:
            continue
        x, y = [float(v) for v in pose.text.split()[:2]]
        obs.append((x, y, float(radius.text)))
    return obs


def plot_trajectory(plt, df, ids, obstacles):
    fig, ax = plt.subplots(figsize=(8, 8))
    valid = (df["leader_x"] != 0) | (df["leader_y"] != 0)
    d = df[valid]
    ax.plot(d["leader_desired_x"], d["leader_desired_y"], "k--", lw=1, label="Leader reference")
    ax.plot(d["leader_x"], d["leader_y"], lw=2, label="Leader")
    for i in ids:
        fi = d[(d[f"robot{i}_x"] != 0) | (d[f"robot{i}_y"] != 0)]   # drop rows before first odom
        ax.plot(fi[f"robot{i}_x"], fi[f"robot{i}_y"], lw=1.5, label=f"Follower {i}")
        if len(fi):
            ax.plot(fi[f"robot{i}_x"].iloc[0], fi[f"robot{i}_y"].iloc[0], "o", ms=5, color="gray")
    ax.plot(d["leader_x"].iloc[0], d["leader_y"].iloc[0], "o", ms=7, color="black", label="Start")
    for x, y, r in obstacles:
        ax.add_patch(Circle((x, y), r, facecolor="gray", edgecolor="black", alpha=0.6))
    ax.set_aspect("equal")
    ax.set_title("Trajectories")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(True)
    ax.legend(fontsize=8, ncol=2 if len(ids) > 4 else 1)
    fig.tight_layout()
    return fig, "trajectory"


def plot_tracking_error(plt, df):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df["time"], df["leader_error"], lw=2, label="Distance error (m)")
    ax.plot(df["time"], df["leader_heading_error"], lw=2, label="Heading error (rad)")
    ax.set_title("Leader tracking error")
    ax.set_xlabel("Time (s)")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    return fig, "leader_error"


def plot_formation_error(plt, df, ids, threshold):
    fig, ax = plt.subplots(figsize=(10, 4))
    for i in ids:
        ax.plot(df["time"], df[f"robot{i}_error"], lw=1.5, label=f"Follower {i}")
    ax.axhline(threshold, color="k", ls="--", lw=1, label=f"Settling threshold {threshold:.2f} m")
    ax.set_title("Formation error")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Error (m)")
    ax.grid(True)
    ax.legend(fontsize=8, ncol=2 if len(ids) > 4 else 1)
    fig.tight_layout()
    return fig, "formation_error"


def plot_velocity(plt, df, ids):
    fig, axs = plt.subplots(len(ids) + 1, 1, figsize=(10, 2.2 * (len(ids) + 1)), sharex=True)
    rows = [("leader", "Leader")] + [(f"robot{i}", f"Follower {i}") for i in ids]
    for ax, (key, name) in zip(np.atleast_1d(axs), rows):
        ax.plot(df["time"], df[f"{key}_v"], lw=1.5, label="measured")
        ax.plot(df["time"], df[f"{key}_cmd_v"], lw=1, ls="--", label="command")
        ax.set_ylabel(f"{name}\nv (m/s)")
        ax.grid(True)
    np.atleast_1d(axs)[0].legend(fontsize=8)
    np.atleast_1d(axs)[-1].set_xlabel("Time (s)")
    fig.suptitle("Linear velocity")
    fig.tight_layout()
    return fig, "velocity"


def plot_apf(plt, df, ids):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df["time"], df["apf_dmin"], lw=2, label="Leader")
    for i in ids:
        col = f"robot{i}_apf_dmin"
        if col in df.columns:
            ax.plot(df["time"], df[col], lw=1, label=f"Follower {i}")
    ax.axhline(0.50, color="magenta", ls="--", lw=1.5, label="Leader d_safe")
    ax.axhline(0.90, color="blue", ls="--", lw=1.5, label="Influence radius d0")
    ax.set_title("Closest LiDAR return (APF)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Distance (m)")
    ax.grid(True)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig, "apf"


def save_summary(df, ids, csv_file, obstacles):
    report_file = Path(csv_file).with_suffix(".txt")
    valid = (df["leader_x"] != 0) | (df["leader_y"] != 0)
    d = df[valid]
    lines = ["=" * 55, "Formation Performance Report", "=" * 55, "",
             f"Experiment : {Path(csv_file).name}",
             f"Duration   : {df['time'].iloc[-1]:.2f} s",
             f"Followers  : {len(ids)}", "",
             "Leader", "-" * 30,
             f"RMS Position Error : {np.sqrt(np.mean(df['leader_error'] ** 2)):.4f} m",
             f"Max Position Error : {df['leader_error'].max():.4f} m",
             f"RMS Heading Error  : {np.sqrt(np.mean(df['leader_heading_error'] ** 2)):.4f} rad",
             f"Average Speed      : {df['leader_v'].mean():.4f} m/s", "",
             "Followers", "-" * 30]
    for i in ids:
        e = df[f"robot{i}_error"]
        lines += [f"Follower {i}",
                  f"  RMS Formation Error : {np.sqrt(np.mean(e ** 2)):.4f} m",
                  f"  Max Formation Error : {e.max():.4f} m"]
    # geometric clearances from logged positions (sensor-independent safety metrics)
    names = ["leader"] + [f"robot{i}" for i in ids]
    r_robot = 0.105
    obs_clear = min((np.hypot(d[f"{n}_x"] - ox, d[f"{n}_y"] - oy).min() - r - r_robot
                     for n in names for ox, oy, r in obstacles), default=float("nan"))
    pair = min((np.hypot(d[f"{a}_x"] - d[f"{b}_x"], d[f"{a}_y"] - d[f"{b}_y"]).min()
                for k, a in enumerate(names) for b in names[k + 1:]), default=float("nan"))
    apf = df["apf_dmin"][df["apf_dmin"] > 0.0]
    lines += ["", "Safety", "-" * 30,
              f"Min obstacle clearance (surface-to-surface) : {obs_clear:.4f} m",
              f"Min inter-robot centre distance             : {pair:.4f} m",
              f"Leader min LiDAR return                     : "
              f"{(apf.min() if len(apf) else float('nan')):.4f} m"]
    report_file.write_text("\n".join(lines) + "\n")
    print(f"Summary saved to {report_file}")


def main():
    ap = argparse.ArgumentParser(description="Plot formation experiment results (any number of followers).")
    ap.add_argument("csv_file")
    ap.add_argument("--world", default=None, help="SDF world to draw obstacles from")
    ap.add_argument("--save", default=None, help="folder to save PNGs into (no windows)")
    ap.add_argument("--threshold", type=float, default=0.20)
    args = ap.parse_args()

    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not os.path.exists(args.csv_file):
        raise FileNotFoundError(args.csv_file)
    df = pd.read_csv(args.csv_file)
    df["time"] = df["time"] - df["time"].iloc[0]
    ids = follower_ids(df)
    obstacles = load_obstacles(args.world)

    figs = [plot_trajectory(plt, df, ids, obstacles),
            plot_tracking_error(plt, df),
            plot_formation_error(plt, df, ids, args.threshold),
            plot_velocity(plt, df, ids),
            plot_apf(plt, df, ids)]
    save_summary(df, ids, args.csv_file, obstacles)

    if args.save:
        os.makedirs(args.save, exist_ok=True)
        for fig, name in figs:
            fig.savefig(os.path.join(args.save, f"{name}.png"), dpi=150)
        print(f"Plots saved to {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
