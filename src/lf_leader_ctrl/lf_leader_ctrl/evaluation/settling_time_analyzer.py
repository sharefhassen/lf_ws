#!/usr/bin/env python3
"""
settling_time_analyzer.py

Additional evaluation tool for the large-initial-error benchmark. Reads a
performance_logger CSV and reports, per follower, the time at which the
formation error first drops below a threshold AND remains below it for a
sustained window (default: 0.20 m held for 5 s), plus max / mean / RMS
formation error.

Does not modify or depend on performance_logger.py or performance_plotter.py.

Usage:
    python3 settling_time_analyzer.py <experiment.csv>
    python3 settling_time_analyzer.py <experiment.csv> --threshold 0.25 --hold 5.0
    python3 settling_time_analyzer.py            # uses newest CSV in results/
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd


MIN_TAIL_S = 30.0   # the final in-band stretch must last at least this long


def settling_time(t, err, threshold, hold):
    """
    Standard settling time: the time after which err stays below threshold
    for the REST of the run. That final stretch must last at least
    max(hold, MIN_TAIL_S) seconds, otherwise a late dip into the band (e.g. a
    biased or periodically disturbed follower) would be called settled.
    Returns (t_s, converged_bool).

    (Set B used "first time err stays below for `hold` s". That reports a
    run as settled even if the error leaves the band again, e.g. a follower
    with a steady-state bias hovering around the threshold.)
    """
    t = np.asarray(t, dtype=float)
    err = np.asarray(err, dtype=float)
    above = np.nonzero(~(err < threshold))[0]
    k = 0 if len(above) == 0 else above[-1] + 1      # first sample of the final in-band stretch
    if k >= len(t) or t[-1] - t[k] < max(hold, MIN_TAIL_S):
        return None, False
    return t[k], True


def first_entry_time(t, err, threshold, hold):
    """Set B definition: first t_s with err < threshold over [t_s, t_s + hold]."""
    t = np.asarray(t, dtype=float)
    below = np.asarray(err, dtype=float) < threshold
    start = None
    for i in range(len(t)):
        if below[i]:
            start = t[i] if start is None else start
            if t[i] - start >= hold:
                return start
        else:
            start = None
    return None

def follower_ids(df):
    """Follower indices present in the CSV (robot1_error, robot2_error, ...)."""
    ids = []
    for c in df.columns:
        if c.startswith("robot") and c.endswith("_error"):
            try:
                ids.append(int(c[len("robot"):-len("_error")]))
            except ValueError:
                pass
    return sorted(ids)


def analyze(csv_path, threshold=0.20, hold=5.0):
    df = pd.read_csv(csv_path)
    # Drop the leading rows logged before every robot's first odometry arrived
    # (the logger writes zeros until then, which deflates RMS/mean and fakes a 0 m separation).
    pose_cols = [c[:-2] for c in df.columns if c.endswith("_x") and not c.startswith("leader_desired")]
    have = np.ones(len(df), dtype=bool)
    for n in pose_cols:
        have &= (df[f"{n}_x"] != 0) | (df[f"{n}_y"] != 0)
    for i in follower_ids(df):                       # ...and every follower's first error message
        have &= df[f"robot{i}_error"] != 0
    if not have.any():
        print(f"No rows with odometry from every robot in {csv_path} (Gazebo not running?)", file=sys.stderr)
        sys.exit(1)
    df = df.iloc[int(np.argmax(have)):].reset_index(drop=True)
    t = df["time"] - df["time"].iloc[0]

    print("=" * 55)
    print("Settling Time Analysis")
    print("=" * 55)
    print()
    print(f"Experiment : {os.path.basename(csv_path)}")
    print(f"Duration   : {t.iloc[-1]:.2f} s")
    print(f"Criterion  : error < {threshold:.2f} m sustained for {hold:.1f} s")
    print()

    ids = follower_ids(df)
    summary = []
    for idx in ids:
        col = f"robot{idx}_error"
        err = df[col]
        t_s, ok = settling_time(t, err, threshold, hold)
        summary.append((idx, t_s if ok else None, float(np.sqrt(np.mean(err ** 2)))))

        print(f"Follower {idx}")
        print("-" * 30)
        if ok:
            print(f"  Settling Time        : {t_s:.2f} s (stays < {threshold:.2f} m to the end)")
        else:
            print(f"  Settling Time        : NOT SETTLED (not inside the {threshold:.2f} m band "
                  f"for the last {max(hold, MIN_TAIL_S):.0f} s)")
        t_first = first_entry_time(t, err, threshold, hold)
        print(f"  First entry (Set B)  : " + ("never" if t_first is None else f"{t_first:.2f} s"))
        print(f"  Initial Error        : {err.iloc[0]:.4f} m")
        tail = err[t >= t.iloc[-1] - 60.0]
        print(f"  Steady-state error   : {tail.mean():.4f} m (mean of last 60 s)")
        print(f"  Max Formation Error  : {err.max():.4f} m")
        print(f"  Mean Formation Error : {err.mean():.4f} m")
        print(f"  RMS Formation Error  : {np.sqrt(np.mean(err**2)):.4f} m")
        print(f"  Time below threshold : {100.0 * (err < threshold).mean():.1f} %")
        print()

    if len(ids) > 2:
        settled = [ts for _, ts, _ in summary if ts is not None]
        print(f"Formation ({len(ids)} followers)")
        print("-" * 30)
        if len(settled) == len(ids):
            print(f"  Formation settling   : {max(settled):.2f} s (slowest follower)")
        else:
            print(f"  Formation settling   : NOT REACHED "
                  f"({len(ids) - len(settled)} follower(s) never settled)")
        print(f"  Mean RMS error       : {np.mean([r for _, _, r in summary]):.4f} m")
        worst = max(summary, key=lambda z: z[2])
        print(f"  Worst follower (RMS) : robot{worst[0]} ({worst[2]:.4f} m)")
        print()

    # Safety baseline: minimum centre-to-centre distance between any two robots
    names = ["leader"] + [f"robot{i}" for i in ids]
    if all(f"{n}_x" in df.columns for n in names):
        valid = (df["leader_x"] != 0) | (df["leader_y"] != 0)
        best = (float("inf"), None)
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                d = np.hypot(df.loc[valid, f"{names[a]}_x"] - df.loc[valid, f"{names[b]}_x"],
                             df.loc[valid, f"{names[a]}_y"] - df.loc[valid, f"{names[b]}_y"])
                if len(d) and d.min() < best[0]:
                    best = (float(d.min()), (names[a], names[b]))
        if best[1] is not None:
            print("Inter-robot separation")
            print("-" * 30)
            print(f"  Min centre distance  : {best[0]:.3f} m ({best[1][0]}-{best[1][1]})")
            print()

    # Leader context: settling comparisons are only fair if the leader
    # behaved similarly across the runs being compared.
    if "leader_error" in df.columns:
        le = df["leader_error"]
        print("Leader (context for cross-run comparison)")
        print("-" * 30)
        print(f"  RMS Position Error   : {np.sqrt(np.mean(le**2)):.4f} m")
        if "leader_cmd_v" in df.columns:
            print(f"  Average Speed        : {df['leader_cmd_v'].mean():.4f} m/s")
        print()


def main():
    ap = argparse.ArgumentParser(description="Settling-time analysis for formation benchmarks")
    ap.add_argument("csv", nargs="?", help="performance_logger CSV (default: newest in results/)")
    ap.add_argument("--threshold", type=float, default=0.20, help="settling threshold, m")
    ap.add_argument("--hold", type=float, default=5.0, help="sustained hold time, s")
    args = ap.parse_args()

    csv_path = args.csv
    if csv_path is None:
        candidates = sorted(glob.glob("results/experiment_*.csv"))
        if not candidates:
            print("No CSV given and none found in results/", file=sys.stderr)
            sys.exit(1)
        csv_path = candidates[-1]
        print(f"(no file given, using newest: {csv_path})\n")

    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}", file=sys.stderr)
        sys.exit(1)

    analyze(csv_path, args.threshold, args.hold)


if __name__ == "__main__":
    main()
