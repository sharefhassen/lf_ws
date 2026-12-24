"""Score formation_n CSVs: obstacle passage, clearance, spacing and late RMS.

Works for any shape, N, trajectory (circle | bernoulli | gerono) and obstacle preset
(path | lanes | offset | none). The layout is read from the file name tag written by
tools/record_set.sh (<ctrl>_<traj>_<shape>_<obst>_<layer>_N<n>) or given explicitly:

    python3 tools/sim_check/check_v_passage.py results/*.csv
    python3 tools/sim_check/check_v_passage.py --curve bernoulli --size 13 --obstacles lanes results/x.csv

Passage = every robot's progress along the path (nearest path phase, tracked continuously so
the lemniscate crossing does not confuse it) went past the obstacle's phase. Clearance uses a
circular footprint (robot radius 0.105 m).
"""
from itertools import combinations
from pathlib import Path
import argparse
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "lf_leader_ctrl"))
from lf_leader_ctrl.common.benchmark import (CURVES, OBSTACLE_PRESETS, obstacle_placements,  # noqa: E402
                                             obstacles_on_path)

SIZES = {"circle": 4.5, "bernoulli": 13.0, "gerono": 3.6}
R_ROBOT = 0.105


def layout_from_name(name):
    curve = next((c for c in SIZES if f"_{c}_" in name), "circle")
    obst = next((o for o in ("path", "lanes", "offset", "none") if f"_{o}_" in name), "path")
    return curve, obst


def track_phase(xy, s_grid, P):
    """Unwrapped path phase of one robot's trajectory, by local nearest-point tracking."""
    n = len(s_grid)
    k = int(np.argmin(np.hypot(P[:, 0] - xy[0, 0], P[:, 1] - xy[0, 1])))
    out = np.empty(len(xy))
    turns, prev = 0, k
    w = max(5, n // 40)
    for i, (x, y) in enumerate(xy):
        idx = (np.arange(prev - w, prev + w + 1)) % n
        j = idx[int(np.argmin(np.hypot(P[idx, 0] - x, P[idx, 1] - y)))]
        if j - prev < -n // 2:
            turns += 1
        elif j - prev > n // 2:
            turns -= 1
        prev = j
        out[i] = s_grid[j] + 2 * np.pi * turns
    return out


def summarize(path, curve=None, size=None, preset=None):
    data = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))
    c0, o0 = layout_from_name(path.name)
    curve, preset = curve or c0, preset or o0
    size = size or SIZES[curve]
    robots = ["leader"] + sorted({m.group(1) for m in (re.match(r"(robot\d+)_x$", c) for c in data.dtype.names) if m},
                                 key=lambda r: int(r[5:]))
    xy = np.stack([np.column_stack((data[r + "_x"], data[r + "_y"])) for r in robots])
    errors = np.stack([data[r + "_error"] for r in robots[1:]])
    ready = np.all(np.any(xy != 0.0, axis=2), axis=0)   # logger writes zeros before odometry
    if not ready.any():
        raise ValueError("No complete odometry samples")
    start = np.argmax(ready)
    xy, errors = xy[:, start:], errors[:, start:]
    t = data["time"][start:] - data["time"][start]
    if not all(np.isfinite(a).all() for a in (t, xy, errors)) or np.any(np.diff(t) < 0):
        raise ValueError("Invalid samples or clock reset")

    placements = obstacle_placements(preset, curve) if preset in OBSTACLE_PRESETS else []
    obstacles = obstacles_on_path(curve, size, placements)
    f = CURVES[curve](size)
    s_grid = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
    P = np.array([f(s)[:2] for s in s_grid])
    phase = np.stack([track_phase(r, s_grid, P) for r in xy])
    phase -= phase[:, :1] - np.mod(phase[:, :1], 2 * np.pi)          # start inside [0, 2pi)

    clearance, passed, last = np.inf, 0, 0.0
    for (x, y, radius), (s_obs, _) in zip(obstacles, placements):
        center = np.round([x, y], 3)                                  # as written to the world
        dist = np.linalg.norm(xy - center, axis=2)
        clearance = min(clearance, dist.min() - radius - R_ROBOT)
        target = s_obs % (2 * np.pi)
        target = np.where(target < phase[:, 0], target + 2 * np.pi, target)
        crossed = phase > target[:, None]
        if crossed.any(axis=1).all():
            passed += 1
            last = max(last, t[crossed.argmax(axis=1)].max())
    separation = min(np.linalg.norm(a - b, axis=1).min() for a, b in combinations(xy, 2))
    late = t > 60
    rms_each = np.sqrt(np.mean(errors[:, late] ** 2, axis=1))
    finish = f"{last:.1f} s" if obstacles and passed == len(obstacles) else ("-" if not obstacles else "incomplete")
    clr = f"{clearance:.3f} m" if obstacles else "-"
    print(f"{path.name}  [{curve} a={size:g} {preset}, N={len(robots) - 1}, {t[-1]:.0f} s]  "
          f"passed {passed}/{len(obstacles)}  last crossing {finish}  obstacle clearance {clr}  "
          f"robot centers {separation:.3f} m  late RMS mean {rms_each.mean():.3f} / worst {rms_each.max():.3f} m")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--curve", choices=list(SIZES))
    ap.add_argument("--size", type=float)
    ap.add_argument("--obstacles")
    args = ap.parse_args()
    failed = False
    for arg in args.csv:
        try:
            summarize(Path(arg), args.curve, args.size, args.obstacles)
        except (OSError, ValueError, KeyError) as exc:
            print(f"{arg}: {exc}", file=sys.stderr)
            failed = True
    sys.exit(int(failed))
