"""Score 300 s formation_n CSVs for V/4, circle R=4.5, s0=0, obstacles=path.

Passage means every robot crossed a cylinder's angular position. Report
sampled clearance separately, using sim.py's circular footprint approximation.
"""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "lf_leader_ctrl"))
from lf_leader_ctrl.common.benchmark import OBSTACLE_PRESETS, obstacles_on_path


def summarize(path):
    data = np.atleast_1d(np.genfromtxt(str(path), delimiter=",", names=True))
    robots = ["leader", "robot1", "robot2", "robot3", "robot4"]
    xy = np.stack([np.column_stack((data[r + "_x"], data[r + "_y"])) for r in robots])
    errors = np.stack([data[r + "_error"] for r in robots[1:]])
    # The logger writes zero positions during startup before all odometry arrives.
    ready = np.all(np.any(xy != 0.0, axis=2), axis=0)
    if not ready.any():
        raise ValueError("No complete odometry samples")
    start = np.argmax(ready)
    xy, errors = xy[:, start:], errors[:, start:]
    t = data["time"][start:] - data["time"][start]
    if not all(np.isfinite(a).all() for a in (t, xy, errors)) or np.any(np.diff(t) < 0):
        raise ValueError("Invalid samples or clock reset")
    if t[-1] < 299:
        raise ValueError(f"Short run ({t[-1]:.1f} s of 300 s)")
    phase = np.unwrap(np.arctan2(xy[:, :, 1], xy[:, :, 0]), axis=1)
    obstacles = obstacles_on_path("circle", 4.5, OBSTACLE_PRESETS["path"])
    clearance = np.inf
    passed = 0
    last = 0.0
    for x, y, radius in obstacles:
        # Match the millimetre coordinates written to the Gazebo world.
        center = np.round([x, y], 3)
        dist = np.linalg.norm(xy - center, axis=2)
        clearance = min(clearance, dist.min() - radius - 0.105)
        crossed = phase > np.mod(np.arctan2(y, x), 2 * np.pi)
        if crossed.any(axis=1).all():
            passed += 1
            last = max(last, t[crossed.argmax(axis=1)].max())
    separation = min(np.linalg.norm(a - b, axis=1).min() for a, b in combinations(xy, 2))
    rms = np.sqrt(np.mean(errors[:, t > 60] ** 2, axis=1)).mean()
    finish = f"{last:.1f} s" if passed == len(obstacles) else "incomplete"
    print(f"{path.name}  passed {passed}/{len(obstacles)}  last crossing {finish}  "
          f"obstacle clearance {clearance:.3f} m  robot centers {separation:.3f} m  "
          f"mean late RMS {rms:.3f} m")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python3 tools/sim_check/check_v_passage.py results/*.csv")
    failed = False
    for arg in sys.argv[1:]:
        try:
            summarize(Path(arg))
        except (OSError, ValueError) as exc:
            print(f"{arg}: {exc}", file=sys.stderr)
            failed = True
    sys.exit(int(failed))
