"""
sim.py -- kinematic integration test for lf_leader_ctrl without ROS/Gazebo.

Runs formation_n.launch.py's _setup() (with launch/ROS stubbed) to get the exact
node parameters and spawn poses, instantiates the REAL FormationLeader and
VShapeFollower node classes, and closes the loop with unicycle kinematics plus a
ray-cast 360-beam LiDAR (obstacle cylinders + other robots).

usage: python3 sim.py key=value ...   (same keys as the launch arguments, plus T=<seconds>)
"""
import json
import math
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_SRC = os.environ.get("LF_PKG", os.path.normpath(os.path.join(HERE, "..", "..", "src", "lf_leader_ctrl")))
sys.path.insert(0, HERE)
sys.path.insert(0, PKG_SRC)

import fakeros  # noqa: E402

fakeros.install()

# fake share dir: TB3 model sdf + package worlds/launch
SHARE = tempfile.mkdtemp(prefix="lfshare_")
os.makedirs(os.path.join(SHARE, "models", "turtlebot3_burger"))
with open(os.path.join(SHARE, "models", "turtlebot3_burger", "model.sdf"), "w") as f:
    f.write("<sdf><!-- <namespace>/tb3</namespace> --><robot_base_frame>base_footprint</robot_base_frame></sdf>")
shutil.copytree(os.path.join(PKG_SRC, "worlds"), os.path.join(SHARE, "worlds"))
shutil.copytree(os.path.join(PKG_SRC, "launch"), os.path.join(SHARE, "launch"))
LC = fakeros.install_launch(SHARE)

import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("formation_n", os.path.join(PKG_SRC, "launch", "formation_n.launch.py"))
launch_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch_mod)

from lf_leader_ctrl.leaders.formation_leader import FormationLeader  # noqa: E402
from lf_leader_ctrl.followers.vshape_follower import VShapeFollower  # noqa: E402
from lf_leader_ctrl.evaluation.performance_plotter import load_obstacles  # noqa: E402

R_ROBOT_LIDAR = 0.08     # robot body radius seen at LiDAR height
R_ROBOT = 0.105          # footprint radius for clearance metrics


def run_launch(overrides):
    vals = dict(launch_mod.ARGS)
    vals.update({k: str(v) for k, v in overrides.items() if k in vals})
    LC.values = vals
    actions = launch_mod._setup(None)
    out = {"logs": [], "spawns": {}, "nodes": [], "world": None}
    for a in actions:
        if a.kind == "log":
            out["logs"].append(a.kw["msg"])
        elif a.kind == "include":
            out["world"] = a.kw["args"].get("world")
        elif a.kind == "group":
            for sub in a.kw["actions"]:
                if sub.kind == "node" and sub.kw.get("executable") == "spawn_entity.py":
                    args = sub.kw["arguments"]
                    g = lambda k: args[args.index(k) + 1]  # noqa: E731
                    out["spawns"][g("-entity")] = (float(g("-x")), float(g("-y")), float(g("-Y")))
        elif a.kind == "timer":
            out["nodes"] = [n.kw for n in a.kw["actions"]]
    return out


def lidar(px, py, pth, circles, n=360, rmin=0.12, rmax=3.5):
    ang = pth + np.arange(n) * (2 * np.pi / n)
    dx, dy = np.cos(ang), np.sin(ang)
    ranges = np.full(n, np.inf)
    for cx, cy, r in circles:
        ox, oy = px - cx, py - cy
        b = ox * dx + oy * dy
        c = ox * ox + oy * oy - r * r
        disc = b * b - c
        hit = disc >= 0
        t = -b - np.sqrt(np.where(hit, disc, 0))
        ok = hit & (t > 0)
        ranges = np.where(ok & (t < ranges), t, ranges)
    ranges[(ranges < rmin) | (ranges > rmax)] = np.inf
    return ranges


# Actuator model (Gazebo TurtleBot3 is NOT ideal: the measured turn rate lags the command by
# ~0.5-0.8 s, step 2026-12-11). plant="ideal" reproduces the earlier stand-in exactly.
PLANTS = {
    "ideal":  dict(tau=0.0,  delay=0.0,  wdot=1e9, vdot=1e9),
    "gazebo": dict(tau=0.04, delay=0.10, wdot=1e9, vdot=1.0),   # measured, step test 2026-12-11
    "gazebo_x1.5": dict(tau=0.06, delay=0.15, wdot=1e9, vdot=1.0),  # stability-margin check
}
for _who in ("leader", "robot_1", "robot_2"):                 # +0.6 s on one robot = 0.7 s total (Phase 1 outliers)
    PLANTS[f"gazebo_lag07_{_who}"] = dict(PLANTS["gazebo"], extra_delay={_who: 0.6})


def simulate(overrides, T=300.0, dt=0.05, verbose=True, plant="ideal", noise=(0.0, 0.0), seed=0,
             follower_params=None, leader_params=None, kicks=None, hook=None, actuator=None):
    """kicks: list of (t, robot_id, dtheta) heading disturbances (a bump / wheel slip)."""
    """noise = (sigma_xy [m], sigma_yaw [rad]) white noise on published odometry poses.
    hook(k, t, ctx): called every step after the controllers ran (Phase 2 fault studies);
        ctx holds nodes, names, ids, pose, act, cmd, dead (bodies whose controller is not
        stepped), launch output L and rec. The hook may replace entries of ctx["nodes"].
    actuator(body, t, vc, wc) -> (vc, wc): applied to the delayed command (actuator faults)."""
    rng = np.random.default_rng(seed)
    fakeros.Bus.reset()
    fakeros.Clock.t_ns = 0
    L = run_launch(overrides)
    obstacles = load_obstacles(L["world"])

    nodes, ids = {}, []
    for kw in L["nodes"]:
        params = {}
        for p in kw.get("parameters", []):
            params.update(p)
        if kw["executable"] == "formation_leader":
            params.update(leader_params or {})                 # also before construction (filters read
        elif kw["executable"] == "vshape_follower":            # their params in __init__)
            params.update(follower_params or {})
        fakeros.Node.pending_params = params
        if kw["executable"] == "formation_leader":
            nodes[0] = FormationLeader()
            for k, v in (leader_params or {}).items():
                nodes[0]._params[k] = fakeros.Param(v)
        elif kw["executable"] == "vshape_follower":
            i = params["robot_id"]
            nodes[i] = VShapeFollower()
            for k, v in (follower_params or {}).items():      # post-construction overrides
                nodes[i]._params[k] = fakeros.Param(v)
            ids.append(i)
    fakeros.Node.pending_params = {}
    names = {0: "leader", **{i: f"robot_{i}" for i in ids}}
    pose = {i: list(L["spawns"][names[i]]) for i in names}
    cmd = {i: (0.0, 0.0) for i in names}
    for i in names:
        fakeros.Bus.subs.setdefault(f"/{names[i]}/cmd_vel", []).append(
            lambda m, i=i: cmd.__setitem__(i, (float(m.linear.x), float(m.angular.z))))
    ferr = {i: float("nan") for i in ids}
    for i in ids:
        fakeros.Bus.subs.setdefault(f"/lf_follower_{i}/formation_error", []).append(
            lambda m, i=i: ferr.__setitem__(i, float(m.data)))
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import LaserScan

    rec = {"t": [], "pose": {i: [] for i in names}, "err": {i: [] for i in ids}, "v": {i: [] for i in names},
           "w": {i: [] for i in names}, "w_meas": {i: [] for i in names}}
    P = PLANTS[plant]
    nd = int(round(P["delay"] / dt))
    extra = P.get("extra_delay", {})                          # {robot_name: extra seconds} (fault study)
    hist = {i: [(0.0, 0.0)] * (nd + int(round(extra.get(names[i], 0.0) / dt))) for i in names}
    act = {i: [0.0, 0.0] for i in names}                    # actual (v, w)
    steps = int(T / dt)
    ctx = {"nodes": nodes, "names": names, "ids": ids, "pose": pose, "act": act, "cmd": cmd,
           "dead": set(), "L": L, "rec": rec, "ferr": ferr, "dt": dt, "obstacles": obstacles}
    for k in range(steps):
        fakeros.Clock.t_ns = int(k * dt * 1e9)
        for i in names:
            x, y, th = pose[i]
            if noise[0] > 0 or noise[1] > 0:
                x, y, th = (x + rng.normal(0, noise[0]), y + rng.normal(0, noise[0]),
                            th + rng.normal(0, noise[1]))
            m = Odometry()
            m.header.stamp = fakeros.Clock().now().to_msg()
            m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z = x, y, 0.0
            m.pose.pose.orientation.x = m.pose.pose.orientation.y = 0.0
            m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(th / 2), math.cos(th / 2)
            m.twist.twist.linear.x, m.twist.twist.angular.z = act[i]
            fakeros.Publisher(f"/{names[i]}/odom").publish(m)
        if k % 4 == 0:   # TB3 LiDAR at 5 Hz
            for i in names:
                others = [(pose[j][0], pose[j][1], R_ROBOT_LIDAR) for j in names if j != i]
                s = LaserScan()
                s.angle_min, s.angle_increment = 0.0, 2 * math.pi / 360
                s.range_min, s.range_max = 0.12, 3.5
                s.ranges = list(lidar(pose[i][0], pose[i][1], pose[i][2], obstacles + others))
                fakeros.Publisher(f"/{names[i]}/scan").publish(s)
        for i in names:
            if i not in ctx["dead"]:
                nodes[i].step()
        if hook is not None:
            hook(k, k * dt, ctx)
        for (tk, rid, dth) in (kicks or []):
            if abs(k * dt - tk) < dt / 2 and rid in pose:
                pose[rid][2] = (pose[rid][2] + dth + math.pi) % (2 * math.pi) - math.pi
        for i in names:
            hist[i].append(cmd[i])
            vc, wc = hist[i].pop(0)                          # delayed command
            if actuator is not None:
                vc, wc = actuator(i, k * dt, vc, wc)
            v, w = act[i]
            a = 1.0 if P["tau"] <= 0 else dt / (P["tau"] + dt)  # first-order lag
            dv = max(-P["vdot"] * dt, min(P["vdot"] * dt, a * (vc - v)))
            dw = max(-P["wdot"] * dt, min(P["wdot"] * dt, a * (wc - w)))
            act[i] = [v + dv, w + dw]
            v, w = act[i]
            x, y, th = pose[i]
            pose[i] = [x + v * math.cos(th) * dt, y + v * math.sin(th) * dt,
                       (th + w * dt + math.pi) % (2 * math.pi) - math.pi]
        rec["t"].append(k * dt)
        for i in names:
            rec["pose"][i].append(tuple(pose[i]))
            rec["v"][i].append(cmd[i][0])
            rec["w"][i].append(cmd[i][1])
            rec["w_meas"][i].append(act[i][1])
        for i in ids:
            rec["err"][i].append(ferr[i])
    res = metrics(rec, ids, names, obstacles)
    res["launch_log"] = L["logs"]
    if verbose:
        print("\n".join(L["logs"]))
        print(json.dumps({k: v for k, v in res.items() if k != "launch_log"}, indent=1))
    return res, rec, obstacles


def settling(t, e, thr=0.20, hold=5.0):
    t, e = np.asarray(t), np.asarray(e)
    below = np.nan_to_num(e, nan=9) < thr
    start = None
    for k in range(len(t)):
        if below[k]:
            start = t[k] if start is None else start
            if t[k] - start >= hold and below[k:].mean() > 0.95:
                return round(float(start), 1)
        else:
            start = None
    return None


def metrics(rec, ids, names, obstacles):
    t = np.asarray(rec["t"])
    late = t > min(60.0, t[-1] / 3.0)       # skip the initial transient
    out = {"followers": {}}
    for i in ids:
        e = np.nan_to_num(np.asarray(rec["err"][i]), nan=0.0)
        v = np.asarray(rec["v"][i])
        out["followers"][i] = {"settling_s": settling(t, rec["err"][i]),
                               "rms_late": round(float(np.sqrt(np.mean(e[late] ** 2))), 3),
                               "max_late": round(float(e[late].max()), 3),
                               "stopped_frac": round(float((v < 1e-3)[late].mean()), 3)}
    P = {i: np.asarray(rec["pose"][i]) for i in names}
    pair = min((float(np.min(np.hypot(*(P[a][:, :2] - P[b][:, :2]).T))), (a, b))
               for a in names for b in names if a < b) if len(names) > 1 else (None, None)
    obs = min((float(np.min(np.hypot(P[i][:, 0] - ox, P[i][:, 1] - oy))) - r - R_ROBOT, i)
              for i in names for ox, oy, r in obstacles) if obstacles else (None, None)
    rms = [f["rms_late"] for f in out["followers"].values()]
    out["formation"] = {"mean_rms_late": round(float(np.mean(rms)), 3),
                        "all_settled": all(f["settling_s"] is not None for f in out["followers"].values()),
                        "min_inter_robot_m": round(pair[0], 3), "closest_pair": pair[1],
                        "min_obstacle_clearance_m": None if obs[0] is None else round(obs[0], 3)}
    return out


if __name__ == "__main__":
    kv = dict(a.split("=", 1) for a in sys.argv[1:])
    T = float(kv.pop("T", 300))
    simulate(kv, T=T, plant=kv.pop("plant", "ideal"))
