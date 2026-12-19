"""
sim_faults.py -- Phase 2 (robot / leader failure) on the ROS-free stand-in.

Faults are injected by rank (resolved to a body at the fault time), detected from
messages only (heartbeat = each controller's actual_pose; residual = command vs
measured twist), and handled by a role policy from lf_leader_ctrl.common.roles.
Role changes restart the affected controller nodes with their new parameters
(parent, station, topics), as a role-switch would on the robots.

Fault kinds
  stop    fail-stop: controller dies, robot stops (cmd = 0)
  silent  controller dies, robot keeps its last command (Gazebo diff-drive behaviour)
  act     actuator degradation: applied command = lam * command, controller alive

usage
  python3 sim_faults.py shape=v n_followers=4 controller_type=ptsmc policy=succession \
      faults=stop@60:0 T=200            # rank 0 (leader) fails at t = 60 s
  faults: comma list of kind@time:rank[:lam], e.g. stop@60:2,stop@120:1,stop@180:0
"""
import json
import math
import re
import sys

import numpy as np

import sim
import fakeros
from lf_leader_ctrl.common import roles as R
from lf_leader_ctrl.common.fault_detect import HeartbeatMonitor, ResidualMonitor
from lf_leader_ctrl.common.formation import station_pose
from lf_leader_ctrl.followers.vshape_follower import VShapeFollower
from lf_leader_ctrl.leaders.formation_leader import FormationLeader

R_CONTACT = 2 * sim.R_ROBOT          # 0.21 m centre distance


def parse_faults(spec):
    out = []
    for item in [s for s in str(spec).split(",") if s.strip()]:
        kind, rest = item.split("@")
        parts = rest.split(":")
        out.append({"kind": kind.strip(), "t": float(parts[0]), "rank": int(parts[1]),
                    "lam": float(parts[2]) if len(parts) > 2 else 0.4})
    return sorted(out, key=lambda f: f["t"])


class FaultManager:
    def __init__(self, faults, policy="succession", hb_timeout=0.5, detect=True, t_settle_hold=30.0,
                 degraded_action="retire"):
        assert policy in R.POLICIES, policy
        self.faults, self.policy, self.detect = [dict(f) for f in faults], policy, detect
        self.hb_timeout = hb_timeout
        self.events = []                     # (t, what, body, detail)
        self.lam = {}                        # body -> actuator factor
        self.stopped = set()                 # bodies forced to cmd = 0
        self.failed, self.degraded = set(), set()
        self.ready = False
        self.trace = {"t": [], "err_max": [], "err_mean": [], "sep": [], "n_alive": []}
        self.hold = t_settle_hold
        # degraded robot: "retire" = stop it and remove it from the formation (it cannot keep
        # the formation speed); "demote" = keep it, at the tail
        self.degraded_action = degraded_action
        self.retired = set()

    # ------------------------------------------------------------ set-up
    def _setup(self, ctx):
        L, names = ctx["L"], ctx["names"]
        m = re.search(r"\] (\w+)/(\w+) N=(\d+) spacing=([\d.]+)", "\n".join(L["logs"]))
        self.shape, self.topology, self.spacing = m.group(1), m.group(2), float(m.group(4))
        self.ranks = [0] + sorted(ctx["ids"])
        self.base = {}
        for kw in L["nodes"]:
            p = {}
            for d in kw.get("parameters", []):
                p.update(d)
            if kw["executable"] == "formation_leader":
                self.base["leader"] = p
            elif kw["executable"] == "vshape_follower":
                self.base["follower"] = p
        self.leader_body, self.role = R.roles_from_ranks(self.ranks, self.shape, self.spacing, self.topology)
        bodies = list(names)
        self.hb = HeartbeatMonitor(bodies, self.hb_timeout)
        self.res = ResidualMonitor(bodies)
        for b in bodies:
            fakeros.Bus.subs.setdefault(f"/lf_follower_{b}/actual_pose", []).append(
                lambda msg, b=b: self.hb.beat(b, self._t))
        fakeros.Bus.subs.setdefault("/lf_leader/actual_pose", []).append(
            lambda msg: self.hb.beat(self.leader_body, self._t))
        self.ready = True

    # ------------------------------------------------------------ node (re)builds
    def _topic(self, body, what):
        return f"/{self._names[body]}/{what}"

    def _role_topics(self, parent_body):
        if parent_body == self.leader_body:
            return "/lf_leader/actual_pose", "/lf_leader/ref_twist"
        return f"/lf_follower_{parent_body}/actual_pose", f"/lf_follower_{parent_body}/ref_twist"

    def _build_follower(self, ctx, b, role):
        pose_t, ref_t = self._role_topics(role["parent_body"])
        p = dict(self.base["follower"])
        p.update({"robot_id": b, "odom_topic": self._topic(b, "odom"), "cmd_topic": self._topic(b, "cmd_vel"),
                  "scan_topic": self._topic(b, "scan"), "debug_prefix": f"/lf_follower_{b}",
                  "leader_pose_topic": pose_t, "leader_ref_topic": ref_t,
                  "leader_cmd_topic": self._topic(role["parent_body"], "cmd_vel"),
                  "offset_d": float(role["d"]), "offset_L": float(role["L"]), "side": float(role["side"])})
        fakeros.Node.pending_params = p
        ctx["nodes"][b]._alive = False
        ctx["nodes"][b] = VShapeFollower()
        fakeros.Node.pending_params = {}

    def _build_leader(self, ctx, b):
        p = dict(self.base["leader"])
        p.update({"odom_topic": self._topic(b, "odom"), "cmd_topic": self._topic(b, "cmd_vel"),
                  "scan_topic": self._topic(b, "scan")})
        fakeros.Node.pending_params = p
        ctx["nodes"][b]._alive = False
        node = FormationLeader()
        fakeros.Node.pending_params = {}
        x, y = ctx["pose"][b][:2]                      # take over at the nearest point of the path
        ss = np.linspace(-math.pi, math.pi, 721)
        node.s = float(min(ss, key=lambda s: (node._lemniscate_xy(s)[0] - x) ** 2 + (node._lemniscate_xy(s)[1] - y) ** 2))
        ctx["nodes"][b] = node

    def _apply_ranks(self, ctx, t, new_ranks, why):
        old_leader, old_role = self.leader_body, dict(self.role)
        self.ranks = new_ranks
        self.leader_body, self.role = R.roles_from_ranks(new_ranks, self.shape, self.spacing, self.topology)
        rebuilt = []
        if self.leader_body != old_leader:
            self._build_leader(ctx, self.leader_body)
            rebuilt.append(self.leader_body)
            self.hb.beat(self.leader_body, t)
        for b, role in self.role.items():
            o = old_role.get(b)
            same = (o is not None and b != old_leader and o["parent_body"] == role["parent_body"]
                    and (o["d"], o["L"], o["side"]) == (role["d"], role["L"], role["side"])
                    # the parent's topics change when it becomes (or stops being) the leader
                    and (o["parent_body"] == old_leader) == (role["parent_body"] == self.leader_body))
            if not same:
                self._build_follower(ctx, b, role)
                rebuilt.append(b)
                self.hb.beat(b, t)
        self.events.append((round(t, 2), "reassign", self.leader_body,
                            {"why": why, "ranks": list(new_ranks), "rebuilt": rebuilt}))

    # ------------------------------------------------------------ hook
    def __call__(self, k, t, ctx):
        self._t, self._names = t, ctx["names"]
        if not self.ready:
            self._setup(ctx)
        # inject
        for f in self.faults:
            if f.get("done") or t < f["t"]:
                continue
            f["done"] = True
            if f["rank"] >= len(self.ranks):
                continue
            b = self.ranks[f["rank"]]
            f["body"] = b
            self.events.append((round(t, 2), f"fault_{f['kind']}", b, {"rank": f["rank"]}))
            if f["kind"] in ("stop", "silent"):
                ctx["dead"].add(b)
                ctx["nodes"][b]._alive = False
                if f["kind"] == "stop":
                    self.stopped.add(b)
            elif f["kind"] == "act":
                self.lam[b] = f["lam"]
        for b in self.stopped:
            ctx["cmd"][b] = (0.0, 0.0)
        # detect
        if self.detect and t > 5.0:
            new_dead = [b for b in self.hb.check(t) if b not in self.failed]
            for b in new_dead:
                self.failed.add(b)
                self.events.append((round(t, 2), "detect_dead", b, {}))
            new_deg = []
            for b in ctx["names"]:
                if b in ctx["dead"] or b in self.failed or b in self.degraded:
                    continue
                vc, wc = ctx["cmd"][b]
                vm, wm = ctx["act"][b]
                if self.res.update(b, t, vc, wc, vm, wm):
                    self.degraded.add(b)
                    new_deg.append(b)
                    self.events.append((round(t, 2), "detect_degraded", b, {}))
                    if self.degraded_action == "retire" and self.policy != "none":
                        self.retired.add(b)
                        self.hb.flagged[b] = t           # its heartbeat stops on purpose
                        ctx["dead"].add(b)               # controller replaced by a stop command
                        ctx["nodes"][b]._alive = False
                        self.stopped.add(b)
            if (new_dead or new_deg) and self.policy != "none":
                poses = {b: tuple(ctx["pose"][b]) for b in ctx["names"]}
                gone = self.failed | self.retired
                keep_deg = self.degraded - self.retired
                new = R.reassign(self.policy, self.ranks, failed=gone, degraded=keep_deg,
                                 poses=poses, shape=self.shape, spacing=self.spacing, topology=self.topology)
                if new and new != self.ranks:
                    self._apply_ranks(ctx, t, new, {"dead": new_dead, "degraded": new_deg})
        # record: geometric station error of every alive follower role
        pose = ctx["pose"]
        errs = []
        for b, role in self.role.items():
            if b in ctx["dead"]:
                continue
            sx, sy, _ = station_pose(pose[role["parent_body"]], role["d"], role["L"], role["side"])
            errs.append(math.hypot(pose[b][0] - sx, pose[b][1] - sy))
        alive = [b for b in ctx["names"] if b not in ctx["dead"]]
        sep = min((math.hypot(pose[a][0] - pose[c][0], pose[a][1] - pose[c][1])
                   for a in alive for c in ctx["names"] if c != a), default=float("nan"))
        self.trace["t"].append(t)
        self.trace["err_max"].append(max(errs) if errs else float("nan"))
        self.trace["err_mean"].append(float(np.mean(errs)) if errs else float("nan"))
        self.trace["sep"].append(sep)
        self.trace["n_alive"].append(len(alive))
        orphans = 0                            # alive followers whose parent chain contains a dead robot
        for b, role in self.role.items():
            if b in ctx["dead"]:
                continue
            p, hops = role["parent_body"], 0
            while hops < 20:
                if p in ctx["dead"]:
                    orphans += 1
                    break
                if p == self.leader_body or p not in self.role:
                    break
                p, hops = self.role[p]["parent_body"], hops + 1
        self.trace.setdefault("orphans", []).append(orphans)
        lb = self.leader_body
        self.trace.setdefault("lead_v", []).append(0.0 if lb in ctx["dead"] else float(ctx["act"][lb][0]))

    def actuator(self, body, t, vc, wc):
        lam = self.lam.get(body)
        return (vc, wc) if lam is None else (lam * vc, lam * wc)

    # ------------------------------------------------------------ metrics
    def metrics(self):
        t = np.asarray(self.trace["t"])
        em = np.asarray(self.trace["err_max"])
        sep = np.asarray(self.trace["sep"])
        t_f = min((f["t"] for f in self.faults), default=None)
        out = {"policy": self.policy, "events": self.events}
        det = [e for e in self.events if e[1].startswith("detect")]
        flt = [e for e in self.events if e[1].startswith("fault")]
        out["detect_latency_s"] = [round(d[0] - next(f[0] for f in flt if f[2] == d[2]), 2)
                                   for d in det if any(f[2] == d[2] for f in flt)]
        out["undetected"] = [f[2] for f in flt if f[2] not in {d[2] for d in det}]
        if t_f is not None:
            after = t >= t_f
            out["peak_err_after_fault_m"] = round(float(np.nanmax(em[after])), 3)
            out["min_sep_after_fault_m"] = round(float(np.nanmin(sep[after])), 3)
            out["collision"] = bool(np.nanmin(sep[after]) < R_CONTACT)
            t_last = max([e[0] for e in self.events if e[1] in ("reassign",) or e[1].startswith("fault")] or [t_f])
            ok = np.nan_to_num(em, nan=9.0) < 0.20
            rec = None
            for kk in np.nonzero(t >= t_last)[0]:
                if ok[kk:].all() and t[-1] - t[kk] >= self.hold:
                    rec = round(float(t[kk] - t_f), 1)
                    break
            out["recovery_s"] = rec               # from the first fault until all followers stay < 0.20 m
        late = t >= t[-1] - 60.0
        out["rms_last60_m"] = round(float(np.sqrt(np.nanmean(em[late] ** 2))), 3)
        out["survivors"] = int(self.trace["n_alive"][-1])
        lv = np.asarray(self.trace["lead_v"])
        out["leader_speed_last60"] = round(float(np.mean(lv[late])), 3)
        # mission continues: a live leader moves at >= 80 % of the path speed and the followers hold formation
        out["orphans_end"] = int(self.trace["orphans"][-1])
        out["mission_ok"] = bool(out["leader_speed_last60"] >= 0.08 and out["rms_last60_m"] < 0.20
                                 and out["orphans_end"] == 0)
        return out


def run(overrides, faults, policy="succession", T=240.0, plant="gazebo", seed=0, detect=True):
    fm = FaultManager(parse_faults(faults) if isinstance(faults, str) else faults, policy=policy, detect=detect)
    res, rec, obs = sim.simulate(overrides, T=T, verbose=False, plant=plant, seed=seed, hook=fm, actuator=fm.actuator)
    return fm.metrics(), fm, rec


if __name__ == "__main__":
    kv = dict(a.split("=", 1) for a in sys.argv[1:])
    T = float(kv.pop("T", 240))
    policy = kv.pop("policy", "succession")
    faults = kv.pop("faults", "stop@60:0")
    plant = kv.pop("plant", "gazebo")
    m, fm, _ = run(kv, faults, policy=policy, T=T, plant=plant)
    print(json.dumps(m, indent=1, default=str))
