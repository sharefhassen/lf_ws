"""
test_phase2_core.py -- runs common/phase2_core.Phase2Core inside the stand-in and compares it
with the validated stand-in FaultManager (sim_faults.py) on the same scenario.

usage: python3 test_phase2_core.py [shape] [ctrl] [policy] [faults] [obstacles]
"""
import math
import re
import sys

import numpy as np

import sim
import fakeros
import sim_faults
from lf_leader_ctrl.common.phase2_core import Phase2Core
from lf_leader_ctrl.followers.vshape_follower import VShapeFollower
from lf_leader_ctrl.leaders.formation_leader import FormationLeader


class StandinIO:
    """io for Phase2Core on the stand-in: (re)build fakeros nodes, like a process restart."""

    def __init__(self, delay=0.0, escape=False, inflate=0.0):
        self.escape = bool(escape)
        self.inflate = float(inflate)
        self.delay, self.now, self.pending = float(delay), 0.0, []   # emulate process start-up time
        self.ctx = None
        self.core = None
        self.lam, self.stopped, self.held = {}, set(), {}

    def bind(self, ctx, base):
        self.ctx, self.base = ctx, base

    def leader_body(self):
        return self.core.leader_body

    def _topic(self, b, what):
        return f"/{self.ctx['names'][b]}/{what}"

    def kill(self, b):
        self.ctx["nodes"][b]._alive = False
        self.ctx["dead"].add(b)                       # not stepped until restarted

    def start_leader(self, b, pose, s_from=None, reproject=True):
        if self.delay > 0 and self.core.started:
            self.ctx["cmd"][b] = (0.0, 0.0)
            self.pending.append((self.now + self.delay, lambda: self._start_leader(b, pose, s_from, reproject)))
            return
        self._start_leader(b, pose, s_from, reproject)

    def _start_leader(self, b, pose, s_from=None, reproject=True):
        p = dict(self.base["leader"])
        p.update({"odom_topic": self._topic(b, "odom"), "cmd_topic": self._topic(b, "cmd_vel"),
                  "scan_topic": self._topic(b, "scan"), "reproject_after_avoid": bool(reproject),
                  "apf_escape": self.escape, "apf_failed_inflate": self.inflate})
        ss = np.linspace(-math.pi, math.pi, 721)
        fakeros.Node.pending_params = p
        node = FormationLeader()
        fakeros.Node.pending_params = {}
        x, y = (s_from if s_from is not None else pose)[:2]
        node.s = float(min(ss, key=lambda s: (node._lemniscate_xy(s)[0] - x) ** 2 + (node._lemniscate_xy(s)[1] - y) ** 2))
        if b in self.ctx["nodes"]:
            self.ctx["nodes"][b]._alive = False
        self.ctx["nodes"][b] = node
        self.ctx["dead"].discard(b)

    def start_follower(self, b, role):
        if self.delay > 0 and self.core.started:
            self.ctx["cmd"][b] = (0.0, 0.0)
            self.pending.append((self.now + self.delay, lambda: self._start_follower(b, role)))
            return
        self._start_follower(b, role)

    def _start_follower(self, b, role):
        lb = self.core.leader_body
        if role["parent_body"] == lb:
            pose_t = "/lf_leader/desired_pose" if role.get("virtual") else "/lf_leader/actual_pose"
            ref_t = "/lf_leader/ref_twist"
        else:
            pose_t, ref_t = (f"/lf_follower_{role['parent_body']}/actual_pose",
                             f"/lf_follower_{role['parent_body']}/ref_twist")
        p = dict(self.base["follower"])
        p.update({"robot_id": b, "odom_topic": self._topic(b, "odom"), "cmd_topic": self._topic(b, "cmd_vel"),
                  "scan_topic": self._topic(b, "scan"), "debug_prefix": f"/lf_follower_{b}",
                  "leader_pose_topic": pose_t, "leader_ref_topic": ref_t,
                  "leader_cmd_topic": self._topic(role["parent_body"], "cmd_vel"),
                  "offset_d": float(role["d"]), "offset_L": float(role["L"]), "side": float(role["side"]),
                  "apf_escape": self.escape, "apf_failed_inflate": self.inflate})
        fakeros.Node.pending_params = p
        if b in self.ctx["nodes"]:
            self.ctx["nodes"][b]._alive = False
        self.ctx["nodes"][b] = VShapeFollower()
        fakeros.Node.pending_params = {}
        self.ctx["dead"].discard(b)

    def stop_robot(self, b):
        self.stopped.add(b)

    def hold_last(self, b):
        self.held[b] = self.ctx["cmd"][b]

    def set_actuator(self, b, lam):
        self.lam[b] = lam

    def actuator(self, body, t, vc, wc):
        lam = self.lam.get(body)
        return (vc, wc) if lam is None else (lam * vc, lam * wc)


def _yaw(q):
    import math as _m
    return _m.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def run_core(cfg, faults, policy, T, grace=0.0, delay=0.0, handover="direct", trace=None, escape=False,
             inflate=0.0):
    io = StandinIO(delay, escape, inflate)
    state = {"lead_ref": None}

    def hook(k, t, ctx):
        if "core" not in state:
            L = ctx["L"]
            m = re.search(r"\] (\w+)/(\w+) N=(\d+) spacing=([\d.]+)", "\n".join(L["logs"]))
            base = {}
            for kw in L["nodes"]:
                p = {}
                for d in kw.get("parameters", []):
                    p.update(d)
                if kw["executable"] == "formation_leader":
                    base["leader"] = p
                elif kw["executable"] == "vshape_follower":
                    base["follower"] = p
            io.bind(ctx, base)
            core = Phase2Core(io, list(ctx["names"]), m.group(1), m.group(2), float(m.group(4)),
                              faults, policy=policy, start_grace=grace, handover=handover)
            io.core = core
            state["core"] = core
            core.started = True                         # nodes already built by sim.simulate
            for nd in ctx["nodes"].values():
                if "apf_escape" in nd._params:
                    nd._params["apf_escape"] = fakeros.Param(bool(io.escape))
                if "apf_failed_inflate" in nd._params:
                    nd._params["apf_failed_inflate"] = fakeros.Param(float(io.inflate))
            for b in ctx["names"]:
                fakeros.Bus.subs.setdefault(f"/lf_follower_{b}/actual_pose", []).append(
                    lambda msg, b=b: core.beat(b, state["t"]))
            fakeros.Bus.subs.setdefault("/lf_leader/actual_pose", []).append(
                lambda msg: core.beat(-1, state["t"]))
            fakeros.Bus.subs.setdefault("/lf_leader/desired_pose", []).append(
                lambda msg: state.__setitem__("lead_ref", (msg.pose.position.x, msg.pose.position.y,
                                                           _yaw(msg.pose.orientation))))
        state["t"] = t
        io.now = t
        for item in [x for x in io.pending if x[0] <= t]:
            io.pending.remove(item)
            item[1]()
        core = state["core"]
        poses = {b: tuple(ctx["pose"][b]) for b in ctx["names"]}
        core.step(t, poses, dict(ctx["cmd"]), {b: tuple(ctx["act"][b]) for b in ctx["names"]},
                  lead_ref=state["lead_ref"])
        if k % 4 == 0:                                   # /lf_failed_robots, as the supervisor does
            from types import SimpleNamespace as NS
            msg = NS(poses=[NS(position=NS(x=poses[b][0], y=poses[b][1]))
                            for b in sorted(core.failed | core.retired)])
            for cb in fakeros.Bus.subs.get("/lf_failed_robots", []):
                cb(msg)
        if trace is not None and k % 10 == 0:
            trace.append((round(t, 1), dict(poses), core.trace["err_max"][-1]))
        for b in io.stopped:
            ctx["cmd"][b] = (0.0, 0.0)
        for b, c in io.held.items():
            ctx["cmd"][b] = c

    sim.simulate(cfg, T=T, verbose=False, plant="gazebo", hook=hook, actuator=io.actuator)
    return state["core"].metrics()


if __name__ == "__main__":
    a = sys.argv[1:] + [None] * 5
    shape, ctrl, policy = a[0] or "v", a[1] or "nkf", a[2] or "hungarian"
    faults, obst = a[3] or "stop@60:0", a[4] or "none"
    cfg = dict(shape=shape, n_followers=4, controller_type=ctrl, obstacles=obst)
    keys = ("detect_latency_s", "peak_err_after_fault_m", "min_sep_after_fault_m", "recovery_s",
            "rms_last60_m", "survivors", "leader_speed_last60", "orphans_end", "mission_ok")
    m_ref, _, _ = sim_faults.run(dict(cfg), faults, policy=policy, T=240)
    m_new = run_core(dict(cfg), faults, policy, 240)
    m_del = run_core(dict(cfg), faults, policy, 240, grace=8.0, delay=2.5, handover="staged")
    print(f"{shape} {ctrl} {policy} {faults} {obst}")
    for k in keys:
        print(f"  {k:24s} stand-in {str(m_ref.get(k)):>12s}   core {str(m_new.get(k)):>12s}"
              f"   staged+2.5s restart {str(m_del.get(k)):>12s}")
    print("  events core:", [(e[0], e[1], e[2]) for e in m_new["events"]])
    print("  events staged:", [(e[0], e[1], e[2]) for e in m_del["events"]], m_del.get("false_detections"))
