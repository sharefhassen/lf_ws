"""
phase2_core.py -- Phase 2 (robot / leader failure) logic shared by the Gazebo supervisor.

ROS-free. The same rules as the stand-in study (tools/sim_check/sim_faults.py):
faults are injected by rank (resolved to a body at the fault time), detected from
messages only (heartbeat = each controller's actual_pose; residual = command vs measured
twist), and handled by a role policy from lf_leader_ctrl.common.roles. Role changes
restart the affected controllers with their new parameters.

The core does not touch ROS. It calls an `io` object:
    io.start_leader(body, pose, s_from=None, reproject=True)
                                         start (or restart) the leader controller on `body`;
                                         its path phase starts at the point nearest to s_from
                                         (default: the body's own pose)
    io.start_follower(body, role)        role = {"rank", "parent_body", "d", "L", "side"[, "virtual"]},
                                         io.leader_body() tells which body leads; virtual=True:
                                         follow the leader's REFERENCE pose (/lf_leader/desired_pose)
    io.kill(body)                        stop the controller process of `body`
    io.stop_robot(body)                  hold cmd = 0 on that robot from now on
    io.hold_last(body)                   keep repeating the robot's last command (silent fault)
    io.set_actuator(body, lam)           scale the robot's applied command by lam

Fault kinds
  stop    fail-stop: controller dies, robot stops (cmd = 0)
  silent  controller dies, robot keeps its last command (Gazebo diff-drive behaviour)
  act     actuator degradation: applied command = lam * command, controller alive
Fault spec: comma list of kind@time:rank[:lam], e.g. "stop@60:0" or "stop@60:2,stop@110:1".

Leader handover (leader dead or retired)
  direct  every role is reassigned at once (new leader + new stations)
  staged  1. the new leader (the policy's choice) takes over the formation reference: its path
             phase starts where the failed leader was and keeps running at the nominal speed;
             every follower keeps its lane, attached to that reference (virtual leader);
             followers that hung below the new leader's old station keep that station
             (offsets composed). Nobody else moves to a new station yet.
          2. when the new leader has reached its reference (< handover_tol for handover_hold s,
             at least handover_min s after the switch; at most handover_max s), the policy's
             final assignment fills the vacated station and everyone follows the real leader.
"""
import math

import numpy as np

from lf_leader_ctrl.common import roles as R
from lf_leader_ctrl.common.fault_detect import HeartbeatMonitor, ResidualMonitor
from lf_leader_ctrl.common.formation import station_pose

R_CONTACT = 0.21          # centre distance at contact (2 x TB3 Burger radius)


def parse_faults(spec):
    out = []
    for item in [s for s in str(spec).split(",") if s.strip()]:
        kind, rest = item.split("@")
        parts = rest.split(":")
        out.append({"kind": kind.strip(), "t": float(parts[0]), "rank": int(parts[1]),
                    "lam": float(parts[2]) if len(parts) > 2 else 0.4})
    return sorted(out, key=lambda f: f["t"])


class Phase2Core:
    def __init__(self, io, bodies, shape, topology, spacing, faults, policy="hungarian",
                 hb_timeout=0.5, start_grace=8.0, t_settle_hold=30.0, degraded_action="retire",
                 detect_after=5.0, initial_grace=20.0, handover="staged", handover_tol=0.15,
                 handover_hold=2.0, handover_min=5.0, handover_max=60.0):
        assert policy in R.POLICIES, policy
        self.io = io
        self.bodies = sorted(bodies)
        self.shape, self.topology, self.spacing = shape, topology, float(spacing)
        self.faults = [dict(f) for f in (parse_faults(faults) if isinstance(faults, str) else faults)]
        self.policy = policy
        self.grace = float(start_grace)        # a restarted controller needs time to come up
        self.initial_grace = float(initial_grace)   # all controllers starting at once: slower
        self.hold = float(t_settle_hold)
        self.degraded_action = degraded_action
        self.detect_after = float(detect_after)
        self.ranks = list(self.bodies)         # body 0 leads, then robot_1..n in table order
        self.leader_body, self.role = R.roles_from_ranks(self.ranks, shape, self.spacing, topology)
        self.hb = HeartbeatMonitor(self.bodies, hb_timeout)
        self.res = ResidualMonitor(self.bodies)
        self.dead, self.failed, self.degraded, self.retired = set(), set(), set(), set()
        self.events = []                       # (t, what, body, detail)
        self.trace = {"t": [], "err_max": [], "err_mean": [], "sep": [], "sep_failed": [], "n_alive": [],
                      "orphans": [], "lead_v": [], "ranks": []}
        self.started = False
        assert handover in ("direct", "staged"), handover
        self.handover = handover
        self.ho_tol, self.ho_hold = float(handover_tol), float(handover_hold)
        self.ho_min, self.ho_max = float(handover_min), float(handover_max)
        self.stage = None                      # staged handover in progress
        self.lead_ref = None                   # the leader's reference pose (virtual leader)

    # ------------------------------------------------------------ start / heartbeat
    def start(self, t, poses):
        """Start every controller in its initial role."""
        self.io.start_leader(self.leader_body, poses[self.leader_body])
        for b, role in self.role.items():
            self.io.start_follower(b, role)
        for b in self.bodies:
            self.hb.beat(b, t + max(self.grace, self.initial_grace))
        self.started = True
        self.events.append((round(t, 2), "start", self.leader_body, {"ranks": list(self.ranks)}))

    def beat(self, body, t):
        """A controller published its actual_pose. `body` = -1 means 'the current leader'."""
        b = self.leader_body if body == -1 else body
        if b in self.dead:
            return
        last = self.hb.last.get(b)
        if last is None or t > last:           # do not cut a start-up grace short
            self.hb.beat(b, t)

    # ------------------------------------------------------------ role changes
    def _apply_ranks(self, t, new_ranks, why, poses):
        old_leader, old_role = self.leader_body, dict(self.role)
        self.ranks = new_ranks
        self.leader_body, self.role = R.roles_from_ranks(new_ranks, self.shape, self.spacing, self.topology)
        rebuilt = []
        if self.leader_body != old_leader:
            self.io.kill(self.leader_body)                 # it was a follower
            self.io.start_leader(self.leader_body, poses[self.leader_body])
            rebuilt.append(self.leader_body)
            self.hb.beat(self.leader_body, t + self.grace)
        for b, role in self.role.items():
            o = old_role.get(b)
            same = (o is not None and b != old_leader and not o.get("virtual")
                    and o["parent_body"] == role["parent_body"]
                    and (o["d"], o["L"], o["side"]) == (role["d"], role["L"], role["side"])
                    and (o["parent_body"] == old_leader) == (role["parent_body"] == self.leader_body))
            if not same:
                self.io.kill(b)
                self.io.start_follower(b, role)
                rebuilt.append(b)
                self.hb.beat(b, t + self.grace)
                self.res.bad_since[b] = None
        self.events.append((round(t, 2), "reassign", self.leader_body,
                            {"why": why, "ranks": list(new_ranks), "rebuilt": rebuilt}))

    def _stage1(self, t, new_leader, gone, poses, meas=None):
        """Staged handover, step 1: the new leader takes the formation reference, lanes are kept."""
        old_leader, old_role = self.leader_body, dict(self.role)
        roles = {}
        for f, o in old_role.items():
            if f == new_leader or f in gone:
                continue
            d, sl, p, hops = o["d"], o["side"] * o["L"], o["parent_body"], 0
            virtual = False
            while hops < 20:
                hops += 1
                if p == old_leader:
                    p, virtual = new_leader, True
                    break
                if (p == new_leader or p in gone) and p in old_role:     # vacated station: compose
                    q = old_role[p]
                    d, sl, p = d + q["d"], sl + q["side"] * q["L"], q["parent_body"]
                    continue
                break
            roles[f] = {"rank": o["rank"], "parent_body": p, "d": d, "L": abs(sl),
                        "side": 1.0 if sl >= 0 else -1.0, "virtual": virtual}
        self.ranks = [new_leader] + [b for b in self.ranks if b != new_leader and b not in gone]
        self.leader_body, self.role = new_leader, roles
        self.io.kill(new_leader)
        # the reference continues from where the failed leader stopped; if it is still moving
        # (silent / runaway), that spot is not free: start from the new leader's own position
        moving = meas is not None and abs(meas.get(old_leader, (0.0, 0.0))[0]) > 0.03
        self.io.start_leader(new_leader, poses[new_leader], s_from=None if moving else poses[old_leader],
                             reproject=False)
        self.hb.beat(new_leader, t + self.grace)
        rebuilt = [new_leader]
        for f, r in roles.items():
            o = old_role[f]
            if (o["parent_body"], o["d"], o["L"], o["side"], bool(o.get("virtual"))) != \
                    (r["parent_body"], r["d"], r["L"], r["side"], r["virtual"]):
                self.io.kill(f)
                self.io.start_follower(f, r)
                rebuilt.append(f)
                self.hb.beat(f, t + self.grace)
                self.res.bad_since[f] = None
        self.stage = {"t0": t, "ok_since": None}
        self.lead_ref = None
        self.events.append((round(t, 2), "handover_start", new_leader,
                            {"from": old_leader, "ranks": list(self.ranks), "rebuilt": rebuilt}))

    def _stage2_due(self, t, poses):
        st = self.stage
        if t - st["t0"] >= self.ho_max:
            return "timeout"
        if self.lead_ref is None:
            return None
        lb = self.leader_body
        d = math.hypot(poses[lb][0] - self.lead_ref[0], poses[lb][1] - self.lead_ref[1])
        if d < self.ho_tol:
            st["ok_since"] = t if st["ok_since"] is None else st["ok_since"]
        else:
            st["ok_since"] = None
        if st["ok_since"] is not None and t - st["ok_since"] >= self.ho_hold and t - st["t0"] >= self.ho_min:
            return "converged"
        return None

    # ------------------------------------------------------------ one control step
    def step(self, t, poses, cmd, meas, cmd_fresh=None, lead_ref=None):
        """t: seconds since the controllers started. poses: body -> (x, y, th).
        cmd: body -> (v, w) last controller command; meas: body -> (v, w) measured twist.
        cmd_fresh: body -> bool (a recent controller command exists); residual only then."""
        if lead_ref is not None:
            self.lead_ref = lead_ref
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
                self.dead.add(b)
                self.io.kill(b)
                if f["kind"] == "stop":
                    self.io.stop_robot(b)
                else:
                    self.io.hold_last(b)
            elif f["kind"] == "act":
                self.io.set_actuator(b, f["lam"])
        # detect
        if t > self.detect_after:
            new_dead = [b for b in self.hb.check(t) if b not in self.failed]
            for b in new_dead:
                self.failed.add(b)
                self.events.append((round(t, 2), "detect_dead", b, {}))
            new_deg = []
            for b in self.bodies:
                if b in self.dead or b in self.failed or b in self.degraded:
                    continue
                if cmd_fresh is not None and not cmd_fresh.get(b, False):
                    continue
                vc, wc = cmd.get(b, (0.0, 0.0))
                vm, wm = meas.get(b, (0.0, 0.0))
                if self.res.update(b, t, vc, wc, vm, wm):
                    self.degraded.add(b)
                    new_deg.append(b)
                    self.events.append((round(t, 2), "detect_degraded", b, {}))
                    if self.degraded_action == "retire" and self.policy != "none":
                        self.retired.add(b)
                        self.hb.flagged[b] = t
                        self.dead.add(b)
                        self.io.kill(b)
                        self.io.stop_robot(b)
            gone = self.failed | self.retired
            keep_deg = self.degraded - self.retired
            if (new_dead or new_deg) and self.policy != "none" and any(b not in gone for b in self.ranks):
                new = R.reassign(self.policy, self.ranks, failed=gone, degraded=keep_deg,
                                 poses=poses, shape=self.shape, spacing=self.spacing, topology=self.topology)
                why = {"dead": new_dead, "degraded": new_deg}
                if (self.handover == "staged" and self.stage is None and self.leader_body in gone
                        and new and new[0] not in gone):
                    self._stage1(t, new[0], gone, poses, meas)
                elif new and new != self.ranks:
                    self.stage = None              # a second failure ends a handover at once
                    self._apply_ranks(t, new, why, poses)
            elif self.stage is not None:
                done = self._stage2_due(t, poses)
                if done:
                    self.stage = None
                    new = R.reassign(self.policy, self.ranks, failed=gone, degraded=keep_deg,
                                     poses=poses, shape=self.shape, spacing=self.spacing, topology=self.topology)
                    if new:
                        self._apply_ranks(t, new, {"handover_done": done}, poses)
        self._record(t, poses, meas)

    # ------------------------------------------------------------ trace and metrics
    def _record(self, t, pose, meas):
        errs = []
        for b, role in self.role.items():
            if b in self.dead:
                continue
            ppose = self.lead_ref if (role.get("virtual") and self.lead_ref is not None) else pose[role["parent_body"]]
            sx, sy, _ = station_pose(ppose, role["d"], role["L"], role["side"])
            errs.append(math.hypot(pose[b][0] - sx, pose[b][1] - sy))
        alive = [b for b in self.bodies if b not in self.dead]
        sep = min((math.hypot(pose[a][0] - pose[c][0], pose[a][1] - pose[c][1])
                   for a in alive for c in self.bodies if c != a), default=float("nan"))
        sep_f = min((math.hypot(pose[a][0] - pose[c][0], pose[a][1] - pose[c][1])
                     for a in alive for c in self.dead), default=float("nan"))
        orphans = 0
        for b, role in self.role.items():
            if b in self.dead:
                continue
            p, hops = role["parent_body"], 0
            while hops < 20:
                if p in self.dead:
                    orphans += 1
                    break
                if p == self.leader_body or p not in self.role:
                    break
                p, hops = self.role[p]["parent_body"], hops + 1
        tr = self.trace
        tr["t"].append(t)
        tr["err_max"].append(max(errs) if errs else float("nan"))
        tr["err_mean"].append(float(np.mean(errs)) if errs else float("nan"))
        tr["sep"].append(sep)
        tr["sep_failed"].append(sep_f)
        tr["n_alive"].append(len(alive))
        tr["orphans"].append(orphans)
        lb = self.leader_body
        tr["lead_v"].append(0.0 if lb in self.dead else float(meas.get(lb, (0.0, 0.0))[0]))
        tr["ranks"].append(" ".join(str(b) for b in self.ranks))

    def metrics(self):
        t = np.asarray(self.trace["t"])
        em = np.asarray(self.trace["err_max"], float)
        sep = np.asarray(self.trace["sep"], float)
        t_f = min((f["t"] for f in self.faults), default=None)
        out = {"policy": self.policy, "events": self.events}
        det = [e for e in self.events if e[1].startswith("detect")]
        flt = [e for e in self.events if e[1].startswith("fault")]
        out["detect_latency_s"] = [round(d[0] - next(f[0] for f in flt if f[2] == d[2]), 2)
                                   for d in det if any(f[2] == d[2] for f in flt)]
        out["undetected"] = [f[2] for f in flt if f[2] not in {d[2] for d in det}]
        out["false_detections"] = [d[2] for d in det if d[2] not in {f[2] for f in flt}]
        if t_f is not None and len(t) and (t >= t_f).any():
            after = t >= t_f
            out["peak_err_after_fault_m"] = round(float(np.nanmax(em[after])), 3)
            out["min_sep_after_fault_m"] = round(float(np.nanmin(sep[after])), 3)
            out["collision"] = bool(np.nanmin(sep[after]) < R_CONTACT)
            sf = np.asarray(self.trace["sep_failed"], float)[after]
            out["min_dist_to_failed_m"] = round(float(np.nanmin(sf)), 3) if np.isfinite(sf).any() else None
            ho = [e[0] for e in self.events if e[1] == "handover_start"]
            hd = [e[0] for e in self.events if e[1] == "reassign" and ho and e[0] > ho[0]]
            out["handover_s"] = round(hd[0] - ho[0], 1) if ho and hd else None
            t_last = max([e[0] for e in self.events if e[1] == "reassign" or e[1].startswith("fault")] or [t_f])
            ok = np.nan_to_num(em, nan=9.0) < 0.20
            rec = None
            for kk in np.nonzero(t >= t_last)[0]:
                if ok[kk:].all() and t[-1] - t[kk] >= self.hold:
                    rec = round(float(t[kk] - t_f), 1)
                    break
            out["recovery_s"] = rec
        if len(t):
            late = t >= t[-1] - 60.0
            out["rms_last60_m"] = round(float(np.sqrt(np.nanmean(em[late] ** 2))), 3)
            out["survivors"] = int(self.trace["n_alive"][-1])
            lv = np.asarray(self.trace["lead_v"])
            out["leader_speed_last60"] = round(float(np.mean(lv[late])), 3)
            out["orphans_end"] = int(self.trace["orphans"][-1])
            out["mission_ok"] = bool(out["leader_speed_last60"] >= 0.08 and out["rms_last60_m"] < 0.20
                                     and out["orphans_end"] == 0)
        return out
