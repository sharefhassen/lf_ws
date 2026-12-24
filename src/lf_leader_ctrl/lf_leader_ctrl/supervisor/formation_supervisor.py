#!/usr/bin/env python3
"""
formation_supervisor.py -- Phase 2 in Gazebo: fault injection, detection and role reassignment.

Started by formation_n.launch.py when `faults` is set. It replaces the fixed controller nodes:
  * starts one controller process per robot (formation_leader / vshape_follower) with the
    same parameters the launch would give it, and restarts it with new parameters when the
    robot's role changes (new leader, new parent or new station);
  * relays every controller's command (/<ns>/cmd_vel_ctrl -> /<ns>/cmd_vel), which is where
    faults act: stop (cmd = 0), silent (last command repeated), act (command scaled by lam);
  * detects faults from messages only (heartbeat = each controller's actual_pose, residual =
    command vs odometry twist) and reassigns roles with lf_leader_ctrl.common.roles, through
    lf_leader_ctrl.common.phase2_core (the same logic as the stand-in study);
  * logs a trace (10 Hz), the events and the metrics, then shuts the run down after
    `duration` seconds of controller time.

Output in results_dir: phase2_<tag>_trace.csv, phase2_<tag>_metrics.json, controller logs.
"""
import json
import math
import os
import signal
import subprocess
import threading
import time

import rclpy
import yaml
from ament_index_python.packages import get_package_prefix
from geometry_msgs.msg import Pose, PoseArray, PoseStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from lf_leader_ctrl.common.benchmark import CURVES
from lf_leader_ctrl.common.phase2_core import Phase2Core


def _die_with_parent():
    """Child processes get SIGTERM when the supervisor dies (no orphans on the cluster)."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)       # PR_SET_PDEATHSIG
    except Exception:
        pass


def _yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class FormationSupervisor(Node):
    def __init__(self):
        super().__init__("formation_supervisor")
        P = {"base_leader": "{}", "base_follower": "{}", "names": "{}", "shape": "v", "topology": "chain",
             "spacing": 0.8, "faults": "", "policy": "hungarian", "hb_timeout": 0.5, "start_grace": 8.0,
             "duration_s": 300.0, "results_dir": os.path.expanduser("~/lf_ws/results"), "tag": "phase2",
             "curve": "circle", "size": 4.5, "rate_hz": 20.0, "settle_s": 3.0, "handover": "staged", "apf_escape": True,
             "apf_failed_inflate": 0.30}
        for k, v in P.items():
            self.declare_parameter(k, v)
        g = lambda k: self.get_parameter(k).value                                # noqa: E731
        self.base_leader = json.loads(g("base_leader"))
        self.base_follower = json.loads(g("base_follower"))
        self.names = {int(k): v for k, v in json.loads(g("names")).items()}
        self.bodies = sorted(self.names)
        self.duration = float(g("duration_s"))
        self.out_dir = os.path.expanduser(str(g("results_dir")))
        os.makedirs(self.out_dir, exist_ok=True)
        self.tag = str(g("tag"))
        self.curve = CURVES[str(g("curve")).lower()](float(g("size")))
        self.exe_dir = os.path.join(get_package_prefix("lf_leader_ctrl"), "lib", "lf_leader_ctrl")
        self.settle = float(g("settle_s"))

        self.pose, self.twist = {}, {}
        self.cmd_ctrl = {b: (0.0, 0.0, -1.0) for b in self.bodies}      # (v, w, wall time)
        self.lam, self.stopped, self.held, self.restarting = {}, set(), {}, set()
        self.procs, self.gen = {}, {b: 0 for b in self.bodies}
        self.lock = threading.Lock()
        self.cmd_pub = {b: self.create_publisher(Twist, f"/{ns}/cmd_vel", 10) for b, ns in self.names.items()}
        self.failed_pub = self.create_publisher(PoseArray, "/lf_failed_robots", 10)
        for b, ns in self.names.items():
            self.create_subscription(Odometry, f"/{ns}/odom", lambda m, b=b: self._odom_cb(b, m), 10)
            self.create_subscription(Twist, f"/{ns}/cmd_vel_ctrl", lambda m, b=b: self._ctrl_cb(b, m), 10)
            if b != 0:
                self.create_subscription(PoseStamped, f"/lf_follower_{b}/actual_pose",
                                         lambda m, b=b: self._beat(b), qos_profile_sensor_data)
        self.create_subscription(PoseStamped, "/lf_leader/actual_pose", lambda m: self._beat(-1),
                                 qos_profile_sensor_data)
        self.lead_ref = None                   # the leader's reference pose (virtual leader, staged handover)
        self.create_subscription(PoseStamped, "/lf_leader/desired_pose", self._lead_ref_cb, 10)

        self.core = Phase2Core(self, self.bodies, str(g("shape")), str(g("topology")), float(g("spacing")),
                               str(g("faults")), policy=str(g("policy")), hb_timeout=float(g("hb_timeout")),
                               start_grace=float(g("start_grace")), handover=str(g("handover")))
        self.t0 = None              # sim time at which the controllers were started
        self.t_first = None
        self.done = False
        self.trace_f = open(os.path.join(self.out_dir, f"phase2_{self.tag}_trace.csv"), "w")
        cols = ["t", "err_max", "err_mean", "sep", "sep_failed", "n_alive", "orphans", "lead_v", "ranks"]
        for b in self.bodies:
            cols += [f"x{b}", f"y{b}", f"th{b}"]
        self.trace_f.write(",".join(cols) + "\n")
        self._k = 0
        self._n_ev = 0
        self.create_timer(1.0 / float(g("rate_hz")), self._tick)
        self.get_logger().info(f"[supervisor] bodies {self.names} policy={self.core.policy} "
                               f"faults={g('faults')} duration={self.duration}")

    # ------------------------------------------------------------ time and callbacks
    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _t(self):
        return self._now() - self.t0 if self.t0 is not None else -1.0

    def _odom_cb(self, b, m):
        p = m.pose.pose
        self.pose[b] = (p.position.x, p.position.y, _yaw(p.orientation))
        self.twist[b] = (m.twist.twist.linear.x, m.twist.twist.angular.z)

    def _lead_ref_cb(self, m):
        p = m.pose
        self.lead_ref = (p.position.x, p.position.y, _yaw(p.orientation))

    def _beat(self, body):
        if self.t0 is not None and not self.done:
            self.core.beat(body, self._t())

    def _ctrl_cb(self, b, m):
        v, w = float(m.linear.x), float(m.angular.z)
        self.cmd_ctrl[b] = (v, w, time.monotonic())
        with self.lock:
            if b in self.stopped or b in self.held or self.done:
                return
            self.restarting.discard(b)          # the new controller is publishing
            lam = self.lam.get(b, 1.0)
        out = Twist()
        out.linear.x, out.angular.z = lam * v, lam * w
        self.cmd_pub[b].publish(out)

    # ------------------------------------------------------------ io for Phase2Core
    def leader_body(self):
        return self.core.leader_body

    def _spawn(self, b, exe, params):
        self.gen[b] += 1
        name = f"{exe}_{self.names[b]}_g{self.gen[b]}"
        pfile = os.path.join(self.out_dir, f"params_{name}.yaml")
        with open(pfile, "w") as f:
            yaml.safe_dump({"/**": {"ros__parameters": params}}, f)
        log = open(os.path.join(self.out_dir, f"ctrl_{name}.log"), "w")
        cmd = [os.path.join(self.exe_dir, exe), "--ros-args", "-r", f"__node:={name}", "--params-file", pfile]
        # same process group as the launch (cluster clean-up kills the group), and die with us
        self.procs[b] = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, preexec_fn=_die_with_parent)
        with self.lock:
            self.restarting.add(b)
        self.get_logger().info(f"[supervisor] t={self._t():.1f} start {name}")

    def kill(self, b):
        p = self.procs.pop(b, None)
        with self.lock:
            self.restarting.add(b)              # the tick sends 0 until a new controller publishes
        if p is None:
            return

        def _stop(p=p):
            try:
                p.send_signal(signal.SIGINT)
                p.wait(3.0)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
        threading.Thread(target=_stop, daemon=True).start()

    def _nearest_s(self, x, y):
        best, bs = float("inf"), 0.0
        for i in range(1440):
            s = -math.pi + 2.0 * math.pi * i / 1440
            cx, cy = self.curve(s)[:2]
            d = (cx - x) ** 2 + (cy - y) ** 2
            if d < best:
                best, bs = d, s
        return bs

    def start_leader(self, b, pose, s_from=None, reproject=True):
        ns = self.names[b]
        p = dict(self.base_leader)
        p.update({"odom_topic": f"/{ns}/odom", "cmd_topic": f"/{ns}/cmd_vel_ctrl", "scan_topic": f"/{ns}/scan",
                  "reproject_after_avoid": bool(reproject),
                  "apf_escape": bool(self.get_parameter("apf_escape").value),
                  "apf_failed_inflate": float(self.get_parameter("apf_failed_inflate").value)})
        if self.core.started:     # take over at the path point nearest to s_from (default: itself)
            ref = s_from if s_from is not None else pose
            p["s0"] = float(self._nearest_s(ref[0], ref[1]))
        self.lead_ref = None      # the old leader's reference is no longer valid
        self._spawn(b, "formation_leader", p)

    def start_follower(self, b, role):
        ns, pb = self.names[b], role["parent_body"]
        if pb == self.core.leader_body:
            pose_t = "/lf_leader/desired_pose" if role.get("virtual") else "/lf_leader/actual_pose"
            ref_t = "/lf_leader/ref_twist"
        else:
            pose_t, ref_t = f"/lf_follower_{pb}/actual_pose", f"/lf_follower_{pb}/ref_twist"
        p = dict(self.base_follower)
        p.update({"robot_id": int(b), "odom_topic": f"/{ns}/odom", "cmd_topic": f"/{ns}/cmd_vel_ctrl",
                  "scan_topic": f"/{ns}/scan", "debug_prefix": f"/lf_follower_{b}",
                  "leader_pose_topic": pose_t, "leader_ref_topic": ref_t,
                  "leader_cmd_topic": f"/{self.names[pb]}/cmd_vel",
                  "offset_d": float(role["d"]), "offset_L": float(role["L"]), "side": float(role["side"]),
                  "apf_escape": bool(self.get_parameter("apf_escape").value),
                  "apf_failed_inflate": float(self.get_parameter("apf_failed_inflate").value)})
        self._spawn(b, "vshape_follower", p)

    def stop_robot(self, b):
        with self.lock:
            self.stopped.add(b)
        self._send(b, 0.0, 0.0)

    def hold_last(self, b):
        v, w, _ = self.cmd_ctrl[b]
        lam = self.lam.get(b, 1.0)
        with self.lock:
            self.held[b] = (lam * v, lam * w)

    def set_actuator(self, b, lam):
        with self.lock:
            self.lam[b] = float(lam)

    def _send(self, b, v, w):
        out = Twist()
        out.linear.x, out.angular.z = float(v), float(w)
        self.cmd_pub[b].publish(out)

    # ------------------------------------------------------------ main loop
    def _tick(self):
        if self.done:
            return
        now = self._now()
        if self.t0 is None:
            if now <= 0.0 or any(b not in self.pose for b in self.bodies):
                return
            if self.t_first is None:
                self.t_first = now
                return
            if now - self.t_first < self.settle:        # robots settle on the ground first
                return
            self.t0 = now
            self.core.start(0.0, dict(self.pose))
            return
        t = self._t()
        with self.lock:
            for b in self.stopped | self.restarting:
                if b not in self.held:
                    self._send(b, 0.0, 0.0)
            for b, (v, w) in self.held.items():
                self._send(b, v, w)
        wall = time.monotonic()
        cmd = {b: (c[0], c[1]) for b, c in self.cmd_ctrl.items()}
        fresh = {b: (c[2] > 0 and wall - c[2] < 0.5 and b not in self.restarting) for b, c in self.cmd_ctrl.items()}
        try:
            self.core.step(t, dict(self.pose), cmd, dict(self.twist), cmd_fresh=fresh, lead_ref=self.lead_ref)
        except Exception:                                # never lose the run to a bookkeeping error
            import traceback
            self.get_logger().error("[supervisor] step failed:\n" + traceback.format_exc())
        while self._n_ev < len(self.core.events):          # log events as they happen
            self.get_logger().info(f"[supervisor] event {self.core.events[self._n_ev]}")
            self._n_ev += 1
        self._k += 1
        if self._k % 4 == 0:                            # 5 Hz: failed robots for the controllers
            fa = PoseArray()
            fa.header.frame_id = "odom"
            fa.poses = []
            for b in sorted(self.core.failed | self.core.retired):
                ps = Pose()
                ps.position.x, ps.position.y = float(self.pose[b][0]), float(self.pose[b][1])
                fa.poses.append(ps)
            self.failed_pub.publish(fa)
        if self._k % 2 == 0:                            # 10 Hz trace
            tr = self.core.trace
            row = [f"{t:.2f}", f"{tr['err_max'][-1]:.4f}", f"{tr['err_mean'][-1]:.4f}", f"{tr['sep'][-1]:.4f}",
                   f"{tr['sep_failed'][-1]:.4f}",
                   str(tr["n_alive"][-1]), str(tr["orphans"][-1]), f"{tr['lead_v'][-1]:.3f}", tr["ranks"][-1]]
            for b in self.bodies:
                x, y, th = self.pose[b]
                row += [f"{x:.3f}", f"{y:.3f}", f"{th:.3f}"]
            self.trace_f.write(",".join(row) + "\n")
        if t >= self.duration:
            self._finish()

    def _finish(self, interrupted=False):
        if self.done:
            return
        self.done = True
        m = self.core.metrics()
        m["tag"] = self.tag
        m["interrupted_at_s"] = round(self._t(), 1) if interrupted else None
        with open(os.path.join(self.out_dir, f"phase2_{self.tag}_metrics.json"), "w") as f:
            json.dump(m, f, indent=1, default=str)
        self.trace_f.close()
        self.get_logger().info(f"[supervisor] metrics: { {k: v for k, v in m.items() if k != 'events'} }")
        self.get_logger().info(f"[supervisor] events: {m['events']}")
        self.shutdown_children()
        if interrupted:
            return
        self.get_logger().info("[supervisor] Run complete")
        raise SystemExit(0)

    def shutdown_children(self):
        for b, p in list(self.procs.items()):
            try:
                p.send_signal(signal.SIGINT)
            except Exception:
                pass
        t_end = time.time() + 3.0
        for p in self.procs.values():
            try:
                p.wait(max(0.1, t_end - time.time()))
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
        self.procs = {}


def main(args=None):
    rclpy.init(args=args)
    node = FormationSupervisor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        if not node.done and node.t0 is not None:       # Ctrl-C: keep what was measured
            try:
                node._finish(interrupted=True)
            except Exception:
                pass
        node.shutdown_children()
        try:
            node.destroy_node()
            rclpy.try_shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
