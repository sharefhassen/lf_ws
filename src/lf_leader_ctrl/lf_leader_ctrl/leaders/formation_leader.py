#!/usr/bin/env python3
"""
formation_leader.py -- curve-agnostic leader for the N-agent benchmark.

Identical control law, APF, convergence boost and phase logic to the frozen
LemniscateLeader (it subclasses it); only the reference curve changes:

  curve:  circle | gerono (= the Set B lemniscate) | bernoulli
  size:   circle radius R, or lemniscate parameter a  [m]
  s0:     initial phase (spawn the leader at curve(s0), aligned with its tangent)

Publishes /lf_leader/ref_twist (geometry_msgs/Twist): the path reference (v_d, w_d)
of every control step. Followers use it for the velocity heading reference, so the
formation geometry follows the PATH and not the leader's avoidance manoeuvres.

The frozen lemniscate_leader.py is untouched, so Set B regression runs still
use exactly the old code.
"""
import math

import rclpy
from geometry_msgs.msg import PoseStamped, Twist, PoseArray
from rclpy.qos import qos_profile_sensor_data

from lf_leader_ctrl.common.benchmark import CURVES
from lf_leader_ctrl.leaders.lemniscate_leader import LemniscateLeader, wrap_to_pi



def failed_points(node, front_half, d0):
    """Virtual obstacle points for failed robots (/lf_failed_robots, published by the Phase 2
    supervisor): one point per failed robot, `apf_failed_inflate` m in front of its centre along
    the line of sight, so the APF keeps that much more room than the robot's own surface needs.
    Empty when nothing has failed."""
    import math as _m
    out = []
    infl = float(node.get_parameter("apf_failed_inflate").value)
    if infl <= 0.0 or not getattr(node, "failed_xy", None):
        return out
    c, s = _m.cos(node.th), _m.sin(node.th)
    for fx, fy in node.failed_xy:
        dx, dy = fx - node.x, fy - node.y
        dist = _m.hypot(dx, dy)
        if dist < 1e-6:
            continue
        r = max(0.05, dist - infl)
        bx, by = c * dx + s * dy, -s * dx + c * dy
        ang = _m.atan2(by, bx)
        if abs(ang) <= front_half and r <= d0:
            out.append((r, _m.cos(ang), _m.sin(ang)))
    return out

class FormationLeader(LemniscateLeader):

    def __init__(self):
        super().__init__()
        self.declare_parameter("curve", "circle")
        self.declare_parameter("size", 4.5)
        self.declare_parameter("s0", 0.0)

        name = str(self.get_parameter("curve").value).strip().lower()
        if name not in CURVES:
            raise ValueError(f"Unknown curve '{name}' (expected one of {sorted(CURVES)})")
        self.curve = CURVES[name](float(self.get_parameter("size").value))
        self.s = wrap_to_pi(float(self.get_parameter("s0").value))

        # Obstacles are shown by world_obstacles_publisher (parsed from the
        # generated world file); the parent's hard-coded Set B markers are dropped.
        self._obstacles = []
        self.ref_twist_pub = self.create_publisher(Twist, "/lf_leader/ref_twist", 10)

        # Teammate-aware APF, same rule as the followers: a LiDAR return within
        # mate_radius of a follower counts only inside apf_d0_mate. n_robots = 0 keeps
        # the frozen behaviour (every return is an obstacle). Without it the leader
        # avoided its own followers during obstacle passes (phase1b offset outliers).
        self.declare_parameter("n_robots", 0)
        self.declare_parameter("mate_radius", 0.25)
        self.declare_parameter("apf_d0_mate", 0.45)
        self.declare_parameter("mate_timeout", 1.0)    # [s] silent teammate -> obstacle again
        self.declare_parameter("apf_failed_inflate", 0.0)    # [m] keep-out around failed robots
        self.failed_xy = []
        self.create_subscription(PoseArray, "/lf_failed_robots",
                                 lambda m: setattr(self, "failed_xy",
                                                   [(p.position.x, p.position.y) for p in m.poses]), 10)
        self.mates, self._mate_t = {}, {}
        for j in range(1, int(self.get_parameter("n_robots").value)):
            self.create_subscription(PoseStamped, f"/lf_follower_{j}/actual_pose",
                                     lambda m, j=j: self._mate_cb(j, m), qos_profile_sensor_data)

        # Nearest non-teammate LiDAR point (layer-independent): x = distance [m] (inf = none
        # within 1.2 m), y = bearing [deg] from the heading. Used by the followers' leader_hold.
        from geometry_msgs.msg import Vector3
        self._obs_pub = self.create_publisher(Vector3, "/lf_leader/obs_nearest", 10)
        self._obs_k = 0                                   # published every 5th control step

        self.declare_parameter("safety_layer", "apf")
        if str(self.get_parameter("safety_layer").value) == "cbf":
            from lf_leader_ctrl.safety.cbf_qp import install_cbf
            install_cbf(self)
        elif str(self.get_parameter("safety_layer").value) == "bas":
            from lf_leader_ctrl.safety.bas_filter import install_bas
            install_bas(self)
        self.get_logger().info(
            f"FormationLeader: curve={name} size={self.get_parameter('size').value} "
            f"s0={self.s:.3f} v_path_nom={self.get_parameter('v_path_nom').value}")

    def _publish_obs_nearest(self):
        from geometry_msgs.msg import Vector3
        from lf_leader_ctrl.safety.cbf_qp import body_points
        try:
            pts = body_points(getattr(self, "scan", None), 1.2, mates=list(self.mates.values()),
                              pose=(float(self.x), float(self.y), float(self.th)),
                              mate_radius=float(self.get_parameter("mate_radius").value))
        except Exception:
            return
        pts = [(ox, oy) for ox, oy, m in pts if not m]
        msg = Vector3()
        if pts:
            ox, oy = min(pts, key=lambda p: p[0] ** 2 + p[1] ** 2)
            msg.x, msg.y = math.hypot(ox, oy), math.degrees(math.atan2(oy, ox))
        else:
            msg.x, msg.y = float("inf"), 0.0
        self._obs_pub.publish(msg)

    def _scan_points_front(self, scan, front_half_angle_rad: float, d0: float):
        return self._scan_points_front_mates(scan, front_half_angle_rad, d0) + \
            failed_points(self, front_half_angle_rad, d0)

    def _scan_points_front_mates(self, scan, front_half_angle_rad: float, d0: float):
        pts = super()._scan_points_front(scan, front_half_angle_rad, d0)
        if not self.mates:
            return pts
        c, s = math.cos(self.th), math.sin(self.th)
        mates_b = [(c * (mx - self.x) + s * (my - self.y), -s * (mx - self.x) + c * (my - self.y))
                   for mx, my in self.mates.values()]
        rm = float(self.get_parameter("mate_radius").value)
        d0m = float(self.get_parameter("apf_d0_mate").value)
        return [(r, ux, uy) for r, ux, uy in pts
                if r < d0m or not any(math.hypot(r * ux - bx, r * uy - by) < rm for bx, by in mates_b)]

    def _publish_ref(self, v: float, w: float):
        m = Twist()
        m.linear.x = float(v)
        m.angular.z = float(w)
        self.ref_twist_pub.publish(m)

    # ---- reference: same signatures as the parent's lemniscate functions ----
    def _lemniscate_xy(self, s: float):
        x, y = self.curve(s)[:2]
        return (float(self.get_parameter("cx").value) + x,
                float(self.get_parameter("cy").value) + y)

    def ref_lemniscate_phase(self, s: float, v_path: float):
        x, y, dxds, dyds, d2xds2, d2yds2 = self.curve(s)
        g = math.hypot(dxds, dyds) + 1e-9
        kappa = (dxds * d2yds2 - dyds * d2xds2) / (g ** 3)
        v = max(0.0, v_path)
        self._publish_ref(v, kappa * v)
        return (float(self.get_parameter("cx").value) + x,
                float(self.get_parameter("cy").value) + y,
                math.atan2(dyds, dxds), v, kappa * v, v / g)

    def ref_lemniscate_time(self, t: float):
        Tper = float(self.get_parameter("Tper").value)
        ds = 2.0 * math.pi / Tper
        s = float(self.get_parameter("s0").value) + ds * t
        x, y, dxds, dyds, d2xds2, d2yds2 = self.curve(s)
        xd, yd = dxds * ds, dyds * ds
        xdd, ydd = d2xds2 * ds * ds, d2yds2 * ds * ds
        v = math.hypot(xd, yd) + 1e-9
        self._publish_ref(v, (xd * ydd - yd * xdd) / (v * v))
        return (float(self.get_parameter("cx").value) + x,
                float(self.get_parameter("cy").value) + y,
                math.atan2(yd, xd), v, (xd * ydd - yd * xdd) / (v * v))


def _mate_cb(self, j, m):
    self.mates[j] = (float(m.pose.position.x), float(m.pose.position.y))
    self._mate_t[j] = self.get_clock().now().nanoseconds * 1e-9


def _step_pruned(self):
    if self.mates:
        now = self.get_clock().now().nanoseconds * 1e-9
        tmo = float(self.get_parameter("mate_timeout").value)
        for j in [j for j, tj in self._mate_t.items() if now - tj > tmo]:
            self.mates.pop(j, None)
            self._mate_t.pop(j, None)
    LemniscateLeader.step(self)
    self._obs_k += 1
    if self._obs_k % 5 == 0:
        self._publish_obs_nearest()


FormationLeader._mate_cb = _mate_cb
FormationLeader.step = _step_pruned


def main():
    rclpy.init()
    node = FormationLeader()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if rclpy.ok():
                node.cmd_pub.publish(Twist())
        except Exception:
            pass
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
