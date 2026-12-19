#!/usr/bin/env python3
import math
from dataclasses import dataclass

import rclpy
from rclpy.node import Node
from rclpy.time import Time

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32


def wrap_to_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def clamp01(x: float, vmax: float) -> float:
    if x < 0.0:
        return 0.0
    return min(x, vmax)


def clamp_sym(x: float, umax: float) -> float:
    ax = abs(x)
    ax = min(ax, umax)
    return ax if x >= 0.0 else -ax


@dataclass
class LemniscateParams:
    a: float = 20.0
    Tper: float = 100.0
    cx: float = 4.5
    cy: float = 2.0


class LeaderApfTracker(Node):
    def __init__(self):
        super().__init__("leader_apf_tracker")

        # --- Time / loop ---
        self.declare_parameter("control_rate_hz", 50.0)
        rate = float(self.get_parameter("control_rate_hz").value)

        # --- Reference (lemniscate) ---
        self.declare_parameter("path.a", 20.0)
        self.declare_parameter("path.Tper", 100.0)
        self.declare_parameter("path.center_x", 4.5)
        self.declare_parameter("path.center_y", 2.0)
        self.path = LemniscateParams(
            a=float(self.get_parameter("path.a").value),
            Tper=float(self.get_parameter("path.Tper").value),
            cx=float(self.get_parameter("path.center_x").value),
            cy=float(self.get_parameter("path.center_y").value),
        )

        # --- Tracking gains & limits ---
        self.declare_parameter("kLx", 4.8)
        self.declare_parameter("kLy", 4.9)
        self.declare_parameter("kLth", 5.9)
        self.declare_parameter("vLmax", 2.0)
        self.declare_parameter("wLmax", 4.0)
        self.declare_parameter("leader_nonnegative_v", True)

        self.kLx = float(self.get_parameter("kLx").value)
        self.kLy = float(self.get_parameter("kLy").value)
        self.kLth = float(self.get_parameter("kLth").value)
        self.vLmax = float(self.get_parameter("vLmax").value)
        self.wLmax = float(self.get_parameter("wLmax").value)
        self.nonneg_v = bool(self.get_parameter("leader_nonnegative_v").value)

        # --- APF params (mirrors your MATLAB intent) ---
        self.declare_parameter("apf.enabled", True)
        self.declare_parameter("apf.d0", 1.05)
        self.declare_parameter("apf.safety", 0.40)
        self.declare_parameter("apf.eta", 0.20)
        self.declare_parameter("apf.eta_safety", 0.95)
        self.declare_parameter("apf.swirl", 0.02)
        self.declare_parameter("apf.lookahead", 0.35)   # ellL
        self.declare_parameter("apf.alpha_v", 0.25)
        self.declare_parameter("apf.alpha_w", 0.75)
        self.declare_parameter("apf.tau_beta", 0.10)    # beta filter time constant

        self.apf_enabled = bool(self.get_parameter("apf.enabled").value)
        self.apf_d0 = float(self.get_parameter("apf.d0").value)
        self.apf_safety = float(self.get_parameter("apf.safety").value)
        self.apf_eta = float(self.get_parameter("apf.eta").value)
        self.apf_eta_safety = float(self.get_parameter("apf.eta_safety").value)
        self.apf_swirl = float(self.get_parameter("apf.swirl").value)
        self.ell = float(self.get_parameter("apf.lookahead").value)
        self.alpha_v = float(self.get_parameter("apf.alpha_v").value)
        self.alpha_w = float(self.get_parameter("apf.alpha_w").value)
        self.tau_beta = float(self.get_parameter("apf.tau_beta").value)

        # --- State ---
        self.have_odom = False
        self.have_scan = False
        self.x = 0.0
        self.y = 0.0
        self.th = 0.0
        self.scan = None

        self.beta = 0.0
        self.last_time = None

        # --- ROS I/O ---
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.beta_pub = self.create_publisher(Float32, "/lf/debug/beta", 10)

        self.ref_path_pub = self.create_publisher(Path, "/lf/debug/path_ref", 10)
        self.act_path_pub = self.create_publisher(Path, "/lf/debug/path_actual", 10)
        self.ref_path = Path()
        self.act_path = Path()
        self.ref_path.header.frame_id = "odom"
        self.act_path.header.frame_id = "odom"

        self.create_subscription(Odometry, "/odom", self.odom_cb, 20)
        self.create_subscription(LaserScan, "/scan", self.scan_cb, 20)

        self.timer = self.create_timer(1.0 / rate, self.step)

        self.get_logger().info("Leader APF tracker started.")

    def odom_cb(self, msg: Odometry):
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        # yaw from quaternion
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.th = math.atan2(siny_cosp, cosy_cosp)
        self.have_odom = True

    def scan_cb(self, msg: LaserScan):
        self.scan = msg
        self.have_scan = True

    def ref_lemniscate(self, t: float):
        a = self.path.a
        Tper = self.path.Tper
        cx = self.path.cx
        cy = self.path.cy

        s = 2.0 * math.pi * t / Tper
        ds = 2.0 * math.pi / Tper

        x = cx + a * math.sin(s)
        y = cy + a * math.sin(s) * math.cos(s)

        xd = a * math.cos(s) * ds
        yd = a * math.cos(2.0 * s) * ds

        xdd = -a * math.sin(s) * ds * ds
        ydd = -2.0 * a * math.sin(2.0 * s) * ds * ds

        v = math.sqrt(xd * xd + yd * yd) + 1e-9
        th = math.atan2(yd, xd)
        w = (xd * ydd - yd * xdd) / (v * v)

        return x, y, th, v, w

    def apf_force_at_point(self, px: float, py: float):
        """
        Compute APF force (in base frame) at evaluation point p_eval=(px,py),
        using LaserScan points as obstacle points.
        Returns (Fx, Fw_proxy, dmin)
        """
        if (not self.apf_enabled) or (not self.have_scan) or (self.scan is None):
            return 0.0, 0.0, float("inf")

        scan = self.scan
        angle = scan.angle_min
        dmin = float("inf")

        Fx = 0.0
        Fy = 0.0

        # local 90-deg rotation for swirl
        for r in scan.ranges:
            if math.isinf(r) or math.isnan(r):
                angle += scan.angle_increment
                continue
            if r < scan.range_min or r > scan.range_max:
                angle += scan.angle_increment
                continue

            # obstacle point in base frame
            ox = r * math.cos(angle)
            oy = r * math.sin(angle)

            # vector from obstacle to eval point
            dx = px - ox
            dy = py - oy
            n = math.hypot(dx, dy)
            if n < 1e-6:
                angle += scan.angle_increment
                continue

            d = n  # distance to "obstacle point"
            dmin = min(dmin, d)

            if d < self.apf_d0:
                ux = dx / n
                uy = dy / n

                # safety-weighted eta similar to your MATLAB transition idea
                if d <= self.apf_safety:
                    eta = self.apf_eta_safety * (1.0 + 1.5 * max(0.0, (self.apf_safety - d) / max(self.apf_safety, 1e-6)))
                else:
                    transition = (self.apf_d0 - d) / max(self.apf_d0 - self.apf_safety, 1e-6)
                    eta = self.apf_eta + (self.apf_eta_safety - self.apf_eta) * transition

                # repulsion magnitude (same functional shape as your MATLAB)
                rep = eta * (1.0 / max(d, 1e-6) - 1.0 / self.apf_d0) * (1.0 / max(d, 1e-6) ** 2)

                # swirl term tangential to repulsion direction
                # rotate (ux,uy) by +90deg -> (-uy, ux)
                tanx = -uy
                tany = ux
                swirl = self.apf_swirl * (1.0 / max(d, 1e-6))

                Fx += rep * ux + swirl * tanx
                Fy += rep * uy + swirl * tany

            angle += scan.angle_increment

        # In your MATLAB, you add APF_x to v and APF_w-proxy to w.
        # A simple and effective proxy: use lateral component as turn encouragement.
        # (Equivalent intuition: positive Fy -> turn left, negative -> turn right)
        Fw_proxy = Fy

        return Fx, Fw_proxy, dmin

    def step(self):
        if not self.have_odom:
            return

        now = self.get_clock().now()
        if self.last_time is None:
            self.last_time = now
            return
        dt = (now - self.last_time).nanoseconds * 1e-9
        if dt <= 0.0:
            return
        self.last_time = now

        # elapsed time for reference (seconds since node start)
        t = now.nanoseconds * 1e-9

        # --- reference ---
        xd, yd, thd, vd, wd = self.ref_lemniscate(t)

        # --- tracking errors in body frame ---
        dx = xd - self.x
        dy = yd - self.y
        ex = math.cos(self.th) * dx + math.sin(self.th) * dy
        ey = -math.sin(self.th) * dx + math.cos(self.th) * dy
        eth = wrap_to_pi(thd - self.th)

        v_track = vd * math.cos(eth) + self.kLx * ex
        w_track = wd + self.kLy * ey + self.kLth * eth

        # --- APF current + lookahead ---
        Fx_c, Fw_c, dmin_c = self.apf_force_at_point(0.0, 0.0)
        Fx_l, Fw_l, dmin_l = self.apf_force_at_point(self.ell, 0.0)

        dmin = min(dmin_c, dmin_l)
        beta_raw = 0.0 if math.isinf(dmin) else max(0.0, min(1.0, (self.apf_d0 - dmin) / self.apf_d0))

        # beta low-pass filter (tau_beta)
        tau = max(self.tau_beta, 1e-4)
        self.beta = self.beta + (dt / tau) * (beta_raw - self.beta)
        self.beta = max(0.0, min(1.0, self.beta))

        # blended APF
        Fx = (1.0 - self.alpha_v) * Fx_c + self.alpha_v * Fx_l
        Fw = (1.0 - self.alpha_w) * Fw_c + self.alpha_w * Fw_l

        # --- command combine ---
        v_cmd = v_track + self.beta * Fx
        w_cmd = w_track + self.beta * 0.9 * Fw

        # --- saturation ---
        if self.nonneg_v:
            v_cmd = clamp01(v_cmd, self.vLmax)
        else:
            v_cmd = max(-self.vLmax, min(self.vLmax, v_cmd))

        w_cmd = clamp_sym(w_cmd, self.wLmax)

        # publish cmd_vel
        tw = Twist()
        tw.linear.x = float(v_cmd)
        tw.angular.z = float(w_cmd)
        self.cmd_pub.publish(tw)

        # debug beta
        bmsg = Float32()
        bmsg.data = float(self.beta)
        self.beta_pub.publish(bmsg)

        # publish paths (downsample implicitly by timer rate)
        self.publish_paths(now, xd, yd)

    def publish_paths(self, now: Time, xd: float, yd: float):
        # reference
        psr = PoseStamped()
        psr.header.stamp = now.to_msg()
        psr.header.frame_id = "odom"
        psr.pose.position.x = float(xd)
        psr.pose.position.y = float(yd)
        psr.pose.orientation.w = 1.0
        self.ref_path.header.stamp = now.to_msg()
        self.ref_path.poses.append(psr)
        if len(self.ref_path.poses) > 5000:
            self.ref_path.poses = self.ref_path.poses[-5000:]
        self.ref_path_pub.publish(self.ref_path)

        # actual
        psa = PoseStamped()
        psa.header.stamp = now.to_msg()
        psa.header.frame_id = "odom"
        psa.pose.position.x = float(self.x)
        psa.pose.position.y = float(self.y)
        psa.pose.orientation.w = 1.0
        self.act_path.header.stamp = now.to_msg()
        self.act_path.poses.append(psa)
        if len(self.act_path.poses) > 5000:
            self.act_path.poses = self.act_path.poses[-5000:]
        self.act_path_pub.publish(self.act_path)


def main():
    rclpy.init()
    node = LeaderApfTracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Ensure we don't throw on shutdown during SIGINT
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()

