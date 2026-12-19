#!/usr/bin/env python3
import math
from typing import List, Tuple, Optional

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist, PoseStamped, Vector3Stamped
from std_msgs.msg import Float64, Bool
from visualization_msgs.msg import MarkerArray, Marker


def wrap_to_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    s = 2.0 * (w * z + x * y)
    c = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(s, c)


def quat_from_yaw(yaw: float) -> Tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5))



def apf_escape(v_cmd, w_cmd, pts, dmin, d_stop, side, v_esc=0.07):
    """Escape from the APF stop zone (dmin < d_stop), where the plain law gives v = 0 for as long
    as the robot stays there: a deadlock when a stopped robot / obstacle sits between the robot
    and its goal. Obstacle ahead (|bearing| < 35 deg): turn away in place. Obstacle to the side:
    creep forward while turning away, so the robot slides along it instead of waiting."""
    import math as _m
    if not pts or dmin >= d_stop:
        return v_cmd, w_cmd
    r, ux, uy = min(pts)
    b = _m.atan2(uy, ux)
    away = -1.0 if b > 0.0 else 1.0
    if abs(b) < 1e-3:
        away = float(side)
    if abs(b) < _m.radians(35.0):
        return 0.0, away * 1.0
    return v_esc, away * 0.3

class LemniscateLeader(Node):

    def __init__(self):
        super().__init__("lemniscate_leader")

        # Topics / debug
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("cmd_topic", "/cmd_vel")
        self.declare_parameter("scan_topic", "/scan")
        self.declare_parameter("debug_prefix", "/lf_leader")

        # Mode
        self.declare_parameter("ref_mode", "phase")
        self.declare_parameter("freeze_phase_in_avoidance", False)

        # Path publishing
        self.declare_parameter("path_publish_hz", 5.0)
        self.declare_parameter("path_max_poses", 2000)

        # Lemniscate
        self.declare_parameter("a", 3.0)
        self.declare_parameter("Tper", 120.0)
        self.declare_parameter("cx", 0.0)
        self.declare_parameter("cy", 0.0)

        # Phase mode
        self.declare_parameter("v_path_nom", 0.14)
        self.declare_parameter("phase_reproject_window", 1.2)
        self.declare_parameter("phase_reproject_steps", 121)
        # re-project the phase to the nearest path point after an avoidance manoeuvre. Off for a
        # leader that takes over in a staged handover: its reference must keep running ahead
        # (it is the formation's virtual leader) instead of jumping back to the robot.
        self.declare_parameter("reproject_after_avoid", True)

        # Tracking gains
        self.declare_parameter("kx", 1.4)
        self.declare_parameter("ky", 6.5)
        self.declare_parameter("kth", 6.0)

        self.declare_parameter("vmax", 0.22)
        self.declare_parameter("wmax", 2.5)
        self.declare_parameter("forward_only", True)

        # APF
        self.declare_parameter("apf_enable", True)
        self.declare_parameter("apf_front_angle_deg", 140.0)
        self.declare_parameter("apf_d0", 0.9)
        self.declare_parameter("apf_d_safe", 0.5)
        self.declare_parameter("apf_d_stop", 0.28)
        self.declare_parameter("apf_k_att", 1.0)
        self.declare_parameter("apf_k_rep", 0.18)
        self.declare_parameter("apf_k_tan", 0.60)
        self.declare_parameter("apf_k_v", 0.8)
        self.declare_parameter("apf_k_w", 3.0)
        self.declare_parameter("apf_vmax_avoid", 0.22)
        self.declare_parameter("apf_side_mode", "auto")
        self.declare_parameter("apf_clear_hysteresis", 0.15)
        self.declare_parameter("apf_clear_time", 0.6)
        self.declare_parameter("apf_ema_alpha", 0.35)
        self.declare_parameter("apf_min_escape_v", 0.07)
        self.declare_parameter("apf_min_escape_w", 1.45)
        # escape from the APF stop zone (Phase 2: a stopped robot on the path); off = frozen Phase 1
        self.declare_parameter("apf_escape", False)

        # Post-avoidance convergence boost
        self.declare_parameter("converge_boost_kx", 3.5)
        self.declare_parameter("converge_boost_ky", 5.0)
        self.declare_parameter("converge_boost_kth", 2.5)
        self.declare_parameter("converge_boost_duration", 5.5)
        self.declare_parameter("converge_boost_err_thresh", 0.12)

        # Internal state
        self.x = 0.0
        self.y = 0.0
        self.th = 0.0
        self.have_odom = False
        self.last_odom_stamp = None
        self.t0 = None
        self.last_step_time = None
        self.scan: Optional[LaserScan] = None
        self.have_scan = False
        self.avoiding = False
        self._avoiding_prev = False
        self.avoid_side_sign = +1
        self._clear_start_t: Optional[float] = None
        self._fobs_x = 0.0
        self._fobs_y = 0.0
        self.s = 0.0
        self._path_pub_period = 1.0 / max(1e-6, float(self.get_parameter("path_publish_hz").value))
        self._last_path_pub_t: Optional[float] = None

        # Convergence boost state
        self._converge_boost_active = False
        self._converge_boost_start_t: Optional[float] = None

        # Obstacles matching world file
        self._obstacles = [
            (1.6,   1.2, 0.15),
            (-2.0,  1.5, 0.15),
            (-1.6,  -1.2, 0.15),
            (2.0,   -1.5, 0.15),
        ]

        # IO
        odom_topic = self.get_parameter("odom_topic").value
        cmd_topic  = self.get_parameter("cmd_topic").value
        scan_topic = self.get_parameter("scan_topic").value
        dbg        = self.get_parameter("debug_prefix").value

        self.odom_sub = self.create_subscription(Odometry, odom_topic, self.odom_cb, qos_profile_sensor_data)
        self.scan_sub = self.create_subscription(LaserScan, scan_topic, self.scan_cb, qos_profile_sensor_data)
        self.cmd_pub  = self.create_publisher(Twist, cmd_topic, 10)

        self.des_pose_pub = self.create_publisher(PoseStamped, f"{dbg}/desired_pose", 10)
        self.act_pose_pub = self.create_publisher(PoseStamped, f"{dbg}/actual_pose", 10)
        self.des_path_pub = self.create_publisher(Path, f"{dbg}/desired_path", 10)
        self.act_path_pub = self.create_publisher(Path, f"{dbg}/actual_path", 10)
        self.err_vec_pub  = self.create_publisher(Vector3Stamped, f"{dbg}/error/vector", 10)
        self.err_norm_pub = self.create_publisher(Float64, f"{dbg}/error_norm", 10)
        self.err_dist_pub = self.create_publisher(Float64, f"{dbg}/error/distance", 10)
        self.err_theta_pub = self.create_publisher(Float64, f"{dbg}/error/theta", 10)
        self.avoiding_pub = self.create_publisher(Bool, f"{dbg}/apf/avoiding", 10)
        self.dmin_pub     = self.create_publisher(Float64, f"{dbg}/apf/dmin", 10)

        self.obstacle_marker_pub = self.create_publisher(MarkerArray, f"{dbg}/obstacles", 10)
        self._marker_timer = self.create_timer(1.0, self._publish_obstacle_markers)

        self.des_path = Path()
        self.act_path = Path()
        self.des_path.header.frame_id = "odom"
        self.act_path.header.frame_id = "odom"

        self.dt = 0.02
        self.timer = self.create_timer(self.dt, self.step)

        self.get_logger().info(f"Subscribing: {odom_topic} | Publishing: {cmd_topic}")
        self.get_logger().info(f"LaserScan: {scan_topic}")
        self.get_logger().info(f"Debug topics under: {dbg}/ ...")
        self.get_logger().info(f"ref_mode: {self.get_parameter('ref_mode').value}")

    # --------------------------
    # Obstacle markers
    # --------------------------
    def _publish_obstacle_markers(self):
        arr = MarkerArray()
        for i, (ox, oy, r) in enumerate(self._obstacles):
            m = Marker()
            m.header.frame_id = "odom"
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns = "obstacles"
            m.id = i
            m.type = Marker.CYLINDER
            m.action = Marker.ADD
            m.pose.position.x = ox
            m.pose.position.y = oy
            m.pose.position.z = 0.3
            m.pose.orientation.w = 1.0
            m.scale.x = r * 2.0
            m.scale.y = r * 2.0
            m.scale.z = 0.6
            m.color.r = 1.0
            m.color.g = 0.4
            m.color.b = 0.0
            m.color.a = 0.8
            arr.markers.append(m)
        self.obstacle_marker_pub.publish(arr)

    # --------------------------
    # Callbacks
    # --------------------------
    def odom_cb(self, msg: Odometry):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.x  = float(p.x)
        self.y  = float(p.y)
        self.th = yaw_from_quat(float(q.x), float(q.y), float(q.z), float(q.w))
        self.have_odom = True
        self.last_odom_stamp = msg.header.stamp

        if self.t0 is None:
            self.t0 = self.get_clock().now()
            self.last_step_time = self.t0

        act = PoseStamped()
        act.header.stamp = msg.header.stamp
        act.header.frame_id = "odom"
        act.pose = msg.pose.pose
        self.act_pose_pub.publish(act)

    def scan_cb(self, msg: LaserScan):
        self.scan = msg
        self.have_scan = True

    # --------------------------
    # Reference (lemniscate)
    # --------------------------
    def _lemniscate_xy(self, s: float) -> Tuple[float, float]:
        a  = float(self.get_parameter("a").value)
        cx = float(self.get_parameter("cx").value)
        cy = float(self.get_parameter("cy").value)
        return cx + a * math.sin(s), cy + a * math.sin(s) * math.cos(s)

    def ref_lemniscate_time(self, t: float):
        a    = float(self.get_parameter("a").value)
        Tper = float(self.get_parameter("Tper").value)
        cx   = float(self.get_parameter("cx").value)
        cy   = float(self.get_parameter("cy").value)
        s  = 2.0 * math.pi * t / Tper
        ds = 2.0 * math.pi / Tper
        x   = cx + a * math.sin(s)
        y   = cy + a * math.sin(s) * math.cos(s)
        xd  = a * math.cos(s) * ds
        yd  = a * math.cos(2.0 * s) * ds
        xdd = -a * math.sin(s) * (ds ** 2)
        ydd = -2.0 * a * math.sin(2.0 * s) * (ds ** 2)
        v   = math.sqrt(xd * xd + yd * yd) + 1e-9
        thd = math.atan2(yd, xd)
        w   = (xd * ydd - yd * xdd) / (v * v)
        return x, y, thd, v, w

    def ref_lemniscate_phase(self, s: float, v_path: float):
        a  = float(self.get_parameter("a").value)
        cx = float(self.get_parameter("cx").value)
        cy = float(self.get_parameter("cy").value)
        x     = cx + a * math.sin(s)
        y     = cy + a * math.sin(s) * math.cos(s)
        dxds  = a * math.cos(s)
        dyds  = a * math.cos(2.0 * s)
        d2xds2 = -a * math.sin(s)
        d2yds2 = -2.0 * a * math.sin(2.0 * s)
        thd   = math.atan2(dyds, dxds)
        g     = math.sqrt(dxds * dxds + dyds * dyds) + 1e-9
        kappa = (dxds * d2yds2 - dyds * d2xds2) / (g ** 3)
        v     = max(0.0, v_path)
        w     = kappa * v
        s_dot = v / g
        return x, y, thd, v, w, s_dot

    @staticmethod
    def clamp(x: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, x))

    # --------------------------
    # APF
    # --------------------------
    def _scan_points_front(self, scan: LaserScan, front_half_angle_rad: float, d0: float):
        pts = []
        a_min = float(scan.angle_min)
        a_inc = float(scan.angle_increment)
        for i, r in enumerate(scan.ranges):
            if not math.isfinite(r):
                continue
            r = float(r)
            if r <= 0.0:
                continue
            ang = wrap_to_pi(a_min + i * a_inc)
            if abs(ang) > front_half_angle_rad:
                continue
            if r > d0 or r < float(scan.range_min) or r > float(scan.range_max):
                continue
            pts.append((r, math.cos(ang), math.sin(ang)))
        return pts

    def _compute_apf_force_robot(self, ex: float, ey: float):
        if (not self.have_scan) or (self.scan is None):
            return 0.0, 0.0, float("inf"), []
        scan = self.scan
        front_half = math.radians(float(self.get_parameter("apf_front_angle_deg").value) * 0.5)
        d0    = float(self.get_parameter("apf_d0").value)
        k_att = float(self.get_parameter("apf_k_att").value)
        k_rep = float(self.get_parameter("apf_k_rep").value)
        k_tan = float(self.get_parameter("apf_k_tan").value)
        pts = self._scan_points_front(scan, front_half, d0)
        if not pts:
            return k_att * ex, k_att * ey, float("inf"), []
        dmin = min(p[0] for p in pts)
        Fx = k_att * ex
        Fy = k_att * ey
        sign = self.avoid_side_sign
        Frx = Fry = Ftx = Fty = 0.0
        for (r, ux, uy) in pts:
            mag  = (1.0 / r - 1.0 / d0) / (r * r) * k_rep
            Frx += -mag * ux
            Fry += -mag * uy
            Ftx += sign * k_tan * mag * (-uy)
            Fty += sign * k_tan * mag * ux
        Fx += Frx + Ftx
        Fy += Fry + Fty
        return Fx, Fy, dmin, pts

    def _select_avoid_side_on_entry(self, pts, ey: float):
        mode = str(self.get_parameter("apf_side_mode").value).strip().lower()
        if mode == "left":
            self.avoid_side_sign = +1; return
        if mode == "right":
            self.avoid_side_sign = -1; return
        if pts:
            y_sum = sum(r * uy for (r, _, uy) in pts)
            if abs(y_sum) > 1e-6:
                self.avoid_side_sign = -1 if (y_sum > 0.0) else +1
                return
        self.avoid_side_sign = +1 if (ey >= 0.0) else -1

    # --------------------------
    # Phase re-projection
    # --------------------------
    def _reproject_phase_to_nearest(self):
        win   = float(self.get_parameter("phase_reproject_window").value)
        steps = max(21, int(self.get_parameter("phase_reproject_steps").value) | 1)
        s0 = self.s
        best_s, best_d2 = s0, float("inf")
        for i in range(steps):
            alpha = -win + (2.0 * win) * (i / (steps - 1))
            si = s0 + alpha
            xi, yi = self._lemniscate_xy(si)
            d2 = (xi - self.x) ** 2 + (yi - self.y) ** 2
            if d2 < best_d2:
                best_d2, best_s = d2, si
        self.s = wrap_to_pi(best_s)

    # --------------------------
    # Paths
    # --------------------------
    def _trim_paths(self):
        max_n = int(self.get_parameter("path_max_poses").value)
        if max_n <= 0:
            return
        if len(self.act_path.poses) > max_n:
            self.act_path.poses = self.act_path.poses[-max_n:]
        if len(self.des_path.poses) > max_n:
            self.des_path.poses = self.des_path.poses[-max_n:]

    # --------------------------
    # Main loop
    # --------------------------
    def step(self):
        if (not self.have_odom) or (self.t0 is None) or (self.last_odom_stamp is None):
            return

        now = self.get_clock().now()
        if self.last_step_time is None:
            self.last_step_time = now
        dt_real = (now - self.last_step_time).nanoseconds * 1e-9
        self.last_step_time = now
        dt_real = max(0.0, min(0.1, dt_real))
        t = (now - self.t0).nanoseconds * 1e-9

        ref_mode = str(self.get_parameter("ref_mode").value).strip().lower()

        if ref_mode == "phase":
            v_nom = self.clamp(float(self.get_parameter("v_path_nom").value),
                               0.0, float(self.get_parameter("vmax").value))
            xd, yd, thd, vd, wd, s_dot = self.ref_lemniscate_phase(self.s, v_nom)
        else:
            xd, yd, thd, vd, wd = self.ref_lemniscate_time(t)
            s_dot = 0.0

        # Tracking errors
        dx  = xd - self.x
        dy  = yd - self.y
        ex  = math.cos(self.th) * dx + math.sin(self.th) * dy
        ey  = -math.sin(self.th) * dx + math.cos(self.th) * dy
        eth = wrap_to_pi(thd - self.th)
        e_dist = math.hypot(ex, ey)

        # Gains (may be boosted post-avoidance)
        kx  = float(self.get_parameter("kx").value)
        ky  = float(self.get_parameter("ky").value)
        kth = float(self.get_parameter("kth").value)

        # --------------------------
        # Post-avoidance convergence boost
        # --------------------------
        if self._converge_boost_active:
            boost_dur    = float(self.get_parameter("converge_boost_duration").value)
            boost_thresh = float(self.get_parameter("converge_boost_err_thresh").value)
            elapsed = t - self._converge_boost_start_t if self._converge_boost_start_t else 0.0

            if elapsed > boost_dur or e_dist < boost_thresh:
                # Error is small enough or time expired — deactivate boost
                self._converge_boost_active = False
                self.get_logger().info(
                    f"Convergence boost ended — error={e_dist:.3f}m elapsed={elapsed:.1f}s")
            else:
                kx  *= float(self.get_parameter("converge_boost_kx").value)
                ky  *= float(self.get_parameter("converge_boost_ky").value)
                kth *= float(self.get_parameter("converge_boost_kth").value)

        vmax = float(self.get_parameter("vmax").value)
        wmax = float(self.get_parameter("wmax").value)
        forward_only = bool(self.get_parameter("forward_only").value)

        v_track = vd * math.cos(eth) + kx * ex
        w_track = wd + ky * ey + kth * eth

        if forward_only:
            v_track = self.clamp(v_track, 0.0, vmax)
        else:
            v_track = self.clamp(v_track, -vmax, vmax)
        w_track = self.clamp(w_track, -wmax, wmax)

        # APF avoidance
        apf_enable = bool(self.get_parameter("apf_enable").value)
        d_safe     = float(self.get_parameter("apf_d_safe").value)
        d_stop     = float(self.get_parameter("apf_d_stop").value)
        clear_h    = float(self.get_parameter("apf_clear_hysteresis").value)
        clear_time = float(self.get_parameter("apf_clear_time").value)

        Fx = Fy = 0.0
        dmin = float("inf")
        pts_used = []

        if apf_enable:
            Fx_raw, Fy_raw, dmin_raw, pts_used = self._compute_apf_force_robot(ex, ey)
            dmin = dmin_raw

            if (not self.avoiding) and (dmin < d_safe):
                self.avoiding = True
                self._clear_start_t = None
                self._select_avoid_side_on_entry(pts_used, ey)

            if self.avoiding:
                if dmin > (d_safe + clear_h):
                    if self._clear_start_t is None:
                        self._clear_start_t = t
                    elif (t - self._clear_start_t) >= clear_time:
                        self.avoiding = False
                        self._clear_start_t = None
                else:
                    self._clear_start_t = None

            alpha = self.clamp(float(self.get_parameter("apf_ema_alpha").value), 0.0, 1.0)
            self._fobs_x = (1.0 - alpha) * self._fobs_x + alpha * Fx_raw
            self._fobs_y = (1.0 - alpha) * self._fobs_y + alpha * Fy_raw
            Fx = self._fobs_x
            Fy = self._fobs_y

        # Detect end of avoidance
        prev = self._avoiding_prev
        self._avoiding_prev = self.avoiding
        ended_avoidance = (prev is True) and (self.avoiding is False)

        if ended_avoidance:
            self._fobs_x = 0.0
            self._fobs_y = 0.0
            if ref_mode == "phase" and bool(self.get_parameter("reproject_after_avoid").value):
                self._reproject_phase_to_nearest()
            # Activate convergence boost
            self._converge_boost_active = True
            self._converge_boost_start_t = t
            self.get_logger().info("Avoidance ended — convergence boost activated")

        # Blend tracking and avoidance
        v_cmd = v_track
        w_cmd = w_track

        if apf_enable and self.avoiding:
            phi   = math.atan2(Fy, Fx)
            fmag  = math.hypot(Fx, Fy)

            apf_k_v      = float(self.get_parameter("apf_k_v").value)
            apf_k_w      = float(self.get_parameter("apf_k_w").value)
            apf_vmax_avoid = float(self.get_parameter("apf_vmax_avoid").value)
            min_escape_v = float(self.get_parameter("apf_min_escape_v").value)
            min_escape_w = float(self.get_parameter("apf_min_escape_w").value)

            w_avoid = self.clamp(apf_k_w * wrap_to_pi(phi), -wmax, wmax)
            v_avoid = self.clamp(apf_k_v * fmag * max(0.0, math.cos(phi)),
                                 0.0, min(vmax, apf_vmax_avoid))

            if dmin < d_stop:
                v_avoid = 0.0

            if dmin >= d_safe:
                blend = 0.3
            else:
                denom = max(1e-6, (d_safe - d_stop))
                blend = self.clamp((d_safe - dmin) / denom, 0.0, 1.0)

            v_cmd = (1.0 - blend) * v_track + blend * v_avoid
            w_cmd = (1.0 - blend) * w_track + blend * w_avoid

            if dmin > d_stop:
                if abs(w_cmd) < min_escape_w and v_cmd < min_escape_v:
                    w_cmd = self.avoid_side_sign * min_escape_w
                    v_cmd = min_escape_v
            if bool(self.get_parameter("apf_escape").value):
                v_cmd, w_cmd = apf_escape(v_cmd, w_cmd, pts_used, dmin, d_stop, self.avoid_side_sign)

        # Final saturation
        if forward_only:
            v_cmd = self.clamp(v_cmd, 0.0, vmax)
        else:
            v_cmd = self.clamp(v_cmd, -vmax, vmax)
        w_cmd = self.clamp(w_cmd, -wmax, wmax)

        # Phase progression
        if ref_mode == "phase":
            freeze = bool(self.get_parameter("freeze_phase_in_avoidance").value)
            if not (freeze and self.avoiding):
                self.s = wrap_to_pi(self.s + s_dot * dt_real)

        # Publish cmd
        cmd = Twist()
        cmd.linear.x  = float(v_cmd)
        cmd.angular.z = float(w_cmd)
        self.cmd_pub.publish(cmd)

        # Publish paths
        now_msg = self.last_odom_stamp
        des = PoseStamped()
        des.header.stamp    = now_msg
        des.header.frame_id = "odom"
        des.pose.position.x = float(xd)
        des.pose.position.y = float(yd)
        des.pose.position.z = 0.0
        qx, qy, qz, qw = quat_from_yaw(thd)
        des.pose.orientation.x = qx
        des.pose.orientation.y = qy
        des.pose.orientation.z = qz
        des.pose.orientation.w = qw
        self.des_pose_pub.publish(des)

        act = PoseStamped()
        act.header.stamp    = now_msg
        act.header.frame_id = "odom"
        act.pose.position.x = float(self.x)
        act.pose.position.y = float(self.y)
        act.pose.position.z = 0.0
        qx, qy, qz, qw = quat_from_yaw(self.th)
        act.pose.orientation.x = qx
        act.pose.orientation.y = qy
        act.pose.orientation.z = qz
        act.pose.orientation.w = qw

        if self._last_path_pub_t is None:
            self._last_path_pub_t = t

        if (t - self._last_path_pub_t) >= self._path_pub_period:
            self._last_path_pub_t = t
            self.act_path.header.stamp = now_msg
            self.des_path.header.stamp = now_msg
            self.act_path.poses.append(act)
            self.des_path.poses.append(des)
            self._trim_paths()
            self.act_path_pub.publish(self.act_path)
            self.des_path_pub.publish(self.des_path)

        # Publish errors
        e_vec = Vector3Stamped()
        e_vec.header.stamp    = now_msg
        e_vec.header.frame_id = "base_footprint"
        e_vec.vector.x = float(ex)
        e_vec.vector.y = float(ey)
        e_vec.vector.z = float(eth)
        self.err_vec_pub.publish(e_vec)
        self.err_dist_pub.publish(Float64(data=float(e_dist)))
        self.err_theta_pub.publish(Float64(data=float(eth)))
        self.err_norm_pub.publish(Float64(data=float(e_dist)))

        # Avoidance debug
        self.avoiding_pub.publish(Bool(data=bool(self.avoiding)))
        if math.isfinite(dmin):
            self.dmin_pub.publish(Float64(data=float(dmin)))


def main():
    rclpy.init()

    node = LemniscateLeader()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:

        try:
            if rclpy.ok():

                stop = Twist()
                stop.linear.x = 0.0
                stop.angular.z = 0.0
                node.cmd_pub.publish(stop)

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
