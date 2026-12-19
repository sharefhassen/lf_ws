#!/usr/bin/env python3
import math
from typing import Optional, Tuple
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist, PoseStamped
from std_msgs.msg import Float64, Bool



def wrap_to_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def yaw_from_quat(x, y, z, w) -> float:
    s = 2.0 * (w * z + x * y)
    c = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(s, c)


def quat_from_yaw(yaw: float) -> Tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5))


class RowFollower(Node):
    """
    Follower controller for row formation.

    Row geometry.
    - Robot_1  <-- spacing -->  Leader  <-- spacing -->  Robot_2
    - The desired target is computed using a lateral offset relative to the leader heading.

    """

    def __init__(self):
        super().__init__("row_follower")

        # --------------------------
        # Topics
        # --------------------------
        self.declare_parameter("robot_id", 1)
        self.declare_parameter("odom_topic", "")
        self.declare_parameter("cmd_topic", "")
        self.declare_parameter("scan_topic", "")
        self.declare_parameter("leader_pose_topic", "/lf_leader/actual_pose")
        self.declare_parameter("debug_prefix", "")

        # --------------------------
        # Row formation geometry
        # --------------------------
        self.declare_parameter("spacing", 1.0)   # Distance between consecutive robots (m)
        self.declare_parameter("side", 1.0)
        
        # --------------------------
        # Tracking gains
        # --------------------------
        self.declare_parameter("kx", 2.0)
        self.declare_parameter("ky", 4.0)
        self.declare_parameter("kth", 4.0)

        # Kept for future tests, but unused in this baseline run
        self.declare_parameter("kd_y", 1.5)
        self.declare_parameter("heading_blend_dist", 0.30)
        self.declare_parameter("leader_vel_ema_alpha", 0.35)

        self.declare_parameter("vmax", 0.22)
        self.declare_parameter("wmax", 1.5)
        self.declare_parameter("forward_only", True)
        self.declare_parameter("formation_deadband", 0.08)
        self.declare_parameter("cmd_slew_v", 0.65)
        self.declare_parameter("cmd_slew_w", 2.80)

        # --------------------------
        # APF obstacle avoidance
        # --------------------------
        self.declare_parameter("apf_enable", True)
        self.declare_parameter("apf_front_angle_deg", 140.0)
        self.declare_parameter("apf_d0", 0.9)
        self.declare_parameter("apf_d_safe", 0.60)
        self.declare_parameter("apf_d_stop", 0.28)
        self.declare_parameter("apf_k_att", 1.0)
        self.declare_parameter("apf_k_rep", 0.18)
        self.declare_parameter("apf_k_tan", 0.60)
        self.declare_parameter("apf_k_v", 0.8)
        self.declare_parameter("apf_k_w", 3.0)
        self.declare_parameter("apf_vmax_avoid", 0.22)
        self.declare_parameter("apf_side_mode", "auto")
        self.declare_parameter("apf_clear_hysteresis", 0.20)
        self.declare_parameter("apf_clear_time", 0.8)
        self.declare_parameter("apf_ema_alpha", 0.25)
        self.declare_parameter("apf_min_escape_v", 0.07)
        self.declare_parameter("apf_min_escape_w", 0.35)

        # --------------------------
        # Post-avoidance convergence boost
        # --------------------------
        self.declare_parameter("converge_boost_kx", 3.5)
        self.declare_parameter("converge_boost_ky", 3.0)
        self.declare_parameter("converge_boost_kth", 2.5)
        self.declare_parameter("converge_boost_duration", 3.5)
        self.declare_parameter("converge_boost_err_thresh", 0.12)

        # --------------------------
        # Path publishing
        # --------------------------
        self.declare_parameter("path_publish_hz", 5.0)
        self.declare_parameter("path_max_poses", 2000)

        # --------------------------
        # Resolve topic names
        # --------------------------
        robot_id = int(self.get_parameter("robot_id").value)

        odom_topic = self.get_parameter("odom_topic").value
        if not odom_topic:
            odom_topic = f"/robot_{robot_id}/odom"

        cmd_topic = self.get_parameter("cmd_topic").value
        if not cmd_topic:
            cmd_topic = f"/robot_{robot_id}/cmd_vel"

        scan_topic = self.get_parameter("scan_topic").value
        if not scan_topic:
            scan_topic = f"/robot_{robot_id}/scan"

        dbg = self.get_parameter("debug_prefix").value
        if not dbg:
            dbg = f"/lf_follower_{robot_id}"

        leader_pose_topic = self.get_parameter("leader_pose_topic").value

        # --------------------------
        # Internal state
        # --------------------------
        self.x = 0.0
        self.y = 0.0
        self.th = 0.0
        self.have_odom = False
        self.last_odom_stamp = None

        self.lx = 0.0
        self.ly = 0.0
        self.lth = 0.0
        self.have_leader = False

        self.scan: Optional[LaserScan] = None
        self.have_scan = False

        # APF state
        self.avoiding = False
        self._avoiding_prev = False
        self.avoid_side_sign = +1
        self._clear_start_t: Optional[float] = None
        self._fobs_x = 0.0
        self._fobs_y = 0.0
        self._last_v_cmd = 0.0
        self._last_w_cmd = 0.0

        # Convergence boost state
        self._converge_boost_active = False
        self._converge_boost_start_t: Optional[float] = None

        self._path_pub_period = 1.0 / max(
            1e-6, float(self.get_parameter("path_publish_hz").value)
        )
        self._last_path_pub_t: Optional[float] = None
        self.t0 = None
        self.last_step_time = None

        # --------------------------
        # Subscriptions
        # --------------------------
        self.odom_sub = self.create_subscription(
            Odometry, odom_topic, self.odom_cb, qos_profile_sensor_data
        )

        self.scan_sub = self.create_subscription(
            LaserScan, scan_topic, self.scan_cb, qos_profile_sensor_data
        )

        self.leader_sub = self.create_subscription(
            PoseStamped, leader_pose_topic, self.leader_cb, qos_profile_sensor_data
        )

        # --------------------------
        # Publishers
        # --------------------------
        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 10)

        self.des_pose_pub = self.create_publisher(
            PoseStamped, f"{dbg}/desired_pose", 10
        )
        self.act_pose_pub = self.create_publisher(
            PoseStamped, f"{dbg}/actual_pose", 10
        )
        self.des_path_pub = self.create_publisher(Path, f"{dbg}/desired_path", 10)
        self.act_path_pub = self.create_publisher(Path, f"{dbg}/actual_path", 10)

        self.err_dist_pub = self.create_publisher(Float64, f"{dbg}/error/distance", 10)
        self.err_theta_pub = self.create_publisher(Float64, f"{dbg}/error/theta", 10)
        self.formation_err_pub = self.create_publisher(
            Float64, f"{dbg}/formation_error", 10
        )
        self.avoiding_pub = self.create_publisher(Bool, f"{dbg}/apf/avoiding", 10)
        self.dmin_pub = self.create_publisher(Float64, f"{dbg}/apf/dmin", 10)

        self.des_path = Path()
        self.act_path = Path()
        self.des_path.header.frame_id = "odom"
        self.act_path.header.frame_id = "odom"

        self.dt = 0.02
        self.timer = self.create_timer(self.dt, self.step)

        spacing = float(self.get_parameter("spacing").value)
        side = float(self.get_parameter("side").value)
        side_name = "LEFT" if side > 0 else "RIGHT"
        self.get_logger().info(
            f"Follower {robot_id} | odom: {odom_topic} | cmd: {cmd_topic}"
        )
        self.get_logger().info(
            f"Scan: {scan_topic} | Leader: {leader_pose_topic} | debug: {dbg}/"
        )
        self.get_logger().info(
            
            f"Row formation | side={side_name} | spacing={spacing:.2f} m"
        )

    # --------------------------
    # Callbacks
    # --------------------------
    def odom_cb(self, msg: Odometry):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.x = float(p.x)
        self.y = float(p.y)
        self.th = yaw_from_quat(
            float(q.x), float(q.y), float(q.z), float(q.w)
        )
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

    def leader_cb(self, msg: PoseStamped):
        self.lx = float(msg.pose.position.x)
        self.ly = float(msg.pose.position.y)
        q = msg.pose.orientation
        self.lth = yaw_from_quat(
            float(q.x), float(q.y), float(q.z), float(q.w)
        )
        self.have_leader = True

    # --------------------------
    # Formation target
    # --------------------------
    def _compute_formation_target(self) -> Tuple[float, float, float]:
        spacing = float(self.get_parameter("spacing").value)
        side = float(self.get_parameter("side").value)
        
        # Lateral unit vector (90° to the leader heading)
        nx = -math.sin(self.lth)
        ny =  math.cos(self.lth)

        xd = self.lx + side * spacing * nx
        yd = self.ly + side * spacing * ny
        thd = self.lth
        return xd, yd, thd

    # --------------------------
    # APF helpers
    # --------------------------
    def _scan_points_front(self, scan: LaserScan, front_half: float, d0: float):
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
            if abs(ang) > front_half:
                continue
            if r > d0 or r < float(scan.range_min) or r > float(scan.range_max):
                continue
            pts.append((r, math.cos(ang), math.sin(ang)))
        return pts

    def _compute_apf_force(self, ex: float, ey: float):
        if not self.have_scan or self.scan is None:
            return 0.0, 0.0, float("inf"), []

        scan = self.scan
        front_half = math.radians(
            float(self.get_parameter("apf_front_angle_deg").value) * 0.5
        )
        d0 = float(self.get_parameter("apf_d0").value)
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

        for (r, ux, uy) in pts:
            mag = (1.0 / r - 1.0 / d0) / (r * r) * k_rep
            Fx += -mag * ux + sign * k_tan * mag * (-uy)
            Fy += -mag * uy + sign * k_tan * mag * ux

        return Fx, Fy, dmin, pts

    def _select_avoid_side(self, pts, ey: float):
        mode = str(self.get_parameter("apf_side_mode").value).strip().lower()
        if mode == "left":
            self.avoid_side_sign = +1
            return
        if mode == "right":
            self.avoid_side_sign = -1
            return
        if pts:
            y_sum = sum(r * uy for (r, _, uy) in pts)
            if abs(y_sum) > 1e-6:
                self.avoid_side_sign = -1 if (y_sum > 0.0) else +1
                return
        self.avoid_side_sign = +1 if (ey >= 0.0) else -1

    @staticmethod
    def clamp(x: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, x))

    @staticmethod
    def rate_limit(target: float, previous: float, max_delta: float) -> float:
        if max_delta <= 0.0:
            return target
        delta = target - previous
        if delta > max_delta:
            return previous + max_delta
        if delta < -max_delta:
            return previous - max_delta
        return target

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
    # Main control loop
    # --------------------------
    def step(self):
        if not self.have_odom or not self.have_leader or self.t0 is None:
            return

        now = self.get_clock().now()
        if self.last_step_time is None:
            self.last_step_time = now
        dt_real = (now - self.last_step_time).nanoseconds * 1e-9
        self.last_step_time = now
        dt_real = max(0.0, min(0.1, dt_real))
        t = (now - self.t0).nanoseconds * 1e-9

        # Formation target
        xd, yd, thd = self._compute_formation_target()

        # Tracking errors in follower body frame
        dx = xd - self.x
        dy = yd - self.y
        ex = math.cos(self.th) * dx + math.sin(self.th) * dy
        ey = -math.sin(self.th) * dx + math.cos(self.th) * dy
        eth = wrap_to_pi(thd - self.th)
        e_dist = math.hypot(ex, ey)
        formation_err = math.hypot(dx, dy)

        # Deadband: stop micro-chasing when close enough
        deadband = float(self.get_parameter("formation_deadband").value)
        if e_dist < deadband:
            dx = 0.0
            dy = 0.0
            ex = 0.0
            ey = 0.0
            eth = 0.0
            e_dist = 0.0

        # Base gains
        kx = float(self.get_parameter("kx").value)
        ky = float(self.get_parameter("ky").value)
        kth = float(self.get_parameter("kth").value)

        # --------------------------
        # Post-avoidance convergence boost
        # --------------------------
        if self._converge_boost_active:
            boost_dur = float(self.get_parameter("converge_boost_duration").value)
            boost_thresh = float(self.get_parameter("converge_boost_err_thresh").value)
            elapsed = (
                t - self._converge_boost_start_t
                if self._converge_boost_start_t else 0.0
            )
            if elapsed > boost_dur or e_dist < boost_thresh:
                self._converge_boost_active = False
                self.get_logger().info(
                    f"Convergence boost ended — "
                    f"error={e_dist:.3f}m elapsed={elapsed:.1f}s"
                )
            else:
                kx *= float(self.get_parameter("converge_boost_kx").value)
                ky *= float(self.get_parameter("converge_boost_ky").value)
                kth *= float(self.get_parameter("converge_boost_kth").value)

        vmax = float(self.get_parameter("vmax").value)
        wmax = float(self.get_parameter("wmax").value)
        forward_only = bool(self.get_parameter("forward_only").value)

        # Baseline tracking command: no feedforward, no damping, no heading blending
        v_track = kx * ex
        w_track = ky * ey + kth * eth

        if forward_only:
            v_track = self.clamp(v_track, 0.0, vmax)
        else:
            v_track = self.clamp(v_track, -vmax, vmax)
        w_track = self.clamp(w_track, -wmax, wmax)

        # --------------------------
        # APF avoidance
        # --------------------------
        apf_enable = bool(self.get_parameter("apf_enable").value)
        d_safe = float(self.get_parameter("apf_d_safe").value)
        d_stop = float(self.get_parameter("apf_d_stop").value)
        clear_h = float(self.get_parameter("apf_clear_hysteresis").value)
        clear_time = float(self.get_parameter("apf_clear_time").value)

        Fx = Fy = 0.0
        dmin = float("inf")
        pts_used = []

        if apf_enable:
            Fx_raw, Fy_raw, dmin_raw, pts_used = self._compute_apf_force(ex, ey)
            dmin = dmin_raw

            if (not self.avoiding) and (dmin < d_safe):
                self.avoiding = True
                self._clear_start_t = None
                self._select_avoid_side(pts_used, ey)

            if self.avoiding:
                if dmin > (d_safe + clear_h):
                    if self._clear_start_t is None:
                        self._clear_start_t = t
                    elif (t - self._clear_start_t) >= clear_time:
                        self.avoiding = False
                        self._clear_start_t = None
                else:
                    self._clear_start_t = None

            alpha = self.clamp(
                float(self.get_parameter("apf_ema_alpha").value), 0.0, 1.0
            )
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
            self._converge_boost_active = True
            self._converge_boost_start_t = t
            self.get_logger().info("Avoidance ended — convergence boost activated")

        # Blend tracking + avoidance
        v_cmd = v_track
        w_cmd = w_track

        if apf_enable and self.avoiding:
            phi = math.atan2(Fy, Fx)
            fmag = math.hypot(Fx, Fy)

            apf_k_v = float(self.get_parameter("apf_k_v").value)
            apf_k_w = float(self.get_parameter("apf_k_w").value)
            apf_vmax_avoid = float(self.get_parameter("apf_vmax_avoid").value)
            min_escape_v = float(self.get_parameter("apf_min_escape_v").value)
            min_escape_w = float(self.get_parameter("apf_min_escape_w").value)

            w_avoid = self.clamp(apf_k_w * wrap_to_pi(phi), -wmax, wmax)
            v_avoid = self.clamp(
                apf_k_v * fmag * max(0.0, math.cos(phi)),
                0.0,
                min(vmax, apf_vmax_avoid),
            )

            if dmin < d_stop:
                v_avoid = 0.0

            if dmin >= d_safe:
                blend = 0.3
            else:
                denom = max(1e-6, d_safe - d_stop)
                blend = self.clamp((d_safe - dmin) / denom, 0.0, 1.0)

            v_cmd = (1.0 - blend) * v_track + blend * v_avoid
            w_cmd = (1.0 - blend) * w_track + blend * w_avoid

            if dmin > d_stop:
                if abs(w_cmd) < min_escape_w and v_cmd < min_escape_v:
                    w_cmd = self.avoid_side_sign * min_escape_w
                    v_cmd = min_escape_v

        # Final saturation
        if forward_only:
            v_cmd = self.clamp(v_cmd, 0.0, vmax)
        else:
            v_cmd = self.clamp(v_cmd, -vmax, vmax)
        w_cmd = self.clamp(w_cmd, -wmax, wmax)

        # Rate-limit commands to reduce follower chattering / zig-zagging
        max_dv = float(self.get_parameter("cmd_slew_v").value) * max(0.0, dt_real)
        max_dw = float(self.get_parameter("cmd_slew_w").value) * max(0.0, dt_real)
        v_cmd = self.rate_limit(v_cmd, self._last_v_cmd, max_dv)
        w_cmd = self.rate_limit(w_cmd, self._last_w_cmd, max_dw)

        # Hard rule: never go backward
        v_cmd = self.clamp(v_cmd, 0.0, vmax)

        self._last_v_cmd = v_cmd
        self._last_w_cmd = w_cmd

        # Publish command
        cmd = Twist()
        cmd.linear.x = float(v_cmd)
        cmd.angular.z = float(w_cmd)
        self.cmd_pub.publish(cmd)

        # Publish desired pose
        now_msg = self.last_odom_stamp
        des = PoseStamped()
        des.header.stamp = now_msg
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

        # Publish paths at reduced rate
        if self._last_path_pub_t is None:
            self._last_path_pub_t = t

        if (t - self._last_path_pub_t) >= self._path_pub_period:
            self._last_path_pub_t = t

            act_ps = PoseStamped()
            act_ps.header.stamp = now_msg
            act_ps.header.frame_id = "odom"
            act_ps.pose.position.x = float(self.x)
            act_ps.pose.position.y = float(self.y)
            act_ps.pose.position.z = 0.0
            qx, qy, qz, qw = quat_from_yaw(self.th)
            act_ps.pose.orientation.x = qx
            act_ps.pose.orientation.y = qy
            act_ps.pose.orientation.z = qz
            act_ps.pose.orientation.w = qw

            self.act_path.header.stamp = now_msg
            self.des_path.header.stamp = now_msg
            self.act_path.poses.append(act_ps)
            self.des_path.poses.append(des)
            self._trim_paths()
            self.act_path_pub.publish(self.act_path)
            self.des_path_pub.publish(self.des_path)

        # Publish errors + avoidance state
        self.err_dist_pub.publish(Float64(data=float(e_dist)))
        self.err_theta_pub.publish(Float64(data=float(eth)))
        self.formation_err_pub.publish(Float64(data=float(formation_err)))
        self.avoiding_pub.publish(Bool(data=bool(self.avoiding)))
        if math.isfinite(dmin):
            self.dmin_pub.publish(Float64(data=float(dmin)))


def main():
    rclpy.init()
    node = RowFollower()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:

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
