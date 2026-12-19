#!/usr/bin/env python3
import math
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, List

import rclpy
from rclpy.node import Node
from rclpy.time import Time

from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import LaserScan


# ----------------- Math helpers -----------------
def wrap_to_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi

def clamp01(x: float, vmax: float) -> float:
    return max(0.0, min(x, vmax))

def clamp_sym(x: float, umax: float) -> float:
    return max(-umax, min(x, umax))

def yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)

def world_to_body(th: float, vx_w: float, vy_w: float) -> Tuple[float, float]:
    c, s = math.cos(th), math.sin(th)
    return c * vx_w + s * vy_w, -s * vx_w + c * vy_w


def ref_lemniscate(t: float, a: float, tper: float, cx: float, cy: float) -> Tuple[float, float, float, float, float]:
    """
    Lemniscate of Gerono (figure-eight):
      x = cx + a sin(s)
      y = cy + a sin(s) cos(s) = cy + 0.5 a sin(2s)
    with s = 2π t / Tper

    Returns: x, y, th, v, w
    """
    s = 2.0 * math.pi * t / tper
    ds = 2.0 * math.pi / tper

    x = cx + a * math.sin(s)
    y = cy + a * math.sin(s) * math.cos(s)

    xd = a * math.cos(s) * ds
    yd = a * math.cos(2.0 * s) * ds

    xdd = -a * math.sin(s) * (ds ** 2)
    ydd = -2.0 * a * math.sin(2.0 * s) * (ds ** 2)

    v = math.sqrt(xd * xd + yd * yd) + 1e-9
    th = math.atan2(yd, xd)
    w = (xd * ydd - yd * xdd) / (v * v)
    return x, y, th, v, w


# ----------------- Params -----------------
@dataclass
class ApfParams:
    on: bool
    d0: float
    safety: float
    eta: float
    eta_safety: float
    swirl: float
    ell: float
    alpha_v: float
    alpha_w: float
    tau_beta: float

@dataclass
class RrApfParams:
    on: bool
    d0: float
    safety: float
    eta: float
    eta_safety: float
    swirl: float
    hard_stop_dist: float

@dataclass
class RobotState:
    have_odom: bool = False
    x: float = 0.0
    y: float = 0.0
    th: float = 0.0
    scan: Optional[LaserScan] = None


class LFTimeParamController(Node):
    """
    Leader tracks time-parameterized lemniscate.
    Followers track leader-relative offsets (V-shape), with:
      - obstacle APF from scan (body frame)
      - robot-robot APF in world frame (converted to body)
    Publishes:
      - /tb3_0/cmd_vel, /tb3_1/cmd_vel, /tb3_2/cmd_vel
      - /tb3_0/path_desired, /tb3_0/path_actual
    """
    def __init__(self) -> None:
        super().__init__('lf_timeparam_controller')

        # --- trajectory params ---
        self.declare_parameter('a', 3.0)
        self.declare_parameter('Tper', 100.0)
        self.declare_parameter('cx', 0.0)
        self.declare_parameter('cy', 0.0)

        # --- formation params ---
        self.declare_parameter('formation_scale', 1.0)
        self.declare_parameter('rf_x', [-0.7, -0.7])
        self.declare_parameter('rf_y', [0.6, -0.6])

        # --- control loop ---
        self.declare_parameter('control_dt', 0.02)

        # --- leader gains/limits ---
        self.declare_parameter('kLx', 4.8)
        self.declare_parameter('kLy', 4.9)
        self.declare_parameter('kLth', 5.9)
        self.declare_parameter('vLmax', 0.22)
        self.declare_parameter('wLmax', 2.84)

        # --- follower gains/limits ---
        self.declare_parameter('kx', 4.4)
        self.declare_parameter('ky', 4.6)
        self.declare_parameter('kth', 4.8)
        self.declare_parameter('vmax', 0.22)
        self.declare_parameter('wmax', 2.84)

        # --- APF obstacle params ---
        self.declare_parameter('apf_on', True)
        self.declare_parameter('apf_d0', 1.05)
        self.declare_parameter('apf_safety', 0.40)
        self.declare_parameter('eta_apf', 0.20)
        self.declare_parameter('eta_apf_safety', 0.95)
        self.declare_parameter('swirl_apf', 0.02)
        self.declare_parameter('ellL', 0.35)
        self.declare_parameter('ellF', 0.30)
        self.declare_parameter('alpha_v', 0.25)
        self.declare_parameter('alpha_w', 0.75)

        # --- RR-APF params ---
        self.declare_parameter('rr_on', True)
        self.declare_parameter('rr_d0', 1.20)
        self.declare_parameter('rr_safety', 0.50)
        self.declare_parameter('eta_rr', 0.55)
        self.declare_parameter('eta_rr_safety', 0.95)
        self.declare_parameter('rr_hard_stop_dist', 0.25)

        # Disc radii (for clearance calculation)
        self.declare_parameter('R_disc_L', 0.15)
        self.declare_parameter('R_disc_F', 0.15)

        # --- topics ---
        self.declare_parameter('leader_odom', '/tb3_0/odom')
        self.declare_parameter('leader_scan', '/tb3_0/scan')
        self.declare_parameter('leader_cmd',  '/tb3_0/cmd_vel')

        self.declare_parameter('f1_odom', '/tb3_1/odom')
        self.declare_parameter('f1_scan', '/tb3_1/scan')
        self.declare_parameter('f1_cmd',  '/tb3_1/cmd_vel')

        self.declare_parameter('f2_odom', '/tb3_2/odom')
        self.declare_parameter('f2_scan', '/tb3_2/scan')
        self.declare_parameter('f2_cmd',  '/tb3_2/cmd_vel')

        # State
        self.state: Dict[str, RobotState] = {'L': RobotState(), 'F1': RobotState(), 'F2': RobotState()}
        self._t0: Optional[Time] = None

        # Cmd publishers
        self.pub_cmd = {
            'L':  self.create_publisher(Twist, self.get_parameter('leader_cmd').value, 10),
            'F1': self.create_publisher(Twist, self.get_parameter('f1_cmd').value, 10),
            'F2': self.create_publisher(Twist, self.get_parameter('f2_cmd').value, 10),
        }

        # Leader paths (desired/actual)
        self.pub_path_des = self.create_publisher(Path, '/tb3_0/path_desired', 10)
        self.pub_path_act = self.create_publisher(Path, '/tb3_0/path_actual', 10)
        self._path_des = Path()
        self._path_act = Path()
        self._path_des.header.frame_id = 'tb3_0/odom'
        self._path_act.header.frame_id = 'tb3_0/odom'
        self._path_keep = 1500  # limit stored points

        # Subscribers
        self.create_subscription(Odometry, self.get_parameter('leader_odom').value, lambda m: self._odom_update('L', m), 20)
        self.create_subscription(LaserScan, self.get_parameter('leader_scan').value, lambda m: self._scan_update('L', m), 10)

        self.create_subscription(Odometry, self.get_parameter('f1_odom').value, lambda m: self._odom_update('F1', m), 20)
        self.create_subscription(LaserScan, self.get_parameter('f1_scan').value, lambda m: self._scan_update('F1', m), 10)

        self.create_subscription(Odometry, self.get_parameter('f2_odom').value, lambda m: self._odom_update('F2', m), 20)
        self.create_subscription(LaserScan, self.get_parameter('f2_scan').value, lambda m: self._scan_update('F2', m), 10)

        self._timer = self.create_timer(self.get_parameter('control_dt').value, self._step)

    def _odom_update(self, key: str, msg: Odometry) -> None:
        st = self.state[key]
        st.x = msg.pose.pose.position.x
        st.y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        st.th = yaw_from_quat(q.x, q.y, q.z, q.w)
        st.have_odom = True

    def _scan_update(self, key: str, msg: LaserScan) -> None:
        self.state[key].scan = msg

    def _apf_from_scan_body(self, scan: Optional[LaserScan], ell: float, apf: ApfParams) -> Tuple[float, float, float]:
        """
        Computes repulsive "force" in robot body frame (fx, fy). We later map (fx->v) and (fy->w).
        """
        if (scan is None) or (not apf.on):
            return 0.0, 0.0, float('inf')

        fx, fy = 0.0, 0.0
        dmin = float('inf')
        angle = scan.angle_min

        for r in scan.ranges:
            if scan.range_min < r < scan.range_max:
                ox, oy = r * math.cos(angle), r * math.sin(angle)
                px, py = ox - ell, oy
                dist = math.hypot(px, py)
                dmin = min(dmin, dist)

                if dist < apf.d0:
                    eta = apf.eta_safety if dist <= apf.safety else apf.eta
                    dist_eff = max(dist, 0.05)
                    rep = eta * (1.0 / dist_eff - 1.0 / apf.d0) * (1.0 / (dist_eff ** 2))
                    fx -= rep * (px / dist_eff)
                    fy -= rep * (py / dist_eff)

            angle += scan.angle_increment

        return fx, fy, dmin

    def _rr_apf_world(self, self_key: str, other_key: str, rr: RrApfParams, R_self: float, R_other: float) -> Tuple[float, float, float]:
        """
        Repulsion in WORLD frame from another robot.
        Returns: fxw, fyw, clearance
        """
        if not rr.on:
            return 0.0, 0.0, float('inf')

        st_i = self.state[self_key]
        st_j = self.state[other_key]
        if not st_j.have_odom:
            return 0.0, 0.0, float('inf')

        dx, dy = st_i.x - st_j.x, st_i.y - st_j.y
        n = math.hypot(dx, dy) + 1e-9
        clearance = n - (R_self + R_other)

        if clearance < rr.hard_stop_dist:
            # hard stop behavior: strong repulsion
            gain = 5.0
            return gain * (dx / n), gain * (dy / n), clearance

        if clearance >= rr.d0:
            return 0.0, 0.0, clearance

        eta = rr.eta_safety if clearance <= rr.safety else rr.eta
        c_eff = max(clearance, 0.05)
        rep = eta * (1.0 / c_eff - 1.0 / rr.d0) * (1.0 / (c_eff ** 2))
        fxw = rep * (dx / n)
        fyw = rep * (dy / n)
        return fxw, fyw, clearance

    def _publish_paths(self, now: Time, x_des: float, y_des: float, x_act: float, y_act: float) -> None:
        # desired
        psd = PoseStamped()
        psd.header.stamp = now.to_msg()
        psd.header.frame_id = 'tb3_0/odom'
        psd.pose.position.x = x_des
        psd.pose.position.y = y_des
        psd.pose.position.z = 0.0
        psd.pose.orientation.w = 1.0

        # actual
        psa = PoseStamped()
        psa.header.stamp = now.to_msg()
        psa.header.frame_id = 'tb3_0/odom'
        psa.pose.position.x = x_act
        psa.pose.position.y = y_act
        psa.pose.position.z = 0.0
        psa.pose.orientation.w = 1.0

        self._path_des.header.stamp = now.to_msg()
        self._path_act.header.stamp = now.to_msg()

        self._path_des.poses.append(psd)
        self._path_act.poses.append(psa)

        if len(self._path_des.poses) > self._path_keep:
            self._path_des.poses = self._path_des.poses[-self._path_keep:]
        if len(self._path_act.poses) > self._path_keep:
            self._path_act.poses = self._path_act.poses[-self._path_keep:]

        self.pub_path_des.publish(self._path_des)
        self.pub_path_act.publish(self._path_act)

    def _step(self) -> None:
        if not all(s.have_odom for s in self.state.values()):
            return

        now = self.get_clock().now()
        if self._t0 is None:
            self._t0 = now
        t = (now - self._t0).nanoseconds * 1e-9

        # Reference
        a = float(self.get_parameter('a').value)
        Tper = float(self.get_parameter('Tper').value)
        cx = float(self.get_parameter('cx').value)
        cy = float(self.get_parameter('cy').value)
        xLv, yLv, thLv, vLv, wLv = ref_lemniscate(t, a, Tper, cx, cy)

        # -------- Leader tracking --------
        stL = self.state['L']

        exL = math.cos(stL.th) * (xLv - stL.x) + math.sin(stL.th) * (yLv - stL.y)
        eyL = -math.sin(stL.th) * (xLv - stL.x) + math.cos(stL.th) * (yLv - stL.y)
        ethL = wrap_to_pi(thLv - stL.th)

        kLx = float(self.get_parameter('kLx').value)
        kLy = float(self.get_parameter('kLy').value)
        kLth = float(self.get_parameter('kLth').value)
        vLmax = float(self.get_parameter('vLmax').value)
        wLmax = float(self.get_parameter('wLmax').value)

        vL_cmd = clamp01(vLv * math.cos(ethL) + kLx * exL, vLmax)
        wL_cmd = clamp_sym(wLv + kLy * eyL + kLth * ethL, wLmax)

        # Leader APF (scan -> body force -> v,w)
        apf_L = ApfParams(
            on=bool(self.get_parameter('apf_on').value),
            d0=float(self.get_parameter('apf_d0').value),
            safety=float(self.get_parameter('apf_safety').value),
            eta=float(self.get_parameter('eta_apf').value),
            eta_safety=float(self.get_parameter('eta_apf_safety').value),
            swirl=float(self.get_parameter('swirl_apf').value),
            ell=float(self.get_parameter('ellL').value),
            alpha_v=float(self.get_parameter('alpha_v').value),
            alpha_w=float(self.get_parameter('alpha_w').value),
            tau_beta=0.1,
        )
        fbx, fby, _ = self._apf_from_scan_body(stL.scan, apf_L.ell, apf_L)

        vL_cmd = clamp01(vL_cmd + apf_L.alpha_v * fbx, vLmax)
        wL_cmd = clamp_sym(wL_cmd + apf_L.alpha_w * fby, wLmax)

        cmdL = Twist()
        cmdL.linear.x = vL_cmd
        cmdL.angular.z = wL_cmd
        self.pub_cmd['L'].publish(cmdL)

        # Publish leader desired/actual paths
        self._publish_paths(now, xLv, yLv, stL.x, stL.y)

        # -------- Followers tracking --------
        sc = float(self.get_parameter('formation_scale').value)
        rf_x = self.get_parameter('rf_x').value
        rf_y = self.get_parameter('rf_y').value
        r_offsets = {
            'F1': (sc * float(rf_x[0]), sc * float(rf_y[0])),
            'F2': (sc * float(rf_x[1]), sc * float(rf_y[1])),
        }

        kx = float(self.get_parameter('kx').value)
        ky = float(self.get_parameter('ky').value)
        kth = float(self.get_parameter('kth').value)
        vmax = float(self.get_parameter('vmax').value)
        wmax = float(self.get_parameter('wmax').value)

        apf_F = ApfParams(
            on=bool(self.get_parameter('apf_on').value),
            d0=float(self.get_parameter('apf_d0').value),
            safety=float(self.get_parameter('apf_safety').value),
            eta=float(self.get_parameter('eta_apf').value),
            eta_safety=float(self.get_parameter('eta_apf_safety').value),
            swirl=float(self.get_parameter('swirl_apf').value),
            ell=float(self.get_parameter('ellF').value),
            alpha_v=float(self.get_parameter('alpha_v').value),
            alpha_w=float(self.get_parameter('alpha_w').value),
            tau_beta=0.1,
        )

        rr_p = RrApfParams(
            on=bool(self.get_parameter('rr_on').value),
            d0=float(self.get_parameter('rr_d0').value),
            safety=float(self.get_parameter('rr_safety').value),
            eta=float(self.get_parameter('eta_rr').value),
            eta_safety=float(self.get_parameter('eta_rr_safety').value),
            swirl=0.0,
            hard_stop_dist=float(self.get_parameter('rr_hard_stop_dist').value),
        )
        R_L = float(self.get_parameter('R_disc_L').value)
        R_F = float(self.get_parameter('R_disc_F').value)

        for fid in ['F1', 'F2']:
            st = self.state[fid]
            offx, offy = r_offsets[fid]

            # desired follower position in world (relative to leader heading)
            xfd = stL.x + math.cos(stL.th) * offx - math.sin(stL.th) * offy
            yfd = stL.y + math.sin(stL.th) * offx + math.cos(stL.th) * offy

            ex = math.cos(st.th) * (xfd - st.x) + math.sin(st.th) * (yfd - st.y)
            ey = -math.sin(st.th) * (xfd - st.x) + math.cos(st.th) * (yfd - st.y)
            eth = wrap_to_pi(stL.th - st.th)

            v_cmd = clamp01(vL_cmd * math.cos(eth) + kx * ex, vmax)
            w_cmd = clamp_sym(wL_cmd + ky * ey + kth * eth, wmax)

            # obstacle APF (body)
            fbx, fby, _ = self._apf_from_scan_body(st.scan, apf_F.ell, apf_F)
            v_cmd = clamp01(v_cmd + apf_F.alpha_v * fbx, vmax)
            w_cmd = clamp_sym(w_cmd + apf_F.alpha_w * fby, wmax)

            # RR-APF (world -> body), with correct radii per pair
            total_fxw, total_fyw = 0.0, 0.0
            for other_key in (['L', 'F1', 'F2']):
                if other_key == fid:
                    continue
                R_other = R_L if other_key == 'L' else R_F
                fxw, fyw, _ = self._rr_apf_world(fid, other_key, rr_p, R_F, R_other)
                total_fxw += fxw
                total_fyw += fyw

            rr_bx, rr_by = world_to_body(st.th, total_fxw, total_fyw)
            v_cmd = clamp01(v_cmd + 0.30 * rr_bx, vmax)
            w_cmd = clamp_sym(w_cmd + 0.90 * rr_by, wmax)

            cmd = Twist()
            cmd.linear.x = v_cmd
            cmd.angular.z = w_cmd
            self.pub_cmd[fid].publish(cmd)


def main():
    rclpy.init()
    node = LFTimeParamController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

