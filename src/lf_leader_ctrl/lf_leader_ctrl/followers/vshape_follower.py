#!/usr/bin/env python3

"""
vshape_follower.py

Baseline nonlinear kinematic leader-follower controller
for V-shape formation.

This implementation serves as the reference controller
used for comparison with the proposed Predefined-Time
Sliding Mode Controller (PTSMC).

Trajectory-independent:
    - Lemniscate
    - Circle

Formation:
    - V-shape

ARCHITECTURE NOTE (post Milestone-1 extraction):
This node is now a pure ROS interface. All formation-target and
tracking-law math lives in NKFController.compute_control(). This file
only: reads sensors, builds the state dict, calls the controller, then
handles APF / convergence boost / command blending / rate limiting /
publishing -- none of which changed behavior from before the extraction.
"""

import math
import time
from typing import List, Optional, Tuple
from lf_leader_ctrl.controllers import NKFController, PTSMCController, KanayamaController, MPCController
from lf_leader_ctrl.controllers.base_controller import station_velocity
from lf_leader_ctrl.safety.obstacle_report import obstacle_report

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.executors import MultiThreadedExecutor
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist, PoseStamped, Vector3Stamped, PoseArray
from std_msgs.msg import Float64, Bool, String
from visualization_msgs.msg import MarkerArray, Marker


def wrap_to_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def yaw_from_quat(x, y, z, w) -> float:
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

class VShapeFollower(Node):
    """
    Follower controller for V-shape formation.

    Baseline isolation version:
    - No leader-velocity feedforward
    - No heading blending
    - No lateral-error damping
    - Keeps APF and convergence boost
    - Keeps deadband to suppress micro-chasing
    - Hard rule: never move backward

    Tracking-law math delegated to NKFController (see architecture note
    above); this class handles ROS I/O, APF, convergence boost, blending,
    rate limiting, and publishing exactly as before the extraction.
    """

    def __init__(self):
        super().__init__("VShapeFollower")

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
        # Formation geometry (leader body frame)
        # --------------------------
        self.declare_parameter("offset_d", 1.0)   # distance behind leader (m)
        self.declare_parameter("offset_L", 1.2)   # lateral offset (m)
        self.declare_parameter("side", 1.0)       # +1=left, -1=right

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
        # escape from the APF stop zone (Phase 2: a stopped robot on the path); off = frozen Phase 1
        self.declare_parameter("apf_escape", False)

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

        # Leader velocity (finite-difference + EMA from pose) -- needed by
        # PTSMC's feedforward term, unused by NKFController. Additive only.
        self._lx_prev = self._ly_prev = self._lth_prev = None
        self._leader_prev_time = None
        self.vL_est = 0.0
        self.wL_est = 0.0

        # --------------------------
        # Heading reference + parent twist source (Phase 1 option (b)).
        # Defaults reproduce the frozen Set B behaviour exactly.
        #   heading_ref          parent   : theta_d = parent heading (frozen)
        #                        velocity : theta_d along the station velocity
        #   leader_twist_source  estimate : finite-difference + EMA of the parent pose (frozen)
        #                        cmd      : the parent's commanded twist (cmd_vel), smooth and
        #                                   exact -> no noise amplification along a chain
        # --------------------------
        self.declare_parameter("heading_ref", "parent")
        self.declare_parameter("leader_twist_source", "estimate")
        self.declare_parameter("leader_cmd_topic", "/leader/cmd_vel")
        # nominal (path-reference) twist of the parent: /lf_leader/ref_twist from the
        # leader, /lf_follower_<p>/ref_twist from a follower parent (chain)
        self.declare_parameter("leader_ref_topic", "/lf_leader/ref_twist")
        # Feedforward gating (Phase 1 obstacle finding): PTSMC feeds the parent's measured
        # twist forward, so the parent's APF swerves are copied by the whole formation.
        #   off   (frozen) feedforward = estimated parent twist
        #   avoid feedforward = parent's NOMINAL twist while the parent avoids, and for
        #         ff_gate_hold seconds after (its recovery), estimated twist otherwise
        #   ref   feedforward = nominal twist always
        self.declare_parameter("ff_gate", "off")
        self.declare_parameter("ff_gate_hold", 5.0)
        self.parent_avoiding = False
        self.parent_avoid_end = -1e9
        # Time base for the finite-difference parent velocity estimate:
        #   receipt (frozen): node clock at message ARRIVAL. Bursty delivery, and the leader
        #                     publishing actual_pose twice per cycle (odom callback + step,
        #                     same pose), make this a sawtooth.
        #   header          : the message's own stamp (exact sim time of the odometry), and
        #                     repeated identical poses are skipped.
        self.declare_parameter("twist_stamp", "receipt")
        self.twist_stamp = str(self.get_parameter("twist_stamp").value).strip().lower()
        if self.twist_stamp not in ("receipt", "header"):
            raise ValueError(f"twist_stamp must be 'receipt' or 'header', got '{self.twist_stamp}'")
        self.ref_v = 0.0
        self.ref_w = 0.0
        self.have_ref = False
        self.heading_ref = str(self.get_parameter("heading_ref").value).strip().lower()
        self.twist_source = str(self.get_parameter("leader_twist_source").value).strip().lower()
        if self.heading_ref not in ("parent", "velocity"):
            raise ValueError(f"heading_ref must be 'parent' or 'velocity', got '{self.heading_ref}'")
        if self.twist_source not in ("estimate", "cmd"):
            raise ValueError(f"leader_twist_source must be 'estimate' or 'cmd', got '{self.twist_source}'")
        self.vL_cmd = 0.0
        self.wL_cmd = 0.0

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
        self._last_e_dist = float("inf")  # feeds the boost continuation
        # decision one cycle later (see step()); harmless since boost can
        # only ever become active after at least one prior step has run

        self._path_pub_period = 1.0 / max(
            1e-6, float(self.get_parameter("path_publish_hz").value)
        )
        self._last_path_pub_t: Optional[float] = None
        self.t0 = None
        self.last_step_time = None

        # --------------------------
        # Controllers: both instantiated; controller_type parameter
        # selects which one drives the robot (self.controller), without
        # editing source or launch-file executables (per review).
        # --------------------------
        self.nkf = NKFController()

        self.declare_parameter("smc_T1", 12.0)
        self.declare_parameter("smc_T2", 3.0)
        self.declare_parameter("smc_mu", 2.0)
        self.declare_parameter("ff_enable", True)   # feedforward on/off (diagnostic)
        self.ptsmc = PTSMCController(
            T1=float(self.get_parameter("smc_T1").value),
            T2=float(self.get_parameter("smc_T2").value),
            mu=float(self.get_parameter("smc_mu").value),
            ff_enable=bool(self.get_parameter("ff_enable").value),
            phi1=float(self.declare_parameter("smc_phi1", 0.0).value),   # [m]   0 = frozen
            phi2=float(self.declare_parameter("smc_phi2", 0.0).value),   # [rad] 0 = frozen
            surface=str(self.declare_parameter("smc_surface", "heading").value),  # heading = frozen
            ks=float(self.declare_parameter("smc_ks", 1.0).value),
        )

        self.kanayama = KanayamaController(v_nom=float(self.declare_parameter("kan_v_nom", 0.10).value))
        self.mpc = MPCController(
            horizon=int(self.declare_parameter("mpc_horizon", 20).value),
            dt=float(self.declare_parameter("mpc_dt", 0.1).value),
            q=(float(self.declare_parameter("mpc_qx", 20.0).value),
               float(self.declare_parameter("mpc_qy", 20.0).value),
               float(self.declare_parameter("mpc_qth", 4.0).value)),
            r=(float(self.declare_parameter("mpc_rv", 1.0).value),
               float(self.declare_parameter("mpc_rw", 1.0).value)),
            p_terminal=float(self.declare_parameter("mpc_pT", 5.0).value),
        )
        self._mpc_ms = []          # solve times, logged every 1000 steps
        self.declare_parameter("controller_type", "nkf")   # "nkf" | "ptsmc" (= "smc") | "kanayama" | "mpc"
        self.controller_type = str(self.get_parameter("controller_type").value).strip().lower()
        if self.controller_type == "smc":
            self.controller_type = "ptsmc"       # paper name; ptsmc kept in code and result folders
        if self.controller_type == "nkf":
            self.controller = self.nkf
        elif self.controller_type == "ptsmc":
            self.controller = self.ptsmc
        elif self.controller_type == "kanayama":
            self.controller = self.kanayama
        elif self.controller_type == "mpc":
            self.controller = self.mpc
        else:
            raise ValueError(
                f"Unknown controller_type '{self.controller_type}' (expected nkf, ptsmc/smc, kanayama or mpc)"
            )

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
        if self.twist_source == "cmd":
            self.create_subscription(
                Twist, str(self.get_parameter("leader_cmd_topic").value),
                self._leader_cmd_cb, 10)
        self.create_subscription(
            Twist, str(self.get_parameter("leader_ref_topic").value), self._leader_ref_cb, 10)
        if str(self.get_parameter("ff_gate").value) == "avoid":
            # the parent's namespace + apf/avoiding (the pose topic may be actual_pose or, during a
            # staged leader handover, desired_pose; a Bool on the pose topic itself kills the node)
            avoid_topic = str(self.get_parameter("leader_pose_topic").value).rsplit("/", 1)[0] + "/apf/avoiding"
            self.create_subscription(Bool, avoid_topic, self._parent_avoid_cb, 10)

        # --------------------------
        # Teammate-aware APF (N-agent). n_robots = 0 (default) keeps the
        # frozen Set B behaviour: every LiDAR return is an obstacle.
        # With n_robots > 0, returns within mate_radius of a known teammate
        # are treated as that teammate and only count inside apf_d0_mate.
        # --------------------------
        self.declare_parameter("n_robots", 0)          # leader + followers, 0 = off
        self.declare_parameter("mate_radius", 0.25)    # [m] return-to-teammate match radius
        self.declare_parameter("apf_d0_mate", 0.45)    # [m] teammate influence range
        # a teammate that stops reporting (dead / silent robot) is dropped after mate_timeout and
        # its LiDAR returns count as an obstacle again (full APF range, tangential escape)
        self.declare_parameter("mate_timeout", 1.0)    # [s]
        # extra keep-out around robots the Phase 2 supervisor reports as failed (0 = off)
        self.declare_parameter("apf_failed_inflate", 0.0)    # [m]
        self.failed_xy = []
        self.create_subscription(PoseArray, "/lf_failed_robots",
                                 lambda m: setattr(self, "failed_xy",
                                                   [(p.position.x, p.position.y) for p in m.poses]), 10)
        self.mates, self._mate_t = {}, {}
        my_id = int(self.get_parameter("robot_id").value)
        for j in range(int(self.get_parameter("n_robots").value)):
            if j == my_id:
                continue
            topic = "/lf_leader/actual_pose" if j == 0 else f"/lf_follower_{j}/actual_pose"
            self.create_subscription(PoseStamped, topic, lambda m, j=j: self._mate_cb(j, m),
                                     qos_profile_sensor_data)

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

        # PTSMC parallel-validation debug topics (not used for control)
        self.ptsmc_s1_pub = self.create_publisher(Float64, f"{dbg}/ptsmc/s1", 10)
        self.ptsmc_s2_pub = self.create_publisher(Float64, f"{dbg}/ptsmc/s2", 10)
        self.ptsmc_R1_pub = self.create_publisher(Float64, f"{dbg}/ptsmc/R1", 10)
        self.ptsmc_R2_pub = self.create_publisher(Float64, f"{dbg}/ptsmc/R2", 10)
        self.ptsmc_vff_pub = self.create_publisher(Float64, f"{dbg}/ptsmc/v_ff", 10)
        self.ptsmc_wff_pub = self.create_publisher(Float64, f"{dbg}/ptsmc/omega_ff", 10)
        self.ptsmc_vtrack_pub = self.create_publisher(Float64, f"{dbg}/ptsmc/v_track", 10)
        self.ptsmc_wtrack_pub = self.create_publisher(Float64, f"{dbg}/ptsmc/w_track", 10)
        self.controller_type_pub = self.create_publisher(String, f"{dbg}/controller_type", 10)
        # this follower's nominal twist, for its own children in a chain:
        # speed of its station along the reference, turning with the parent's reference rate
        self.ref_twist_pub = self.create_publisher(Twist, f"{dbg}/ref_twist", 10)

        self.des_path = Path()
        self.act_path = Path()
        self.des_path.header.frame_id = "odom"
        self.act_path.header.frame_id = "odom"

        self.dt = 0.02
        self.timer = self.create_timer(self.dt, self.step)

        # Safety layer: "apf" (frozen, inside step) or "cbf" (CBF-QP filter on the final command;
        # the launch file switches apf_enable off for it)
        self.declare_parameter("safety_layer", "apf")
        if str(self.get_parameter("safety_layer").value) == "cbf":
            from lf_leader_ctrl.safety.cbf_qp import install_cbf
            install_cbf(self)
        elif str(self.get_parameter("safety_layer").value) == "bas":
            from lf_leader_ctrl.safety.bas_filter import install_bas
            install_bas(self)

        # Paper B option: slow down while the formation leader is avoiding (and leader_hold_after s
        # after). Scale APF tracking before blending, or the input to the CBF/BaS filter.
        self.declare_parameter("leader_hold_scale", 1.0)     # 1 = off, 0 = zero nominal speed
        self.declare_parameter("leader_hold_after", 2.0)
        self.declare_parameter("leader_avoid_topic", "")
        # mode "avoid": while the leader's avoidance flag is set; "approach": from the moment the
        # leader faces an obstacle (nearest point within leader_hold_dist, bearing < 90 deg) until
        # the obstacle is abeam; "beside": only while level with it (bearing 60-120 deg)
        self.declare_parameter("leader_hold_mode", "avoid")
        self.declare_parameter("leader_hold_dist", 0.7)
        self.declare_parameter("leader_hold_source", "leader")    # leader | chain
        self.leader_avoiding, self.leader_avoid_end = False, -1e9
        from geometry_msgs.msg import Vector3
        self._obs_pub = self.create_publisher(
            Vector3, str(self.get_parameter("debug_prefix").value or f"/lf_follower_{robot_id}") + "/obs_nearest", 10)
        self._obs_k = 0
        hold = float(self.get_parameter("leader_hold_scale").value)
        lat = str(self.get_parameter("leader_avoid_topic").value)
        self._apf_hold_scale = 1.0
        self._cap_scale = 1.0          # the follower cap factor while the hold is active
        self._hold_after = float(self.get_parameter("leader_hold_after").value)
        if hold < 1.0 and lat:
            self._cap_scale = hold
            layer = str(self.get_parameter("safety_layer").value)

            def _set_hold(on):
                if self.leader_avoiding and not on:
                    self.leader_avoid_end = self._now_s()
                self.leader_avoiding = bool(on)
            mode = str(self.get_parameter("leader_hold_mode").value)
            if mode == "detour":
                # hold from the moment the leader faces an obstacle until the obstacle is no longer
                # ahead AND the leader is back on its reference (error < leader_hold_err): the wait
                # adapts to how long each safety layer takes to get round (max leader_hold_max s)
                from geometry_msgs.msg import Vector3
                hd = float(self.get_parameter("leader_hold_dist").value)
                self.declare_parameter("leader_hold_err", 0.15)
                self.declare_parameter("leader_hold_max", 40.0)
                e_thr = float(self.get_parameter("leader_hold_err").value)
                t_max = float(self.get_parameter("leader_hold_max").value)
                st = {"err": 0.0, "t0": None, "ok": None}
                self.create_subscription(Float64, "/lf_leader/error_norm",
                                         lambda m: st.__setitem__("err", float(m.data)), 10)

                def _detour_cb(m):
                    now = self._now_s()
                    ahead = m.x < hd and abs(m.y) < 90.0
                    if ahead and not self.leader_avoiding:
                        st["t0"] = now
                    if ahead:
                        _set_hold(True)
                    elif self.leader_avoiding:
                        # back on the reference for 1 s (no release on a momentary dip)
                        if st["err"] < e_thr:
                            st["ok"] = st.get("ok") or now
                        else:
                            st["ok"] = None
                        done = (st["ok"] is not None and now - st["ok"] >= 1.0) or \
                            (st["t0"] is not None and now - st["t0"] > t_max)
                        _set_hold(not done)
                    if not self.leader_avoiding:
                        st["ok"] = None
                self.create_subscription(Vector3, "/lf_leader/obs_nearest", _detour_cb, 10)
            elif mode in ("beside", "approach"):
                from geometry_msgs.msg import Vector3
                hd = float(self.get_parameter("leader_hold_dist").value)
                if mode == "beside":
                    cond = lambda m: m.x < hd and 60.0 <= abs(m.y) <= 120.0          # noqa: E731
                elif layer == "cbf":
                    cond = lambda m: m.x < hd and abs(m.y) < 90.0                    # noqa: E731
                else:
                    def cond(m):
                        # A zero z is a legacy report with only range and bearing.
                        if m.z > 0.0:
                            return m.z < hd
                        return m.x < hd and abs(m.y) < 90.0

                # source "leader": the formation leader only; "chain": the leader OR this
                # follower's parent (a second-line follower also waits while the first-line
                # follower ahead of it passes the obstacle)
                topics = ["/lf_leader/obs_nearest"]
                if str(self.get_parameter("leader_hold_source").value) == "chain":
                    pt = str(self.get_parameter("leader_pose_topic").value).rsplit("/", 1)[0] + "/obs_nearest"
                    if pt not in topics:
                        topics.append(pt)
                flags = {tp: False for tp in topics}

                def _src_cb(tp, m):
                    flags[tp] = cond(m)
                    _set_hold(any(flags.values()))
                for tp in topics:
                    self.create_subscription(Vector3, tp, lambda m, tp=tp: _src_cb(tp, m), 10)
            else:
                self.create_subscription(Bool, lat, lambda m: _set_hold(m.data), 10)
            if layer == "apf":
                self._apf_hold_scale = hold
            else:
                inner = self.cmd_pub.publish

                def _held_publish(msg):
                    if self._hold_active():
                        out = Twist()
                        out.linear.x = float(msg.linear.x) * hold
                        out.angular.z = float(msg.angular.z)
                        msg = out
                    inner(msg)
                self.cmd_pub.publish = _held_publish

        side_val = float(self.get_parameter("side").value)
        side_str = "LEFT" if side_val > 0.0 else "RIGHT"
        self.get_logger().info(
            f"Follower {robot_id} | odom: {odom_topic} | cmd: {cmd_topic}"
        )
        self.get_logger().info(
            f"Scan: {scan_topic} | Leader: {leader_pose_topic} | debug: {dbg}/"
        )
        self.get_logger().info(
            f"Formation: {side_str} | side={side_val:+.1f} | "
            f"d={self.get_parameter('offset_d').value}m "
            f"L={self.get_parameter('offset_L').value}m"
        )
        self.get_logger().info(
            f"Active controller: {self.controller_type} "
            f"(ptsmc always computed in parallel and published for validation)"
        )
        self.get_logger().info(
            f"heading_ref={self.heading_ref} | parent twist from: "
            + (f"{self.get_parameter('leader_cmd_topic').value}" if self.twist_source == "cmd"
               else "pose finite difference + EMA")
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

    def _now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _parent_avoid_cb(self, msg):
        if self.parent_avoiding and not msg.data:
            self.parent_avoid_end = self._now_s()
        self.parent_avoiding = bool(msg.data)

    def _leader_ref_cb(self, msg: Twist):
        self.ref_v = float(msg.linear.x)
        self.ref_w = float(msg.angular.z)
        self.have_ref = True

    def _leader_cmd_cb(self, msg: Twist):
        self.vL_cmd = float(msg.linear.x)
        self.wL_cmd = float(msg.angular.z)

    def leader_cb(self, msg: PoseStamped):
        self.lx = float(msg.pose.position.x)
        self.ly = float(msg.pose.position.y)
        q = msg.pose.orientation
        self.lth = yaw_from_quat(
            float(q.x), float(q.y), float(q.z), float(q.w)
        )
        self.have_leader = True

        if self.twist_stamp == "header":
            st = msg.header.stamp
            t_msg = float(st.sec) + 1e-9 * float(st.nanosec)
            if t_msg <= 0.0:
                t_msg = self.get_clock().now().nanoseconds * 1e-9
            if (self._lx_prev is not None and self.lx == self._lx_prev
                    and self.ly == self._ly_prev and self.lth == self._lth_prev):
                return                                  # same pose re-published: no new information
            if self._leader_prev_time is not None:
                dt = t_msg - self._leader_prev_time
                if dt > 1e-4:
                    dlx = self.lx - self._lx_prev
                    dly = self.ly - self._ly_prev
                    dlth = wrap_to_pi(self.lth - self._lth_prev)
                    vL_raw = (dlx * math.cos(self.lth) + dly * math.sin(self.lth)) / dt
                    wL_raw = dlth / dt
                    alpha = self.clamp(float(self.get_parameter("leader_vel_ema_alpha").value), 0.0, 1.0)
                    self.vL_est = (1.0 - alpha) * self.vL_est + alpha * vL_raw
                    self.wL_est = (1.0 - alpha) * self.wL_est + alpha * wL_raw
            if self._leader_prev_time is None or t_msg > self._leader_prev_time:
                self._lx_prev, self._ly_prev, self._lth_prev = self.lx, self.ly, self.lth
                self._leader_prev_time = t_msg
            return

        now = self.get_clock().now()
        if self._leader_prev_time is not None:
            dt = (now - self._leader_prev_time).nanoseconds * 1e-9
            if dt > 1e-4:
                dlx = self.lx - self._lx_prev
                dly = self.ly - self._ly_prev
                dlth = wrap_to_pi(self.lth - self._lth_prev)
                vL_raw = (dlx * math.cos(self.lth) + dly * math.sin(self.lth)) / dt
                wL_raw = dlth / dt
                alpha = self.clamp(float(self.get_parameter("leader_vel_ema_alpha").value), 0.0, 1.0)
                self.vL_est = (1.0 - alpha) * self.vL_est + alpha * vL_raw
                self.wL_est = (1.0 - alpha) * self.wL_est + alpha * wL_raw

        self._lx_prev, self._ly_prev, self._lth_prev = self.lx, self.ly, self.lth
        self._leader_prev_time = now

    # --------------------------
    # APF helpers (unchanged)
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

    def _split_teammates(self, pts):
        """Teammate returns count only inside apf_d0_mate; obstacles keep the full d0.
        No-op when n_robots = 0 (frozen behaviour) or before any teammate pose arrives."""
        if not self.mates:
            return pts
        c, s = math.cos(self.th), math.sin(self.th)
        mates_b = [(c * (mx - self.x) + s * (my - self.y),
                    -s * (mx - self.x) + c * (my - self.y))
                   for mx, my in self.mates.values()]
        rm = float(self.get_parameter("mate_radius").value)
        d0m = float(self.get_parameter("apf_d0_mate").value)
        keep = []
        for r, ux, uy in pts:
            is_mate = any(math.hypot(r * ux - bx, r * uy - by) < rm for bx, by in mates_b)
            if (not is_mate) or r < d0m:
                keep.append((r, ux, uy))
        return keep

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

        pts = self._split_teammates(self._scan_points_front(scan, front_half, d0))
        pts = pts + failed_points(self, front_half, d0)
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

    def _mate_cb(self, j, m):
        self.mates[j] = (float(m.pose.position.x), float(m.pose.position.y))
        self._mate_t[j] = self.get_clock().now().nanoseconds * 1e-9

    def _prune_mates(self):
        if not self.mates:
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        tmo = float(self.get_parameter("mate_timeout").value)
        for j in [j for j, tj in self._mate_t.items() if now - tj > tmo]:
            self.mates.pop(j, None)
            self._mate_t.pop(j, None)

    # --------------------------
    # Main control loop
    # --------------------------
    def _hold_active(self):
        return self.leader_avoiding or self._now_s() - self.leader_avoid_end < self._hold_after

    def _publish_obs_nearest(self):
        self._obs_pub.publish(obstacle_report(self))

    def step(self):
        self._prune_mates()
        self._obs_k += 1
        if self._obs_k % 5 == 0:
            self._publish_obs_nearest()
        start_exec = time.perf_counter()
        if not self.have_odom or not self.have_leader or self.t0 is None:
            return

        now = self.get_clock().now()
        if self.last_step_time is None:
            self.last_step_time = now
        dt_real = (now - self.last_step_time).nanoseconds * 1e-9
        self.last_step_time = now
        dt_real = max(0.0, min(0.1, dt_real))
        t = (now - self.t0).nanoseconds * 1e-9

        # --- Self-diagnostic: achieved step() rate, measured from inside
        # the node (no CLI/DDS measurement artifacts). RESOLVED: the timer
        # requests 50 Hz but Gazebo's /clock publishes at 10 Hz, capping the
        # callback at ~20 Hz. step() itself costs only ~1-2 ms (see the
        # execution-time diagnostic below), so the controller is not the
        # limiting factor. self.dt stays at 0.02 to encode the design intent;
        # on hardware or a faster clock the loop runs at the full 50 Hz.
        if not hasattr(self, '_diag_dt_accum'):
            self._diag_dt_accum = 0.0
            self._diag_dt_count = 0
        self._diag_dt_accum += dt_real
        self._diag_dt_count += 1
        # Logged ONCE per run: enough to record the achieved rate in every
        # frozen dataset without cluttering the log.
        if self._diag_dt_count >= 250 and not getattr(self, "_diag_dt_logged", False):
            self._diag_dt_logged = True
            avg_dt = self._diag_dt_accum / self._diag_dt_count
            self.get_logger().info(
                f"[DIAG] step() achieved rate: {1.0/avg_dt:.1f} Hz "
                f"(avg dt={avg_dt*1000:.2f} ms over {self._diag_dt_count} cycles, "
                f"target dt={self.dt*1000:.1f} ms)"
            )
            self._diag_dt_accum = 0.0
            self._diag_dt_count = 0

        vmax = float(self.get_parameter("vmax").value)
        wmax = float(self.get_parameter("wmax").value)
        forward_only = bool(self.get_parameter("forward_only").value)

        # --------------------------
        # Post-avoidance convergence boost -- SUPERVISORY decision, made
        # BEFORE the (single) controller call, per review. Uses the
        # PREVIOUS cycle's e_dist (self._last_e_dist) for the continuation
        # check, since this cycle's e_dist doesn't exist until the
        # controller runs. At the achieved ~20 Hz this is a ~50ms-old
        # estimate against a 3.5s boost duration -- negligible lag, not a
        # duplicated computation; this is the standard resolution for this
        # kind of supervisor-needs-controller-output-before-it-runs case.
        # --------------------------
        kx = float(self.get_parameter("kx").value)
        ky = float(self.get_parameter("ky").value)
        kth = float(self.get_parameter("kth").value)

        if self._converge_boost_active:
            boost_dur = float(self.get_parameter("converge_boost_duration").value)
            boost_thresh = float(self.get_parameter("converge_boost_err_thresh").value)
            elapsed = (
                t - self._converge_boost_start_t
                if self._converge_boost_start_t else 0.0
            )
            if elapsed > boost_dur or self._last_e_dist < boost_thresh:
                self._converge_boost_active = False
                self.get_logger().info(
                    f"Convergence boost ended — "
                    f"error={self._last_e_dist:.3f}m elapsed={elapsed:.1f}s"
                )
            else:
                kx *= float(self.get_parameter("converge_boost_kx").value)
                ky *= float(self.get_parameter("converge_boost_ky").value)
                kth *= float(self.get_parameter("converge_boost_kth").value)

        # --------------------------
        # Build state dict + call controller (SINGLE call -- gains already
        # resolved above by the supervisor)
        # --------------------------
        # NOTE (deferred per review): this state dict is built inline here.
        # Future controllers will duplicate this same ~10-line block;
        # extracting a build_controller_state() helper (or common/
        # controller_state.py) is the right eventual fix, but explicitly
        # deferred until a second controller (PTSMC) actually needs it --
        # premature extraction now would be guessing at the abstraction.
        ff_v = self.vL_cmd if self.twist_source == "cmd" else self.vL_est
        ff_w = self.wL_cmd if self.twist_source == "cmd" else self.wL_est
        gate = str(self.get_parameter("ff_gate").value)
        if self.have_ref and (gate == "ref" or (gate == "avoid" and (
                self.parent_avoiding or self._now_s() - self.parent_avoid_end
                < float(self.get_parameter("ff_gate_hold").value)))):
            ff_v, ff_w = self.ref_v, self.ref_w
        state = {
            "robot_x": self.x, "robot_y": self.y, "robot_theta": self.th,
            "leader_x": self.lx, "leader_y": self.ly, "leader_theta": self.lth,
            "leader_v": ff_v,
            "leader_w": ff_w,
            "heading_ref": self.heading_ref,
            # nominal parent twist (falls back to the feedforward source until it arrives)
            "ref_v": self.ref_v if self.have_ref else (self.vL_cmd if self.twist_source == "cmd" else self.vL_est),
            "ref_w": self.ref_w if self.have_ref else (self.wL_cmd if self.twist_source == "cmd" else self.wL_est),
            "offset_d": float(self.get_parameter("offset_d").value),
            "offset_L": float(self.get_parameter("offset_L").value),
            "side": float(self.get_parameter("side").value),
            # Nominal gains, shared by BOTH controllers: PTSMC's u_nom term
            # is structurally identical to the NKF law, so the same kx/ky/kth
            # feed both. (The old separate smc_ky is gone -- PTSMC no longer
            # has its own lateral gain.)
            "kx": kx, "ky": ky, "kth": kth,
            "deadband": float(self.get_parameter("formation_deadband").value),
            "vmax": vmax, "wmax": wmax, "forward_only": forward_only,
            "t": self._now_s(),
            # cap factor now (1 = no hold). Informational: the cap is applied to the speed
            # command identically for every controller (see the hold wrapper)
            "hold": self._cap_scale if (self._cap_scale < 1.0 and self._hold_active()) else 1.0,
        }
        result = self.controller.compute_control(state)
        if self.controller is self.mpc:
            self._mpc_ms.append(result["solve_ms"])
            if len(self._mpc_ms) >= 1000:
                ms = sorted(self._mpc_ms)
                self.get_logger().info(
                    f"[MPC] solve time over {len(ms)} steps: mean {sum(ms)/len(ms):.2f} ms, "
                    f"p99 {ms[int(0.99*len(ms))-1]:.2f} ms, max {ms[-1]:.2f} ms")
                self._mpc_ms = []

        if self.have_ref:
            vsx, vsy = station_velocity(self.ref_v, self.ref_w, state["offset_d"],
                                        state["offset_L"], state["side"])
            rt = Twist()
            rt.linear.x = math.hypot(vsx, vsy)
            rt.angular.z = self.ref_w
            self.ref_twist_pub.publish(rt)

        xd, yd, thd = result["xd"], result["yd"], result["thd"]
        ex, ey, eth = result["ex"], result["ey"], result["eth"]
        e_dist = result["e_dist"]
        formation_err = result["formation_err"]
        v_track, w_track = result["v_track"], result["w_track"]

        self._last_e_dist = e_dist   # feeds next cycle's boost decision

        # --------------------------
        # PTSMC PARALLEL VALIDATION (per review) -- reuses `result` when
        # PTSMC is already the active controller (avoids computing it
        # twice); otherwise computed fresh from the same state dict for
        # inspection only, NOT part of the boost/APF/blending decisions.
        # --------------------------
        if self.controller is self.ptsmc:
            ptsmc_result = result
        else:
            ptsmc_result = self.ptsmc.compute_control(state)
        self.ptsmc_s1_pub.publish(Float64(data=float(ptsmc_result["s1"])))
        self.ptsmc_s2_pub.publish(Float64(data=float(ptsmc_result["s2"])))
        self.ptsmc_R1_pub.publish(Float64(data=float(ptsmc_result["R1"])))
        self.ptsmc_R2_pub.publish(Float64(data=float(ptsmc_result["R2"])))
        self.ptsmc_vff_pub.publish(Float64(data=float(ptsmc_result["v_ff"])))
        self.ptsmc_wff_pub.publish(Float64(data=float(ptsmc_result["omega_ff"])))
        self.ptsmc_vtrack_pub.publish(Float64(data=float(ptsmc_result["v_track"])))
        self.ptsmc_wtrack_pub.publish(Float64(data=float(ptsmc_result["w_track"])))
        self.controller_type_pub.publish(String(data=self.controller_type))

        # --------------------------
        # APF avoidance (unchanged)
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

        # A parent hold slows formation tracking, including the tracking share
        # of the blend. The local avoidance and escape speeds retain authority.
        if self._apf_hold_scale < 1.0 and self._hold_active():
            v_track *= self._apf_hold_scale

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
            if bool(self.get_parameter("apf_escape").value):
                v_cmd, w_cmd = apf_escape(v_cmd, w_cmd, pts_used, dmin, d_stop, self.avoid_side_sign)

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
        
        # --------------------------------------------------
        # Execution-time diagnostic
        # --------------------------------------------------
        exec_ms = (time.perf_counter() - start_exec) * 1000.0
        
        if not hasattr(self, "_diag_exec_accum"):
            self._diag_exec_accum = 0.0
            self._diag_exec_count = 0
        
        self._diag_exec_accum += exec_ms
        self._diag_exec_count += 1  
        
        # Logged ONCE per run (see note on the rate diagnostic above).
        if self._diag_exec_count >= 250 and not getattr(self, "_diag_exec_logged", False):
            self._diag_exec_logged = True
            avg_exec = self._diag_exec_accum / self._diag_exec_count
            self.get_logger().info(
                f"[DIAG] step() execution time: "
                f"{avg_exec:.2f} ms "
                f"(max theoretical rate ≈ {1000.0/avg_exec:.1f} Hz)" 
            )    
            self._diag_exec_accum = 0.0
            self._diag_exec_count = 0
        


def main():
    rclpy.init()
    node = VShapeFollower()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    

    try:
        #rclpy.spin(node)       
        executor.spin()

    except KeyboardInterrupt:
        pass

    finally:

        executor.shutdown()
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
