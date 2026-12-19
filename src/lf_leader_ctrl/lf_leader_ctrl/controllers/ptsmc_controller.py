#!/usr/bin/env python3
"""
ptsmc_controller.py

Predefined-Time Sliding Mode Controller (PTSMC) -- Stage 2.

Adds the predefined-time reaching law (reaching_function) on top of
Stage 1's formation target, error computation, feedforward compensation,
and sliding variables. APF is handled separately (adaptive_apf.py).

Same interface as NKFController: compute_control(state: dict) -> dict.
Pure function, no ROS dependency.
"""
import math
from .base_controller import BaseController, heading_offset, station_velocity


def wrap_to_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class PTSMCController(BaseController):

    def __init__(self, T1: float = 12.0, T2: float = 3.0, mu: float = 2.0,
                 p: float = None, q: float = None,
                 a1: float = None, b1: float = None,
                 a2: float = None, b2: float = None,
                 ff_enable: bool = True,
                 phi1: float = 0.0, phi2: float = 0.0,
                 surface: str = "heading", ks: float = 1.0):
        super().__init__()
        # Heading sliding surface:
        #   "heading" (frozen): s2 = e_theta. Predefined-time convergence of s2 does NOT
        #       imply position convergence: holding e_theta at 0 blocks the turn a unicycle
        #       needs to remove lateral error (2026-12-12 sweep: smaller T2 -> slower).
        #   "lateral": s2 = e_theta + atan(ks * v_r * e_y), v_r = nominal station speed
        #       (Yang & Kim-type surface): s2 = 0 now means "heading toward the station".
        #   "lateral_r": the same s2, but only in the reaching term R2; the nominal
        #       kth*e_theta term is kept, so the stiff e_y -> w loop is not doubled.
        if surface not in ("heading", "lateral", "lateral_r"):
            raise ValueError(f"surface must be 'heading', 'lateral' or 'lateral_r', got {surface!r}")
        self.surface = surface
        self.ks = float(ks)
        # Diagnostic flag: when False, the leader-motion feedforward
        # (v_ff and omega_ff) is disabled, leaving u_nom + u_PT only.
        # Used to isolate the feedforward's contribution experimentally.
        self.ff_enable = ff_enable
        # Boundary layers (0 = frozen law). Inside |s| < phi the reaching term is
        # linear, R(s) = R(phi) * s / phi, continuous at |s| = phi. This bounds
        # dR/ds, which is unbounded at s = 0 for p < 1, and with the actuator lag
        # of the real robot that unbounded gain drives a heading limit cycle.
        # The guarantee becomes practical predefined-time convergence to |s| <= phi.
        self.phi1 = max(0.0, float(phi1))
        self.phi2 = max(0.0, float(phi2))
        # Predefined settling times (user-tunable, Chapter 5/7): T1 for the
        # position sliding surface s1, T2 for the heading surface s2. This
        # remains the PRIMARY, paper-consistent parameterization (matches
        # the derivation notes and the validated stress-test results).
        self.T1 = T1
        self.T2 = T2
        self.mu = mu

        # Reaching-law exponents/coefficients (Sanchez-Torres et al. 2018
        # form: p = 1 - 1/mu, q = 1 + 1/mu, a = b = pi/(mu*T)), computed
        # from T1/T2/mu by default. Any of p, q, a1, b1, a2, b2 can be
        # passed explicitly to override the derived value -- for
        # experimental tuning that doesn't map cleanly back to a settling
        # time (e.g. exploring a != b).
        self.p = p if p is not None else (1.0 - 1.0 / mu)
        self.q = q if q is not None else (1.0 + 1.0 / mu)
        self.a1 = a1 if a1 is not None else (math.pi / (mu * T1))
        self.b1 = b1 if b1 is not None else (math.pi / (mu * T1))
        self.a2 = a2 if a2 is not None else (math.pi / (mu * T2))
        self.b2 = b2 if b2 is not None else (math.pi / (mu * T2))

    @staticmethod
    def clamp(value, lower, upper):
        return max(lower, min(value, upper))

    @staticmethod
    def compute_reaching(s: float, a: float, b: float, p: float, q: float) -> float:
        """
        R(s) = (a|s|^p + b|s|^q) * sign(s).

        SIGN CONVENTION: R carries the SAME sign as s -- exactly like a
        classical proportional term (+kx*ex), NOT the target closed-loop
        dynamics ds/dt = -R(s). R is what gets ADDED to the control input.
        Getting this backwards actively destabilizes the loop instead of
        stabilizing it (see derivation notes Sec 9.2 for the numerical
        stress-test bug this exact convention exists to prevent).
        """
        return (a * abs(s) ** p + b * abs(s) ** q) * (1.0 if s >= 0.0 else -1.0)

    @classmethod
    def compute_reaching_bl(cls, s: float, a: float, b: float, p: float, q: float,
                            phi: float) -> float:
        """Reaching law with a linear boundary layer of half-width phi (phi <= 0: plain law)."""
        if phi <= 0.0 or abs(s) >= phi:
            return cls.compute_reaching(s, a, b, p, q)
        return cls.compute_reaching(phi, a, b, p, q) * s / phi

    def compute_control(self, state: dict) -> dict:
        """
        Required state keys
        --------------------
        Robot:   robot_x, robot_y, robot_theta
        Leader:  leader_x, leader_y, leader_theta, leader_v, leader_w
        Formation: offset_d, offset_L, side
        Optional:  heading_ref ("parent" default | "velocity"),
                   ref_v, ref_w (nominal parent twist for the velocity heading reference)
        Gains:   kx, ky, kth (nominal-controller gains, shared with NKF)
        Limits:  deadband, vmax, wmax, forward_only

        Returns
        -------
        dict with v_track, w_track, xd, yd, thd, ex, ey, eth, e_dist,
        formation_err, s1, s2, v_ff, omega_ff, R1, R2.
        """
        x = state["robot_x"]
        y = state["robot_y"]
        th = state["robot_theta"]

        lx = state["leader_x"]
        ly = state["leader_y"]
        lth = state["leader_theta"]
        vL = state["leader_v"]
        wL = state["leader_w"]

        d = state["offset_d"]
        L = state["offset_L"]
        side = state["side"]

        # Nominal-controller gains: same kx/ky/kth the NKF baseline uses
        # (u_nom is structurally identical to the NKF law -- Chapter 5 §5.2)
        kx = state["kx"]
        ky = state["ky"]
        kth = state["kth"]

        deadband = state["deadband"]
        vmax = state["vmax"]
        wmax = state["wmax"]
        forward_only = state["forward_only"]

        # ---- Formation target (identical to NKFController) ----
        cl, sl = math.cos(lth), math.sin(lth)
        xd = lx - d * cl - side * L * sl
        yd = ly - d * sl + side * L * cl
        # Heading reference: "parent" = frozen Set B law (theta_d = parent heading);
        # "velocity" = theta_d along the station velocity, so s2 = e_theta -> 0 is
        # compatible with exact position tracking on curves (d*wL != 0).
        velocity_ref = state.get("heading_ref", "parent") == "velocity"
        if velocity_ref:
            # geometry from the NOMINAL twist (path reference propagated down the
            # formation tree); feedforward below keeps using the parent's actual motion
            rv = state.get("ref_v", vL)
            rw = state.get("ref_w", wL)
            thd = wrap_to_pi(lth + heading_offset(rv, rw, d, L, side))
        else:
            thd = lth

        # ---- Errors, follower body frame (identical to NKFController) ----
        dx, dy = xd - x, yd - y
        ex = math.cos(th) * dx + math.sin(th) * dy
        ey = -math.sin(th) * dx + math.cos(th) * dy
        eth = wrap_to_pi(thd - th)
        e_dist = math.hypot(ex, ey)
        formation_err = math.hypot(dx, dy)

        if e_dist < deadband:
            ex = ey = eth = e_dist = 0.0

        # ---- Feedforward compensation (frozen: v_ff = f_x, no e_y*wL
        # term -- tested and rejected, notebook v3.0 Step 8.1) ----
        # v_ff = projection of the station velocity (parent's ACTUAL motion) onto the
        # follower heading. parent ref: e_theta = theta_L - theta gives the frozen
        # expression below; velocity ref: the same projection written with theta directly.
        v_leader_eff = vL - side * L * wL
        if velocity_ref:
            vsx, vsy = station_velocity(vL, wL, d, L, side)
            fx_ff = vsx * math.cos(th - lth) + vsy * math.sin(th - lth)
        else:
            fx_ff = v_leader_eff * math.cos(eth) + d * wL * math.sin(eth)
        if not self.ff_enable:
            fx_ff = 0.0

        # ---- Sliding variables ----
        s1 = ex
        if self.surface in ("lateral", "lateral_r"):
            if velocity_ref:
                vsx_r, vsy_r = station_velocity(state.get("ref_v", vL), state.get("ref_w", wL), d, L, side)
                v_r = math.hypot(vsx_r, vsy_r)
            else:
                v_r = abs(v_leader_eff)
            s2 = wrap_to_pi(eth + math.atan(self.ks * v_r * ey))
        else:
            s2 = eth

        # ---- Reaching law ----
        R1 = self.compute_reaching_bl(s1, self.a1, self.b1, self.p, self.q, self.phi1)
        R2 = self.compute_reaching_bl(s2, self.a2, self.b2, self.p, self.q, self.phi2)

        # ---- Composite control law (FROZEN, notebook v3.0 / Chapter 5):
        #   v = u_nom + u_ff + u_PT = kx*ex + fx_ff + R1
        #   w = ky*ey + kth*eth + wL + R2
        # NOTE the fixed-gain ky*ey (NOT ky*v_leader_eff*ey): the old
        # velocity-modulated coupling weakens/flips sign when
        # side*L*wL approaches/exceeds vL -- the root cause of the
        # 2x formation-error degradation in Experiment Set B. ----
        w_ff = wL if self.ff_enable else 0.0
        v_track = kx * ex + fx_ff + R1
        # lateral surface: the nominal heading term acts on s2 as well, so the whole
        # w channel drives s2 (ky*ey unchanged)
        w_track = ky * ey + kth * (s2 if self.surface == "lateral" else eth) + w_ff + R2

        if forward_only:
            v_track = self.clamp(v_track, 0.0, vmax)
        else:
            v_track = self.clamp(v_track, -vmax, vmax)
        w_track = self.clamp(w_track, -wmax, wmax)

        return {
            "v_track": v_track,
            "w_track": w_track,
            "xd": xd, "yd": yd, "thd": thd,
            "dx": dx, "dy": dy,
            "ex": ex, "ey": ey, "eth": eth,
            "e_dist": e_dist,
            "formation_err": formation_err,
            "s1": s1, "s2": s2,
            "v_ff": fx_ff,
            "omega_ff": w_ff,
            "R1": R1, "R2": R2,
        }
