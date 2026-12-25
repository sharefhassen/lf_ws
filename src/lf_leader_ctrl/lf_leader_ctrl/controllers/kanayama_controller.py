#!/usr/bin/env python3
"""
kanayama_controller.py -- Kanayama et al. (ICRA 1990) tracking law for the follower station.

    v     = v_r cos(e_theta) + kx e_x
    omega = omega_r + v_r (ky e_y + kth sin(e_theta))

(e_x, e_y, e_theta) = station error in the follower body frame, the same station
(x_d, y_d, theta_d) and heading reference as NKF and SMC (base_controller.heading_offset).

Reference twist of the station (the reviewer's point: the follower needs the STATION's
velocity, not the parent's):
    v_r     = |v_s|,  v_s = (v_P - side L w_P, -d w_P)       (parent twist from the same
                                                            feedforward source as SMC,
                                                            so the feedforward gate applies)
    omega_r = w_P + d(delta)/dt,  delta = station-velocity angle (heading_offset)
d(delta)/dt is zero on a circle at constant speed; it is estimated by a filtered finite
difference of delta (computed from the nominal path twist), clamped to +-0.5 rad/s.

Gains: the shared kx, and ky_k = ky / v_nom, kth_k = kth / v_nom, so at the nominal station
speed v_nom (0.10 m/s) the linearised lateral and heading gains equal NKF's ky and kth.
Follower cap: applied by the node to the speed command, exactly as for NKF and SMC.
Lyapunov stability (Kanayama 1990) holds for v_r > 0, ky_k > 0, kth_k > 0, kx > 0.
"""
import math
from .base_controller import BaseController, heading_offset, station_velocity


def wrap_to_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class KanayamaController(BaseController):

    def __init__(self, v_nom: float = 0.10, ddelta_max: float = 0.5, ddelta_tau: float = 0.5):
        super().__init__()
        self.v_nom = max(1e-3, float(v_nom))
        self.ddelta_max = float(ddelta_max)
        self.ddelta_tau = float(ddelta_tau)
        self._prev = None          # (t, delta)
        self._ddelta = 0.0
        self.cap_reference = False

    @staticmethod
    def clamp(v, lo, hi):
        return max(lo, min(v, hi))

    def compute_control(self, state: dict) -> dict:
        x, y, th = state["robot_x"], state["robot_y"], state["robot_theta"]
        lx, ly, lth = state["leader_x"], state["leader_y"], state["leader_theta"]
        vL, wL = state["leader_v"], state["leader_w"]
        d, L, side = state["offset_d"], state["offset_L"], state["side"]
        kx, ky, kth = state["kx"], state["ky"], state["kth"]
        vmax, wmax = state["vmax"], state["wmax"]

        cl, sl = math.cos(lth), math.sin(lth)
        xd = lx - d * cl - side * L * sl
        yd = ly - d * sl + side * L * cl
        velocity_ref = state.get("heading_ref", "parent") == "velocity"
        rv, rw = state.get("ref_v", vL), state.get("ref_w", wL)
        delta = heading_offset(rv, rw, d, L, side) if velocity_ref else 0.0
        thd = wrap_to_pi(lth + delta)

        dx, dy = xd - x, yd - y
        ex = math.cos(th) * dx + math.sin(th) * dy
        ey = -math.sin(th) * dx + math.cos(th) * dy
        eth = wrap_to_pi(thd - th)
        e_dist = math.hypot(ex, ey)
        formation_err = math.hypot(dx, dy)
        if e_dist < state["deadband"]:
            ex = ey = eth = e_dist = 0.0

        # station reference twist
        vsx, vsy = station_velocity(vL, wL, d, L, side)
        v_r = math.hypot(vsx, vsy)
        t = state.get("t")
        if t is not None and self._prev is not None and t > self._prev[0]:
            dt = t - self._prev[0]
            raw = wrap_to_pi(delta - self._prev[1]) / dt
            a = dt / (self.ddelta_tau + dt)
            self._ddelta += a * (self.clamp(raw, -self.ddelta_max, self.ddelta_max) - self._ddelta)
        if t is not None:
            self._prev = (t, delta)
        w_r = wL + self._ddelta
        if self.cap_reference and float(state.get("hold", 1.0)) < 1.0:
            # optional (off): apply the follower cap to the reference twist, keeping its
            # curvature, instead of the node scaling the speed command. Tested 2026-12-25:
            # mixed (V head-on CBF 0.67 -> 0.37 m, column 0.15 -> 0.42 m), so not used
            v_r, w_r = v_r * float(state["hold"]), w_r * float(state["hold"])

        ky_k, kth_k = ky / self.v_nom, kth / self.v_nom
        v_track = v_r * math.cos(eth) + kx * ex
        w_track = w_r + v_r * (ky_k * ey + kth_k * math.sin(eth))

        v_track = self.clamp(v_track, 0.0 if state["forward_only"] else -vmax, vmax)
        w_track = self.clamp(w_track, -wmax, wmax)
        return {"v_track": v_track, "w_track": w_track, "xd": xd, "yd": yd, "thd": thd,
                "dx": dx, "dy": dy, "ex": ex, "ey": ey, "eth": eth, "e_dist": e_dist,
                "formation_err": formation_err, "v_r": v_r, "w_r": w_r, "ddelta": self._ddelta}
