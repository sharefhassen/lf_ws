#!/usr/bin/env python3
import math
from .base_controller import BaseController, heading_offset


def wrap_to_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class NKFController(BaseController):

    def __init__(self):
        super().__init__()

    @staticmethod
    def clamp(value, lower, upper):
        return max(lower, min(value, upper))

    def compute_control(self, state):
        x = state["robot_x"]
        y = state["robot_y"]
        th = state["robot_theta"]

        lx = state["leader_x"]
        ly = state["leader_y"]
        lth = state["leader_theta"]

        d = state["offset_d"]
        L = state["offset_L"]
        side = state["side"]

        kx = state["kx"]
        ky = state["ky"]
        kth = state["kth"]

        deadband = state["deadband"]
        vmax = state["vmax"]
        wmax = state["wmax"]
        forward_only = state["forward_only"]

        cl = math.cos(lth)
        sl = math.sin(lth)

        xd = lx - d * cl - side * L * sl
        yd = ly - d * sl + side * L * cl
        # Heading reference (state["heading_ref"]):
        #   "parent"   (frozen Set B law): theta_d = parent heading
        #   "velocity": theta_d = direction the station moves along the reference path,
        #               from the nominal twist ref_v/ref_w (falls back to leader_v/_w)
        if state.get("heading_ref", "parent") == "velocity":
            rv = state.get("ref_v", state["leader_v"])
            rw = state.get("ref_w", state["leader_w"])
            thd = wrap_to_pi(lth + heading_offset(rv, rw, d, L, side))
        else:
            thd = lth

        dx = xd - x
        dy = yd - y

        ex = math.cos(th) * dx + math.sin(th) * dy
        ey = -math.sin(th) * dx + math.cos(th) * dy
        eth = wrap_to_pi(thd - th)

        e_dist = math.hypot(ex, ey)
        formation_err = math.hypot(dx, dy)

        if e_dist < deadband:
            ex = 0.0
            ey = 0.0
            eth = 0.0
            e_dist = 0.0

        v_track = kx * ex
        w_track = ky * ey + kth * eth

        if forward_only:
            v_track = self.clamp(v_track, 0.0, vmax)
        else:
            v_track = self.clamp(v_track, -vmax, vmax)

        w_track = self.clamp(w_track, -wmax, wmax)

        return {
            "v_track": v_track,
            "w_track": w_track,
            "xd": xd,
            "yd": yd,
            "thd": thd,
            "dx": dx,
            "dy": dy,
            "ex": ex,
            "ey": ey,
            "eth": eth,
            "e_dist": e_dist,
            "formation_err": formation_err,
        }
