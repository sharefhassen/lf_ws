#!/usr/bin/env python3
"""
base_controller.py

Abstract interface for all formation controllers.

Every controller (baseline NKF, PTSMC, future HOSMC, MPC, etc.)
must implement the same compute_control() interface.
"""

from abc import ABC, abstractmethod


class BaseController(ABC):

    @abstractmethod
    def compute_control(self, state):
        """
        Compute the control command.

        Parameters
        ----------
        state : dict
            Dictionary containing the robot state,
            leader state,
            formation errors,
            obstacle information,
            and controller parameters.

        Returns
        -------
        tuple
            (v_cmd, w_cmd)
        """
        pass


# ---------------------------------------------------------------------------
# Heading reference for the follower station (shared by every controller)
# ---------------------------------------------------------------------------
import math as _math

HEADING_REFS = ("parent", "velocity")


def station_velocity(vL: float, wL: float, d: float, L: float, side: float):
    """
    Velocity of the station point r = (-d, side*L) (parent body frame) of a
    parent moving with (vL, wL):   v_s = vL*e_x + wL z x r = (vL - side*L*wL, -d*wL).
    """
    return vL - side * L * wL, -d * wL


def heading_offset(vL: float, wL: float, d: float, L: float, side: float,
                   v_blend: float = 0.03) -> float:
    """
    delta = angle of the station velocity relative to the parent heading.
    theta_d = theta_parent + delta is the heading a unicycle must have to move
    WITH its station; theta_d = theta_parent (delta = 0) is only consistent when
    d*wL = 0 (straight lines, or the row shape).

    Blended to 0 for |v_s| < v_blend: at standstill the direction is undefined.
    """
    vsx, vsy = station_velocity(vL, wL, d, L, side)
    speed = _math.hypot(vsx, vsy)
    if speed < 1e-9:
        return 0.0
    return _math.atan2(vsy, vsx) * min(1.0, speed / v_blend)
