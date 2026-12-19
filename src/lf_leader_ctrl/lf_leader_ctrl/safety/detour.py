"""
detour.py -- shared detour guidance for the optimisation-based safety layers (Paper B).

APF is guidance and safety in one: from apf_d_safe (0.5-0.6 m) it picks a side and steers round the
obstacle while still moving. CBF-QP and BaS are pure filters: they change the nominal command as
little as possible, and a nominal command that points at the obstacle then ends in braking (CBF)
or in a swerve that the tracking cost pulls back (BaS). This module gives them the same guidance
APF has, so that only the safety mechanism differs between the layers:

    blend   = clamp((d_g - d_min) / (d_g - d_stop), 0, 1)      d_min over obstacle points ahead
    psi     = bearing of the nearest point + side * pi/2       (tangent: pass it on the chosen side,
                                                               side +1 = turn left, obstacle on the right)
    w_avoid = clamp(k_w * psi, +-wmax),  v_avoid = max(v_min, v_nom * (1 - 0.5 * blend))
    u       = (1 - blend) * u_nom + blend * u_avoid

The side is chosen once (away from the nearest point; ties -> left) and kept until the robot has
been clear for `release_s`, like APF's avoid-side hysteresis. Teammates are ignored here (the
filter keeps the robot-robot margin). The filter runs on the result, so safety is unchanged.
"""
import math


class Detour:
    def __init__(self, d_g=0.6, d_stop=0.19, k_w=2.0, v_min=0.04, cone=math.radians(100.0),
                 release_s=1.0, dt=0.1):
        self.d_g, self.d_stop, self.k_w, self.v_min = d_g, d_stop, k_w, v_min
        self.cone, self.release_n = cone, max(1, int(round(release_s / dt)))
        self.side, self.clear = 0.0, 0

    def step(self, u_nom, pts, vmax, wmax):
        """u_nom = (v, w); pts = [(ox, oy, is_mate)] body frame -> (v, w), info."""
        best = None
        for ox, oy, mate in pts:
            if mate:
                continue
            b = math.atan2(oy, ox)
            if abs(b) > self.cone:
                continue
            d = math.hypot(ox, oy)
            if d < self.d_g and (best is None or d < best[0]):
                best = (d, b, oy)
        if best is None:
            self.clear += 1
            if self.clear >= self.release_n:
                self.side = 0.0
            return (u_nom[0], u_nom[1]), {"active": False, "blend": 0.0, "side": self.side}
        self.clear = 0
        d, b, oy = best
        if self.side == 0.0:
            self.side = -1.0 if oy > 0.05 else 1.0            # away from the point; head-on -> left
        blend = min(max((self.d_g - d) / max(self.d_g - self.d_stop, 1e-6), 0.0), 1.0)
        psi = math.atan2(math.sin(b + self.side * math.pi / 2), math.cos(b + self.side * math.pi / 2))
        w_av = min(max(self.k_w * psi, -wmax), wmax)
        v_av = min(vmax, max(self.v_min, u_nom[0] * (1.0 - 0.5 * blend)))
        v = (1.0 - blend) * u_nom[0] + blend * v_av
        w = (1.0 - blend) * u_nom[1] + blend * w_av
        return (v, w), {"active": blend > 0.0, "blend": blend, "side": self.side}


def install_detour(node, margin_param):
    """Declare detour_* parameters; return a Detour or None when detour_enable is false."""
    for k, d in {"detour_enable": False, "detour_d": 0.6, "detour_kw": 2.0}.items():
        node.declare_parameter(k, d)
    if not bool(node.get_parameter("detour_enable").value):
        return None
    try:
        d_stop = float(node.get_parameter(margin_param).value)
    except Exception:
        d_stop = 0.19
    try:
        dt = 1.0 / float(node.get_parameter("rate_hz").value)
    except Exception:
        dt = 0.1
    return Detour(d_g=float(node.get_parameter("detour_d").value), d_stop=d_stop,
                  k_w=float(node.get_parameter("detour_kw").value), dt=dt)
