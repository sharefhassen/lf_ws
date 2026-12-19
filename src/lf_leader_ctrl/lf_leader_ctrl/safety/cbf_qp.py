"""
cbf_qp.py -- control-barrier-function safety filter for a unicycle (Paper B).

Minimally modifies a nominal command u_nom = (v, w):

    min_u  (v - v0)^2 + c_w (w - w0)^2
    s.t.   dh_i/dt + gamma * h_i >= 0     for each nearby LiDAR return o_i
           0 <= v <= vmax,  |w| <= wmax

h_i uses a look-ahead point p = (l, 0) in the body frame (the axle point does not depend on w,
so a CBF on it could only brake; p does): h_i = |p - o_i|^2 - d_s^2, and in the body frame

    dh_i/dt = 2 (l - ox) v - 2 oy l w      (obstacles static over one step)

so every constraint is a half-plane a_i . u >= b_i. The 2-variable QP is solved exactly by
checking every candidate vertex (the unconstrained optimum, projections onto each constraint
line, pairwise intersections) and keeping the cheapest feasible one -- cheap for <= 20 lines.

ROS-free: install_cbf(node, ...) wraps a node's cmd publisher so the filter runs on whatever
command the node would have sent (its own APF must be switched off).
"""
import math

from geometry_msgs.msg import Twist


def body_points(scan, d_max, n_bins=24, mates=None, pose=None, mate_radius=0.25):
    """Nearest return per angular bin within d_max, in the body frame: [(ox, oy, is_mate)]."""
    if scan is None:
        return []
    best = {}
    a0, da = float(scan.angle_min), float(scan.angle_increment)
    for k, r in enumerate(scan.ranges):
        r = float(r)
        if not math.isfinite(r) or r <= 0.0 or r < float(scan.range_min) or r > min(d_max, float(scan.range_max)):
            continue
        ang = math.atan2(math.sin(a0 + k * da), math.cos(a0 + k * da))
        b = int((ang + math.pi) / (2 * math.pi) * n_bins) % n_bins
        if b not in best or r < best[b][0]:
            best[b] = (r, ang)
    out = []
    mb = []
    if mates and pose is not None:
        x, y, th = pose
        c, s = math.cos(th), math.sin(th)
        mb = [(c * (mx - x) + s * (my - y), -s * (mx - x) + c * (my - y)) for mx, my in mates]
    for r, ang in best.values():
        ox, oy = r * math.cos(ang), r * math.sin(ang)
        out.append((ox, oy, any(math.hypot(ox - bx, oy - by) < mate_radius for bx, by in mb)))
    return out


def _solve_qp_2d(u0, weights, halfplanes):
    """min sum w_k (u_k - u0_k)^2 s.t. a.u >= b for each (a, b). -> (u, feasible)."""
    sw = (math.sqrt(weights[0]), math.sqrt(weights[1]))
    z0 = (u0[0] * sw[0], u0[1] * sw[1])
    hp = []
    for (a, b) in halfplanes:                      # scaled space z = sqrt(W) u
        az = (a[0] / sw[0], a[1] / sw[1])
        hp.append((az, b))

    def feasible(z):
        return all(az[0] * z[0] + az[1] * z[1] >= b - 1e-9 for az, b in hp)

    cands = [z0]
    for az, b in hp:
        nn = az[0] ** 2 + az[1] ** 2
        if nn < 1e-12:
            continue
        t = (b - (az[0] * z0[0] + az[1] * z0[1])) / nn
        cands.append((z0[0] + t * az[0], z0[1] + t * az[1]))
    for i in range(len(hp)):
        for j in range(i + 1, len(hp)):
            (a1, b1), (a2, b2) = hp[i], hp[j]
            det = a1[0] * a2[1] - a1[1] * a2[0]
            if abs(det) < 1e-12:
                continue
            cands.append(((b1 * a2[1] - b2 * a1[1]) / det, (a1[0] * b2 - a2[0] * b1) / det))
    best, bc = None, float("inf")
    for z in cands:
        if feasible(z):
            c = (z[0] - z0[0]) ** 2 + (z[1] - z0[1]) ** 2
            if c < bc:
                best, bc = z, c
    if best is None:
        return u0, False
    return (best[0] / sw[0], best[1] / sw[1]), True


def cbf_filter(u_nom, pts, vmax, wmax, lookahead=0.05, d_safe=0.19, d_safe_mate=0.19,
               gamma=1.0, w_weight=0.05):
    """-> (v, w), info dict (active constraints, min h, infeasible flag)."""
    l = lookahead
    hps = [((1.0, 0.0), 0.0), ((-1.0, 0.0), -vmax), ((0.0, 1.0), -wmax), ((0.0, -1.0), -wmax)]
    hmin = float("inf")
    for ox, oy, mate in pts:
        ds = d_safe_mate if mate else d_safe
        dx, dy = l - ox, -oy
        h = dx * dx + dy * dy - ds * ds
        hmin = min(hmin, h)
        # 2 dx v + 2 dy l w >= -gamma h
        hps.append(((2.0 * dx, 2.0 * dy * l), -gamma * h))
    v0 = min(max(u_nom[0], 0.0), vmax)
    w0 = min(max(u_nom[1], -wmax), wmax)
    (v, w), ok = _solve_qp_2d((v0, w0), (1.0, w_weight), hps)
    if not ok:                                     # no safe command exists: stop, turn away
        near = min(pts, key=lambda p: p[0] ** 2 + p[1] ** 2) if pts else (1.0, 0.0, False)
        v, w = 0.0, (-wmax * 0.5 if near[1] > 0 else wmax * 0.5)
    active = abs(v - v0) > 1e-3 or abs(w - w0) > 1e-3
    return (v, w), {"active": active, "infeasible": not ok, "h_min": hmin}


def install_cbf(node, mates_attr="mates", pose_attrs=("x", "y", "th")):
    """Wrap node.cmd_pub so every command is filtered. Reads parameters cbf_* from the node."""
    defaults = {"cbf_range": 1.0, "cbf_lookahead": 0.05, "cbf_d_safe": 0.19, "cbf_d_safe_mate": 0.19,
                "cbf_gamma": 1.0, "cbf_w_weight": 0.05}
    for k, d in defaults.items():
        node.declare_parameter(k, d)

    def p(k, d):
        try:
            return node.get_parameter(k).value
        except Exception:
            return d
    from lf_leader_ctrl.safety.detour import install_detour
    det = install_detour(node, "cbf_d_safe")
    node.detour = det
    pub = node.cmd_pub
    raw_publish = pub.publish
    node.cbf_active = False
    node.cbf_stats = {"n": 0, "active": 0, "infeasible": 0, "h_min": float("inf")}

    def publish(msg):
        vmax = float(p("vmax", 0.2))
        wmax = float(p("wmax", 1.5))
        mates = list(getattr(node, mates_attr, {}).values()) if hasattr(node, mates_attr) else []
        pose = tuple(float(getattr(node, a)) for a in pose_attrs) if all(hasattr(node, a) for a in pose_attrs) else None
        pts = body_points(node.scan, float(p("cbf_range", 1.0)), mates=mates, pose=pose,
                          mate_radius=float(p("mate_radius", 0.25)))
        u_nom = (msg.linear.x, msg.angular.z)
        g_active = False
        if det is not None:
            u_nom, ginfo = det.step(u_nom, pts, vmax, wmax)
            g_active = ginfo["active"]
        (v, w), info = cbf_filter(u_nom, pts, vmax, wmax,
                                  lookahead=float(p("cbf_lookahead", 0.05)), d_safe=float(p("cbf_d_safe", 0.19)),
                                  d_safe_mate=float(p("cbf_d_safe_mate", 0.19)), gamma=float(p("cbf_gamma", 1.0)),
                                  w_weight=float(p("cbf_w_weight", 0.05)))
        node.cbf_active = info["active"]
        node.avoiding = info["active"] or g_active   # drives the avoidance flag (and ff_gate)
        st = node.cbf_stats
        st["n"] += 1
        st["active"] += int(info["active"])
        st["infeasible"] += int(info["infeasible"])
        st["h_min"] = min(st["h_min"], info["h_min"])
        out = Twist()
        out.linear.x, out.angular.z = float(v), float(w)
        raw_publish(out)

    pub.publish = publish
