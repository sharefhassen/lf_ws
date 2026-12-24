"""
bas_filter.py -- discrete barrier-state (BaS) predictive safety filter for a unicycle (Paper B).

Almubarak et al. (RA-L 2022): the safety constraints are folded into a barrier state w that is
appended to the system state and driven to stay small by the optimal controller. Here the filter
solves, every control cycle, over a horizon of N steps (body frame, robot at the origin):

    x_{k+1} = f(x_k, u_k) = x_k + dt [v cos th, v sin th, w]          (unicycle)
    w_{k+1} = beta(x_{k+1}) = sum_i B(h_i(x_{k+1}))                     (barrier state)
    h_i(x)  = |p - o_i|^2 - d_s^2,  B(h) = 1/h - 1/h_r for h < h_r, else 0
    min_u   sum_k (u_k - u_nom)' R (u_k - u_nom) + q_w w_{k+1}^2
    s.t.    0 <= v <= vmax, |w| <= wmax

and applies u_0. The problem is solved with iLQR on the barrier-state-augmented system (Gauss-
Newton: the cost on w_{k+1} enters through the barrier state's Jacobian), with projected (clamped)
inputs and warm starts. Infeasible starts may improve during the line search. If none of the
resulting plans is feasible, evaluate a turn in place and suppress forward motion.
B vanishes beyond the influence distance (h_r), so the filter leaves the nominal command untouched
when nothing is near -- unlike the APF, which reacts from 0.6 m.

Unlike the one-step CBF-QP, the horizon lets the filter start turning before braking is the only
safe option, which is what removes the head-on deadlock.
"""
import math

import numpy as np
from geometry_msgs.msg import Twist

from lf_leader_ctrl.safety.cbf_qp import body_points


class BaSFilter:
    def __init__(self, vmax=0.2, wmax=1.5, dt=0.2, horizon=15, d_safe=0.19, d_influence=0.6,
                 q_w=2e-4, r_v=1.0, r_w=0.05, iters=5, q_p=20.0, r_dw=0.0):
        self.vmax, self.wmax, self.dt, self.N = vmax, wmax, dt, int(horizon)
        self.ds2 = d_safe ** 2
        self.hr = d_influence ** 2 - d_safe ** 2           # h at the influence distance
        self.q_w, self.R = q_w, np.diag([r_v, r_w])
        ew, e4 = np.array([0.0, 1.0]), np.array([0.0, 0.0, 0.0, 1.0])
        self._Eww, self._E44, self._Ewe4 = np.outer(ew, ew), np.outer(e4, e4), np.outer(ew, e4)
        self._D = np.diag([1.0, 1.0, 0.0, 0.0])
        self.iters = iters
        self.q_p = q_p                                      # stay near the nominal path (progress)
        self.U = None                                       # warm start (N x 2)
        self.side = 0.0                                     # committed swerve side (+1 left, -1 right)
        self.idle = 0                                       # cycles since the filter last acted
        # turn-rate smoothness: cost r_dw (w_k - w_{k-1})^2 over the horizon, with w_{-1} = the last
        # applied command. Implemented by augmenting the state with the previous turn rate
        # (x = [x, y, th, w_prev], w_prev_{k+1} = w_k), so iLQR handles it exactly.
        self.r_dw = float(r_dw)
        self.w_prev = 0.0

    # ------------------------------------------------------------ model
    def _roll(self, U):
        X = np.zeros((self.N + 1, 4))
        X[0, 3] = self.w_prev
        for k in range(self.N):
            x, y, th, _ = X[k]
            v, w = U[k]
            X[k + 1] = (x + self.dt * v * math.cos(th), y + self.dt * v * math.sin(th), th + self.dt * w, w)
        return X

    def _barrier(self, x, O):
        """-> w = beta(x), d beta / dx (3,), h_min."""
        if len(O) == 0:
            return 0.0, np.zeros(4), float("inf")
        d = x[:2] - O                                       # (K, 2)
        h = np.einsum("ij,ij->i", d, d) - self.ds2
        hmin = float(h.min())
        act = h < self.hr
        if not act.any():
            return 0.0, np.zeros(4), hmin
        hh = np.maximum(h[act], 1e-6)
        beta = float(np.sum(1.0 / hh - 1.0 / self.hr))
        grad = np.zeros(4)
        grad[:2] = np.sum((-1.0 / hh ** 2)[:, None] * 2.0 * d[act], axis=0)
        return beta, grad, hmin

    def _barrier_all(self, Xs, O):
        """Vectorised _barrier over the states Xs (M, 4) -> beta (M,), grad (M, 4), h_min (M,).
        Same arithmetic as _barrier, one numpy call instead of M Python calls (2026-12-19)."""
        M = len(Xs)
        if len(O) == 0:
            return np.zeros(M), np.zeros((M, 4)), np.full(M, float("inf"))
        d = Xs[:, None, :2] - O[None, :, :]                 # (M, K, 2)
        h = np.einsum("mki,mki->mk", d, d) - self.ds2
        hmin = h.min(axis=1)
        act = h < self.hr
        hh = np.where(act, np.maximum(h, 1e-6), 1.0)
        beta = np.where(act, 1.0 / hh - 1.0 / self.hr, 0.0).sum(axis=1)
        gw = np.where(act, -1.0 / hh ** 2, 0.0)
        grad = np.zeros((M, 4))
        grad[:, :2] = np.einsum("mk,mki->mi", gw, 2.0 * d)
        return beta, grad, hmin

    def _cost(self, X, U, u_nom, O):
        du = U - u_nom
        c = float(np.einsum("ki,ij,kj->", du, self.R, du))
        c += self.r_dw * float(np.sum((U[:, 1] - X[:-1, 3]) ** 2))
        ep = X[1:, :2] - self.Xref[1:, :2]
        c += self.q_p * float(np.sum(ep * ep))
        b, _, hm = self._barrier_all(X[1:], O)
        c += self.q_w * float(np.sum(b * b))
        return c, float(hm.min()) if len(hm) else float("inf")

    def _clamp(self, u):
        return np.array([min(max(u[0], 0.0), self.vmax), min(max(u[1], -self.wmax), self.wmax)])

    # ------------------------------------------------------------ iLQR
    def solve(self, u_nom, pts, ref_xy=None):
        """ref_xy: optional (N+1, 2) future reference positions in the body frame (the leader's
        path ahead). Without it the reference is where the nominal command would drive."""
        u_nom = self._clamp(np.asarray(u_nom, float))
        O = np.array([(ox, oy) for ox, oy, _ in pts], float).reshape(-1, 2)
        if getattr(self, "thin", 0.0) > 0.0 and len(O) > 1:
            # keep one LiDAR point per thin x thin cell (neighbouring beams of one obstacle are
            # ~1 cm apart at 0.5 m; the barrier changes little, the cost per point a lot)
            _, idx = np.unique(np.round(O / self.thin).astype(np.int64), axis=0, return_index=True)
            O = O[np.sort(idx)]
        Unom = np.tile(u_nom, (self.N, 1))
        self.Xref = self._roll(Unom)                        # where the nominal command would go
        if ref_xy is not None:
            self.Xref = self.Xref.copy()
            self.Xref[:, :2] = ref_xy
        if len(O) == 0 or self._barrier_free(self._roll(Unom), O):
            self.U = Unom                                   # nothing within reach: pass through
            self.w_prev = float(u_nom[1])
            self.idle += 1
            if self.idle > 10:
                self.side = 0.0                             # forget the side after ~1 s clear
            return u_nom.copy(), {"active": False, "h_min": float("inf"), "iters": 0}
        # Multi-start: a gradient method cannot leave the symmetric head-on saddle by itself, so
        # also start from a left and a right swerve, plus the shifted previous solution (keeps the
        # chosen side); keep the cheapest converged plan.
        # Once a side is chosen it is kept (hysteresis): flipping sides between cycles makes the
        # robot weave in front of the obstacle and stall.
        starts = [Unom]
        for sgn in ((1.0, -1.0) if self.side == 0.0 else (self.side,)):
            Us = Unom.copy(); Us[:, 1] = sgn * 0.6 * self.wmax; Us[:, 0] = 0.5 * u_nom[0]
            starts.append(Us)
        if self.U is not None:
            starts.append(np.vstack([self.U[1:], self.U[-1:]]))
        best = None
        for U0 in starts:
            U, X, J, hmin, it = self._ilqr(U0, u_nom, O)
            if best is None or (hmin > 0) > (best[3] > 0) or ((hmin > 0) == (best[3] > 0) and J < best[2]):
                best = (U, X, J, hmin, it)
        U, X, J, hmin, it = best
        if not hmin > 0.0 and getattr(self, "infeasible", "turn") == "legacy":
            # legacy (2026-12-18): keep the best infeasible plan; only stop translating once
            # the robot is already inside the margin
            self.U = U
            self.idle = 0
            wm = float(np.mean(U[: max(3, self.N // 3), 1]))
            if self.side == 0.0 and abs(wm) > 0.05:
                self.side = 1.0 if wm > 0 else -1.0
            u0 = U[0]
            if float(np.min(np.einsum("ij,ij->i", O, O))) < self.ds2:
                u0 = np.array([0.0, u0[1]])
            self.w_prev = float(u0[1])
            return u0, {"active": bool(np.abs(u0 - u_nom).max() > 1e-3), "h_min": hmin, "iters": it}
        if not hmin > 0.0:
            # The static scan model permits turning without translating. Prefer the
            # detour direction, even if an infeasible optimizer iterate turned away.
            turn = u_nom[1] if abs(u_nom[1]) > 1e-3 else U[0, 1]
            U = np.zeros_like(U)
            U[:, 1] = turn
            _, hmin = self._cost(self._roll(U), U, u_nom, O)
            # Already at/inside the margin: braking still takes precedence. Keep
            # the nonpositive h_min visible and discard this infeasible warm start.
        self.U = U if hmin > 0.0 else None
        self.idle = 0
        wm = float(np.mean(U[: max(3, self.N // 3), 1]))
        if self.side == 0.0 and abs(wm) > 0.05:
            self.side = 1.0 if wm > 0 else -1.0
        u0 = U[0]
        active = bool(np.abs(u0 - u_nom).max() > 1e-3)
        self.w_prev = float(u0[1])
        return u0, {"active": active, "h_min": hmin, "iters": it}

    def _ilqr(self, U, u_nom, O):
        U = np.array([self._clamp(u) for u in U])
        X = self._roll(U)
        J, hmin = self._cost(X, U, u_nom, O)
        it = 0
        for it in range(1, self.iters + 1):
            # backward pass (Gauss-Newton on the barrier state)
            Vx, Vxx = np.zeros(4), np.zeros((4, 4))
            K = np.zeros((self.N, 2, 4)); kff = np.zeros((self.N, 2))
            bb, gg, _ = self._barrier_all(X[1:], O)
            # same arithmetic as before, with the constant matrices built once and the 2x2
            # inverse in closed form (2026-12-19)
            D2 = 2.0 * self.q_p * self._D; R2 = 2.0 * self.R
            Quu0 = R2 + 1e-6 * np.eye(2) + 2.0 * self.r_dw * self._Eww
            Qxx0 = 2.0 * self.r_dw * self._E44; Qux0 = 2.0 * self.r_dw * self._Ewe4
            A = np.eye(4); A[3, 3] = 0.0
            B = np.zeros((4, 2)); B[2, 1] = self.dt; B[3, 1] = 1.0
            EP = X[1:] - self.Xref[1:]
            for k in reversed(range(self.N)):
                x, u = X[k], U[k]
                gb = gg[k]
                lx1 = (2.0 * self.q_w * bb[k]) * gb
                lx1[0] += 2.0 * self.q_p * EP[k, 0]; lx1[1] += 2.0 * self.q_p * EP[k, 1]
                Vx_n = Vx + lx1
                Vxx_n = Vxx + (2.0 * self.q_w) * np.outer(gb, gb) + D2
                th, v = x[2], u[0]
                c, sn = math.cos(th), math.sin(th)
                A[0, 2] = -self.dt * v * sn; A[1, 2] = self.dt * v * c
                B[0, 0] = self.dt * c; B[1, 0] = self.dt * sn
                dw = u[1] - x[3]
                Qx = A.T @ Vx_n; Qx[3] -= 2.0 * self.r_dw * dw
                Qu = R2 @ (u - u_nom) + B.T @ Vx_n; Qu[1] += 2.0 * self.r_dw * dw
                Qxx = A.T @ (Vxx_n @ A) + Qxx0
                BV = B.T @ Vxx_n
                Quu = BV @ B + Quu0
                Qux = BV @ A - Qux0
                det = Quu[0, 0] * Quu[1, 1] - Quu[0, 1] * Quu[1, 0]
                Qi = np.array([[Quu[1, 1], -Quu[0, 1]], [-Quu[1, 0], Quu[0, 0]]]) / det
                kff[k] = -Qi @ Qu
                K[k] = -Qi @ Qux
                KQ = K[k].T @ Quu
                Vx = Qx + KQ @ kff[k] + K[k].T @ Qu + Qux.T @ kff[k]
                Vxx = Qxx + KQ @ K[k] + K[k].T @ Qux + Qux.T @ K[k]
                Vxx = 0.5 * (Vxx + Vxx.T)
            # Keep feasible plans feasible and allow infeasible starts to improve.
            improved = False
            for a in (1.0, 0.5, 0.25, 0.1, 0.03):
                Xn = np.zeros_like(X); Un = np.zeros_like(U)
                Xn[0] = X[0]
                for k in range(self.N):
                    Un[k] = self._clamp(U[k] + a * kff[k] + K[k] @ (Xn[k] - X[k]))
                    th, v, w = Xn[k][2], Un[k][0], Un[k][1]
                    Xn[k + 1, :3] = Xn[k, :3] + self.dt * np.array([v * math.cos(th), v * math.sin(th), w])
                    Xn[k + 1, 3] = w
                Jn, hn = self._cost(Xn, Un, u_nom, O)
                if Jn < J and (hn > 0.0 or hn > hmin):
                    X, U, J, hmin, improved = Xn, Un, Jn, hn, True
                    break
            if not improved:
                break
        return U, X, J, hmin, it

    def _barrier_free(self, X, O):
        for k in range(1, self.N + 1):
            d = X[k][:2] - O
            if (np.einsum("ij,ij->i", d, d) - self.ds2 < self.hr).any():
                return False
        return True


def install_bas(node, mates_attr="mates", pose_attrs=("x", "y", "th")):
    """Wrap node.cmd_pub so every command passes through the BaS filter (APF must be off)."""
    defaults = {"bas_horizon": 15, "bas_dt": 0.2, "bas_d_safe": 0.19, "bas_d_influence": 0.6,
                "bas_q_w": 2e-4, "bas_r_w": 0.05, "bas_iters": 5, "bas_range": 1.2, "bas_q_p": 20.0,
                "bas_r_dw": 2.0,   # turn-rate smoothness (tuned 2026-12-16)
                "bas_follower_ref": "off",
                "bas_infeasible": "turn",   # turn: no plan stays outside the margin -> turn in place, no
                                            # forward motion | legacy: keep the best plan, stop only inside
                "bas_log_s": 10.0,
                "bas_thin": 0.0}            # [m] keep one obstacle point per cell of this size (0 = all)          # timing/fallback log period [s] (0 = off)   # off | blocked | always ("blocked" helped in the stand-in, hurt in Gazebo: pB_bas2)
    for k, d in defaults.items():
        node.declare_parameter(k, d)
    g = lambda k: node.get_parameter(k).value                                   # noqa: E731

    def param(k, d):
        try:
            return node.get_parameter(k).value
        except Exception:
            return d
    filt = BaSFilter(vmax=float(param("vmax", 0.2)), wmax=float(param("wmax", 1.5)), dt=float(g("bas_dt")),
                     horizon=int(g("bas_horizon")), d_safe=float(g("bas_d_safe")),
                     d_influence=float(g("bas_d_influence")), q_w=float(g("bas_q_w")),
                     r_w=float(g("bas_r_w")), iters=int(g("bas_iters")), q_p=float(g("bas_q_p")),
                     r_dw=float(g("bas_r_dw")))
    node.bas = filt

    def leader_ref():
        """Future points of the leader's own path (BaS as a tracker of the reference)."""
        if not (hasattr(node, "_lemniscate_xy") and hasattr(node, "s")):
            return None
        try:
            v = float(node.get_parameter("v_path_nom").value)
        except Exception:
            return None
        c, sn = math.cos(node.th), math.sin(node.th)
        out, sk = [], float(node.s)
        for k in range(filt.N + 1):
            px, py = node._lemniscate_xy(sk)
            dx, dy = px - node.x, py - node.y
            out.append((c * dx + sn * dy, -sn * dx + c * dy))
            qx, qy = node._lemniscate_xy(sk + 1e-3)
            speed = max(math.hypot(qx - px, qy - py) / 1e-3, 1e-6)
            sk += v * filt.dt / speed
        return np.array(out)
    def follower_ref():
        """Future positions of a follower's station: the parent's pose rolled forward with the
        parent's nominal (path) twist, mapped through the station offsets. Without it the plan
        is pulled along the straight line to the current station, which runs through an obstacle
        when the station is behind one (column formation, head-on): the follower then parks in
        front of the obstacle (short-horizon local minimum)."""
        if not (getattr(node, "have_ref", False) and all(hasattr(node, a) for a in ("lx", "ly", "lth"))):
            return None
        try:
            d = float(node.get_parameter("offset_d").value)
            L = float(node.get_parameter("offset_L").value)
            sd = float(node.get_parameter("side").value)
        except Exception:
            return None
        vr, wr = float(node.ref_v), float(node.ref_w)
        px, py, pth = float(node.lx), float(node.ly), float(node.lth)
        c, sn = math.cos(node.th), math.sin(node.th)
        out = []
        for k in range(filt.N + 1):
            xs = px - d * math.cos(pth) - sd * L * math.sin(pth)
            ys = py - d * math.sin(pth) + sd * L * math.cos(pth)
            dx, dy = xs - node.x, ys - node.y
            out.append((c * dx + sn * dy, -sn * dx + c * dy))
            px += filt.dt * vr * math.cos(pth)
            py += filt.dt * vr * math.sin(pth)
            pth += filt.dt * wr
        return np.array(out)

    # Followers switch to the station-path reference only while the straight line to their
    # station is blocked by an obstacle point (line-of-sight test). Used all the time, it would
    # also feed the parent's avoidance swerves into the follower's reference.
    fref_mode = str(param("bas_follower_ref", "off"))
    esc = {"on": False}

    def blocked(ref, pts):
        if ref is None or not pts:
            return False
        sx, sy = ref[0]
        ll = sx * sx + sy * sy
        if ll < 1e-6:
            return False
        r = math.sqrt(filt.ds2) + 0.10
        for ox, oy, _ in pts:
            t = max(0.0, min(1.0, (ox * sx + oy * sy) / ll))
            if (ox - t * sx) ** 2 + (oy - t * sy) ** 2 < r * r:
                return True
        return False

    from lf_leader_ctrl.safety.detour import install_detour
    det = install_detour(node, "bas_d_safe")
    node.detour = det
    raw_publish = node.cmd_pub.publish
    node.bas_stats = {"n": 0, "active": 0, "h_min": float("inf")}
    filt.infeasible = str(g("bas_infeasible"))
    filt.thin = float(g("bas_thin"))
    import time as _time
    log_n = max(1, int(round(float(g("bas_log_s")) * 10))) if float(g("bas_log_s")) > 0 else 0
    tm = {"n": 0, "sum": 0.0, "max": 0.0, "over": 0, "inf": 0}

    def publish(msg):
        mates = list(getattr(node, mates_attr, {}).values()) if hasattr(node, mates_attr) else []
        pose = tuple(float(getattr(node, a)) for a in pose_attrs) if all(hasattr(node, a) for a in pose_attrs) else None
        pts = body_points(node.scan, float(g("bas_range")), mates=mates, pose=pose,
                          mate_radius=float(param("mate_radius", 0.25)))
        if hasattr(node, "_lemniscate_xy"):
            ref = leader_ref()
        elif fref_mode in ("always", "blocked"):
            ref = follower_ref()
            if fref_mode == "blocked":
                # latch: enter when the line to the station is blocked, leave only after the
                # filter has been idle ~1 s (obstacle passed), so the reference does not flip
                if blocked(ref, pts):
                    esc["on"] = True
                elif filt.idle > 10:
                    esc["on"] = False
                if not esc["on"]:
                    ref = None
        else:
            ref = None
        u_nom = (msg.linear.x, msg.angular.z)
        g_active = False
        if det is not None:
            u_nom, ginfo = det.step(u_nom, pts, filt.vmax, filt.wmax)
            g_active = ginfo["active"]
            if g_active:
                ref = None                      # plan around the detour command, not the path behind it
        node.bas_escape = ref is not None and not hasattr(node, "_lemniscate_xy")
        t_s = _time.perf_counter()
        (v, w), info = filt.solve(u_nom, pts, ref_xy=ref)
        el = _time.perf_counter() - t_s
        if log_n:
            tm["n"] += 1; tm["sum"] += el; tm["max"] = max(tm["max"], el)
            tm["over"] += int(el > 0.1); tm["inf"] += int(not info["h_min"] > 0.0)
            if tm["n"] >= log_n:
                node.get_logger().info(
                    f"[BaS] solve mean {1e3 * tm['sum'] / tm['n']:.0f} ms, max {1e3 * tm['max']:.0f} ms, "
                    f"over 100 ms {100.0 * tm['over'] / tm['n']:.0f} %, infeasible {100.0 * tm['inf'] / tm['n']:.0f} % "
                    f"({filt.infeasible})")
                tm.update(n=0, sum=0.0, max=0.0, over=0, inf=0)
        node.avoiding = info["active"] or g_active
        st = node.bas_stats
        st["n"] += 1
        st["active"] += int(info["active"])
        st["h_min"] = min(st["h_min"], info["h_min"])
        out = Twist()
        out.linear.x, out.angular.z = float(v), float(w)
        raw_publish(out)

    node.cmd_pub.publish = publish
