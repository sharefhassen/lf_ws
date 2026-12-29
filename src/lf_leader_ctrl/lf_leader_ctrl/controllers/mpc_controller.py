#!/usr/bin/env python3
"""
mpc_controller.py -- nonlinear MPC on the tracking-error model of the unicycle, solved by
sequential quadratic programming with one real-time iteration per control step
(RTI, Diehl et al. 2005; error model as in Kuhne, Lages & da Silva 2004 and
Klancar & Skrjanc 2007), for the follower station.

Station, heading reference and reference twist: the same as NKF, SMC and Kanayama
(base_controller.heading_offset / station_velocity; the feedforward gate applies).

Prediction in a world-aligned frame centred on the robot (2026-12-29): robot pose z = (p_x, p_y, phi),
z_0 = (0, 0, theta), z+ = z + dt (v cos phi, v sin phi, w); station reference r_0 = (dx, dy, theta + e_th)
(heading taken on the robot's branch, so no wrapping inside the horizon), advanced with the reference
twist (v_r, w_r) held constant:  r+ = r + dt (v_r cos r_th, v_r sin r_th, w_r).

    min  sum_{k=1..N} (z_k - r_k)' Q (z_k - r_k) + sum_{k=0..N-1} (u_k - u_r)' R (u_k - u_r)   (terminal P = p_T Q)
    s.t. v_min <= v_k <= v_max,   -w_max <= w_k <= w_max,   u_r = (v_r, w_r)

Why not the body-frame error model (used until 2026-12-28): there the error vector rotates with the
robot; forward Euler inflates it by sqrt(1 + (w dt)^2) per step and the Gauss-Newton Hessian charges
turning ~ q |e|^2 dt^2, so at metres of error a follower facing away from its station turned at
~0.1 rad/s or not at all (Gazebo lemniscate, row head-on BaS: error 5 -> 13 m). In world coordinates
turning in place leaves the position error unchanged, as it should.

Each step: shift the previous input sequence, roll the NONLINEAR model out, linearise along
that trajectory (time-varying A_k, B_k), and solve the box-constrained QP in the input
correction (unconstrained optimum first; accelerated projected gradient, FISTA, if a bound
is active). The input bounds are the robot's exact limits. One iteration per step (RTI);
`sqp_iters` > 1 repeats the linearisation. Solve time (ms) is returned per step.
dt = 0.1 s, N = 20 (2 s look-ahead).

Weights: Q = diag(20, 20, 4), R = diag(1, 1), P = 5 Q. The two position weights are EQUAL on
purpose: e_x, e_y are body-frame coordinates, so turning in place rotates the error vector;
with q_x != q_y (tried 4 / 40) a follower that ends up ahead of its station facing backwards
sees turning as costly and stalls (stand-in, V head-on and lanes/BaS, 2026-12-26). With
q_x = q_y the position cost is invariant to rotation and the stall is gone.
"""
import math
import time

import numpy as np

from .base_controller import BaseController, heading_offset, station_velocity


def wrap_to_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class MPCController(BaseController):

    def __init__(self, horizon: int = 20, dt: float = 0.1,
                 q=(20.0, 20.0, 4.0), r=(1.0, 1.0), p_terminal: float = 5.0,
                 iters: int = 200, sqp_iters: int = 1, ddelta_max: float = 0.5, ddelta_tau: float = 0.5):
        super().__init__()
        self.N = int(horizon)
        self.dt = float(dt)
        self.Q = np.diag(np.asarray(q, float))
        self.R = np.diag(np.asarray(r, float))
        self.pT = float(p_terminal)
        self.iters = int(iters)
        self.sqp_iters = max(1, int(sqp_iters))
        self.ddelta_max = float(ddelta_max)
        self.ddelta_tau = float(ddelta_tau)
        self._prev = None          # (t, delta) for d(delta)/dt
        self._t_plan = None
        self.ls_alpha = 1.0        # time at which the stored plan's first input starts
        self._ddelta = 0.0
        self._U = np.zeros(2 * self.N)
        # block weights
        Qb = np.kron(np.eye(self.N), self.Q)
        Qb[-3:, -3:] *= self.pT
        self._Qb = Qb
        self._Rb = np.kron(np.eye(self.N), self.R)
        self.solve_ms = 0.0
        self.active = False        # True when the input box was active in the last solve

    @staticmethod
    def clamp(v, lo, hi):
        return max(lo, min(v, hi))

    def _rollout(self, th0, r0, U, v_r, w_r):
        """Predicted robot pose z_k and station reference r_k in a world-aligned frame centred on the
        robot (z_0 = (0, 0, th)); returns e_k = z_k - r_k and the Jacobians of z_{k+1} w.r.t. z_k, u_k."""
        N, dt = self.N, self.dt
        Z = np.zeros((N + 1, 3)); Z[0] = (0.0, 0.0, th0)
        R = np.zeros((N + 1, 3)); R[0] = r0
        As, Bs = [], []
        for k in range(N):
            ph = Z[k, 2]
            v, w = U[2 * k], U[2 * k + 1]
            c, s = math.cos(ph), math.sin(ph)
            Z[k + 1] = Z[k] + dt * np.array([v * c, v * s, w])
            rc, rs = math.cos(R[k, 2]), math.sin(R[k, 2])
            R[k + 1] = R[k] + dt * np.array([v_r * rc, v_r * rs, w_r])
            As.append(np.array([[1.0, 0.0, -dt * v * s], [0.0, 1.0, dt * v * c], [0.0, 0.0, 1.0]]))
            Bs.append(np.array([[dt * c, 0.0], [dt * s, 0.0], [0.0, dt]]))
        return Z - R, As, Bs

    def _gamma(self, As, Bs):
        N = self.N
        G = np.zeros((3 * N, 2 * N))
        for j in range(N):
            M = Bs[j]
            for k in range(j, N):
                G[3 * k:3 * k + 3, 2 * j:2 * j + 2] = M
                if k + 1 < N:
                    M = As[k + 1] @ M
        return G

    def _qp(self, H, f, lo, hi, x0):
        x = np.linalg.solve(H, -f)
        if np.all(x >= lo) and np.all(x <= hi):
            return x, False
        step = 1.0 / float(np.linalg.eigvalsh(H)[-1])
        x = np.clip(x0, lo, hi)
        y, tk = x.copy(), 1.0
        for _ in range(self.iters):
            x_new = np.clip(y - step * (H @ y + f), lo, hi)
            t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tk * tk))
            y = x_new + ((tk - 1.0) / t_new) * (x_new - x)
            if np.max(np.abs(x_new - x)) < 1e-6:
                return x_new, True
            x, tk = x_new, t_new
        return x, True

    def _solve(self, th0, r0, v_r, w_r, lo, hi, n_shift=1):
        # Warm start: the previous plan shifted by the number of MPC steps that have elapsed. The
        # follower runs at 20 Hz and dt = 0.1 s, so shifting one step per call (as until 2026-12-28)
        # put the plan half a step out of phase every other call and could sustain a period-2
        # +-w_max flip.
        n = int(min(max(n_shift, 0), self.N))
        U = self._U if n == 0 else np.concatenate([self._U[2 * n:], np.tile(self._U[-2:], n)])
        U = np.clip(U, lo, hi)
        Ur = np.tile([v_r, w_r], self.N)
        active = False
        for _ in range(self.sqp_iters):
            E, As, Bs = self._rollout(th0, r0, U, v_r, w_r)
            G = self._gamma(As, Bs)
            GQ = G.T @ self._Qb
            H = GQ @ G + self._Rb
            f = GQ @ E[1:].reshape(-1) + self._Rb @ (U - Ur)
            dU, act = self._qp(H, f, lo - U, hi - U, np.zeros_like(U))
            # Backtracking on the true (nonlinear) cost: a full Gauss-Newton step overshoots when the
            # station is metres away (position depends on heading through a long lever arm) and the
            # iterate flipped between +-w_max. Accept the largest step in 1, 1/2, ... 1/16 that lowers
            # the cost; keep the warm start if none does.
            J0 = self._cost(E, U, Ur)
            alpha = 1.0
            while alpha >= 1.0 / 16.0:
                Un = np.clip(U + alpha * dU, lo, hi)
                En, _, _ = self._rollout(th0, r0, Un, v_r, w_r)
                if self._cost(En, Un, Ur) < J0:
                    U = Un
                    break
                alpha *= 0.5
            self.ls_alpha = alpha if alpha >= 1.0 / 16.0 else 0.0
            active = active or act
        self.active = active
        return U

    def _cost(self, E, U, Ur):
        e = E[1:].reshape(-1)
        du = U - Ur
        return float(e @ self._Qb @ e + du @ self._Rb @ du)

    def compute_control(self, state: dict) -> dict:
        x, y, th = state["robot_x"], state["robot_y"], state["robot_theta"]
        lx, ly, lth = state["leader_x"], state["leader_y"], state["leader_theta"]
        vL, wL = state["leader_v"], state["leader_w"]
        d, L, side = state["offset_d"], state["offset_L"], state["side"]
        vmax, wmax = state["vmax"], state["wmax"]
        vmin = 0.0 if state["forward_only"] else -vmax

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

        # station reference twist (as Kanayama)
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


        # input box: the robot's exact limits
        lo = np.tile([vmin, -wmax], self.N)
        hi = np.tile([vmax, wmax], self.N)
        if not np.any(self._U):                     # first call: start from the reference twist
            self._U = np.clip(np.tile([v_r, w_r], self.N), lo, hi)
        n_shift = 1
        if t is not None:
            if self._t_plan is None:
                self._t_plan = t
            n_shift = int(math.floor((t - self._t_plan) / self.dt + 1e-9))
            self._t_plan += n_shift * self.dt
        t0 = time.perf_counter()
        U = self._solve(th, np.array([dx, dy, th + eth]), v_r, w_r, lo, hi, n_shift)
        self.solve_ms = 1e3 * (time.perf_counter() - t0)
        self._U = U

        v_track, w_track = float(U[0]), float(U[1])
        v_track = self.clamp(v_track, vmin, vmax)
        w_track = self.clamp(w_track, -wmax, wmax)
        return {"v_track": v_track, "w_track": w_track, "xd": xd, "yd": yd, "thd": thd,
                "dx": dx, "dy": dy, "ex": ex, "ey": ey, "eth": eth, "e_dist": e_dist,
                "formation_err": formation_err, "v_r": v_r, "w_r": w_r,
                "ddelta": self._ddelta, "solve_ms": self.solve_ms, "box_active": self.active,
                "ls_alpha": self.ls_alpha}
