#!/usr/bin/env python3
"""
fit_plant.py -- fit  meas(t) = lag(delay, tau, rate limit) applied to cmd(t)  to a step_test CSV.

Model (same as tools/sim_check/sim.py PLANTS): pure delay, then first-order lag tau,
then rate limit (wdot / vdot). Grid search on the angular channel (the one that matters
for the heading loop) and the linear channel separately. Prints the best fits and an
entry to paste into sim.py PLANTS.
"""
import sys

import numpy as np
import pandas as pd


def simulate(t, u, delay, tau, rate):
    y = np.zeros_like(u)
    tq = t - delay
    ud = np.interp(tq, t, u, left=u[0])
    for k in range(1, len(t)):
        dt = t[k] - t[k - 1]
        if dt <= 0:
            y[k] = y[k - 1]
            continue
        a = 1.0 if tau <= 0 else dt / (tau + dt)
        dy = a * (ud[k] - y[k - 1])
        y[k] = y[k - 1] + max(-rate * dt, min(rate * dt, dy))
    return y


def fit(t, u, y, rates):
    best = None
    for delay in np.arange(0.0, 0.41, 0.01):
        for tau in np.arange(0.0, 0.51, 0.01):
            for rate in rates:
                e = simulate(t, u, delay, tau, rate) - y
                rms = float(np.sqrt(np.mean(e ** 2)))
                if best is None or rms < best[0]:
                    best = (rms, delay, tau, rate)
    return best


def main():
    d = pd.read_csv(sys.argv[1]).drop_duplicates("t").sort_values("t")
    t = d.t.to_numpy()
    rw = fit(t, d.cmd_w.to_numpy(), d.meas_w.to_numpy(), [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 1e9])
    rv = fit(t, d.cmd_v.to_numpy(), d.meas_v.to_numpy(), [0.25, 0.5, 1.0, 2.0, 1e9])
    print(f"angular: delay={rw[1]:.2f} s  tau={rw[2]:.2f} s  wdot_max={rw[3]:g} rad/s^2  (rms residual {rw[0]:.4f} rad/s)")
    print(f"linear : delay={rv[1]:.2f} s  tau={rv[2]:.2f} s  vdot_max={rv[3]:g} m/s^2   (rms residual {rv[0]:.4f} m/s)")
    print("\nsim.py PLANTS entry:")
    print(f'    "gazebo": dict(tau={rw[2]:.2f}, delay={rw[1]:.2f}, wdot={min(rw[3], 99):g}, vdot={min(rv[3], 99):g}),')


if __name__ == "__main__":
    main()
