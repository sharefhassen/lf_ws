"""
benchmark.py -- reference curves and feasibility sizing for the formation benchmark.

Steady-turn analysis: the leader drives a circle of radius R = 1/kappa_max (the
tightest point of the path) in both directions.  Every follower is placed exactly
at its station (computed from its PARENT's pose, so star and chain are both
exact) and, in steady state, moves on a circle about the same centre.  For each
follower:
  amp   = |v_station| / v_L            -> needs v_L * amp <= speed_margin * vmax
  delta = heading of the station path minus theta_d (= parent heading)
          |delta| > 90 deg means the station runs BACKWARDS (forward-only fails);
          we require |delta| <= delta_max.
design() grows the path until every follower satisfies delta_max, then picks v_L.

Run standalone for the feasibility table:
    python3 -m lf_leader_ctrl.common.benchmark
"""
import math

try:
    from lf_leader_ctrl.common.formation import formation_table, nominal_poses
except ImportError:                      # standalone use next to formation.py
    from formation import formation_table, nominal_poses


# ---------- curve families: f(s) -> (x, y, dx/ds, dy/ds, d2x/ds2, d2y/ds2), s in [0, 2pi) ----------
def circle(R):
    return lambda s: (R * math.cos(s), R * math.sin(s),
                      -R * math.sin(s), R * math.cos(s),
                      -R * math.cos(s), -R * math.sin(s))


def gerono(a):        # Set B lemniscate: x = a sin s, y = a sin s cos s   (kappa_max * a = 4.79)
    return lambda s: (a * math.sin(s), a * math.sin(s) * math.cos(s),
                      a * math.cos(s), a * math.cos(2 * s),
                      -a * math.sin(s), -2 * a * math.sin(2 * s))


def bernoulli(a):     # x = a cos s/(1+sin^2 s), y = a sin s cos s/(1+sin^2 s)   (kappa_max * a = 3.0)
    def f(s):
        S, C = math.sin(s), math.cos(s)
        q = 1.0 + S * S
        x, y = a * C / q, a * S * C / q
        # analytic derivatives
        dq = 2.0 * S * C
        ddq = 2.0 * (C * C - S * S)
        nx, dnx, ddnx = a * C, -a * S, -a * C
        ny, dny, ddny = a * S * C, a * (C * C - S * S), -4.0 * a * S * C
        dx = (dnx * q - nx * dq) / q ** 2
        dy = (dny * q - ny * dq) / q ** 2
        ddx = (ddnx * q - nx * ddq) / q ** 2 - 2.0 * dq * (dnx * q - nx * dq) / q ** 3
        ddy = (ddny * q - ny * ddq) / q ** 2 - 2.0 * dq * (dny * q - ny * dq) / q ** 3
        return x, y, dx, dy, ddx, ddy
    return f


CURVES = {"circle": circle, "gerono": gerono, "lemniscate": gerono, "bernoulli": bernoulli}


def kappa_max(curve, n=20000):
    k = 0.0
    for i in range(n):
        _, _, dx, dy, ddx, ddy = curve(2 * math.pi * i / n)
        g = math.hypot(dx, dy)
        if g > 1e-9:
            k = max(k, abs(dx * ddy - dy * ddx) / g ** 3)
    return k


def path_length(curve, n=4000):
    L = 0.0
    for i in range(n):
        _, _, dx, dy, _, _ = curve(2 * math.pi * i / n)
        L += math.hypot(dx, dy) * 2 * math.pi / n
    return L


# ---------- steady-turn feasibility ----------
def steady_turn(table, R, sigma):
    """sigma=+1: left turn (centre on the left), -1: right turn. Returns {id: (amp, delta)}."""
    cx, cy = 0.0, sigma * R
    poses, out = {0: (0.0, 0.0, 0.0)}, {}
    for r in table:                                   # parents precede children
        px, py, pth = poses[r["parent"]]
        x = px - r["d"] * math.cos(pth) - r["side"] * r["L"] * math.sin(pth)
        y = py - r["d"] * math.sin(pth) + r["side"] * r["L"] * math.cos(pth)
        rx, ry = x - cx, y - cy                       # velocity = sigma*w z x (p - c)
        th = math.atan2(sigma * rx, -sigma * ry)
        poses[r["id"]] = (x, y, th)
        delta = (th - pth + math.pi) % (2 * math.pi) - math.pi
        out[r["id"]] = (math.hypot(rx, ry) / R, delta)
    return out


def check(table, R, delta_max):
    worst_amp, worst_delta = 1.0, 0.0
    for sigma in (+1, -1):
        for amp, delta in steady_turn(table, R, sigma).values():
            worst_amp, worst_delta = max(worst_amp, amp), max(worst_delta, abs(delta))
    return worst_amp, worst_delta, worst_delta <= delta_max


def evaluate(shape, n_followers, spacing, topology, curve, size, v_lead,
             vmax=0.22, delta_max_deg=30.0, speed_margin=0.9):
    """Check a FIXED benchmark (size, v_lead). Returns dict with ok flag and margins."""
    table = formation_table(shape, n_followers, spacing, spacing, topology)
    R = size / kappa_max(CURVES[curve](1.0))
    amp, delta, geom_ok = check(table, R, math.radians(delta_max_deg))
    v_peak = v_lead * amp
    return {"ok": geom_ok and v_peak <= speed_margin * vmax,
            "R_min": round(R, 2), "worst_amp": round(amp, 3),
            "worst_follower_speed": round(v_peak, 3),
            "worst_delta_deg": round(math.degrees(delta), 1)}


def design(shape, n_followers, spacing, topology="star", curve="circle",
           vmax=0.22, v_lead_cap=0.15, delta_max_deg=30.0, speed_margin=0.9,
           min_size=3.0):
    """Smallest feasible path size for this formation, and the fastest safe leader speed."""
    table = formation_table(shape, n_followers, spacing, spacing, topology)
    unit_k = kappa_max(CURVES[curve](1.0))            # kappa_max * size is scale-invariant
    dmax = math.radians(delta_max_deg)
    size = min_size
    while not check(table, size / unit_k, dmax)[2]:   # grow the path until feasible
        size *= 1.02
    size = math.ceil(size * 100.0) / 100.0            # round UP: never below the feasible size
    amp, delta, _ = check(table, size / unit_k, dmax)
    v_lead = math.floor(min(v_lead_cap, speed_margin * vmax / amp) * 1000.0) / 1000.0  # round DOWN
    return {"shape": shape, "N": n_followers, "topology": topology, "curve": curve,
            "spacing": spacing, "size": size, "R_min": round(size / unit_k, 2),
            "v_lead": v_lead, "worst_delta_deg": round(math.degrees(delta), 1),
            "lap_time_s": round(path_length(CURVES[curve](size)) / v_lead),
            "table": table}


# ---------- spawn poses ----------
def start_poses(curve, size, table, s0=0.0, cx=0.0, cy=0.0):
    """Leader on the path at phase s0, aligned with its tangent; followers at their stations."""
    x, y, dx, dy, _, _ = CURVES[curve](size)(s0)
    return nominal_poses(table, (cx + x, cy + y, math.atan2(dy, dx)))


# ---------- obstacles (placed on the path, scale with it) ----------
OBSTACLE_PRESETS = {                       # (phase s, lateral offset n [m], +n = left of path)
    "none":  [],
    # Leader must avoid: one obstacle on each quarter of the path
    "path":  [(0.25 * math.pi, 0.0), (0.75 * math.pi, 0.0),
              (1.25 * math.pi, 0.0), (1.75 * math.pi, 0.0)],
    # Like Set B: obstacles NEAR the path, alternating sides, 0.4 m off the centreline,
    # so the leader deflects instead of meeting each one head-on
    "offset": [(0.25 * math.pi, 0.4), (0.75 * math.pi, -0.4),
               (1.25 * math.pi, 0.4), (1.75 * math.pi, -0.4)],
    # Follower-only conflicts (2026-12-24): one obstacle in each follower lane, |n| = 0.8, 1.6,
    # 2.4 m (levels 1-3, both sides), spread around the lap; the leader path stays clear
    "lanes": [(math.pi / 6, 0.8), (math.pi / 2, -0.8), (5 * math.pi / 6, 1.6),
              (7 * math.pi / 6, -1.6), (1.5 * math.pi, 2.4), (11 * math.pi / 6, -2.4)],
}

# Curve-specific layouts where the generic phases do not work. On the lemniscate of Bernoulli
# s = pi/2 and 3pi/2 are the crossing, where a lane obstacle would sit on the other branch of the
# leader path; the lane obstacles go on the lobes instead, and away from s = 0 (the start: the
# first version had (0.0, -0.8) there, exactly on the spawn point of row follower 2, which then
# never rejoined -- fixed 2026-12-28). Checked for a = 13 m: each obstacle is exactly |n| from
# the leader path, >= 4.4 m from any other obstacle, >= 3.6 m from every spawn pose (all shapes,
# N = 1-7).
CURVE_PRESETS = {
    ("bernoulli", "lanes"): [(-0.80, 0.8), (0.45, -0.8), (0.95, 1.6),
                             (math.pi - 0.80, -1.6), (math.pi + 0.45, 2.4), (math.pi + 0.95, -2.4)],
}


def obstacle_placements(preset, curve):
    """(phase, lateral offset) list for an obstacle preset on a given curve."""
    return CURVE_PRESETS.get((curve, preset), OBSTACLE_PRESETS[preset])


def obstacles_on_path(curve, size, placements, radius=0.15, cx=0.0, cy=0.0):
    f = CURVES[curve](size)
    obs = []
    for s, n in placements:
        x, y, dx, dy, _, _ = f(s)
        g = math.hypot(dx, dy)
        obs.append((cx + x - n * dy / g, cy + y + n * dx / g, radius))
    return obs


def write_world(path, obstacles, name="lf_benchmark"):
    """SDF world with static cylinders; parsed back by world_obstacles_publisher."""
    models = "\n".join(f"""    <model name="obs_{i + 1}">
      <static>true</static>
      <pose>{x:.3f} {y:.3f} 0 0 0 0</pose>
      <link name="link">
        <collision name="collision"><geometry><cylinder><radius>{r}</radius><length>0.6</length></cylinder></geometry></collision>
        <visual name="visual"><geometry><cylinder><radius>{r}</radius><length>0.6</length></cylinder></geometry></visual>
      </link>
    </model>""" for i, (x, y, r) in enumerate(obstacles))
    with open(path, "w") as f:
        f.write(f"""<?xml version="1.0" ?>
<sdf version="1.6">
  <world name="{name}">
    <include><uri>model://ground_plane</uri></include>
    <include><uri>model://sun</uri></include>
{models}
  </world>
</sdf>
""")


if __name__ == "__main__":
    print("Fixed benchmark check: circle R=4.5 m, v_L=0.10 m/s, spacing 0.8 m")
    for shape, topo in (("v", "chain"), ("row", "star"), ("column", "chain")):
        for n in range(1, 8):
            e = evaluate(shape, n, 0.8, topo, "circle", 4.5, 0.10)
            print(f"  {shape:6s} {topo:5s} N={n}: ok={e['ok']}  peak follower speed="
                  f"{e['worst_follower_speed']:.3f} m/s  heading mismatch={e['worst_delta_deg']} deg")
