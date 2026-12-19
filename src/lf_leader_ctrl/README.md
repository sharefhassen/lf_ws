# lf_leader_ctrl — Leader–Follower Formation Control (ROS 2)

Leader–follower formation control for nonholonomic (unicycle) mobile robots in
Gazebo. One leader tracks a reference path while followers hold offset stations
in the leader's body frame. Two follower controllers are compared: a baseline
nonlinear kinematic law (**NKF**) and a **predefined-time sliding-mode controller (PTSMC)**.
LiDAR-based **artificial potential fields (APF)** handle collision avoidance.

> Status (Dec 2026): **Step 0 — N-agent generalisation — implemented** (see §8). Next: regression
> gate in Gazebo, then the Phase 1 wrap-up runs on the new benchmark. Earlier Set B status: see
> [Phase 1 status](#phase-1-status--experiment-set-b) and [Known issues](#known-issues--tech-debt).

---

## 1. Stack

| Item | Value |
|---|---|
| ROS | ROS 2 Humble (Python 3.10, `ament_python`) |
| Simulator | Gazebo Classic 11 (`spawn_entity.py`), `use_sim_time: true` |
| Robots | TurtleBot3 Burger ×3, namespaced `leader`, `robot_1`, `robot_2` |
| Control rate | 50 Hz requested (`dt = 0.02`); **~20 Hz achieved** because Gazebo `/clock` publishes at 10 Hz. `step()` itself costs ~1–2 ms |
| World | `worlds/formation_world.world`: 4 cylinders, r = 0.15 m, at (1.6, 1.2), (−2.2, 1.5), (−1.6, −1.2), (2.2, −1.5) |

## 2. Package layout

```
lf_leader_ctrl/
├── controllers/                 # Pure-Python control laws, no ROS dependency
│   ├── base_controller.py       #   BaseController.compute_control(state: dict) -> dict
│   ├── nkf_controller.py        #   Baseline nonlinear kinematic follower law
│   └── ptsmc_controller.py      #   Predefined-time SMC (u_nom + u_ff + u_PT)
├── leaders/
│   ├── lemniscate_leader.py     # FROZEN reference leader (used by Set B V-shape)
│   ├── circle_leader.py         # Same node, circle reference
│   ├── lemniscate_leader_row.py / _column.py   # Copies for row/column launches
│   └── lemniscate_leader_apf.py # Dev copy (leader_only.launch.py only)
├── followers/
│   ├── vshape_follower.py       # ROS shell around NKF/PTSMC (controller_type param)
│   ├── row_follower.py          # LEGACY inline NKF law (not yet on controllers/)
│   └── column_follower.py       # LEGACY inline NKF law (not yet on controllers/)
├── evaluation/
│   ├── performance_logger.py    # N followers (n_followers); N=2 header identical to Set B
│   ├── performance_plotter.py   # Any N; --world for obstacles, --save for PNGs; safety summary
│   └── settling_time_analyzer.py# Settling time (0.20 m held 5 s), max/mean/RMS error
├── visualization/world_obstacles_publisher.py   # RViz markers from the world file
├── common/
│   ├── formation.py             # N-agent formation tables (V/row/column, star/chain), spawn poses
│   └── benchmark.py             # Curves (circle/gerono/bernoulli), feasibility sizing, obstacle/world generator
├── leaders/formation_leader.py  # Curve-agnostic leader (subclass of the frozen lemniscate_leader)
├── apf/  trajectory/            # Empty placeholders
├── leader_apf_tracker.py        # Legacy prototype, not an entry point
├── lf_timeparam_leader_followers.py  # Legacy prototype, not an entry point
└── extract_and_plot.py          # Legacy bag→plot script, not an entry point
```

Entry points (`setup.py`): `lemniscate_leader`, `circle_leader`, `lemniscate_leader_apf`,
`lemniscate_leader_column`, `lemniscate_leader_row`, `vshape_follower`, `column_follower`,
`row_follower`, `world_obstacles_publisher`, `performance_logger`, `performance_plotter`.

## 3. Models and control laws

### 3.1 Robot model
Unicycle: ẋ = v cos θ, ẏ = v sin θ, θ̇ = ω, with |v| ≤ v_max, |ω| ≤ ω_max and
`forward_only` (v ≥ 0) enforced as a hard rule on followers.

### 3.2 Leader (`lemniscate_leader.py`, `circle_leader.py`)
- Reference: lemniscate of Gerono x = c_x + a sin s, y = c_y + a sin s cos s (a = 3.6 in Set B),
  or circle of radius R.
- `ref_mode = "phase"` (default): the phase advances at ṡ = v_path / ‖dp/ds‖ with
  v_path = `v_path_nom`. Feedforward ω_d = κ(s)·v. `_reproject_phase_to_nearest()`
  snaps the phase back onto the path after avoidance. The phase logic is reusable
  for leader hand-over in Phase 3.
- Tracking law (Kanayama-type):
  v = v_d cos e_θ + k_x e_x, ω = ω_d + k_y e_y + k_θ e_θ. Defaults: k_x = 1.4, k_y = 6.5, k_θ = 6.0.
- Has its own APF, convergence boost, and slew limiting (same structure as the followers).

### 3.3 Follower station (shared by NKF and PTSMC)
Leader pose (x_L, y_L, θ_L), offsets d (behind) and L (lateral), side ∈ {+1 left, −1 right}:

```
x_d = x_L − d cos θ_L − side·L sin θ_L
y_d = y_L − d sin θ_L + side·L cos θ_L
θ_d = θ_L
```
Errors are taken in the follower body frame: e_x, e_y (rotation by θ), e_θ = wrap(θ_d − θ).
A deadband (`formation_deadband`) zeroes all errors when ‖(e_x, e_y)‖ is below it.

Row and column map onto the same parameterisation:
- **Row:** d = 0, L = spacing, side = ±1.
- **Column:** d = rank·spacing, L = 0. Every column follower is referenced to the leader, not to the robot ahead of it.

### 3.4 NKF (`controllers/nkf_controller.py`)
v = k_x e_x, ω = k_y e_y + k_θ e_θ, then clamped. Set B gains: k_x = 1.4, k_y = 4.5, k_θ = 3.5.

### 3.5 PTSMC (`controllers/ptsmc_controller.py`)
```
s1 = e_x,  s2 = e_θ
R(s) = (a|s|^p + b|s|^q)·sign(s),  p = 1 − 1/μ, q = 1 + 1/μ, a = b = π/(μT)
v_ff = (v_L − side·L·ω_L) cos e_θ + d·ω_L sin e_θ
v = k_x e_x + v_ff + R1(s1)
ω = k_y e_y + k_θ e_θ + ω_L + R2(s2)
```
Defaults: T1 = 12 s, T2 = 3 s, μ = 2. **Sign convention:** R has the same sign as s,
because it is added to the input. Reversing it destabilises the loop (see the derivation notes, §9.2).
k_y e_y uses a fixed gain on purpose. The earlier velocity-modulated coupling
k_y·v_L,eff·e_y flipped sign when side·L·ω_L > v_L, and that was the root cause of the
2× error degradation in the early Set B runs.
`ff_enable:=false` removes v_ff and ω_L for isolation tests.
Leader velocity (v_L, ω_L) comes from finite differences of the leader pose topic,
smoothed by an EMA (`leader_vel_ema_alpha` = 0.35).

### 3.6 Supervisory layer (in the follower and leader nodes)
1. **Convergence boost:** after an APF episode ends, the gains are multiplied
   (k_x×3.5, k_y×3.0, k_θ×2.5) until the error is below 0.12 m or 3.5 s has passed.
   The decision uses the previous cycle's e_dist.
2. **APF** (LiDAR, ±70° front sector, `apf_d0` = 0.9 m):
   F = k_att(e_x, e_y) + Σ_points [repulsive (1/r − 1/d0)/r² · k_rep + tangential k_tan × repulsive].
   The avoidance side is chosen on entry (`auto` mode). The force is EMA-filtered. Hysteresis exit uses `d_safe + 0.20` held for 0.8 s.
3. **Blending:** u = (1 − β)u_track + β·u_avoid, with β = (d_safe − d_min)/(d_safe − d_stop) ∈ [0, 1]
   (β = 0.3 while avoiding with d_min ≥ d_safe). v = 0 if d_min < d_stop. A minimum-escape twist is applied when the robot stalls.
4. **Saturation → slew limit** (`cmd_slew_v` = 0.65 m/s², `cmd_slew_w` = 2.8 rad/s²) **→ v ≥ 0**.

> The APF uses raw LiDAR returns, so **teammates are treated as obstacles** too.
> There is no separation between "obstacle" and "neighbour" yet.

## 4. Launch files

| Launch | Scenario | Follower node |
|---|---|---|
| `lemniscate_vshape.launch.py` | Lemniscate, V-shape (Set B nominal) | `vshape_follower` |
| `lemniscate_vshape_large_error.launch.py` | Same, followers spawned ~2.5 m off station with ±90° heading error | `vshape_follower` |
| `circle_vshape.launch.py` | Circle, V-shape | `vshape_follower` |
| `lemniscate_row.launch.py`, `circle_row.launch.py` | Row | `row_follower` (legacy) |
| `lemniscate_column.launch.py`, `circle_column.launch.py` | Column | `column_follower` (legacy) |
| `leader_only*.launch.py`, `circle_leader_only.launch.py` | Leader alone | — |
| `formation_world.launch.py`, `lf_gazebo_obstacles.launch.py`, `*_world.launch.py` | Gazebo worlds | — |
| `rviz_*.launch.py` | RViz configs (`rviz/*.rviz`) | — |

V-shape launch arguments: `controller_type:=nkf|ptsmc` (default `nkf`), `apf_enable:=true|false`
(default `true`), `ff_enable:=true|false`, `offset_d`, `offset_L`, and spawn poses `leader_*`, `robot{1,2}_*`.

```bash
cd ~/lf_ws && colcon build --packages-select lf_leader_ctrl && source install/setup.bash
ros2 launch lf_leader_ctrl lemniscate_vshape.launch.py controller_type:=ptsmc
ros2 run lf_leader_ctrl performance_logger           # separate terminal
ros2 bag record -a -o results/frozen/02_PTSMC/lemniscate_v/rosbag/bag
python3 src/lf_leader_ctrl/lf_leader_ctrl/evaluation/settling_time_analyzer.py results/experiment_<ts>.csv
```

## 5. Results layout and freeze protocol

```
results/
├── archive_pre_frozen/   # Exploratory runs from older builds, NOT comparable (see its README.txt)
└── frozen/<NN_CTRL>/<traj>_<formation>/{csv, plots, rosbag, screenshots, run_config.txt, report_settling.txt}
```
Each frozen cell must contain one run from the frozen build, its CSV, its bag, `run_config.txt`
(controller, gains, offsets, trajectory, build id), and the analyzer report.
Run-to-run noise floor (NKF repeatability runs): **4.2 %**.
Differences smaller than this are not significant.

## 6. Phase 1 status — Experiment Set B

| Cell | NKF | PTSMC |
|---|---|---|
| lemniscate_v | ✅ CSV + bag + config (`report_settling.txt` is **empty**) | ⚠️ bag only. CSV `results/experiment_20260809_234207.csv` is **63 s** long and was never moved into the cell |
| lemniscate_row / _column | ❌ | ❌ (blocked: legacy follower has no PTSMC) |
| circle_v / _row / _column | ❌ | ❌ |

Snapshot (lemniscate V, APF on; CSV world-frame formation error):

| Metric | NKF (301 s) | PTSMC (63 s, not comparable) |
|---|---|---|
| Formation error after 30 s, mean (R1 / R2) [m] | 0.57 / 0.56 | 0.68 / 0.62 |
| Min obstacle clearance (centre − 0.15 m), followers [m] | 0.45 / 0.44 | 1.05 / 0.55 |
| Min inter-robot distance [m] | 0.61 (R2–leader) | 1.07 |
| Follower stopped (v = 0), fraction of run R1 / R2 | 0.16 / 0.26 | 0.10 / 0.41 |

## 7. Known issues / tech debt

1. **Superseded by `formation_n.launch.py`**, which runs row and column through `vshape_follower`. Original note — **Row and column followers are not on `controllers/`.** They duplicate the NKF law inline,
   so PTSMC cannot run on 4 of the 6 scenarios. Their targets are exact special cases
   of the shared station formula (§3.3) and their APF parameters match `vshape_follower`.
   Fix: launch `vshape_follower` with mapped offsets and retire both files.
2. The **PTSMC lemniscate_v run is incomplete** (63 s against 301 s for NKF). Re-run it at full length.
3. `report_settling.txt` in the NKF cell is empty. Re-run the analyzer.
4. **Follower 2 under PTSMC pivots in place for ~18 % of the run** (v = 0, |ω| = ω_max).
   Cause: forward-only motion while the station falls behind the robot. The leader's ω reaches 2.3 rad/s
   during its APF manoeuvres, and side·L·ω_L then swings the station. Leader-avoidance transients
   reach the followers through the station geometry.
5. Leader obstacle markers are hard-coded at (−2.0, 1.5) and (2.0, −1.5), but the world file has
   (−2.2, 1.5) and (2.2, −1.5). This affects RViz only, because avoidance is LiDAR-based. `world_obstacles_publisher` is the source of truth.
6. ~~`performance_logger` is hard-wired to 3 robots.~~ Fixed: `n_followers` parameter (§8).
7. The PTSMC docstring mentions `adaptive_apf.py`, which does not exist. `apf/` and `trajectory/` are empty.
8. Leader code is copy-pasted 5× (`lemniscate_leader*`, `circle_leader`), differing only in the reference function.
9. The workspace zip includes `build/`, `install/`, `log/` and all bags (1.3 GB). Add a `.gitignore` and put the source under git.


## 8. N-agent framework (Step 0, Dec 2026)

### One launch file for every scenario
```bash
colcon build --packages-select lf_leader_ctrl && source install/setup.bash
# October benchmark defaults: circle R = 4.5 m, v_L = 0.10 m/s, spacing 0.8 m, obstacles on the path
ros2 launch lf_leader_ctrl formation_n.launch.py n_followers:=4 shape:=v controller_type:=ptsmc
ros2 launch lf_leader_ctrl formation_n.launch.py n_followers:=7 shape:=column gui:=false
ros2 launch lf_leader_ctrl formation_n.launch.py trajectory:=bernoulli traj_size:=7.0 n_followers:=2
# Regression gate: Set B scenario through the NEW code path (must match frozen NKF within 4.2 %)
ros2 launch lf_leader_ctrl formation_n.launch.py preset:=setb controller_type:=nkf
```
- `topology:=auto` picks V → chain, row → star, column → chain. Chain = each follower tracks
  the robot ahead on its wing/line (`leader_pose_topic` = `/lf_follower_<parent>/actual_pose`).
- Before anything starts, the launch checks kinematic feasibility (peak follower speed, heading
  mismatch) and **refuses an infeasible benchmark** unless `on_infeasible:=warn`.
  `traj_size:=auto v_lead:=auto` sizes the path for the requested N.
- The world is generated from the path (`obstacles:=path|lanes|none`, or `setb` for the old world)
  and written to `/tmp/lf_<curve>_<size>_<preset>.world`; RViz markers and the plotter read the same file.
- The logger starts automatically (`log_tag` names the CSV) and uses sim time.
- `teammate_aware:=true` (default): LiDAR returns that belong to teammates only count inside
  `apf_d0_mate` = 0.45 m, so followers no longer "avoid" the robot they are following.
  `n_robots = 0` (the follower's default, and `preset:=setb`) keeps the frozen behaviour.

### What did not change
`controllers/` (NKF, PTSMC), `lemniscate_leader.py` and all Set B launch files are untouched;
`formation_leader` subclasses the frozen leader and only swaps the reference curve.

### Pre-check results (ROS-free stand-in, `lf_ws/tools/sim_check`)
The stand-in runs the real launch logic and node classes; on `preset:=setb` it matches the frozen Gazebo
NKF run within ~5 %. On the new benchmark (300 s, no obstacles, RMS after the first 60 s):

| shape (topology) | NKF RMS | PTSMC RMS | note |
|---|---|---|---|
| row (star), N = 1–7 | 0.10 m | 0.05–0.09 m | PTSMC ~2× better |
| V (chain), N = 1–7 | 0.17–0.24 m | 0.20–0.31 m | neither settles < 0.20 m for N ≥ 3 |
| column (chain), N = 1–7 | 0.16 m | 0.19–0.21 m | PTSMC slightly worse |

Cause of the V/column result: θ_d = parent heading is inconsistent with the station's direction of
travel whenever d·ω_L ≠ 0 (10–26° on this benchmark), so e_θ cannot reach 0 while position error does.
PTSMC's reaching law on s₂ = e_θ fights this harder than NKF. Row has no mismatch, and there PTSMC wins.
A/B in the stand-in with θ_d = station-velocity heading: V and column PTSMC drop to 0.09–0.14 m and
settle, but NKF column N = 7 degrades (0.49 m) because the finite-difference ω estimate is amplified
along the chain. **Open decision** (changes both control laws): see the project roadmap.

## 9. Heading reference — option (b), adopted Dec 2026

Both controllers take `heading_ref` (`formation_n.launch.py heading_ref:=velocity|parent`).

- `parent` — frozen Set B law: θ_d = θ_parent. Exact only when d·ω_parent = 0 (straight paths, row).
- `velocity` — **default for Phase 1**: θ_d = θ_parent + δ, with δ the direction of the station velocity

  v_s = (v_ref − side·L·ω_ref, −d·ω_ref)   (parent body frame),   δ = atan2(v_s,y, v_s,x)

  so s₂ = e_θ → 0 is compatible with exact position tracking on curves. δ is blended to 0 for
  |v_s| < 0.03 m/s (direction undefined at standstill).
- **Nominal twist for δ:** (v_ref, ω_ref) is the leader's *path reference* (`/lf_leader/ref_twist`,
  published by `formation_leader`). Each follower republishes its own nominal twist
  (`/lf_follower_<i>/ref_twist` = (|v_s|, ω_ref)) for its children, so the geometry propagates
  analytically down a chain. It does not follow the leader's avoidance manoeuvres, and noise is not amplified along a chain.
- **PTSMC feedforward is unchanged in source** (frozen finite-difference estimate of the parent pose,
  `twist_source:=estimate`). With the velocity reference it is written as the projection of the
  station velocity onto the follower heading, v_ff = v_s,x cos(θ − θ_L) + v_s,y sin(θ − θ_L), which
  equals the frozen expression when θ_d = θ_L.
- `preset:=setb` forces `heading_ref:=parent twist_source:=estimate` (regression path unchanged).

Stand-in results on the Phase 1 benchmark (300 s, mean RMS over followers after 60 s):

| scenario | shape | frozen NKF / PTSMC | option (b) NKF / PTSMC |
|---|---|---|---|
| no obstacles | V, N = 7 | 0.24 / 0.31 m, not settled | 0.10 / 0.08 m, settled |
| no obstacles | column, N = 7 | 0.16 / 0.21 m | 0.11 / 0.07 m |
| no obstacles | row, N = 7 | 0.10 / 0.06 m | 0.10 / 0.06 m (row has δ = 0) |
| obstacles | V, N = 7 | 0.39 / 0.37 m (NKF min sep 0.33 m) | 0.24 / 0.23 m (min sep 0.67 m) |
| obstacles | column, N = 7 | 0.18 / 0.20 m | 0.14 / 0.15 m |
| obstacles | row, N = 7 | 1.22 / 1.04 m | 1.22 / 0.97 m |

The NKF RMS floor of ≈ 0.10 m is the 0.10 m formation deadband.
Row + obstacles stays poor for every law: when the leader turns to avoid, the stations at lateral
offsets up to 3.2 m swing with it (min separation ≈ 0.35 m). That is the APF baseline weakness BaS should address.

## 10. Formation deadband for Phase 1: 0.03 m (Set B: 0.10 m)

`formation_n.launch.py deadband:=<m>` (default 0.03; `preset:=setb` keeps 0.10).
With 0.10 m both laws sit at the band edge (Gazebo smoke test: steady-state 0.09–0.11 m for PTSMC),
and NKF stop-goes there (total variation of v ≈ 0.4 m/s² in the stand-in).
With 0.03 m (stand-in, no obstacles):
- PTSMC ≈ 0.02 m steady-state;
- NKF ≈ 0.07 m = v_L / k_x = 0.10 / 1.4. A pure feedback law needs a standing error to move at the
  leader's speed; PTSMC's feedforward removes it. This is an analytic, checkable result for the paper.
- Chattering disappears for both (TV(v) < 0.02 m/s² for NKF, < 0.01 m/s² for PTSMC).

## 11. Actuator delay and the final Phase 1 controller settings (2026-12-11)

**Measured actuator** (`tools/actuator_test`, Gazebo TurtleBot3, step responses):
turn rate: 0.10 s pure delay + 0.04 s time constant, no rate limit;
speed: 0.12 s delay, 1 m/s² limit. Odometry is noise-free.
The stand-in uses this as `plant="gazebo"` and still matches the Gazebo Set B run (0.717/0.776 m vs 0.705/0.735 m).

**What the delay broke** (Gazebo V N=4 PTSMC, deadband 0.03): a heading oscillation grew from 0.5° to 47°
and saturated ω at ±1.5 rad/s. In a chain the child's station rotates with the parent's actual heading
(1.13 m lever arm), so follower 4's error spiked to 1 m.
Causes and fixes:

| cause | fix | default in formation_n |
|---|---|---|
| hard deadband switches e_θ on/off at the band edge | no deadband | `deadband:=0.0` |
| reaching-law slope unbounded at s = 0 (p = 1/2) | linear boundary layer, \|s\| < φ | `smc_phi1:=0.02` m, `smc_phi2:=0.05` rad |
| large-error heading limit cycle (k_θ + \|s\|^{3/2} term saturate ω, delay → overshoot) | slower heading reaching law | `smc_T2:=10` s (Set B: 3 s) |
| parent-velocity estimate differenced over ARRIVAL time; leader publishes `actual_pose` twice per cycle | difference over header stamps, skip repeated poses | `twist_stamp:=header` |

`preset:=setb` keeps every frozen value (deadband 0.10, φ = 0, T₂ = 3, receipt stamps).

**Obstacle layout:** `obstacles:=offset` (default) puts obstacles near the path on alternating sides,
like Set B. `obstacles:=path` (exactly on the leader path, head-on) is kept as an APF stress test.

**Stand-in, measured plant, 300 s** (mean RMS after 60 s):

| scenario | NKF | PTSMC (T₂ = 10) |
|---|---|---|
| no obstacles, V/row/column, N = 1–7 | 0.06–0.08 m (= v_L/k_x) | 0.000–0.009 m |
| initial lag 0.8 m, all shapes, N = 1–7 | 0.06–0.08 m, all settle | 0.000–0.018 m, all settle |
| offset obstacles, V N = 4 / 7 | 0.12 / 0.10 m | 0.11 / 0.11 m |
| offset obstacles, column N = 7 | 0.10 m | 0.11 m |
| offset obstacles, row N = 4 | 0.11 m | 0.09 m |

At 1.5× the measured delay, all obstacle-free cases still settle, and the offset-obstacle cases degrade to 0.13–0.18 m
without saturation bursts.
Trade-off to state in the paper: the predefined heading-convergence bound becomes T₂ = 10 s, and
convergence is practical, to the boundary layer.
