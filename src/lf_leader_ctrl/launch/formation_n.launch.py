#!/usr/bin/env python3
"""
formation_n.launch.py -- 1 leader + N followers, any shape / topology / path.

Benchmark run (defaults = the October benchmark: circle R=4.5 m, v_L=0.10 m/s,
spacing 0.8 m, obstacles on the path):

    ros2 launch lf_leader_ctrl formation_n.launch.py \
        n_followers:=4 shape:=v controller_type:=ptsmc

Figure-8 subset:
    ... trajectory:=bernoulli traj_size:=7.0 n_followers:=2

Regression gate against frozen Set B (same leader code path, Set B world,
spawns, offsets and gains -- result must match within the 4.2 % noise floor):
    ros2 launch lf_leader_ctrl formation_n.launch.py preset:=setb controller_type:=nkf

Arguments (all optional)
  n_followers      1..N                              (2)
  shape            v | row | column                  (v)
  topology         auto | star | chain               (auto: v->chain, row->star, column->chain)
  spacing          [m] d and L step                  (0.8)
  trajectory       circle | bernoulli | gerono       (circle)
  traj_size        R or a [m], or 'auto'             (4.5)   auto = smallest feasible for THIS N
  v_lead           [m/s], or 'auto'                  (0.10)
  s0               leader start phase [rad]          (0.0)
  obstacles        offset | path | lanes | none | setb   (offset)
                   offset = near the path, alternating sides (Set B style);
                   path = exactly on the leader path (head-on APF stress test)
                   lanes = one obstacle in each follower lane (0.8 / 1.6 / 2.4 m, both sides),
                   leader path clear
  controller_type  nkf | ptsmc (= smc) | kanayama | mpc    (nkf)
  heading_ref      velocity | parent                 (velocity)  theta_d along the station velocity,
                   or the frozen Set B law theta_d = parent heading
  twist_source     estimate | cmd                    (estimate)  PTSMC feedforward from the frozen
                   finite-difference estimate of the parent pose, or from the parent's cmd_vel.
                   (The velocity heading itself always uses the nominal path twist,
                   /lf_leader/ref_twist propagated down the formation tree.)
  apf_enable, ff_enable, teammate_aware              (true)
  safety           apf (frozen) | cbf (CBF-QP filter) | bas (barrier-state predictive filter)  (apf)
  leader_teammate_aware  leader's APF ignores followers beyond apf_d0_mate (true;
                   phase1b ran without it: the leader avoided its own followers)
  smc_T1, smc_T2, smc_mu                             (12.0, 10.0, 2.0)
                   T2 = 3 s (Set B) is unstable with the measured 0.10 s actuator delay:
                   large-error heading limit cycles during avoidance (step 2026-12-11)
  smc_phi1, smc_phi2  PTSMC boundary layers [m], [rad]; 0 = frozen law   (0.02, 0.15)
  smc_surface      PTSMC heading surface: heading (s2 = e_th, frozen) | lateral
                   (s2 = e_th + atan(smc_ks * v_r * e_y))                 (heading)
  smc_ks           lateral-surface gain [s/m^2]                           (1.0)
  kx, ky, kth      follower nominal gains, shared by NKF and PTSMC        (1.4, 3.0, 1.5)
  leader_ky, leader_kth   leader heading gains                            (3.0, 2.0)
                   Set B used follower (1.4, 4.5, 3.5), leader (6.5, 6.0), phi2 0.05. Those
                   heading loops only tolerate ~0.25-0.3 s total loop delay (measured 0.10 s);
                   Gazebo load spikes tipped them into a self-sustaining saturated turn limit
                   cycle in ~1/4-3/4 of repeats of some cells (2026-12-12). The values here
                   are stable to >= 0.6 s total delay in the stand-in.
  deadband         [m] follower formation deadband (errors zeroed inside it)   (0.0)
                   Set B used 0.10. A hard deadband switches e_theta on/off at the band edge;
                   with the measured actuator delay (0.10 s) that kicks PTSMC's heading loop
                   (unbounded reaching-law slope at s = 0) into bursts. The boundary layer
                   bounds that slope instead (step 2026-12-11).
  twist_stamp      header | receipt                  (header)  time base of the parent-velocity
                   finite difference (receipt = frozen arrival time)
  vmax, wmax       follower and leader limits        (0.2, 1.5)
  spawn_jitter     [m] uniform +- on follower spawns (0.1)
  spawn_lag        [m] spawn followers BEHIND their stations along the leader's start heading
                   so that EVERY follower starts with this error w.r.t. its own reference
                   robot: star -> each follower lags by spawn_lag; chain -> a follower at
                   depth k lags by k*spawn_lag (gaps only grow, so no spawn overlaps)  (0.0)
  seed             jitter seed                       (0)
  on_infeasible    error | warn                      (error)
  gui              true | false (headless gzserver)  (true)
  log, log_tag     start performance_logger          (true, auto tag)
  duration         [s] sim time to log, then shut the whole launch down; 0 = until Ctrl+C  (0)
  results_dir      where the CSV goes                (~/lf_ws/results)
  preset           none | setb                       (none)
  spawn_only       true: world + robots only, no controllers/logger (actuator tests)  (false)
  faults           Phase 2 fault list, kind@time:rank[:lam] comma-separated, kind = stop | silent |
                   act (time in s after the controllers start, rank 0 = leader); non-empty starts
                   formation_supervisor instead of the fixed controllers  ("")
  policy           none | succession | hungarian (role reassignment)      (hungarian)
  hb_timeout       [s] heartbeat timeout for fault detection              (0.5)
  safety_margin    [m] CBF/BaS safety distance (cbf_d_safe, cbf_d_safe_mate, bas_d_safe);
                   "" = layer defaults (0.19). APF's stop distance is 0.28  ("")
  detour           true: CBF/BaS get APF-like detour guidance (side choice from 0.6 m) before
                   the filter (safety/detour.py)  (false)
  leader_hold      scale nominal forward speed during the hold and leader_hold_after seconds
                   afterward. APF scales tracking before blending in local avoidance. "" = off
  leader_hold_mode avoid (leader's avoidance flag) | approach (within 0.7 m, bearing < 90 deg,
                   nearest forward obstacle for APF/BaS, nearest overall for CBF) |
                   beside (bearing 60-120 deg) |
                   detour (from facing the obstacle until it is behind AND the leader is back within
                   0.15 m of its reference: the wait adapts to each safety layer)  (avoid)
  bas_infeasible   BaS when no plan stays outside the margin: turn (turn in place, default) |
                   legacy (keep the best plan, stop only inside the margin)  ("" = turn)
  leader_hold_source leader | chain (also wait while the parent follower passes an obstacle;
                   approach/beside modes)  (leader)
  leader_hold_after [s] keep holding this long after the condition ends  (2.0)
  apf_d_stop       [m] APF hard-stop distance, leader and followers; "" = 0.28  ("")
  apf_d_safe       [m] APF distance where avoidance starts, leader and followers;
                   "" = defaults (leader 0.50, followers 0.60)  ("")
  handover         leader failure: staged (lanes kept, new leader takes the reference first,
                   then the vacated station is filled) | direct (all roles at once)  (staged)
"""
import json
import math
import os
import random
import re
import tempfile

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, GroupAction, IncludeLaunchDescription,
                            LogInfo, OpaqueFunction, RegisterEventHandler, TimerAction)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, PushRosNamespace

from lf_leader_ctrl.common.formation import (formation_table, nominal_poses,
                                             check_geometry, parent_pose_topic)
from lf_leader_ctrl.common.benchmark import (design, evaluate, start_poses, OBSTACLE_PRESETS, obstacle_placements,
                                             obstacles_on_path, write_world)

ARGS = {
    "n_followers": "2", "shape": "v", "topology": "auto", "spacing": "0.8",
    "trajectory": "circle", "traj_size": "4.5", "v_lead": "0.10", "s0": "0.0",
    "obstacles": "offset",
    "controller_type": "nkf", "apf_enable": "true", "ff_enable": "true", "safety": "apf",
    "heading_ref": "velocity", "twist_source": "estimate",
    "teammate_aware": "true", "leader_teammate_aware": "true",
    "smc_T1": "12.0", "smc_T2": "10.0", "smc_mu": "2.0", "smc_phi1": "0.02", "smc_phi2": "0.15", "deadband": "0.0",
    "smc_surface": "heading", "smc_ks": "1.0", "ff_gate": "avoid",
    "kx": "1.4", "ky": "3.0", "kth": "1.5", "leader_ky": "3.0", "leader_kth": "2.0",
    "twist_stamp": "header",
    "vmax": "0.2", "wmax": "1.5",
    "spawn_jitter": "0.1", "spawn_lag": "0.0", "seed": "0",
    "faults": "", "policy": "hungarian", "hb_timeout": "0.5", "handover": "staged", "safety_margin": "", "apf_d_stop": "", "apf_d_safe": "", "detour": "false", "leader_hold": "", "leader_hold_mode": "avoid", "leader_hold_after": "2.0", "leader_hold_source": "leader", "bas_infeasible": "",
    "on_infeasible": "error", "gui": "true",
    "log": "true", "log_tag": "", "duration": "0", "results_dir": "~/lf_ws/results",
    "preset": "none", "spawn_only": "false",
}

AUTO_TOPOLOGY = {"v": "chain", "row": "star", "column": "chain"}

# Set B follower gains (frozen) -- shared by NKF and PTSMC
FOLLOWER_GAINS = {"cmd_slew_v": 0.65, "cmd_slew_w": 2.20,
                  "formation_deadband": 0.10}

# Frozen Set B scenario, for the regression gate
SETB = {"n_followers": "2", "shape": "v", "topology": "star", "spacing": "1.0",
        "trajectory": "gerono", "traj_size": "3.6", "v_lead": "0.14", "s0": "0.0",
        "obstacles": "setb", "teammate_aware": "false", "leader_teammate_aware": "false", "spawn_jitter": "0.0", "ff_gate": "off",
        "heading_ref": "parent", "twist_source": "estimate", "deadband": "0.10",
        "smc_phi1": "0.0", "smc_phi2": "0.0", "twist_stamp": "receipt", "smc_T2": "3.0",
        "kx": "1.4", "ky": "4.5", "kth": "3.5", "leader_ky": "6.5", "leader_kth": "6.0",
        "on_infeasible": "warn"}
SETB_SPAWNS = {0: (0.0, 0.0, 0.0), 1: (-1.0, 1.1, 0.0), 2: (-1.0, -1.1, 0.0)}


def _truthy(v):
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def _robot_desc(urdf_path, ns):
    xml = xacro.process_file(urdf_path).toxml()
    xml = re.sub(r'(<(?:link|joint)\s+name=")', rf'\g<1>{ns}/', xml)
    xml = re.sub(r'(<(?:parent|child)\s+link=")', rf'\g<1>{ns}/', xml)
    xml = re.sub(r'(<mimic\s+joint=")', rf'\g<1>{ns}/', xml)
    return xml


def _namespaced_sdf(sdf_path, ns):
    with open(sdf_path) as f:
        sdf = f.read()
    sdf = re.sub(r'<!--\s*<namespace>/tb3</namespace>\s*-->', f'<namespace>/{ns}</namespace>', sdf)
    sdf = sdf.replace('<robot_base_frame>base_footprint</robot_base_frame>',
                      f'<robot_base_frame>{ns}/base_footprint</robot_base_frame>')
    tmp = tempfile.NamedTemporaryFile(mode='w', suffix=f'_{ns}.sdf', delete=False)
    tmp.write(sdf)
    tmp.close()
    return tmp.name


def _robot_stack(ns, pose, desc, sdf):
    x, y, yaw = pose
    return GroupAction(actions=[
        PushRosNamespace(ns),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             name='robot_state_publisher',
             parameters=[{'use_sim_time': True, 'robot_description': desc}], output='screen'),
        Node(package='gazebo_ros', executable='spawn_entity.py', name=f'spawn_{ns}',
             arguments=['-entity', ns, '-file', sdf,
                        '-x', f'{x:.4f}', '-y', f'{y:.4f}', '-z', '0.05', '-Y', f'{yaw:.4f}',
                        '-robot_namespace', f'/{ns}'],
             output='screen'),
    ])


def _setup(context):
    a = {k: LaunchConfiguration(k).perform(context) for k in ARGS}
    preset = a["preset"].strip().lower()
    if preset == "setb":
        a.update(SETB)
    elif preset != "none":
        raise RuntimeError(f"Unknown preset '{preset}' (none | setb)")

    n = int(a["n_followers"])
    shape = a["shape"].lower()
    topology = AUTO_TOPOLOGY[shape] if a["topology"].lower() == "auto" else a["topology"].lower()
    spacing = float(a["spacing"])
    curve = a["trajectory"].lower()
    vmax, wmax = float(a["vmax"]), float(a["wmax"])
    msgs = []

    # ---- path size and leader speed (fixed benchmark values, or sized for this N) ----
    auto = design(shape, n, spacing, topology, curve, vmax=vmax)
    size = auto["size"] if a["traj_size"] == "auto" else float(a["traj_size"])
    v_lead = auto["v_lead"] if a["v_lead"] == "auto" else float(a["v_lead"])

    feas = evaluate(shape, n, spacing, topology, curve, size, v_lead, vmax=vmax)
    msgs.append(f"[formation_n] controller={a['controller_type']} heading_ref={a['heading_ref']} "
                f"twist_source={a['twist_source']} twist_stamp={a['twist_stamp']} "
                f"deadband={a['deadband']} phi=({a['smc_phi1']}, {a['smc_phi2']}) surface={a['smc_surface']}/{a['smc_ks']} leader_mates={a['leader_teammate_aware']} safety={a['safety']} "
                f"T1={a['smc_T1']} T2={a['smc_T2']} gains=({a['kx']}, {a['ky']}, {a['kth']}) "
                f"leader=({a['leader_ky']}, {a['leader_kth']})")
    msgs.append(f"[formation_n] {shape}/{topology} N={n} spacing={spacing} | {curve} size={size} "
                f"v_lead={v_lead} | peak follower speed {feas['worst_follower_speed']} m/s, "
                f"heading mismatch {feas['worst_delta_deg']} deg -> feasible={feas['ok']}")
    if not feas["ok"]:
        hint = (f"smallest feasible {curve} size for this formation: {auto['size']} "
                f"(v_lead {auto['v_lead']}); use traj_size:=auto v_lead:=auto")
        if a["on_infeasible"] == "error":
            raise RuntimeError("Benchmark is kinematically infeasible. " + hint +
                               ", or on_infeasible:=warn to run it as a stress test.")
        msgs.append("[formation_n] WARNING: infeasible benchmark (stress test). " + hint)

    # ---- formation and spawn poses ----
    table = formation_table(shape, n, spacing, spacing, topology)
    if preset == "setb":
        poses = dict(SETB_SPAWNS)
    else:
        poses = start_poses(curve, size, table, s0=float(a["s0"]))
    ok, dmin, pair = check_geometry(nominal_poses(table, poses[0]))
    if not ok:
        raise RuntimeError(f"Formation stations too close: {dmin:.2f} m between robots {pair}")

    rng = random.Random(int(a["seed"]))
    jit = float(a["spawn_jitter"])
    lag = float(a["spawn_lag"])
    th0 = poses[0][2]
    depth = {0: 0}
    for row in table:                     # parents precede children
        depth[row["id"]] = depth[row["parent"]] + 1
    for i in range(1, n + 1):
        x, y, th = poses[i]
        li = lag * depth[i]               # star: depth 1 for all; chain: grows along the line
        poses[i] = (x - li * math.cos(th0) + rng.uniform(-jit, jit),
                    y - li * math.sin(th0) + rng.uniform(-jit, jit), th)
    if lag > 0:
        msgs.append(f"[formation_n] followers spawned behind their stations: initial error "
                    f"{lag:.2f} m w.r.t. each follower's reference robot")

    # ---- world ----
    pkg = get_package_share_directory('lf_leader_ctrl')
    if a["obstacles"] == "setb":
        world = os.path.join(pkg, 'worlds', 'formation_world.world')
    else:
        if a["obstacles"] not in OBSTACLE_PRESETS:
            raise RuntimeError(f"Unknown obstacles preset '{a['obstacles']}' "
                               f"({' | '.join(list(OBSTACLE_PRESETS) + ['setb'])})")
        obs = obstacles_on_path(curve, size, obstacle_placements(a["obstacles"], curve))
        world = os.path.join(tempfile.gettempdir(),
                             f"lf_{curve}_{size}_{a['obstacles']}.world")
        write_world(world, obs)
        msgs.append(f"[formation_n] world: {world} ({len(obs)} obstacles)")

    actions = [LogInfo(msg=m) for m in msgs]
    actions.append(IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(pkg, 'launch', 'formation_world.launch.py')),
        launch_arguments={'world': world, 'gui': a["gui"]}.items()))

    # ---- robots ----
    tb3_desc = get_package_share_directory('turtlebot3_description')
    tb3_gz = get_package_share_directory('turtlebot3_gazebo')
    urdf = os.path.join(tb3_desc, 'urdf', 'turtlebot3_burger.urdf')
    sdf = os.path.join(tb3_gz, 'models', 'turtlebot3_burger', 'model.sdf')
    names = {0: 'leader', **{i: f'robot_{i}' for i in range(1, n + 1)}}
    for i, ns in names.items():
        actions.append(_robot_stack(ns, poses[i], _robot_desc(urdf, ns), _namespaced_sdf(sdf, ns)))

    if _truthy(a["spawn_only"]):
        actions.append(LogInfo(msg="[formation_n] spawn_only: no controllers started"))
        return actions

    # ---- controllers ----
    leader_params = {'use_sim_time': True,
                     'odom_topic': '/leader/odom', 'cmd_topic': '/leader/cmd_vel',
                     'scan_topic': '/leader/scan',
                     'ref_mode': 'phase', 'freeze_phase_in_avoidance': False,
                     'curve': curve, 'size': float(size), 's0': float(a["s0"]),
                     'v_path_nom': float(v_lead),
                     'vmax': vmax, 'wmax': wmax,
                     'ky': float(a["leader_ky"]), 'kth': float(a["leader_kth"]),
                     'n_robots': (n + 1) if (_truthy(a["teammate_aware"])
                                             and _truthy(a["leader_teammate_aware"])) else 0,
                     'safety_layer': a["safety"],
                     'apf_enable': _truthy(a["apf_enable"]) and a["safety"] == "apf"}

    teammates = (n + 1) if _truthy(a["teammate_aware"]) else 0
    follower_params = {}
    for row in table:
        i = row["id"]
        follower_params[i] = {
                'use_sim_time': True, 'robot_id': i,
                'leader_pose_topic': parent_pose_topic(row["parent"]),
                'leader_cmd_topic': ('/leader/cmd_vel' if row["parent"] == 0
                                     else f'/robot_{row["parent"]}/cmd_vel'),
                'leader_ref_topic': ('/lf_leader/ref_twist' if row["parent"] == 0
                                     else f'/lf_follower_{row["parent"]}/ref_twist'),
                'heading_ref': a["heading_ref"],
                'leader_twist_source': a["twist_source"],
                'twist_stamp': a["twist_stamp"],
                'offset_d': float(row["d"]), 'offset_L': float(row["L"]),
                'side': float(row["side"]),
                'vmax': vmax, 'wmax': wmax,
                **FOLLOWER_GAINS,
                'kx': float(a["kx"]), 'ky': float(a["ky"]), 'kth': float(a["kth"]),
                'formation_deadband': float(a["deadband"]),
                'controller_type': a["controller_type"],
                'apf_enable': _truthy(a["apf_enable"]) and a["safety"] == "apf",
                'safety_layer': a["safety"],
                'ff_enable': _truthy(a["ff_enable"]),
                'smc_T1': float(a["smc_T1"]), 'smc_T2': float(a["smc_T2"]),
                'smc_mu': float(a["smc_mu"]),
                'smc_phi1': float(a["smc_phi1"]), 'smc_phi2': float(a["smc_phi2"]),
                'smc_surface': a["smc_surface"], 'smc_ks': float(a["smc_ks"]),
                'ff_gate': a["ff_gate"],
                'n_robots': teammates,
            }

    # Paper B margin fairness: one obstacle/robot margin for the optimisation-based layers
    # (lidar distance to the nearest point; APF's hard stop is apf_d_stop = 0.28 m)
    if a["safety_margin"].strip():
        m = float(a["safety_margin"])
        extra = {"cbf_d_safe": m, "cbf_d_safe_mate": m, "bas_d_safe": m}
        leader_params.update(extra)
        for fp in follower_params.values():
            fp.update(extra)
        actions.append(LogInfo(msg=f"[formation_n] safety_margin={m} (cbf_d_safe, cbf_d_safe_mate, bas_d_safe)"))

    # APF distances (Paper B: APF margin sensitivity)
    apf_extra = {k: float(a[k]) for k in ("apf_d_stop", "apf_d_safe") if a[k].strip()}
    if apf_extra:
        leader_params.update(apf_extra)
        for fp in follower_params.values():
            fp.update(apf_extra)
        actions.append(LogInfo(msg=f"[formation_n] apf {apf_extra}"))

    if _truthy(a["detour"]):
        for prm in [leader_params] + list(follower_params.values()):
            prm["detour_enable"] = True
        actions.append(LogInfo(msg="[formation_n] detour guidance on (CBF/BaS)"))

    if a["bas_infeasible"].strip():
        for prm in [leader_params] + list(follower_params.values()):
            prm["bas_infeasible"] = a["bas_infeasible"].strip()
        actions.append(LogInfo(msg=f"[formation_n] bas_infeasible={a['bas_infeasible']}"))

    if a["leader_hold"].strip():
        lat = parent_pose_topic(0).rsplit("/", 1)[0] + "/apf/avoiding"
        for fp in follower_params.values():
            fp.update({"leader_hold_scale": float(a["leader_hold"]), "leader_avoid_topic": lat,
                       "leader_hold_mode": a["leader_hold_mode"],
                       "leader_hold_after": float(a["leader_hold_after"]),
                       "leader_hold_source": a["leader_hold_source"]})
        actions.append(LogInfo(msg=f"[formation_n] leader_hold={a['leader_hold']} mode={a['leader_hold_mode']} "
                                 f"after={a['leader_hold_after']}s source={a['leader_hold_source']}"))

    supervised = bool(a["faults"].strip())
    if not supervised:
        nodes = [Node(package='lf_leader_ctrl', executable='formation_leader', name='formation_leader',
                      parameters=[leader_params], output='screen')]
        for i, fp in follower_params.items():
            nodes.append(Node(package='lf_leader_ctrl', executable='vshape_follower', name=f'follower_{i}',
                              parameters=[fp], output='screen'))
    else:
        # Phase 2: the supervisor starts (and restarts on role changes) every controller, relays
        # their commands (faults act there), detects faults and reassigns roles.
        tag = a["log_tag"] or (f'{a["controller_type"]}_{curve}_{shape}_{topology}_N{n}_{a["policy"]}')
        base_f = dict(follower_params[1]) if follower_params else {}
        sup = Node(package='lf_leader_ctrl', executable='formation_supervisor', name='formation_supervisor',
                   parameters=[{'use_sim_time': True,
                                'base_leader': json.dumps(leader_params),
                                'base_follower': json.dumps(base_f),
                                'names': json.dumps({str(k): v for k, v in names.items()}),
                                'shape': shape, 'topology': topology, 'spacing': spacing,
                                'faults': a["faults"], 'policy': a["policy"],
                                'hb_timeout': float(a["hb_timeout"]),
                                'duration_s': float(a["duration"]) if float(a["duration"]) > 0 else 1e9,
                                'results_dir': os.path.expanduser(a["results_dir"]), 'tag': tag,
                                'curve': curve, 'size': float(size), 'handover': a["handover"]}],
                   output='screen')
        nodes = [sup]
        actions.append(RegisterEventHandler(OnProcessExit(
            target_action=sup,
            on_exit=[LogInfo(msg="[formation_n] phase 2 run complete -- shutting down"),
                     EmitEvent(event=Shutdown(reason="run complete"))])))
        msgs_p2 = (f"[formation_n] phase 2: faults={a['faults']} policy={a['policy']} "
                   f"handover={a['handover']} (supervisor)")
        actions.append(LogInfo(msg=msgs_p2))

    nodes.append(Node(package='lf_leader_ctrl', executable='world_obstacles_publisher',
                      name='world_obstacles_publisher',
                      parameters=[{'use_sim_time': True, 'world_file': world}], output='screen'))

    if _truthy(a["log"]) and not supervised:
        tag = a["log_tag"] or (f'{a["controller_type"]}_{curve}_{shape}_{topology}_N{n}'
                               + ('_setb' if preset == 'setb' else ''))
        logger = Node(package='lf_leader_ctrl', executable='performance_logger',
                      name='performance_logger',
                      parameters=[{'use_sim_time': True, 'n_followers': n,
                                   'extended': preset != 'setb', 'tag': tag,
                                   'results_dir': os.path.expanduser(a["results_dir"]),
                                   'duration_s': float(a["duration"])}],
                      output='screen')
        nodes.append(logger)
        if float(a["duration"]) > 0:
            # logger exits after `duration` sim-seconds -> stop Gazebo and every node
            actions.append(RegisterEventHandler(OnProcessExit(
                target_action=logger,
                on_exit=[LogInfo(msg="[formation_n] run complete -- shutting down"),
                         EmitEvent(event=Shutdown(reason="run complete"))])))

    # more robots -> longer spawn time before controllers start
    actions.append(TimerAction(period=5.0 + 0.75 * n, actions=nodes))
    return actions


def generate_launch_description():
    return LaunchDescription(
        [DeclareLaunchArgument(k, default_value=v) for k, v in ARGS.items()]
        + [OpaqueFunction(function=_setup)])
