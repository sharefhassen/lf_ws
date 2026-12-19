# sim_check — ROS-free integration test for lf_leader_ctrl

Runs the REAL `formation_n.launch.py` logic (node parameters, spawn poses, generated
world) and the REAL `FormationLeader` / `VShapeFollower` node classes, with ROS
stubbed in-process (`fakeros.py`), unicycle kinematics and a 360-beam ray-cast LiDAR
(obstacles + other robots). No Gazebo dynamics, no wheel/actuator lag.

Validation: `preset=setb` reproduces the frozen Gazebo NKF Set B run to within ~5 %
(RMS 0.72 / 0.74 m vs Gazebo 0.72 / 0.70 m).

    python3 sim.py shape=v n_followers=4 controller_type=ptsmc obstacles=path T=300
    python3 sim.py preset=setb controller_type=nkf            # regression scenario
    python3 matrix.py                                         # shapes x N=1..7 x controllers (~5 min)
    python3 heading_test.py                                   # theta_d A/B (patches in memory only)

Keys are the launch arguments (n_followers, shape, topology, spacing, trajectory,
traj_size, v_lead, obstacles, controller_type, apf_enable, ...), plus T=<seconds>.
Needs numpy, pandas, matplotlib. Use it to screen settings before spending Gazebo time;
final numbers for the paper still come from Gazebo.
