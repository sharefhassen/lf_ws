"""Run with python3 tools/sim_check/obstacle_hold_check.py (no ROS required)."""
import math

from sim import VShapeFollower, fakeros, simulate
from sensor_msgs.msg import LaserScan

from lf_leader_ctrl.safety.bas_filter import BaSFilter
from lf_leader_ctrl.safety.detour import Detour


def check_bas():
    for distance in (0.282, 0.28, 0.27):
        points = [(distance, 0.0, False)]
        nominal, _ = Detour(d_stop=0.28).step((0.06, 0.0), points, 0.2, 1.5)
        filt = BaSFilter(d_safe=0.28, r_dw=2.0)
        (v, w), info = filt.solve(nominal, points)
        assert v == 0.0 and w > 0.0, (distance, v, w)
        assert math.isclose(info["h_min"], distance**2 - 0.28**2, abs_tol=1e-12)
        assert (filt.U is None) == (distance <= 0.28)
        assert filt.solve((0.1, 0.0), [])[0][0] == 0.1


def check_approach(layer):
    fakeros.Bus.reset()
    fakeros.Clock.t_ns = 0
    fakeros.Node.pending_params = {"robot_id": 1, "safety_layer": layer}
    parent = VShapeFollower()
    fakeros.Node.pending_params = {
        "robot_id": 3, "safety_layer": layer, "leader_hold_scale": 0.3,
        "leader_pose_topic": "/lf_follower_1/actual_pose", "leader_hold_source": "chain",
        "leader_avoid_topic": "/lf_leader/apf/avoiding", "leader_hold_mode": "approach",
        "leader_hold_after": 2.0,
    }
    child = VShapeFollower()
    scan = LaserScan(angle_min=0.0, angle_increment=math.pi / 180,
                     range_min=0.12, range_max=3.5, ranges=[math.inf] * 360)
    parent.scan_cb(scan)
    scan.ranges[0] = 0.55
    scan.ranges[180] = 0.4
    parent._publish_obs_nearest()
    assert child.leader_avoiding == (layer != "cbf")
    parent.mates[2] = (0.6, 0.0)
    parent._publish_obs_nearest()
    assert not child.leader_avoiding
    if layer != "cbf":
        assert child._hold_active()
        fakeros.Clock.t_ns = 2_000_000_000
        assert not child._hold_active()


def check_apf_escape():
    def side_obstacle(k, t, ctx):
        follower = ctx["nodes"][1]
        follower.leader_avoiding = True
        follower._compute_apf_force = lambda ex, ey: (0.0, 0.0, 0.25, [(0.25, 0.6, 0.8)])

    _, rec, _ = simulate(
        dict(n_followers=1, obstacles="none", safety="apf", leader_hold="0.3"),
        T=0.5, follower_params={"apf_escape": True}, hook=side_obstacle, verbose=False,
    )
    assert math.isclose(rec["v"][1][-1], 0.07)


if __name__ == "__main__":
    check_bas()
    for layer in ("apf", "bas", "cbf"):
        check_approach(layer)
    check_apf_escape()
    print("BaS fallback, parent approach, CBF compatibility and APF escape passed.")
