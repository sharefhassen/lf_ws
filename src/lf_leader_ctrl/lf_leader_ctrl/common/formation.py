"""
formation.py -- N-agent formation tables (pure Python, no ROS).

Robot 0 is the leader; followers are robot 1..N.
Each follower gets: parent id, offsets (d behind, L lateral, side) expressed
in the PARENT's body frame -- exactly the (d, L, side) the controllers use.

topology:
  "star"  : every follower references the leader (parent = 0)
  "chain" : each follower references the robot ahead in its wing/line
"""
import math


def formation_table(shape: str, n_followers: int, spacing_d: float = 1.0,
                    spacing_L: float = 1.0, topology: str = "star"):
    shape, topology = shape.lower(), topology.lower()
    if shape not in ("v", "row", "column"):
        raise ValueError(f"unknown shape '{shape}' (v | row | column)")
    if topology not in ("star", "chain"):
        raise ValueError(f"unknown topology '{topology}' (star | chain)")

    table = []
    for k in range(1, n_followers + 1):
        if shape == "column":
            level, side = k, 1.0                       # single line behind the leader
            d1, L1 = spacing_d, 0.0
        else:                                          # v / row: alternate left, right
            level = (k + 1) // 2                       # 1,1,2,2,3,3,...
            side = 1.0 if k % 2 == 1 else -1.0
            d1 = spacing_d if shape == "v" else 0.0
            L1 = spacing_L

        if topology == "star":
            parent, d, L = 0, level * d1, level * L1
        else:  # chain: reference the previous robot on the same line / wing
            step = 1 if shape == "column" else 2
            parent = k - step if k - step >= 1 else 0
            d, L = d1, L1

        table.append({"id": k, "rank": k, "parent": parent,
                      "d": d, "L": L, "side": side})
    return table


def station_pose(parent_pose, d, L, side):
    """Same station formula as NKF/PTSMC: parent body-frame offset -> world."""
    x, y, th = parent_pose
    return (x - d * math.cos(th) - side * L * math.sin(th),
            y - d * math.sin(th) + side * L * math.cos(th),
            th)


def nominal_poses(table, leader_pose=(0.0, 0.0, 0.0)):
    """World poses of all robots at their stations (for spawning / checks)."""
    poses = {0: tuple(leader_pose)}
    for row in table:                      # parents always precede children
        poses[row["id"]] = station_pose(poses[row["parent"]],
                                        row["d"], row["L"], row["side"])
    return poses


def check_geometry(poses, r_robot=0.105, margin=0.25):
    """Min pairwise station distance must exceed 2*r_robot + margin."""
    ids = sorted(poses)
    dmin, pair = float("inf"), None
    for i in ids:
        for j in ids:
            if j <= i:
                continue
            dij = math.hypot(poses[i][0] - poses[j][0], poses[i][1] - poses[j][1])
            if dij < dmin:
                dmin, pair = dij, (i, j)
    return dmin >= 2 * r_robot + margin, dmin, pair


def parent_pose_topic(parent_id: int) -> str:
    """Pose topic a follower subscribes to for its reference robot."""
    return "/lf_leader/actual_pose" if parent_id == 0 else f"/lf_follower_{parent_id}/actual_pose"
