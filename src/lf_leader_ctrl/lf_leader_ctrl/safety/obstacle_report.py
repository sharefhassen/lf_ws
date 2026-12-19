"""LiDAR report shared by formation leaders and followers for parent holds."""
import math

from geometry_msgs.msg import Vector3

from lf_leader_ctrl.safety.cbf_qp import body_points


def obstacle_report(node):
    """Preserve the all-around range/bearing in x/y. APF and BaS also use z in metres."""
    scan = node.scan
    pose = (float(node.x), float(node.y), float(node.th))
    mates = list(node.mates.values())
    radius = float(node.get_parameter("mate_radius").value)
    points = body_points(scan, 1.2, mates=mates, pose=pose, mate_radius=radius)
    obstacles = [(x, y) for x, y, mate in points if not mate]
    msg = Vector3(x=float("inf"), y=0.0, z=0.0)
    if obstacles:
        x, y = min(obstacles, key=lambda p: p[0] ** 2 + p[1] ** 2)
        msg.x, msg.y = math.hypot(x, y), math.degrees(math.atan2(y, x))
    if str(node.get_parameter("safety_layer").value) != "cbf":
        msg.z = _forward_range(scan, pose, mates, radius)
    return msg


def _forward_range(scan, pose, mates, radius):
    # Check raw beams before binning. A closer teammate can share a bin with
    # an obstacle, and an obstacle aft can be the nearest return overall.
    nearest = float("inf")
    if scan is None:
        return nearest
    x, y, yaw = pose
    for i, value in enumerate(scan.ranges):
        r = float(value)
        if not (0.0 < r < nearest and scan.range_min <= r <= min(1.2, scan.range_max)):
            continue
        angle = math.remainder(scan.angle_min + i * scan.angle_increment, 2 * math.pi)
        if abs(angle) >= math.pi / 2:
            continue
        px = x + r * math.cos(yaw + angle)
        py = y + r * math.sin(yaw + angle)
        if not any(math.hypot(px - mx, py - my) < radius for mx, my in mates):
            nearest = r
    return nearest
