#!/usr/bin/env python3
"""
world_obstacles_publisher.py

Reads obstacle geometry directly from formation_world.world at startup
(no dependency on /gazebo/model_states), then publishes a TRANSIENT_LOCAL
MarkerArray to /lf_leader/world_obstacles so RViz always shows the correct
shape, colour, and position for each obstacle.

The world file is auto-parsed via xml.etree.ElementTree — no hardcoded poses.
Only models whose names are NOT in SKIP_MODELS and are NOT prefixed with 'tb3'
are published.  Geometry types box/cylinder/sphere are mapped to the correct
RViz Marker types automatically.
"""

import math
import os
import xml.etree.ElementTree as ET

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, HistoryPolicy

from ament_index_python.packages import get_package_share_directory
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Vector3, Pose, Point, Quaternion
from std_msgs.msg import ColorRGBA
from builtin_interfaces.msg import Duration


# ---------------------------------------------------------------------------
# Colour palette: model-name → (r, g, b, a).
# Add entries here to override the default colour for a specific model.
# ---------------------------------------------------------------------------
MODEL_COLORS = {
    'box_1':  (0.18, 0.38, 0.90, 0.90),   # blue  — matches Gazebo blue box
    'cyl_1':  (0.10, 0.75, 0.20, 0.90),   # green — matches Gazebo green cylinder
    'wall_1': (0.85, 0.12, 0.12, 0.90),   # red   — matches Gazebo red wall
}
DEFAULT_COLOR = (0.70, 0.70, 0.70, 0.85)  # grey fallback for unknown models

# Models to skip (ground plane + any robot namespace)
SKIP_PREFIXES = ('tb3',)
SKIP_NAMES    = {'ground_plane'}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rpy_to_quat(roll: float, pitch: float, yaw: float) -> Quaternion:
    cy, sy = math.cos(yaw / 2),   math.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cr, sr = math.cos(roll / 2),  math.sin(roll / 2)
    return Quaternion(
        x=float(sr * cp * cy - cr * sp * sy),
        y=float(cr * sp * cy + sr * cp * sy),
        z=float(cr * cp * sy - sr * sp * cy),
        w=float(cr * cp * cy + sr * sp * sy),
    )


def _parse_pose(pose_text: str | None):
    """Return (x,y,z,roll,pitch,yaw) from SDF <pose> text; defaults to zeros."""
    if pose_text is None:
        return (0.0,) * 6
    vals = [float(v) for v in pose_text.strip().split()]
    while len(vals) < 6:
        vals.append(0.0)
    return tuple(vals)


def _parse_world(world_path: str) -> list[dict]:
    """
    Parse lf_obstacles.world and return a list of obstacle dicts:
      { name, pose:(x,y,z,r,p,y), marker_type, scale:(sx,sy,sz) }
    """
    tree = ET.parse(world_path)
    root = tree.getroot()

    # SDF wraps everything in <world>; find all <model> tags at any depth
    obstacles = []
    for i, model in enumerate(root.iter('model')):
        name = model.get('name', f'unknown_{i}')

        # Skip ground plane and robot models
        if name in SKIP_NAMES:
            continue
        if any(name.startswith(p) for p in SKIP_PREFIXES):
            continue

        # Model-level pose
        pose_el = model.find('pose')
        x, y, z, roll, pitch, yaw = _parse_pose(
            pose_el.text if pose_el is not None else None
        )

        # Find the first geometry inside any <collision> or <visual>
        geom = model.find('.//geometry')
        if geom is None:
            continue

        child = list(geom)           # first geometry child element
        if not child:
            continue
        child = child[0]
        tag   = child.tag            # 'box', 'cylinder', 'sphere', 'mesh', …

        if tag == 'box':
            size_text = child.findtext('size', '0.5 0.5 0.5')
            sx, sy, sz = [float(v) for v in size_text.split()]
            marker_type = Marker.CUBE
            # z-pose from world is to the model origin; add half-height so
            # marker sits on the ground when world pose z == 0
            if z == 0.0:
                z = sz / 2.0

        elif tag == 'cylinder':
            radius = float(child.findtext('radius', '0.15'))
            length = float(child.findtext('length', '0.5'))
            sx = sy = radius * 2.0
            sz = length
            marker_type = Marker.CYLINDER
            if z == 0.0:
                z = length / 2.0

        elif tag == 'sphere':
            radius = float(child.findtext('radius', '0.2'))
            sx = sy = sz = radius * 2.0
            marker_type = Marker.SPHERE
            if z == 0.0:
                z = radius

        else:
            # mesh or unsupported — use a generic grey sphere placeholder
            sx = sy = sz = 0.4
            marker_type = Marker.SPHERE

        obstacles.append({
            'id':          i,
            'name':        name,
            'pose':        (x, y, z, roll, pitch, yaw),
            'marker_type': marker_type,
            'scale':       (sx, sy, sz),
        })

    return obstacles


def _build_marker(obs: dict, frame_id: str, stamp) -> Marker:
    m = Marker()
    m.header.frame_id = frame_id
    m.header.stamp    = stamp
    m.ns              = 'world_obstacles'
    m.id              = obs['id']
    m.type            = obs['marker_type']
    m.action          = Marker.ADD

    x, y, z, roll, pitch, yaw = obs['pose']
    m.pose = Pose(
        position=Point(x=x, y=y, z=z),
        orientation=_rpy_to_quat(roll, pitch, yaw),
    )

    sx, sy, sz = obs['scale']
    m.scale = Vector3(x=float(sx), y=float(sy), z=float(sz))

    r, g, b, a = MODEL_COLORS.get(obs['name'], DEFAULT_COLOR)
    m.color   = ColorRGBA(r=r, g=g, b=b, a=a)
    m.lifetime = Duration(sec=0, nanosec=0)   # never auto-expire
    return m


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

class WorldObstaclesPublisher(Node):

    def __init__(self):
        super().__init__('world_obstacles_publisher')

        # Allow overriding the world file path and fixed frame via parameters
        self.declare_parameter(
            'world_file',
            os.path.join(
                get_package_share_directory('lf_leader_ctrl'),
                'worlds', 'formation_world.world'
            )
        )
        self.declare_parameter('fixed_frame', 'odom')

        world_path = self.get_parameter('world_file') \
                         .get_parameter_value().string_value
        self._frame = self.get_parameter('fixed_frame') \
                          .get_parameter_value().string_value

        # Parse once at startup
        self._obstacles = _parse_world(world_path)
        self.get_logger().info(
            f'Parsed {len(self._obstacles)} obstacle(s) from {world_path}: '
            + ', '.join(o['name'] for o in self._obstacles)
        )

        # TRANSIENT_LOCAL (latched) so late-connecting RViz still gets markers
        latched = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
        )
        self._pub = self.create_publisher(
            MarkerArray, '/lf_leader/world_obstacles', latched
        )

        # Publish immediately, then re-publish every 5 s for robustness
        self._publish()
        self.create_timer(5.0, self._publish)

    def _publish(self):
        stamp = self.get_clock().now().to_msg()
        arr   = MarkerArray()
        arr.markers = [
            _build_marker(o, self._frame, stamp)
            for o in self._obstacles
        ]
        self._pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)

    node = WorldObstaclesPublisher()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:

        try:
            node.destroy_node()
        except Exception:
            pass

        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
