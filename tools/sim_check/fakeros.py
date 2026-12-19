"""
fakeros.py -- minimal in-process stand-in for rclpy / ROS messages / launch, so the
REAL lf_leader_ctrl node classes and launch file can be exercised without ROS.

  * rclpy.node.Node: parameters (from a dict), publishers/subscriptions on an
    in-process bus, a controllable sim clock, no-op timers and logger.
  * Messages: attribute bags that create nested fields on demand.
  * launch / launch_ros: Node(...) and actions captured for inspection.
"""
import sys
import types


# ---------------------------------------------------------------- messages
class Msg:
    _LIST_FIELDS = {"poses", "markers", "ranges"}

    def __init__(self, **kw):
        for k, v in kw.items():
            object.__setattr__(self, k, v)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        v = [] if name in self._LIST_FIELDS else Msg()
        object.__setattr__(self, name, v)
        return v


def _msg_module(name, classes):
    m = types.ModuleType(name)
    for c in classes:
        setattr(m, c, type(c, (Msg,), {}))

    def __getattr__(attr):            # any other message name -> empty Msg subclass
        if attr.startswith("__"):
            raise AttributeError(attr)
        cls = type(attr, (Msg,), {})
        setattr(m, attr, cls)
        return cls
    m.__getattr__ = __getattr__
    return m


# ---------------------------------------------------------------- clock
class Time:
    def __init__(self, ns):
        self.nanoseconds = int(ns)

    def __sub__(self, other):
        return Time(self.nanoseconds - other.nanoseconds)

    def to_msg(self):
        return Msg(sec=self.nanoseconds // 10**9, nanosec=self.nanoseconds % 10**9)


class Clock:
    t_ns = 0

    def now(self):
        return Time(Clock.t_ns)


# ---------------------------------------------------------------- bus + node
class Bus:
    subs = {}
    types = {}          # topic -> message type name: one type per topic, as in DDS

    @classmethod
    def reset(cls):
        cls.subs = {}
        cls.types = {}

    @classmethod
    def check_type(cls, topic, msg_type):
        name = getattr(msg_type, "__name__", str(msg_type))
        old = cls.types.setdefault(topic, name)
        if old != name:
            raise TypeError(f"topic {topic} used with two message types: {old} and {name}")


class Publisher:
    def __init__(self, topic):
        self.topic = topic

    def publish(self, msg):
        for cb in Bus.subs.get(self.topic, []):
            cb(msg)


class Param:
    def __init__(self, value):
        self.value = value


class Logger:
    quiet = True

    def info(self, s):
        if not Logger.quiet:
            print("[info]", s)

    warn = warning = error = debug = info


class Node:
    pending_params = {}           # set before constructing a node

    def __init__(self, name, **kw):
        self._name = name
        self._params = {}
        self._overrides = dict(Node.pending_params)
        self._alive = True            # False = process killed: callbacks stop (fault studies)

    def declare_parameter(self, name, default=None, *a, **k):
        v = self._overrides.get(name, default)
        if isinstance(default, float) and isinstance(v, int) and not isinstance(v, bool):
            v = float(v)
        self._params[name] = Param(v)
        return self._params[name]

    def get_parameter(self, name):
        return self._params[name]

    def create_subscription(self, msg_type, topic, cb, qos=None):
        Bus.check_type(topic, msg_type)
        Bus.subs.setdefault(topic, []).append(lambda m, cb=cb: cb(m) if self._alive else None)

    def create_publisher(self, msg_type, topic, qos=None):
        Bus.check_type(topic, msg_type)
        return Publisher(topic)

    def create_timer(self, period, cb):
        return None

    def get_clock(self):
        return Clock()

    def get_logger(self):
        return Logger()

    def destroy_node(self):
        pass


def install():
    rclpy = types.ModuleType("rclpy")
    rclpy.init = lambda *a, **k: None
    rclpy.ok = lambda: True
    rclpy.shutdown = lambda: None
    rclpy.spin = lambda n: None
    node_mod = types.ModuleType("rclpy.node")
    node_mod.Node = Node
    qos = types.ModuleType("rclpy.qos")
    qos.qos_profile_sensor_data = None
    for n in ("QoSProfile", "DurabilityPolicy", "ReliabilityPolicy", "HistoryPolicy"):
        setattr(qos, n, type(n, (Msg,), {"__call__": lambda self, *a, **k: Msg()}))
    ex = types.ModuleType("rclpy.executors")
    ex.MultiThreadedExecutor = object
    rclpy.node, rclpy.qos, rclpy.executors = node_mod, qos, ex
    sys.modules.update({"rclpy": rclpy, "rclpy.node": node_mod,
                        "rclpy.qos": qos, "rclpy.executors": ex})
    for pkg, classes in {
        "nav_msgs.msg": ["Odometry", "Path"],
        "sensor_msgs.msg": ["LaserScan"],
        "geometry_msgs.msg": ["Twist", "PoseStamped", "Vector3Stamped", "Vector3", "PoseArray", "Pose"],
        "std_msgs.msg": ["Float64", "Bool", "String", "ColorRGBA", "Header"],
        "visualization_msgs.msg": ["MarkerArray", "Marker"],
    }.items():
        top = pkg.split(".")[0]
        sys.modules.setdefault(top, types.ModuleType(top))
        sys.modules[pkg] = _msg_module(pkg, classes)
    sys.modules["visualization_msgs.msg"].Marker.CYLINDER = 3
    sys.modules["visualization_msgs.msg"].Marker.CUBE = 1
    sys.modules["visualization_msgs.msg"].Marker.SPHERE = 2
    sys.modules["visualization_msgs.msg"].Marker.ADD = 0


# ---------------------------------------------------------------- launch capture
class Captured:
    def __init__(self, kind, **kw):
        self.kind, self.kw = kind, kw


def install_launch(share_dir):
    def mod(name, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m
        return m

    class LaunchConfiguration:
        values = {}

        def __init__(self, name):
            self.name = name

        def perform(self, context):
            return LaunchConfiguration.values[self.name]

    mod("launch", LaunchDescription=lambda items: items)
    mod("launch.actions",
        DeclareLaunchArgument=lambda name, default_value=None, **k: Captured("arg", name=name, default=default_value),
        GroupAction=lambda actions: Captured("group", actions=actions),
        IncludeLaunchDescription=lambda src, launch_arguments=None, **k: Captured(
            "include", src=src, args=dict(launch_arguments or [])),
        LogInfo=lambda msg: Captured("log", msg=msg),
        OpaqueFunction=lambda function: Captured("opaque", function=function),
        RegisterEventHandler=lambda handler: Captured("handler", handler=handler),
        EmitEvent=lambda event: Captured("emit", event=event),
        TimerAction=lambda period, actions: Captured("timer", period=period, actions=actions))
    mod("launch.launch_description_sources", PythonLaunchDescriptionSource=lambda p: p)
    mod("launch.event_handlers", OnProcessExit=lambda target_action, on_exit: Captured(
        "on_exit", target=target_action, on_exit=on_exit))
    mod("launch.events", Shutdown=lambda reason="": Captured("shutdown", reason=reason))
    mod("launch.substitutions", LaunchConfiguration=LaunchConfiguration)
    mod("launch_ros")
    mod("launch_ros.actions", Node=lambda **kw: Captured("node", **kw),
        PushRosNamespace=lambda ns: Captured("ns", ns=ns))
    mod("xacro", process_file=lambda p: Msg(toxml=lambda: "<robot/>"))
    mod("ament_index_python")
    mod("ament_index_python.packages", get_package_share_directory=lambda pkg: share_dir)
    return LaunchConfiguration
