#!/usr/bin/env python3
"""
performance_logger.py -- N-follower version.

Wide CSV: time, leader_* block, apf_dmin, apf_avoiding, then a robot{i}_* block
for i = 1..n_followers.  With n_followers=2 and extended=false the header and
row order are IDENTICAL to the Set B logger, so frozen CSVs, the analyzer and
the plotter stay compatible.

Parameters
  n_followers  (int, 2)       number of followers to log
  extended     (bool, false)  add robot{i}_apf_avoiding / robot{i}_apf_dmin columns
  results_dir  (str, ~/lf_ws/results)
  tag          (str, "")      appended to the file name, e.g. ptsmc_circle_v_N4
  rate_hz      (float, 10.0)
  duration_s   (float, 0.0)   >0: stop after this many SIM seconds, counted from the moment
                              every robot has odometry; the node then exits, and
                              formation_n.launch.py shuts the whole launch down (batch runs)
Run with use_sim_time:=true so timing stays correct when Gazebo runs slower
than real time (likely with many robots).
"""
import csv
import math
import os
from datetime import datetime

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist, PoseStamped
from std_msgs.msg import Float64, Bool

ROBOT_FIELDS = ["x", "y", "theta", "v", "w", "cmd_v", "cmd_w", "error"]
ROBOT_EXT_FIELDS = ["apf_avoiding", "apf_dmin"]
LEADER_FIELDS = ["x", "y", "desired_x", "desired_y", "theta", "v", "w",
                 "cmd_v", "cmd_w", "error", "heading_error"]


def yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class PerformanceLogger(Node):

    def __init__(self):
        super().__init__("performance_logger")
        self.declare_parameter("n_followers", 2)
        self.declare_parameter("extended", False)
        self.declare_parameter("results_dir", os.path.expanduser("~/lf_ws/results"))
        self.declare_parameter("tag", "")
        self.declare_parameter("rate_hz", 10.0)
        self.declare_parameter("duration_s", 0.0)
        self.duration = float(self.get_parameter("duration_s").value)
        self.t_start = None      # sim time when every robot has odometry
        self.done = False

        self.n = int(self.get_parameter("n_followers").value)
        self.ext = bool(self.get_parameter("extended").value)
        results_dir = os.path.expanduser(str(self.get_parameter("results_dir").value))
        tag = str(self.get_parameter("tag").value)
        os.makedirs(results_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = f"experiment_{stamp}" + (f"_{tag}" if tag else "") + ".csv"
        self.filename = os.path.join(results_dir, name)
        self.get_logger().info(f"Logging {self.n} followers to: {self.filename}")

        self.rfields = ROBOT_FIELDS + (ROBOT_EXT_FIELDS if self.ext else [])
        self.L = {k: 0.0 for k in LEADER_FIELDS}
        self.apf = {"dmin": 0.0, "avoiding": False}
        self.R = {i: {k: 0.0 for k in self.rfields} for i in range(1, self.n + 1)}
        for i in self.R:
            if self.ext:
                self.R[i]["apf_avoiding"] = False

        header = ["time"] + [f"leader_{k}" for k in LEADER_FIELDS] + ["apf_dmin", "apf_avoiding"]
        for i in range(1, self.n + 1):
            header += [f"robot{i}_{k}" for k in self.rfields]
        self.csv_file = open(self.filename, "w", newline="")
        self.writer = csv.writer(self.csv_file)
        self.writer.writerow(header)

        # ---- leader ----
        self.create_subscription(Odometry, "/leader/odom", self._odom_cb(self.L), 10)
        self.create_subscription(Twist, "/leader/cmd_vel", self._cmd_cb(self.L), 10)
        self.create_subscription(Float64, "/lf_leader/error/distance", self._val_cb(self.L, "error"), 10)
        self.create_subscription(Float64, "/lf_leader/error/theta", self._val_cb(self.L, "heading_error"), 10)
        self.create_subscription(Float64, "/lf_leader/apf/dmin", self._val_cb(self.apf, "dmin"), 10)
        self.create_subscription(Bool, "/lf_leader/apf/avoiding", self._val_cb(self.apf, "avoiding"), 10)
        self.create_subscription(PoseStamped, "/lf_leader/desired_pose", self._des_cb, 10)

        # ---- followers ----
        for i in range(1, self.n + 1):
            r = self.R[i]
            self.create_subscription(Odometry, f"/robot_{i}/odom", self._odom_cb(r), 10)
            self.create_subscription(Twist, f"/robot_{i}/cmd_vel", self._cmd_cb(r), 10)
            self.create_subscription(Float64, f"/lf_follower_{i}/formation_error",
                                     self._val_cb(r, "error"), 10)
            if self.ext:
                self.create_subscription(Bool, f"/lf_follower_{i}/apf/avoiding",
                                         self._val_cb(r, "apf_avoiding"), 10)
                self.create_subscription(Float64, f"/lf_follower_{i}/apf/dmin",
                                         self._val_cb(r, "apf_dmin"), 10)

        self.create_timer(1.0 / float(self.get_parameter("rate_hz").value), self.log_data)

        # Integrity check: every cmd_vel topic must have exactly ONE publisher. A controller
        # left over from an earlier run would silently fight the current one (Phase 1 outliers).
        self.cmd_topics = ["/leader/cmd_vel"] + [f"/robot_{i}/cmd_vel" for i in range(1, self.n + 1)]
        self.dup_found = False
        self.create_timer(5.0, self._check_publishers)

    # callback factories (closures bind the per-robot dict)
    @staticmethod
    def _odom_cb(store):
        def cb(msg: Odometry):
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            store["x"], store["y"], store["theta"] = p.x, p.y, yaw(q)
            store["v"], store["w"] = msg.twist.twist.linear.x, msg.twist.twist.angular.z
        return cb

    @staticmethod
    def _cmd_cb(store):
        def cb(msg: Twist):
            store["cmd_v"], store["cmd_w"] = msg.linear.x, msg.angular.z
        return cb

    @staticmethod
    def _val_cb(store, key):
        def cb(msg):
            store[key] = msg.data
        return cb

    def _des_cb(self, msg: PoseStamped):
        self.L["desired_x"], self.L["desired_y"] = msg.pose.position.x, msg.pose.position.y

    def _check_publishers(self):
        if self.done:
            return
        for tpc in self.cmd_topics:
            n = self.count_publishers(tpc)
            if n > 1:
                if not self.dup_found:
                    self.get_logger().error(
                        f"DUPLICATE PUBLISHERS: {tpc} has {n} publishers -- a controller from an "
                        f"earlier run is still alive. This run is INVALID.")
                self.dup_found = True

    def _all_have_odom(self):
        stores = [self.L] + list(self.R.values())
        return all(st["x"] != 0.0 or st["y"] != 0.0 for st in stores)

    def log_data(self):
        if self.done:
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.t_start is None and self._all_have_odom():
            self.t_start = now
            self.get_logger().info("All robots have odometry -- run clock started"
                                   + (f" ({self.duration:.0f} s)" if self.duration > 0 else ""))
        if self.duration > 0 and self.t_start is not None and now - self.t_start >= self.duration:
            self.csv_file.flush()
            self.csv_file.close()
            self.done = True
            self.get_logger().info(f"Run complete ({self.duration:.0f} s sim time): {self.filename}"
                                   + (" [INVALID: duplicate cmd_vel publishers]" if self.dup_found else ""))
            return
        row = [now]
        row += [self.L[k] for k in LEADER_FIELDS] + [self.apf["dmin"], self.apf["avoiding"]]
        for i in range(1, self.n + 1):
            row += [self.R[i][k] for k in self.rfields]
        self.writer.writerow(row)
        self.csv_file.flush()


def main(args=None):
    rclpy.init(args=args)
    node = PerformanceLogger()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if not node.csv_file.closed:
                node.csv_file.close()
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
