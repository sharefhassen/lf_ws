#!/usr/bin/env python3
"""
step_test.py -- measure the TurtleBot3 actuator response in Gazebo.

Sends a fixed sequence of (v, w) steps to one robot and records the command and the
measured odometry twist (sim time) to a CSV. Run against a spawn-only launch:

  terminal 1:  ros2 launch lf_leader_ctrl formation_n.launch.py n_followers:=1 spawn_only:=true obstacles:=none gui:=false
  terminal 2:  python3 ~/lf_ws/tools/actuator_test/step_test.py --robot leader
  then:        python3 ~/lf_ws/tools/actuator_test/fit_plant.py ~/lf_ws/results/actuator_step_leader.csv
"""
import argparse
import csv
import math
import os

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry

# (duration [s], v [m/s], w [rad/s]) -- w steps of several sizes and both signs at the
# formation speed, plus v steps; ~60 s in total
SEQUENCE = [
    (4.0, 0.10, 0.0),
    (3.0, 0.10, 0.3), (3.0, 0.10, -0.3), (3.0, 0.10, 0.0),
    (3.0, 0.10, 0.8), (3.0, 0.10, -0.8), (3.0, 0.10, 0.0),
    (3.0, 0.10, 1.5), (3.0, 0.10, -1.5), (3.0, 0.10, 0.0),
    (3.0, 0.20, 0.0), (3.0, 0.05, 0.0), (3.0, 0.15, 0.0),
    (3.0, 0.10, 0.1), (3.0, 0.10, -0.1), (3.0, 0.10, 0.0),
    (4.0, 0.0, 0.0),
]


class StepTest(Node):
    def __init__(self, robot, out):
        super().__init__("actuator_step_test", parameter_overrides=[
            Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        self.pub = self.create_publisher(Twist, f"/{robot}/cmd_vel", 10)
        self.create_subscription(Odometry, f"/{robot}/odom", self.odom_cb, 50)
        self.cmd = (0.0, 0.0)
        self.t0 = None
        self.k = 0
        self.seg_end = None
        self.done = False
        self.f = open(out, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["t", "cmd_v", "cmd_w", "meas_v", "meas_w", "yaw"])
        self.create_timer(0.02, self.tick)              # 50 Hz command stream
        self.get_logger().info(f"Step test on /{robot}: writing {out}")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def tick(self):
        t = self.now()
        if t <= 0.0:
            return                                      # /clock not running yet
        if self.t0 is None:
            self.t0, self.seg_end = t, t + SEQUENCE[0][0]
        while t >= self.seg_end and not self.done:
            self.k += 1
            if self.k >= len(SEQUENCE):
                self.done = True
                break
            self.seg_end += SEQUENCE[self.k][0]
        if self.done:
            self.pub.publish(Twist())
            return
        _, v, w = SEQUENCE[self.k]
        self.cmd = (v, w)
        m = Twist()
        m.linear.x, m.angular.z = v, w
        self.pub.publish(m)

    def odom_cb(self, msg):
        if self.t0 is None:
            return
        q = msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.w.writerow([f"{self.now() - self.t0:.4f}", self.cmd[0], self.cmd[1],
                         f"{msg.twist.twist.linear.x:.5f}", f"{msg.twist.twist.angular.z:.5f}", f"{yaw:.5f}"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="leader")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.expanduser(f"~/lf_ws/results/actuator_step_{args.robot}.csv")
    rclpy.init()
    node = StepTest(args.robot, out)
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.05)
        for _ in range(20):                             # make sure the robot stops
            node.pub.publish(Twist())
            rclpy.spin_once(node, timeout_sec=0.02)
    finally:
        node.f.close()
        node.get_logger().info(f"Done: {out}")
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
