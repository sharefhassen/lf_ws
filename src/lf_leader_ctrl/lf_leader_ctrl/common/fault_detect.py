"""
fault_detect.py -- robot fault detection for Phase 2 (ROS-free).

HeartbeatMonitor  a body is dead when its controller stops publishing (its actual_pose
                  doubles as the heartbeat) for longer than `timeout`.
ResidualMonitor   a body is degraded when it is alive but its measured motion stays far
                  below its command: |v_meas| < ratio * |v_cmd| (|v_cmd| > v_min) or the
                  same for w, continuously for `window` seconds. Short transients from the
                  actuator delay and the slew limits do not last that long.
"""


class HeartbeatMonitor:
    def __init__(self, bodies, timeout=0.5):
        self.timeout = float(timeout)
        self.last = {b: None for b in bodies}
        self.flagged = {}

    def beat(self, body, t):
        if body in self.last:
            self.last[body] = t

    def check(self, t):
        """-> bodies newly found dead at time t."""
        new = []
        for b, tl in self.last.items():
            if b in self.flagged or tl is None:
                continue
            if t - tl > self.timeout:
                self.flagged[b] = t
                new.append(b)
        return new


class ResidualMonitor:
    def __init__(self, bodies, ratio=0.6, window=2.0, v_min=0.05, w_min=0.3):
        self.ratio, self.window, self.v_min, self.w_min = float(ratio), float(window), float(v_min), float(w_min)
        self.bad_since = {b: None for b in bodies}
        self.flagged = {}

    def update(self, body, t, v_cmd, w_cmd, v_meas, w_meas):
        """Feed one sample; -> True the first time the body is found degraded."""
        if body in self.flagged or body not in self.bad_since:
            return False
        bad_v = abs(v_cmd) > self.v_min and abs(v_meas) < self.ratio * abs(v_cmd)
        bad_w = abs(w_cmd) > self.w_min and abs(w_meas) < self.ratio * abs(w_cmd)
        if bad_v or bad_w:
            if self.bad_since[body] is None:
                self.bad_since[body] = t
            elif t - self.bad_since[body] >= self.window:
                self.flagged[body] = t
                return True
        else:
            self.bad_since[body] = None
        return False

    def forget(self, body):
        self.bad_since.pop(body, None)
