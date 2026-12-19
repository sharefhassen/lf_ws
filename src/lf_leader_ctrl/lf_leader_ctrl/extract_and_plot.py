#!/usr/bin/env python3
"""
extract_and_plot.py
Extracts data from a ROS2 bag and produces two IEEE-style figures:
  - Figure 1: XY trajectory (desired vs actual) + obstacles + avoidance shading
  - Figure 2: Tracking error norm vs time + avoidance shading
Usage:
  python3 extract_and_plot.py ~/lf_trajectory_bag
"""

import sys
import math
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection

# --- ROS2 bag reading ---
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
import rosbag2_py

# -------------------------------------------------------
# CONFIGURATION — update obstacle list to match your world
# -------------------------------------------------------
OBSTACLES = [
    (0.0,  -0.2, 0.2),   # obs_0: (x, y, radius)
    (-2.1, -1.5, 0.2),   # obs_1
    (2.1,  -1.5, 0.2),   # obs_2
    (2.1,   1.5, 0.2),   # obs_3
    (-2.1,  1.5, 0.2),   # obs_4
]

# IEEE figure sizing (column width ~3.5in, double column ~7in)
FIG_W = 3.5   # inches — single column
FIG_H = 3.5

FONT_SIZE = 8
TITLE_SIZE = 9

matplotlib.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'font.size': FONT_SIZE,
    'axes.titlesize': TITLE_SIZE,
    'axes.labelsize': FONT_SIZE,
    'xtick.labelsize': FONT_SIZE,
    'ytick.labelsize': FONT_SIZE,
    'legend.fontsize': FONT_SIZE,
    'figure.dpi': 300,
    'lines.linewidth': 1.0,
    'axes.linewidth': 0.8,
    'grid.linewidth': 0.5,
    'grid.alpha': 0.4,
})

# -------------------------------------------------------
# BAG READING
# -------------------------------------------------------
def open_bag(bag_path: str):
    storage_options = rosbag2_py.StorageOptions(uri=bag_path, storage_id='sqlite3')
    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format='cdr',
        output_serialization_format='cdr'
    )
    reader = rosbag2_py.SequentialReader()
    reader.open(storage_options, converter_options)
    return reader


def read_bag(bag_path: str):
    reader = open_bag(bag_path)

    topic_types = reader.get_all_topics_and_types()
    type_map = {t.name: t.type for t in topic_types}

    desired_xy = []    # list of (x, y)
    actual_xy  = []
    error_t    = []    # list of (t_sec, error)
    avoiding_t = []    # list of (t_sec, bool)

    while reader.has_next():
        topic, data, timestamp = reader.read_next()
        t_sec = timestamp * 1e-9

        if topic == '/lf_leader/desired_path':
            msg_type = get_message(type_map[topic])
            msg = deserialize_message(data, msg_type)
            desired_xy = [(p.pose.position.x, p.pose.position.y)
                          for p in msg.poses]

        elif topic == '/lf_leader/actual_path':
            msg_type = get_message(type_map[topic])
            msg = deserialize_message(data, msg_type)
            actual_xy = [(p.pose.position.x, p.pose.position.y)
                         for p in msg.poses]

        elif topic == '/lf_leader/error/distance':
            msg_type = get_message(type_map[topic])
            msg = deserialize_message(data, msg_type)
            error_t.append((t_sec, float(msg.data)))

        elif topic == '/lf_leader/apf/avoiding':
            msg_type = get_message(type_map[topic])
            msg = deserialize_message(data, msg_type)
            avoiding_t.append((t_sec, bool(msg.data)))

    return desired_xy, actual_xy, error_t, avoiding_t


# -------------------------------------------------------
# AVOIDANCE INTERVALS
# Helper: convert avoiding timestamps to shaded intervals
# -------------------------------------------------------
def get_avoidance_intervals(avoiding_t):
    """Returns list of (t_start, t_end) when avoiding=True."""
    intervals = []
    in_avoid = False
    t_start = None

    for t, av in avoiding_t:
        if av and not in_avoid:
            in_avoid = True
            t_start = t
        elif not av and in_avoid:
            in_avoid = False
            intervals.append((t_start, t))

    if in_avoid and t_start is not None:
        intervals.append((t_start, avoiding_t[-1][0]))

    return intervals


# -------------------------------------------------------
# FIGURE 1: XY Trajectory
# -------------------------------------------------------
def plot_trajectory(desired_xy, actual_xy, avoidance_intervals, save_path='fig_trajectory.pdf'):
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))

    # Desired trajectory
    if desired_xy:
        dx = [p[0] for p in desired_xy]
        dy = [p[1] for p in desired_xy]
        ax.plot(dx, dy,
                color='steelblue',
                linestyle='--',
                linewidth=1.2,
                label='Desired trajectory',
                zorder=2)

    # Actual trajectory — color-coded by avoidance state would be complex,
    # so we shade the background regions instead and keep line simple
    if actual_xy:
        ax.plot([p[0] for p in actual_xy],
                [p[1] for p in actual_xy],
                color='crimson',
                linestyle='-',
                linewidth=1.0,
                label='Actual trajectory',
                zorder=3)

    # Start marker
    if actual_xy:
        ax.plot(actual_xy[0][0], actual_xy[0][1],
                marker='o', color='black', markersize=5,
                zorder=5, label='Start')

    # Obstacles
    for i, (ox, oy, r) in enumerate(OBSTACLES):
        circle = mpatches.Circle(
            (ox, oy), r,
            facecolor='dimgray',
            edgecolor='black',
            linewidth=0.8,
            zorder=4,
            label='Obstacle' if i == 0 else None
        )
        ax.add_patch(circle)
        ax.text(ox, oy + r + 0.12, f'$o_{i}$',
                ha='center', va='bottom',
                fontsize=6, color='black')

    ax.set_xlabel('$x$ (m)')
    ax.set_ylabel('$y$ (m)')
    ax.set_title('Leader Trajectory — Lemniscate Path')
    ax.set_aspect('equal')
    ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.5)
    ax.legend(loc='upper right', framealpha=0.9, edgecolor='gray')

    # Auto-scale with margin
    all_x = ([p[0] for p in desired_xy] +
             [p[0] for p in actual_xy] +
             [o[0] for o in OBSTACLES])
    all_y = ([p[1] for p in desired_xy] +
             [p[1] for p in actual_xy] +
             [o[1] for o in OBSTACLES])
    if all_x:
        pad = 0.5
        ax.set_xlim(min(all_x) - pad, max(all_x) + pad)
        ax.set_ylim(min(all_y) - pad, max(all_y) + pad)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches='tight', dpi=300)
    print(f"Saved: {save_path}")
    plt.close(fig)


# -------------------------------------------------------
# FIGURE 2: Tracking Error vs Time
# -------------------------------------------------------
def plot_error(error_t, avoidance_intervals, save_path='fig_error.pdf'):
    if not error_t:
        print("No error data found.")
        return

    times  = np.array([e[0] for e in error_t])
    errors = np.array([e[1] for e in error_t])

    # Normalize time to start at 0
    t0 = times[0]
    times = times - t0
    avoidance_intervals = [(a - t0, b - t0) for a, b in avoidance_intervals]

    fig, ax = plt.subplots(figsize=(FIG_W, 2.2))

    # Shade avoidance periods
    first_shade = True
    for (ta, tb) in avoidance_intervals:
        ax.axvspan(ta, tb,
                   alpha=0.15,
                   color='dimgray',
                   label='Avoidance active' if first_shade else None)
        first_shade = False

    # Error curve
    ax.plot(times, errors,
            color='black',
            linewidth=0.9,
            label='Tracking error $\\|e\\|$')

    # Mean error line
    mean_e = np.mean(errors)
    ax.axhline(mean_e,
               color='gray',
               linestyle=':',
               linewidth=0.8,
               label=f'Mean = {mean_e:.3f} m')

    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Error $\\|e\\|$ (m)')
    ax.set_title('Tracking Error vs Time')
    ax.set_xlim(times[0], times[-1])
    ax.set_ylim(bottom=0)
    ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.5)
    ax.legend(loc='upper right', framealpha=0.9, edgecolor='gray')

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches='tight', dpi=300)
    print(f"Saved: {save_path}")
    plt.close(fig)


# -------------------------------------------------------
# MAIN
# -------------------------------------------------------
def main():
    if len(sys.argv) < 2:
        print("Usage: python3 extract_and_plot.py <bag_path>")
        sys.exit(1)

    bag_path = sys.argv[1]
    print(f"Reading bag: {bag_path}")

    desired_xy, actual_xy, error_t, avoiding_t = read_bag(bag_path)

    print(f"  Desired path points : {len(desired_xy)}")
    print(f"  Actual path points  : {len(actual_xy)}")
    print(f"  Error samples       : {len(error_t)}")
    print(f"  Avoiding samples    : {len(avoiding_t)}")

    avoidance_intervals = get_avoidance_intervals(avoiding_t)
    print(f"  Avoidance intervals : {len(avoidance_intervals)}")

    plot_trajectory(desired_xy, actual_xy, avoidance_intervals,
                    save_path='fig_trajectory.pdf')
    plot_error(error_t, avoidance_intervals,
               save_path='fig_error.pdf')

    print("Done. Figures saved as PDF (vector, 300 dpi).")


if __name__ == '__main__':
    main()