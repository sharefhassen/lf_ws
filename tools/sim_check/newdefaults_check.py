import sim
from multiprocessing import Pool
def run(job):
    tag, cfg, plant = job
    res, _, _ = sim.simulate(cfg, T=300, verbose=False, plant=plant)
    f = res["formation"]; fl = res["followers"]
    rms = " ".join(f"{fl[k]['rms_late']:.3f}" if 'rms_late' in fl[k] else "" for k in sorted(fl))
    return f"{tag:28s} mean_rms={f['mean_rms_late']:.3f} settled={f['all_settled']} sep={f['min_inter_robot_m']:.2f} clear={f['min_obstacle_clearance_m']}  per-follower: {rms}"
jobs = [("setb nkf (ideal)", {"preset": "setb", "controller_type": "nkf"}, "ideal"),
        ("setb ptsmc (ideal)", {"preset": "setb", "controller_type": "ptsmc"}, "ideal")]
for obst in ("none",):
    for shape in ("v", "row", "column"):
        for n in (4, 7):
            for c in ("nkf", "ptsmc"):
                jobs.append((f"{obst} {shape} N{n} {c}", dict(shape=shape, n_followers=n, controller_type=c, obstacles=obst), "gazebo"))
for c in ("nkf", "ptsmc"):
    jobs.append((f"lag v N7 {c}", dict(shape="v", n_followers=7, controller_type=c, obstacles="none", spawn_lag="0.8"), "gazebo"))
    jobs.append((f"offset v N5 {c}", dict(shape="v", n_followers=5, controller_type=c, obstacles="offset"), "gazebo"))
    jobs.append((f"offset column N7 {c}", dict(shape="column", n_followers=7, controller_type=c, obstacles="offset"), "gazebo"))
if __name__ == "__main__":
    with Pool(2) as p:
        for line in p.imap(run, jobs): print(line, flush=True)
