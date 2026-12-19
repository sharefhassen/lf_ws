import numpy as np, sim
from multiprocessing import Pool
def run(a):
    shape, n, ctrl, aware, seed = a
    cfg = dict(shape=shape, n_followers=n, controller_type=ctrl, obstacles="offset", seed=str(seed), leader_teammate_aware=aware)
    res, rec, _ = sim.simulate(cfg, T=300, verbose=False, plant="gazebo", seed=seed)
    f = res["formation"]; w0 = np.asarray(rec["w"][0])
    return f"{shape:4s} N{n} {ctrl:5s} leader_aware={aware:5s} seed={seed}  rms={f['mean_rms_late']:.3f} sep={f['min_inter_robot_m']:.2f} clear={f['min_obstacle_clearance_m']} leader_sat={np.mean(np.abs(w0)>=1.45):.1%}"
jobs = [(s, n, c, aw, sd) for s, n, c in (("v", 4, "nkf"), ("row", 7, "ptsmc")) for aw in ("false", "true") for sd in (1, 2, 3)]
if __name__ == "__main__":
    with Pool(2) as p:
        for l in p.imap(run, jobs): print(l, flush=True)
