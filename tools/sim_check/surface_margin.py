import numpy as np, sim
from multiprocessing import Pool
def run(args):
    kind, surf, ks, extra = args
    if kind == "margin":
        sim.PLANTS["x"] = dict(sim.PLANTS["gazebo"], extra_delay={"robot_2": extra})
        cfg = dict(shape="v", n_followers=4, controller_type="ptsmc", obstacles="none", smc_surface=surf, smc_ks=str(ks))
        res, rec, _ = sim.simulate(cfg, T=120, verbose=False, plant="x", kicks=[(40, 2, 1.2)])
        w = np.asarray(rec["w"][2]); t = np.asarray(rec["t"])
        return f"margin {surf:7s} ks={ks:<3g} delay={0.1+extra:.1f}  rms={res['formation']['mean_rms_late']:.4f} F2 sat={np.mean(np.abs(w[t>=70])>=1.45):4.0%}"
    shape, obst, n = extra
    cfg = dict(shape=shape, n_followers=n, controller_type="ptsmc", obstacles=obst, smc_surface=surf, smc_ks=str(ks))
    res, rec, _ = sim.simulate(cfg, T=300, verbose=False, plant="gazebo")
    f = res["formation"]
    sat = max(np.mean(np.abs(np.asarray(rec["w"][i])) >= 1.45) for i in rec["w"])
    return f"{shape:6s} {obst:6s} N{n} {surf:7s} ks={ks:<3g} rms={f['mean_rms_late']:.4f} sep={f['min_inter_robot_m']:.2f} clear={f['min_obstacle_clearance_m']} maxsat={sat:.1%}"
jobs = [("margin", s, k, e) for s, k in (("heading", 0), ("lateral", 25), ("lateral", 50)) for e in (0.3, 0.4, 0.5)]
jobs += [("nom", s, k, c) for s, k in (("heading", 0), ("lateral", 25), ("lateral", 50))
         for c in (("v", "none", 7), ("row", "none", 7), ("column", "none", 7), ("v", "offset", 5), ("column", "offset", 7))]
if __name__ == "__main__":
    with Pool(2) as p:
        for line in p.imap(run, jobs): print(line, flush=True)
