import numpy as np, sim
from sweep import conv_time, UNLIMITED
from multiprocessing import Pool
def run(args):
    plant, surf, ks, T = args
    rng = np.random.default_rng(2000); kicks = [(0.05, k, float(rng.uniform(-0.15, 0.15))) for k in range(1, 5)]
    cfg = dict(shape="v", n_followers=4, controller_type="ptsmc", obstacles="none", spawn_lag="0.2", spawn_jitter="0.0",
               seed="0", smc_T1=str(T), smc_T2=str(T), smc_surface=surf, smc_ks=str(ks))
    kw = {}
    if plant == "ideal":
        cfg.update(vmax="10.0", wmax="50.0"); kw = dict(follower_params=dict(UNLIMITED), leader_params=dict(UNLIMITED))
    res, rec, _ = sim.simulate(cfg, T=120, verbose=False, plant=plant, kicks=kicks, **kw)
    t = np.asarray(rec["t"])
    tc = [conv_time(t, np.asarray(rec["err"][k]), 0.03, 0.2)[0] for k in sorted(res["followers"])]
    return f"{plant:6s} {surf:7s} ks={ks:<4g} T={T:<3g} t_conv max={max(tc):5.1f}  per follower {[round(x,1) for x in tc]}  rms_late={res['formation']['mean_rms_late']:.4f}"
jobs = [(p, "heading", 0, T) for p in ("ideal", "gazebo") for T in (4, 20)]
jobs += [(p, "lateral", ks, T) for p in ("ideal", "gazebo") for ks in (10, 25, 50) for T in (4, 20)]
if __name__ == "__main__":
    with Pool(2) as pool:
        for line in pool.imap(run, jobs): print(line, flush=True)
