import numpy as np, sim
from multiprocessing import Pool
def run(a):
    gate, shape, n, delay, tau, seed = a
    sim.PLANTS["x"] = dict(sim.PLANTS["gazebo"], tau=tau, delay=delay)
    cfg = dict(shape=shape, n_followers=n, controller_type="ptsmc", obstacles="offset", seed=str(seed), ff_gate=gate)
    res, rec, _ = sim.simulate(cfg, T=300, verbose=False, plant="x", seed=seed)
    f = res["formation"]; sat = max(np.mean(np.abs(np.asarray(rec["w"][i])) >= 1.45) for i in rec["w"])
    return dict(gate=gate, shape=shape, n=n, delay=delay, tau=tau, seed=seed, rms=f["mean_rms_late"], sat=sat, sep=f["min_inter_robot_m"])
jobs = [(g, s, n, d, t, sd) for g in ("off", "avoid", "ref") for s, n in (("v", 4), ("row", 4), ("row", 7)) for d, t in ((0.1, 0.04), (0.1, 0.1), (0.2, 0.04), (0.2, 0.1)) for sd in (0, 1)]
if __name__ == "__main__":
    import pandas as pd
    with Pool(2) as p: rows = list(p.imap(run, jobs))
    df = pd.DataFrame(rows); df["fail"] = (df.sat > 0.05) | (df.rms > 0.5)
    print(df.pivot_table(index=["delay", "tau"], columns="gate", values=["rms", "fail"], aggfunc={"rms": "median", "fail": "sum"}).round(3).to_string())
    print(df.pivot_table(index=["shape", "n"], columns="gate", values=["rms", "fail"], aggfunc={"rms": "median", "fail": "sum"}).round(3).to_string())
    df.to_csv("/tmp/ffgate.csv", index=False)
