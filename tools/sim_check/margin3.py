from margin2 import run
from multiprocessing import Pool
L = {"ky": 3.0, "kth": 2.0}
jobs = []
for ctrl, ky, kth in (("nkf", 4.5, 1.5), ("nkf", 3.0, 1.5), ("nkf", 3.0, 1.0), ("ptsmc", 3.0, 1.5)):
    for extra in (0.0, 0.4, 0.5):
        jobs.append((f"follower ky={ky} kth={kth} phi2=.15", "robot_2", 2, ctrl, {"smc_phi2": "0.15"}, {"ky": ky, "kth": kth}, L, extra, "none"))
# obstacle runs: offset preset, outlier cell N5 NKF and N5 PTSMC, boost as-is vs heading boost off
for ctrl, ky, kth in (("nkf", 3.0, 1.5), ("ptsmc", 3.0, 1.5)):
    for boost in ("boost", "noboost"):
        fp = {"ky": ky, "kth": kth}; lp = dict(L)
        if boost == "noboost":
            fp.update(converge_boost_kth=1.0, converge_boost_ky=1.0); lp.update(converge_boost_kth=1.0, converge_boost_ky=1.0)
        for extra in (0.0, 0.3):
            jobs.append((f"offset N4 {boost}", "leader", 0, ctrl, {"smc_phi2": "0.15"}, fp, lp, extra, "offset"))
if __name__ == "__main__":
    with Pool(2) as p:
        for line in p.imap(run, jobs): print(line, flush=True)
