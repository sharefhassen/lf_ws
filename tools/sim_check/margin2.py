import sim, numpy as np, sys, itertools
from multiprocessing import Pool
def run(job):
    tag, who, i, ctrl, cfg_extra, fp, lp, extra, obst = job
    sim.PLANTS["x"] = dict(sim.PLANTS["gazebo"], extra_delay={who: extra})
    cfg = dict(shape="v", n_followers=4, controller_type=ctrl, obstacles=obst, **cfg_extra)
    res, rec, _ = sim.simulate(cfg, T=100 if obst == "none" else 160, verbose=False, plant="x",
                               kicks=[(40, i, 1.2)] if obst == "none" else None, follower_params=fp or None, leader_params=lp or None)
    w = np.array(rec["w"][i]); t = np.array(rec["t"])
    return f"{tag:34s} {who:7s} {ctrl:5s} {obst:6s} d={0.1+extra:.1f} rms={res['formation']['mean_rms_late']:.3f} sat={np.mean(np.abs(w[t>60])>=1.45):4.0%} sep={res['formation']['min_inter_robot_m']:.2f}"
if __name__ == "__main__":
  jobs = []
  for ky, kth in ((6.5, 6.0), (3.0, 3.0), (3.0, 2.0), (4.0, 2.0)):
      for extra in (0.0, 0.4, 0.5):
          jobs.append((f"leader ky={ky} kth={kth}", "leader", 0, "ptsmc", {}, {}, {"ky": ky, "kth": kth}, extra, "none"))
  for ctrl in ("ptsmc", "nkf"):
      for kth, phi2 in ((3.5, 0.05), (2.0, 0.05), (1.5, 0.15), (2.0, 0.15)):
          if ctrl == "nkf" and phi2 != 0.05: continue
          for extra in (0.0, 0.4, 0.5):
              jobs.append((f"follower kth={kth} phi2={phi2}", "robot_2", 2, ctrl, {"smc_phi2": str(phi2)}, {"kth": kth}, {"ky": 3.0, "kth": 2.0}, extra, "none"))
  with Pool(2) as p:
      for line in p.imap(run, jobs): print(line, flush=True)
