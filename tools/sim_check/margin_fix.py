import sim, numpy as np, sys
role = sys.argv[1]
if role == "leader":
    who, i = "leader", 0
    variants = {"baseline": ({}, {}), "slew6": ({}, {"cmd_slew_w": 6.0}), "gains4": ({}, {"ky": 4.0, "kth": 4.0}),
                "gains4+slew6": ({}, {"ky": 4.0, "kth": 4.0, "cmd_slew_w": 6.0}), "gains3+slew6": ({}, {"ky": 3.0, "kth": 3.0, "cmd_slew_w": 6.0})}
else:
    who, i = "robot_2", 2
    variants = {"baseline": ({}, {}), "slew6": ({"cmd_slew_w": 6.0}, {}), "T2=15": ({"smc_T2": 15.0}, {}),
                "T2=15+slew6": ({"smc_T2": 15.0, "cmd_slew_w": 6.0}, {}), "T2=20+slew6": ({"smc_T2": 20.0, "cmd_slew_w": 6.0}, {})}
for name, (fp, lp) in variants.items():
    fp = dict(fp); extra_cfg = {k: str(fp.pop(k)) for k in list(fp) if k.startswith("smc_")}
    base = dict(shape="v", n_followers=4, controller_type="ptsmc", obstacles="none", **extra_cfg)
    row = []
    for extra in (0.3, 0.4):
        sim.PLANTS["x"] = dict(sim.PLANTS["gazebo"], extra_delay={who: extra})
        res, rec, _ = sim.simulate(base, T=100, verbose=False,
                                   plant="x", kicks=[(40, i, 1.2)], follower_params=fp or None, leader_params=lp or None)
        w = np.array(rec["w"][i]); t = np.array(rec["t"])
        row.append(f"d={0.1+extra:.1f}s rms={res['formation']['mean_rms_late']:.3f} sat={np.mean(np.abs(w[t>60])>=1.45):3.0%}")
    res0, _, _ = sim.simulate(base, T=100, verbose=False,
                              plant="gazebo", follower_params=fp or None, leader_params=lp or None)
    print(f"{who:7s} {name:14s} nominal rms={res0['formation']['mean_rms_late']:.3f} | " + " | ".join(row), flush=True)
