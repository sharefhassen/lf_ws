import json, sys, sim
rows = []
for obst in ("none", "path"):
    for shape in ("v", "row", "column"):
        for n in (1, 2, 3, 4, 5, 6, 7):
            for ct in ("nkf", "ptsmc"):
                res, _, _ = sim.simulate({"shape": shape, "n_followers": n, "controller_type": ct,
                                          "obstacles": obst}, T=300, verbose=False)
                f = res["formation"]
                worst_settle = max((x["settling_s"] or 999) for x in res["followers"].values())
                rows.append(dict(obst=obst, shape=shape, N=n, ctrl=ct, rms=f["mean_rms_late"],
                                 settled=f["all_settled"], settle=worst_settle,
                                 stopped=max(x["stopped_frac"] for x in res["followers"].values()),
                                 sep=f["min_inter_robot_m"], clear=f["min_obstacle_clearance_m"]))
                r = rows[-1]
                print(f"{obst:5s} {shape:6s} N={n} {ct:5s} rms={r['rms']:.3f} settled={r['settled']} "
                      f"t_s={r['settle']:5} stopped={r['stopped']:.2f} sep={r['sep']:.2f} clear={r['clear']}", flush=True)
json.dump(rows, open("matrix.json", "w"), indent=1)
