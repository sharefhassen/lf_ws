import sim, numpy as np
cases = [("v",7,"ptsmc","none","leader"),("v",5,"nkf","offset","leader"),("v",4,"ptsmc","none","robot_2"),("v",4,"nkf","none","robot_2")]
for shape,n,ct,obst,who in cases:
    for plant in ("gazebo", f"gazebo_lag07_{who}"):
        res, rec, _ = sim.simulate({"shape":shape,"n_followers":n,"controller_type":ct,"obstacles":obst}, T=150, verbose=False, plant=plant)
        i = 0 if who=="leader" else int(who.split("_")[1])
        w = np.array(rec["w"][i]); t = np.array(rec["t"])
        sat = np.mean(np.abs(w[t>20]) >= 1.45)
        print(f"{shape} N{n} {ct:5s} {obst:6s} {plant:22s} rms={res['formation']['mean_rms_late']:.3f}  {who} |w|>=1.45: {sat:5.1%}  sep={res['formation']['min_inter_robot_m']:.2f}", flush=True)
