import sim, numpy as np, sys
who = sys.argv[1]; cfg = dict(shape="v", n_followers=4, controller_type=sys.argv[2], obstacles="none")
i = 0 if who == "leader" else int(who.split("_")[1])
for extra in (0.1, 0.2, 0.3, 0.4, 0.5):
    sim.PLANTS["x"] = dict(sim.PLANTS["gazebo"], extra_delay={who: extra})
    out = []
    for kick in (None, [(40, i, 1.2)]):
        res, rec, _ = sim.simulate(cfg, T=100, verbose=False, plant="x", kicks=kick)
        w = np.array(rec["w"][i]); t = np.array(rec["t"])
        out.append(f"{'kick' if kick else 'calm'}: rms={res['formation']['mean_rms_late']:.3f} sat={np.mean(np.abs(w[t>60])>=1.45):4.0%}")
    print(f"{who} {sys.argv[2]} total delay {0.1+extra:.1f}s | " + " | ".join(out), flush=True)
