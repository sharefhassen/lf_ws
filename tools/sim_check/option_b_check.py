"""Compare frozen law (heading_ref=parent, twist=estimate) with option (b)
(heading_ref=velocity, twist=cmd) on the Phase 1 benchmark, in the stand-in."""
import sim
MODES = {"a_frozen": {"heading_ref": "parent", "twist_source": "estimate"},
         "b_velocity": {"heading_ref": "velocity", "twist_source": "estimate"}}
for scen in ("none", "lag", "path"):
    for shape in ("v", "row", "column"):
        for n in (1, 4, 7):
            line = f"{scen:4s} {shape:6s} N={n}"
            for mode, kw in MODES.items():
                for ct in ("nkf", "ptsmc"):
                    o = {"shape": shape, "n_followers": n, "controller_type": ct, **kw}
                    o.update({"obstacles": "none", "spawn_lag": 0.8} if scen == "lag" else {"obstacles": scen})
                    r, _, _ = sim.simulate(o, T=300, verbose=False)
                    f = r["formation"]
                    ts = [x["settling_s"] for x in r["followers"].values()]
                    st = "-" if None in ts else f"{max(ts):.0f}s"
                    line += f" | {mode[0]}/{ct}: {f['mean_rms_late']:.3f} {st:>4} sep={f['min_inter_robot_m']:.2f}"
            print(line, flush=True)
