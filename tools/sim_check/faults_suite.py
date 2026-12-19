import sim_faults as S
from multiprocessing import Pool
SCEN = {"F1 leader stop": ("stop@60:0", 240), "F3a rank-1 stop": ("stop@60:1", 240), "F3b last-rank stop": ("stop@60:4", 240),
        "F4 sequential 2>1>0": ("stop@60:2,stop@110:1,stop@160:0", 300), "F5 leader silent": ("silent@60:0", 240),
        "F7 rank-1 actuator 0.4": ("act@60:1:0.4", 240)}
def run(a):
    name, ctrl, pol, shape = a
    faults, T = SCEN[name]
    m, fm, _ = S.run(dict(shape=shape, n_followers=4, controller_type=ctrl, obstacles="none"), faults, policy=pol, T=T)
    return (f"{shape:6s} {name:24s} {ctrl:5s} {pol:10s} det={m['detect_latency_s']} undet={m['undetected']} "
            f"peak={m.get('peak_err_after_fault_m')} rec={m.get('recovery_s')} minsep={m.get('min_sep_after_fault_m')} "
            f"coll={m.get('collision')} rms60={m['rms_last60_m']}")
jobs = [(n, c, p, "v") for n in SCEN for c in ("nkf", "ptsmc") for p in ("none", "succession", "hungarian")]
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1: jobs = [(n, c, p, sys.argv[1]) for n, c, p, _ in jobs]
    with Pool(2) as pool:
        for l in pool.imap(run, jobs): print(l, flush=True)
