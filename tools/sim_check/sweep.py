#!/usr/bin/env python3
"""Parameter sweeps on the ROS-free stand-in, for SLURM job arrays (or a local loop).

    python3 sweep.py <study> --count                  # number of jobs
    python3 sweep.py <study> --task K --ntasks M      # run jobs K, K+M, K+2M, ... (resumable)
    python3 sweep.py <study> --job J                  # run one job, print the row

Studies
  margin   heading-loop delay margin: extra delay on one robot x heading gains x controller
  converge settling vs initial lag / heading offset, NKF vs PTSMC, V/row/column (Monte-Carlo)
  robust   actuator lag, loop delay, odometry noise, obstacles x controller x shape (seeds)

Rows are appended as JSON lines to <out>/<study>/task_<K>.jsonl; finished job ids are skipped
on restart. Merge and plot with sweep_merge.py.
"""
import argparse
import itertools
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import tempfile                                      # noqa: E402
import numpy as np                                   # noqa: E402
# private temp dir per process: the launch writes the generated world to gettempdir(), and array
# tasks sharing a node would otherwise race on the same file (ParseError 'no element found')
tempfile.tempdir = tempfile.mkdtemp(prefix=f"lf_sweep_{os.getpid()}_")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

NEW_F = {"kx": 1.4, "ky": 3.0, "kth": 1.5}           # step 0i defaults
NEW_L = {"ky": 3.0, "kth": 2.0}
OLD_F = {"kx": 1.4, "ky": 4.5, "kth": 3.5}
OLD_L = {"ky": 6.5, "kth": 6.0}


# ----------------------------------------------------------------------------- job lists
def jobs_margin():
    out = []
    extras = [round(0.05 * k, 2) for k in range(0, 15)]          # +0 .. +0.70 s  -> 0.10 .. 0.80 s total
    # leader gain grid (followers at new defaults, PTSMC)
    for ky, kth in itertools.product((2.0, 3.0, 4.5, 6.5), (1.5, 2.0, 3.0, 4.5, 6.0)):
        for ex in extras:
            out.append(dict(who="leader", ctrl="ptsmc", L={"ky": ky, "kth": kth}, F=dict(NEW_F), phi2=0.15, extra=ex))
    # follower gain grid (leader at new defaults); phi2 only matters for PTSMC
    for ctrl in ("nkf", "ptsmc"):
        for ky, kth in itertools.product((3.0, 4.5), (1.0, 1.5, 2.0, 2.5, 3.5)):
            for phi2 in ((0.05,) if ctrl == "nkf" else (0.05, 0.15)):
                for ex in extras:
                    out.append(dict(who="robot_2", ctrl=ctrl, L=dict(NEW_L), F={"kx": 1.4, "ky": ky, "kth": kth},
                                    phi2=phi2, extra=ex))
    return out


def jobs_converge():
    out = []
    for ctrl, shape, lag, seed in itertools.product(("nkf", "ptsmc"), ("v", "row", "column"),
                                                    (0.2, 0.5, 1.0, 1.5, 2.0, 3.0), range(20)):
        out.append(dict(ctrl=ctrl, shape=shape, lag=lag, seed=seed))
    return out


def jobs_robust():
    out = []
    for ctrl, shape, obst, tau, delay, noise, seed in itertools.product(
            ("nkf", "ptsmc"), ("v", "row", "column"), ("none", "offset"),
            (0.04, 0.10, 0.20), (0.10, 0.20, 0.30), (0.0, 0.005, 0.01), range(3)):
        out.append(dict(ctrl=ctrl, shape=shape, obst=obst, tau=tau, delay=delay, noise=noise, seed=seed))
    return out


def jobs_ptime():
    out = []
    for ctrl, T, lag, shape, seed in itertools.product(("nkf", "ptsmc"), (4.0, 8.0, 12.0, 20.0),
                                                       (0.05, 0.10, 0.20, 0.30), ("v", "row"), range(10)):
        out.append(dict(ctrl=ctrl, T=T, lag=lag, shape=shape, seed=seed))
    return out


SURF_VARIANTS = (("heading", 0.0), ("lateral_r", 25.0), ("lateral_r", 50.0), ("lateral_r", 100.0))


def jobs_surface():
    """PTSMC heading surface: frozen s2 = e_th vs lateral-aware s2 in the reaching term."""
    out = []
    for (surf, ks), T, lag, shape, seed in itertools.product(SURF_VARIANTS, (4.0, 8.0, 12.0, 20.0), (0.1, 0.3),
                                                             ("v", "column"), range(5)):
        out.append(dict(mode="ptime", surf=surf, ks=ks, T=T, lag=lag, shape=shape, seed=seed))
    for (surf, ks), shape, delay, tau, seed in itertools.product(SURF_VARIANTS, ("v", "row", "column"), (0.1, 0.2, 0.3),
                                                                 (0.04, 0.10), range(3)):
        out.append(dict(mode="robust", surf=surf, ks=ks, shape=shape, delay=delay, tau=tau, seed=seed))
    for (surf, ks), ex in itertools.product(SURF_VARIANTS, [round(0.05 * k, 2) for k in range(15)]):
        out.append(dict(mode="margin", surf=surf, ks=ks, extra=ex))
    return out


FAULT_SCEN = {   # name -> (fault list with times relative to t_f, extra sim time after t_f)
    "F1_leader_stop": ("stop@{0}:0", 180), "F3a_rank1_stop": ("stop@{0}:1", 180),
    "F3b_last_stop": ("stop@{0}:4", 180), "F4_seq_2_1_0": ("stop@{0}:2,stop@{1}:1,stop@{2}:0", 240),
    "F5_leader_silent": ("silent@{0}:0", 180), "F7_rank1_act04": ("act@{0}:1:0.4", 180)}


def jobs_faults():
    out = []
    for scen, shape, ctrl, policy, tf in itertools.product(FAULT_SCEN, ("v", "row", "column"), ("nkf", "ptsmc"),
                                                         ("none", "succession", "hungarian"), (40.0, 70.0, 100.0, 130.0)):
        out.append(dict(scen=scen, shape=shape, ctrl=ctrl, policy=policy, tf=tf))
    return out


def jobs_faults_obs():
    """Phase 2 with the offset obstacles (frozen Phase 1 config: APF, feedforward gate on)."""
    out = []
    for scen, shape, ctrl, policy, tf in itertools.product(FAULT_SCEN, ("v", "row", "column"), ("nkf", "ptsmc"),
                                                         ("none", "succession", "hungarian"), (40.0, 100.0)):
        out.append(dict(scen=scen, shape=shape, ctrl=ctrl, policy=policy, tf=tf, obst="offset"))
    return out


def jobs_ffgate():
    out = []
    for gate, shape, n, (delay, tau), seed in itertools.product(
            ("off", "avoid"), ("v", "row", "column"), (4, 7), ((0.1, 0.04), (0.1, 0.10), (0.2, 0.04), (0.2, 0.10)), range(3)):
        out.append(dict(gate=gate, shape=shape, n=n, delay=delay, tau=tau, seed=seed))
    return out


def jobs_cbf():
    """APF vs CBF-QP (look-ahead x gamma) on offset and head-on (path) obstacles."""
    out = []
    layers = [("apf", 0.0, 0.0)] + [("cbf", la, g) for la in (0.05, 0.10, 0.15, 0.25) for g in (0.5, 1.0, 2.0)]
    for (safety, la, g), obst, ctrl, shape in itertools.product(layers, ("offset", "path"), ("nkf", "ptsmc"),
                                                                 ("v", "row", "column")):
        out.append(dict(safety=safety, lookahead=la, gamma=g, obst=obst, ctrl=ctrl, shape=shape))
    return out


def jobs_safety3():
    """Paper B core: APF vs CBF-QP vs BaS, NKF and PTSMC, offset and head-on obstacles."""
    out = []
    for safety, obst, ctrl, shape, n in itertools.product(("apf", "cbf", "bas"), ("offset", "path"), ("nkf", "ptsmc"),
                                                         ("v", "row", "column"), (4, 7)):
        out.append(dict(safety=safety, obst=obst, ctrl=ctrl, shape=shape, n=n))
    return out


STUDIES = {"margin": jobs_margin, "converge": jobs_converge, "robust": jobs_robust, "ptime": jobs_ptime,
           "ptime_ideal": jobs_ptime, "surface": jobs_surface, "faults": jobs_faults,
           "ffgate": jobs_ffgate, "cbf": jobs_cbf,
           "safety3": jobs_safety3, "safety3b": jobs_safety3,
           "faults_obs": jobs_faults_obs}
UNLIMITED = {"cmd_slew_v": 1e6, "cmd_slew_w": 1e6}           # no command rate limits


def conv_time(t, e, tol, t_from=0.0):
    """Last time |e - e_ss| exceeded tol (e_ss = mean of the last 30 s) -> convergence time."""
    e_ss = float(np.mean(e[t >= t[-1] - 30.0]))
    bad = np.nonzero((np.abs(e - e_ss) > tol) & (t >= t_from))[0]
    return (float(t[bad[-1]]) if len(bad) else float(t_from)), e_ss


# ----------------------------------------------------------------------------- one job
def summarize(res, rec, ids, t_late):
    t = np.asarray(rec["t"])
    late = t >= t_late
    w_all = {i: np.asarray(rec["w"][i]) for i in rec["w"]}
    sat = {str(i): float(np.mean(np.abs(w[late]) >= 1.45)) for i, w in w_all.items()}
    errs = {i: np.asarray(rec["err"][i]) for i in ids}
    rms = {str(i): float(np.sqrt(np.mean(e[late] ** 2))) for i, e in errs.items()}
    st = [res["followers"][i]["settling_s"] for i in ids]
    f = res["formation"]
    return dict(rms_mean=float(np.mean(list(rms.values()))), rms_max=max(rms.values()), rms=rms,
                sat_max=max(sat.values()), sat=sat,
                settled=all(s is not None for s in st),
                settle_max=(max(st) if all(s is not None for s in st) else None),
                min_sep=f["min_inter_robot_m"], min_clear=f["min_obstacle_clearance_m"])


def run_job(study, jid, job):
    import sim
    t0 = time.time()
    if study == "margin":
        i = 0 if job["who"] == "leader" else int(job["who"].split("_")[1])
        sim.PLANTS["sweep"] = dict(sim.PLANTS["gazebo"], extra_delay={job["who"]: job["extra"]})
        cfg = dict(shape="v", n_followers=4, controller_type=job["ctrl"], obstacles="none",
                   smc_phi2=str(job["phi2"]), kx=str(job["F"]["kx"]), ky=str(job["F"]["ky"]), kth=str(job["F"]["kth"]),
                   leader_ky=str(job["L"]["ky"]), leader_kth=str(job["L"]["kth"]))
        res, rec, _ = sim.simulate(cfg, T=120, verbose=False, plant="sweep", kicks=[(40, i, 1.2)])
        out = summarize(res, rec, sorted(res["followers"]), t_late=70)
        w = np.asarray(rec["w"][i]); t = np.asarray(rec["t"])
        out["sat_target"] = float(np.mean(np.abs(w[t >= 70]) >= 1.45))
        out["total_delay"] = round(0.10 + job["extra"], 3)
    elif study == "converge":
        rng = np.random.default_rng(1000 + job["seed"])
        n = 4
        kicks = [(0.05, k, float(rng.uniform(-0.6, 0.6))) for k in range(1, n + 1)]
        cfg = dict(shape=job["shape"], n_followers=n, controller_type=job["ctrl"], obstacles="none",
                   spawn_lag=str(job["lag"]), seed=str(job["seed"]))
        res, rec, _ = sim.simulate(cfg, T=300, verbose=False, plant="gazebo", kicks=kicks, seed=job["seed"])
        out = summarize(res, rec, sorted(res["followers"]), t_late=200)
        e0 = [float(np.asarray(rec["err"][k])[min(20, len(rec["err"][k]) - 1)]) for k in sorted(res["followers"])]
        out["e0_max"] = max(e0)
        out["settle"] = {str(k): res["followers"][k]["settling_s"] for k in res["followers"]}
    elif study in ("ptime", "ptime_ideal"):
        # predefined-time check: small initial errors (unsaturated), T1 = T2 = T
        rng = np.random.default_rng(2000 + job["seed"])
        n = 4
        kicks = [(0.05, k, float(rng.uniform(-0.15, 0.15))) for k in range(1, n + 1)]
        cfg = dict(shape=job["shape"], n_followers=n, controller_type=job["ctrl"], obstacles="none",
                   spawn_lag=str(job["lag"]), spawn_jitter="0.0", seed=str(job["seed"]),
                   smc_T1=str(job["T"]), smc_T2=str(job["T"]))
        if study == "ptime_ideal":       # no delay, no lag, no saturation, no rate limits: the theory's setting
            cfg.update(vmax="10.0", wmax="50.0")
            res, rec, _ = sim.simulate(cfg, T=120, verbose=False, plant="ideal", kicks=kicks, seed=job["seed"],
                                       follower_params=dict(UNLIMITED), leader_params=dict(UNLIMITED))
        else:
            res, rec, _ = sim.simulate(cfg, T=120, verbose=False, plant="gazebo", kicks=kicks, seed=job["seed"])
        t = np.asarray(rec["t"]); ids = sorted(res["followers"])
        out = summarize(res, rec, ids, t_late=90)
        tc, e0, ess = {}, {}, {}
        for k in ids:
            e = np.asarray(rec["err"][k])
            e0[str(k)] = float(np.max(e[(t >= 0.2) & (t <= 1.0)]))
            tc[str(k)], ess[str(k)] = conv_time(t, e, tol=0.03, t_from=0.2)
        out.update(t_conv=tc, e0=e0, e_ss=ess, t_conv_max=max(tc.values()), e0_max=max(e0.values()))
    elif study == "surface":
        sv = dict(smc_surface=job["surf"], smc_ks=str(job["ks"]))
        if job["mode"] == "ptime":
            rng = np.random.default_rng(2000 + job["seed"])
            kicks = [(0.05, k, float(rng.uniform(-0.15, 0.15))) for k in range(1, 5)]
            cfg = dict(shape=job["shape"], n_followers=4, controller_type="ptsmc", obstacles="none",
                       spawn_lag=str(job["lag"]), spawn_jitter="0.0", seed=str(job["seed"]),
                       smc_T1=str(job["T"]), smc_T2=str(job["T"]), **sv)
            res, rec, _ = sim.simulate(cfg, T=120, verbose=False, plant="gazebo", kicks=kicks, seed=job["seed"])
            t = np.asarray(rec["t"]); ids = sorted(res["followers"])
            out = summarize(res, rec, ids, t_late=90)
            tc = [conv_time(t, np.asarray(rec["err"][k]), tol=0.03, t_from=0.2)[0] for k in ids]
            out.update(t_conv_max=max(tc))
        elif job["mode"] == "robust":
            sim.PLANTS["sweep"] = dict(sim.PLANTS["gazebo"], tau=job["tau"], delay=job["delay"])
            cfg = dict(shape=job["shape"], n_followers=4, controller_type="ptsmc", obstacles="offset",
                       seed=str(job["seed"]), **sv)
            res, rec, _ = sim.simulate(cfg, T=300, verbose=False, plant="sweep", seed=job["seed"])
            out = summarize(res, rec, sorted(res["followers"]), t_late=60)
        else:
            sim.PLANTS["sweep"] = dict(sim.PLANTS["gazebo"], extra_delay={"robot_2": job["extra"]})
            cfg = dict(shape="v", n_followers=4, controller_type="ptsmc", obstacles="none", **sv)
            res, rec, _ = sim.simulate(cfg, T=120, verbose=False, plant="sweep", kicks=[(40, 2, 1.2)])
            out = summarize(res, rec, sorted(res["followers"]), t_late=70)
            w = np.asarray(rec["w"][2]); t = np.asarray(rec["t"])
            out["sat_target"] = float(np.mean(np.abs(w[t >= 70]) >= 1.45))
            out["total_delay"] = round(0.10 + job["extra"], 3)
    elif study in ("faults", "faults_obs"):
        import sim_faults
        spec, extra_t = FAULT_SCEN[job["scen"]]
        tf = job["tf"]
        faults = spec.format(tf, tf + 50, tf + 100)
        m, fm, _ = sim_faults.run(dict(shape=job["shape"], n_followers=4, controller_type=job["ctrl"],
                                       obstacles=job.get("obst", "none")),
                                  faults, policy=job["policy"], T=tf + extra_t)
        out = {k: v for k, v in m.items() if k not in ("events", "policy")}
        out["events"] = [[e[0], e[1], e[2]] for e in m["events"]]
    elif study == "ffgate":
        sim.PLANTS["sweep"] = dict(sim.PLANTS["gazebo"], tau=job["tau"], delay=job["delay"])
        cfg = dict(shape=job["shape"], n_followers=job["n"], controller_type="ptsmc", obstacles="offset",
                   seed=str(job["seed"]), ff_gate=job["gate"])
        res, rec, _ = sim.simulate(cfg, T=300, verbose=False, plant="sweep", seed=job["seed"])
        out = summarize(res, rec, sorted(res["followers"]), t_late=60)
        out["tv_w"] = float(np.mean([np.sum(np.abs(np.diff(np.asarray(rec["w"][i])))) / 300.0 for i in rec["w"]]))
    elif study == "cbf":
        cfg = dict(shape=job["shape"], n_followers=4, controller_type=job["ctrl"], obstacles=job["obst"],
                   safety=job["safety"])
        extra = {"cbf_lookahead": job["lookahead"], "cbf_gamma": job["gamma"]} if job["safety"] == "cbf" else None
        res, rec, _ = sim.simulate(cfg, T=300, verbose=False, plant="gazebo", leader_params=extra, follower_params=extra)
        out = summarize(res, rec, sorted(res["followers"]), t_late=60)
        L = np.asarray(rec["pose"][0])
        out["leader_path_m"] = float(np.sum(np.hypot(np.diff(L[:, 0]), np.diff(L[:, 1]))))
        out["tv_w"] = float(np.mean([np.sum(np.abs(np.diff(np.asarray(rec["w"][i])))) / 300.0 for i in rec["w"]]))
    elif study in ("safety3", "safety3b"):
        cfg = dict(shape=job["shape"], n_followers=job["n"], controller_type=job["ctrl"], obstacles=job["obst"],
                   safety=job["safety"])
        extra = {"cbf_lookahead": 0.10, "cbf_gamma": 1.0} if job["safety"] == "cbf" else None
        res, rec, _ = sim.simulate(cfg, T=300, verbose=False, plant="gazebo", leader_params=extra, follower_params=extra)
        out = summarize(res, rec, sorted(res["followers"]), t_late=60)
        L = np.asarray(rec["pose"][0])
        out["leader_path_m"] = float(np.sum(np.hypot(np.diff(L[:, 0]), np.diff(L[:, 1]))))
        out["tv_w"] = float(np.mean([np.sum(np.abs(np.diff(np.asarray(rec["w"][i])))) / 300.0 for i in rec["w"]]))
        # stuck = the leader covered < 80 % of its 30 m path, or some follower ends > 1 m from its
        # station (mean error of the last 10 s). Path length alone mis-flags robots on inner lanes.
        t_ = np.asarray(rec["t"])
        e_end = {i: float(np.nanmean(np.asarray(rec["err"][i])[t_ >= t_[-1] - 10.0])) for i in rec["err"]}
        out["err_end_max"] = max(e_end.values()) if e_end else 0.0
        out["stuck_any"] = bool(out["leader_path_m"] < 0.8 * 30.0 or out["err_end_max"] > 1.0)
        out["w_sat_all"] = float(np.mean([np.mean(np.abs(np.asarray(rec["w"][i])) >= 1.45) for i in rec["w"]]))
    elif study == "robust":
        sim.PLANTS["sweep"] = dict(sim.PLANTS["gazebo"], tau=job["tau"], delay=job["delay"])
        cfg = dict(shape=job["shape"], n_followers=4, controller_type=job["ctrl"], obstacles=job["obst"],
                   seed=str(job["seed"]))
        res, rec, _ = sim.simulate(cfg, T=300, verbose=False, plant="sweep",
                                   noise=(job["noise"], job["noise"]), seed=job["seed"])
        out = summarize(res, rec, sorted(res["followers"]), t_late=60)
    else:
        raise ValueError(study)
    return dict(id=jid, study=study, **job, **out, wall_s=round(time.time() - t0, 1))


# ----------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=sorted(STUDIES))
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--job", type=int)
    ap.add_argument("--task", type=int)
    ap.add_argument("--ntasks", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(HERE, "sweeps"))
    a = ap.parse_args()
    jobs = STUDIES[a.study]()
    if a.count:
        print(len(jobs)); return
    if a.job is not None:
        print(json.dumps(run_job(a.study, a.job, jobs[a.job]))); return
    task = a.task if a.task is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    ntasks = a.ntasks
    os.makedirs(os.path.join(a.out, a.study), exist_ok=True)
    path = os.path.join(a.out, a.study, f"task_{task:04d}.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
                if "error" not in r:                 # failed jobs are retried on resubmit
                    done.add(r["id"])
            except Exception:
                pass
    mine = [j for j in range(task, len(jobs), ntasks) if j not in done]
    print(f"[sweep] {a.study} task {task}/{ntasks}: {len(mine)} jobs to run ({len(done)} already done)", flush=True)
    for j in mine:
        try:
            row = run_job(a.study, j, jobs[j])
        except Exception as e:                      # record and continue
            row = dict(id=j, study=a.study, **jobs[j], error=repr(e))
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[sweep] job {j} done ({row.get('wall_s', '?')} s)", flush=True)


if __name__ == "__main__":
    main()
