#!/usr/bin/env python3
"""Merge sweep.py output and make the summary tables / figures.

    python3 sweep_merge.py <sweeps_dir> [margin converge robust]

Writes <sweeps_dir>/<study>/<study>.csv, summary_<study>.md and fig_*.png/pdf.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402

STYLE = {"nkf": dict(color="#257de0", marker="o", ls="-"), "ptsmc": dict(color="#f47230", marker="s", ls="--")}
NAME = {"nkf": "NKF", "ptsmc": "PTSMC"}
SAT_FAIL = 0.05                          # robot at |w| limit > 5 % of the late window = limit cycle


def load(d, study):
    rows = []
    for p in sorted(glob.glob(os.path.join(d, study, "task_*.jsonl"))):
        for line in open(p):
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    if not rows:
        return None
    df = pd.DataFrame(rows)
    if "error" in df.columns:                # keep a successful retry over an earlier failure
        df = df.sort_values("error", na_position="last", key=lambda c: c.isna())
    df = df.drop_duplicates("id", keep="last").sort_values("id")
    flat = df.drop(columns=[c for c in ("rms", "sat", "settle", "L", "F", "t_conv", "e0", "e_ss", "events") if c in df.columns])
    for c in ("L", "F"):
        if c in df.columns:
            flat[f"{c}_ky"] = df[c].map(lambda g: g["ky"]); flat[f"{c}_kth"] = df[c].map(lambda g: g["kth"])
    flat.to_csv(os.path.join(d, study, f"{study}.csv"), index=False)
    return flat


def save(fig, d, study, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(d, study, f"{name}.{ext}"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def critical_delay(g):
    """Largest total delay with no limit cycle, scanning upward (first failure stops the scan)."""
    g = g.sort_values("total_delay")
    ok = None
    for _, r in g.iterrows():
        if r["sat_target"] > SAT_FAIL:
            break
        ok = r["total_delay"]
    return ok


def margin(d, df):
    md = ["# Delay margin (stand-in; kick 1.2 rad at t = 40 s; fail = target robot at |w| limit > 5 %)\n"]
    lead = df[df.who == "leader"]
    if len(lead):
        tab = lead.groupby(["L_ky", "L_kth"]).apply(critical_delay, include_groups=False).unstack("L_kth")
        md += ["## Leader: largest stable total delay [s] (rows ky, columns kth)\n", tab.to_markdown(), "\n"]
        fig, ax = plt.subplots(figsize=(5.2, 3.8))
        im = ax.imshow(tab.values.astype(float), origin="lower", cmap="Blues", vmin=0.1, vmax=0.8, aspect="auto")
        ax.set_xticks(range(len(tab.columns)), [f"{c:g}" for c in tab.columns])
        ax.set_yticks(range(len(tab.index)), [f"{c:g}" for c in tab.index])
        for (yi, xi), v in np.ndenumerate(tab.values.astype(float)):
            ax.text(xi, yi, "–" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if (not np.isnan(v) and v > 0.5) else "#222222")
        for (ky, kth, lab) in ((6.5, 6.0, "old"), (3.0, 2.0, "new")):
            if ky in tab.index and kth in tab.columns:
                ax.add_patch(plt.Rectangle((list(tab.columns).index(kth) - 0.5, list(tab.index).index(ky) - 0.5),
                                           1, 1, fill=False, lw=2, ec="#d00000"))
                ax.text(list(tab.columns).index(kth), list(tab.index).index(ky) + 0.32, lab, ha="center",
                        fontsize=7, color="#d00000")
        ax.set_xlabel(r"leader $k_\theta$"); ax.set_ylabel(r"leader $k_y$")
        fig.colorbar(im, ax=ax, label="largest stable loop delay [s]")
        ax.set_title("Leader heading-loop delay margin", fontsize=10, loc="left")
        save(fig, d, "margin", "fig_margin_leader")
    fol = df[df.who != "leader"]
    if len(fol):
        crit = fol.groupby(["ctrl", "F_ky", "F_kth", "phi2"]).apply(critical_delay, include_groups=False).rename("max_stable_delay_s").reset_index()
        md += ["## Follower 2: largest stable total delay [s]\n", crit.to_markdown(index=False), "\n"]
        fig, ax = plt.subplots(figsize=(5.6, 3.6))
        for (ctrl, ky, phi2), g in crit.groupby(["ctrl", "F_ky", "phi2"]):
            st = dict(STYLE[ctrl]); st["alpha"] = 1.0 if ky == 3.0 else 0.45
            lab = f"{NAME[ctrl]}  ky={ky:g}" + (f"  φ₂={phi2:g}" if ctrl == "ptsmc" else "")
            ax.plot(g.F_kth, g.max_stable_delay_s, label=lab, lw=1.5, ms=5, **st)
        ax.axhline(0.10, color="#888888", ls=":", lw=1); ax.text(ax.get_xlim()[0], 0.105, " measured Gazebo delay", fontsize=7, color="#666666")
        ax.set_xlabel(r"follower $k_\theta$"); ax.set_ylabel("largest stable loop delay [s]")
        ax.set_ylim(0, 0.85); ax.grid(alpha=0.25, lw=0.5); ax.legend(fontsize=7, frameon=False)
        ax.set_title("Follower heading-loop delay margin", fontsize=10, loc="left")
        save(fig, d, "margin", "fig_margin_follower")
    return md


def converge(d, df):
    md = ["# Convergence vs initial error (stand-in, Gazebo plant, N = 4, 20 seeds per point)\n"]
    df = df.copy(); df["failed"] = (~df.settled.astype(bool)) | (df.sat_max > SAT_FAIL)
    tab = df.groupby(["shape", "ctrl", "lag"]).agg(settled_frac=("settled", "mean"), fail_frac=("failed", "mean"),
                                                   settle_med=("settle_max", "median"), settle_p90=("settle_max", lambda s: s.quantile(0.9)),
                                                   settle_max=("settle_max", "max"), rms_late_med=("rms_mean", "median")).reset_index()
    md += [tab.to_markdown(index=False, floatfmt=".3g"), "\n"]
    shapes = list(dict.fromkeys(df["shape"]))
    fig, axes = plt.subplots(1, len(shapes), figsize=(4.0 * len(shapes), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, sh in zip(axes, shapes):
        for ctrl in ("nkf", "ptsmc"):
            g = df[(df["shape"] == sh) & (df.ctrl == ctrl) & df.settled.astype(bool)]
            ax.scatter(g.e0_max, g.settle_max, s=10, alpha=0.45, color=STYLE[ctrl]["color"], marker=STYLE[ctrl]["marker"],
                       label=NAME[ctrl], edgecolors="none")
        ax.set_xlabel("initial formation error, worst follower [m]"); ax.set_title(sh, fontsize=10, loc="left")
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("settling time, worst follower [s]"); axes[0].legend(fontsize=8, frameon=False)
    save(fig, d, "converge", "fig_settling_vs_e0")
    return md


def robust(d, df):
    md = ["# Robustness (stand-in, N = 4, 3 seeds per cell; fail = not settled or limit cycle)\n"]
    df = df.copy(); df["failed"] = (~df.settled.astype(bool)) | (df.sat_max > SAT_FAIL)
    for obst in df.obst.unique():
        g = df[df.obst == obst]
        tab = g.pivot_table(index=["tau", "delay", "noise"], columns="ctrl", values=["rms_mean", "failed"],
                            aggfunc={"rms_mean": "median", "failed": "mean"})
        md += [f"## obstacles = {obst}: median RMS [m] and failure fraction (all shapes)\n", tab.to_markdown(floatfmt=".3g"), "\n"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, obst in zip(axes, ("none", "offset")):
        g = df[(df.obst == obst) & (df.noise == 0.0)]
        for ctrl in ("nkf", "ptsmc"):
            for tau, alpha in zip((0.04, 0.10, 0.20), (1.0, 0.65, 0.35)):
                h = g[(g.ctrl == ctrl) & (g.tau == tau)].groupby("delay").rms_mean.median()
                ax.plot(h.index, h.values, alpha=alpha, lw=1.5, ms=5, label=f"{NAME[ctrl]} τ={tau:g}", **STYLE[ctrl])
        ax.set_yscale("log"); ax.set_xlabel("actuator delay [s]"); ax.set_title(f"obstacles: {obst}", fontsize=10, loc="left")
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("late RMS formation error [m] (median)"); axes[1].legend(fontsize=7, frameon=False, ncol=2)
    save(fig, d, "robust", "fig_robust_delay_tau")
    return md


def ptime(d, df):
    md = ["# Predefined-time check (stand-in, Gazebo plant, small initial errors, T1 = T2 = T, 10 seeds)\n",
          "t_conv = last time |e - e_ss| > 0.03 m (worst follower); bound for PTSMC: t_conv <= T\n"]
    tab = df.groupby(["shape", "ctrl", "T", "lag"]).agg(e0=("e0_max", "median"), t_conv_med=("t_conv_max", "median"),
                                                        t_conv_max=("t_conv_max", "max"), rms_late=("rms_mean", "median")).reset_index()
    tab["within_T"] = tab.t_conv_max <= tab["T"]
    md += [tab.to_markdown(index=False, floatfmt=".3g"), "\n"]
    shapes = list(dict.fromkeys(df["shape"]))
    fig, axes = plt.subplots(1, len(shapes), figsize=(4.4 * len(shapes), 3.5), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, sh in zip(axes, shapes):
        for ctrl in ("nkf", "ptsmc"):
            g = df[(df["shape"] == sh) & (df.ctrl == ctrl)].groupby("T").t_conv_max
            med, hi = g.median(), g.max()
            ax.plot(med.index, med.values, label=f"{NAME[ctrl]} median", lw=1.5, ms=5, **STYLE[ctrl])
            ax.fill_between(med.index, g.min().values, hi.values, color=STYLE[ctrl]["color"], alpha=0.15, lw=0)
        Ts = sorted(df["T"].unique()); ax.plot(Ts, Ts, color="#888888", ls=":", lw=1, label="t = T (bound)")
        ax.set_xlabel("PTSMC predefined time T₁ = T₂ = T [s]"); ax.set_title(sh, fontsize=10, loc="left")
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("convergence time, worst follower [s]"); axes[0].legend(fontsize=7, frameon=False)
    save(fig, d, df["study"].iloc[0], "fig_ptime")
    return md


def surface(d, df):
    df = df.copy(); df["variant"] = df.surf + df.ks.map(lambda k: "" if k == 0 else f" ks={k:g}")
    md = ["# PTSMC heading surface: s2 = e_th (frozen) vs lateral-aware s2 in the reaching term\n"]
    p = df[df["mode"] == "ptime"]
    tab = p.pivot_table(index=["shape", "T"], columns="variant", values="t_conv_max", aggfunc="max")
    md += ["## Worst convergence time [s] (small initial errors, Gazebo plant; bound = T)\n", tab.to_markdown(floatfmt=".1f"), "\n"]
    r = df[df["mode"] == "robust"].copy(); r["failed"] = (~r.settled.astype(bool)) | (r.sat_max > SAT_FAIL)
    tab = r.pivot_table(index=["delay", "tau"], columns="variant", values=["rms_mean", "failed"],
                        aggfunc={"rms_mean": "median", "failed": "mean"})
    md += ["## Offset obstacles: median RMS [m] and failure fraction (V/row/column, 3 seeds)\n", tab.to_markdown(floatfmt=".3g"), "\n"]
    m = df[df["mode"] == "margin"]
    crit = m.groupby("variant").apply(critical_delay, include_groups=False).rename("max_stable_delay_s")
    md += ["## Follower 2 largest stable loop delay [s]\n", crit.to_frame().to_markdown(), "\n"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    cols = {"heading": "#257de0", "lateral_r ks=25": "#f6a26b", "lateral_r ks=50": "#f47230", "lateral_r ks=100": "#a8461a"}
    for ax, sh in zip(axes, ("v", "column")):
        for v, g in p[p["shape"] == sh].groupby("variant"):
            h = g.groupby("T").t_conv_max.max()
            ax.plot(h.index, h.values, marker="o", ms=4, lw=1.5, color=cols.get(v, "#555555"), label=v)
        Ts = sorted(p["T"].unique()); ax.plot(Ts, Ts, ls=":", color="#888888", lw=1, label="t = T")
        ax.set_xlabel("T₁ = T₂ = T [s]"); ax.set_title(sh, fontsize=10, loc="left"); ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("worst convergence time [s]"); axes[0].legend(fontsize=7, frameon=False)
    save(fig, d, "surface", "fig_surface_ptime")
    return md


def faults(d, df):
    df = df.copy()
    obs = "offset obstacles, APF" if "obst" in df.columns else "no obstacles"
    md = [f"# Phase 2 failure handling (stand-in, N = 4, {obs}, {df.tf.nunique()} fault times per cell)\n",
          "mission_ok = a live leader moves at >= 80 % of path speed and the formation RMS of the last 60 s < 0.20 m\n"]
    agg = df.groupby(["scen", "policy", "ctrl"]).agg(
        mission_ok=("mission_ok", "mean"), recovery_med=("recovery_s", "median"), peak_med=("peak_err_after_fault_m", "median"),
        min_sep=("min_sep_after_fault_m", "min"), collisions=("collision", "sum"), rms60_med=("rms_last60_m", "median")).reset_index()
    md += ["## All shapes\n", agg.to_markdown(index=False, floatfmt=".3g"), "\n"]
    by_shape = df.pivot_table(index=["scen", "policy"], columns="shape", values="mission_ok", aggfunc="mean")
    md += ["## Mission success rate by shape (both laws)\n", by_shape.to_markdown(floatfmt=".2f"), "\n"]
    lat = df.explode("detect_latency_s").dropna(subset=["detect_latency_s"])
    md += ["## Detection latency [s]\n", lat.groupby("scen").detect_latency_s.agg(["min", "median", "max"]).to_markdown(floatfmt=".2f"), "\n"]
    return md


def ffgate(d, df):
    df = df.copy(); df["failed"] = (~df.settled.astype(bool)) | (df.sat_max > SAT_FAIL)
    md = ["# PTSMC feedforward gating with offset obstacles (stand-in, 3 seeds)\n"]
    for idx in (["delay", "tau"], ["shape", "n"]):
        tab = df.pivot_table(index=idx, columns="gate", values=["rms_mean", "failed", "min_sep", "tv_w"],
                             aggfunc={"rms_mean": "median", "failed": "mean", "min_sep": "min", "tv_w": "median"})
        md += [f"## by {' / '.join(idx)}\n", tab.to_markdown(floatfmt=".3g"), "\n"]
    return md


def cbf(d, df):
    df = df.copy()
    df["layer"] = df.apply(lambda r: "APF" if r.safety == "apf" else f"CBF l={r.lookahead:g} g={r.gamma:g}", axis=1)
    df["stuck"] = df.leader_path_m < 0.8 * 0.10 * 300          # leader covered < 80 % of its path
    md = ["# APF vs CBF-QP (stand-in, N = 4, Gazebo plant; leader path 30 m if never blocked)\n"]
    for obst in ("offset", "path"):
        g = df[df.obst == obst].groupby(["layer", "ctrl"]).agg(
            rms_med=("rms_mean", "median"), clear_min=("min_clear", "min"), sep_min=("min_sep", "min"),
            leader_path_med=("leader_path_m", "median"), stuck=("stuck", "sum"), tv_w=("tv_w", "median")).reset_index()
        md += [f"## obstacles = {obst}\n", g.to_markdown(index=False, floatfmt=".3g"), "\n"]
    return md


def safety3(d, df):
    df = df.copy()
    md = ["# Paper B core: APF vs CBF-QP vs BaS (stand-in, Gazebo plant; full path = 30 m)\n",
          "stuck = leader covered < 80 % of its 30 m path, or a follower ends > 1 m from its station\n"]
    for obst in ("offset", "path"):
        g = df[df.obst == obst].groupby(["safety", "ctrl"]).agg(
            rms_med=("rms_mean", "median"), rms_max=("rms_mean", "max"), clear_min=("min_clear", "min"),
            sep_min=("min_sep", "min"), leader_path_med=("leader_path_m", "median"), stuck=("stuck_any", "sum"),
            runs=("stuck_any", "size"), tv_w=("tv_w", "median"),
            **({"w_sat": ("w_sat_all", "median")} if "w_sat_all" in df.columns else {})).reset_index()
        md += [f"## obstacles = {obst}\n", g.to_markdown(index=False, floatfmt=".3g"), "\n"]
    t = df.pivot_table(index=["obst", "shape", "n"], columns="safety", values="rms_mean", aggfunc="median")
    md += ["## median RMS by shape / N (both laws)\n", t.to_markdown(floatfmt=".3g"), "\n"]
    return md


def main():
    d = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "sweeps")
    studies = sys.argv[2:] or ["margin", "converge", "robust", "ptime", "ptime_ideal", "surface", "faults", "ffgate", "cbf", "safety3", "safety3b", "faults_obs"]
    for st in studies:
        df = load(d, st)
        if df is None:
            print(f"[merge] {st}: no rows"); continue
        n_err = int(df["error"].notna().sum()) if "error" in df.columns else 0
        if n_err:
            print(f"[merge] {st}: {n_err} jobs raised errors (see 'error' column)")
            df = df[df["error"].isna()]
        md = {"margin": margin, "converge": converge, "robust": robust, "ptime": ptime, "ptime_ideal": ptime, "surface": surface, "faults": faults, "ffgate": ffgate, "cbf": cbf, "safety3": safety3, "safety3b": safety3, "faults_obs": faults}[st](d, df)
        open(os.path.join(d, st, f"summary_{st}.md"), "w").write("\n".join(md))
        print(f"[merge] {st}: {len(df)} rows -> {os.path.join(d, st)}")


if __name__ == "__main__":
    main()
