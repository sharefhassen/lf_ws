"""A/B test: theta_d = parent heading (frozen) vs theta_d = station-velocity heading.
Patches the controller classes in memory only; the package files are not modified."""
import inspect, textwrap, sys, json
import sim
from lf_leader_ctrl.controllers import nkf_controller, ptsmc_controller

NEW = ("thd = wrap_to_pi(lth + math.atan2(-d * state['leader_w'], "
       "state['leader_v'] - side * L * state['leader_w'])) "
       "if math.hypot(state['leader_v'] - side * L * state['leader_w'], d * state['leader_w']) > 0.03 else lth")

def patch(mod, cls_name):
    cls = getattr(mod, cls_name)
    src = textwrap.dedent(inspect.getsource(cls.compute_control))
    assert src.count("thd = lth") == 1, cls_name
    src = src.replace("thd = lth", NEW)
    ns = {}
    exec(src, mod.__dict__, ns)
    cls._orig = cls.compute_control
    cls.compute_control = ns["compute_control"]

def unpatch(mod, cls_name):
    cls = getattr(mod, cls_name); cls.compute_control = cls._orig

cases = [("v",1),("v",4),("v",7),("column",4),("column",7),("row",4)]
for mode in ("frozen", "velocity_heading"):
    if mode == "velocity_heading":
        patch(nkf_controller, "NKFController"); patch(ptsmc_controller, "PTSMCController")
    for shape, n in cases:
        for ct in ("nkf", "ptsmc"):
            res, _, _ = sim.simulate({"shape": shape, "n_followers": n, "controller_type": ct,
                                      "obstacles": "none"}, T=300, verbose=False)
            f = res["formation"]
            print(f"{mode:16s} {shape:6s} N={n} {ct:5s} rms={f['mean_rms_late']:.3f} "
                  f"max={max(x['max_late'] for x in res['followers'].values()):.3f} settled={f['all_settled']}", flush=True)
