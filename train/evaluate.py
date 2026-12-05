# =====================================================
# Author: Stephen Newcomb
# Date: 2026-10-12
# Last Updated: 2026-10-29
#
# Program Description:
#     Evaluates exported ONNX policies and the scripted driver
# over N simulated races in a chosen world. Prints finish / win
# / crash rates, race time and tags per race, with an optional
# rollout plot.
#
# Additional notes:
#     Example: python -m train.evaluate models/policy.onnx
# scripted:1.0o --episodes 200 --world v3_solo3_race
# =====================================================

import argparse
from dataclasses import replace

import numpy as np

from sim.config import eval_config, preset
from sim.mvm_env import MvMRaceEnv
from sim.scripted import pursuit_action

KEYS = ("finished", "won", "crashed", "race_time", "tags_machine", "tags_mavericks",
        "max_speed", "max_lat_accel", "shield_rate", "collided")


WORLDS = ["full", "full_oct13", "v3_evasion", "v3_race", "v3_oct25_evasion", "v3_oct25_race", "full_oct13_steer", "v3_car_evasion", "v3_car_race", "v3_car_solo", "v3_car2_evasion", "v3_car2_race", "v3_car2_solo", "v3_car3_evasion", "v3_car3_race", "v3_car3_solo", "v3_solo_race", "v3_solo_evasion",
          "v3_car5_evasion", "v3_car5_race", "v3_car5_solo", "v3_solo3_race", "v3_solo3_evasion"]


def onnx_policy(path, sample=False):
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    meta = sess.get_modelmeta().custom_metadata_map
    outs = [o.name for o in sess.get_outputs()]
    if sample and "std" not in outs:
        raise SystemExit(f"{path} has no 'std' output (exported before v3): cannot --sample")

    def act(obs, rng=None):
        res = sess.run(None, {"obs": obs[None].astype(np.float32)})
        a = res[0][0]
        if sample:
            a = np.clip(a + res[outs.index("std")][0] * rng.standard_normal(a.shape), -1, 1)
        return a.astype(np.float32)
    return act, int(meta.get("obs_version", "1"))


# 'scripted:<speed>[x][o]' = pure pursuit (x = crossing rule, o = on the tracker estimate), else an .onnx
def load_policy(spec, sample=False):
    if spec.startswith("scripted:"):
        arg = spec.split(":")[1]
        obs_only = arg.endswith("o")
        arg = arg.rstrip("o")
        speed, rule = float(arg.rstrip("x")), arg.endswith("x")
        return (lambda obs, env: pursuit_action(env, speed, crossing_rule=rule, observed=obs_only)), None
    act, ver = onnx_policy(spec, sample)
    return (lambda obs, env: act(obs, env.act_rng)), ver


def world_config(world, obs_version=None, vmax=None, course_map=False):
    cfg = eval_config(preset(world))
    if vmax:
        cfg = replace(cfg, safety=replace(cfg.safety, v_max=min(vmax, cfg.safety.v_max)))
    if course_map:
        cfg = replace(cfg, esc_floor_share=0.0)
    return replace(cfg, obs_version=obs_version) if obs_version else cfg


# same seeds for every policy, so the comparison is paired
def run(policy, episodes, seed0=10_000, trace_first=False, world="full", obs_version=None, vmax=None,
        course_map=False):
    rows, trace = [], None
    for ep in range(episodes):
        env = MvMRaceEnv(world_config(world, obs_version, vmax, course_map))
        env.act_rng = np.random.default_rng(seed0 + ep + 7_000_000)
        if trace_first and ep == 0:
            env.trace = []
        obs, _ = env.reset(seed=seed0 + ep)
        done = False
        while not done:
            obs, _, te, tr, info = env.step(policy(obs, env))
            done = te or tr
        rows.append([float(info[k]) for k in KEYS])
        if trace_first and ep == 0:
            trace = (np.array(env.trace), env.course, env.shooter)
    return np.array(rows), trace


def plot(trace, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tr, course, shooter = trace
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(*course.xy.T, color="0.8", lw=8, zorder=0)
    ax.plot(tr[:, 3], tr[:, 4], color="tab:blue", lw=1, alpha=0.6, label="Mavericks")
    sc = ax.scatter(tr[:, 1], tr[:, 2], c=tr[:, 10], s=4, cmap="viridis", label="Machine (color = speed)")
    halted = tr[:, 6] > 0
    ax.scatter(tr[halted, 1], tr[halted, 2], marker="x", color="red", s=20, label="Machine halted (tagged)")
    ax.scatter(*shooter, marker="*", s=200, color="orange", label="shooter")
    ax.set_aspect("equal"); ax.legend(loc="lower right", fontsize=8); ax.set_title(title)
    fig.colorbar(sc, label="speed (m/s)")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    print(f"saved {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policies", nargs="+")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--plot", help="save a rollout plot of the first policy's first race")
    ap.add_argument("--world", default="full", choices=WORLDS,
                    help="evaluation world: full = original ranges, full_oct13 = Oct 13 garage ranges, "
                         "v3_evasion / v3_race = v3 world with / without a shooter, v3_oct25_* = the same with the measured per-side steering lock")
    ap.add_argument("--sample", action="store_true", help="stochastic actions (exported std), as on the car")
    ap.add_argument("--vmax", type=float, help="shield speed limit, m/s, as drive.py --vmax (default: the shield's 1.7)")
    ap.add_argument("--course-map", action="store_true", help="no races with the old floor throttle map (as on the car since v2.8)")
    args = ap.parse_args()
    print(f"{'policy':40s} {'finish':>6s} {'win':>6s} {'crash':>6s} {'time_s':>7s} {'tagsM':>6s} "
          f"{'tagsMav':>7s} {'vmax':>5s} {'vmax!':>5s} {'alat':>5s} {'shield':>6s} {'coll':>5s}")
    for i, spec in enumerate(args.policies):
        policy, ver = load_policy(spec, args.sample and not spec.startswith("scripted:"))
        rows, trace = run(policy, args.episodes, trace_first=bool(args.plot) and i == 0,
                          world=args.world, obs_version=ver, vmax=args.vmax, course_map=args.course_map)
        m = np.nanmean(rows, axis=0)
        worst = np.nanmax(rows[:, 6])
        print(f"{spec[-40:]:40s} {m[0]:6.2f} {m[1]:6.2f} {m[2]:6.2f} {m[3]:7.1f} {m[4]:6.2f} "
              f"{m[5]:7.2f} {m[6]:5.2f} {worst:5.2f} {m[7]:5.2f} {m[8]:6.3f} {m[9]:5.2f}")
        if trace is not None:
            plot(trace, args.plot, spec)
    print("vmax = mean of each race's top speed (m/s); vmax! = worst race; alat = mean peak "
          "lateral accel (m/s^2); shield = fraction of steps the safety shield stepped in")


if __name__ == "__main__":
    main()
