# =====================================================
# Author: Stephen Newcomb
# Date: 2026-10-12
# Last Updated: 2026-10-28
#
# Program Description:
#     Trains the Machine's policy with PPO (Stable-Baselines3)
# in the simulator: vectorized envs, observation / reward
# normalization, a Huber critic, best-checkpoint evaluation, and
# curriculum training with --resume.
#
# Additional notes:
#     Every run needs --tag. Output goes to
# runs/<tag>_<preset>_s<seed>/ (model.zip, best/,
# vecnormalize.pkl). Fast setup on the DGX Spark: --device cuda
# --threads 4 --envs 32 --n-steps 512. See README for the full
# curriculum.
# =====================================================

import argparse
import json
import os
import shutil
import subprocess
from dataclasses import asdict

import numpy as np
import stable_baselines3.ppo.ppo as ppo_module
import torch.nn.functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (BaseCallback, CallbackList, CheckpointCallback,
                                                StopTrainingOnNoModelImprovement,
                                                EvalCallback)
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize

from sim.config import eval_config, preset
from sim.mvm_env import make_env

PRESETS = ["basic", "full", "full_oct13", "nodr", "laptime", "cautious", "v3", "v3_oct25", "v3_car", "v3_car2", "v3_car3", "v3_car3p", "v3_solo", "v3_solo2", "v3_car4",
           "v3_nodr", "v3_laptime", "v3_cautious", "v3_car5", "v3_solo3"]
RACE_KEYS = ("finished", "won", "crashed", "race_time", "tags_machine", "tags_mavericks", "laps",
             "max_speed", "mean_speed", "max_lat_accel", "shield_rate", "collided")


# =============================================================
# CRITIC LOSS = HUBER (NOT MSE)
#   SB3'S PPO TRAINS THE VALUE FUNCTION WITH F.mse_loss. THIS SWAPS IN
#   SMOOTH_L1 (HUBER, BETA 1.0) SO RARE BIG REWARDS (+3 FINISH,
#   +5 WIN, CRASHES) DON'T YANK THE CRITIC AROUND.  --huber (ON)
# =============================================================
class _HuberCritic:

    def __getattr__(self, name):
        return getattr(F, name)

    @staticmethod
    def mse_loss(target, pred, *args, **kwargs):
        return F.smooth_l1_loss(pred, target, beta=1.0)


class RaceStats(BaseCallback):

    def __init__(self):
        super().__init__()
        self.buf = {k: [] for k in RACE_KEYS + ("shooter_on", "cone_stop")}

    def _record(self, prefix, rows):
        for k in RACE_KEYS + ("cone_stop",):
            v = np.array([r[k] for r in rows], float)
            self.logger.record(f"{prefix}/{k}", float(np.nanmean(v)) if np.isfinite(v).any() else np.nan)

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done and "won" in info:
                for k in self.buf:
                    self.buf[k].append(float(info.get(k, 1.0 if k == "shooter_on" else 0.0)))
        if len(self.buf["won"]) >= 50:
            rows = [dict(zip(self.buf, vals)) for vals in zip(*self.buf.values())]
            self._record("race", rows)
            self.logger.record("race/max_speed_worst", float(np.max(self.buf["max_speed"])))
            on = [r for r in rows if r["shooter_on"]]
            if 0 < len(on) < len(rows):
                self._record("race_shooter", on)
                self._record("race_noshooter", [r for r in rows if not r["shooter_on"]])
            self.buf = {k: [] for k in self.buf}
        return True


class SaveVecNorm(BaseCallback):
    def __init__(self, path, every=None):
        super().__init__()
        self.path, self.every = path, every

    def _on_step(self):
        if self.every is None or self.n_calls % self.every == 0:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            self.model.get_vec_normalize_env().save(self.path)
        return True


class HazardRamp(BaseCallback):

    def __init__(self, ramp):
        super().__init__()
        self.ramp, self.start = float(ramp), None

    def _on_rollout_start(self):
        if self.start is None:
            self.start = self.num_timesteps
        h = min(1.0, (self.num_timesteps - self.start) / self.ramp)
        self.training_env.env_method("set_hazard", h)
        self.logger.record("train/hazard", h)

    def _on_step(self):
        return True


# --log-std-max: caps the action std so exploration can't run away
class StdCap(BaseCallback):

    def __init__(self, cap):
        super().__init__()
        self.cap = float(cap)

    def _on_rollout_start(self):
        import torch
        with torch.no_grad():
            self.model.policy.log_std.clamp_(max=self.cap)

    def _on_step(self):
        return True


# --stop-ma: stop once the moving avg of eval reward stays below its best
class StopOnEvalMA(BaseCallback):

    def __init__(self, window, drop, patience, early_stop=0, early_min_evals=0):
        super().__init__()
        self.window, self.drop, self.patience = int(window), float(drop), int(patience)
        self.hist, self.best_ma, self.below = [], -np.inf, 0
        self.no_best = (StopTrainingOnNoModelImprovement(early_stop, early_min_evals, verbose=1)
                        if early_stop else None)

    def _on_step(self):
        self.hist.append(float(self.parent.last_mean_reward))
        if len(self.hist) >= self.window:
            ma = float(np.mean(self.hist[-self.window:]))
            self.best_ma = max(self.best_ma, ma)
            self.below = self.below + 1 if ma < self.best_ma - self.drop else 0
            self.logger.record("eval/mean_reward_ma", ma)
            if self.below >= self.patience:
                print(f"Stopping training: eval reward moving average ({self.window} evals) {ma:.2f} is more than "
                      f"{self.drop} below its best {self.best_ma:.2f} for {self.patience} evaluations")
                return False
        if self.no_best is not None:
            self.no_best.parent = self.parent
            self.no_best.n_calls += 1
            return self.no_best._on_step()
        return True


# continue a policy after adding inputs: new weights start at 0, so it acts the same at first
def widen_resume(path, vn_path, venv, n_old, args, warm_steps=300):
    import pickle
    import torch
    old = PPO.load(path, device=args.device)
    with open(vn_path, "rb") as f:
        vn_old = pickle.load(f)
    n_new = venv.observation_space.shape[0]
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=vn_old.clip_obs, gamma=vn_old.gamma)
    venv.ret_rms = vn_old.ret_rms
    obs, new_part = venv.venv.reset(), []
    for _ in range(warm_steps):
        a, _ = old.predict(vn_old.normalize_obs(obs[:, :n_old]), deterministic=True)
        obs, _, _, _ = venv.venv.step(a)
        new_part.append(obs[:, n_old:])
    new_part = np.concatenate(new_part)
    venv.obs_rms.mean = np.concatenate([vn_old.obs_rms.mean, new_part.mean(0)])
    venv.obs_rms.var = np.concatenate([vn_old.obs_rms.var, np.maximum(new_part.var(0), 1e-4)])
    venv.obs_rms.count = vn_old.obs_rms.count
    venv.reset()
    model = PPO(
        "MlpPolicy", venv, device=args.device, seed=args.seed, verbose=1,
        n_steps=args.n_steps, batch_size=old.batch_size, n_epochs=old.n_epochs, gamma=old.gamma,
        gae_lambda=old.gae_lambda, clip_range=old.clip_range, learning_rate=args.lr, ent_coef=args.ent_coef,
        vf_coef=old.vf_coef, max_grad_norm=old.max_grad_norm, policy_kwargs=old.policy_kwargs,
        tensorboard_log=args.out)
    sd, tgt = old.policy.state_dict(), model.policy.state_dict()
    for k, v in sd.items():
        if v.shape != tgt[k].shape:
            w = torch.zeros_like(tgt[k])
            w[:, :n_old] = v
            sd[k] = w
            print(f"widened {k}: {tuple(v.shape)} -> {tuple(w.shape)}")
    model.policy.load_state_dict(sd)
    model.num_timesteps = old.num_timesteps
    print(f"observation {n_old} -> {n_new}; new inputs normalized with mean {new_part.mean(0).round(3)}, "
          f"sd {new_part.std(0).round(3)}")
    return venv, model


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="experiment ID from EXPERIMENTS.md, e.g. v1.0")
    ap.add_argument("--preset", default="full", choices=PRESETS)
    ap.add_argument("--steps", type=float, default=10e6)
    ap.add_argument("--envs", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--resume", help="model .zip to continue from (curriculum); its vecnormalize.pkl "
                                     "must sit next to it")
    ap.add_argument("--huber", action=argparse.BooleanOptionalAction, default=True)
    # ENTROPY COEF C_E: 0.003 DEFAULT, 0.001 FOR FINE-TUNING
    ap.add_argument("--ent-coef", type=float, default=0.003,
                    help="entropy bonus; also applied when resuming (the checkpoint's own value is replaced)")
    # LEARNING RATE: 3E-4 (DECAYS TO 10%), 2E-5 CONSTANT ON --resume
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-every", type=float, default=250_000, help="env steps between evaluations")
    ap.add_argument("--n-steps", type=int, default=1024, help="rollout steps per env per update (also on resume)")
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0 = torch's default)")
    ap.add_argument("--eval-envs", type=int, default=1, help="parallel envs for the evaluation (SubprocVecEnv if > 1)")
    ap.add_argument("--eval-episodes", type=int, default=50)
    ap.add_argument("--early-stop", type=int, default=0,
                    help="stop after this many evaluations without a new best (0 = off)")
    ap.add_argument("--early-min-evals", type=int, default=6, help="never stop before this many evaluations")
    ap.add_argument("--log-std-max", type=float, default=None,
                    help="cap the policy's log_std (e.g. -0.5 = std <= 0.61), applied before every rollout")
    ap.add_argument("--stop-ma", type=int, default=0,
                    help="moving-average stop rule: window in evaluations (0 = off; 5 recommended)")
    ap.add_argument("--stop-ma-drop", type=float, default=0.75,
                    help="stop when the moving average is this far below its best (reward units)")
    ap.add_argument("--stop-ma-patience", type=int, default=3,
                    help="... for this many evaluations in a row")
    ap.add_argument("--hazard-ramp", type=float, default=0,
                    help="curriculum: ramp the v3_car2/3 hazards from 0 to full over this many steps (0 = full from the start)")
    args = ap.parse_args()
    if args.threads:
        import torch
        torch.set_num_threads(args.threads)

    if args.huber:
        ppo_module.F = _HuberCritic()

    cfg = preset(args.preset)
    name = f"{args.tag}_{args.preset}_s{args.seed}"
    run = os.path.join(args.out, name)
    os.makedirs(run, exist_ok=True)
    with open(os.path.join(run, "config.json"), "w") as f:
        json.dump({"tag": args.tag, "git_commit": git_commit(), "args": vars(args),
                   "env": asdict(cfg)}, f, indent=2, default=str)

    venv = VecMonitor(SubprocVecEnv([make_env(cfg, seed=args.seed * 1000 + i) for i in range(args.envs)]))
    vn_path = os.path.join(run, "vecnormalize.pkl")
    if args.resume:
        vn_resume = os.path.join(os.path.dirname(args.resume), "vecnormalize.pkl")
        n_new = venv.observation_space.shape[0]
        n_old = PPO.load(args.resume, device="cpu").observation_space.shape[0]
        if n_old == n_new:
            venv = VecNormalize.load(vn_resume, venv)
            venv.training = True
            model = PPO.load(args.resume, env=venv, device=args.device, n_steps=args.n_steps)
        else:
            venv, model = widen_resume(args.resume, vn_resume, venv, n_old, args)
        model.tensorboard_log = args.out
        model.seed = args.seed
        model.set_random_seed(args.seed)
        model.ent_coef = args.ent_coef
        model.learning_rate = args.lr
        model._setup_lr_schedule()
    else:
        # =============================================================
        # PPO HYPERPARAMETERS (THE ENGINE ROOM)
        #   CLIP EPSILON ........ 0.2           (clip_range)
        #   ENTROPY C_E ......... 0.003, 0.001 FINE-TUNE (--ent-coef)
        #   VALUE COEF C_V ...... 0.5           (vf_coef)
        #   CRITIC LOSS ......... HUBER         (_HuberCritic ABOVE)
        #   LEARNING RATE ....... 3E-4 DECAYING TO 10%  (--lr)
        #   EPOCHS / MINIBATCH .. 10 / 4096
        #   GAMMA / GAE LAMBDA .. 0.995 / 0.95  (~200 STEPS = 10 S AHEAD)
        #   GRAD CLIP ........... 0.5           (max_grad_norm)
        #   NETWORKS ............ SEPARATE ACTOR + CRITIC, 256 x 256 EACH
        #   OBS + REWARD NORMALIZED (VecNormalize, CLIP 10)
        # =============================================================
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.995)
        model = PPO(
            "MlpPolicy",                                        # ACTOR-CRITIC MLP POLICY
            venv,
            device=args.device,
            seed=args.seed,
            verbose=1,
            n_steps=args.n_steps,                               # ROLLOUT STEPS PER ENV (512 x 32 ENVS = 16,384)
            batch_size=min(4096, args.n_steps * args.envs),     # MINIBATCH = 4096
            n_epochs=10,                                        # EPOCHS PER ROLLOUT = 10
            gamma=0.995,                                        # GAMMA (DISCOUNT, ~10 S AHEAD)
            gae_lambda=0.95,                                    # GAE LAMBDA
            clip_range=0.2,                                     # CLIP EPSILON
            learning_rate=lambda f: args.lr * max(f, 0.1),      # LEARNING RATE 3E-4, DECAYS TO 10%
            ent_coef=args.ent_coef,                             # ENTROPY C_E (0.003 / 0.001)
            vf_coef=0.5,                                        # VALUE COEF C_V
            max_grad_norm=0.5,                                  # GRAD CLIP
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=-1.0),  # SEPARATE ACTOR + CRITIC, 256 x 256
            tensorboard_log=args.out,
        )

    # every --seed gets its own block of env seeds
    venv.seed(args.seed * 1000)

    ev = [make_env(eval_config(cfg), seed=99_000 + i) for i in range(args.eval_envs)]
    eval_env = VecNormalize(VecMonitor(SubprocVecEnv(ev) if args.eval_envs > 1 else DummyVecEnv(ev)),
                            training=False, norm_reward=False)
    best_dir = os.path.join(run, "best")
    every = max(1, int(args.eval_every // args.envs))
    after_eval = (StopOnEvalMA(args.stop_ma, args.stop_ma_drop, args.stop_ma_patience, args.early_stop,
                               args.early_min_evals) if args.stop_ma
                  else StopTrainingOnNoModelImprovement(args.early_stop, args.early_min_evals, verbose=1)
                  if args.early_stop else None)
    cbs = CallbackList(([HazardRamp(args.hazard_ramp)] if args.hazard_ramp else []) +
                       ([StdCap(args.log_std_max)] if args.log_std_max is not None else []) + [
        RaceStats(),
        CheckpointCallback(max(1, int(1e6 // args.envs)), os.path.join(run, "ckpt"), name_prefix="ppo"),
        SaveVecNorm(vn_path, max(1, int(1e6 // args.envs))),
        EvalCallback(eval_env, n_eval_episodes=args.eval_episodes, eval_freq=every, deterministic=True,
                     best_model_save_path=best_dir, log_path=os.path.join(run, "eval"),
                     callback_on_new_best=SaveVecNorm(os.path.join(best_dir, "vecnormalize.pkl")),
                     callback_after_eval=after_eval),
    ])
    # witness me.
    model.learn(int(args.steps), callback=cbs, tb_log_name=name, reset_num_timesteps=not args.resume)
    model.save(os.path.join(run, "model"))
    venv.save(vn_path)
    if not os.path.exists(os.path.join(best_dir, "best_model.zip")):
        os.makedirs(best_dir, exist_ok=True)
        shutil.copy(os.path.join(run, "model.zip"), os.path.join(best_dir, "best_model.zip"))
        shutil.copy(vn_path, os.path.join(best_dir, "vecnormalize.pkl"))
    print(f"saved {run}/model.zip (last) and {best_dir}/best_model.zip (best eval reward)")


if __name__ == "__main__":
    main()
