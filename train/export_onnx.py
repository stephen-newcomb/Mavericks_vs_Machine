# =====================================================
# Author: Stephen Newcomb
# Date: 2026-10-12
# Last Updated: 2026-10-28
#
# Program Description:
#     Exports a trained SB3 policy (best/ by default) plus its
# VecNormalize statistics to a single ONNX file for the pi3: obs
# -> (action mean, action std).
#
# Additional notes:
#     Writes obs_version into the ONNX metadata so drive.py
# knows the observation layout. Checks the ONNX output against
# SB3 before saving.
# =====================================================

import argparse
import os
import pickle

import numpy as np
import torch
from stable_baselines3 import PPO


# shiny and chrome: normalizer + actor in one module, no SB3 needed on the car
class Deployable(torch.nn.Module):
    def __init__(self, policy, mean, var, clip_obs, eps=1e-8):
        super().__init__()
        self.policy = policy
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(np.sqrt(var + eps), dtype=torch.float32))
        self.clip_obs = float(clip_obs)

    def forward(self, obs):
        x = torch.clamp((obs - self.mean) / self.std, -self.clip_obs, self.clip_obs)
        feat = self.policy.extract_features(x, self.policy.pi_features_extractor)
        latent = self.policy.mlp_extractor.forward_actor(feat)
        mean = torch.clamp(self.policy.action_net(latent), -1.0, 1.0)
        std = torch.exp(self.policy.log_std).unsqueeze(0).expand_as(mean)
        return mean, std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--last", action="store_true", help="export <run>/model.zip instead of best/")
    ap.add_argument("--out", help="defaults to <run>/policy.onnx")
    args = ap.parse_args()
    src = args.run if args.last else os.path.join(args.run, "best")
    model = PPO.load(os.path.join(src, "model.zip" if args.last else "best_model.zip"), device="cpu")
    with open(os.path.join(src, "vecnormalize.pkl"), "rb") as f:
        vn = pickle.load(f)
    net = Deployable(model.policy, vn.obs_rms.mean, vn.obs_rms.var, vn.clip_obs).eval()
    out = args.out or os.path.join(args.run, "policy.onnx")
    n_obs = model.observation_space.shape[0]
    dummy = torch.zeros(1, n_obs)
    torch.onnx.export(net, dummy, out, input_names=["obs"], output_names=["action", "std"],
                      dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}, "std": {0: "batch"}},
                      opset_version=17, dynamo=False)
    import json
    import onnx
    cfgp = os.path.join(args.run, "config.json")
    cfg = json.load(open(cfgp)) if os.path.exists(cfgp) else {}
    m = onnx.load(out)
    meta = {"obs_version": str(cfg.get("env", {}).get("obs_version", 1)), "tag": str(cfg.get("tag", "")),
            "source": os.path.relpath(os.path.join(src, "model.zip" if args.last else "best_model.zip"))}
    for k, v in meta.items():
        e = m.metadata_props.add()
        e.key, e.value = k, v
    onnx.save(m, out)

    import onnxruntime as ort
    sess = ort.InferenceSession(out)
    obs = np.random.default_rng(0).normal(size=(256, n_obs)).astype(np.float32)
    onnx_a, onnx_std = sess.run(None, {"obs": obs})
    sb3_a, _ = model.predict(vn.normalize_obs(obs), deterministic=True)
    err = np.abs(onnx_a - np.clip(sb3_a, -1, 1)).max()
    std = model.policy.log_std.exp().detach().numpy()
    err_std = np.abs(onnx_std - std).max()
    print(f"wrote {out}  (max |onnx - sb3| = {err:.2e}; std {np.round(std, 3)}; metadata {meta})")
    assert err < 1e-4 and err_std < 1e-6, "ONNX output does not match the SB3 policy"


if __name__ == "__main__":
    main()
