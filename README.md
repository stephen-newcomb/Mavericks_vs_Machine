# Mavericks vs. the Machine

**Stephen Newcomb · CSCI 5933 Reinforcement Learning · University of Colorado Denver · Fall 2026**

An RL-driven 1/16 RC truck (the **Machine**) races a kid-driven truck (the **Mavericks**) for 5 laps
of a figure-eight in a garage, while a seated shooter fires Nerf darts at either car. A dart hit
halts that car for 3 seconds. The Machine's policy is trained with **PPO** (Stable-Baselines3) in a
custom Gymnasium simulator with domain randomization, exported to ONNX, and run on a Raspberry Pi 3
on the car behind a hand-written safety shield.

Research question: can a sim-to-real, domain-randomized PPO policy learn a real speed / risk
tradeoff against a partially observed human threat, instead of reckless racing or over-cautious
stalling?

---

## Where the code runs

| Device | Where | Code | Job |
|---|---|---|---|
| **sparky** (NVIDIA DGX Spark) | basement | `sim/`, `train/` | simulator, PPO training, evaluation, ONNX export |
| **hive** (Ubuntu home server) | basement | `deploy/deploy.sh` | git server; pushes code + models to the garage |
| **pi4** (Raspberry Pi 4 + ceiling camera) | garage | `pi4/` | IR camera, ArUco + blaster tracking, telemetry to pi3 |
| **pi3** (Raspberry Pi 3 on the Machine) | garage | `pi3/drive.py` + `sim/` | runs the PPO policy + safety shield at 20 Hz |
| **Adafruit FunHouse** (on the Mavericks) | garage | `funhouse/code.py` | dart-hit switches, 3 s motor cut, status LEDs |

```
sim/            simulator (Gymnasium env, course, observation, safety shield, ESC model, configs)
train/          train_ppo.py (PPO), evaluate.py, export_onnx.py
pi3/            drive.py (on-car driver) + requirements.txt
pi4/            track.py (live tracker), calibrate.py (camera calibration), calib/ (calibration files)
funhouse/       code.py (CircuitPython, Mavericks hit detection)
deploy/         deploy.sh (hive -> Pis / FunHouse)
scripts/        log_summary.py (quick look at a tracker / drive log on the Pi)
models/         the two trained policies that raced on the real car (ONNX)
```

The PPO settings are in `train/train_ppo.py`. Look for the **ALL CAPS** comment blocks: PPO
hyperparameters, Huber critic loss, entropy coefficient and learning rate. The reward weights are in
`sim/config.py` (`RewardConfig`), the safety limits in `sim/safety.py` (`SafetyConfig`), and the
28-number observation in `sim/features.py` (`OBS_NAMES`).

---

## Setup (training / simulation)

Python **3.10 or newer**. Tested in a clean virtual environment with Python 3.13, PyTorch 2.15,
Stable-Baselines3 2.9.2, Gymnasium 1.4.0, NumPy 2.5, onnx 1.23, onnxruntime 1.32.

```bash
git clone <this repo> mvm && cd mvm
python3 -m venv venv && source venv/bin/activate
pip install -r requirements-train.txt      # pulls in PyTorch through stable-baselines3
```

Run everything from the repo root (the code is imported as packages: `python -m train...`).

### Quick check (a few minutes on a laptop CPU)

```bash
# the trained policies from the garage, next to the scripted baseline (200 simulated races each)
python -m train.evaluate models/policy.onnx scripted:1.0o --episodes 200 --world v3_solo3_race
python -m train.evaluate models/policy_race.onnx scripted:3.0xo --episodes 200 --world v3_car5_race

# the scripted pure-pursuit driver in the final solo world
python -m train.evaluate scripted:1.0o --episodes 20 --world v3_solo3_race

# a tiny PPO run, export it, evaluate it
python -m train.train_ppo --tag smoke --preset v3_solo3 --steps 20000 --envs 2 --n-steps 512 \
    --eval-every 10000 --eval-episodes 5 --device cpu
python -m train.export_onnx runs/smoke_v3_solo3_s0
python -m train.evaluate runs/smoke_v3_solo3_s0/policy.onnx --episodes 20 --world v3_solo3_race
```

`tensorboard --logdir runs` shows the training curves (`train/*`) and race outcomes (`race/*`).

---

## The trained policies

| File | Policy | Trained in |
|---|---|---|
| `models/policy.onnx` | racing alone (fastest clean laps) | `v3_solo3` world |
| `models/policy_race.onnx` | racing the Mavericks under Nerf fire | `v3_car5` world |

Each file holds the observation normalizer and the actor network (obs -> steering, throttle, plus
the action std). `pi3/drive.py --mode policy --model <file>` runs it on the car, and
`train.evaluate` runs it in the simulator. The section below retrains both from scratch.

## Reproducing the final policies

The final policies were trained as a **curriculum**: each stage continues (`--resume`) from the
previous stage's checkpoint in a harder world. The `--preset` names are worlds defined in
`sim/config.py`, and `--tag` only names the output folder `runs/<tag>_<preset>_s<seed>/`.

Stages 1-2 use the default CPU setup. Stages 3-6 use the "fast" GPU setup from the DGX Spark:

```bash
FAST="--device cuda --threads 4 --envs 32 --n-steps 512 --eval-envs 16 --eval-episodes 100 --eval-every 1e6"
```

```bash
# 1. learn to drive (no shooter, nominal-ish world), from scratch
python -m train.train_ppo --tag stage1  --preset basic --steps 3e6 --envs 16
python -m train.train_ppo --tag stage1b --preset basic --steps 5e6 --envs 16 \
    --resume runs/stage1_basic_s0/model.zip

# 2. shooter-aware racing in the full randomized world (30M steps, ~11 h on CPU)
python -m train.train_ppo --tag stage2 --preset v3 --steps 30e6 --envs 16 --seed 0 --ent-coef 0.003 \
    --resume runs/stage1b_basic_s0/best/best_model.zip

# 3-4. into the world measured on the real car (hazards ramped in over 5M steps), then 10M more
python -m train.train_ppo --tag stage3 --preset v3_car3p --steps 20e6 --seed 1 $FAST --ent-coef 0.003 \
    --hazard-ramp 5e6 --early-stop 4 --early-min-evals 8 --resume runs/stage2_v3_s0/model.zip
python -m train.train_ppo --tag stage4 --preset v3_car3p --steps 10e6 --seed 1 $FAST --ent-coef 0.003 \
    --resume runs/stage3_v3_car3p_s1/best/best_model.zip

# 5. stabilized fine-tuning: solo (a) and two-car race (b)
STABLE="--ent-coef 0.001 --lr 2e-5 --log-std-max -0.5 --stop-ma 5 --eval-episodes 200"
python -m train.train_ppo --tag stage5a --preset v3_solo  --steps 60e6 --seed 0 $FAST $STABLE \
    --resume runs/stage4_v3_car3p_s1/best/best_model.zip
python -m train.train_ppo --tag stage5b --preset v3_car3p --steps 60e6 --seed 0 $FAST $STABLE \
    --resume runs/stage4_v3_car3p_s1/best/best_model.zip

# 6. final car worlds (static friction, start-up kick, cone keep-out): the deployed policies
python -m train.train_ppo --tag final_solo --preset v3_solo3 --steps 40e6 --seed 0 $FAST $STABLE --eval-envs 8 \
    --resume runs/stage5a_v3_solo_s0/best/best_model.zip
python -m train.train_ppo --tag final_race --preset v3_car5  --steps 40e6 --seed 1 $FAST $STABLE --eval-envs 8 \
    --resume runs/stage5b_v3_car3p_s0/best/best_model.zip

# export the best checkpoints for the car (replaces the included models/ files)
mkdir -p models
python -m train.export_onnx runs/final_solo_v3_solo3_s0 --out models/policy.onnx
python -m train.export_onnx runs/final_race_v3_car5_s1  --out models/policy_race.onnx

# evaluate (200 races each) next to the scripted baseline
python -m train.evaluate models/policy.onnx scripted:1.0o --episodes 200 --world v3_solo3_race
python -m train.evaluate models/policy_race.onnx scripted:3.0xo --episodes 200 --world v3_car5_race
```

Notes:
- Altogether this is roughly a day of compute on a DGX Spark. Each run saves `model.zip` (last),
  `best/best_model.zip` (best 200-race evaluation) and `vecnormalize.pkl`. A resume needs the
  `vecnormalize.pkl` next to the checkpoint, and `train_ppo.py` handles that.
- In stage 5, the original runs used an older early-stop rule. `--stop-ma 5` is the rule that replaced it.
- Expect results close to, but not bit-identical with, the original runs: GPU training is not
  deterministic, and the earlier stages were trained with earlier commits of the same code.

---

## Running on the hardware

**pi4 (ceiling camera):** Raspberry Pi OS 64-bit with `picamera2` (apt), OpenCV ≥ 4.7 (for
`cv2.aruco.ArucoDetector`), NumPy and `pyzmq`.
```bash
mkdir -p ~/mvm/calib && cp pi4/calib/*.yaml ~/mvm/calib/    # or: python3 pi4/calibrate.py ~/cal
python3 pi4/track.py --setup      # once: cars parked, IR light on -> learns the floor
python3 pi4/track.py --pub        # live: publishes car + blaster positions to pi3
```

**pi3 (the Machine):** Raspberry Pi OS 64-bit; apt `python3-gpiozero python3-lgpio python3-dev gcc
i2c-tools`; a venv with system site packages, then `pip install -r pi3/requirements.txt`. `pi3/`,
`sim/` and `models/` go in `~/mvm` (`deploy/deploy.sh pi3` does this from hive).
```bash
python3 pi3/drive.py --mode scripted --dry-run                     # no motors
python3 pi3/drive.py --mode policy --model models/policy.onnx      # wheels off the ground first!
```
drive.py looks for the tracker at `tcp://pi4.local:5556`. If your camera Pi has a different name, add
`--telemetry tcp://<pi4 address>:5556`.

**FunHouse (the Mavericks):** CircuitPython with the `adafruit_dotstar` and `neopixel` libraries;
copy `funhouse/code.py` to the board.

---

## Not included

Garage logs, training runs and results, and earlier experiments that didn't make it into the
final approach. Everything here is the code behind the final system, the two trained policies
that raced on the real car, and the camera calibration files the tracker needs.
