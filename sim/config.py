# =====================================================
# Author: Stephen Newcomb
# Date: 2026-10-12
# Last Updated: 2026-10-29
#
# Program Description:
#     Simulator settings for the Mavericks vs. the Machine race:
# measured nominal values for the cars, shooter and camera, the
# domain randomization ranges, the reward weights, and the named
# presets used for training and evaluation.
#
# Additional notes:
#     Presets are picked with --preset in train/train_ppo.py.
# The final policies were trained in v3_solo3 (alone) and
# v3_car5 (two cars); README has the whole curriculum.
# =====================================================

from dataclasses import dataclass, field, replace

from .safety import CONE_KEEPOUT_GEOM, SafetyConfig

# measured / nominal values from the garage. the DR ranges sit around these
NOMINAL = dict(
    lobe_radius=0.74, center_jitter=0.0,
    wheelbase=0.17,
    vmax=2.8,
    accel_max=3.5,
    brake_max=7.0,
    min_turn_radius=0.45,
    turn_radius_left=None, turn_radius_right=None,
    esc_delay=None, esc_tau=None, esc_scale=None, esc_shift=None, esc_coast=None, esc_brake=None,
    esc_floor_u=None,
    xgap_prob=None,
    speed_tau=0.30,
    steer_tau=0.08,
    lat_accel_max=7.0,
    throttle_gain=1.0, throttle_deadband=0.05, steer_gain=1.0, steer_offset=0.0,
    opp_speed=1.1,
    opp_speed_noise=0.25,
    opp_lateral_noise=0.15,
    shooter_x=1.08, shooter_y=1.93,
    target_machine_prob=0.8,
    reaction_time=0.25,
    swing_rate=150.0,
    aim_jitter=0.9,
    fire_tolerance=6.0,
    fire_rate=0.6,
    reload_time=1.8,
    ammo=12,
    dart_speed=14.0,
    dart_spread=2.5,
    dart_range=5.0,
    hit_radius=0.11,
    switch_reliability=0.95,
    lead_fraction=0.0,
    halt_time=3.0,
    pos_noise=0.02, hdg_noise_deg=1.0,
    obs_delay_steps=2,
    car_dropout=0.0,
    aim_visible=1.0,
    aim_stay=0.85,
    imu_noise=0.5,
    aim_noise=12.0,
    aim_noise_tau=2.0,
    arc_half=21.0,
    arc_offset=8.0,
    lead_gain=0.6,
    lead_window=0.5,
    ambush_prob=0.5,
    car_len=0.27, car_width=0.19,
    panel_len=0.20,
)

# =============================================================
# DOMAIN RANDOMIZATION RANGES (SIM -> REAL)
#   EACH RACE SAMPLES ONE VALUE FROM EVERY RANGE BELOW:
#   COURSE SIZE, STEERING GAIN/OFFSET, THROTTLE GAIN/DEAD BAND,
#   CAR SPEED/ACCEL, OPPONENT, SHOOTER BEHAVIOR, SENSOR NOISE,
#   CAMERA DELAY (OBS_DELAY_STEPS 1-4 = 50-200 MS), DROPPED FRAMES
# =============================================================
DR = dict(
    lobe_radius=(0.62, 0.86), center_jitter=(0.0, 0.12),
    wheelbase=(0.16, 0.18),
    vmax=(2.2, 3.3), accel_max=(2.5, 4.5), brake_max=(5.0, 8.0),
    min_turn_radius=(0.40, 0.60), speed_tau=(0.15, 0.45), steer_tau=(0.04, 0.15),
    lat_accel_max=(5.0, 9.0),
    throttle_gain=(0.7, 1.3), throttle_deadband=(0.0, 0.15),
    steer_gain=(0.8, 1.2), steer_offset=(-0.08, 0.08),
    opp_speed=(0.7, 1.7), opp_speed_noise=(0.1, 0.4), opp_lateral_noise=(0.05, 0.3),
    shooter_x=(0.9, 1.25), shooter_y=(1.8, 2.1),
    target_machine_prob=(0.5, 1.0),
    reaction_time=(0.12, 0.45), swing_rate=(80.0, 220.0), aim_jitter=(0.5, 2.0),
    fire_tolerance=(3.0, 12.0), fire_rate=(0.2, 1.5), reload_time=(0.8, 3.0),
    ammo=(6, 20),
    dart_speed=(9.0, 20.0), dart_spread=(1.0, 5.0), dart_range=(3.5, 6.5),
    hit_radius=(0.08, 0.14), switch_reliability=(0.8, 1.0), lead_fraction=(0.0, 0.6),
    halt_time=(2.0, 4.0),
    pos_noise=(0.01, 0.05), hdg_noise_deg=(0.5, 4.0),
    obs_delay_steps=(1, 4),
    car_dropout=(0.0, 0.12),
    aim_visible=(0.3, 0.95),
    imu_noise=(0.2, 1.0),
)

DR_OCT13 = dict(
    DR,
    aim_visible=(0.05, 0.25), aim_stay=(0.93, 0.98),
    opp_speed=(0.4, 1.8),
    opp_speed_noise=(0.15, 0.6),
    opp_lateral_noise=(0.1, 0.5),
    reaction_time=(0.0, 0.40),
)
DR_V3 = dict(
    DR_OCT13,
    shooter_x=(0.55, 0.71), shooter_y=(1.99, 2.19),
    ammo=(6, 6),
    swing_rate=(35.0, 70.0), reaction_time=(0.05, 0.30), aim_jitter=(0.3, 1.0),
    aim_noise=(9.0, 15.0), aim_noise_tau=(1.5, 3.0),
    arc_half=(16.0, 26.0), arc_offset=(0.0, 14.0),
    lead_gain=(0.3, 1.0), lead_window=(0.3, 0.8), ambush_prob=(0.0, 1.0),
    panel_len=(0.14, 0.24),
)
DR_OCT25 = dict(
    DR_V3,
    turn_radius_left=(0.42, 0.51), turn_radius_right=(0.51, 0.62),
    aim_stay=(0.93, 0.99), aim_visible=(0.03, 0.25),
)
DR_OCT13_STEER = dict(DR_OCT13, turn_radius_left=DR_OCT25["turn_radius_left"],
                      turn_radius_right=DR_OCT25["turn_radius_right"])
# car world: ranges re-measured on the real truck. kept wide on purpose, the real garage is wierd
DR_CAR = dict(
    DR_OCT25,
    steer_offset=(-0.18, 0.18),
    esc_delay=(0.15, 0.35), esc_tau=(0.5, 1.1), esc_scale=(0.65, 1.25), esc_shift=(-1, 1),
    esc_coast=(0.3, 0.7), esc_brake=(0.8, 2.0),
)
DR_CAR2 = dict(DR_CAR, esc_floor_u=(0.0, 1.0), xgap_prob=(0.0, 0.3))
DR_SETS = {"oct11": DR, "oct13": DR_OCT13, "v3": DR_V3, "oct25": DR_OCT25, "oct13_steer": DR_OCT13_STEER,
           "car": DR_CAR, "car2": DR_CAR2}


@dataclass
# =============================================================
# REWARD WEIGHTS (WHAT THE POLICY IS TRAINED TO DO)
#   1) GO FAST .......... PROGRESS +1 PER LAP, TIME -0.02 PER SEC,
#                         FINISH +3, WIN +5 (BEAT THE MAVERICKS)
#   2) DON'T TIP OVER ... LAT_ACCEL 0.05 x (A_LAT - 1.5)^2 PER SEC
#   3) DON'T GET TAGGED . TAG -2 PER HIT (+ THE 3 S HALT = LOST TIME)
#   CRASH ............... -1 AND THE RACE ENDS (REST OF THE LAPS LOST)
# =============================================================
class RewardConfig:
    progress: float = 1.0
    time: float = 0.02
    tag: float = 2.0
    finish: float = 3.0
    win: float = 5.0
    off_track: float = 0.5
    crash: float = 1.0
    collision: float = 0.5
    smooth: float = 0.002
    lat_accel: float = 0.05
    lat_accel_soft: float = 1.5
    shield: float = 0.02
    center_zone: float = 0.0
    center_radius: float = 0.35
    no_progress: float = 0.0


@dataclass
# 5 LAPS PER RACE, 20 HZ CONTROL (DT = 0.05 S), 150 S TIME LIMIT
class EnvConfig:
    laps: int = 5
    dt: float = 0.05
    substeps: int = 2
    max_time: float = 150.0
    half_width: float = 0.45
    crash_width: float = 0.7
    randomize: bool = True
    dr: str = "oct11"
    shooter: bool = True
    shooter_prob: float = 1.0
    version: int = 1
    obs_version: int = 1
    opponent: bool = True
    opponent_prob: float = 1.0
    opp_random_start: float = 0.0
    collision_crash: bool = False
    opp_yield_prob: float = 0.0
    esc_floor_share: float = 0.3
    esc_static: bool = False
    shield_vmax_range: tuple = None
    reverse_prob: float = 0.0
    shield: bool = True
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)


# named worlds. most are stepping stones of the curriculum (see README)
def preset(name):
    if name == "full":
        return EnvConfig()
    if name == "full_oct13":
        return EnvConfig(dr="oct13")
    if name == "full_oct13_steer":
        return EnvConfig(dr="oct13_steer")
    if name == "v3":
        return EnvConfig(version=3, obs_version=3, dr="v3", shooter_prob=0.5,
                         reward=RewardConfig(crash=5.0, center_zone=0.01))
    if name == "v3_evasion":
        return replace(preset("v3"), shooter_prob=1.0)
    if name == "v3_race":
        return replace(preset("v3"), shooter_prob=0.0)
    if name == "v3_oct25":
        return replace(preset("v3"), dr="oct25")
    if name == "v3_car":
        return replace(preset("v3"), dr="car", opponent_prob=0.85)
    if name == "v3_car_evasion":
        return replace(preset("v3_car"), shooter_prob=1.0, opponent_prob=1.0)
    if name == "v3_car_race":
        return replace(preset("v3_car"), shooter_prob=0.0, opponent_prob=1.0)
    if name == "v3_car_solo":
        return replace(preset("v3_car"), opponent_prob=0.0)
    if name == "v3_car2":
        return replace(preset("v3_car"), dr="car2", opp_random_start=0.5, collision_crash=True)
    if name == "v3_car2_evasion":
        return replace(preset("v3_car2"), shooter_prob=1.0, opponent_prob=1.0)
    if name == "v3_car2_race":
        return replace(preset("v3_car2"), shooter_prob=0.0, opponent_prob=1.0)
    if name == "v3_car2_solo":
        return replace(preset("v3_car2"), opponent_prob=0.0)
    if name == "v3_car3":
        return replace(preset("v3_car2"), opp_random_start=0.25, opp_yield_prob=0.5)
    if name == "v3_car3p":
        c = preset("v3_car3")
        return replace(c, reward=replace(c.reward, no_progress=0.1))
    if name == "v3_car4":
        c = preset("v3_car3p")
        return replace(c, obs_version=4, reward=replace(c.reward, collision=5.0))
    if name in ("v3_car5", "v3_solo3"):
        c = preset("v3_car3p" if name == "v3_car5" else "v3_solo")
        return replace(c, esc_static=True,
                       safety=replace(c.safety, cone_keepout=CONE_KEEPOUT_GEOM))
    if name in ("v3_car5_evasion", "v3_car5_race", "v3_car5_solo", "v3_solo3_race", "v3_solo3_evasion"):
        c = preset(name.replace("v3_car5", "v3_car3").replace("v3_solo3", "v3_solo"))
        return replace(c, esc_static=True,
                       safety=replace(c.safety, cone_keepout=CONE_KEEPOUT_GEOM))
    if name == "v3_nodr":
        return replace(preset("v3"), randomize=False)
    if name == "v3_laptime":
        c = preset("v3")
        return replace(c, shooter=False, reward=replace(c.reward, tag=0.0))
    if name == "v3_cautious":
        c = preset("v3")
        return replace(c, reward=replace(c.reward, tag=20.0, time=0.0, win=0.0, crash=30.0))
    if name == "v3_car3_evasion":
        return replace(preset("v3_car3"), shooter_prob=1.0, opponent_prob=1.0)
    if name == "v3_car3_race":
        return replace(preset("v3_car3"), shooter_prob=0.0, opponent_prob=1.0)
    if name == "v3_car3_solo":
        return replace(preset("v3_car3"), opponent_prob=0.0)
    if name == "v3_solo":
        return replace(preset("v3_car3p"), opponent_prob=0.0, shooter_prob=0.25)
    if name == "v3_solo_race":
        return replace(preset("v3_solo"), shooter_prob=0.0)
    if name == "v3_solo_evasion":
        return replace(preset("v3_solo"), shooter_prob=1.0)
    if name == "v3_solo2":
        return replace(preset("v3_solo"), esc_floor_share=0.0, shield_vmax_range=(0.5, 1.7))
    if name == "v3_oct25_evasion":
        return replace(preset("v3_oct25"), shooter_prob=1.0)
    if name == "v3_oct25_race":
        return replace(preset("v3_oct25"), shooter_prob=0.0)
    if name == "basic":
        return EnvConfig(randomize=False, shooter=False)
    if name == "nodr":
        return EnvConfig(randomize=False)
    if name == "laptime":
        return EnvConfig(shooter=False, reward=RewardConfig(tag=0.0))
    if name == "cautious":
        return EnvConfig(reward=RewardConfig(tag=20.0, time=0.0, win=0.0, crash=30.0))
    raise ValueError(f"unknown preset {name!r}")


# eval world: full randomization, shooter on
def eval_config(base: EnvConfig):
    return replace(base, randomize=True, shooter=True, opponent=True)
