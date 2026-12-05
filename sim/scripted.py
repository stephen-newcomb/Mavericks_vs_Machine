# =====================================================
# Author: Stephen Newcomb
# Date: 2026-10-12
# Last Updated: 2026-10-27
#
# Program Description:
#     Pure-pursuit scripted driver. The reference / baseline
# next to the PPO policy (scripted:<speed> in evaluate.py) and a
# sanity check for the simulator.
#
# Additional notes:
#     na
# =====================================================

import numpy as np
from .course import wrap_angle
from .crossing import crossing_points, crossing_yield
from .mvm_env import machine_steer_max


CAR_WHEELBASE, CAR_RADIUS_LEFT, CAR_RADIUS_RIGHT = 0.17, 0.46, 0.56


# observed=True drives on the noisy tracker estimate like the real car (the fair baseline)
def pursuit_action(env, speed=1.5, lookahead=0.45, crossing_rule=False, observed=False):
    if crossing_rule and env.opp is not None and env.shield is not None:
        if getattr(env, "_xinfo", None) is None or env._xinfo[2] is not env.obsb:
            env._xinfo = (*crossing_points(env.course), env.obsb, {})
        speed = crossing_yield(env.obsb, speed, env._xinfo[0], env._xinfo[1], env._xinfo[3])[0]
    if observed:
        ob = env.obsb
        x, y, h = ob.me
        tgt, _ = ob.course.pose_at(ob.s_me + lookahead + 0.2 * ob.v_me)
        alpha = wrap_angle(np.arctan2(tgt[1] - y, tgt[0] - x) - h)
        delta = np.arctan(2 * CAR_WHEELBASE * np.sin(alpha) / lookahead)
        steer = delta / np.arctan(CAR_WHEELBASE / (CAR_RADIUS_LEFT if delta >= 0 else CAR_RADIUS_RIGHT))
        v_lim = max(env.shield.speed_limit(ob.s_me), 1e-3)
        return np.array([np.clip(steer, -1, 1), np.clip(2 * speed / v_lim - 1, -1, 1)], np.float32)
    me, c, p = env.me, env.course, env.p
    tgt, _ = c.pose_at(me.s + lookahead + 0.2 * me.v)
    alpha = wrap_angle(np.arctan2(tgt[1] - me.y, tgt[0] - me.x) - me.yaw)
    delta = np.arctan(2 * p["wheelbase"] * np.sin(alpha) / lookahead)
    steer = delta / machine_steer_max(p, delta)
    if env.shield is not None:
        v_lim = max(env.shield.speed_limit(env.obsb.s_me), 1e-3)
        frac = np.clip(2 * speed / v_lim - 1, -1, 1)
        return np.array([np.clip(steer, -1, 1), frac], np.float32)
    thr = np.clip(1.5 * (speed - me.v) + speed / p["vmax"], -1, 1)
    return np.array([np.clip(steer, -1, 1), thr], np.float32)
