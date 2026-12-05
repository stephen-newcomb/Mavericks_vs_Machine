# =====================================================
# Author: Stephen Newcomb
# Date: 2026-10-12
# Last Updated: 2026-10-28
#
# Program Description:
#     The Gymnasium environment for the race: bicycle-model
# cars, a pure-pursuit 'human' opponent, the Nerf shooter
# (reaction time, aim, reload, ammo), darts as moving rays, a
# timed halt on a tag, noisy / delayed / dropped observations,
# and the safety shield in the loop.
#
# Additional notes:
#     make_env() is what train_ppo.py vectorizes (32 copies in
# the fast setup).
# =====================================================

from collections import deque
from dataclasses import replace

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import esc
from .config import DR_SETS, NOMINAL, EnvConfig
from .crossing import crossing_points


ESC_FLOOR_SHARE = 0.3


def esc_accel(car, thr, p, h, pulse_us=None):
    if pulse_us is None:
        if car.esc_map is None:
            u = p.get("esc_floor_u")
            car.esc_map = esc.ThrottleMap("floor" if u is not None and u < ESC_FLOOR_SHARE else "course",
                                          kick=bool(p.get("esc_kick")), dt=h)
        pulse_us = car.esc_map(thr, car.v)
    n = max(1, int(round(p["esc_delay"] / h)))
    if car.esc_q is None or car.esc_q.maxlen != n + 1:
        car.esc_q = deque([esc.NEUTRAL_US] * (n + 1), maxlen=n + 1)
    car.esc_q.append(pulse_us)
    us = car.esc_q[0]
    if us < esc.NEUTRAL_US:
        return -max(p["esc_brake"] * (esc.NEUTRAL_US - us) / (esc.NEUTRAL_US - esc.FLOOR_US), p["esc_coast"])
    if p.get("esc_breakaway") and car.v < 0.05 and (us <= esc.NEUTRAL_US or int(us * 4096 / 20000) < p["esc_breakaway"]):
        return -p["esc_coast"]
    count = int(us * 4096 / 20000) + p["esc_shift"]
    vss = p["esc_scale"] * float(np.interp(count, esc.MAP_COUNTS, esc.MAP_SPEEDS)) if us > esc.NEUTRAL_US else 0.0
    if vss <= 0.0:
        return -p["esc_coast"]
    return float(np.clip((vss - car.v) / p["esc_tau"], -p["esc_coast"], p["accel_max"]))


def machine_steer_max(p, steer):
    r = p["turn_radius_left"] if steer >= 0 else p["turn_radius_right"]
    return np.arctan(p["wheelbase"] / (p["min_turn_radius"] if r is None else r))
from .course import DEFAULT_LEFT, DEFAULT_RIGHT, FigureEight, wrap_angle
from .features import ObsBuilder, obs_dim
from .safety import OK, SafetyShield

INT_PARAMS = {"ammo", "obs_delay_steps", "esc_shift"}
CONE_RADIUS = 0.15
CAR_CONTACT = 0.20


class Car:
    __slots__ = ("x", "y", "yaw", "v", "delta", "halt", "prog", "s", "lat",
                 "finish_t", "tags", "alat", "esc_q", "esc_map")

    def __init__(self, xy, yaw, s):
        self.x, self.y = float(xy[0]), float(xy[1])
        self.yaw, self.v, self.delta = float(yaw), 0.0, 0.0
        self.halt, self.prog, self.s, self.lat = 0.0, 0.0, s, 0.0
        self.finish_t, self.tags = None, 0
        self.alat = 0.0
        self.esc_q = self.esc_map = None


# the whole race. action = [steer, throttle fraction], both in [-1, 1]
class MvMRaceEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: EnvConfig = None):
        self.cfg = cfg or EnvConfig()
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_dim(self.cfg.obs_version),), np.float32)
        self.trace = None
        self.hazard = 1.0

    def set_hazard(self, h):
        self.hazard = float(min(max(h, 0.0), 1.0))

    # domain randomization: new physics + sensor params every race
    def _sample_params(self):
        p = dict(NOMINAL)
        if self.cfg.randomize:
            for k, (lo, hi) in DR_SETS[self.cfg.dr].items():
                p[k] = (int(self.np_random.integers(lo, hi + 1)) if k in INT_PARAMS
                        else float(self.np_random.uniform(lo, hi)))
        return p

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng, c = self.np_random, self.cfg
        p = self.p = self._sample_params()
        if c.esc_static:
            p["esc_breakaway"], p["esc_kick"] = esc.KICK_COUNT, True
        h = self.hazard
        if h < 1.0:
            if p.get("esc_floor_u") is not None:
                p["esc_floor_u"] = p["esc_floor_u"] / max(h, 1e-6)
            if p.get("xgap_prob") is not None:
                p["xgap_prob"] *= h
        if p.get("esc_floor_u") is not None and c.esc_floor_share != ESC_FLOOR_SHARE:
            p["esc_floor_u"] = p["esc_floor_u"] * ESC_FLOOR_SHARE / max(c.esc_floor_share, 1e-6)
        j = p["center_jitter"]
        left = np.array(DEFAULT_LEFT) + rng.normal(0, j, 2) if j else DEFAULT_LEFT
        right = np.array(DEFAULT_RIGHT) + rng.normal(0, j, 2) if j else DEFAULT_RIGHT
        reverse = bool(rng.random() < c.reverse_prob)
        self.course = FigureEight(left, right, p["lobe_radius"], reverse=reverse)
        self.cones = [np.asarray(left, float), np.asarray(right, float)]
        L = self.course.length

        s0 = 0.0
        xy, hdg = self.course.pose_at(s0)
        nrm = np.array([-np.sin(hdg), np.cos(hdg)])
        side = 1 if rng.random() < 0.5 else -1
        self.me = Car(xy + side * 0.15 * nrm, hdg, s0)
        with_opp = c.opponent and (c.opponent_prob >= 1.0 or rng.random() < c.opponent_prob)
        self.opp = Car(xy - side * 0.15 * nrm, hdg, s0) if with_opp else None
        if self.opp is not None and c.opp_random_start > 0 and rng.random() < c.opp_random_start * h:
            so = float(rng.uniform(1.0, L - 1.0))
            oxy, ohdg = self.course.pose_at(so)
            self.opp = Car(oxy, ohdg, so)
        self._xgap_until, self._xgap_armed = -1.0, True
        self._coll_crash = c.collision_crash and (h >= 1.0 or rng.random() < h)
        self._xpts = crossing_points(self.course) if c.opp_yield_prob > 0 else None
        self._opp_yield = None

        self.opp_ofs, self.opp_vnoise = 0.0, 0.0
        self.shooter = np.array([p["shooter_x"], p["shooter_y"]])
        to_course = np.arctan2(*(self.course.crossing - self.shooter)[::-1])
        self.aim = to_course + rng.normal(0, 0.2)
        self.target = "me"
        self.retarget_t = 0.0
        self.cooldown = rng.uniform(0.5, 2.0)
        self.shooter_on = c.shooter and (c.shooter_prob >= 1.0 or rng.random() < c.shooter_prob)
        self.ammo = p["ammo"] if self.shooter_on else 0
        self.hits = {"side": 0, "end": 0, "panel_miss": 0}
        if c.version == 3:
            cb = np.arctan2(*(self.course.crossing - self.shooter)[::-1])
            self.rest_aim = cb
            self.arc_center = cb + np.deg2rad(p["arc_offset"])
            self.aim = cb + rng.normal(0, np.deg2rad(3.0))
            self.aim_int = self.aim
            self.wobble = rng.normal(0, np.deg2rad(p["aim_noise"]))
            self.ambush = bool(rng.random() < p["ambush_prob"])
        self.darts = []
        self.darts_fired = 0
        self.hist = deque(maxlen=32)
        self.t = 0.0
        self.contact = False
        self.prev_action = np.zeros(2, np.float32)
        self._drop = {"me": False, "opp": False}
        self._aim_vis = True

        self.obsb = ObsBuilder(self.course, c.laps, c.dt, s0, c.half_width, version=c.obs_version)
        sc = c.safety
        if c.shield_vmax_range:
            sc = replace(sc, v_max=min(float(rng.uniform(*c.shield_vmax_range)), sc.v_max))
        self.shield = SafetyShield(self.course, sc) if c.shield else None
        self.imu_alat = 0.0
        self.stats = {"v_sum": 0.0, "v_max": 0.0, "alat_max": 0.0, "shield": 0, "n": 0}
        self._push_hist()
        obs = self.obsb.update(self._reading(force_me=True), self.prev_action)
        if self.trace is not None:
            self.trace = []
        return obs, {}

    def _drive(self, car, steer_cmd, thr_cmd, p, dt, machine, pulse_us=None):
        steer_max = np.arctan(p["wheelbase"] / p["min_turn_radius"])
        if machine:
            sc = np.clip(p["steer_gain"] * steer_cmd + p["steer_offset"], -1, 1)
            steer_max = machine_steer_max(p, sc)
            db = p["throttle_deadband"]
            u = 0.0 if abs(thr_cmd) < db else np.sign(thr_cmd) * (abs(thr_cmd) - db) / (1 - db)
            u = float(np.clip(u * p["throttle_gain"], -1, 1))
        else:
            sc, u = float(np.clip(steer_cmd, -1, 1)), float(np.clip(thr_cmd, -1, 1))
        car.delta += (sc * steer_max - car.delta) * (1 - np.exp(-dt / p["steer_tau"]))
        if car.halt > 0:
            a = -p["brake_max"]
        elif machine and p.get("esc_delay") is not None:
            a = esc_accel(car, thr_cmd, p, dt, pulse_us)
        elif u >= 0:
            a = np.clip((u * p["vmax"] - car.v) / p["speed_tau"], -0.5 * p["brake_max"], p["accel_max"])
        else:
            a = u * p["brake_max"]
        car.v = max(0.0, car.v + a * dt)
        k = np.tan(car.delta) / p["wheelbase"]
        if car.v > 0.1 and car.v * car.v * abs(k) > p["lat_accel_max"]:
            k = np.sign(k) * p["lat_accel_max"] / (car.v * car.v)
        car.alat = car.v * car.v * k
        car.yaw = wrap_angle(car.yaw + car.v * k * dt)
        car.x += car.v * np.cos(car.yaw) * dt
        car.y += car.v * np.sin(car.yaw) * dt

    def _opp_controls(self, p, dt):
        o, rng = self.opp, self.np_random
        th = np.exp(-dt / 1.5)
        self.opp_ofs = th * self.opp_ofs + np.sqrt(1 - th * th) * rng.normal(0, p["opp_lateral_noise"])
        self.opp_vnoise = th * self.opp_vnoise + np.sqrt(1 - th * th) * rng.normal(0, p["opp_speed_noise"])
        Ld = 0.35 + 0.3 * o.v
        tgt, thd = self.course.pose_at(o.s + Ld)
        tgt = tgt + self.opp_ofs * np.array([-np.sin(thd), np.cos(thd)])
        alpha = wrap_angle(np.arctan2(tgt[1] - o.y, tgt[0] - o.x) - o.yaw)
        steer_max = np.arctan(p["wheelbase"] / p["min_turn_radius"])
        steer = np.arctan(2 * p["wheelbase"] * np.sin(alpha) / Ld) / steer_max
        kr = min(1.0, abs(self.course.curvature_ahead(o.s + 0.5, (0.0,))[0]) * self.course.radius)
        v_des = max(0.2, p["opp_speed"] * (1 + 0.5 * (1 - kr)) * (1 + self.opp_vnoise))
        if self._xpts is not None:
            v_des = self._opp_yield_speed(o, v_des, rng)
        thr = np.clip(2.0 * (v_des - o.v) + v_des / p["vmax"], -1, 1)
        return steer, thr

    def _opp_yield_speed(self, o, v_des, rng):
        (X, cs), L, me = self._xpts, self.course.length, self.me
        d_o, c_o = min(((c - o.s) % L, c) for c in cs)
        if d_o > 1.6:
            self._opp_yield = None
            return v_des
        if self._opp_yield is None or self._opp_yield[0] != c_o:
            self._opp_yield = (c_o, rng.random() < self.cfg.opp_yield_prob)
        if not self._opp_yield[1]:
            return v_des
        d_me, c_me = min(((c - me.s) % L, c) for c in cs)
        in_zone = np.hypot(me.x - X[0], me.y - X[1]) < 0.5
        if in_zone or (c_me != c_o and d_me < 1.8):
            return min(v_des, max(0.0, 1.2 * (d_o - 0.6)))
        return v_des

    def _shooter_step(self, p, dt):
        rng = self.np_random
        cars = {"me": self.me, "opp": self.opp}
        self.retarget_t -= dt
        if self.retarget_t <= 0 or cars.get(self.target) is None:
            self.target = "me" if (self.opp is None or rng.random() < p["target_machine_prob"]) else "opp"
            self.retarget_t = rng.uniform(3.0, 8.0)
        if cars[self.target].halt > 0 and self.opp is not None:
            self.target = "opp" if self.target == "me" else "me"
        k = min(int(round(p["reaction_time"] / dt)), len(self.hist) - 1)
        snap = self.hist[-1 - k][self.target]
        tx, ty, tyaw, tv = snap
        rng_to = np.hypot(tx - self.shooter[0], ty - self.shooter[1])
        lead = p["lead_fraction"] * tv * rng_to / p["dart_speed"]
        tx, ty = tx + lead * np.cos(tyaw), ty + lead * np.sin(tyaw)
        desired = np.arctan2(ty - self.shooter[1], tx - self.shooter[0])
        err = wrap_angle(desired - self.aim)
        step = np.deg2rad(p["swing_rate"]) * dt
        self.aim = wrap_angle(self.aim + np.clip(err, -step, step)
                              + rng.normal(0, np.deg2rad(p["aim_jitter"])))
        self.cooldown -= dt
        if (self.ammo > 0 and self.cooldown <= 0 and rng_to < p["dart_range"]
                and abs(wrap_angle(desired - self.aim)) < np.deg2rad(p["fire_tolerance"])
                and rng.random() < p["fire_rate"] * dt):
            d = self.aim + rng.normal(0, np.deg2rad(p["dart_spread"]))
            self.darts.append([self.shooter[0], self.shooter[1], np.cos(d), np.sin(d), 0.0])
            self.ammo -= 1
            self.darts_fired += 1
            self.cooldown = p["reload_time"]

    def _choose_target(self, p, dt):
        rng = self.np_random
        cars = {"me": self.me, "opp": self.opp}
        self.retarget_t -= dt
        if self.retarget_t <= 0 or cars.get(self.target) is None:
            self.target = "me" if (self.opp is None or rng.random() < p["target_machine_prob"]) else "opp"
            self.retarget_t = rng.uniform(3.0, 8.0)
            self.ambush = bool(rng.random() < p["ambush_prob"])
        if cars[self.target].halt > 0 and self.opp is not None:
            self.target = "opp" if self.target == "me" else "me"

    # seated shooter: leads the target by its recent velocity, limited swing rate
    def _shooter_step_v3(self, p, dt):
        rng = self.np_random
        self._choose_target(p, dt)
        k = min(int(round(p["reaction_time"] / dt)), len(self.hist) - 1)
        w = min(max(1, int(round(p["lead_window"] / dt))), len(self.hist) - 1 - k)
        tx, ty, _, _ = self.hist[-1 - k][self.target]
        if w >= 1:
            ox, oy, _, _ = self.hist[-1 - k - w][self.target]
            vx, vy = (tx - ox) / (w * dt), (ty - oy) / (w * dt)
        else:
            vx = vy = 0.0
        rng_to = np.hypot(tx - self.shooter[0], ty - self.shooter[1])
        tau = p["lead_gain"] * (p["reaction_time"] + rng_to / p["dart_speed"])
        px, py = tx + vx * tau, ty + vy * tau
        desired = np.arctan2(py - self.shooter[1], px - self.shooter[0])
        half = np.deg2rad(p["arc_half"])
        rel = wrap_angle(desired - self.arc_center)
        in_arc = abs(rel) <= half
        if self.ambush:
            goal = self.rest_aim
        else:
            goal = self.arc_center + np.clip(rel, -half, half)
        err = wrap_angle(goal - self.aim_int)
        step = np.deg2rad(p["swing_rate"]) * dt
        self.aim_int = wrap_angle(self.aim_int + np.clip(err, -step, step)
                                  + rng.normal(0, np.deg2rad(p["aim_jitter"])))
        a = np.exp(-dt / p["aim_noise_tau"])
        self.wobble = a * self.wobble + np.sqrt(1 - a * a) * rng.normal(0, np.deg2rad(p["aim_noise"]))
        self.aim = wrap_angle(self.aim_int + self.wobble)
        self.cooldown -= dt
        lined_up = abs(wrap_angle(desired - self.aim_int)) < np.deg2rad(p["fire_tolerance"])
        rate = 10.0 if self.ambush else p["fire_rate"]
        if (self.ammo > 0 and self.cooldown <= 0 and in_arc and rng_to < p["dart_range"] and lined_up
                and rng.random() < rate * dt):
            d = self.aim + rng.normal(0, np.deg2rad(p["dart_spread"]))
            self.darts.append([self.shooter[0], self.shooter[1], np.cos(d), np.sin(d), 0.0])
            self.ammo -= 1
            self.darts_fired += 1
            self.cooldown = p["reload_time"]

    @staticmethod
    def _box_entry(px, py, dx, dy, step, hl, hw):
        t0, t1, face = -np.inf, np.inf, None
        for p0, d0, half, f in ((px, dx, hl, "end"), (py, dy, hw, "side")):
            if abs(d0) < 1e-12:
                if abs(p0) > half:
                    return None
                continue
            a, b = sorted(((-half - p0) / d0, (half - p0) / d0))
            if a > t0:
                t0, face = a, f
            t1 = min(t1, b)
        if t0 > t1 or t1 < 0 or t0 > step:
            return None
        return max(t0, 0.0), face == "side"

    def _darts_step_v3(self, p, dt):
        keep = []
        cars = [c for c in (self.me, self.opp) if c is not None]
        hl, hw = p["car_len"] / 2, p["car_width"] / 2
        for d in self.darts:
            x0, y0 = d[0], d[1]
            step = p["dart_speed"] * dt
            best = None
            for car in cars:
                c, s = np.cos(car.yaw), np.sin(car.yaw)
                rx, ry = x0 - car.x, y0 - car.y
                hit = self._box_entry(c * rx + s * ry, -s * rx + c * ry, c * d[2] + s * d[3],
                                      -s * d[2] + c * d[3], step, hl, hw)
                if hit is not None and (best is None or hit[0] < best[0]):
                    best = (hit[0], hit[1], car, c * rx + s * ry + hit[0] * (c * d[2] + s * d[3]))
            if best is not None:
                _, side, car, x_hit = best
                if not side:
                    self.hits["end"] += car is self.me
                elif abs(x_hit) > p["panel_len"] / 2:
                    self.hits["panel_miss"] += car is self.me
                else:
                    self.hits["side"] += car is self.me
                    if car.halt <= 0 and self.np_random.random() < p["switch_reliability"]:
                        car.halt = p["halt_time"]
                        car.tags += 1
                continue
            d[0], d[1], d[4] = x0 + d[2] * step, y0 + d[3] * step, d[4] + step
            if d[4] < p["dart_range"]:
                keep.append(d)
        self.darts = keep

    def _darts_step(self, p, dt):
        if self.cfg.version == 3:
            return self._darts_step_v3(p, dt)
        keep = []
        cars = [c for c in (self.me, self.opp) if c is not None]
        for d in self.darts:
            x0, y0 = d[0], d[1]
            step = p["dart_speed"] * dt
            x1, y1 = x0 + d[2] * step, y0 + d[3] * step
            hit = None
            for car in cars:
                px, py = car.x - x0, car.y - y0
                t = np.clip(px * d[2] + py * d[3], 0, step)
                if np.hypot(px - t * d[2], py - t * d[3]) < p["hit_radius"]:
                    hit = car
                    break
            if hit is not None:
                if hit.halt <= 0 and self.np_random.random() < p["switch_reliability"]:
                    hit.halt = p["halt_time"]
                    hit.tags += 1
                continue
            d[0], d[1], d[4] = x1, y1, d[4] + step
            if d[4] < p["dart_range"]:
                keep.append(d)
        self.darts = keep

    def _push_hist(self):
        snap = {"me": (self.me.x, self.me.y, self.me.yaw, self.me.v)}
        if self.opp is not None:
            snap["opp"] = (self.opp.x, self.opp.y, self.opp.yaw, self.opp.v)
        snap["aim"] = self.aim
        snap["me_halted"] = self.me.halt > 0
        snap["opp_halted"] = self.opp is not None and self.opp.halt > 0
        self.hist.append(snap)

    def _reading(self, force_me=False):
        p, rng = self.p, self.np_random
        k = p["obs_delay_steps"]
        if k > 0 and rng.random() < 0.15:
            k += int(rng.integers(-1, 2))
        k = int(np.clip(k, 0, len(self.hist) - 1))
        snap = self.hist[-1 - k]

        if key_gap := (p.get("xgap_prob") is not None):
            dx = np.hypot(self.me.x - self.course.crossing[0], self.me.y - self.course.crossing[1])
            if dx < 0.4 and self._xgap_armed:
                self._xgap_armed = False
                if rng.random() < p["xgap_prob"]:
                    self._xgap_until = self.t + float(rng.uniform(1.0, 3.0))
            elif dx > 0.8:
                self._xgap_armed = True

        def seen(key):
            if key_gap and key == "me" and self.t < self._xgap_until:
                return False
            stay = 0.7 if self._drop[key] else 0.0
            self._drop[key] = rng.random() < max(stay, p["car_dropout"])
            return not self._drop[key]

        def noisy(s):
            return (s[0] + rng.normal(0, p["pos_noise"]), s[1] + rng.normal(0, p["pos_noise"]),
                    wrap_angle(s[2] + rng.normal(0, np.deg2rad(p["hdg_noise_deg"]))))

        me = noisy(snap["me"]) if (force_me or seen("me")) else None
        opp = noisy(snap["opp"]) if ("opp" in snap and seen("opp")) else None
        self._aim_vis = rng.random() < (p["aim_stay"] if self._aim_vis else 0.0) or rng.random() < p["aim_visible"]
        aim = None
        if self.shooter_on and self._aim_vis:
            aim = wrap_angle(snap["aim"] + rng.normal(0, np.deg2rad(1.0)))
        return {"me": me, "opp": opp, "shooter": tuple(self.shooter), "aim": aim,
                "me_halted": snap["me_halted"], "opp_halted": snap["opp_halted"]}

    def _update_progress(self, car):
        L = self.course.length
        s_new, lat, _ = self.course.project((car.x, car.y), car.s, window=0.8)
        ds = (s_new - car.s + L / 2) % L - L / 2
        car.s, car.lat = s_new, lat
        car.prog += ds
        return ds

    def step(self, action):
        c, p, w = self.cfg, self.p, self.cfg.reward
        a = np.clip(np.asarray(action, np.float32), -1, 1)
        L = self.course.length
        h = c.dt / c.substeps
        prog0 = self.me.prog
        opp_cmd = self._opp_controls(p, c.dt) if self.opp is not None else None
        tags0 = self.me.tags
        new_contact = False
        shield_hit = cone_stop = False
        if self.shield is not None:
            ob = self.obsb
            steer, thr, sinfo = self.shield.apply(a, ob.v_me, ob.s_me, ob._lat, ob.me_age, self.imu_alat,
                                                  pose=ob.me)
            shield_hit = sinfo["mode"] != OK
            cone_stop = sinfo["cone"]
        else:
            steer, thr = float(a[0]), float(a[1])
        for _ in range(c.substeps):
            self._drive(self.me, steer, thr, p, h, machine=True)
            if self.opp is not None:
                self._drive(self.opp, *opp_cmd, p, h, machine=False)
            self._darts_step(p, h)
            for car in (self.me, self.opp):
                if car is not None and car.halt > 0:
                    car.halt = max(0.0, car.halt - h)
            if self.opp is not None:
                touching = np.hypot(self.me.x - self.opp.x, self.me.y - self.opp.y) < CAR_CONTACT
                if touching and not self.contact:
                    new_contact = True
                    self.me.v *= 0.3
                    self.opp.v *= 0.3
                self.contact = touching
        self._update_progress(self.me)
        if self.opp is not None:
            self._update_progress(self.opp)
        self.imu_alat = self.me.alat + self.np_random.normal(0, p["imu_noise"])
        st = self.stats
        st["n"] += 1; st["v_sum"] += self.me.v; st["shield"] += int(shield_hit)
        st["v_max"] = max(st["v_max"], self.me.v); st["alat_max"] = max(st["alat_max"], abs(self.me.alat))
        if self.shooter_on:
            if c.version == 3:
                self._shooter_step_v3(p, c.dt)
            else:
                self._shooter_step(p, c.dt)
        self.t += c.dt

        # =============================================================
        # REWARD, EVERY 50 MS STEP (WEIGHTS IN config.py RewardConfig)
        #   + PROGRESS  - TIME  - TAGS  - OFF TRACK  - JERKY ACTIONS
        #   - CORNERING ABOVE 1.5 M/S^2 (DON'T TIP OVER)
        # =============================================================
        r = w.progress * (self.me.prog - prog0) / L
        r -= w.time * c.dt
        r -= w.tag * (self.me.tags - tags0)
        excess = max(0.0, abs(self.me.lat) - c.half_width)
        r -= w.off_track * excess * c.dt
        r -= w.smooth * float(np.sum((a - self.prev_action) ** 2))
        if new_contact:
            r -= w.collision
        if w.no_progress and self.me.v < 0.3 and self.me.halt <= 0:
            r -= w.no_progress * c.dt
        r -= w.lat_accel * max(0.0, abs(self.me.alat) - w.lat_accel_soft) ** 2 * c.dt
        if shield_hit:
            r -= w.shield
        if w.center_zone and self.shooter_on and np.hypot(
                self.me.x - self.course.crossing[0], self.me.y - self.course.crossing[1]) < w.center_radius:
            r -= w.center_zone

        # crash = terminated (no bootstrap), 150 s limit = truncated (SB3 bootstraps V(s'))
        terminated = truncated = False
        keepout = c.safety.cone_keepout if self.shield is not None else CONE_RADIUS
        crashed = cone_stop or abs(self.me.lat) > c.crash_width or any(
            np.hypot(self.me.x - k[0], self.me.y - k[1]) < max(CONE_RADIUS, keepout) for k in self.cones)
        collided = False
        if self._coll_crash and new_contact:
            X = self.course.crossing
            dh = abs(wrap_angle(self.me.yaw - self.opp.yaw))
            collided = (dh > np.radians(60) and np.hypot(self.me.x - X[0], self.me.y - X[1]) < 0.6)
        crashed = crashed or collided
        if crashed:
            r -= w.crash
            terminated = True
        if self.opp is not None and self.opp.finish_t is None and self.opp.prog >= c.laps * L:
            self.opp.finish_t = self.t
        if self.me.prog >= c.laps * L:
            self.me.finish_t = self.t
            r += w.finish
            if self.opp is None and c.opponent_prob >= 1.0 or self.opp is not None and self.opp.finish_t is None:
                r += w.win
            terminated = True
        if not terminated and self.t >= c.max_time:
            truncated = True

        self.prev_action = a
        self._push_hist()
        obs = self.obsb.update(self._reading(), a)
        if self.trace is not None:
            self.trace.append((self.t, self.me.x, self.me.y, self.opp.x if self.opp else np.nan,
                               self.opp.y if self.opp else np.nan, self.aim, self.me.halt > 0,
                               self.opp.halt > 0 if self.opp else False, a[0], a[1], self.me.v))
        info = {}
        if terminated or truncated:
            info = {
                "finished": self.me.finish_t is not None,
                "won": self.me.finish_t is not None and (self.opp is None or self.opp.finish_t is None),
                "crashed": crashed,
                "collided": bool(collided),
                "race_time": self.me.finish_t if self.me.finish_t is not None else np.nan,
                "laps": self.me.prog / L,
                "tags_machine": self.me.tags,
                "tags_mavericks": self.opp.tags if self.opp else 0,
                "darts_fired": self.darts_fired,
                "shooter_on": self.shooter_on,
                "cone_stop": bool(crashed and (cone_stop or min(np.hypot(self.me.x - k[0], self.me.y - k[1])
                                                               for k in self.cones) < max(CONE_RADIUS, keepout))),
                "dart_hits_side": self.hits["side"], "dart_hits_end": self.hits["end"],
                "dart_hits_off_panel": self.hits["panel_miss"],
                "max_speed": self.stats["v_max"],
                "mean_speed": self.stats["v_sum"] / max(self.stats["n"], 1),
                "max_lat_accel": self.stats["alat_max"],
                "shield_rate": self.stats["shield"] / max(self.stats["n"], 1),
            }
        return obs, float(r), terminated, truncated, info


def make_env(cfg=None, seed=None):
    def _f():
        env = MvMRaceEnv(cfg)
        env.reset(seed=seed)
        return env
    return _f
