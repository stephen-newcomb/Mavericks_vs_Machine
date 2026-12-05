# =====================================================
# Author: Stephen Newcomb
# Date: 2026-10-12
# Last Updated: 2026-10-28
#
# Program Description:
#     ObsBuilder turns raw tracker readings (car poses,
# opponent, shooter, blaster aim) into the 28-number observation
# the policy sees. The exact same code runs in training and on
# the pi3.
#
# Additional notes:
#     numpy only. Speed comes from positions 0.2 s apart, the
# way the real tracker sees it.
# =====================================================

from collections import deque

import numpy as np
from .course import wrap_angle
from .crossing import crossing_points

LOOKAHEAD = (0.3, 0.6, 1.0, 1.5, 2.0)
# =============================================================
# THE 28-NUMBER OBSERVATION (THE STATE THE POLICY SEES)
#   OWN CAR .. SPEED, LAST ACTION, LATERAL OFFSET, HEADING ERROR
#   TRACK .... CURVATURE 0.3 - 2.0 M AHEAD, LAPS LEFT, LEAD
#   OPPONENT . RELATIVE POSITION + VELOCITY, SEEN FLAG
#   SHOOTER .. POSITION, AIM ERROR, AIM SEEN + AGE (PARTIALLY OBSERVED)
#   FLAGS .... ME HALTED, OPPONENT HALTED, ME SEEN
# =============================================================
OBS_NAMES = (
    ["speed", "prev_steer", "prev_throttle", "lateral", "hdg_err_sin", "hdg_err_cos"]
    + [f"curv_{d}" for d in LOOKAHEAD]
    + ["laps_left", "lead",
       "opp_dx", "opp_dy", "opp_dvx", "opp_dvy", "opp_seen",
       "shooter_dx", "shooter_dy", "shooter_dist",
       "aim_err_sin", "aim_err_cos", "aim_seen", "aim_age",
       "me_halted", "opp_halted", "me_seen"]
)
OBS_NAMES_V3 = tuple("blaster_visible" if n == "aim_seen" else n for n in OBS_NAMES)
OBS_NAMES_V4 = OBS_NAMES_V3 + ("ttc_me", "ttc_opp")
OBS_DIM = len(OBS_NAMES)
BLASTER_DEBOUNCE = 0.5
TTC_MAX = 3.0
TTC_VMIN = 0.2


def obs_names(version=1):
    return {3: OBS_NAMES_V3, 4: OBS_NAMES_V4}.get(version, tuple(OBS_NAMES))


def obs_dim(version=1):
    return len(obs_names(version))


def _ego(dx, dy, hdg):
    c, s = np.cos(hdg), np.sin(hdg)
    return c * dx + s * dy, -s * dx + c * dy


class ObsBuilder:
    def __init__(self, course, laps, dt, s_start=0.0, half_width=0.45,
                 vel_alpha=0.5, ref_radius=0.74, version=1):
        if version not in (1, 3, 4):
            raise ValueError(f"unknown observation layout {version}")
        self.version = version
        self.shooter = None
        self.course, self.laps, self.dt = course, laps, dt
        self.cross_s = crossing_points(course)[1] if version == 4 else None
        self.hw, self.alpha, self.ref_r = half_width, vel_alpha, ref_radius
        self.s_me = self.s_opp = s_start % course.length
        self.prog_me = self.prog_opp = 0.0
        self.me = self.opp = None
        self.v_me = 0.0
        self.vel_opp = np.zeros(2)
        self.aim, self.aim_age = None, 10.0
        self.me_age = self.opp_age = 0.0
        self.t = 0.0
        self.me_hist = deque(maxlen=5)
        self.opp_hist = deque(maxlen=5)

    @staticmethod
    def _window_vel(hist):
        if len(hist) < 2 or hist[-1][0] - hist[0][0] < 0.09:
            return None
        (t0, x0, y0), (t1, x1, y1) = hist[0], hist[-1]
        return np.array([x1 - x0, y1 - y0]) / (t1 - t0)

    def _track(self, s_prev, xy):
        L = self.course.length
        s_new, lat, hdg = self.course.project(xy, s_prev, window=0.8)
        ds = (s_new - s_prev + L / 2) % L - L / 2
        return s_new, ds, lat, hdg

    # once per control step, in the sim and on the car
    def update(self, r, prev_action):
        dt = self.dt
        self.t += dt
        me_seen = r["me"] is not None
        if me_seen:
            x, y, h = r["me"]
            self.me_hist.append((self.t, x, y))
            v = self._window_vel(self.me_hist)
            if v is not None:
                self.v_me += self.alpha * (min(float(np.hypot(*v)), 4.0) - self.v_me)
            self.me, self.me_age = (x, y, h), 0.0
            self.s_me, ds, lat, chdg = self._track(self.s_me, (x, y))
            self.prog_me += ds
            self._lat, self._chdg = lat, chdg
        else:
            self.me_age += dt
        if self.me is None:
            raise RuntimeError("Machine never seen: cannot build an observation")
        x, y, h = self.me
        lat, chdg = self._lat, self._chdg

        opp_seen = r["opp"] is not None
        if opp_seen:
            ox, oy, _ = r["opp"]
            self.opp_hist.append((self.t, ox, oy))
            v = self._window_vel(self.opp_hist)
            if v is not None:
                self.vel_opp += self.alpha * (np.clip(v, -4, 4) - self.vel_opp)
            if self.opp is None:
                self.s_opp = self.course.project((ox, oy), self.s_opp, window=self.course.length / 2)[0]
            self.opp, self.opp_age = (ox, oy), 0.0
            self.s_opp, ds, _, _ = self._track(self.s_opp, (ox, oy))
            self.prog_opp += ds
        else:
            self.opp_age += dt

        if r["aim"] is not None:
            self.aim, self.aim_age = r["aim"], 0.0
            if r.get("shooter") is not None:
                self.shooter = r["shooter"]
        else:
            self.aim_age += dt

        L = self.course.length
        he = wrap_angle(h - chdg)
        curv = self.course.curvature_ahead(self.s_me, LOOKAHEAD) * self.ref_r
        laps_left = max(self.laps - self.prog_me / L, 0.0) / self.laps
        lead = np.clip((self.prog_me - self.prog_opp) / L, -1, 1)

        if self.opp is not None:
            odx, ody = _ego(self.opp[0] - x, self.opp[1] - y, h)
            vme = self.v_me * np.array([np.cos(h), np.sin(h)])
            dvx, dvy = _ego(*(self.vel_opp - vme), h)
        else:
            odx = ody = dvx = dvy = 0.0
        shooter = r["shooter"] if self.version == 1 else self.shooter
        if shooter is not None:
            sx, sy = shooter
            sdx, sdy = _ego(sx - x, sy - y, h)
            sdist = np.hypot(sx - x, sy - y)
        else:
            sdx = sdy = sdist = 0.0
        if self.aim is not None and shooter is not None:
            bearing = np.arctan2(y - sy, x - sx)
            ae = wrap_angle(self.aim - bearing)
            ae_s, ae_c = np.sin(ae), np.cos(ae)
        else:
            ae_s, ae_c = 0.0, -1.0
        if self.version == 1:
            aim_flag = float(r["aim"] is not None)
        else:
            aim_flag = float(self.aim is not None and self.aim_age < BLASTER_DEBOUNCE)

        obs = np.array([
            self.v_me / 3.0, prev_action[0], prev_action[1],
            np.clip(lat / self.hw, -3, 3), np.sin(he), np.cos(he),
            *curv,
            laps_left, lead,
            np.clip(odx / 3, -2, 2), np.clip(ody / 3, -2, 2),
            np.clip(dvx / 3, -2, 2), np.clip(dvy / 3, -2, 2), float(opp_seen),
            sdx / 4, sdy / 4, sdist / 4,
            ae_s, ae_c, aim_flag, min(self.aim_age, 2.0) / 2,
            float(r["me_halted"]), float(r["opp_halted"]), float(me_seen),
        ], dtype=np.float32)
        if self.version == 4:
            ttc_opp = (self._ttc(self.s_opp, float(np.hypot(*self.vel_opp)))
                       if self.opp is not None and self.opp_age < 1.0 else 1.0)
            obs = np.append(obs, np.float32([self._ttc(self.s_me, self.v_me), ttc_opp]))
        return obs

    def _ttc(self, s, v):
        if v < TTC_VMIN:
            return 1.0
        d = min((c - s) % self.course.length for c in self.cross_s)
        return min(d / v, TTC_MAX) / TTC_MAX
