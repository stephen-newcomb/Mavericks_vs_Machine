# =====================================================
# Author: Stephen Newcomb
# Date: 2026-10-12
# Last Updated: 2026-10-28
#
# Program Description:
#     Hand-written safety shield between the policy and the
# motors, in the simulator AND on the real car: speed governor
# for straights and corners, brake-ahead, IMU back-off,
# geofence, cone keep-out zone and a lost-tracking crawl / stop.
# The policy's throttle is a fraction of the speed the shield
# allows.
#
# Additional notes:
#     numpy only (runs on the pi3). The limits come from the
# human driving data and were never loosened to make training
# look better.
# =====================================================

from dataclasses import dataclass

import numpy as np

STOP, LIMITED, OK = "stop", "limited", "ok"


CONE_CORNER_R = 0.198
CAR_HALF_WIDTH = 0.1143
MARKER_AHEAD = 0.085
TIGHTEST_TURN = 0.46
CONE_MARGIN = 0.03


def cone_keepout_geom(corner=CONE_CORNER_R, half_width=CAR_HALF_WIDTH, marker_ahead=MARKER_AHEAD,
                      turn=TIGHTEST_TURN, margin=CONE_MARGIN):
    offtrack = turn - float(np.sqrt(turn ** 2 - marker_ahead ** 2))
    return corner + half_width + offtrack + margin


CONE_KEEPOUT_GEOM = round(cone_keepout_geom(), 3)

@dataclass
# =============================================================
# SAFETY SHIELD LIMITS (DON'T TIP OVER / DON'T BREAK THE TRUCK)
#   V_MAX ........ 1.7 M/S ON THE STRAIGHTS
#   A_LAT_MAX .... 2.0 M/S^2 PLANNED CORNERING LIMIT
#   A_LAT_HARD ... 3.5 M/S^2 MEASURED BY THE MPU-6050 -> BACK OFF
#   IMU_KILL_G ... 3.0 G SPIKE -> STOP (CRASH / ROLLOVER)
#   GEOFENCE ..... 0.7 M OFF THE CENTERLINE -> STOP
# =============================================================
class SafetyConfig:
    v_max: float = 1.7
    a_lat_max: float = 2.0
    brake_plan: float = 1.0
    lookahead: float = 2.0
    a_lat_hard: float = 3.5
    imu_kill_g: float = 3.0
    geofence_lat: float = 0.7
    cone_keepout: float = 0.3
    keepout_lead: float = 0.4
    lost_slow: float = 0.25
    lost_stop: float = 1.0
    crawl_speed: float = 0.5
    speed_kp: float = 0.6
    v_ff: float = 2.8
    accel_ramp: float = 1.0
    overspeed: float = 0.25


# keeps the truck from riding eternal into the garage door
class SafetyShield:
    def __init__(self, course, cfg: SafetyConfig = None, cones=None):
        self.course = course
        self.cfg = cfg or SafetyConfig()
        self.cones = np.array(cones if cones is not None else [course.left, course.right], float)
        c = self.cfg
        self._d = np.arange(0.0, c.lookahead + 1e-9, 0.05)
        self.imu_backoff = 1.0
        self.v_cmd = 0.0
        self.dt = 0.05

    def speed_limit(self, s):
        c = self.cfg
        k = np.abs(self.course.curvature_ahead(s, self._d))
        v_corner = np.where(k > 1e-6, np.sqrt(c.a_lat_max / np.maximum(k, 1e-6)), np.inf)
        v_allowed = np.sqrt(np.minimum(v_corner, 1e3) ** 2 + 2 * c.brake_plan * self._d)
        return float(min(c.v_max, v_allowed.min()))

    def cone_distance(self, v_est, s_est, lat_est, pose=None):
        if pose is not None:
            x, y, h = pose
        else:
            (cx, cy), h = self.course.pose_at(s_est)
            x, y = cx - np.sin(h) * lat_est, cy + np.cos(h) * lat_est
        lead = max(v_est, 0.0) * self.cfg.keepout_lead
        pts = np.array([[x, y], [x + lead * np.cos(h), y + lead * np.sin(h)]])
        d = np.hypot(pts[:, None, 0] - self.cones[None, :, 0], pts[:, None, 1] - self.cones[None, :, 1])
        return float(d.min())

    # policy action in, safe steering + throttle out. hard to acheive with reward alone
    def apply(self, action, v_est, s_est, lat_est, seen_age, a_lat_imu=None, pose=None):
        c = self.cfg
        steer = float(np.clip(action[0], -1, 1))
        v_lim = self.speed_limit(s_est)
        if a_lat_imu is not None and abs(a_lat_imu) > c.a_lat_hard:
            self.imu_backoff = max(0.5, self.imu_backoff - 0.1)
        else:
            self.imu_backoff = min(1.0, self.imu_backoff + 0.02)
        v_lim *= self.imu_backoff
        mode = OK if self.imu_backoff >= 1.0 else LIMITED
        if seen_age > c.lost_slow:
            v_lim, mode = min(v_lim, c.crawl_speed), LIMITED
        if seen_age > c.lost_stop or abs(lat_est) > c.geofence_lat:
            v_lim, mode = 0.0, STOP
        cone = c.cone_keepout > 0 and self.cone_distance(v_est, s_est, lat_est, pose) < c.cone_keepout
        if cone:
            v_lim, mode = 0.0, STOP
        v_des = 0.5 * (float(np.clip(action[1], -1, 1)) + 1.0) * v_lim
        self.v_cmd = min(v_des, self.v_cmd + c.accel_ramp * self.dt)
        if mode == STOP or v_est > v_lim + c.overspeed:
            thr = -1.0
            self.v_cmd = min(self.v_cmd, v_lim)
            if mode != STOP:
                mode = LIMITED
        else:
            thr = c.speed_kp * (self.v_cmd - v_est) + self.v_cmd / c.v_ff
            thr = float(np.clip(thr, -1.0, 1.1 * v_lim / c.v_ff))
        return steer, thr, {"mode": mode, "v_lim": v_lim, "v_des": v_des, "cone": cone}
