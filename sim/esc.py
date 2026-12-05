# =====================================================
# Author: Stephen Newcomb
# Date: 2026-10-25
# Last Updated: 2026-11-07
#
# Program Description:
#     Throttle model of the Machine's ESC, measured on the
# garage floor: the dead zone, PWM count -> speed, and the
# start-up kick that gets the truck over static friction. Shared
# by the simulator and pi3/drive.py so both map throttle the
# same way.
#
# Additional notes:
#     The real ESC does nothing below ~1600 us, more than half
# of the pulse range.
# =====================================================

import math

import numpy as np

NEUTRAL_US, FLOOR_US, CEILING_US = 1500, 1400, 1650
MIN_REQUEST = 0.02
BRAKE_MIN_SPEED = 0.2
V_FF = 2.8
START_US, FULL_US = 1605, 1675
# measured PCA9685 count -> floor speed (m/s). guzzoline in, speed out
MAP_COUNTS = (328, 329, 330, 331, 332, 333, 335, 337)
MAP_SPEEDS = (0.0, 0.70, 0.90, 1.20, 1.40, 1.53, 2.02, 2.40)
TOP_COUNT = int(CEILING_US * 4096 / 20000)
KICK_COUNT, KICK_TIME, KICK_BELOW, KICK_REST = 331, 0.3, 0.1, 0.5


def count_us(count):
    return (count + 0.5) * 20000 / 4096


class ThrottleMap:

    def __init__(self, mapping="course", kick=False, dt=0.05, kick_count=KICK_COUNT):
        if mapping not in ("course", "floor"):
            raise ValueError(mapping)
        self.mapping, self.err = mapping, 0.0
        self.kick, self.dt, self.kick_count = kick, dt, min(int(kick_count), TOP_COUNT)
        self.kick_left = self.kick_wait = 0.0
        self.kicking = False
        self.forced = False

    def force_kick(self):
        self.forced = True

    def fractional_count(self, thr):
        return float(np.interp(thr * V_FF, MAP_SPEEDS, MAP_COUNTS))

    def __call__(self, thr, v_est):
        if thr >= MIN_REQUEST:
            if self.mapping == "floor":
                us = START_US + thr * (FULL_US - START_US)
            else:
                c = min(self.fractional_count(thr), TOP_COUNT)
                k = math.floor(c + self.err)
                self.err += c - k
                us = count_us(min(k, TOP_COUNT))
            us = self._kick(us, v_est)
            return int(round(min(max(us, FLOOR_US), CEILING_US)))
        self.err, self.kick_left, self.kicking = 0.0, 0.0, False
        if thr >= 0 or v_est <= BRAKE_MIN_SPEED:
            return NEUTRAL_US
        return int(round(min(max(NEUTRAL_US + thr * (NEUTRAL_US - FLOOR_US), FLOOR_US), CEILING_US)))

    # short burst to break static friction, then back to the request
    def _kick(self, us, v_est):
        self.kicking = False
        if self.forced:
            self.forced, self.kick_left, self.kick_wait = False, KICK_TIME, 0.0
        if not self.kick and self.kick_left <= 0:
            return us
        self.kick_wait = max(0.0, self.kick_wait - self.dt)
        if self.kick and self.kick_left <= 0 and self.kick_wait <= 0 and v_est < KICK_BELOW:
            self.kick_left = KICK_TIME
        if self.kick_left <= 0:
            return us
        self.kick_left -= self.dt
        if self.kick_left <= 1e-9:
            self.kick_left, self.kick_wait = 0.0, KICK_REST
        self.err, self.kicking = 0.0, True
        return max(us, count_us(self.kick_count))
