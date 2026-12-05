# =====================================================
# Author: Stephen Newcomb
# Date: 2026-10-25
# Last Updated: 2026-10-25
#
# Program Description:
#     Helpers for the center crossing of the figure-eight: where
# the two straights intersect, locating a car on the course, and
# the scripted 'yield at the crossing' rule.
#
# Additional notes:
#     Used by the scripted baseline and by pi3/drive.py in
# scripted mode.
# =====================================================

import math

import numpy as np

from .course import wrap_angle


def locate(course, x, y, hdg):
    d = np.hypot(course.xy[:, 0] - x, course.xy[:, 1] - y)
    cost = d + 0.5 * np.abs(wrap_angle(course.heading - hdg))
    j = int(np.argmin(cost))
    rel = np.array([x, y]) - course.xy[j]
    lat = -np.sin(course.heading[j]) * rel[0] + np.cos(course.heading[j]) * rel[1]
    return float(course.s[j]), float(lat), float(wrap_angle(hdg - course.heading[j]))


def crossing_points(course, tol=0.02):
    x = (course.left + course.right) / 2
    d = np.hypot(course.xy[:, 0] - x[0], course.xy[:, 1] - x[1])
    out = []
    for i in np.argsort(d):
        if d[i] > tol:
            break
        if all(abs(course.s[i] - s0) > 0.5 for s0 in out):
            out.append(float(course.s[i]))
    return x, out


# scripted driver only: slow down if the other car gets to the crossing first
def crossing_yield(obsb, speed, crossing, cross_s, state, zone=0.35, car=0.3, buffer=0.4, gap=0.1,
                   brake=1.0, delay=0.3, look=3.0, horizon=5.0):
    v_ok, why = _crossing_yield(obsb, speed, crossing, cross_s, state.get("yield", False), zone, car,
                                buffer, gap, brake, delay, look, horizon)
    state["yield"] = why is not None
    return v_ok, why


def _crossing_yield(obsb, speed, crossing, cross_s, yielding, zone, car, buffer, gap, brake, delay, look,
                    horizon):
    L = obsb.course.length
    d_me, c_me = min(((c - obsb.s_me) % L, c) for c in cross_s)
    v = obsb.v_me
    room = d_me - zone - gap
    committed = not yielding and room < v * delay + v * v / (2 * brake) and v > 0.15
    if obsb.opp is None or obsb.opp_age > 0.5 or d_me > look or committed or d_me < zone:
        return speed, None
    ox, oy = obsb.opp
    v_opp = float(np.hypot(*obsb.vel_opp))
    if v_opp < 0.15:
        if np.hypot(ox - crossing[0], oy - crossing[1]) > zone + car:
            return speed, None
        o_in, o_out = 0.0, float("inf")
    else:
        s_o, _, _ = locate(obsb.course, ox, oy, math.atan2(obsb.vel_opp[1], obsb.vel_opp[0]))
        dd, c_o = min((((c - s_o + L / 2) % L) - L / 2, c) for c in cross_s
                      if ((c - s_o + L / 2) % L) - L / 2 > -(zone + car))
        if c_o == c_me:
            return speed, None
        o_in, o_out = max(dd - zone, 0.0) / v_opp, (dd + zone + car) / v_opp
    if o_in > horizon:
        return speed, None
    m_out = (d_me + zone + car) / max(v, 0.3, 0.7 * speed)
    if m_out + buffer <= o_in:
        return speed, None
    v_ok = min(speed, max(0.0, (d_me - zone) / (o_out + buffer)) if np.isfinite(o_out) else 0.0,
               float(np.sqrt(2 * brake * max(room - v * delay, 0.0))))
    if room < 0.05:
        v_ok = 0.0
    return v_ok, f"yield: Mavericks in the crossing {o_in:.1f}-{o_out:.1f} s, Machine would be out at {m_out:.1f} s"
