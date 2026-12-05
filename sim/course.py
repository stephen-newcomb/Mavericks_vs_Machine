# =====================================================
# Author: Stephen Newcomb
# Date: 2026-10-12
# Last Updated: 2026-10-12
#
# Program Description:
#     Figure-eight course geometry: two circular lobes around
# the cones joined by two straights, fitted to the tracker log
# of the kids driving. Gives the centerline pose, progress (arc
# length) and the curvature ahead.
#
# Additional notes:
#     numpy only, it also runs on the pi3.
# =====================================================

import numpy as np

DEFAULT_LEFT = (-0.44, 0.70)
DEFAULT_RIGHT = (2.19, 0.89)
DEFAULT_RADIUS = 0.74


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# left lobe CCW, right lobe CW, one lap ~10.8 m
class FigureEight:
    def __init__(self, left=DEFAULT_LEFT, right=DEFAULT_RIGHT, radius=DEFAULT_RADIUS,
                 reverse=False, ds=0.005):
        c1 = np.asarray(left, float)
        c2 = np.asarray(right, float)
        self.left, self.right, self.radius = c1, c2, float(radius)
        D = np.linalg.norm(c2 - c1)
        h = D / 2
        if radius >= h:
            raise ValueError("lobes overlap: radius must be < half the cone spacing")
        phi = np.arcsin(radius / h)
        u = (c2 - c1) / D
        rot = np.array([[u[0], -u[1]], [u[1], u[0]]])
        mid = (c1 + c2) / 2

        d1 = np.array([np.cos(phi), np.sin(phi)])
        d2 = np.array([np.cos(phi), -np.sin(phi)])
        hc = h * np.cos(phi)
        pts, curv = [], []

        def line(a, b):
            n = max(int(np.linalg.norm(b - a) / ds), 2)
            t = np.linspace(0, 1, n, endpoint=False)[:, None]
            pts.append(a + t * (b - a)); curv.append(np.zeros(n))

        def arc(center, a0, a1, cw):
            sweep = (a0 - a1) % (2 * np.pi) if cw else (a1 - a0) % (2 * np.pi)
            n = max(int(sweep * radius / ds), 2)
            t = np.linspace(0, 1, n, endpoint=False)
            ang = a0 - sweep * t if cw else a0 + sweep * t
            pts.append(center + radius * np.c_[np.cos(ang), np.sin(ang)])
            curv.append(np.full(n, -1 / radius if cw else 1 / radius))

        cl, cr = np.array([-h, 0.0]), np.array([h, 0.0])
        pL1, pR1 = -hc * d1, hc * d1
        pR2, pL2 = hc * d2, -hc * d2
        ang = lambda p, c: np.arctan2(p[1] - c[1], p[0] - c[0])
        line(pL1, pR1)
        arc(cr, ang(pR1, cr), ang(pR2, cr), cw=True)
        line(pR2, pL2)
        arc(cl, ang(pL2, cl), ang(pL1, cl), cw=False)

        p = np.concatenate(pts) @ rot.T + mid
        k = np.concatenate(curv)
        if reverse:
            p, k = p[::-1].copy(), -k[::-1].copy()
        seg = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
        self.xy = p
        self.kappa = k
        self.s = np.concatenate([[0.0], np.cumsum(seg[:-1])])
        self.length = float(seg.sum())
        tang = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
        self.heading = np.arctan2(tang[:, 1], tang[:, 0])
        self.n = len(p)
        self.ds = self.length / self.n
        self.crossing = mid

    def index_at(self, s):
        return int(round((s % self.length) / self.ds)) % self.n

    def pose_at(self, s):
        i = self.index_at(s)
        return self.xy[i].copy(), float(self.heading[i])

    # nearest centerline point around s_guess -> (s, lateral offset)
    def project(self, xy, s_guess, window=1.0):
        i0 = self.index_at(s_guess)
        w = int(window / self.ds)
        idx = (np.arange(i0 - w, i0 + w + 1)) % self.n
        d = self.xy[idx] - np.asarray(xy)
        j = idx[np.argmin((d * d).sum(1))]
        hdg = self.heading[j]
        rel = np.asarray(xy) - self.xy[j]
        lat = -np.sin(hdg) * rel[0] + np.cos(hdg) * rel[1]
        return float(self.s[j]), float(lat), float(hdg)

    def curvature_ahead(self, s, dists):
        return np.array([self.kappa[self.index_at(s + d)] for d in dists])
