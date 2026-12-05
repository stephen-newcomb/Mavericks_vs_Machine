#!/usr/bin/env python3
# =====================================================
# Author: Stephen Newcomb
# Date: 2026-10-24
# Last Updated: 2026-10-25
#
# Program Description:
#     Quick summary of a tracker log (pi4) or a drive log (pi3)
# right after a garage session: how often each car was seen,
# dropouts, speeds, and for drive logs the telemetry link, loop
# timing and what the safety shield did.
#
# Additional notes:
#     numpy + standard library only. deploy.sh copies it to both
# Pis.
# =====================================================

"""Quick summary of a tracker log (pi4/track.py --log) or a drive log (pi3/drive.py).

    python3 ~/mvm/scripts/log_summary.py              # newest ~/mvm/logs/run_*.csv (pi4)
    python3 ~/mvm/scripts/log_summary.py run.csv --bin 0.5
    python3 ~/mvm/scripts/log_summary.py --drive      # newest ~/mvm/logs/drive_*.csv (pi3)
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np

CARS = (("Machine", "m"), ("Mavericks", "v"))
SEGMENTS = ("straight to right lobe", "right lobe", "straight to left lobe", "left lobe")
ESC_COUNTS, ESC_SPEEDS = (327, 329, 331, 333, 335), (0.0, 0.42, 0.95, 1.09, 1.44)


def esc_speed(us):
    return float(np.interp(int(us * 4096 / 20000), ESC_COUNTS, ESC_SPEEDS))


def course():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    try:
        from sim.course import FigureEight
    except ImportError:
        return None
    return FigureEight()


def where(crs, s):
    k = crs.kappa
    bounds = [0] + [i for i in range(1, crs.n) if np.sign(k[i]) != np.sign(k[i - 1])] + [crs.n]
    i = crs.index_at(s)
    for j in range(min(len(bounds) - 1, len(SEGMENTS))):
        if bounds[j] <= i < bounds[j + 1]:
            return f"{SEGMENTS[j]}, {(i - bounds[j]) / (bounds[j + 1] - bounds[j]):.0%} through"
    return SEGMENTS[-1]


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def load(path):
    with open(path, newline="") as f:
        lines = f.read().splitlines()
    notes = [ln[1:].strip() for ln in lines if ln.startswith("#")]
    rows = list(csv.DictReader(ln for ln in lines if not ln.startswith("#")))
    if not rows:
        raise SystemExit(f"{path}: no data rows")
    cols, text = {}, {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        cols[k] = np.array([_num(v) if v not in ("", None) else np.nan for v in vals])
        text[k] = vals
    for a, b in (("b_x", "b_px"), ("b_y", "b_py")):
        if a not in cols and b in cols:
            cols[a] = cols[b]
    return cols, text, notes


def runs(mask):
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def speeds(t, x, y, h=0.2):
    k = ~np.isnan(x)
    t, x, y = t[k], x[k], y[k]
    j = np.searchsorted(t, t + h)
    ok = j < len(t)
    i, j = np.nonzero(ok)[0], j[ok]
    dt = t[j] - t[i]
    good = (dt > 0.5 * h) & (dt < 1.5 * h)
    i, j, dt = i[good], j[good], dt[good]
    return np.hypot(x[j] - x[i], y[j] - y[i]) / dt


def summarize_car(name, t, x, y, bin_w):
    seen = ~np.isnan(x)
    print(f"\n{name}")
    if not seen.any():
        print("  never seen")
        return
    first, last = np.nonzero(seen)[0][[0, -1]]
    span = t[last] - t[first]
    inside = seen[first:last + 1]
    print(f"  seen in {seen.mean():.1%} of all frames, {inside.mean():.1%} between first and last sighting "
          f"({span:.0f} s)")
    gaps = []
    for a, b in runs(~inside):
        a, b = a + first, b + first
        gaps.append((t[b] - t[a - 1], x[a - 1], x[b]))
    if not gaps:
        print("  no dropouts")
    else:
        d = np.array([g[0] for g in gaps])
        long_ = d > 0.25
        print(f"  dropouts: {len(d)} ({len(d) / max(span, 1e-6) * 60:.1f} per minute); longer than 0.25 s: "
              f"{long_.sum()} ({long_.sum() / max(span, 1e-6) * 60:.1f} per minute)")
        print(f"  dropout length: median {np.median(d):.2f} s, 90th pct {np.percentile(d, 90):.2f} s, "
              f"longest {d.max():.2f} s")
        i = int(np.argmax(d))
        print(f"  longest dropout: {d[i]:.2f} s, last seen at x = {gaps[i][1]:+.2f}, back at x = {gaps[i][2]:+.2f}")
        xs = np.array([g[1] for g in gaps])
        lo = np.floor(np.nanmin(x) / bin_w) * bin_w
        edges = np.arange(lo, np.nanmax(x) + bin_w, bin_w)
        seen_cnt, _ = np.histogram(x[seen], edges)
        n_all, _ = np.histogram(xs, edges)
        n_long, _ = np.histogram(xs[long_], edges)
        t_lost, _ = np.histogram(xs, edges, weights=d)
        print(f"  by x of the last position seen ({bin_w:g} m bins):")
        print(f"    {'x from':>7s} {'to':>6s} {'frames seen':>11s} {'dropouts':>8s} {'>0.25 s':>7s} {'time lost':>9s}")
        for k in range(len(edges) - 1):
            if seen_cnt[k] or n_all[k]:
                print(f"    {edges[k]:+7.2f} {edges[k + 1]:+6.2f} {seen_cnt[k]:11d} {n_all[k]:8d} {n_long[k]:7d} "
                      f"{t_lost[k]:8.1f}s")
    v = speeds(t, x, y)
    if len(v):
        p = np.percentile(v, [10, 25, 50, 75, 90, 99])
        print(f"  speed (m/s, from positions 0.2 s apart, n {len(v)}): p10 {p[0]:.2f}  p25 {p[1]:.2f}  "
              f"median {p[2]:.2f}  p75 {p[3]:.2f}  p90 {p[4]:.2f}  p99 {p[5]:.2f}  max {v.max():.2f}")
        print(f"  standing still (< 0.1 m/s): {np.mean(v < 0.1):.0%} of samples")


def imu_axes(c):
    if "imu_x" not in c:
        if "a_lat" in c:
            print(f"  a_lat logged in {np.mean(~np.isnan(c['a_lat'])):.1%} of steps (log from before imu_x/y/z)")
        return
    ok = ~np.isnan(c["imu_x"])
    line = f"  IMU read in {ok.mean():.1%} of steps"
    if "a_lat" in c:
        line += f"; a_lat logged in {np.mean(~np.isnan(c['a_lat'])):.1%}"
    print(line)
    if ok.sum() < 40 or "hdg" not in c:
        return
    t, h, v = c["t"], c["hdg"], c["v_est"]
    seen = ~np.isnan(h)
    if seen.sum() < 40:
        return
    hu = np.degrees(np.unwrap(np.radians(np.interp(t, t[seen], h[seen]))))
    yaw_rate = np.radians(np.gradient(hu, t))
    k = 4
    sm = lambda a: np.convolve(np.nan_to_num(a), np.ones(k) / k, mode="same")
    a_trk = sm(v * yaw_rate)
    use = ok & (np.nan_to_num(v) > 0.3)
    if use.sum() < 40:
        print("  (too little driving above 0.3 m/s to tell the lateral axis)")
        return
    corr = {ax: float(np.corrcoef(a_trk[use], sm(c[f"imu_{ax}"])[use])[0, 1]) for ax in "xyz"}
    best = max("xy", key=lambda ax: abs(corr[ax]))
    other = "y" if best == "x" else "x"
    ref = a_trk[use]
    sd, left, right = float(ref.std()), float(np.mean(ref > 0.1)), float(np.mean(ref < -0.1))
    print(f"  IMU vs tracker lateral accel (v * yaw rate), correlation: x {corr['x']:+.2f}, y {corr['y']:+.2f}, "
          f"z {corr['z']:+.2f}; tracker |a_lat| p90 {np.percentile(np.abs(ref), 90):.1f} m/s^2, sd {sd:.2f}; "
          f"turning left {left:.0%} / right {right:.0%} of the steps")
    a_lon = sm(np.gradient(sm(np.nan_to_num(v)), t))
    clon = {ax: float(np.corrcoef(a_lon[use], sm(c[f"imu_{ax}"])[use])[0, 1]) for ax in "xy"}
    print(f"  IMU vs tracker d(speed)/dt (longitudinal), correlation: x {clon['x']:+.2f}, y {clon['y']:+.2f}")
    if sd < 0.15 or min(left, right) < 0.15:
        print("  WARNING: the lateral acceleration barely varies in this run (steady circle or turning one way "
              "only), so these correlations cannot tell the lateral axis; use a figure-eight run (M3)")
    elif abs(corr[best]) > 0.5 and abs(corr[best]) > 2 * abs(corr[other]):
        print(f"  -> lateral axis is {best}: run drive.py with --imu-lat-axis {best}")
    else:
        print("  -> no clear lateral axis (needs laps with turning, e.g. scripted --speed 0.8)")


def summarize_circle(c, notes):
    k = ~np.isnan(c["x"]) & (np.abs(c["turned_deg"]) >= 90)
    print(f"circle log: {len(c['t'])} steps over {c['t'][-1] - c['t'][0]:.1f} s, steering "
          f"{np.nanmedian(c['steer_us']):.0f} us, turned {np.nanmax(np.abs(c['turned_deg'])):.0f} deg")
    if k.sum() < 20:
        print("  too few positions for a fit")
    else:
        x, y = c["x"][k], c["y"][k]
        A = np.c_[2 * x, 2 * y, np.ones_like(x)]
        (xc, yc, cc), *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
        r = np.sqrt(cc + xc * xc + yc * yc)
        res = np.hypot(x - xc, y - yc) - r
        print(f"  fit: radius {r:.3f} m, center ({xc:+.2f}, {yc:+.2f}), rms residual {np.sqrt(np.mean(res ** 2)):.3f} m, "
              f"{k.sum()} positions; speed median {np.nanmedian(c['v_est'][k]):.2f} m/s")
        print(f"  the course needs a radius of at most ~0.6 m (0.74 m lobes): {'OK' if r <= 0.6 else 'TOO WIDE'}")
    imu_axes(c)
    for n in notes:
        print(f"  {n}")


def lateral_max(c, crs):
    lat = np.abs(c["lat"])
    if np.isnan(lat).all():
        return
    i = int(np.nanargmax(lat))
    line = (f"  max |lateral| {lat[i]:.2f} m at t {c['t'][i]:.1f} s, lap {np.floor(c['laps'][i]) + 1:.0f}: "
            f"x {c['x'][i]:+.2f} y {c['y'][i]:+.2f}, lateral {c['lat'][i]:+.2f} m (+ = left of the course direction)")
    if crs is not None and not np.isnan(c["s"][i]):
        dc = min(np.hypot(c["x"][i] - q[0], c["y"][i] - q[1]) for q in (crs.left, crs.right))
        line += f"; {where(crs, c['s'][i])}, {dc:.2f} m from the nearer cone center (lobe radius {crs.radius:.2f})"
    print(line)
    print(f"    there: speed estimate {c['v_est'][i]:.2f} m/s, steering {c['steer_us'][i]:.0f} us, "
          f"shield {c.get('shield_txt', [''] * len(lat))[i] or '-'}")
    big = runs(lat > 0.2)
    if big:
        print(f"    stretches over 0.2 m: {len(big)}, at t " + ", ".join(f"{c['t'][a]:.1f}-{c['t'][b - 1]:.1f}" for a, b in big[:8]))


def speed_check(c):
    t, v, fr = c["t"], c["v_est"], c["frame"]
    seen = (c["me_seen"] == 1) & ~np.isnan(c["x"]) & ~np.isnan(fr)
    if seen.sum() < 20 or np.isnan(v).all():
        return
    ts, fs = t[seen], fr[seen]
    fps = (fs[-1] - fs[0]) / max(ts[-1] - ts[0], 1e-6)
    tf = (fr - fr[seen][0]) / fps + t[seen][0]
    xs, ys, tfs = c["x"][seen], c["y"][seen], tf[seen]

    def fit_speed(tc, half=0.2):
        k = np.abs(tfs - tc) <= half
        if k.sum() < 3 or np.ptp(tfs[k]) < 0.15:
            return np.nan, int(k.sum())
        A = np.c_[tfs[k] - tc, np.ones(k.sum())]
        vx = np.linalg.lstsq(A, xs[k], rcond=None)[0][0]
        vy = np.linalg.lstsq(A, ys[k], rcond=None)[0][0]
        return float(np.hypot(vx, vy)), int(k.sum())

    v_cap = np.array([fit_speed(tc)[0] if s else np.nan for tc, s in zip(tf, seen)])
    print(f"  speed check: camera {fps:.1f} frames/s, Machine seen in {seen.mean():.0%} of steps")
    print(f"    speed estimate (drive.py) p50 {np.nanpercentile(v, 50):.2f} p90 {np.nanpercentile(v, 90):.2f} "
          f"max {np.nanmax(v):.2f} m/s; from capture times (0.4 s fit) p50 {np.nanpercentile(v_cap, 50):.2f} "
          f"p90 {np.nanpercentile(v_cap, 90):.2f} max {np.nanmax(v_cap):.2f} m/s")
    order, picked = np.argsort(-np.nan_to_num(v)), []
    for i in order:
        if len(picked) == 3:
            break
        if all(abs(t[i] - t[j]) > 1.0 for j in picked):
            picked.append(i)
    for i in picked:
        vc, n = fit_speed(tf[i])
        back = (t > t[i] - 0.5) & (t <= t[i])
        prev = np.nonzero(seen & (t <= t[i]))[0][-2:]
        jump = (np.hypot(*(np.diff(np.c_[c["x"][prev], c["y"][prev]], axis=0)[0])) / max(np.diff(tf[prev])[0], 1e-3)
                if len(prev) == 2 else np.nan)
        pulses = c["thr_us"][(t > t[i] - 1.5) & (t <= t[i])]
        top = np.nanmax(pulses) if len(pulses) else np.nan
        print(f"    peak {v[i]:.2f} m/s at t {t[i]:.1f} s (limit {c['v_lim'][i]:.2f}): capture-time speed {vc:.2f} m/s "
              f"({n} positions); seen {seen[back].mean():.0%} of the previous 0.5 s; last step between seen "
              f"positions {jump:.2f} m/s; max pulse in the previous 1.5 s {top:.0f} us = {esc_speed(top):.2f} m/s steady "
              f"by the ESC map")


def summarize_drive(c, text, notes, bin_w):
    t = c["t"]
    n = len(t)
    print(f"drive log: {n} control steps over {t[-1] - t[0]:.1f} s "
          f"(period median {np.median(np.diff(t)) * 1000:.0f} ms, max {np.diff(t).max() * 1000:.0f} ms; "
          f"loop time median {np.nanmedian(c['loop_ms']):.1f} ms, max {np.nanmax(c['loop_ms']):.1f} ms)")
    age = c["tel_age"]
    print(f"  telemetry age: median {np.nanmedian(age) * 1000:.0f} ms, p90 {np.nanpercentile(age, 90) * 1000:.0f} ms, "
          f"p99 {np.nanpercentile(age, 99) * 1000:.0f} ms, max {np.nanmax(age) * 1000:.0f} ms; "
          f"steps with stale telemetry (> 200 ms): {np.mean(age > 0.2):.1%}")
    fr = c["frame"]
    new = np.r_[True, np.diff(fr) != 0] & ~np.isnan(fr)
    print(f"  new camera frame in {new.mean():.0%} of steps; frames skipped between steps: "
          f"{np.nansum(np.clip(np.diff(fr) - 1, 0, None)):.0f}")
    if "me_seen" in c:
        det = c["me_seen"][new] == 1
        print(f"  Machine detected in {det.mean():.0%} of the new frames; not seen in "
              f"{np.mean(c['me_seen'] != 1):.0%} of steps ({np.mean(~new):.0%} of all steps had no new frame)")
        if new.mean() < 0.9:
            print("  -> frames arrive unevenly: the tracker log's slow frames (> 50 ms) line up with the 50 ms "
                  "control loop (track.py before v2.5: a whole-frame search every 3rd frame while a car is missing)")
    c["shield_txt"] = text.get("shield")
    for key in ("state", "shield"):
        vals = text[key]
        counts = {v: vals.count(v) for v in dict.fromkeys(vals)}
        print(f"  {key}: " + ", ".join(f"{k} {v / n:.1%}" for k, v in counts.items()))
    print(f"  speed estimate max {np.nanmax(c['v_est']):.2f} m/s; max |lateral| {np.nanmax(np.abs(c['lat'])):.2f} m; "
          f"laps {np.nanmax(c['laps']):.2f}; throttle pulse max {np.nanmax(c['thr_us']):.0f} us, "
          f"min {np.nanmin(c['thr_us']):.0f} us; steering pulse {np.nanmin(c['steer_us']):.0f}-{np.nanmax(c['steer_us']):.0f} us")
    if "blaster_src" in text:
        src = text["blaster_src"]
        print("  blaster given to the policy: " + ", ".join(f"{k} {src.count(k) / n:.1%}"
              for k in ("seen", "hold", "default", "none") if k in src))
    elif "aim" in c:
        print(f"  blaster aim received in {np.mean(~np.isnan(c['aim'])):.1%} of steps")
    crs = course()
    lateral_max(c, crs)
    speed_check(c)
    imu_axes(c)
    seen = c["me_seen"] == 1
    x = np.where(seen, c["x"], np.nan)
    y = np.where(seen, c["y"], np.nan)
    summarize_car("Machine (frames drive.py used)", t, x, y, bin_w)
    if notes:
        print(f"\n  result: {notes[-1]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?", help="tracker CSV (default: newest ~/mvm/logs/run_*.csv)")
    ap.add_argument("--bin", type=float, default=0.25, help="x bin width for dropout positions, m")
    ap.add_argument("--drive", action="store_true", help="default to the newest drive log instead")
    args = ap.parse_args()
    path = args.log
    if path is None:
        pat = "~/mvm/logs/drive_*.csv" if args.drive else "~/mvm/logs/run_*.csv"
        logs = sorted(glob.glob(os.path.expanduser(pat)), key=os.path.getmtime)
        if not logs:
            raise SystemExit(f"no {pat} found; give a log file")
        path = logs[-1]
    c, text, notes = load(path)
    if "turned_deg" in c:
        print(path)
        summarize_circle(c, notes)
        return
    if "tel_age" in c:
        print(path)
        summarize_drive(c, text, notes, args.bin)
        return
    t = c["t"]
    dur = t[-1] - t[0]
    fps = c.get("fps")
    print(f"{path}: {len(t)} frames over {dur:.0f} s ({len(t) / max(dur, 1e-6):.1f} frames/s"
          + (f", tracker fps median {np.nanmedian(fps[fps > 0]):.1f})" if fps is not None and (fps > 0).any() else ")"))
    dt = np.diff(t) * 1000
    print(f"frame interval: median {np.median(dt):.0f} ms, p90 {np.percentile(dt, 90):.0f} ms, max {dt.max():.0f} ms; "
          f"frames slower than 50 ms: {np.mean(dt > 50):.0%} (pi3/drive.py at 20 Hz may find no new frame after each)")
    for name, k in CARS:
        if f"{k}_x" in c:
            summarize_car(name, t, c[f"{k}_x"], c[f"{k}_y"], args.bin)
    if "b_aim" in c:
        b = ~np.isnan(c["b_aim"])
        print(f"\nBlaster: aim seen in {b.mean():.1%} of frames", end="")
        if b.any():
            bx, by = np.nanmedian(c["b_x"]), np.nanmedian(c["b_y"])
            seat = b & (np.hypot(c["b_x"] - bx, c["b_y"] - by) < 0.7)
            a = c["b_aim"][seat]
            print(f" ({seat.mean():.1%} at the seat, median muzzle position ({bx:.2f}, {by:.2f}); "
                  f"aim range p2-p98 {np.percentile(a, 2):.0f} to {np.percentile(a, 98):.0f} deg)")
        else:
            print()


if __name__ == "__main__":
    main()
