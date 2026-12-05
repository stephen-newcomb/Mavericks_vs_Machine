#!/usr/bin/env python3
# =====================================================
# Author: Stephen Newcomb
# Date: 2026-10-13
# Last Updated: 2026-11-07
#
# Program Description:
#     The Machine's on-car driver, running on the pi3 at 20 Hz:
# pi4 telemetry -> ObsBuilder -> PPO policy (ONNX) ->
# SafetyShield -> PCA9685 steering servo + ESC. Also has
# hardware test modes (esc-test, steer-test, circle, scripted).
#
# Additional notes:
#     Start with the wheels off the ground (the ESC must see
# neutral at power-on). Hard PWM limits are the constants at the
# top. Every control step is logged to CSV in --log-dir.
# =====================================================

"""The Machine's on-car driver (pi3, 20 Hz):

    pi4 telemetry -> sim.features.ObsBuilder -> policy -> sim.safety.SafetyShield -> PCA9685

  python3 pi3/drive.py --mode policy --model models/policy.onnx        # the trained PPO policy
  python3 pi3/drive.py --mode policy --model models/policy.onnx --sample
  python3 pi3/drive.py --mode scripted --speed 0.8                     # pure pursuit, no policy
  python3 pi3/drive.py --mode esc-test | steer-test | circle           # hardware checks
  python3 pi3/drive.py --mode scripted --dry-run                       # everything but the motors

Telemetry comes from `python3 track.py --pub` on pi4. The car stops on lost telemetry, Ctrl+C,
a dart hit (relay cut), a rollover, the shield's geofence / cone zone, or the end of the race.
"""
import argparse
import json
import math
import os
import signal
import sys
import threading
import time
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.course import FigureEight, wrap_angle
from sim.features import OBS_NAMES, ObsBuilder
from sim.safety import CONE_KEEPOUT_GEOM, STOP, SafetyConfig, SafetyShield
from sim import esc
from sim.crossing import crossing_points, crossing_yield, locate

# hard pwm limits (us), measured on the garage floor. don't raise these
THROTTLE_CEILING_US = 1650
THROTTLE_FLOOR_US = 1400
NEUTRAL_US = 1500
THROTTLE_START_US = 1605
THROTTLE_FULL_US = 1675
THROTTLE_MIN_REQUEST = 0.02
BRAKE_MIN_SPEED = 0.2
STEER_CENTER_US = 1570
STEER_LEFT_SIGN = -1
STEER_LEFT_US = 1050
STEER_RIGHT_US = 2000
assert np.sign(STEER_LEFT_US - STEER_CENTER_US) == STEER_LEFT_SIGN == -np.sign(STEER_RIGHT_US - STEER_CENTER_US)
STEER_MIN_US, STEER_MAX_US = min(STEER_LEFT_US, STEER_RIGHT_US), max(STEER_LEFT_US, STEER_RIGHT_US)
STEER_TEST_LIMIT_US = 500
STEER_TEST_MIN_US, STEER_TEST_MAX_US = 1000, 2000
CIRCLE_MAX_SPEED = 0.6

DT = 0.05
TELEMETRY_TIMEOUT = 0.2
WATCHDOG_TIMEOUT = 0.2
ABORT_TIMEOUT = 5.0
V_MAX_SHIELD = 1.7
# DART HIT = 3 S HALT (THE RELAY CUTS THE ESC SIGNAL)
HIT_SECONDS, REARM_SECONDS = 3.0, 1.0
TIP_DEG, TIP_HOLD, UPRIGHT_DEG, UPRIGHT_HOLD = 60.0, 0.3, 30.0, 1.0
WHEELBASE = 0.17
TURN_RADIUS_LEFT, TURN_RADIUS_RIGHT = 0.46, 0.56
DEFAULT_SHOOTER = (1.08, 1.93)
BLASTER_HOLD = 1.0
BLASTER_SEAT = (0.65, 2.07)
TELEMETRY_PORT = 5556

AIM_FLAG = OBS_NAMES.index("aim_seen")
PCA_ADDR, IMU_ADDR, CH_STEER, CH_THROTTLE = 0x40, 0x68, 0, 1
I2C_RETRIES = 2
STALL_DIST = 0.15
PIN_HIT_LEFT, PIN_HIT_RIGHT, PIN_RELAY = 17, 27, 22


class PwmWriteError(OSError):
    """The PCA9685 could not be written (I2C error, e.g. a jolted jumper). It then keeps sending
    its last pulses, so the caller must cut the relay (i2c_failure)."""


assert (esc.NEUTRAL_US, esc.FLOOR_US, esc.CEILING_US, esc.START_US, esc.FULL_US, esc.MIN_REQUEST) == \
    (NEUTRAL_US, THROTTLE_FLOOR_US, THROTTLE_CEILING_US, THROTTLE_START_US, THROTTLE_FULL_US, THROTTLE_MIN_REQUEST)


def throttle_to_us(thr, v_est):
    return esc.ThrottleMap("floor")(thr, v_est)


def steer_to_us(steer, trim_us=0):
    s = float(np.clip(steer, -1, 1))
    end = STEER_LEFT_US if s >= 0 else STEER_RIGHT_US
    us = STEER_CENTER_US + trim_us + abs(s) * (end - STEER_CENTER_US)
    return int(round(min(max(us, STEER_MIN_US), STEER_MAX_US)))


def steer_clamp(us, test=False):
    lo, hi = ((max(STEER_CENTER_US - STEER_TEST_LIMIT_US, STEER_TEST_MIN_US),
               min(STEER_CENTER_US + STEER_TEST_LIMIT_US, STEER_TEST_MAX_US)) if test
              else (STEER_MIN_US, STEER_MAX_US))
    return int(min(max(us, lo), hi))


class PCA9685:

    def __init__(self):
        from smbus2 import SMBus
        self.bus = SMBus(1)
        self.lock = threading.Lock()
        b = self.bus
        b.write_byte_data(PCA_ADDR, 0x00, 0x10); time.sleep(0.005)
        b.write_byte_data(PCA_ADDR, 0xFE, 121)
        b.write_byte_data(PCA_ADDR, 0x00, 0x00); time.sleep(0.005)
        b.write_byte_data(PCA_ADDR, 0x00, 0xA0)
        try:
            b.write_byte_data(IMU_ADDR, 0x6B, 0)
        except OSError:
            pass
        self.neutral()

    def _set_us(self, ch, us):
        off = int(us * 4096 / 20000)
        err = None
        for _ in range(1 + I2C_RETRIES):
            try:
                with self.lock:
                    self.bus.write_i2c_block_data(PCA_ADDR, 0x06 + 4 * ch, [0, 0, off & 0xFF, off >> 8])
                return
            except OSError as e:
                err = e
                time.sleep(0.002)
        raise PwmWriteError(f"PCA9685 write failed {1 + I2C_RETRIES} times (channel {ch}, {us:.0f} us): {err}")

    def throttle_us(self, us):
        us = int(min(max(us, THROTTLE_FLOOR_US), THROTTLE_CEILING_US))
        self._set_us(CH_THROTTLE, us)
        return us

    def steer_us(self, us, test=False):
        us = steer_clamp(us, test)
        self._set_us(CH_STEER, us)
        return us

    def neutral(self, steering=True):
        try:
            self._set_us(CH_THROTTLE, NEUTRAL_US)
            if steering:
                self._set_us(CH_STEER, STEER_CENTER_US)
            return True
        except OSError:
            return False

    def outputs_off(self):
        try:
            with self.lock:
                self.bus.write_byte_data(PCA_ADDR, 0x00, 0x10)
            return True
        except OSError:
            return False

    def accel_g(self):
        try:
            with self.lock:
                d = self.bus.read_i2c_block_data(IMU_ADDR, 0x3B, 6)
            if not any(d):
                raise OSError
        except OSError:
            try:
                with self.lock:
                    self.bus.write_byte_data(IMU_ADDR, 0x6B, 0)
            except OSError:
                pass
            return None
        s16 = lambda h, l: (h << 8 | l) - (65536 if h & 0x80 else 0)
        return tuple(s16(d[i], d[i + 1]) / 16384 for i in (0, 2, 4))


class DryRunPCA:

    def throttle_us(self, us):
        return int(min(max(us, THROTTLE_FLOOR_US), THROTTLE_CEILING_US))

    def steer_us(self, us, test=False):
        return steer_clamp(us, test)

    def neutral(self, steering=True):
        return True

    def outputs_off(self):
        return True

    def accel_g(self):
        return None


# hit switches + rollover check, runs on its own, the policy can't override it
class Supervisor:

    def __init__(self, hardware=True):
        self.state, self.t_state = "RUN", 0.0
        self.pending = self.hit_side = None
        self.tip_since = self.up_since = None
        self.bad_imu = 0
        self.relay = None
        self.latched = False
        if hardware:
            from gpiozero import Button, OutputDevice
            self.relay = OutputDevice(PIN_RELAY, initial_value=False)
            self._buttons = [Button(PIN_HIT_LEFT, bounce_time=0.02), Button(PIN_HIT_RIGHT, bounce_time=0.02)]
            self._buttons[0].when_pressed = lambda: self._hit("LEFT")
            self._buttons[1].when_pressed = lambda: self._hit("RIGHT")

    def _hit(self, side):
        if self.pending is None:
            self.pending = side

    def _enter(self, state, now):
        if state == "HIT":
            self.hit_side = self.pending
        self.state, self.t_state = state, now
        if self.relay is not None and not self.latched:
            self.relay.on() if state in ("HIT", "TIPPED") else self.relay.off()
        if state in ("ARMING", "RUN"):
            self.pending = None
        print(f">> {state}", flush=True)

    def update(self, now, accel):
        tilt = None
        if accel is not None:
            n = math.sqrt(sum(a * a for a in accel)) or 1e-6
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, accel[2] / n))))
        if self.relay is not None:
            self.bad_imu = self.bad_imu + 1 if tilt is None else 0
            tipped = self.bad_imu >= 5 or (tilt is not None and tilt > TIP_DEG)
            self.tip_since = (self.tip_since or now) if tipped else None
            self.up_since = (self.up_since or now) if (tilt is not None and tilt < UPRIGHT_DEG) else None
        if self.state != "TIPPED" and self.tip_since and now - self.tip_since >= TIP_HOLD:
            self._enter("TIPPED", now)
        elif self.state == "RUN" and self.pending:
            self._enter("HIT", now)
        elif self.state == "HIT" and now - self.t_state >= HIT_SECONDS:
            self._enter("ARMING", now)
        elif self.state == "TIPPED" and self.up_since and now - self.up_since >= UPRIGHT_HOLD:
            self._enter("ARMING", now)
        elif self.state == "ARMING" and now - self.t_state >= REARM_SECONDS:
            self._enter("RUN", now)
        return tilt

    @property
    def halted(self):
        return self.state != "RUN"

    def cut(self):
        self.latched = True
        if self.relay is not None:
            self.relay.on()

    def release(self):
        self.latched = False
        if self.relay is not None:
            self.relay.off()

    def close(self, neutral_ok=True):
        if self.relay is None:
            return "none (dry run)"
        if self.latched and not neutral_ok:
            return "HELD CUT until the program exits"
        self.release()
        return "off"


LIGHTS_N, LIGHTS_BRIGHTNESS, LIGHTS_BLINK, LIGHTS_DMA = 30, 20, 0.25, 10
LIGHTS_SWAP_SIDES = False
GREEN, RED, YELLOW, OFF = (0, 255, 0), (255, 0, 0), (255, 150, 0), (0, 0, 0)


def light_frame(state, side, t, latched=False, n=LIGHTS_N, swap=LIGHTS_SWAP_SIDES):
    if latched or state == "TIPPED":
        return [RED] * n
    if state == "ARMING":
        return [YELLOW] * n
    if state == "HIT":
        on = int(t / LIGHTS_BLINK) % 2 == 0
        if side not in ("LEFT", "RIGHT"):
            return [RED if on else OFF] * n
        left_half = (side == "LEFT") != swap
        return [RED if on and (i < n // 2) == left_half else OFF for i in range(n)]
    return [GREEN] * n


class PwmStrip:

    def __init__(self, n=LIGHTS_N, pin=18, brightness=LIGHTS_BRIGHTNESS):
        from rpi_ws281x import PixelStrip
        self.strip = PixelStrip(n, pin, 800000, LIGHTS_DMA, False, brightness)
        self.strip.begin()

    def show(self, colors):
        for i, (r, g, b) in enumerate(colors):
            self.strip.setPixelColor(i, (r << 16) | (g << 8) | b)
        self.strip.show()


SPI_SPEED = 2_400_000
_SPI_BYTE = []
for _v in range(256):
    _bits = 0
    for _k in range(7, -1, -1):
        _bits = (_bits << 3) | (0b110 if _v >> _k & 1 else 0b100)
    _SPI_BYTE.append(_bits.to_bytes(3, "big"))


def spi_bytes(colors, brightness=LIGHTS_BRIGHTNESS):
    out = bytearray(1)
    for r, g, b in colors:
        for c in (g, r, b):
            out += _SPI_BYTE[(c * (brightness + 1)) >> 8]
    return bytes(out + bytes(SPI_SPEED * 300 // 8_000_000 + 1))


class SpiStrip:

    def __init__(self, n=LIGHTS_N, dev="/dev/spidev0.0", brightness=LIGHTS_BRIGHTNESS):
        import fcntl
        import struct
        self.brightness = brightness
        self.fd = os.open(dev, os.O_WRONLY)
        fcntl.ioctl(self.fd, 0x40016B01, struct.pack("B", 0))
        fcntl.ioctl(self.fd, 0x40046B04, struct.pack("I", SPI_SPEED))

    def show(self, colors):
        os.write(self.fd, spi_bytes(colors, self.brightness))


def open_lights(pin, n=LIGHTS_N, euid=None):
    euid = os.geteuid() if euid is None else euid
    try:
        if pin == 18:
            if euid != 0:
                return None, ("status lights OFF: GPIO18 (pin 12) needs root (rpi_ws281x drives it with PWM + DMA "
                              "through /dev/mem). Run with sudo, or move the data wire to pin 19 (GPIO10) and "
                              "use --lights-pin 10 (SPI, no root)")
            return PwmStrip(n), f"status lights: {n} LEDs on GPIO18 (PWM, DMA {LIGHTS_DMA})"
        return SpiStrip(n), f"status lights: {n} LEDs on GPIO10 (SPI, /dev/spidev0.0)"
    except Exception as e:
        hint = " (dtparam=spi=on, user in group spi)" if pin == 10 else ""
        return None, f"status lights OFF: {type(e).__name__}: {e}{hint}"


class StatusLights:

    def __init__(self, sup, strip, n=LIGHTS_N, period=0.02, clock=time.monotonic):
        self.sup, self.strip, self.n, self.period, self.clock = sup, strip, n, period, clock
        self.key = self.last = None
        self.since, self.writes, self.error = 0.0, 0, None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="status-lights")

    def poll(self, now):
        key = (self.sup.state, self.sup.hit_side)
        if key != self.key:
            self.key, self.since = key, now
        frame = light_frame(key[0], key[1], now - self.since, self.sup.latched, self.n)
        if frame != self.last:
            self.strip.show(frame)
            self.last, self.writes = frame, self.writes + 1
        return frame

    def start(self):
        self._thread.start()
        return self

    def _run(self):
        try:
            while not self._stop.is_set():
                self.poll(self.clock())
                self._stop.wait(self.period)
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            print(f"status lights stopped ({self.error}); driving is not affected", flush=True)

    def close(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)
        if self.error is None:
            try:
                self.strip.show([OFF] * self.n)
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"
        return f"status lights: {self.writes} updates" + (f", stopped by {self.error}" if self.error else ", off")


# zmq SUB from pi4 (track.py --pub). keeps only the newest frame we recieve
class Telemetry:

    def __init__(self, endpoint):
        import zmq
        self._sock = zmq.Context.instance().socket(zmq.SUB)
        self._sock.setsockopt(zmq.SUBSCRIBE, b"")
        self._sock.setsockopt(zmq.RCVHWM, 4)
        self._sock.connect(endpoint)
        self._msg, self._t_rx = None, -1e9
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            try:
                msg = json.loads(self._sock.recv())
            except ValueError:
                continue
            self._msg, self._t_rx = msg, time.monotonic()

    def latest(self, now):
        return self._msg, now - self._t_rx


class Clock:
    now = staticmethod(time.monotonic)

    @staticmethod
    def sleep_until(t):
        d = t - time.monotonic()
        if d > 0:
            time.sleep(d)


# if the control loop hangs, this puts the throttle to neutral
class Watchdog(threading.Thread):

    def __init__(self, hw, on_fail=None):
        super().__init__(daemon=True)
        self.hw, self.beat, self.active, self.tripped = hw, time.monotonic(), False, 0
        self.on_fail = on_fail

    def kick(self):
        self.beat = time.monotonic()

    def run(self):
        while True:
            time.sleep(0.02)
            if self.active and time.monotonic() - self.beat > WATCHDOG_TIMEOUT:
                if self.hw.neutral(steering=False) is False and self.on_fail:
                    self.on_fail()
                self.tripped += 1


def pose_of(entry):
    if not entry:
        return None
    return float(entry[0]), float(entry[1]), math.radians(float(entry[2]))


def pursuit_action(obsb, shield, speed, lookahead=0.45):
    x, y, h = obsb.me
    tgt, _ = obsb.course.pose_at(obsb.s_me + lookahead + 0.2 * obsb.v_me)
    alpha = wrap_angle(np.arctan2(tgt[1] - y, tgt[0] - x) - h)
    delta = np.arctan(2 * WHEELBASE * np.sin(alpha) / lookahead)
    steer = delta / np.arctan(WHEELBASE / (TURN_RADIUS_LEFT if delta >= 0 else TURN_RADIUS_RIGHT))
    v_lim = max(shield.speed_limit(obsb.s_me), 1e-3)
    return np.array([np.clip(steer, -1, 1), np.clip(2 * speed / v_lim - 1, -1, 1)], np.float32)


# =============================================================
# THE TRAINED PPO POLICY RUNS HERE (ONNX ON THE PI 3, < 1 MS)
#   28-NUMBER OBSERVATION -> [STEER, THROTTLE] (+ STD IF --sample)
# =============================================================
def load_policy(path, sample=False, seed=None):
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    version = int(sess.get_modelmeta().custom_metadata_map.get("obs_version", "1"))
    outs = [o.name for o in sess.get_outputs()]
    if sample and "std" not in outs:
        raise SystemExit(f"{path} has no 'std' output (exported before v3): --sample needs a v3 export")
    rng = np.random.default_rng(seed)

    def act(obs):
        res = sess.run(None, {"obs": obs[None].astype(np.float32)})
        a = res[0][0]
        if sample:
            a = a + res[outs.index("std")][0] * rng.standard_normal(a.shape)
        return np.clip(a, -1, 1)
    return act, version


class CsvLog:
    def __init__(self, log_dir, mode, cols):
        os.makedirs(log_dir, exist_ok=True)
        self.path = os.path.join(log_dir, time.strftime(f"drive_{mode}_%Y%m%d_%H%M%S.csv"))
        self.f = open(self.path, "w", buffering=1)
        self.cols = cols
        self.f.write(",".join(cols) + "\n")
        print(f"Logging every step to {self.path}")

    def row(self, **kw):
        def fmt(v):
            if v is None:
                return ""
            if isinstance(v, (float, np.floating)):
                return f"{v:.4f}"
            return str(int(v)) if isinstance(v, (bool, np.bool_)) else str(v)
        self.f.write(",".join(fmt(kw.get(c)) for c in self.cols) + "\n")

    def note(self, text):
        self.f.write(f"# {text}\n")


def wait_for_machine(tel, clock, timeout=15.0):
    print("Waiting for the tracker to see the Machine...")
    t0 = clock.now()
    while clock.now() - t0 < timeout:
        msg, age = tel.latest(clock.now())
        if msg is not None and age < TELEMETRY_TIMEOUT and msg.get("m"):
            return pose_of(msg["m"])
        clock.sleep_until(clock.now() + 0.05)
    raise SystemExit("No telemetry with the Machine in view. Is `track.py --pub` running on pi4?")


DRIVE_COLS = ["t", "state", "tel_age", "frame", "me_seen", "x", "y", "hdg", "v_est", "s", "lat", "laps",
              "act_steer", "act_speed", "steer", "thr", "steer_us", "thr_us", "shield", "v_lim", "v_des",
              "cone_dist", "opp_x", "opp_y", "aim", "blaster_vis", "blaster_src", "crossing", "halted", "tilt", "a_lat", "imu_x", "imu_y",
              "imu_z", "loop_ms"]


def imu_ms2(accel):
    return tuple(9.81 * a for a in accel) if accel is not None else (None, None, None)


def imu_report(hw, args):
    a = hw.accel_g()
    if a is None:
        print("MPU-6050: no reading" + (" (dry run)" if args.dry_run else ": a_lat, tilt and imu_x/y/z stay empty"))
    else:
        print(f"MPU-6050: x {a[0]:+.2f} y {a[1]:+.2f} z {a[2]:+.2f} g")
    if args.imu_lat_axis == "none":
        print("  lateral axis not set (--imu-lat-axis): a_lat not computed, the shield's IMU back-off is off; "
              "imu_x/y/z are logged; `log_summary.py --drive` after a scripted run says which axis is lateral")
    else:
        print(f"  lateral axis {args.imu_lat_axis}: a_lat logged and used by the shield")


# the war rig: main 20 hz race loop
def run_course(args, tel, hw, sup, clock=Clock, watchdog=None, log=None):
    course = FigureEight()
    v_max = min(args.vmax, V_MAX_SHIELD)
    keepout = CONE_KEEPOUT_GEOM if args.cone_geom else max(args.cone_keepout, 0.0)
    shield = SafetyShield(course, SafetyConfig(v_max=v_max, cone_keepout=keepout))
    if args.cone_geom:
        print(f"cone keep-out {keepout} m (geometric rule, --cone-geom: cone base corner + half car width + "
              "rear-wheel off-tracking + margin)")
    if args.cone_keepout <= 0 and not args.cone_geom:
        print("cone keep-out zone OFF (the shield v1 policies were trained with)")
    policy, obs_version = None, 1
    if args.mode == "policy":
        policy, obs_version = load_policy(args.model, args.sample)
        print(f"policy {args.model}: observation layout {obs_version}"
              f"{', sampled actions' if args.sample else ''}"
              f"{'' if obs_version >= 3 else '; needs the blaster in view' if not args.blaster_fallback else ''}")
    fallback = args.blaster_fallback and policy is not None and obs_version == 1
    if args.mode == "policy":
        if fallback:
            print(f"blaster fallback ON: an unseen blaster is held for {BLASTER_HOLD:.1f} s, then replaced by "
                  f"one at the seat ({args.blaster_seat[0]:.2f}, {args.blaster_seat[1]:.2f}, or where it was last "
                  f"seen) aimed at the center crossing")
        elif obs_version >= 3:
            print("blaster fallback not used: layout-3/4 policies see the real blaster_visible flag")
        else:
            print("blaster fallback OFF (--no-blaster-fallback): the policy needs the blaster in view")
    crossing = tuple((course.left + course.right) / 2)
    tmap = esc.ThrottleMap(args.esc_map, kick=args.start_kick, dt=DT, kick_count=args.kick_count)
    kicks, was_kick = 0, False
    print(f"throttle map: {args.esc_map}" + (" (speed per PCA9685 count fitted on the course, dithered)"
                                             if args.esc_map == "course" else " (v2.2 floor map)"))
    bmem, bcount = {}, {"seen": 0, "hold": 0, "default": 0, "none": 0}

    x, y, h = wait_for_machine(tel, clock)
    s0, lat0, he0 = locate(course, x, y, h)
    print(f"Machine at x={x:+.2f} y={y:+.2f}: {s0 / course.length:.2f} of a lap from the start line, "
          f"{lat0:+.2f} m off the centerline, heading error {math.degrees(he0):+.0f} deg")
    if abs(lat0) > 0.45 or abs(he0) > math.radians(60):
        raise SystemExit("Put the car on the course, pointing along it (within 0.45 m and 60 deg).")
    obsb = ObsBuilder(course, args.laps, DT, s0, version=obs_version)
    shooter = DEFAULT_SHOOTER
    prev_action = np.zeros(2, np.float32)
    last_frame, result, fence_t, fence_state = None, "stopped", None, "GEOFENCE"
    stall_ref, stall_push, yielding, xstate = None, 0.0, None, {}
    stuck_n, pause_until = 0, None
    crossing_xy, cross_s = crossing_points(course)
    if args.crossing_rule and policy is None:
        print(f"crossing rule ON: yield to the Mavericks at the center crossing (s = "
              + ", ".join(f"{c:.2f}" for c in cross_s) + " m)")
    t0 = clock.now()
    next_t = t0
    if watchdog:
        watchdog.kick()
        watchdog.active = True
    while True:
        now = clock.now()
        msg, age = tel.latest(now)
        stale = msg is None or age > TELEMETRY_TIMEOUT
        if stale and age > ABORT_TIMEOUT:
            result = "telemetry lost"
            break
        fresh = not stale and msg.get("n") != last_frame
        if fresh:
            last_frame = msg.get("n")
        me = pose_of(msg.get("m")) if fresh else None
        opp = pose_of(msg.get("v")) if fresh else None
        blaster = msg.get("b") if fresh else None
        if fallback:
            blaster, bsrc = blaster_fallback(blaster, now, bmem, args.blaster_seat, crossing)
            if bsrc != "seen" and bcount[bsrc] == 0:
                print(f"  blaster fallback active ({bsrc}) at t {now - t0:.1f} s", flush=True)
        else:
            bsrc = "seen" if blaster else "none"
        bcount[bsrc] += 1
        if blaster:
            shooter = (float(blaster[0]), float(blaster[1]))
        accel = hw.accel_g()
        tilt = sup.update(now, accel)
        imu = imu_ms2(accel)
        a_lat = imu["xy".index(args.imu_lat_axis)] if args.imu_lat_axis != "none" else None

        obs = obsb.update({"me": me, "opp": opp, "shooter": shooter,
                           "aim": math.radians(float(blaster[2])) if blaster else None,
                           "me_halted": sup.halted, "opp_halted": False}, prev_action)
        if policy is not None:
            action = np.clip(policy(obs), -1, 1).astype(np.float32)
        else:
            speed, why = (crossing_yield(obsb, args.speed, crossing_xy, cross_s, xstate) if args.crossing_rule
                          else (args.speed, None))
            if why and not yielding:
                print(f"  {why}", flush=True)
            yielding = why
            action = pursuit_action(obsb, shield, speed)
        # SAFETY SHIELD + MPU-6050 (a_lat) GET THE LAST WORD BEFORE THE MOTORS
        steer, thr, info = shield.apply(action, obsb.v_me, obsb.s_me, obsb._lat, obsb.me_age, a_lat,
                                        pose=obsb.me)
        prev_action = action

        state = sup.state
        pausing = pause_until is not None and fence_t is None
        if pausing and now >= pause_until:
            pause_until, pausing = None, False
            tmap.force_kick()
            line = f"  retry {stuck_n}/{args.stuck_retries} at t {now - t0:.1f} s: start-up kick"
            print(line, flush=True)
            if log:
                log.note(line)
        if pausing:
            state, thr = "STUCK_PAUSE", 0.0
        if fence_t is None and info["mode"] == STOP and abs(obsb._lat) > shield.cfg.geofence_lat:
            fence_t = now
            result = f"geofence: {obsb._lat:+.2f} m from the centerline"
            print(result, flush=True)
        if fence_t is None and info["cone"]:
            fence_t, fence_state = now, "CONE"
            d = shield.cone_distance(obsb.v_me, obsb.s_me, obsb._lat, obsb.me)
            result = f"cone keep-out: {d:.2f} m from a cone center (limit {shield.cfg.cone_keepout} m)"
            print(result, flush=True)
        if fence_t is not None:
            state, thr = fence_state, -1.0
        if stale:
            state, thr = "NO_TELEMETRY", 0.0
        elif sup.halted:
            thr = 0.0
        laps_done = obsb.prog_me / course.length
        if laps_done >= args.laps:
            result = f"finished {args.laps} laps in {now - t0:.1f} s"
            break
        if now - t0 > args.max_time:
            result = "time limit"
            break
        steer_us = hw.steer_us(steer_to_us(steer, args.steer_trim_us))
        thr_us = hw.throttle_us(NEUTRAL_US if (stale or sup.halted) else tmap(thr, obsb.v_me))
        kicks += tmap.kicking and not was_kick
        was_kick = tmap.kicking
        if (args.stall_stop > 0 and fence_t is None and not pausing and not sup.halted and not stale
                and obsb.me_age < 0.3):
            pos = np.array(obsb.me[:2])
            if stall_ref is None or np.hypot(*(pos - stall_ref)) > STALL_DIST:
                stall_ref, stall_push = pos, 0.0
            elif thr_us >= esc.count_us(esc.MAP_COUNTS[1]) - 3:
                stall_push += DT
                if stall_push >= args.stall_stop:
                    what = (f"stuck: moving pulses for {stall_push:.1f} s (last {thr_us} us) but less than "
                            f"{STALL_DIST} m moved (x {pos[0]:+.2f} y {pos[1]:+.2f})")
                    if stuck_n < args.stuck_retries:
                        stuck_n += 1
                        pause_until = now + args.stuck_pause
                        stall_ref, stall_push = None, 0.0
                        line = (f"{what} at t {now - t0:.1f} s: pause {stuck_n}/{args.stuck_retries}, neutral for "
                                f"{args.stuck_pause:g} s, then retry with a start-up kick")
                        print(line, flush=True)
                        if log:
                            log.note(line)
                    else:
                        fence_t, fence_state = now, "STUCK"
                        result = what + (f", after {stuck_n} retries" if stuck_n else "")
                        print(result, flush=True)
        else:
            stall_ref, stall_push = None, 0.0
        if watchdog:
            watchdog.kick()
        if log:
            mx, my, mh = obsb.me
            log.row(t=now - t0, state=state, tel_age=min(age, 99.0), frame=last_frame, me_seen=me is not None,
                    x=mx, y=my, hdg=math.degrees(mh), v_est=obsb.v_me, s=obsb.s_me, lat=obsb._lat,
                    laps=laps_done, act_steer=float(action[0]), act_speed=float(action[1]),
                    steer=steer, thr=thr, steer_us=steer_us, thr_us=thr_us, shield=info["mode"],
                    v_lim=info["v_lim"], v_des=info["v_des"],
                    cone_dist=shield.cone_distance(obsb.v_me, obsb.s_me, obsb._lat, obsb.me),
                    blaster_vis=float(obs[AIM_FLAG]), blaster_src=bsrc, crossing="yield" if yielding else "",
                    opp_x=opp[0] if opp else None, opp_y=opp[1] if opp else None,
                    aim=float(blaster[2]) if blaster else None, halted=sup.halted, tilt=tilt,
                    a_lat=a_lat, imu_x=imu[0], imu_y=imu[1], imu_z=imu[2], loop_ms=1000 * (clock.now() - now))
        if fence_t is not None and now - fence_t > 1.5:
            break
        next_t += DT
        if clock.now() > next_t + DT:
            next_t = clock.now()
        clock.sleep_until(next_t)
    hw.neutral()
    n = max(sum(bcount.values()), 1)
    line = "blaster: " + ", ".join(f"{k} {v / n:.0%}" for k, v in bcount.items() if v)
    if args.start_kick or stuck_n:
        line += f"; start-up kicks: {kicks}"
    if args.stall_stop > 0:
        line += f"; stuck pauses: {stuck_n}"
    print(line)
    if log:
        log.note(line)
    return result


# older policies need a blaster in view; fake one at the seat when it isn't seen
def blaster_fallback(blaster, now, mem, seat, crossing, hold=BLASTER_HOLD):
    if blaster:
        mem["last"], mem["t"] = list(blaster), now
        return blaster, "seen"
    if mem.get("last") is not None and now - mem["t"] <= hold:
        return mem["last"], "hold"
    sx, sy = (mem["last"][0], mem["last"][1]) if mem.get("last") is not None else seat
    aim = math.degrees(math.atan2(crossing[1] - sy, crossing[0] - sx))
    return [sx, sy, aim], "default"


ESC_COLS = ["t", "step", "thr_us", "phase", "tel_age", "frame", "x", "y", "hdg", "dist", "speed"]


def run_esc_test(args, tel, hw, sup, clock=Clock, watchdog=None, log=None, ask=input):
    top = min(args.esc_max_us, THROTTLE_CEILING_US)
    pulses = list(range(args.esc_start_us, top + 1, args.esc_step_us))
    print(f"ESC test: pulses {pulses} us, {args.step_time} s each, steering centered "
          f"(trim {args.steer_trim_us:+d} us). Each step stops after {args.max_dist} m.")
    summary = []
    t0 = clock.now()
    for k, us in enumerate(pulses):
        if not args.yes:
            ask(f"Step {k + 1}/{len(pulses)}: {us} us. Point the car down a clear straight, then press Enter... ")
        start = wait_for_machine(tel, clock)
        hist, speeds, last_frame, reason = deque(maxlen=64), [], None, "time"
        hw.steer_us(steer_to_us(0.0, args.steer_trim_us))
        t_step = clock.now()
        next_t = t_step
        if watchdog:
            watchdog.kick()
            watchdog.active = True
        phase = "drive"
        while True:
            now = clock.now()
            msg, age = tel.latest(now)
            stale = msg is None or age > TELEMETRY_TIMEOUT
            sup.update(now, hw.accel_g())
            speed = dist = None
            pose = None
            if not stale and msg.get("n") != last_frame:
                last_frame = msg.get("n")
                pose = pose_of(msg.get("m"))
            if pose:
                hist.append((now, pose[0], pose[1]))
                old = next((p for p in hist if now - p[0] <= 0.2), hist[0])
                if now - old[0] >= 0.09:
                    speed = math.hypot(pose[0] - old[1], pose[1] - old[2]) / (now - old[0])
                dist = math.hypot(pose[0] - start[0], pose[1] - start[1])
            seen_age = now - hist[-1][0] if hist else now - t_step
            if phase == "drive":
                if stale or seen_age > 0.25:
                    phase, reason = "coast", "telemetry lost" if stale else "car not seen"
                elif sup.halted:
                    phase, reason = "coast", sup.state.lower()
                elif dist is not None and dist > args.max_dist:
                    phase, reason = "coast", "distance limit"
                elif now - t_step >= args.step_time:
                    phase = "coast"
                elif speed is not None and now - t_step >= 0.6 * args.step_time:
                    speeds.append(speed)
                if phase == "coast":
                    t_coast = now
            sent = hw.throttle_us(us if phase == "drive" else NEUTRAL_US)
            if watchdog:
                watchdog.kick()
            if log:
                log.row(t=now - t0, step=k + 1, thr_us=sent, phase=phase, tel_age=min(age, 99.0),
                        frame=last_frame, x=pose[0] if pose else None, y=pose[1] if pose else None,
                        hdg=math.degrees(pose[2]) if pose else None, dist=dist, speed=speed)
            if phase == "coast" and (now - t_coast > 3.0 or (speed is not None and speed < 0.05 and now - t_coast > 0.5)):
                break
            next_t += DT
            if clock.now() > next_t + DT:
                next_t = clock.now()
            clock.sleep_until(next_t)
        if watchdog:
            watchdog.active = False
        hw.neutral()
        v = float(np.mean(speeds)) if speeds else float("nan")
        summary.append((us, v, len(speeds), reason))
        line = f"step {k + 1}: {us} us -> {v:.2f} m/s steady ({len(speeds)} samples, ended by {reason})"
        print("  " + line)
        if log:
            log.note(line)
        if reason in ("telemetry lost", "distance limit") and not args.yes:
            print("  (step cut short: the speed may not have settled)")
    print("\npulse_us  count  speed_m_s  samples  ended_by")
    for us, v, n, reason in summary:
        print(f"{us:8d}  {int(us * 4096 / 20000):5d}  {v:9.2f}  {n:7d}  {reason}")
    return "esc-test done"


STEER_COLS = ["t", "step", "side", "steer_us", "thr_us", "reply"]


def run_steer_test(args, tel, hw, sup, clock=Clock, watchdog=None, log=None, ask=input):
    step = max(1, args.steer_step_us)
    top = min(args.steer_max_us, STEER_TEST_LIMIT_US)
    n = top // step
    sides = (("left", STEER_LEFT_SIGN), ("right", -STEER_LEFT_SIGN))
    print(f"Steering test: throttle neutral ({NEUTRAL_US} us) throughout; steering from {STEER_CENTER_US} us in "
          f"{step} us steps to {STEER_CENTER_US} +/- {n * step} us, left side first "
          f"({'shorter' if STEER_LEFT_SIGN < 0 else 'longer'} pulses, by STEER_LEFT_SIGN = {STEER_LEFT_SIGN:+d}).")
    print("At each step: Enter = next step, s = back to center and the other side, q = center and stop,\n"
          "anything else = a note for this pulse (e.g. 'stop' where the wheels stop moving).\n"
          "Press s once the wheels stop moving: holding the servo against its stop heats it.\n"
          "If the first side turns the wheels RIGHT, STEER_LEFT_SIGN is wrong (flip it).")
    notes, k, t0 = [], 0, clock.now()
    if watchdog:
        watchdog.active = False

    def send(us, side):
        nonlocal k
        k += 1
        thr = hw.throttle_us(NEUTRAL_US)
        sent = hw.steer_us(us, test=True)
        reply = "" if args.yes else ask(f"  step {k}: steering {sent} us ({side}, {sent - STEER_CENTER_US:+d} us)  "
                                        f"[Enter/s/q/note] ").strip()
        if args.yes:
            print(f"  step {k}: steering {sent} us ({side}, {sent - STEER_CENTER_US:+d} us)")
        if log:
            log.row(t=clock.now() - t0, step=k, side=side, steer_us=sent, thr_us=thr, reply=reply.replace(",", ";"))
        if reply.lower() not in ("", "s", "q"):
            notes.append((side, sent, reply))
        return reply.lower()

    result = "steer-test done"
    try:
        for name, sign in sides:
            if send(STEER_CENTER_US, "center") == "q":
                result = "steer-test stopped (q)"
                break
            reply = ""
            for i in range(1, n + 1):
                reply = send(STEER_CENTER_US + sign * i * step, name)
                if reply in ("s", "q"):
                    break
            if reply == "q":
                result = "steer-test stopped (q)"
                break
    finally:
        hw.steer_us(STEER_CENTER_US)
        hw.throttle_us(NEUTRAL_US)
    print(f"steering back to {STEER_CENTER_US} us")
    if notes:
        print("\nnotes:  side   pulse_us  note")
        for side, us, note in notes:
            print(f"       {side:6s} {us:8d}  {note}")
            if log:
                log.note(f"{side} {us} us: {note}")
    return result


CIRCLE_COLS = ["t", "state", "tel_age", "frame", "me_seen", "x", "y", "hdg", "v_est", "turned_deg", "steer_us",
               "v_cmd", "thr", "thr_us", "imu_x", "imu_y", "imu_z", "loop_ms"]


def fit_circle(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]
    (xc, yc, c), *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
    r = math.sqrt(max(c + xc * xc + yc * yc, 0.0))
    return float(xc), float(yc), r, float(np.sqrt(np.mean((np.hypot(x - xc, y - yc) - r) ** 2)))


def run_circle(args, tel, hw, sup, clock=Clock, watchdog=None, log=None):
    if args.steer_us is None:
        raise SystemExit("--mode circle needs --steer-us (the full-lock pulse from --mode steer-test)")
    if not 0 < args.speed <= CIRCLE_MAX_SPEED:
        raise SystemExit(f"--mode circle: --speed must be in (0, {CIRCLE_MAX_SPEED}] m/s")
    c = SafetyConfig()
    x0, y0, _ = wait_for_machine(tel, clock)
    steer_sent = hw.steer_us(args.steer_us, test=True)
    print(f"Turning circle: steering fixed at {steer_sent} us ({steer_sent - STEER_CENTER_US:+d} us from center), "
          f"{args.speed} m/s, {args.circles} circles; stops beyond {args.circle_max_dist} m from the start "
          f"({x0:+.2f}, {y0:+.2f}).")
    hist = deque(maxlen=64)
    v_cmd, turned, last_dir, last_frame = 0.0, 0.0, None, None
    tmap = esc.ThrottleMap(args.esc_map, kick=args.start_kick, dt=DT, kick_count=args.kick_count)
    pts, result, stop_t, over_since, v_last = [], "stopped", None, None, 0.0
    t0 = clock.now()
    next_t = t0
    if watchdog:
        watchdog.kick()
        watchdog.active = True
    while True:
        now = clock.now()
        msg, age = tel.latest(now)
        stale = msg is None or age > TELEMETRY_TIMEOUT
        accel = hw.accel_g()
        sup.update(now, accel)
        imu = imu_ms2(accel)
        pose = None
        if not stale and msg.get("n") != last_frame:
            last_frame = msg.get("n")
            pose = pose_of(msg.get("m"))
        v_est = None
        if pose:
            hist.append((now, pose[0], pose[1], pose[2]))
            old = next((p for p in hist if now - p[0] <= 0.25), hist[0])
            if now - old[0] >= 0.18:
                dx, dy = pose[0] - old[1], pose[1] - old[2]
                v_est = v_last = math.hypot(dx, dy) / (now - old[0])
                if v_est > 0.15:
                    d = math.atan2(dy, dx)
                    if last_dir is not None:
                        turned += float(wrap_angle(d - last_dir))
                    last_dir = d
            if abs(turned) >= math.pi / 2 and stop_t is None:
                pts.append((pose[0], pose[1]))
        seen_age = now - hist[-1][0] if hist else now - t0
        v_now = v_last
        if v_est is not None:
            over_since = (over_since or now) if v_est > args.speed + 0.3 else None
        if stop_t is None:
            if stale and age > 1.0:
                result = "telemetry lost"
            elif seen_age > 0.5:
                result = "car not seen for 0.5 s"
            elif hist and math.hypot(hist[-1][1] - x0, hist[-1][2] - y0) > args.circle_max_dist:
                result = f"more than {args.circle_max_dist} m from the start"
            elif over_since is not None and now - over_since >= 0.25:
                result = f"overspeed: {v_est if v_est is not None else v_last:.2f} m/s for 0.25 s"
            elif abs(turned) >= 2 * math.pi * args.circles:
                result = f"{args.circles} circles in {now - t0:.1f} s"
            elif now - t0 > args.max_time:
                result = "time limit"
            if result != "stopped":
                stop_t = now
                print(result, flush=True)
        state = sup.state
        if stop_t is not None:
            state, thr = "STOP", -1.0
            v_cmd = 0.0
        elif stale or sup.halted:
            state = "NO_TELEMETRY" if stale else state
            thr = 0.0
        else:
            v_cmd = min(args.speed, v_cmd + c.accel_ramp * DT)
            thr = c.speed_kp * (v_cmd - v_now) + v_cmd / c.v_ff
            thr = float(np.clip(thr, -1.0, 1.1 * args.speed / c.v_ff + 0.05))
        thr_us = hw.throttle_us(NEUTRAL_US if (stale or sup.halted) else tmap(thr, v_now))
        steer_sent = hw.steer_us(args.steer_us, test=True)
        if watchdog:
            watchdog.kick()
        if log:
            log.row(t=now - t0, state=state, tel_age=min(age, 99.0), frame=last_frame, me_seen=pose is not None,
                    x=pose[0] if pose else None, y=pose[1] if pose else None,
                    hdg=math.degrees(pose[2]) if pose else None, v_est=v_est, turned_deg=math.degrees(turned),
                    steer_us=steer_sent, v_cmd=v_cmd, thr=thr, thr_us=thr_us, imu_x=imu[0], imu_y=imu[1],
                    imu_z=imu[2], loop_ms=1000 * (clock.now() - now))
        if stop_t is not None and now - stop_t > 1.5:
            break
        next_t += DT
        if clock.now() > next_t + DT:
            next_t = clock.now()
        clock.sleep_until(next_t)
    hw.neutral()
    if len(pts) >= 20:
        xc, yc, r, rms = fit_circle(*np.array(pts).T)
        line = (f"circle fit ({len(pts)} positions after the first quarter turn, {abs(math.degrees(turned)):.0f} deg "
                f"turned {'left' if turned > 0 else 'right'}): radius {r:.3f} m, center ({xc:+.2f}, {yc:+.2f}), "
                f"rms residual {rms:.3f} m")
    else:
        line = f"too few positions for a circle fit ({len(pts)})"
    print(line)
    if log:
        log.note(line)
    return result


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["esc-test", "steer-test", "circle", "scripted", "policy"])
    ap.add_argument("--model", default="models/policy.onnx", help="--mode policy: ONNX file from train.export_onnx")
    ap.add_argument("--speed", type=float, default=0.8,
                    help=f"--mode scripted / circle: target speed, m/s (circle: at most {CIRCLE_MAX_SPEED})")
    ap.add_argument("--cone-keepout", type=float, default=SafetyConfig().cone_keepout,
                    help="m from a cone center at which the shield stops the car and the run ends "
                         "(default %(default)s); 0 = off, as in v1 training: v1.6 cuts to ~0.27 m "
                         "and would be stopped at the first lobe")
    ap.add_argument("--sample", action="store_true",
                    help="--mode policy: draw actions from N(mean, std) (v3 exports), inside the shield")
    ap.add_argument("--blaster-fallback", action=argparse.BooleanOptionalAction, default=True,
                    help=f"layout-1 policies (v1.6): hold an unseen blaster up to {BLASTER_HOLD} s, then use one at "
                         "the seat aimed at the center crossing (default on; --no-blaster-fallback to turn off). "
                         "Layout-3 (v3) policies always see the real blaster.")
    ap.add_argument("--blaster-seat", type=float, nargs=2, default=BLASTER_SEAT, metavar=("X", "Y"),
                    help="m, the fallback blaster's position until the real one has been seen (default %(default)s)")
    ap.add_argument("--esc-map", default="course", choices=["course", "floor"],
                    help="throttle mapping (sim/esc.py): course = speed per count fitted on the course with "
                         "dithering between counts (v2.8, default); floor = the v2.2 mapping")
    ap.add_argument("--start-kick", action=argparse.BooleanOptionalAction, default=True,
                    help=f"start-up kick (v2.11): below {esc.KICK_BELOW} m/s with a forward request, send at least "
                         f"--kick-count for {esc.KICK_TIME} s, then the normal map (default on)")
    ap.add_argument("--kick-count", type=int, default=esc.KICK_COUNT,
                    help="PCA9685 count of the start-up kick (default %(default)s = %(default)s.5 * 20000/4096 us)")
    ap.add_argument("--cone-geom", action="store_true",
                    help=f"cone keep-out from the geometry ({CONE_KEEPOUT_GEOM} m, v2.11) instead of --cone-keepout")
    ap.add_argument("--crossing-rule", action="store_true",
                    help="--mode scripted: slow down / yield at the center crossing when the Mavericks "
                         "will reach it first (v2.9)")
    ap.add_argument("--stall-stop", type=float, default=1.5,
                    help="s of moving throttle pulses with the car moving less than 0.15 m before the run is "
                         "stopped as stuck (default %(default)s; 0 = off)")
    ap.add_argument("--stuck-retries", type=int, default=3,
                    help="when stuck: neutral for --stuck-pause s, then retry with a start-up kick, up to this "
                         "many times before the run ends (v2.14; default %(default)s, 0 = end at once as before)")
    ap.add_argument("--stuck-pause", type=float, default=5.0, help="s of neutral before a stuck retry (default %(default)s)")
    ap.add_argument("--vmax", type=float, default=1.0,
                    help=f"speed limit for the safety shield, m/s (capped at its own {V_MAX_SHIELD})")
    ap.add_argument("--laps", type=int, default=5)
    ap.add_argument("--max-time", type=float, default=150.0, help="s, then stop")
    # home lan ip removed for the public repo. pi4.local works if the tracker pi is named pi4,
    # otherwise pass --telemetry tcp://<your pi4 ip>:5556
    ap.add_argument("--telemetry", default=f"tcp://pi4.local:{TELEMETRY_PORT}", help="ZeroMQ endpoint of track.py --pub")
    ap.add_argument("--steer-trim-us", type=int, default=0, help="added to the steering center")
    ap.add_argument("--imu-lat-axis", default="x", choices=["none", "x", "y"],
                    help="MPU-6050 axis that points sideways (default %(default)s, from the Oct 25 M3 "
                         "figure-eight, v2.5); 'none' = the shield gets no lateral acceleration "
                         "(rollover detection still works)")
    ap.add_argument("--esc-start-us", type=int, default=1540)
    ap.add_argument("--esc-step-us", type=int, default=10)
    ap.add_argument("--esc-max-us", type=int, default=1600, help=f"capped at THROTTLE_CEILING_US ({THROTTLE_CEILING_US})")
    ap.add_argument("--step-time", type=float, default=2.0, help="esc-test: s per throttle step")
    ap.add_argument("--max-dist", type=float, default=2.5, help="esc-test: m from the start of a step, then neutral")
    ap.add_argument("--steer-step-us", type=int, default=25, help="steer-test: pulse step")
    ap.add_argument("--steer-max-us", type=int, default=500,
                    help=f"steer-test: furthest from center (capped at {STEER_TEST_LIMIT_US})")
    ap.add_argument("--steer-us", type=int, default=None,
                    help="circle: fixed steering pulse (the full lock found with --mode steer-test)")
    ap.add_argument("--circles", type=float, default=2.0, help="circle: full turns, then stop")
    ap.add_argument("--circle-max-dist", type=float, default=1.8,
                    help="circle: m from the start position at which the run stops (radius up to ~0.9 m)")
    ap.add_argument("--log-dir", default=os.path.expanduser("~/mvm/logs"))
    ap.add_argument("--lights", action=argparse.BooleanOptionalAction, default=True,
                    help="NeoPixel status lights (v2.13): green ready, hit side blinks red, yellow re-arming")
    ap.add_argument("--lights-pin", type=int, choices=(18, 10), default=18,
                    help="18 = pin 12, PWM, needs root (sudo); 10 = pin 19, SPI, no root")
    ap.add_argument("--dry-run", action="store_true", help="no PCA9685, relay, switches, IMU or lights")
    ap.add_argument("--yes", action="store_true", help="skip the 'press Enter' prompts")
    return ap


# i2c write failed -> relay cut and latched
def i2c_failure(hw, sup, err, log=None, ask=input, recover_s=2.0, sleep=time.sleep, clock=time.monotonic):
    sup.cut()
    head = f"I2C FAILURE: {err}. Relay CUT (throttle signal disconnected)."
    print("\n" + "!" * 72 + "\n" + head, flush=True)
    if log:
        log.note(head)
    ok, t_end = False, clock() + recover_s
    while not ok and clock() < t_end:
        ok = hw.neutral() is not False
        if not ok:
            ok = hw.outputs_off() is not False
            how = "PCA9685 outputs stopped (sleep)"
        else:
            how = "neutral written"
        if not ok:
            sleep(0.05)
    if ok:
        sleep(1.0)
        sup.release()
        line = f"I2C failure, relay cut; PCA9685 reached again ({how}), relay released"
    else:
        line = "I2C failure: PCA9685 unreachable, relay HELD CUT"
        print(line + ". SWITCH THE ESC OFF NOW.", flush=True)
        if ask:
            ask("Press Enter once the ESC is off (the relay is released when this program exits)... ")
    print(line + "\n" + "!" * 72, flush=True)
    if log:
        log.note(line)
    return line


def main():
    args = build_parser().parse_args()

    def on_term(signum, frame):
        raise SystemExit("SIGTERM")
    signal.signal(signal.SIGTERM, on_term)

    hw = sup = log = lights = None
    result, code = "not started", 0
    try:
        hw = DryRunPCA() if args.dry_run else PCA9685()
        sup = Supervisor(hardware=not args.dry_run)
        if args.lights and not args.dry_run:
            strip, msg = open_lights(args.lights_pin)
            print(msg, flush=True)
            lights = StatusLights(sup, strip).start() if strip is not None else None
        watchdog = Watchdog(hw, on_fail=sup.cut)
        watchdog.start()
        tel = Telemetry(args.telemetry)
        imu_report(hw, args)
        if not args.dry_run and not args.yes:
            print("WHEELS OFF THE GROUND. Sending NEUTRAL: switch the ESC on and wait for its beep.")
            input("Then put the car down and press Enter... ")
        if args.mode == "esc-test":
            log = CsvLog(args.log_dir, "esc-test", ESC_COLS)
            result = run_esc_test(args, tel, hw, sup, watchdog=watchdog, log=log)
        elif args.mode == "steer-test":
            log = CsvLog(args.log_dir, "steer-test", STEER_COLS)
            result = run_steer_test(args, tel, hw, sup, watchdog=watchdog, log=log)
        elif args.mode == "circle":
            log = CsvLog(args.log_dir, "circle", CIRCLE_COLS)
            log.note(json.dumps({k: v for k, v in vars(args).items()}))
            result = run_circle(args, tel, hw, sup, watchdog=watchdog, log=log)
            log.note(result)
        else:
            log = CsvLog(args.log_dir, args.mode, DRIVE_COLS)
            log.note(json.dumps({k: v for k, v in vars(args).items()}))
            result = run_course(args, tel, hw, sup, watchdog=watchdog, log=log)
            log.note(result)
    except PwmWriteError as e:
        result, code = i2c_failure(hw, sup, e, log, ask=None if args.yes else input), 2
    except KeyboardInterrupt:
        result = "Ctrl+C"
    except SystemExit as e:
        result = f"stopped: {e}"
        raise
    except BaseException as e:
        result, code = f"ERROR {type(e).__name__}: {e}", 1
        raise
    finally:
        ok = hw.neutral() if hw is not None else None
        relay = sup.close(neutral_ok=ok is not False) if sup is not None else "not set up"
        print(f"{'neutral' if ok is not False else 'NEUTRAL NOT WRITTEN'}" + ("" if hw is not None else " (no PCA9685)")
              + f", relay {relay} ({result})", flush=True)
        if lights is not None:
            print(lights.close(), flush=True)
    if code:
        sys.exit(code)


if __name__ == "__main__":
    main()
