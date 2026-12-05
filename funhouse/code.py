# =====================================================
# Author: Stephen Newcomb
# Date: 2026-09-23
# Last Updated: 2026-10-01
#
# Program Description:
#     CircuitPython for the Adafruit FunHouse on the Mavericks
# car. Two lever switches behind foam panels detect dart hits, a
# relay cuts the motor for 3 s, and the NeoPixel strip shows the
# state (green ready, red on the hit side, yellow re-arming).
#
# Additional notes:
#     Copy to the FunHouse as code.py. UP button = early reset,
# DOWN button = test hit.
# =====================================================

import time
import board
import countio
import digitalio
import adafruit_dotstar
import neopixel

# HIT = 3 SECOND MOTOR CUT, THEN IT RE-ARMS
HIT_SECONDS = 3.0
BLINK_SECONDS = 0.25
REARM_SECONDS = 1.0

STRIP_PIXELS = 30
STRIP_BRIGHTNESS = 0.08
SWAP_STRIP_SIDES = False

GREEN = (0, 255, 0)
RED = (255, 0, 0)
YELLOW = (255, 150, 0)
OFF = (0, 0, 0)

board_lights = adafruit_dotstar.DotStar(board.DOTSTAR_CLOCK, board.DOTSTAR_DATA, 5, brightness=0.2)
strip = neopixel.NeoPixel(board.A1, STRIP_PIXELS, brightness=STRIP_BRIGHTNESS, auto_write=False)
HALF = STRIP_PIXELS // 2


def show(color, side=None):
    board_lights.fill(color)
    if side in ("LEFT", "RIGHT"):
        left_half = (side == "LEFT") != SWAP_STRIP_SIDES
        for i in range(STRIP_PIXELS):
            strip[i] = color if (i < HALF) == left_half else OFF
    else:
        strip.fill(color)
    strip.show()


left = countio.Counter(board.A0, edge=countio.Edge.FALL, pull=digitalio.Pull.UP)
right = countio.Counter(board.PIR_SENSE, edge=countio.Edge.FALL, pull=digitalio.Pull.UP)

relay = digitalio.DigitalInOut(board.A2)
relay.switch_to_output(value=False)


def make_button(pin):
    b = digitalio.DigitalInOut(pin)
    b.switch_to_input(pull=digitalio.Pull.DOWN)
    return b


reset_button = make_button(board.BUTTON_UP)
test_button = make_button(board.BUTTON_DOWN)

hits = 0
state = "ARMING"
armed_at = 0.0
hit_started = 0.0
hit_side = None
blink_on = True


def go_arming():
    global state, armed_at
    relay.value = False
    show(YELLOW)
    state = "ARMING"
    armed_at = time.monotonic() + REARM_SECONDS
    left.reset()
    right.reset()


def go_ready():
    global state
    left.reset()
    right.reset()
    show(GREEN)
    state = "READY"
    print("READY   hits so far: %d" % hits)


def go_hit(side):
    global state, hits, hit_started, hit_side, blink_on
    relay.value = True
    hit_side = side
    hit_started = time.monotonic()
    blink_on = True
    show(RED, side)
    hits += 1
    state = "HIT"
    print("HIT %s!   #%d   (auto-reset in %d s)" % (side, hits, HIT_SECONDS))


go_arming()

# ARMING -> READY -> HIT -> ARMING ...
while True:
    now = time.monotonic()
    if state == "ARMING":
        if now >= armed_at:
            go_ready()
    elif state == "READY":
        if left.count:
            go_hit("LEFT")
        elif right.count:
            go_hit("RIGHT")
        elif test_button.value:
            go_hit("TEST")
    else:
        elapsed = now - hit_started
        if elapsed >= HIT_SECONDS or reset_button.value:
            go_arming()
        else:
            should_be_on = int(elapsed / BLINK_SECONDS) % 2 == 0
            if should_be_on != blink_on:
                blink_on = should_be_on
                show(RED if blink_on else OFF, hit_side)
    time.sleep(0.005)
