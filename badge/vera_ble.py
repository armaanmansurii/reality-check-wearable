"""Runs ON THE RASPBERRY PI BADGE. The Bluetooth side of the badge for Hamza's Vera app.

Implements docs/BADGE_BLE_SPEC.md from github.com/HamzaLovesCoding/Vera:
  - advertises "Vera Badge" with service 7e5a0001-...
  - Button Event (notify/read): one 8-byte event per gesture (single, double, triple, long press)
  - Haptic Command (write without response): the six presets, the 4-byte custom form, the 4-byte breathing
    guide (FE inhale/100ms exhale/100ms cycles) and 00 = stop
  - Status (read/notify): firmware version and flags (has mic, has camera)
  - Battery Service 0x180F (the Pi has no battery gauge, so this reports BATTERY_PERCENT, default 100)
Plus additions for fetching the badge's camera frame (/frame) and last 15 s of sound (/room_audio) over Wi-Fi:
  - Media URL 7e5a0007-... (encrypted read): "http://<badge-ip>:8001"
  - Media Token 7e5a0008-... (encrypted read): the BADGE_TOKEN, sent as the X-Badge-Token header. Only a
    bonded phone can read it, so nobody has to copy the token by hand.
  - Media Key 7e5a0009-... (encrypted read): the 32 bytes that decrypt /frame and /room_audio. It never
    crosses the Wi-Fi, so seeing the token in a request isn't enough to see or hear anything.

By default this also runs badge_server.py's Wi-Fi endpoints in the same process, so the motor, camera and
mic are opened once. Use --ble-only for button + motor only (no camera or mic needed).

Wiring:
    Button:  one leg -> Pi pin 22 (GPIO 25), other leg -> Pi pin 20 (GND). Internal pull-up; change with BUTTON_PIN.
    Motor:   as in badge_server.py (IN -> pin 16, GPIO 23).
    Screen:  optional, see badge_screen.py (SDA -> pin 13, SCL -> pin 11).

Setup on the Pi (after badge_server.py's setup):
    pip install bless --break-system-packages
    sudo bluetoothctl    then:  power on / agent NoInputNoOutput / default-agent / pairable on / quit
Run:
    BADGE_TOKEN=pick-a-long-secret python3 vera_ble.py
Test without the app: nRF Connect on a phone -> connect to "Vera Badge" -> enable notifications on
7e5a0002 -> press the button and read the bytes (single tap, seq 0 starts 01 01 00 00 ...).

Status: the gesture, byte and haptic logic is tested (tests/test_vera_ble.py). The Bluetooth glue follows
the bless library's API but has NOT been run on a real Pi yet; the first hardware test will tell.
"""
import argparse
import asyncio
import os
import socket
import struct
import threading
import time

SERVICE = "7e5a0001-6c1f-4d6b-9a2e-5b8f3c1d0e01"
BUTTON_EVENT = "7e5a0002-6c1f-4d6b-9a2e-5b8f3c1d0e01"
HAPTIC_CMD = "7e5a0003-6c1f-4d6b-9a2e-5b8f3c1d0e01"
STATUS = "7e5a0004-6c1f-4d6b-9a2e-5b8f3c1d0e01"
MEDIA_URL = "7e5a0007-6c1f-4d6b-9a2e-5b8f3c1d0e01"
MEDIA_TOKEN = "7e5a0008-6c1f-4d6b-9a2e-5b8f3c1d0e01"
MEDIA_KEY = "7e5a0009-6c1f-4d6b-9a2e-5b8f3c1d0e01"
BATTERY_SERVICE = "0000180f-0000-1000-8000-00805f9b34fb"
BATTERY_LEVEL = "00002a19-0000-1000-8000-00805f9b34fb"

FIRMWARE = (0, 1)
BUTTON_PIN = int(os.environ.get("BUTTON_PIN", "25"))
BATTERY_PERCENT = int(os.environ.get("BATTERY_PERCENT", "100"))

SINGLE, DOUBLE, TRIPLE, LONG = 0x01, 0x02, 0x03, 0x04
SCREEN_KIND = {SINGLE: "single", DOUBLE: "double", TRIPLE: "triple", LONG: "long"}

# Preset haptics from the spec, as [buzz, pause, buzz, ...] in ms
HAPTIC_PRESETS = {
    0x01: [200],                         # press acknowledged (60 ms barely got the motor spinning)
    0x02: [200],                         # check-in: nothing picked up
    0x03: [150, 150, 150],               # speech picked up, source identified
    0x04: [150, 150, 150, 150, 150],     # unclear, look at the phone
    0x05: [80, 120, 80],                 # double tap confirmed
    0x06: [80, 120, 80, 120, 80],        # triple tap confirmed
}


# ---------------------------------------------------------------- pure logic (tested)

class GestureDetector:
    """The spec's gesture timing: long press fires at 2 s while held; taps within 400 ms join a sequence;
    the 3rd tap fires at once; 1 or 2 taps fire 400 ms after the last release. Times are in ms.
    press/release/tick each return a list of gesture codes that just fired (usually empty)."""

    def __init__(self, long_ms=2000, tap_gap_ms=400):
        self.long_ms, self.tap_gap_ms = long_ms, tap_gap_ms
        self.pressed = False
        self.held_since = 0
        self.long_fired = False
        self.taps = 0
        self.last_release = 0

    def tick(self, t):
        if self.pressed and not self.long_fired and t - self.held_since >= self.long_ms:
            self.long_fired, self.taps = True, 0
            return [LONG]
        if not self.pressed and self.taps and t - self.last_release >= self.tap_gap_ms:
            code = DOUBLE if self.taps == 2 else SINGLE
            self.taps = 0
            return [code]
        return []

    def press(self, t):
        fired = self.tick(t)          # a sequence that already timed out fires first
        self.pressed, self.held_since, self.long_fired = True, t, False
        return fired

    def release(self, t):
        fired = self.tick(t)          # a long press that reached 2 s fires even if tick() was late
        self.pressed = False
        if self.long_fired:
            return fired
        self.taps += 1
        if self.taps == 3:
            self.taps = 0
            return fired + [TRIPLE]
        self.last_release = t
        return fired


def button_event(code, seq, uptime_ms):
    """8 bytes, little-endian: version 1, event code, seq u16, uptime u32."""
    return struct.pack("<BBHI", 1, code, seq & 0xFFFF, uptime_ms & 0xFFFFFFFF)


STOP = 0x00
BREATHE = 0xFE


def parse_haptic(data):
    """Haptic Command bytes -> [buzz, pause, ...] ms, or None if the command isn't valid.
    00 stops whatever is playing. FE in ex cycles plays the breathing guide (in/ex in 100 ms steps)."""
    data = bytes(data)
    if len(data) == 1:
        if data[0] == STOP:
            return [0]
        return list(HAPTIC_PRESETS[data[0]]) if data[0] in HAPTIC_PRESETS else None
    if len(data) == 4 and data[0] == 0xFF:
        count = min(5, max(1, data[1]))
        on = min(800, max(30, data[2] * 10))
        off = min(800, max(30, data[3] * 10))
        return ([on, off] * count)[:-1]
    if len(data) == 4 and data[0] == BREATHE:
        from badge_server import breathing_pattern
        inhale = min(8000, max(2000, data[1] * 100))       # same limits as badge_server's /breathe
        exhale = min(10000, max(2000, data[2] * 100))
        cycles = min(12, max(1, data[3]))
        return breathing_pattern(inhale, exhale, cycles)
    return None


def status_bytes(has_mic, has_camera, charging=False, firmware=FIRMWARE):
    flags = (1 if has_mic else 0) | (2 if has_camera else 0) | (4 if charging else 0)
    return bytes([1, firmware[0], firmware[1], flags])


def local_ip():
    """The Pi's Wi-Fi address (no packets are sent; this only asks the OS which interface it would use)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


# ---------------------------------------------------------------- Bluetooth glue (Pi only)

class Badge:
    def __init__(self, motor, has_mic, has_camera, media_url="", media_token="", media_key=b"", media_port=None,
                 screen=None):
        self.motor = motor
        self.screen = screen
        # With a port, the Media URL is worked out at each read: at boot the Wi-Fi may not have an address yet,
        # and the router can hand out a new one later.
        self.media_port = media_port
        self.detector = GestureDetector()
        self.lock = threading.Lock()
        self.seq = 0
        self.start = time.monotonic()
        self.values = {
            BUTTON_EVENT: bytearray(button_event(0, 0, 0)),
            STATUS: bytearray(status_bytes(has_mic, has_camera)),
            BATTERY_LEVEL: bytearray([max(0, min(100, BATTERY_PERCENT))]),
            MEDIA_URL: bytearray(media_url.encode()),
            MEDIA_TOKEN: bytearray(media_token.encode()),
            MEDIA_KEY: bytearray(media_key),
        }
        self.server = None
        self.loop = None

    def now_ms(self):
        return int((time.monotonic() - self.start) * 1000)

    def fire(self, codes):
        if self.loop is None:
            return      # a press while Bluetooth is still starting up; nobody could be listening yet
        for code in codes:
            self.motor.play(HAPTIC_PRESETS[0x01])      # the spec: buzz on every recognised gesture
            data = button_event(code, self.seq, self.now_ms())
            self.seq = (self.seq + 1) & 0xFFFF
            self.loop.call_soon_threadsafe(self.notify, BUTTON_EVENT, data)
            if self.screen:
                self.screen.show(SCREEN_KIND[code] if self.phone_listening() else "no_phone")

    def phone_listening(self):
        """True while a phone has asked to be told about presses. Without one, nothing happens after a press."""
        try:
            return any(str(u).lower() == BUTTON_EVENT for u in self.server.app.subscribed_characteristics)
        except AttributeError:
            return False

    def notify(self, uuid, data):
        self.values[uuid] = bytearray(data)
        ch = self.server.get_characteristic(uuid) if self.server else None
        if ch is None:
            return
        ch.value = self.values[uuid]
        self.server.update_value(SERVICE, uuid)

    def on_press(self):
        with self.lock:
            self.fire(self.detector.press(self.now_ms()))

    def on_release(self):
        with self.lock:
            self.fire(self.detector.release(self.now_ms()))

    async def ticker(self):
        while True:
            await asyncio.sleep(0.02)
            with self.lock:
                self.fire(self.detector.tick(self.now_ms()))

    def on_read(self, characteristic, **kwargs):
        uuid = str(characteristic.uuid).lower()
        if uuid == MEDIA_URL and self.media_port:
            return bytearray(f"http://{local_ip()}:{self.media_port}".encode())
        return self.values.get(uuid, characteristic.value)

    def on_write(self, characteristic, value, **kwargs):
        if str(characteristic.uuid).lower() == HAPTIC_CMD:
            pattern = parse_haptic(value)
            if pattern:
                self.motor.play(pattern)

    async def run(self):
        from bless import BlessServer, GATTAttributePermissions as P, GATTCharacteristicProperties as C
        self.loop = asyncio.get_running_loop()
        self.server = BlessServer(name="Vera Badge", loop=self.loop)
        self.server.read_request_func = self.on_read
        self.server.write_request_func = self.on_write
        enc_r, enc_w = P.read_encryption_required, P.write_encryption_required
        await self.server.add_new_service(SERVICE)
        await self.server.add_new_characteristic(SERVICE, BUTTON_EVENT, C.read | C.notify, self.values[BUTTON_EVENT], enc_r)
        # bless only turns "write" into BlueZ's encrypt-write, so "write" is listed too: without it, a phone that
        # never paired could buzz the badge with a write-without-response.
        await self.server.add_new_characteristic(SERVICE, HAPTIC_CMD, C.write | C.write_without_response, None, enc_w)
        await self.server.add_new_characteristic(SERVICE, STATUS, C.read | C.notify, self.values[STATUS], P.readable)
        await self.server.add_new_characteristic(SERVICE, MEDIA_URL, C.read, self.values[MEDIA_URL], enc_r)
        await self.server.add_new_characteristic(SERVICE, MEDIA_TOKEN, C.read, self.values[MEDIA_TOKEN], enc_r)
        await self.server.add_new_characteristic(SERVICE, MEDIA_KEY, C.read, self.values[MEDIA_KEY], enc_r)
        await self.server.add_new_service(BATTERY_SERVICE)
        await self.server.add_new_characteristic(BATTERY_SERVICE, BATTERY_LEVEL, C.read | C.notify,
                                                 self.values[BATTERY_LEVEL], P.readable)
        await self.server.start()
        print("Advertising as 'Vera Badge'. Press the button to test.")
        await self.ticker()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ble-only", action="store_true", help="button + motor only; no camera, mic or Wi-Fi endpoints")
    args = ap.parse_args()

    import badge_server as bs
    from badge_screen import BadgeScreen, Oled
    from gpiozero import Button, DigitalOutputDevice

    if args.ble_only:
        pin = DigitalOutputDevice(bs.HAPTIC_PIN)
        motor, has_media = bs.HapticMotor(pin.on, pin.off), False
    else:
        camera_jpeg, audio, motor = bs.start_hardware()
        app = bs.create_app(camera_jpeg, audio, motor)
        threading.Thread(target=lambda: app.run(host="0.0.0.0", port=bs.PORT), daemon=True).start()
        has_media = True
        if not bs.TOKEN:
            print("WARNING: no BADGE_TOKEN set; anyone on this Wi-Fi could request a photo.")

    badge = Badge(motor, has_mic=has_media, has_camera=has_media,
                  media_token=bs.TOKEN if has_media else "", media_key=bs.MEDIA_KEY if has_media else b"",
                  media_port=bs.PORT if has_media else None, screen=BadgeScreen(Oled()).begin())
    button = Button(BUTTON_PIN, pull_up=True, bounce_time=0.03)
    button.when_pressed = badge.on_press
    button.when_released = badge.on_release
    motor.play([40, 100, 40])     # two tiny ticks: the badge is ready
    asyncio.run(badge.run())


if __name__ == "__main__":
    main()
