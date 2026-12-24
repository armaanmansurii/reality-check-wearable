"""The badge's small screen (0.96" OLED, 128x64, SSD1306): a face that reacts to the button.

It only ever shows which press was noticed, never what a check-in picked up: other people can read it.
The badge works the same without a screen. Any screen problem is printed once and never reaches the button.

Wiring: SDA -> Pi pin 13 (GPIO 27), SCL -> pin 11 (GPIO 17), GND -> pin 9, VCC -> pin 1 (3.3 V).
Those aren't the Pi's own I2C pins, so /boot/firmware/config.txt needs (setup_pi.sh adds it):
    dtoverlay=i2c-gpio,bus=3,i2c_gpio_sda=27,i2c_gpio_scl=17
Preview every picture on a laptop:  python3 badge_screen.py preview.png
"""
import os
import threading
import time

W, H = 128, 64
BUS = int(os.environ.get("SCREEN_I2C_BUS", "3"))
ADDRESS = 0x3C
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# How long each picture stays, in seconds, before the face comes back.
CHECKING_S = 4
SHOW_S = {"single": 9, "double": 6, "triple": 6, "long": 9, "no_phone": 5}
BLINK_EVERY_S, BLINK_S = 5, 0.2
REFRESH_S = 30      # start the screen again this often, in case a loose wire reset it


# ---------------------------------------------------------------- pictures (tested)

def scene(kind, t):
    """What to draw t seconds into `kind`: (picture, caption). None once it's over."""
    if kind == "idle":
        # Shifts by a pixel or two each minute so the same dots aren't lit all day.
        return ("blink" if t % BLINK_EVERY_S > BLINK_EVERY_S - BLINK_S else "smile"), ""
    if t >= SHOW_S[kind]:
        return None
    if kind == "single":
        return "smile", "Check-in" if t < CHECKING_S else "See your phone"
    if kind == "long":      # where did that sound come from?
        return ("listen", "Checking" + "." * (1 + int(t * 2) % 3)) if t < CHECKING_S else ("smile", "See your phone")
    if kind == "no_phone":
        return "asleep", "Phone not connected"
    return {"double": "message", "triple": "call"}[kind], "See your phone"


def draw(picture, caption="", shift=0):
    from PIL import Image, ImageDraw
    im = Image.new("1", (W, H))
    d = ImageDraw.Draw(im)
    x = W // 2 + (shift % 3 - 1) * 2
    y = (22 if caption else 27) + (0 if caption else shift % 2)
    k = 1.0 if caption else 1.4      # the face is bigger when it has the screen to itself
    s = lambda v: int(round(v * k))
    if picture in ("smile", "blink", "listen", "asleep"):
        for side in (-1, 1):
            ex, ey = x + side * s(20), y - s(6)
            if picture in ("blink", "asleep"):
                d.line((ex - s(6), ey, ex + s(6), ey), fill=1, width=3)
            else:
                r = s(7) if picture == "listen" else s(5)
                d.ellipse((ex - r, ey - r, ex + r, ey + r), fill=1)
                if picture == "listen":
                    d.ellipse((ex - 1, ey - r + 2, ex + 3, ey - r + 6), fill=0)
        if picture == "listen":
            d.ellipse((x - 4, y + 7, x + 4, y + 15), outline=1, width=2)
            for side, a0, a1 in ((-1, 120, 240), (1, -60, 60)):      # sound waves on both sides
                for r in (10, 18):
                    cx = x + side * 34
                    d.arc((cx - r, y - 4 - r, cx + r, y - 4 + r), a0, a1, fill=1, width=2)
        elif picture == "asleep":
            d.line((x - 7, y + 11, x + 7, y + 11), fill=1, width=2)
        else:
            d.arc((x - s(14), y - s(12), x + s(14), y + s(14)), 25, 155, fill=1, width=3)
    elif picture == "message":
        d.rounded_rectangle((x - 24, 4, x + 24, 32), radius=8, outline=1, width=2)
        d.polygon([(x - 14, 31), (x - 14, 41), (x - 3, 31)], fill=1)
        for i in (-1, 0, 1):
            d.ellipse((x + i * 12 - 3, 15, x + i * 12 + 3, 21), fill=1)
    elif picture == "call":
        d.chord((x - 30, 8, x + 30, 44), 180, 360, fill=1)       # a handset lying face down
        d.ellipse((x - 17, 19, x + 17, 45), fill=0)
        for side in (-1, 1):
            d.rounded_rectangle((x + side * 23 - 8, 24, x + side * 23 + 8, 36), radius=4, fill=1)
    if caption:
        font = _font(d, caption)
        # Centred on the longest form, so "Checking" doesn't jiggle as its dots change.
        full = caption.rstrip(".") + "..." if caption.endswith(".") else caption
        d.text(((W - d.textlength(full, font=font)) // 2, H - 16), caption, font=font, fill=1)
    return im


def _font(d, text):
    from PIL import ImageFont
    for size in (13, 12, 11, 10, 9):
        try:
            f = ImageFont.truetype(FONT, size)
        except OSError:
            return ImageFont.load_default()
        if d.textlength(text, font=f) <= W - 4:
            break
    return f


def pages(im):
    """The picture as the SSD1306 wants it: 8 rows of 128 bytes, each byte a column of 8 dots, top dot first."""
    px = im.load()
    return [bytes(sum(1 << b for b in range(8) if px[x, p * 8 + b]) for x in range(W)) for p in range(H // 8)]


# ---------------------------------------------------------------- the screen itself

class Oled:
    """Sends pictures to an SSD1306 over I2C."""
    START = (0xAE, 0xD5, 0x80, 0xA8, 0x3F, 0xD3, 0x00, 0x40, 0x8D, 0x14, 0x20, 0x02, 0xA1, 0xC8, 0xDA, 0x12,
             0x81, 0x60, 0xD9, 0xF1, 0xDB, 0x40, 0xA4, 0xA6)

    def __init__(self):
        self.bus = None

    def _send(self, data):
        from smbus2 import SMBus, i2c_msg
        if self.bus is None:
            self.bus = SMBus(BUS)
        self.bus.i2c_rdwr(i2c_msg.write(ADDRESS, data))

    def start(self):
        self._send([0x00, *self.START])

    def show(self, im):
        for p, row in enumerate(pages(im)):
            self._send([0x00, 0xB0 | p, 0x00, 0x10])
            for i in range(0, W, 32):
                self._send([0x40, *row[i:i + 32]])
        self._send([0x00, 0xAF])


class BadgeScreen:
    """Keeps the screen up to date from its own thread. show() returns at once, so a press is never held up."""

    def __init__(self, oled, clock=time.monotonic):
        self.oled, self.clock = oled, clock
        self.kind, self.since = "idle", clock()
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.drawn = None
        self.started = None
        self.broken = False

    def show(self, kind):
        with self.lock:
            self.kind, self.since = kind, self.clock()
        self.wake.set()

    def step(self):
        """Draws what should be on screen now, if it changed. Returns seconds until the next look."""
        now = self.clock()
        with self.lock:
            what = scene(self.kind, now - self.since)
            if what is None:
                self.kind, self.since = "idle", now
                what = scene("idle", 0)
            shift = int(now // 60) if self.kind == "idle" else 1
        try:
            if self.started is None or now - self.started >= REFRESH_S:
                self.oled.start()
                self.started, self.drawn = now, None
            if self.drawn != (what, shift):
                self.oled.show(draw(*what, shift=shift))
                self.drawn = (what, shift)
            if self.broken:
                print("Screen: working again.", flush=True)
            self.broken = False
            return 0.1
        except Exception as e:      # no screen, a loose wire, or a missing package: the badge carries on
            if not self.broken:
                print(f"Screen: not available ({e}). Trying again every 10 s.", flush=True)
            self.broken, self.started = True, None
            return 10

    def run(self):
        while True:
            self.wake.wait(self.step())
            self.wake.clear()

    def begin(self):
        threading.Thread(target=self.run, daemon=True).start()
        return self


def preview(path):
    from PIL import Image
    shots = [("idle", 1), ("idle", 4.9), ("single", 1), ("long", 1), ("long", 5), ("double", 1), ("triple", 1), ("no_phone", 1)]
    sheet = Image.new("L", (4 * (W * 2 + 16) + 16, 2 * (H * 2 + 16) + 16), 90)
    for i, (kind, t) in enumerate(shots):
        im = draw(*scene(kind, t), shift=1).convert("L").resize((W * 2, H * 2), Image.NEAREST)
        sheet.paste(im, (16 + i % 4 * (W * 2 + 16), 16 + i // 4 * (H * 2 + 16)))
    sheet.save(path)


if __name__ == "__main__":
    import sys
    preview(sys.argv[1] if len(sys.argv) > 1 else "preview.png")
