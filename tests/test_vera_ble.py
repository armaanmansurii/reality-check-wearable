"""The badge's Bluetooth logic, checked against Hamza's BADGE_BLE_SPEC.md (no Bluetooth needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "badge"))
import vera_ble as vb  # noqa: E402


def run(steps, until=None):
    """steps: list of (t_ms, "press"/"release"). Ticks every 10 ms like the real loop. Returns [(t, code)]."""
    d, out = vb.GestureDetector(), []
    end = until or (steps[-1][0] + 1000)
    actions = dict(steps)
    for t in range(0, end + 1, 10):
        if t in actions:
            out += [(t, c) for c in getattr(d, actions[t])(t)]
        out += [(t, c) for c in d.tick(t)]
    return out


def test_single_tap_fires_after_400ms():
    assert run([(0, "press"), (100, "release")]) == [(500, vb.SINGLE)]


def test_double_tap():
    assert run([(0, "press"), (100, "release"), (300, "press"), (400, "release")]) == [(800, vb.DOUBLE)]


def test_triple_tap_fires_immediately():
    ev = run([(0, "press"), (100, "release"), (300, "press"), (400, "release"), (600, "press"), (700, "release")])
    assert ev == [(700, vb.TRIPLE)]


def test_long_press_fires_at_2s_and_ignores_release():
    assert run([(0, "press"), (3000, "release")]) == [(2000, vb.LONG)]


def test_slow_taps_are_two_singles():
    assert [c for _, c in run([(0, "press"), (100, "release"), (700, "press"), (800, "release")])] == [vb.SINGLE, vb.SINGLE]


def test_tap_then_long_press():
    ev = run([(0, "press"), (100, "release"), (300, "press"), (2400, "release")])
    assert [c for _, c in ev] == [vb.LONG]   # held past 2 s: the earlier tap is dropped, as in the spec's pseudo-code


def test_button_event_bytes_match_spec_example():
    # Spec: double tap, seq 7, uptime 123456 ms -> 01 02 07 00 40 E2 01 00
    assert vb.button_event(vb.DOUBLE, 7, 123456) == bytes.fromhex("0102070040E20100")


def test_seq_wraps():
    assert vb.button_event(vb.SINGLE, 65536, 0)[2:4] == b"\x00\x00"


def test_haptic_presets_and_custom():
    assert vb.parse_haptic(b"\x01") == [200]
    assert vb.parse_haptic(b"\x04") == [150, 150, 150, 150, 150]
    assert vb.parse_haptic(bytes.fromhex("FF020F0F")) == [150, 150, 150]          # spec example
    assert vb.parse_haptic(bytes.fromhex("FF09FF01")) == [800, 30] * 4 + [800]      # clamped
    assert vb.parse_haptic(b"\x09") is None and vb.parse_haptic(b"\xff\x01") is None


def test_status_flags():
    assert vb.status_bytes(True, True) == bytes([1, 0, 1, 3])
    assert vb.status_bytes(False, False, charging=True)[3] == 4


class FakeMotor:
    def __init__(self):
        self.played = []

    def play(self, ms):
        self.played.append(ms)


class FakeServer:
    def __init__(self):
        self.updates = []

    def get_characteristic(self, uuid):
        return type("Ch", (), {"value": None})()

    def update_value(self, service, uuid):
        self.updates.append((service, uuid))


class FakeLoop:
    def call_soon_threadsafe(self, fn, *args):
        fn(*args)


class Char:
    def __init__(self, uuid):
        self.uuid, self.value = uuid, None


def test_badge_glue_notifies_and_buzzes():
    motor = FakeMotor()
    b = vb.Badge(motor, has_mic=True, has_camera=True, media_url="http://10.0.0.5:8001")
    b.server, b.loop = FakeServer(), FakeLoop()
    b.fire([vb.SINGLE, vb.DOUBLE])
    assert motor.played == [[200], [200]] and b.seq == 2
    assert b.values[vb.BUTTON_EVENT][:4] == bytes([1, vb.DOUBLE, 1, 0])
    assert b.server.updates == [(vb.SERVICE, vb.BUTTON_EVENT)] * 2
    b.on_write(Char(vb.HAPTIC_CMD), bytearray(b"\x03"))
    assert motor.played[-1] == [150, 150, 150]
    assert bytes(b.on_read(Char(vb.MEDIA_URL))) == b"http://10.0.0.5:8001"
    assert bytes(b.on_read(Char(vb.STATUS)))[3] == 3


def test_breathing_and_stop_commands():
    p = vb.parse_haptic(bytes.fromhex("FE283C06"))          # 4 s in, 6 s out, 6 cycles
    assert sum(p) == 6 * 10000 and p[0] == 200             # pulses while breathing in
    assert sum(vb.parse_haptic(bytes.fromhex("FE01FF63"))) == 12 * (2000 + 10000)   # clamped to the /breathe limits
    assert vb.parse_haptic(b"\x00") == [0]


def test_media_token_is_readable_and_breathing_plays():
    motor = FakeMotor()
    b = vb.Badge(motor, has_mic=True, has_camera=True, media_url="http://10.0.0.5:8001", media_token="secret",
                 media_key=bytes(range(32)))
    assert bytes(b.on_read(Char(vb.MEDIA_TOKEN))) == b"secret"
    assert bytes(b.on_read(Char(vb.MEDIA_KEY))) == bytes(range(32))
    b.on_write(Char(vb.HAPTIC_CMD), bytearray(bytes.fromhex("FE283C01")))
    assert sum(motor.played[-1]) == 10000


def test_media_url_follows_the_current_address(monkeypatch):
    b = vb.Badge(FakeMotor(), has_mic=True, has_camera=True, media_port=8001)
    monkeypatch.setattr(vb, "local_ip", lambda: "192.168.1.20")
    assert bytes(b.on_read(Char(vb.MEDIA_URL))) == b"http://192.168.1.20:8001"
    monkeypatch.setattr(vb, "local_ip", lambda: "192.168.1.31")   # the router handed out a new address
    assert bytes(b.on_read(Char(vb.MEDIA_URL))) == b"http://192.168.1.31:8001"


def test_press_before_bluetooth_is_up_is_ignored():
    motor = FakeMotor()
    b = vb.Badge(motor, has_mic=False, has_camera=False)
    b.fire([vb.SINGLE])                  # no loop or server yet: nothing to notify, and no crash
    assert motor.played == [] and b.seq == 0
