"""The badge's screen: what it shows for each press, and that a broken one never gets in the way."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "badge"))
import badge_screen as bs  # noqa: E402
import vera_ble as vb  # noqa: E402


class FakeOled:
    def __init__(self):
        self.starts, self.shown, self.fail = 0, [], False

    def start(self):
        if self.fail:
            raise OSError("no reply")
        self.starts += 1

    def show(self, im):
        if self.fail:
            raise OSError("no reply")
        self.shown.append(im.tobytes())


def make():
    now = [0.0]
    oled = FakeOled()
    return bs.BadgeScreen(oled, clock=lambda: now[0]), oled, now


def test_a_press_goes_from_checking_to_see_your_phone_and_back_to_the_face():
    assert bs.scene("single", 0)[1] == "Check-in" and bs.scene("long", 0)[0] == "listen"
    assert bs.scene("long", 0)[1].startswith("Checking")
    assert bs.scene("single", bs.CHECKING_S) == bs.scene("long", bs.CHECKING_S) == ("smile", "See your phone")
    assert bs.scene("single", bs.SHOW_S["single"]) is None
    s, oled, now = make()
    s.step(); face = oled.shown[-1]
    s.show("single"); s.step()
    assert oled.shown[-1] != face
    now[0] = bs.SHOW_S["single"] + 0.1; s.step()
    assert s.kind == "idle" and oled.shown[-1] == face


def test_every_press_has_its_own_picture_and_fits():
    seen = set()
    for kind in bs.SHOW_S:
        picture, caption = bs.scene(kind, 0)
        im = bs.draw(picture, caption)
        assert im.size == (bs.W, bs.H) and im.getbbox()
        seen.add(picture)
    assert len(seen) == len(bs.SHOW_S)


def test_page_bytes_put_the_top_dot_first():
    from PIL import Image
    im = Image.new("1", (bs.W, bs.H)); im.putpixel((0, 0), 1); im.putpixel((5, 15), 1)
    p = bs.pages(im)
    assert len(p) == 8 and all(len(r) == 128 for r in p)
    assert p[0][0] == 1 and p[1][5] == 128 and sum(map(sum, p)) == 129


def test_only_redraws_when_the_picture_changes():
    s, oled, now = make()
    s.step(); now[0] = 0.5; s.step()
    assert len(oled.shown) == 1


def test_a_missing_screen_is_quiet_and_comes_back(capsys):
    s, oled, now = make()
    oled.fail = True
    assert s.step() == 10 and s.step() == 10
    assert capsys.readouterr().out.count("not available") == 1
    oled.fail = False
    s.step()
    assert oled.starts == 1 and oled.shown


class Recorder:
    def __init__(self):
        self.kinds = []

    def show(self, kind):
        self.kinds.append(kind)

    def play(self, ms):
        pass


@pytest.mark.parametrize("subscribed,expected", [
    ([vb.BUTTON_EVENT], ["single", "double", "triple", "long"]), ([], ["no_phone"] * 4)])
def test_the_screen_follows_the_button_and_says_when_no_phone_is_listening(subscribed, expected):
    screen = Recorder()
    b = vb.Badge(Recorder(), has_mic=True, has_camera=True, screen=screen)
    b.server = type("S", (), {"app": type("A", (), {"subscribed_characteristics": subscribed})(),
                              "get_characteristic": lambda self, u: None})()
    b.loop = type("L", (), {"call_soon_threadsafe": lambda self, fn, *a: fn(*a)})()
    b.fire([vb.SINGLE, vb.DOUBLE, vb.TRIPLE, vb.LONG])
    assert screen.kinds == expected
