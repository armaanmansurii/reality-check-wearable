# Building the Vera badge

A Raspberry Pi Zero 2 W worn as a badge: one button, a vibration motor, a camera and a microphone, on a
battery. It runs no AI. It tells the phone which gesture was pressed (Bluetooth), buzzes the answers and the
breathing guide, and hands the phone one camera frame and the last 15 s of sound over Wi-Fi when asked.

Software: `badge/vera_ble.py` (Bluetooth, follows Vera's `docs/BADGE_BLE_SPEC.md`) runs `badge/badge_server.py`
(camera, sound, motor) in the same process. `badge/setup_pi.sh` installs everything and starts it at boot.

## Parts

| Part | Notes | Price |
|---|---|---|
| Raspberry Pi **Zero 2 W** | Make sure it's the **2 W**. The original Zero W is single-core 32-bit and too slow for camera + sound + Bluetooth together | $43 |
| Camera Module 3 Wide (IMX708) | | $36 |
| USB mini microphone | | $10 |
| Micro-USB OTG adapter | For the mic | $6 |
| Vibration motor modules (3) | Only one is needed | $8 |
| 32 GB microSD | | $23 |
| Geekworm X306 UPS board | Made for the Zero 2 W | $27 |
| 18650 battery | | $12 |
| **Total** | | **$165** |

**Not on the list yet:**
- A **tactile push button**.
- A **2×20 GPIO header** to solder on (the Zero 2 W usually comes without one), or solder wires straight to the pads.
- A few **female-to-female jumper wires**.
- A **Pi Zero camera cable** (22-pin to 15-pin, about $5). The Camera Module 3 usually ships with the full-size cable for the Pi 4/5, which does not fit the Zero. Check the box first.

## Wiring

Pin numbers are the physical pins on the 2×20 header (pin 1 is the square pad, next to the SD card end).

| Part | Wire | Pi pin |
|---|---|---|
| Button | one leg, through its resistor (orange) | pin 22 (GPIO 25) |
| Button | other leg (yellow) | pin 20 (GND) |
| Motor module | VCC (white) | pin 4 (5 V) |
| Motor module | GND (black) | pin 6 (GND) |
| Motor module | IN / SIG (grey) | pin 16 (GPIO 23) |
| Screen (0.96" OLED) | VCC | pin 1 (3.3 V). Wired to pin 2 (5 V) at first; some of these screens pass that on to the data pins, which only take 3.3 V |
| Screen (0.96" OLED) | GND, SCL, SDA | pins 9 (GND), 11 (GPIO 17), 13 (GPIO 27). Driven by `badge/badge_screen.py` |
| Camera | ribbon | camera connector (contacts face the board) |
| Microphone | USB | OTG adapter into the port marked **USB**, not PWR |
| Power | micro-USB | a USB power bank into the port marked **PWR**. This build does not use the X306 |

The motor module is rated 5 V, so power it from pin 4. Its own driver accepts the Pi's 3.3 V signal on IN.
On 3.3 V power it may only buzz weakly.

Change the pins with `BUTTON_PIN` and `HAPTIC_PIN` in `/etc/vera-badge.env` if you wire them elsewhere.

## Set up the SD card

1. With **Raspberry Pi Imager**, write **Raspberry Pi OS Lite (64-bit)**. In its settings, set your Wi-Fi,
   a username and SSH on.
2. Boot the Pi, `ssh` in, then run the commands below. The repo is private, so `git clone` asks for a GitHub
   login; a personal access token works as the password.
   ```bash
   git clone https://github.com/armaanmansurii/reality-check-wearable
   cd reality-check-wearable
   bash badge/setup_pi.sh
   sudo reboot
   ```
3. Watch it start: `journalctl -u vera-badge -f`. You should feel two tiny ticks when it's ready.

The setup makes a random badge token and media key in `/etc/vera-badge.env`. The phone reads both over
Bluetooth after pairing (only a paired phone can), so nobody has to copy them. The key encrypts the photo
and sound on the Wi-Fi.

## Test it before the app

With **nRF Connect** on your iPhone:

1. Scan, connect to **Vera Badge**, and accept the pairing.
2. Service `7e5a0001-…`: enable notifications on `…0002` and press the button. A single tap shows `01 01 …`.
3. Write `03` to `…0003`: two pulses. Write `FE 28 3C 06`: a minute of breathing pulses. Write `00`: it stops.
4. Read `…0007` (the badge's Wi-Fi address), `…0008` (the token) and `…0009` (the 32-byte media key).

Then in the Vera app: Settings → Badge → Scan → Connect.

## Battery

The 18650 holds about 9.6 Wh. Expect roughly 5–8 hours, but measure it: it depends on how often the camera
runs. The badge reports a fixed battery level (`BATTERY_PERCENT`) because nothing reads the X306's charge
yet. If the X306 turns out to report it over I2C, `vera_ble.py` can read it there.

## Not tested on hardware yet

None of this has run on a real Pi:
- the Bluetooth glue (bless on BlueZ)
- pairing through `bt-agent`
- the boot services
- the Camera Module 3 on the Zero

The gesture timing, byte formats and haptic patterns have tests. Expect a few fixes at the first real boot.
