#!/usr/bin/env bash
# One-time setup for the Vera badge on a Raspberry Pi Zero 2 W (Raspberry Pi OS Lite, 64-bit, Bookworm).
# Run on the Pi, from the repo:   bash badge/setup_pi.sh
# Then reboot. The badge starts by itself at every boot. See docs/HARDWARE.md for wiring and testing.
set -euo pipefail

BADGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "== Packages"
sudo apt-get update
# Pi OS Lite has no pip; the camera library without recommends skips the desktop preview (Qt, OpenGL) it pulls in.
sudo apt-get install -y python3-pip python3-flask python3-numpy python3-pil python3-gpiozero \
  python3-lgpio python3-nacl python3-smbus2 fonts-dejavu-core portaudio19-dev bluez bluez-tools
sudo apt-get install -y --no-install-recommends python3-picamera2
sudo pip install sounddevice bless --break-system-packages

echo "== Badge token (lets only the paired phone fetch a photo or sound)"
if [ ! -f /etc/vera-badge.env ]; then
  TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
  printf 'BADGE_TOKEN=%s\nMIC_NAME=USB\n' "$TOKEN" | sudo tee /etc/vera-badge.env >/dev/null
  sudo chmod 600 /etc/vera-badge.env
  echo "   made a new token in /etc/vera-badge.env (the phone reads it over Bluetooth after pairing)"
else
  echo "   keeping the existing /etc/vera-badge.env"
fi
if ! sudo grep -q '^BADGE_MEDIA_KEY=' /etc/vera-badge.env; then
  # Encrypts the photo and sound on the Wi-Fi. The phone reads it over bonded Bluetooth, like the token.
  printf 'BADGE_MEDIA_KEY=%s\n' "$(python3 -c 'import secrets; print(secrets.token_hex(32))')" | sudo tee -a /etc/vera-badge.env >/dev/null
fi

echo "== Screen (the 0.96\" OLED is on GPIO 27 and 17, which aren't the Pi's own I2C pins)"
OVERLAY="dtoverlay=i2c-gpio,bus=3,i2c_gpio_sda=27,i2c_gpio_scl=17"
if ! grep -qxF "$OVERLAY" /boot/firmware/config.txt; then
  printf '\n[all]\n%s\n' "$OVERLAY" | sudo tee -a /boot/firmware/config.txt >/dev/null
fi
echo i2c-dev | sudo tee /etc/modules-load.d/vera-screen.conf >/dev/null

echo "== Start at boot"
sed "s|BADGE_DIR|$BADGE_DIR|g" "$BADGE_DIR/vera-badge.service" | sudo tee /etc/systemd/system/vera-badge.service >/dev/null
sudo cp "$BADGE_DIR/vera-bt-agent.service" /etc/systemd/system/vera-bt-agent.service
sudo systemctl daemon-reload
sudo systemctl enable vera-bt-agent.service vera-badge.service

echo "== Checks"
python3 -m sounddevice | grep -i usb || echo "   WARNING: no USB microphone found (plug it into the USB port, not PWR, through the OTG adapter)"
rpicam-hello --list-cameras 2>/dev/null | grep -qi imx708 && echo "   camera: Camera Module 3 found" \
  || echo "   WARNING: camera not found (check the ribbon: contacts face the board on the Zero)"

echo "Done. Reboot with: sudo reboot   Then watch it with: journalctl -u vera-badge -f"
