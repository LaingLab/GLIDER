#!/bin/bash
# pi-gen stage script — runs inside the image chroot as root.
#
# Responsibilities:
#   1. Create the dedicated `glider` user and add it to hardware groups.
#   2. Clone GLIDER into /opt/glider/repo at the requested release tag.
#   3. Install GLIDER and its [rpi] extra (which brings PySide6) into a venv
#      with system-site-packages (so the apt-installed OpenCV is visible).
#   4. Register the systemd unit that launches Runner mode on boot.
#   5. Configure lightdm autologin for the glider user.
#   6. Install the in-app updater helper and its sudoers rule.
#   7. Mount USB sticks read-only for the kiosk (LL-68).
#   8. Create the kiosk's persistent state folder (LL-67).
#
# All paths are inside the chroot rootfs — no references to the build host.
set -euo pipefail

# Version/ref to clone. CI overrides this via pi-gen's environment.
# Default to ``main`` so a manual local build still works.
GLIDER_REF="${GLIDER_REF:-main}"
GLIDER_REPO_URL="${GLIDER_REPO_URL:-https://github.com/LaingLab/glider.git}"

# --- User and groups ---------------------------------------------------------

if ! id -u glider >/dev/null 2>&1; then
    useradd --create-home \
            --shell /bin/bash \
            --groups gpio,video,dialout,i2c,spi,plugdev \
            glider
fi

# --- Clone + install ---------------------------------------------------------

install -d -o glider -g glider /opt/glider

sudo -u glider git clone --depth 1 --branch "$GLIDER_REF" \
    "$GLIDER_REPO_URL" /opt/glider/repo

# --system-site-packages so the apt-installed python3-opencv is visible;
# building it from source on the Pi is a non-starter. PySide6 comes from pip
# through the [rpi] extra (6.8.0.2 is the newest with a Bookworm wheel).
sudo -u glider python3 -m venv --system-site-packages /opt/glider/venv
sudo -u glider /opt/glider/venv/bin/pip install --upgrade pip wheel
sudo -u glider /opt/glider/venv/bin/pip install -e "/opt/glider/repo[rpi]"

# --- Systemd unit ------------------------------------------------------------

install -m 0644 files/glider.service /etc/systemd/system/glider.service
systemctl enable glider.service

# --- Autologin ---------------------------------------------------------------
#
# lightdm runs before our systemd unit (After=display-manager.service), so
# we set it to autologin the glider user. The kiosk UI owns the display from
# the moment the user is logged in.
mkdir -p /etc/lightdm
cat > /etc/lightdm/lightdm.conf.d/10-glider-autologin.conf <<'EOF'
[Seat:*]
autologin-user=glider
autologin-user-timeout=0
EOF

# --- Updater helper + sudoers -----------------------------------------------

install -d /opt/glider/scripts
install -m 0755 files/glider-update.sh /opt/glider/scripts/glider-update.sh

# Narrow sudoers entry: the glider user can run *only* the updater script
# without a password. Nothing else.
install -m 0440 files/sudoers-glider /etc/sudoers.d/glider

# --- USB sticks (LL-68) -------------------------------------------------------
#
# Sticks are mounted read-only at /media/glider-usb/<partition> by a udev rule
# that hands the mount to systemd; GLIDER watches that folder and offers the
# .glider files it finds. Read-only, so a stick pulled out mid-anything is
# never damaged. (Copying a run's data back onto the stick would need a
# read-write mount; not done.)

install -m 0755 files/glider-usb-mount /usr/local/sbin/glider-usb-mount
install -m 0644 files/90-glider-usb.rules /etc/udev/rules.d/90-glider-usb.rules
install -d -m 0755 /media/glider-usb

# --- Desktop integration ----------------------------------------------------
#
# Install the .desktop entry and icon so the app shows in the Pi OS menu and
# in Alt-Tab. Sourced from packaging/linux/ in the repo we just cloned —
# keeps a single source of truth.

install -D -m 0644 /opt/glider/repo/packaging/linux/glider.desktop \
    /usr/share/applications/glider.desktop

install -D -m 0644 /opt/glider/repo/packaging/linux/glider.png \
    /usr/share/icons/hicolor/512x512/apps/glider.png

# Refresh the icon cache so the icon resolves immediately.
gtk-update-icon-cache -q /usr/share/icons/hicolor || true

# --- Data directory ---------------------------------------------------------

install -d -o glider -g glider /home/glider/data

# The kiosk's state (LL-67): the last experiment, which loads at power-on, and
# the live-run marker that lets a boot after a power cut say the run was cut
# off. GLIDER creates it on first use; made here so ownership is right.
install -d -o glider -g glider /home/glider/.glider /home/glider/.glider/kiosk

# --- Log tail for debugging --------------------------------------------------

echo "stage-glider: build complete. Glider ref: $GLIDER_REF"
