# Raspberry Pi SD image — build notes

This directory scaffolds a [pi-gen](https://github.com/RPi-Distro/pi-gen)
build that produces a bootable Raspberry Pi OS image with GLIDER pre-
installed and set to auto-launch in Runner (kiosk) mode.

## What ends up on the SD card

- **Raspberry Pi OS Bookworm (64-bit)** with the desktop stage (`stage4`) —
  needed for the GUI; the lite stage would require us to pull Qt + dozens of
  dependencies ourselves.
- A dedicated `glider` user in the `gpio`, `video`, `dialout`, `i2c`, `spi`,
  `plugdev` groups.
- GLIDER cloned into `/opt/glider/repo`, installed into
  `/opt/glider/venv` (created with `--system-site-packages` so the
  apt-installed `python3-opencv` is picked up). Qt (PySide6) comes from pip
  with GLIDER's `rpi` extra.
- A `glider.service` systemd unit that launches `glider --runner` once
  lightdm (the display manager) has started, and restarts it whatever way it
  ends (`Restart=always`, no start limit).
- USB sticks mounted read-only at `/media/glider-usb/<partition>` (udev rule
  `90-glider-usb.rules` + `glider-usb-mount`, which hands the mount to systemd).
- lightdm configured to autologin `glider`.
- The in-app updater (`/opt/glider/scripts/glider-update.sh`) plus a narrow
  sudoers rule.
- A user data directory at `/home/glider/data/`.

The default `pi` user is kept intact for SSH recovery — if the kiosk breaks,
you can still log in as `pi` and debug.

## Directory layout

```
packaging/pi/
├── pi-gen-config            # Sourced by pi-gen's build.sh
├── os-list.json             # Pi Imager manifest (rewritten at release time)
├── README.md                # You are here
└── stage-glider/
    ├── 00-packages          # apt packages installed before 00-run.sh
    ├── 00-run.sh            # Chroot-time provisioning script
    ├── EXPORT_IMAGE         # Marker — pi-gen exports a .img from this stage
    └── files/
        ├── glider.service   # systemd unit
        ├── 90-glider-usb.rules  # udev: mount USB sticks read-only
        ├── glider-usb-mount     # the helper that rule runs (systemd-mount)
        ├── glider-update.sh # In-app updater helper (runs as root via sudo)
        └── sudoers-glider   # Grants glider NOPASSWD on the updater only
```

## Building locally (optional — CI is the canonical builder)

```bash
# Clone pi-gen (once), pinned to the bookworm arm64 ref that build.sh and
# release-pi.yml use. The default and `arm64` branches build trixie, which
# does not match RELEASE="bookworm" in pi-gen-config.
git clone --depth 1 --branch 2026-12-01-raspios-bookworm-arm64 \
    https://github.com/RPi-Distro/pi-gen
cd pi-gen

# Copy this directory's config and stage into pi-gen.
cp /path/to/glider/packaging/pi/pi-gen-config ./config
cp -r /path/to/glider/packaging/pi/stage-glider ./

# Point the stage at the release tag you want baked in. Omit for main;
# GLIDER_REF=dev bakes the dev preview, which then updates from dev.
export GLIDER_REF=v1.0.0

# Run. Takes ~45-60 min on a 16-core AMD; 2-3× longer on a laptop.
# Requires root (pi-gen uses a chroot).
sudo -E ./build.sh
```

The resulting `.img` and compressed `.img.xz` land in `pi-gen/deploy/`.

## Publishing to Raspberry Pi Imager

1. Build the image locally (`sudo ./packaging/pi/build.sh` on an ARM64
   Debian/Raspberry Pi OS box — builds are local by policy; tags do not
   trigger CI) and attach `GLIDER-<version>-pi64.img.xz` plus an updated
   `os-list.json` to the GitHub Release (`gh release upload vX.Y.Z …`).
   The `release-pi.yml` workflow remains as an optional, manually-dispatched
   CI path that uploads the same files as artifacts.
2. Publish `os-list.json` to a stable URL (e.g. GitHub Pages on this repo at
   `https://lainglab.github.io/glider/os-list.json`).
3. In Raspberry Pi Imager, users choose *Operating System → Use custom list*
   and paste the URL. GLIDER appears as a choice, Imager fetches the
   `.img.xz`, and flashes it.

The manifest template (`os-list.json`) has placeholder `__VERSION__` strings
and zeroed hashes; the CI workflow replaces these with the real values after
the image is built.

## GLIDER OS: power on into the experiment (LL-67, LL-68)

- **Power-on.** Runner mode loads the *last experiment*: a copy kept in
  `~/.glider/kiosk/current/` (whatever was last loaded from a stick, opened or
  saved on the Pi). It loads and **waits for Start**. A power cut never
  restarts a run.
- **Cut-off runs.** While a run is live, `~/.glider/kiosk/active_run.json`
  names its folder (written and fsynced before the run starts, removed when
  it ends). If GLIDER starts and finds it, the run was cut off: a banner under
  the header says so and shows the run's folder, and a `RUN_CUT_OFF.txt` is
  left in that folder. The banner stays (across reboots) until someone taps OK.
- **Durability.** The device-state CSV is fsynced at the header, every 100
  rows (off the write path) and at the footer; the tracking and event logs
  already were. Kiosk state files are written atomically and fsynced.
- **USB sticks.** A stick with one `.glider` file (top level or one folder
  down) loads it straight away; several give a big-button picker. The file is
  copied onto the Pi and becomes the last experiment, so the stick can come
  out. A file that won't open says why on screen and the current experiment
  stays loaded. A stick inserted during a run never interrupts it; the Pi
  offers the stick once the run ends. If the file's recording folder is not
  usable on the Pi (a Windows path, or the read-only stick), runs go to the
  Pi's data folder instead.
- **Leaving the kiosk.** With `Restart=always`, *Exit* in the gear menu
  relaunches GLIDER after 3 s. To really stop it: SSH in as `pi` and
  `sudo systemctl stop glider`.
- **Not done: copying a run's data back onto the stick.** It needs a
  read-write mount, which gives up the "pull it out at any time" guarantee.

### Not done yet, needs someone with a Pi

**Read-only root / overlay filesystem.** Raspberry Pi OS has this built in
(`raspi-config nonint enable_overlayfs`, overlayroot in the initramfs), but it
cannot simply be switched on in this image: with the overlay on, *every* write
to the SD card is thrown away at reboot, including `/home/glider/data` (the
recordings) and `~/.glider/kiosk` (the last experiment and the cut-off marker).
Plan:

1. Add a third partition (ext4, label `GLIDERDATA`) in the image, after root.
   pi-gen has no hook for this; it means patching `export-image/prerun.sh` (or
   growing it on first boot with a one-shot unit before `glider.service`).
2. Mount it at `/home/glider/data` and bind `/home/glider/.glider` onto it
   (`fstab`, `x-systemd.before=glider.service`), with `data=journal` or at
   least the default `data=ordered` and `commit=5`.
3. Only then enable the overlay for `/` (and keep `/boot/firmware` read-only),
   in a one-shot first-boot unit rather than the chroot, since
   `enable_overlayfs` rebuilds the initramfs for the running kernel.
4. The in-app updater (`glider-update.sh`) writes to `/opt/glider`, so it must
   lift the overlay (`raspi-config nonint disable_overlayfs` + reboot) or the
   update is lost on the next boot. Decide that before step 3.
5. Pull the power during a run, 20 times, and check the SD still boots and the
   data partition `fsck`s clean.

**Lite base + cage.** Today's base is the full desktop (`stage4`) with lightdm
autologin. A Lite base (`stage2`) plus `cage` (a kiosk Wayland compositor)
would boot faster and drop the desktop entirely, but needs: PySide6's Wayland
platform plugin (or `QT_QPA_PLATFORM=xcb` under Xwayland), the camera and GPU
stack that stage3/4 currently bring in, a `cage` systemd unit replacing
lightdm, and the touch screen's input/rotation set up without the desktop's
tools. Measure boot-to-ready time on real hardware before and after; nothing
here can be measured without a Pi.

## YOLO / ultralytics

Not included in the base image. The CV-tracking nodes detect missing
`ultralytics` at first use and prompt the user to install it into the venv
on demand — same AGPL-avoidance strategy as the Windows build.

## Gotchas

- **Camera stack.** Bookworm uses `libcamera` by default; the app's V4L2
  calls should work with `libcamera-apps` providing the compatibility
  shims. Test with the specific USB or CSI camera used in the lab before
  calling the image "done".
- **Autologin + X.** lightdm's autologin-user-timeout=0 logs in the glider
  user immediately; the systemd unit then takes over the display. If a
  user dismisses the unit (e.g. by Ctrl-C from a TTY), lightdm will *not*
  automatically re-exec — they'd need to reboot.
- **SD card wear.** Tracking logs fsync is already bounded in code. For
  multi-hour experiments recommend attaching a USB SSD for `/home/glider/data/`.
- **In-app updater scope.** The updater only refreshes GLIDER itself; it
  does not run `apt upgrade`. OS-level updates require reflashing the SD.
