#!/usr/bin/env bash
#
# Local Raspberry Pi SD-image build: wires stage-glider into pi-gen and runs
# it. One-command equivalent of release-pi.yml for building on your own
# ARM64 Debian/Raspberry Pi OS machine (a Pi 4/5 with a fast SD or SSD works;
# expect roughly an hour and ~15 GB of scratch space).
#
# Run from anywhere on the build machine:
#     sudo GLIDER_REF=v1.0.0 ./packaging/pi/build.sh
# GLIDER_REF is the GLIDER tag/branch baked into the image (default: main).
# It also sets the image's update channel: a tag-built image updates to newer
# releases, a branch-built one (main, or dev for the preview) to that branch.
# PI_GEN_REF overrides the pinned pi-gen ref below.
#
# Output: pi-gen/deploy/GLIDER-*.img.xz (flash with Raspberry Pi Imager).
#
# NOTE: release-pi.yml carries an extra workaround for GitHub's Ubuntu ARM
# runners (Debian keyring injection, because Ubuntu 22.04's keyring predates
# bookworm). On a real Raspberry Pi OS box it isn't needed; if the build fails
# in stage0 with NO_PUBKEY, borrow that step from the workflow.

set -euo pipefail

if [ "$(uname -m)" != "aarch64" ]; then
    echo "error: pi-gen must run on an ARM64 (aarch64) host; this is $(uname -m)." >&2
    echo "Build on a Raspberry Pi / ARM64 Debian box." >&2
    exit 1
fi
if [ "$(id -u)" -ne 0 ]; then
    echo "error: pi-gen needs root for chroots and loop devices — run with sudo." >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK_DIR="${PI_GEN_DIR:-${REPO_ROOT}/../pi-gen}"
# pi-gen must match RELEASE="bookworm" in pi-gen-config. Upstream's `arm64`
# branch moved to trixie, whose stages pull packages (rpi-swap, rpi-loop-utils,
# rpi-usb-gadget, rpi-resize) that don't exist for bookworm, so pin a bookworm
# arm64 release tag. Keep this in sync with .github/workflows/release-pi.yml.
PI_GEN_REF="${PI_GEN_REF:-2026-12-01-raspios-bookworm-arm64}"
# stage-glider/00-run.sh reads GLIDER_REF; export it so a release build bakes
# the release tag rather than silently falling back to main.
export GLIDER_REF="${GLIDER_REF:-main}"
echo ">> Baking GLIDER ref: ${GLIDER_REF}"

echo ">> Installing pi-gen build dependencies"
apt-get update
# Mirrors the ./depends of the pinned pi-gen ref; its dependency_check also
# requires xxd, gpg and mke2fs.
apt-get install -y --no-install-recommends \
    coreutils quilt parted qemu-user-static debootstrap zerofree zip dosfstools \
    libarchive-tools libcap2-bin grep rsync xz-utils file git curl bc arch-test \
    binfmt-support ca-certificates kmod pigz xxd gpg e2fsprogs

if [ ! -d "${WORK_DIR}" ]; then
    echo ">> Cloning pi-gen (${PI_GEN_REF}) into ${WORK_DIR}"
    git clone --depth 1 --branch "${PI_GEN_REF}" https://github.com/RPi-Distro/pi-gen.git "${WORK_DIR}"
elif ! want="$(git -C "${WORK_DIR}" rev-parse -q --verify "${PI_GEN_REF}^{commit}")" \
        || [ "${want}" != "$(git -C "${WORK_DIR}" rev-parse HEAD)" ]; then
    # An older checkout (e.g. the trixie `arm64` branch) would silently build
    # the wrong base, so refuse rather than reuse it.
    echo "error: ${WORK_DIR} is not a checkout of pi-gen ${PI_GEN_REF}." >&2
    echo "Delete it (or set PI_GEN_DIR to a new path) and re-run." >&2
    exit 1
fi

echo ">> Wiring stage-glider into pi-gen"
cp "${REPO_ROOT}/packaging/pi/pi-gen-config" "${WORK_DIR}/config"
rm -rf "${WORK_DIR}/stage-glider"
cp -r "${REPO_ROOT}/packaging/pi/stage-glider" "${WORK_DIR}/"
chmod +x "${WORK_DIR}/stage-glider/00-run.sh" \
         "${WORK_DIR}/stage-glider/files/glider-update.sh"

echo ">> Running pi-gen (this takes a while — desktop stage + GLIDER install)"
cd "${WORK_DIR}"
./build.sh

echo ">> Done. Images in ${WORK_DIR}/deploy:"
ls -lh deploy/ | grep -E "img|zip" || ls -lh deploy/
