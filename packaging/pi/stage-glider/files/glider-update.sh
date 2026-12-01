#!/bin/bash
# In-app updater for the Raspberry Pi build.
#
# Called via sudo (see /etc/sudoers.d/glider) from the GLIDER app when the
# user chooses "Update GLIDER" from Settings, or by hand. Moves the checkout
# to the newest code for its channel, reinstalls into the existing venv, and
# restarts the systemd service:
#
# * An image baked from a branch (GLIDER_REF=main or dev) is on that branch,
#   and fast-forwards it -- the same branch the in-app update check follows.
# * An image baked from a release tag is detached at it, and moves to the
#   newest stable vX.Y.Z tag, never to an older one.
#
# OS-level updates (kernel, apt packages) still require a full SD reflash —
# that's the trade-off for a baked kiosk image. If we ever need online
# OS updates we'd invoke `apt-get upgrade` here, but that's a much bigger
# blast radius and we'd want a recovery story first.
set -euo pipefail

REPO_DIR="/opt/glider/repo"
VENV_DIR="/opt/glider/venv"
LOG_FILE="/var/log/glider-update.log"

# Route both stdout and stderr to the log for later troubleshooting, while
# still letting the caller see them.
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== glider-update.sh at $(date -Iseconds) ==="

cd "$REPO_DIR"

as_glider() { sudo -u glider "$@"; }

OLD_HEAD="$(as_glider git rev-parse HEAD)"
BRANCH="$(as_glider git symbolic-ref --short -q HEAD || true)"

if [ -n "$BRANCH" ]; then
    # A main- or dev-built image. Moving it to the last release tag, as this
    # script used to, would be a downgrade.
    echo "Updating branch $BRANCH"
    as_glider git pull --ff-only origin "$BRANCH"
else
    # Fetch tags first — "latest" is a tag, not a branch.
    as_glider git fetch --tags --prune origin

    # The newest *stable* release: vX.Y.Z only. A hyphen check alone let PEP
    # 440 pre-release spellings (v1.1.0rc1, v1.1.0b1, v1.1.0.dev1) through.
    LATEST_TAG="$(as_glider git tag --list 'v[0-9]*' --sort=-v:refname \
        | grep -E '^v[0-9]+(\.[0-9]+)*$' | head -n 1 || true)"
    if [ -z "$LATEST_TAG" ]; then
        # No fallback to `main`: a tag-cloned image has no main ref, and
        # switching a release image to a branch is not an update.
        echo "No release tag found; nothing to update."
        exit 0
    fi

    # Downgrade guard: stay put when HEAD is already at (or past) that tag.
    CURRENT_TAG="$(as_glider git describe --tags --exact-match --match 'v[0-9]*' HEAD \
        2>/dev/null || true)"
    if [ -n "$CURRENT_TAG" ]; then
        NEWEST="$(printf '%s\n%s\n' "$CURRENT_TAG" "$LATEST_TAG" | sort -V | tail -n 1)"
        if [ "$NEWEST" = "$CURRENT_TAG" ]; then
            echo "Already on $CURRENT_TAG; the newest release is $LATEST_TAG. Nothing to do."
            exit 0
        fi
    elif as_glider git merge-base --is-ancestor "$LATEST_TAG" HEAD 2>/dev/null; then
        echo "HEAD already contains $LATEST_TAG. Nothing to do."
        exit 0
    fi

    echo "Checking out $LATEST_TAG"
    as_glider git checkout -q "$LATEST_TAG"
fi

# Reinstall. -e keeps it editable so future `git checkout` swaps are picked
# up without another pip install — but we run pip install anyway to refresh
# any new Python deps added in the release.
# Qt now comes from pip (PySide6, through the [rpi] extra) rather than apt's
# python3-pyqt6, and its X11 plugin needs libxcb-cursor0. Images built before
# that switch don't have it.
apt-get install -y -q libxcb-cursor0 || echo "warning: could not install libxcb-cursor0"
reinstall() { as_glider "$VENV_DIR/bin/pip" install --upgrade -e "$REPO_DIR[rpi]"; }
if ! reinstall; then
    # New code on old dependencies may not even start. Put the code back where
    # it was, so it matches what is installed, and leave the kiosk running.
    echo "error: installing dependencies failed; returning the code to $OLD_HEAD"
    if [ -n "$BRANCH" ]; then
        as_glider git reset -q --keep "$OLD_HEAD"
    else
        as_glider git checkout -q "$OLD_HEAD"
    fi
    reinstall || echo "warning: could not reinstall the previous version's dependencies"
    echo "=== update FAILED; GLIDER left on the previous version ==="
    exit 1
fi

# Restart the kiosk. The user's display session will show GLIDER re-launching.
systemctl restart glider.service

echo "=== update complete ==="
