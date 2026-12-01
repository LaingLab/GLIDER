#!/bin/sh
# Install GLIDER from source, or update an install this made, on macOS, Linux
# or a Raspberry Pi. (Windows: install.ps1.)
#
#   curl -LsSf https://raw.githubusercontent.com/LaingLab/glider/main/install.sh | sh
#   curl -LsSf https://raw.githubusercontent.com/LaingLab/glider/main/install.sh | sh -s -- --extra vision
#   curl -LsSf https://raw.githubusercontent.com/LaingLab/glider/main/install.sh | sh -s -- --channel dev
#
# It goes in ~/glider unless GLIDER_DIR says otherwise. Run it again to update;
# pass every --extra you want each time, since extras not named are removed.
# --channel dev installs the dev preview (default: main). Run again without
# --channel to update whichever branch the install is on; GLIDER's own updater
# follows that branch too.
# GLIDER starts once it is installed; set GLIDER_NO_LAUNCH=1 to skip that.
set -eu

REPO=https://github.com/LaingLab/glider.git
DIR=${GLIDER_DIR:-$HOME/glider}

EXTRAS=""
CHANNEL=""
while [ $# -gt 0 ]; do
    case $1 in
        --extra) EXTRAS="$EXTRAS ${2:?--extra needs a name}"; shift 2 ;;
        --extra=*) EXTRAS="$EXTRAS ${1#--extra=}"; shift ;;
        --channel) CHANNEL="${2:?--channel needs main or dev}"; shift 2 ;;
        --channel=*) CHANNEL="${1#--channel=}"; shift ;;
        *) echo "Unknown option: $1 (the options are --extra NAME and --channel main|dev)" >&2; exit 2 ;;
    esac
done
case $CHANNEL in
    ""|main|dev) ;;
    *) echo "Unknown channel: $CHANNEL (use main or dev)" >&2; exit 2 ;;
esac

say() { printf '\n==> %s\n' "$*"; }
has() { command -v "$1" >/dev/null 2>&1; }

SUDO=""
if [ "$(id -u)" -ne 0 ]; then SUDO=sudo; fi

PI=false
if grep -aqs "Raspberry Pi" /proc/device-tree/model; then PI=true; fi

if ! has uv; then
    say "Installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # Where uv's installer puts it; this shell has not re-read its profile.
    PATH="${XDG_BIN_HOME:-$HOME/.local/bin}:$PATH"
fi

if $PI; then
    # PySide6 comes from pip on the Pi as everywhere else; its Qt needs
    # libxcb-cursor0 for the X11 platform plugin.
    say "Installing git, FFmpeg and Qt's system libraries from apt"
    $SUDO apt-get update -q
    $SUDO apt-get install -y -q git ffmpeg libxcb-cursor0
elif [ "$(uname -s)" = Darwin ]; then
    # /usr/bin/git exists on every Mac, but it is only a stub until Apple's
    # command line tools are installed, and that installer is a dialog.
    if ! xcode-select -p >/dev/null 2>&1; then
        xcode-select --install 2>/dev/null || true
        echo "Finish installing Apple's command line tools (they include git), then run this again." >&2
        exit 1
    fi
elif ! has git; then
    if ! has apt-get; then
        echo "Install git with your package manager, then run this again." >&2
        exit 1
    fi
    say "Installing git"
    $SUDO apt-get update -q
    $SUDO apt-get install -y -q git
fi

if [ -d "$DIR/.git" ] && [ -n "$CHANNEL" ]; then
    say "Updating $DIR on $CHANNEL"
    # A single-branch clone (the Pi image's) fetches only its own branch, and
    # will not track one outside its fetch refspec, so add the channel to it.
    case "$(git -C "$DIR" config --get-all remote.origin.fetch)" in
        *"refs/heads/*:"*|*"refs/heads/$CHANNEL:"*) ;;
        *) git -C "$DIR" remote set-branches --add origin "$CHANNEL" ;;
    esac
    git -C "$DIR" fetch origin
    if git -C "$DIR" show-ref --verify -q "refs/heads/$CHANNEL"; then
        git -C "$DIR" checkout -q "$CHANNEL"
        git -C "$DIR" branch -q --set-upstream-to="origin/$CHANNEL"
    else
        git -C "$DIR" checkout -q -b "$CHANNEL" --track "origin/$CHANNEL"
    fi
    git -C "$DIR" pull --ff-only origin "$CHANNEL"
elif [ -d "$DIR/.git" ]; then
    # No --channel: stay on whichever branch the install is on.
    say "Updating $DIR"
    git -C "$DIR" pull --ff-only
elif [ -e "$DIR" ]; then
    echo "$DIR already exists and is not a GLIDER checkout. Set GLIDER_DIR to install somewhere else." >&2
    exit 1
else
    say "Downloading GLIDER into $DIR"
    git clone --branch "${CHANNEL:-main}" "$REPO" "$DIR"
fi
cd "$DIR"

say "Installing GLIDER's Python packages"
if $PI; then
    # The venv must be the system Python's, or apt's OpenCV, NumPy and lgpio
    # are invisible to it.
    # uv sync and uv run would replace it with one on the Python that
    # .python-version pins, so the Pi installs with uv pip and starts the
    # venv's own glider -- as the Pi image does.
    extras=rpi,i2c
    for extra in $EXTRAS; do extras="$extras,$extra"; done
    rm -rf .venv
    uv venv --system-site-packages --python /usr/bin/python3
    uv pip install -e ".[$extras]"
    GLIDER=.venv/bin/glider
else
    set -- --extra pc
    for extra in $EXTRAS; do set -- "$@" --extra "$extra"; done
    uv sync "$@"
    GLIDER="uv run glider"
fi

# A launcher where Spotlight (or the desktop's app menu) looks, so GLIDER can be
# opened by searching for it. Not on the Pi, whose image ships its own.
if ! $PI; then
    say "Adding GLIDER to your applications"
    $GLIDER shortcut || echo "Could not add the launcher; GLIDER still runs from the command below."
fi

say "Checking the install"
# doctor: 0 all good, 1 an optional extra is broken (GLIDER still runs),
# 2 GLIDER itself cannot start.
CAN_START=true
DOCTOR=0
$GLIDER doctor || DOCTOR=$?
if [ "$DOCTOR" -eq 0 ]; then
    say "Done. Start GLIDER with:"
elif [ "$DOCTOR" -eq 1 ]; then
    say "Installed. doctor found problems (above) in optional features; GLIDER runs without them. Start it with:"
else
    CAN_START=false
    say "Installed, but GLIDER cannot start until the problems above are fixed. Then start it with:"
fi
echo "    cd $DIR && $GLIDER"
$PI || echo "or search for GLIDER in Spotlight / your app menu."

# Open it, so the install ends in the app rather than in a terminal (#219). Also
# when doctor only found a broken extra or no FFmpeg (LL-58), which leave GLIDER
# usable. Not when the core is broken, since it would only fail again, and not
# without a display to open on (an install over ssh).
if $CAN_START && [ "${GLIDER_NO_LAUNCH:-}" != 1 ]; then
    if [ "$(uname -s)" = Darwin ] && [ -d "$HOME/Applications/GLIDER.app" ]; then
        say "Starting GLIDER"
        open "$HOME/Applications/GLIDER.app"
    elif [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
        say "Starting GLIDER"
        # nohup, so closing this terminal does not close GLIDER with it.
        nohup $GLIDER >/dev/null 2>&1 &
    fi
fi
