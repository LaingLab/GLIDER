# Install GLIDER from source on Windows, or update an install this made.
# (macOS, Linux and Raspberry Pi: install.sh.)
#
#   irm https://raw.githubusercontent.com/LaingLab/glider/main/install.ps1 | iex
#   & ([scriptblock]::Create((irm https://raw.githubusercontent.com/LaingLab/glider/main/install.ps1))) -Extra vision,behavior
#
# It goes in ~\glider unless $env:GLIDER_DIR says otherwise. Run it again to
# update; pass every -Extra you want each time, since extras not named are removed.
# GLIDER starts once it is installed; set $env:GLIDER_NO_LAUNCH=1 to skip that.
param([string[]]$Extra = @())

# Everything happens inside a function: `irm | iex` runs a script in the
# caller's own session, and the settings below must not leak into it.
function Install-Glider([string[]]$Extra) {
    $ErrorActionPreference = "Stop"
    $repo = "https://github.com/LaingLab/glider.git"
    $dir = if ($env:GLIDER_DIR) { $env:GLIDER_DIR } else { Join-Path $HOME "glider" }

    function Say($text) { Write-Host "`n==> $text" -ForegroundColor Cyan }
    function Has($name) { [bool](Get-Command $name -ErrorAction SilentlyContinue) }
    # Windows PowerShell does not stop on a failing program, only on a failing cmdlet.
    function Run {
        $exe, $rest = $args
        & $exe @rest
        if ($LASTEXITCODE -ne 0) { throw "'$exe $rest' failed (exit code $LASTEXITCODE)" }
    }
    # An installer edits PATH in the registry; this session still has the old one.
    function Update-Path {
        $env:Path = $env:Path + ";" + [Environment]::GetEnvironmentVariable("Path", "User") +
                    ";" + [Environment]::GetEnvironmentVariable("Path", "Machine")
    }

    if (-not (Has uv)) {
        Say "Installing uv"
        # In its own process: it is a script of its own, and an `exit` in it
        # must not close this window.
        Run powershell -ExecutionPolicy ByPass -NoProfile -Command "irm https://astral.sh/uv/install.ps1 | iex"
        Update-Path
    }

    if (-not (Has git)) {
        if (-not (Has winget)) {
            throw "Install Git from https://git-scm.com/download/win, then run this again."
        }
        Say "Installing git"
        Run winget install --id Git.Git --exact --source winget --accept-package-agreements --accept-source-agreements
        Update-Path
    }

    if (Test-Path (Join-Path $dir ".git")) {
        Say "Updating $dir"
        Run git -C $dir pull --ff-only
    } elseif (Test-Path $dir) {
        throw "$dir already exists and is not a GLIDER checkout. Set `$env:GLIDER_DIR to install somewhere else."
    } else {
        Say "Downloading GLIDER into $dir"
        Run git clone $repo $dir
    }

    Say "Installing GLIDER's Python packages"
    $sync = @("sync", "--directory", $dir, "--extra", "pc")
    foreach ($name in $Extra) { $sync += @("--extra", $name) }
    Run uv @sync

    # A Start Menu shortcut, so GLIDER can be opened by searching for it.
    Say "Adding GLIDER to the Start Menu"
    & uv run --directory $dir glider shortcut
    if ($LASTEXITCODE -ne 0) { Write-Host "Could not add the shortcut; GLIDER still runs from the command below." }

    Say "Checking the install"
    & uv run --directory $dir glider doctor
    # doctor: 0 all good, 1 an optional extra is broken (GLIDER still runs),
    # 2 GLIDER itself cannot start.
    $doctor = $LASTEXITCODE
    $canStart = $doctor -eq 0 -or $doctor -eq 1
    if ($doctor -eq 0) {
        Say "Done. Start GLIDER with:"
    } elseif ($canStart) {
        Say "Installed. doctor found problems (above) in optional features; GLIDER runs without them. Start it with:"
    } else {
        Say "Installed, but GLIDER cannot start until the problems above are fixed. Then start it with:"
    }
    Write-Host "    cd $dir; uv run glider"
    Write-Host "or search for GLIDER in the Start Menu."

    # Open it, so the install ends in the app rather than in a terminal (#219).
    # pythonw, as the Start Menu shortcut uses: no console window behind it.
    # Also when doctor only found a broken extra or no FFmpeg (LL-58): those
    # leave GLIDER usable. Not when the core is broken, since it would only
    # fail again, out of sight.
    if ($canStart -and $env:GLIDER_NO_LAUNCH -ne "1") {
        $pythonw = Join-Path $dir ".venv\Scripts\pythonw.exe"
        if (Test-Path $pythonw) {
            Say "Starting GLIDER"
            Start-Process -FilePath $pythonw -ArgumentList "-m", "glider" -WorkingDirectory $dir
        }
    }
}

Install-Glider $Extra
