"""
Centralized color palette for the GLIDER "Deep Navy" theme.

All colors across the GUI reference these constants.
String constants for QSS/f-strings, QColor objects for QPainter.
"""

from PySide6.QtGui import QColor


def with_alpha(hex_color: str, alpha: float) -> str:
    """Convert a hex color to rgba() string for use in QSS stylesheets.

    Args:
        hex_color: Color in "#RRGGBB" format.
        alpha: Alpha value from 0.0 (transparent) to 1.0 (opaque).

    Returns:
        String like "rgba(R, G, B, A)" suitable for QSS.
        NOTE: This is for QSS only. For QPainter, use qcolor_with_alpha() instead.
    """
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha})"


def qcolor_with_alpha(color: QColor, alpha: float) -> QColor:
    """Return a copy of a QColor with the given alpha. For QPainter usage.

    Args:
        color: Source QColor.
        alpha: Alpha from 0.0 to 1.0.

    Returns:
        New QColor with alpha applied.
    """
    c = QColor(color)
    c.setAlphaF(alpha)
    return c


# === Surfaces (layered depth, blue-black tones) ===
CANVAS = "#0a0e13"
CHROME = "#0b0f14"
BASE = "#0f1419"
SURFACE_1 = "#111820"
SURFACE_2 = "#151c25"
BORDER = "#1e2530"

# === Text ===
TEXT_PRIMARY = "#e2e8f0"
TEXT_SECONDARY = "#c0c8d4"
TEXT_TERTIARY = "#94a3b8"
TEXT_MUTED = "#718096"
TEXT_DISABLED = "#475569"

# === Accent (cyan) ===
ACCENT = "#38bdf8"
ACCENT_HOVER = "#0ea5e9"
ACCENT_PRESSED = "#0284c7"

# === Status (semantic) ===
SUCCESS = "#34d399"
WARNING = "#fbbf24"
ERROR = "#f87171"
INFO = "#60a5fa"

# === Semantic state (kept deliberately apart from ACCENT) ===
#
# Used by state chips that say what a thing *is* -- a plugin row's Enabled /
# Not compatible / Install failed pill, for example. Held separate from the
# cyan ACCENT on purpose: the accent marks the primary *action*, so if
# "needs attention" were painted in it too, the two would compete and neither
# would read at a glance. Slightly brighter than the SUCCESS/WARNING/ERROR
# above, which are tuned for thin strokes and small text rather than for
# coloured text sitting on a tinted chip.
STATE_OK = "#4ade80"
STATE_WARN = "#fbbf24"
STATE_ERR = "#f87171"

# === Node Categories ===
CAT_HARDWARE = "#1a4a2e"
CAT_LOGIC = "#1e3a5f"
CAT_INTERFACE = "#4a3a1a"
CAT_SCRIPT = "#3d1a5f"
CAT_DEFAULT = "#2a2a35"

# Category gradients: (from, to) for QLinearGradient
CAT_HARDWARE_GRADIENT = ("#1a4a2e", "#163d26")
CAT_LOGIC_GRADIENT = ("#1e3a5f", "#1a2d47")
CAT_INTERFACE_GRADIENT = ("#4a3a1a", "#3d3018")
CAT_SCRIPT_GRADIENT = ("#3d1a5f", "#301447")
CAT_DEFAULT_GRADIENT = ("#2a2a35", "#22222c")

# === Node Graph ===
NODE_BODY = "#151c25"
NODE_HEADER_TEXT = "#e2e8f0"
NODE_PORT_LABEL = "#c0c8d4"
NODE_SELECTED = "#38bdf8"

# === Ports & Connections ===
PORT_DATA = "#38bdf8"
PORT_EXEC = "#e2e8f0"
CONN_ACTIVE = "#34d399"
CONN_SELECTED = "#38bdf8"

# === Special ===
RECORDING = "#f87171"
LED_ON = "#34d399"
LED_OFF = "#718096"
INPUT_VALUE = "#34d399"

# === Node Library Category Colors ===
LIB_FLOW = "#1e3a5f"
LIB_FUNCTIONS = "#1a4a4a"
LIB_CONTROL = "#4a3a1a"
LIB_IO = "#1a4a2e"
LIB_AUDIO = "#3d1a5f"
LIB_VIDEO = "#1e3a5f"
LIB_ZONES = "#4a3a1a"
LIB_PLUGINS = "#1a3a4a"
LIB_BEHAVIOR = "#5f1a3a"

# === Behavior State Colors (CV-specific, not theme colors) ===
BEHAVIOR_FREEZE = "#0000FF"
BEHAVIOR_IMMOBILE = "#FFFF00"
BEHAVIOR_MOVING = "#00FF00"
BEHAVIOR_DARTING = "#FF0000"

# === Pup retrieval (Session Review overlays, lanes and the Retrieval tab) ===
NEST = "#e0b44a"
PUP = "#ec7fae"
CARRY = "#a98be8"
NOSE = "#6fb0e0"
# One colour per retrieval_session.STATES entry.
PUP_STATES = {"out": "#2b3746", "contact": "#6fb0e0", "carried": "#a98be8", "in nest": "#e0b44a"}

# === Tracked objects (Session Review overlay): one colour per object, in turn ===
OBJECTS = ("#5ad1c4", "#f39a5b", "#b4d766", "#c9a2f0")

# === QColor versions for QPainter usage ===
Q_CANVAS = QColor(CANVAS)
Q_CHROME = QColor(CHROME)
Q_BASE = QColor(BASE)
Q_SURFACE_1 = QColor(SURFACE_1)
Q_SURFACE_2 = QColor(SURFACE_2)
Q_BORDER = QColor(BORDER)
Q_TEXT_PRIMARY = QColor(TEXT_PRIMARY)
Q_TEXT_SECONDARY = QColor(TEXT_SECONDARY)
Q_TEXT_TERTIARY = QColor(TEXT_TERTIARY)
Q_TEXT_MUTED = QColor(TEXT_MUTED)
Q_TEXT_DISABLED = QColor(TEXT_DISABLED)
Q_ACCENT = QColor(ACCENT)
Q_ACCENT_HOVER = QColor(ACCENT_HOVER)
Q_ACCENT_PRESSED = QColor(ACCENT_PRESSED)
Q_SUCCESS = QColor(SUCCESS)
# === Pastel illustration set ===
#
# For small illustrative icons -- currently the Experiment tab's section rail.
# Deliberately apart from every palette above, and the one place in the theme
# where colour identifies a *thing* rather than a state: the point of these is
# that you find "Animals" by its pink glyph without reading four labels, which is
# how a rail of icons earns its space over a rail of words.
#
# Each is a pair: a soft fill and a deeper line of the same hue, so a glyph can
# be drawn as a filled shape with its own detail on top rather than as a flat
# blob. They are fixed rather than palette-derived -- an icon that went accent
# on selection would lose the identity that makes it findable.
#
# Tuned against the BASE/CANVAS surfaces above: pastel on a dark ground has to
# sit high in lightness or it reads as mud at 16px.
PASTEL_LILAC = "#c7c9f5"
PASTEL_LILAC_DEEP = "#8b8fd9"
PASTEL_ROSE = "#f6b6cd"
PASTEL_ROSE_DEEP = "#d97fa6"
PASTEL_MINT = "#a5e6d0"
PASTEL_MINT_DEEP = "#5cbfa0"
PASTEL_PEACH = "#fbd2a4"
PASTEL_PEACH_DEEP = "#e2a35c"
PASTEL_SKY = "#a8d8f0"
PASTEL_SKY_DEEP = "#5aa8d6"

Q_WARNING = QColor(WARNING)
Q_ERROR = QColor(ERROR)
Q_INFO = QColor(INFO)
Q_CAT_HARDWARE = QColor(CAT_HARDWARE)
Q_CAT_LOGIC = QColor(CAT_LOGIC)
Q_CAT_INTERFACE = QColor(CAT_INTERFACE)
Q_CAT_SCRIPT = QColor(CAT_SCRIPT)
Q_CAT_DEFAULT = QColor(CAT_DEFAULT)
Q_NODE_BODY = QColor(NODE_BODY)
Q_NODE_HEADER_TEXT = QColor(NODE_HEADER_TEXT)
Q_NODE_PORT_LABEL = QColor(NODE_PORT_LABEL)
Q_NODE_SELECTED = QColor(NODE_SELECTED)
Q_PORT_DATA = QColor(PORT_DATA)
Q_PORT_EXEC = QColor(PORT_EXEC)
Q_CONN_ACTIVE = QColor(CONN_ACTIVE)
Q_CONN_SELECTED = QColor(CONN_SELECTED)
Q_RECORDING = QColor(RECORDING)
Q_LED_ON = QColor(LED_ON)
Q_LED_OFF = QColor(LED_OFF)
Q_INPUT_VALUE = QColor(INPUT_VALUE)

Q_PASTEL_LILAC = QColor(PASTEL_LILAC)
Q_PASTEL_LILAC_DEEP = QColor(PASTEL_LILAC_DEEP)
Q_PASTEL_ROSE = QColor(PASTEL_ROSE)
Q_PASTEL_ROSE_DEEP = QColor(PASTEL_ROSE_DEEP)
Q_PASTEL_MINT = QColor(PASTEL_MINT)
Q_PASTEL_MINT_DEEP = QColor(PASTEL_MINT_DEEP)
Q_PASTEL_PEACH = QColor(PASTEL_PEACH)
Q_PASTEL_PEACH_DEEP = QColor(PASTEL_PEACH_DEEP)
Q_PASTEL_SKY = QColor(PASTEL_SKY)
Q_PASTEL_SKY_DEEP = QColor(PASTEL_SKY_DEEP)

# === Session Review timeline ===
#
# Red playhead, as in every NLE: it is the one line that must never be
# mistaken for data. Lanes are coloured by what the device *is*, so an
# output the rig drove and an input it sensed never read as the same kind
# of thing.
PLAYHEAD = "#ff5252"
LANE_OUTPUT = ACCENT
LANE_MOTOR = "#a78bfa"
LANE_INPUT = "#34d399"

# Timeline and transport chrome, used by tools.qss (QSS cannot import
# these, so the stylesheet repeats the hex; keep them in step).
REVIEW_TOOL_TEXT = "#8391a5"
REVIEW_TOOL_ACTIVE = "#172230"
REVIEW_TOOL_ACTIVE_BORDER = "#2f4a60"
REVIEW_TOOL_BORDER = "#243040"
REVIEW_BADGE_BG = "#1a222d"
REVIEW_BADGE_ABSENT = "#334155"
REVIEW_VIEWER_BG = "#030507"

# === Session Review markers ===
#
# Nine swatches, as Resolve offers a fixed set: a marker's colour is a
# category the user chose (every "door stuck" note red), so it has to be one
# of a few colours that stay distinct, not any colour at all. Marker files
# save the name, so retuning a hex here recolours old markers too.
MARKER_CYAN = ACCENT
MARKER_BLUE = "#60a5fa"
MARKER_VIOLET = "#a78bfa"
MARKER_PINK = "#f472b6"
MARKER_RED = "#f87171"
MARKER_ORANGE = "#fb923c"
MARKER_YELLOW = "#fbbf24"
MARKER_GREEN = "#34d399"
MARKER_SLATE = "#94a3b8"
MARKER_SWATCHES = {
    "cyan": MARKER_CYAN,
    "blue": MARKER_BLUE,
    "violet": MARKER_VIOLET,
    "pink": MARKER_PINK,
    "red": MARKER_RED,
    "orange": MARKER_ORANGE,
    "yellow": MARKER_YELLOW,
    "green": MARKER_GREEN,
    "slate": MARKER_SLATE,
}


# === Box colours (multi-box runs) ===
#
# One per named box in a flow, in the order the boxes' Start nodes appear.
# Colour here identifies a *thing* (which rig a lit node is running for), so
# the set is fixed and kept clear of the colours that already mean a state on
# a node: SUCCESS green (lit in an ordinary run), sky (NODE_SELECTED), amber
# (WARNING subtitles) and red (ERROR). Saturated enough to read as a 4 px border on
# the dark canvas. Start nodes also show their box name as text.
BOX_COLORS = (
    "#a78bfa",  # violet
    "#f472b6",  # pink
    "#fb923c",  # orange
    "#2dd4bf",  # teal
    "#facc15",  # yellow
    "#818cf8",  # indigo
    "#e879f9",  # fuchsia
    "#a3e635",  # lime
)


def box_color(index: int) -> QColor:
    """The colour of the box at *index* in box order (wraps past eight)."""
    return QColor(BOX_COLORS[index % len(BOX_COLORS)])


def box_color_for(box: str | None, boxes: list[str]) -> QColor | None:
    """*box*'s colour given the flow's boxes in order, or None for no box."""
    if not box or box not in boxes:
        return None
    return box_color(boxes.index(box))
