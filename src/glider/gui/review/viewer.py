"""The viewer: the session's video with poses, zones and a HUD over it.

The canvas draws poses over the video frame and the heads-up display names
what is happening on this frame -- the behaviour, and which outputs the rig is
driving -- so scrubbing reads like watching the session back with its
annotations on.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QWidget,
)

from glider.analysis.behavior.session_view import SessionView
from glider.gui.review.timeline import behavior_qcolor
from glider.gui.styles import colors
from glider.gui.widgets.pastel_glyphs import lucide_icon
from glider.gui.widgets.tool_ui import ElidedLabel, data_font, set_button_role, set_text_role

__all__ = [
    "TRAIL_DEFAULT_S",
    "KeypointCanvas",
    "Transport",
    "all_pairs",
    "default_pairs",
    "pair_distances",
]

logger = logging.getLogger(__name__)

TRAIL_DEFAULT_S = 5.0

# The mouse skeleton the lab's pose models share: head and flanks to the body
# centre, ears to the nose. Any spelling of the centre the pipeline accepts.
_CENTRES = ("center", "center_body", "body_center", "centroid")
_MOUSE_EDGES = (
    ("nose", "{c}"),
    ("l_ear", "nose"),
    ("r_ear", "nose"),
    ("l_body", "{c}"),
    ("r_body", "{c}"),
    ("tail_base", "{c}"),
)


def all_pairs(names: list[str]) -> list[tuple[int, int]]:
    """Every unordered pair of keypoints, in list order."""
    return [(i, j) for i in range(len(names)) for j in range(i + 1, len(names))]


def default_pairs(names: list[str]) -> list[tuple[int, int]]:
    """The pairs measured until the reviewer picks others.

    The mouse skeleton's edges where the keypoints are the lab's mouse set;
    otherwise each keypoint to the next, which for a model's own order is
    usually a chain along the body.
    """
    index = {name.lower(): i for i, name in enumerate(names)}
    centre = next((c for c in _CENTRES if c in index), None)
    if centre is not None:
        edges = [(a, b.format(c=centre)) for a, b in _MOUSE_EDGES]
        found = [(index[a], index[b]) for a, b in edges if a in index and b in index]
        if len(found) >= 2:
            return found
    return [(i, i + 1) for i in range(len(names) - 1)]


def pair_distances(points: np.ndarray, pairs) -> list[float]:
    """Euclidean distance in pixels for each ``(i, j)``; NaN where either is missing."""
    out = []
    for i, j in pairs:
        if max(i, j) >= len(points):
            out.append(float("nan"))
            continue
        out.append(float(np.hypot(*(points[i] - points[j]))))
    return out


class KeypointCanvas(QWidget):
    """The animal drawn from its poses, with a trailing centroid track.

    Coordinates are pixels in the source video, so the canvas needs that
    video's resolution to place them. Without it the arena's true extent is
    unknown, and stretching the points to fit their own range would silently
    redraw the enclosure as whatever the animal happened to visit.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(360, 280)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._view: SessionView | None = None
        self._frame = 0
        self._trail_s = TRAIL_DEFAULT_S
        self._show_trail = True
        self._show_video = True
        self._zones = None
        self._heatmap = None
        # The drawn floor, the grid laid over it (cells a side, 0 = none) and
        # which of its cells the selected range visited (row = y, col = x).
        self._arena = None
        self._grid_n = 0
        self._visited = None
        self._show_arena = True
        # Set only while render_frame paints an export image.
        self._paint_size: tuple[int, int] | None = None
        self._reader = None  # VideoFileSource, opened lazily
        self._video_failed = False  # this view's video would not open; retried on set_view
        self._cached: tuple[int, QImage] | None = None
        self._show_poses = True
        self._show_distances = False
        # Keypoint index pairs to measure, per keypoint set: a cohort can mix
        # pose models, and indices only mean something within one.
        self._pairs: dict[tuple[str, ...], list[tuple[int, int]]] = {}
        self._show_zones = True
        self._show_hud = True
        self._hud: tuple[tuple[str, QColor] | None, list[tuple[str, QColor]]] | None = None
        self._hud_samples: list[str] = []  # what sizes the behaviour chip
        # Pup retrieval: the tracks, the score (None until scored) and the
        # nest in force on a frame (frame -> Zone or None).
        self._pups = None
        self._retrieval = None
        self._nest_at = None
        self._show_pups = True
        self._show_objects = True
        # Distance to each object: the animal's body point per frame (None:
        # nothing to measure from) and what it is measured to.
        self._object_body = None
        self._object_target = "edge"
        self._show_object_distance = True

    def set_view(self, view: SessionView | None) -> None:
        self._close_reader()
        self._video_failed = False
        self._view = view
        self._frame = 0
        self.update()

    # ------------------------------------------------------------------
    # video
    # ------------------------------------------------------------------

    def set_show_video(self, enabled: bool) -> None:
        self._show_video = bool(enabled)
        self.update()

    def set_zones(self, zones) -> None:
        """Outline a zone configuration over the arena."""
        self._zones = zones
        self.update()

    def set_arena(self, arena) -> None:
        """Outline a drawn floor (an ``ArenaCalibration``), or clear it with None."""
        self._arena = arena
        self._visited = None
        self.update()

    def set_grid(self, n: int) -> None:
        """Lay an ``n`` x ``n`` grid over the arena; 0 or 1 draws none."""
        self._grid_n = max(0, int(n))
        self._visited = None
        self.update()

    def set_visited(self, visited) -> None:
        """Shade the grid cells the range entered: ``(n, n)`` bool, or None."""
        self._visited = visited
        self.update()

    def set_show_arena(self, enabled: bool) -> None:
        self._show_arena = bool(enabled)
        self.update()

    def current_frame(self):
        """The decoded BGR frame on screen, or None without a video.

        Decoded regardless of the video toggle: the zone editor wants the
        arena whether or not the operator is looking at it right now.
        """
        if not self.has_video():
            return None
        was_showing, self._show_video = self._show_video, True
        try:
            self._frame_image(self._frame)  # populates the cache and the reader
            if self._reader is None:
                return None
            index = self._frame - self._view.first_video_frame
            return None if index < 0 else self._reader.read_frame(index)
        finally:
            self._show_video = was_showing

    def set_heatmap(self, grid) -> None:
        """Show (or clear, with None) an occupancy histogram over the arena.

        ``grid`` is the ``(nx, ny)`` array ``compute_occupancy`` returns, in
        the same pixel space the arena is drawn in.
        """
        self._heatmap = None
        if grid is None or not getattr(grid, "size", 0) or not np.isfinite(grid).any():
            self.update()
            return
        peak = float(grid.max())
        if peak <= 0:
            self.update()
            return
        # Normalised to its own peak, so a short window is still readable;
        # this is a picture of where time went, not an absolute count.
        normalised = np.clip(grid / peak, 0.0, 1.0)
        nx, ny = normalised.shape
        rgba = np.zeros((ny, nx, 4), dtype=np.uint8)
        accent = QColor(colors.ACCENT)
        rgba[..., 0] = accent.red()
        rgba[..., 1] = accent.green()
        rgba[..., 2] = accent.blue()
        # Transposed because histogram2d's first axis is x and an image's is y.
        alpha = (np.sqrt(normalised.T) * 210).astype(np.uint8)
        alpha[normalised.T <= 0] = 0  # never-visited cells stay clear
        rgba[..., 3] = alpha
        self._heatmap = QImage(rgba.tobytes(), nx, ny, 4 * nx, QImage.Format.Format_RGBA8888).copy()
        self.update()

    def has_video(self) -> bool:
        return (
            self._view is not None and self._view.video_path is not None and not self._video_failed
        )

    def has_heatmap(self) -> bool:
        """Whether an overlay is actually on screen.

        Not the same as "the checkbox is on": set_heatmap refuses a grid whose
        peak is <= 0 or that is all-NaN, so the checkbox can be checked with
        nothing drawn.
        """
        return self._heatmap is not None

    def _close_reader(self) -> None:
        if self._reader is not None:
            self._reader.release()
            self._reader = None
        self._cached = None

    def _frame_image(self, index: int) -> QImage | None:
        """The video frame for *index*, as a QImage, or None.

        Decoded on demand and cached by index: a repaint from resizing or a
        selection change must not cost another decode, and scrubbing one frame
        at a time is a sequential read rather than a seek.
        """
        if not self._show_video or not self.has_video():
            return None
        if self._cached is not None and self._cached[0] == index:
            return self._cached[1]
        if self._reader is None:
            from glider.vision.video_source import VideoFileSource

            reader = VideoFileSource()
            if not reader.load(self._view.video_path):
                logger.info("could not open %s for playback", self._view.video_path)
                # Stop retrying every repaint, but only here: the shared view
                # keeps its video, so a share hiccup is not permanent.
                self._video_failed = True
                return None
            self._reader = reader
        # A live recording's tracking counts frames from 1 and its video from
        # 0; without the offset every frame shows its neighbour.
        video_index = index - self._view.first_video_frame
        if video_index < 0:
            return None
        frame = self._reader.read_frame(video_index)
        if frame is None:
            return None
        # cv2 gives BGR; copy because the QImage must own its buffer once the
        # numpy array goes out of scope.
        height, width = frame.shape[:2]
        image = QImage(frame.data, width, height, 3 * width, QImage.Format.Format_BGR888).copy()
        self._cached = (index, image)
        return image

    def set_frame(self, frame: int) -> None:
        self._frame = int(frame)
        self.update()

    @property
    def frame(self) -> int:
        return self._frame

    def set_trail(self, seconds: float, enabled: bool) -> None:
        self._trail_s, self._show_trail = float(seconds), bool(enabled)
        self.update()

    def _size(self) -> tuple[int, int]:
        """What is being painted on: the widget, or an export image."""
        return self._paint_size or (self.width(), self.height())

    def _transform(self):
        """Scale and offset mapping video pixels onto the widget, or None."""
        if self._view is None or not self._view.resolution:
            return None
        width, height = self._view.resolution
        w, h = self._size()
        scale = min(w / width, h / height)
        return scale, (w - width * scale) / 2, (h - height * scale) / 2

    def render_frame(self) -> QImage | None:
        """The current frame with every overlay that is switched on, at video resolution.

        Painted by the same code as the screen, so what is exported is what the
        reviewer was looking at -- less the frame-number caption, which is
        viewer chrome, not part of the picture.
        """
        if self._view is None or not self._view.resolution:
            return None
        width, height = (int(v) for v in self._view.resolution)
        image = QImage(width, height, QImage.Format.Format_RGB32)
        self._paint_size = (width, height)
        painter = QPainter(image)
        try:
            self._paint(painter, chrome=False)
        finally:
            painter.end()
            self._paint_size = None
        return image

    def paintEvent(self, _event):
        painter = QPainter(self)
        self._paint(painter)

    def _paint(self, painter: QPainter, *, chrome: bool = True) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(QRectF(0, 0, *self._size()), QColor(colors.CANVAS))

        transform = self._transform()
        if (
            self._view is None
            or transform is None
            or (self._view.xy is None and not self.has_video())
        ):
            painter.setPen(QPen(QColor(colors.TEXT_MUTED)))
            painter.drawText(
                QRectF(0, 0, *self._size()),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self._why_blank(),
            )
            return

        scale, dx, dy = transform
        width, height = self._view.resolution
        arena = QRectF(dx, dy, width * scale, height * scale)

        image = self._frame_image(self._frame)
        if image is not None:
            painter.drawImage(arena, image)
        if self._heatmap is not None:
            painter.drawImage(arena, self._heatmap)
        if chrome:
            painter.setPen(QPen(QColor(colors.BORDER), 1))
            painter.drawRect(arena)
        if self._show_arena and self._arena is not None:
            self._paint_arena(painter, arena)
        if self._show_zones:
            self._paint_zones(painter, arena)

        def to_widget(point):
            return QPointF(point[0] * scale + dx, point[1] * scale + dy)

        if self._show_objects and self._view.objects:
            painter.save()
            self._paint_objects(painter, to_widget)
            painter.restore()
        if self._show_object_distance and self._view.objects and self._object_body is not None:
            painter.save()
            self._paint_object_distance(painter, to_widget)
            painter.restore()

        if self._show_trail and self._view.xy is not None:
            trail = self._view.trail(self._frame, self._trail_s)
            if trail is not None and len(trail) > 1:
                # Fade the tail so recent travel reads as the leading edge.
                for i in range(1, len(trail)):
                    alpha = 0.15 + 0.65 * (i / len(trail))
                    painter.setPen(QPen(colors.qcolor_with_alpha(QColor(colors.ACCENT), alpha), 2))
                    painter.drawLine(to_widget(trail[i - 1]), to_widget(trail[i]))

        if self._show_poses:
            if self._view.xy is not None and 0 <= self._frame < len(self._view.xy):
                points = self._view.xy[self._frame]
                names = self._view.keypoint_names
                for i, point in enumerate(points):
                    if not np.isfinite(point).all():
                        continue
                    # Keyed on the keypoint list, so seven body parts get seven
                    # different colours rather than whatever a hash of each name
                    # happened to pick.
                    painter.setBrush(
                        QBrush(behavior_qcolor(names[i] if i < len(names) else str(i), names))
                    )
                    painter.setPen(QPen(QColor(colors.CANVAS), 1))
                    painter.drawEllipse(to_widget(point), 5, 5)
                if self._show_distances:
                    painter.save()
                    self._paint_distances(painter, to_widget, points)
                    painter.restore()

        if self._show_pups and self._pups is not None:
            painter.save()
            self._paint_pups(painter, to_widget, arena)
            painter.restore()

        if self._hud is None:
            if not chrome:
                return
            label = self._view.label_at(self._frame)
            painter.setPen(QPen(QColor(colors.TEXT_PRIMARY)))
            painter.drawText(
                QRectF(8, 6, self._size()[0] - 16, 20),
                Qt.AlignmentFlag.AlignLeft,
                f"frame {self._frame}   {label or '(unscored)'}",
            )
        else:
            self._paint_hud(painter)

    def _paint_zones(self, painter, arena: QRectF) -> None:
        """Outline each zone in the colour the live overlay draws it in.

        Zone geometry is normalised, so it maps onto whatever rectangle the
        arena occupies on screen without knowing the resolution.
        """
        if self._zones is None:
            return
        for zone in getattr(self._zones, "zones", []):
            b, g, r = zone.color
            self._paint_zone_shape(painter, arena, zone, QPen(QColor(r, g, b), 2))

    def _paint_arena(self, painter, arena: QRectF) -> None:
        """The drawn floor, its grid, and the grid cells the range visited.

        The arena is stored normalised, like the zones, so it maps onto the
        on-screen rectangle directly. The grid lives on the floor, in
        centimetres, so under a tilted camera its far cells are drawn smaller.
        """
        from glider.analysis.behavior import exploration

        def to_widget(points):
            return [
                QPointF(arena.x() + x * arena.width(), arena.y() + y * arena.height())
                for x, y in points
            ]

        colour = QColor(colors.SUCCESS)
        try:
            width, height = self._view.resolution
            outline = [(x / width, y / height) for x, y in self._arena.outline(width, height)]
            n = self._grid_n
            if n >= 1 and self._visited is not None and self._visited.shape == (n, n):
                # Cells are squares of the arena's bounding box; clipped to the
                # floor so a round arena or a plus maze is not filled square.
                floor = QPainterPath()
                floor.addPolygon(QPolygonF(to_widget(outline)))
                painter.save()
                painter.setClipPath(floor)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(colors.qcolor_with_alpha(colour, 0.18))
                for row, col in zip(*np.nonzero(self._visited), strict=True):
                    cell = exploration.cell_polygon(self._arena, n, int(col), int(row))
                    painter.drawPolygon(QPolygonF(to_widget(cell)))
                painter.restore()
            if n >= 2:
                painter.setPen(QPen(colors.qcolor_with_alpha(colour, 0.9), 1.5))
                for line in exploration.grid_segments(self._arena, n):
                    painter.drawPolyline(QPolygonF(to_widget(line)))
        except ValueError:  # a degenerate arena: nothing sensible to draw
            return
        painter.setPen(QPen(colour, 2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPolygon(QPolygonF(to_widget(outline)))

    @staticmethod
    def _paint_zone_shape(painter, arena: QRectF, zone, pen: QPen) -> None:
        """One zone's outline, its normalised vertices mapped onto *arena*."""
        if not zone.vertices:
            return
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        points = [
            QPointF(arena.x() + vx * arena.width(), arena.y() + vy * arena.height())
            for vx, vy in zone.vertices
        ]
        name = str(getattr(zone.shape, "value", zone.shape)).lower()
        if name == "rectangle" and len(points) >= 2:
            painter.drawRect(QRectF(points[0], points[1]).normalized())
        elif name == "circle" and len(points) >= 2:
            radius = (
                (points[1].x() - points[0].x()) ** 2 + (points[1].y() - points[0].y()) ** 2
            ) ** 0.5
            painter.drawEllipse(points[0], radius, radius)
        elif len(points) >= 3:
            painter.drawPolygon(QPolygonF(points))

    @staticmethod
    def _paint_label(painter, at: QPointF, text: str, colour: QColor) -> None:
        """Text with a dark edge: it is drawn over video, which may be white."""
        path = QPainterPath()
        path.addText(at, painter.font(), text)
        edge = QPen(QColor(colors.CANVAS), 3)
        edge.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(edge)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
        painter.fillPath(path, colour)

    def _paint_objects(self, painter, to_widget) -> None:
        """Each tracked object's box, or its point where no box was kept, named.

        Painted before the animal's trail and keypoints, and as an outline
        rather than a fill, so an animal standing on the object stays on top.
        """
        font = painter.font()
        font.setBold(True)
        painter.setFont(font)
        for i, track in enumerate(self._view.objects):
            point, box = track.at(self._frame)
            if point is None:
                continue
            colour = QColor(colors.OBJECTS[i % len(colors.OBJECTS)])
            painter.setBrush(Qt.BrushStyle.NoBrush)
            if box is not None:
                rect = QRectF(to_widget(box[:2]), to_widget(box[2:])).normalized()
                painter.setPen(QPen(colour, 2, Qt.PenStyle.DashLine))
                painter.drawRect(rect)
                at = rect.topLeft() + QPointF(4, -6)
            else:
                at = to_widget(point) + QPointF(10, -8)
            painter.setPen(QPen(QColor(colors.CANVAS), 1))
            painter.setBrush(QBrush(colour))
            painter.drawEllipse(to_widget(point), 4, 4)
            self._paint_label(painter, at, track.name, colour)

    def set_object_distance(self, body, target: str = "edge") -> None:
        """Measure from *body* -- ``(n_frames, 2)`` px, or None for nothing --
        to each object's ``"centre"`` or nearest ``"edge"``."""
        self._object_body = None if body is None else np.asarray(body, dtype=float)
        self._object_target = target
        self.update()

    def set_show_object_distance(self, enabled: bool) -> None:
        self._show_object_distance = bool(enabled)
        self.update()

    def object_distance_at(self, frame: int) -> list[tuple[str, np.ndarray, np.ndarray, float]]:
        """``(name, from, to, distance)`` per object on *frame*, distance in px.

        What the overlay draws, as numbers: the body point, the point it is
        measured to (the object's centre, or the nearest point of its box --
        the body point itself while inside), and the length between them.
        """
        from glider.analysis.behavior.object_distance import nearest_on_box

        body = self._object_body
        if self._view is None or body is None or not 0 <= frame < len(body):
            return []
        start = body[frame]
        if not np.isfinite(start).all():
            return []
        out = []
        for track in self._view.objects:
            point, box = track.at(frame)
            if point is None:
                continue
            if self._object_target == "edge" and box is not None:
                end = nearest_on_box(start[None], box[None])[0]
            else:
                end = point
            out.append((track.name, start, end, float(np.hypot(*(end - start)))))
        return out

    def _paint_object_distance(self, painter, to_widget) -> None:
        """A dotted line from the body point to each object, its length beside it.

        In centimetres where the session has a scale, pixels otherwise. While
        the point is inside the box the edge distance is 0 and there is no
        line to draw, so the label alone says so, at the body point.
        """
        px_per_mm = self._view.px_per_mm
        for i, (name, start, end, px) in enumerate(self.object_distance_at(self._frame)):
            colour = QColor(colors.OBJECTS[i % len(colors.OBJECTS)])
            a, b = to_widget(start), to_widget(end)
            pen = QPen(colour, 1.5, Qt.PenStyle.DotLine)
            painter.setPen(pen)
            if px > 0:
                painter.drawLine(a, b)
                painter.setBrush(QBrush(colour))
                painter.drawEllipse(b, 3, 3)
            text = f"{px / px_per_mm / 10:.1f} cm" if px_per_mm else f"{px:.0f} px"
            if px == 0:
                text = f"on {name}"
            self._paint_label(painter, (a + b) / 2 + QPointF(6, -6), text, colour)

    def set_show_objects(self, enabled: bool) -> None:
        self._show_objects = bool(enabled)
        self.update()

    def _paint_pups(self, painter, to_widget, arena: QRectF) -> None:
        """The nest in force, each pup's numbered outline, and the dam's nose.

        A pup carried out of sight is in her mouth, so it is drawn as a dashed
        ring at her nose; the nose's line to the nest is to the nearest point
        of the edge the score measured against.
        """
        f = self._frame
        zone = self._nest_at(f) if self._nest_at is not None else None
        if zone is not None:
            self._paint_zone_shape(
                painter, arena, zone, QPen(QColor(colors.NEST), 2, Qt.PenStyle.DashLine)
            )
        pup_colour = QColor(colors.PUP)
        fill = colors.qcolor_with_alpha(pup_colour, 0.55)
        font = painter.font()
        font.setBold(True)
        painter.setFont(font)
        for k in range(self._pups.n_pups):
            outline = self._pups.outline_for(k, f)
            if outline is None:
                continue
            painter.setPen(QPen(pup_colour, 1.5))
            painter.setBrush(fill)
            painter.drawPolygon(QPolygonF([to_widget(p) for p in outline]))
            self._paint_label(
                painter,
                to_widget(self._pups.xy[k, f]) + QPointF(10, -8),
                str(k),
                QColor(colors.TEXT_PRIMARY),
            )
        r = self._retrieval
        if r is None or not 0 <= f < r.n_frames:
            return
        nose = r.nose_xy_px[f]
        if not np.isfinite(nose).all():
            return
        hidden = np.flatnonzero(r.hidden[:, f])
        if hidden.size:
            painter.setPen(QPen(QColor(colors.CARRY), 2, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(to_widget(nose), 14, 14)
            self._paint_label(
                painter,
                to_widget(nose) + QPointF(-24, 22),
                ",".join(map(str, hidden)),
                QColor(colors.CARRY),
            )
        field = r.fields[r.period[f]]
        if len(field.edge):
            painter.setPen(QPen(QColor(colors.NOSE), 1.5, Qt.PenStyle.DashLine))
            painter.drawLine(to_widget(nose), to_widget(field.nearest_edge(nose)))

    def _why_blank(self) -> str:
        view = self._view
        if view is None:
            return "Load a session"
        # A recording's position is its tracked centroid: there is no pose
        # CSV to choose and no sidecar to repair, so neither button is shown.
        recording = view.keypoint_names == ["centroid"] or (
            view.source is not None and Path(view.source).is_dir()
        )
        if view.xy is None and recording:
            return (
                "This recording's tracking CSV has no centroid (center_x, "
                "center_y), so there is no position to draw."
            )
        if view.xy is None:
            return (
                "No pose CSV could be found for this session.\n\n"
                "Looked at the path recorded in run.json, then beside the "
                "ethogram, then for a CSV named after this session in the "
                "folders above.\n\n"
                "Use Setup ▸ “Choose pose CSV…” to point at it."
            )
        if recording:
            return (
                "This recording's frame size is unknown: no calibration header "
                "records it and no readable video was found, so the arena cannot "
                "be sized."
            )
        return (
            "This session's pose sidecar records no resolution, so the arena "
            "cannot be sized.\n\n"
            "Use Setup ▸ “Set arena size from video…” to "
            "read it from the source video — it is stored, so this is a one-off."
        )

    def set_show_poses(self, enabled: bool) -> None:
        self._show_poses = bool(enabled)
        self.update()

    def set_show_distances(self, enabled: bool) -> None:
        """Label each measured pair with its length in source-video pixels."""
        self._show_distances = bool(enabled)
        self.update()

    def _names(self) -> tuple[str, ...]:
        return tuple(self._view.keypoint_names) if self._view is not None else ()

    def set_pairs(self, pairs) -> None:
        """The keypoint pairs to measure for this session's keypoint set, as
        index pairs; None goes back to :func:`default_pairs`."""
        names = self._names()
        if pairs is None:
            self._pairs.pop(names, None)
        else:
            self._pairs[names] = [
                (int(i), int(j)) for i, j in pairs if max(i, j) < len(names) and i != j
            ]
        self.update()

    def pairs(self) -> list[tuple[int, int]]:
        names = self._names()
        if names in self._pairs:
            return list(self._pairs[names])
        return default_pairs(list(names))

    def _paint_distances(self, painter, to_widget, points: np.ndarray) -> None:
        """A dashed line per pair, its length in px beside the line's middle.

        Measured in the video's own pixels, not the widget's: the number must
        not change with the window size. Each label sits off its line, on the
        side away from the body unless an earlier label is already there:
        mirrored pairs (both ears to the nose) would otherwise stack.
        """
        font = QFont(self.font())
        size = font.pointSizeF() if font.pointSizeF() > 0 else 10.0
        font.setPointSizeF(size * 0.9)
        painter.setFont(font)
        metrics = QFontMetricsF(font)
        line = QPen(colors.qcolor_with_alpha(QColor(colors.TEXT_PRIMARY), 0.7), 1)
        line.setStyle(Qt.PenStyle.DashLine)
        finite = points[np.isfinite(points).all(axis=1)]
        body = to_widget(finite.mean(axis=0)) if len(finite) else QPointF()
        placed: list[QRectF] = []
        pairs = self.pairs()
        for (i, j), px in zip(pairs, pair_distances(points, pairs), strict=True):
            if not np.isfinite(px):
                continue
            a, b = to_widget(points[i]), to_widget(points[j])
            painter.setPen(line)
            painter.drawLine(a, b)
            text = f"{px:.0f} px"
            mid = (a + b) / 2
            dx, dy = b.x() - a.x(), b.y() - a.y()
            length = max((dx * dx + dy * dy) ** 0.5, 1e-9)
            normal = QPointF(-dy / length, dx / length)
            away = mid - body
            if normal.x() * away.x() + normal.y() * away.y() < 0:
                normal = -normal
            half_w, half_h = metrics.horizontalAdvance(text) / 2, metrics.height() / 2
            # Far enough along the normal that the text box clears the line.
            reach = abs(normal.x()) * half_w + abs(normal.y()) * half_h + 3
            boxes = [
                QRectF(c.x() - half_w, c.y() - half_h, 2 * half_w, 2 * half_h)
                for c in (mid + normal * reach, mid - normal * reach)
            ]
            box = next((r for r in boxes if not any(r.intersects(q) for q in placed)), boxes[0])
            placed.append(box)
            at = QPointF(box.left(), box.top() + metrics.ascent())
            self._paint_label(painter, at, text, QColor(colors.TEXT_PRIMARY))

    def set_retrieval(self, pups, result, nest_at) -> None:
        """Draw a pup session: its ``PupTracks``, its ``SessionRetrieval`` (or None,
        unscored) and ``nest_at(frame)``, the nest ``Zone`` in force on a frame.
        All None clears it."""
        self._pups, self._retrieval, self._nest_at = pups, result, nest_at
        self.update()

    def set_show_pups(self, enabled: bool) -> None:
        self._show_pups = bool(enabled)
        self.update()

    def set_show_zones(self, enabled: bool) -> None:
        self._show_zones = bool(enabled)
        self.update()

    def set_hud(self, behavior, chips) -> None:
        """What this frame is: ``(text, colour)`` for the behaviour, and a chip
        per active output as ``(text, colour)``."""
        self._hud = (behavior, list(chips))
        self.update()

    def set_hud_names(self, names) -> None:
        """The behaviours this session can show; they fix the behaviour chip's width.

        Sized to the widest name with a long "seconds in", so the chip holds
        still while scrubbing instead of twitching with every digit.
        """
        self._hud_samples = [f"{name}  000.00 s in" for name in names]
        self.update()

    def behaviour_chip_rect(self, text: str) -> QRectF:
        """Where the behaviour chip showing ``text`` is drawn."""
        return self._chip_rect(12.0, 10.0, text, right=False, large=True)

    def set_show_hud(self, enabled: bool) -> None:
        self._show_hud = bool(enabled)
        self.update()

    _MAX_CHIPS = 4

    def _paint_hud(self, painter: QPainter) -> None:
        if not self._show_hud or self._hud is None:
            return
        behavior, chips = self._hud
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setFont(self.font())
        if behavior is not None:
            # The one thing a reviewer reads while scrubbing, so it is set large.
            self._chip(painter, 12.0, 10.0, *behavior, right=False, large=True)
        y = 10.0
        for text, colour in chips[: self._MAX_CHIPS]:
            self._chip(painter, self._size()[0] - 12.0, y, text, colour, right=True)
            y += 24
        if len(chips) > self._MAX_CHIPS:
            extra = f"+{len(chips) - self._MAX_CHIPS}"
            self._chip(
                painter, self._size()[0] - 12.0, y, extra, QColor(colors.TEXT_MUTED), right=True
            )

    def _chip_font(self, large: bool) -> QFont:
        font = QFont(self.font())
        if large:
            size = font.pointSizeF() if font.pointSizeF() > 0 else 10.0
            font.setPointSizeF(size * 1.45)
            font.setBold(True)
        return font

    def _chip_rect(self, x, y, text, *, right, large) -> QRectF:
        height = BEHAVIOUR_CHIP_H if large else CHIP_H
        pad, dot = height / 2, height / 5
        metrics = QFontMetricsF(self._chip_font(large))
        # The behaviour chip is as wide as the session's widest behaviour, so
        # its edge stays put as the label and the seconds change under it.
        samples = [text, *self._hud_samples] if large else [text]
        width = max(metrics.horizontalAdvance(t) for t in samples) + pad + dot + 8 + pad * 0.8
        return QRectF(x - width if right else x, y, width, height)

    def _chip(self, painter, x, y, text, colour, *, right, large=False) -> None:
        rect = self._chip_rect(x, y, text, right=right, large=large)
        pad, dot = rect.height() / 2, rect.height() / 5
        text_left = pad + dot + 8
        painter.setFont(self._chip_font(large))
        painter.setPen(QPen(colors.qcolor_with_alpha(QColor(colors.TEXT_PRIMARY), 0.08), 1))
        painter.setBrush(colors.qcolor_with_alpha(QColor(colors.CANVAS), 0.78))
        painter.drawRoundedRect(rect, pad, pad)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(colour)
        painter.drawEllipse(QPointF(rect.left() + pad, rect.top() + pad), dot, dot)
        painter.setPen(QColor(colors.TEXT_PRIMARY))
        painter.drawText(
            QRectF(rect.left() + text_left, rect.top(), rect.width() - text_left, rect.height()),
            Qt.AlignmentFlag.AlignVCenter,
            text,
        )


#: Heights of the HUD chips: the behaviour chip top-left, the output chips top-right.
CHIP_H = 22.0
BEHAVIOUR_CHIP_H = 36.0

#: Transport glyphs are Lucide (``gui/styles/icons/lucide/``, ISC).
_ICON_SIZE = QSize(18, 18)


def _text_width(label: QLabel, text: str) -> int:
    return int(QFontMetricsF(label.font()).horizontalAdvance(text)) + 1


def _icon_button(icon: str, tip: str) -> QPushButton:
    button = QPushButton()
    button.setIcon(lucide_icon(icon, colors.TEXT_SECONDARY, _ICON_SIZE.width()))
    button.setIconSize(_ICON_SIZE)
    button.setToolTip(tip)
    button.setFixedWidth(36)
    set_button_role(button, "icon")
    return button


def _toggle(text: str, tip: str, *, checked: bool) -> QCheckBox:
    box = QCheckBox(text)
    box.setObjectName("ToggleChip")
    box.setToolTip(tip)
    box.setChecked(checked)
    return box


class Transport(QFrame):
    """Play controls, the timecode, and what the viewer draws."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Transport")
        row = QHBoxLayout(self)
        row.setContentsMargins(10, 6, 10, 6)
        row.setSpacing(4)
        self.to_start = _icon_button("skip-back", "Session start  (Home)")
        self.back = _icon_button("step-back", "Back one frame  (←)")
        self.play = QPushButton()
        self.play.setMinimumWidth(92)
        self.play.setIconSize(QSize(16, 16))
        self.play.setToolTip("Play / pause  (Space)")
        set_button_role(self.play, "primary")
        self.set_playing(False)
        self.forward = _icon_button("step-forward", "Forward one frame  (→)")
        self.to_end = _icon_button("skip-forward", "Session end  (End)")
        for button in (self.to_start, self.back, self.play, self.forward, self.to_end):
            row.addWidget(button)
        # Every read-out in this row changes as the playhead moves, and the
        # row's minimum width is the viewer panel's: a read-out that grew with
        # its text pushed the splitter, and the video slid sideways. The clock
        # and counter are fixed to their widest text, and the bout read-out
        # takes what is left and elides.
        self.clock = QLabel("—")
        self.clock.setObjectName("TransportClock")
        self.clock.setFont(data_font(15))
        self.clock.setFixedWidth(_text_width(self.clock, "-00:00:00:00") + 14)
        self.position = QLabel("")
        self.position.setFont(data_font(9))
        set_text_role(self.position, "muted")
        self.position.setFixedWidth(_text_width(self.position, "000,000 / 000,000") + 4)
        row.addSpacing(8)
        row.addWidget(self.clock)
        row.addWidget(self.position)
        self.bout = ElidedLabel("—")
        self.bout.setFont(data_font(9))
        set_text_role(self.bout, "caption")
        row.addSpacing(8)
        row.addWidget(self.bout, 1)
        self.video_on = _toggle("Video", "Draw the session's video", checked=True)
        self.poses_on = _toggle("Poses", "Draw the tracked keypoints", checked=True)
        self.trail_on = _toggle("Trail", "Draw the recent centroid track", checked=True)
        for toggle in (self.video_on, self.poses_on, self.trail_on):
            row.addWidget(toggle)
        # The rarer overlays are checkable entries under one button. The
        # attribute names are the old chips': QAction toggles the same way.
        self.overlays_btn = QToolButton()
        self.overlays_btn.setObjectName("OverlaysMenu")
        self.overlays_btn.setText("Overlays ▾")
        self.overlays_btn.setToolTip("Zones, arena, HUD, distances, pups, objects and the heatmap")
        self.overlays_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.overlays_menu = QMenu(self.overlays_btn)
        self.overlays_menu.setToolTipsVisible(True)
        self.overlays_btn.setMenu(self.overlays_menu)
        overlay = self._overlay
        self.zones_on = overlay("Zones", "Outline the loaded zones", True)
        self.arena_on = overlay(
            "Arena", "Outline the drawn arena floor and its exploration grid", True
        )
        self.hud_on = overlay("HUD", "Name the behaviour and active outputs on each frame", True)
        self.distances_on = overlay(
            "Distances", "Label keypoint pairs with their distance in video pixels", False
        )
        self.pups_on = overlay("Pups", "Draw the nest, each pup and the dam's nose line", True)
        self.objects_on = overlay(
            "Objects",
            "Draw what detection models tracked beside the animal (a shock grid, a lever)",
            True,
        )
        self.object_distance_on = overlay(
            "Object distance", "Line and distance from a body point to each object", True
        )
        self.heatmap_on = overlay("Heatmap", "Where the animal spent the selected range", False)
        self.overlays_menu.addSeparator()
        # Filled by the window each time they open: they list the session's keypoints.
        self.pairs_menu = self.overlays_menu.addMenu("Distance pairs")
        self.pairs_menu.setToolTipsVisible(True)
        self.point_menu = self.overlays_menu.addMenu("Measured from")
        self.point_menu.menuAction().setToolTip("The keypoints the heatmap and zones use")
        self.point_menu.setToolTipsVisible(True)
        # Filled by the window: the session's keypoints, and centre or edge.
        self.object_menu = self.overlays_menu.addMenu("Object distance from")
        self.object_menu.menuAction().setToolTip(
            "The body point object distances are measured from, and to the "
            "object's centre or its box's nearest edge"
        )
        row.addWidget(self.overlays_btn)
        self.rate = QLabel("1×")
        self.rate.setFont(data_font(9))
        set_text_role(self.rate, "muted")
        row.addSpacing(6)
        row.addWidget(self.rate)

    def _overlay(self, text: str, tip: str, checked: bool) -> QAction:
        action = self.overlays_menu.addAction(text)
        action.setCheckable(True)
        action.setChecked(checked)
        action.setToolTip(tip)
        return action

    def set_playing(self, playing: bool) -> None:
        """Show Pause while playing and Play otherwise, icon and word together."""
        # Dark on the accent-filled primary button.
        self.play.setIcon(lucide_icon("pause" if playing else "play", colors.CANVAS, 16))
        self.play.setText("Pause" if playing else "Play")
