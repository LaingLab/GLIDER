"""Qt-free recorded-video behavior classification (the apply path).

Runs a trained :class:`~glider.analysis.behavior.model.BehaviorModel` over a
recorded video to produce a per-frame behavior label series, an annotated
video, and an ethogram. Bouts / stats / transitions are derived by reusing
GLIDER's existing :mod:`glider.analysis.ethogram` primitives rather than a
duplicate implementation.

The engine (`LiveInferencePipeline`) is re-exported here. `ethogram_from_labels`
is thin glue over the existing ethogram primitives, and `classify()` is the
orchestration entry point that runs the pipeline headlessly over a recorded
video and writes bouts/stats/transitions next to the annotated video. The
processing engine is plain ``threading.Thread`` and all heavy deps (cv2 /
torch / ultralytics) are lazy-imported, so importing this package is cheap
and free of any Qt dependency.
"""

import csv
import logging
import warnings
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from glider.analysis.behavior.classify.pipeline import (
    LiveInferenceConfig,
    LiveInferencePipeline,
)
from glider.analysis.ethogram import (
    UNSCORED,
    compute_bouts,
    compute_intervals,
    compute_state_transitions,
)

logger = logging.getLogger(__name__)

#: How unscored time is named in stats.csv. A blank cell reads as a bug and
#: sorts like a behavior; this says what it is.
UNSCORED_LABEL = "(unscored)"


def _video_fps(video: Path | str) -> float | None:
    """Frame rate read from the container header, or None if unreadable."""
    from glider.vision.video_source import VideoFileSource

    source = VideoFileSource()
    if not source.load(video):
        return None
    try:
        # Not the source's 30 fps stand-in for a header with no rate: that is
        # a guess, and callers fall back to something better (or say so).
        fps = source.fps if source.fps_known else None
    finally:
        source.release()
    return fps if fps and fps > 0 else None


def _track_poses(config, pose_csv_out):
    """Keypoints for a speed-only run that has none on disk.

    The streaming pipeline is not an option here — it classifies every frame,
    and this mode has no classifier — so tracking happens as its own pass and
    the result is handed to the vectorised scorer in memory. It is still
    written out when the run asked for a pose CSV, both because the operator
    asked and because it turns the next run of this video into a replay.
    """
    from glider.vision.pose.core import infer_video
    from glider.vision.pose.dlc import to_dlc_csv

    pose = infer_video(
        config.yolo_model_path,
        config.source,
        config.keypoint_names,
        conf=config.conf_threshold,
        fps=config.fps_override,
        device=config.device,
        progress=False,
    )
    if pose_csv_out is not None:
        to_dlc_csv(pose, pose_csv_out)
    return pose


_MM_PER_CM = 10.0

# The speed axis tests ``speed < freeze`` and ``speed > dart``, so an infinity
# on either side is a threshold no measurement can satisfy — the way a run that
# scores only freezing turns darting off, without a mode flag threaded through
# every layer that touches a threshold.
_FREEZE_OFF = float("-inf")
_DART_OFF = float("inf")


def _reportable(value):
    """A threshold as JSON: the disabled sentinels record as ``null``."""
    import math

    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return value


def _pipeline_error(pipeline) -> str | None:
    """The first error a stage that feeds the classifier recorded, if any.

    These are the stages whose failure starves the classifier: frames stop,
    or poses stop, so the ethogram ends wherever they did. Extra frame
    consumers are left out; they hang off the side and cannot truncate it.
    """
    for name in ("producer", "tracker", "lane_worker"):
        err = getattr(getattr(pipeline, name, None), "error", None)
        if err:
            return err
    return None


def find_pose_csv(video: Path | str, search_dir: Path | str | None = None) -> Path | None:
    """The pose CSV belonging to *video*, if any.

    Thin re-export of :func:`glider.vision.pose.batch.find_pose_csv`, which
    lives next to the code that chooses the output names. Kept here because
    this name is part of the classify surface. ``search_dir`` defaults to the
    video's own directory.
    """
    from glider.vision.pose.batch import find_pose_csv as _find

    return _find(video, search_dir)


def _percentile_thresholds(
    video: Path | str, pose_csv: Path | str | None, freeze_pct: float, dart_pct: float
) -> tuple[float, float]:
    """Thresholds from this video's own speed distribution, in px/frame.

    Reuses the same causal speed the live detector computes, so the percentiles
    describe exactly the signal being thresholded. Needs a pose CSV — deriving
    it would mean a second full inference pass.
    """
    from glider.analysis.behavior.classify.speed_state import calibrate_speed_thresholds
    from glider.vision.pose.dlc import from_dlc_csv

    path = Path(pose_csv) if pose_csv is not None else find_pose_csv(video)
    if path is None or not path.exists():
        raise ValueError(
            "percentile thresholds need this video's pose CSV, and none was found "
            f"beside {Path(video).name}. Run Batch Pose Tracking first, or pass "
            "pose_csv explicitly."
        )
    pose = from_dlc_csv(path)
    return calibrate_speed_thresholds(pose.xy, freeze_pct=freeze_pct, dart_pct=dart_pct)


def _min_frames(seconds: float | None, fps: float | None, *, default: int) -> int:
    """Bout minimum in frames. Seconds are the operator-facing unit because a
    frame count means something different at 30 vs 60 fps."""
    if seconds is None:
        return default
    if not fps or fps <= 0:
        raise ValueError("minimum bout durations are in seconds and need the frame rate")
    return max(1, int(round(float(seconds) * float(fps))))


def resolve_speed_thresholds(
    video: Path | str,
    *,
    freeze_cm_s: float | None = None,
    dart_cm_s: float | None = None,
    freeze_mm_s: float | None = None,
    dart_mm_s: float | None = None,
    freeze_pct: float | None = None,
    dart_pct: float | None = None,
    pose_csv: Path | str | None = None,
    cohort_thresholds: Path | str | None = None,
    freeze_min_s: float | None = None,
    dart_min_s: float | None = None,
    calibration_master: Path | str | None = None,
    px_per_mm: float | None = None,
    fps: float | None = None,
    freeze_threshold: float | None = None,
    dart_threshold: float | None = None,
    score_freezing: bool = True,
    score_darting: bool = True,
) -> dict[str, object]:
    """Freeze/dart thresholds in px/frame, ready for :class:`LiveInferenceConfig`.

    Exactly one of three modes, never mixed:

    * **absolute** — ``freeze_cm_s`` / ``dart_cm_s`` (or ``_mm_s``). Comparable
      across sessions and rigs, and converted *exactly*: the live detector
      measures raw pixel displacement, so no body length is involved. Needs a
      scale, from ``px_per_mm`` or the Batch Pose Tracking master calibration
      file at ``calibration_master``, and a frame rate, from ``fps`` or the
      video itself.
    * **percentile** — ``freeze_pct`` / ``dart_pct`` of this video's own causal
      speed distribution, read from its pose CSV (found beside the video, or
      given as ``pose_csv``). Needs no calibration at all and self-adjusts per
      recording, but the thresholds then mean something different in each.
    * **native** — ``freeze_threshold`` / ``dart_threshold`` already in
      px/frame, passed straight through.

    ``freeze_min_s`` / ``dart_min_s`` set the minimum bout duration in seconds,
    converted to frames at the video's rate. Seconds rather than frames because
    a bout minimum is an ethological duration: 30 frames means one second at
    30 fps and half of one at 60.

    Returns ``{}`` when no thresholds were requested, leaving the speed axis
    off. Raises ValueError — rather than silently disabling the axis — when
    thresholds were asked for but cannot be honoured, because a silently
    missing freeze/dart column is worse than a failed run.

    ``score_freezing`` / ``score_darting`` choose which of the two the run is
    actually about. Both, by default: a threshold is normally required on each
    side, because one alone is more often a forgotten flag than a decision. A
    fear-conditioning session is the other case — it scores freezing, and there
    is no darting cut-off anyone could defend — so turning a side off here
    disables it explicitly, whatever the mode, and the caller supplies nothing
    for it. With both off there is no axis, and ``{}`` comes back.
    """
    from glider.analysis.behavior.units import load_px_per_mm, mm_per_s_to_px_per_frame

    # cm/s is the operator-facing unit; mm/s stays accepted for callers that
    # already speak it. Normalise to mm/s once, here.
    if freeze_cm_s is not None or dart_cm_s is not None:
        if freeze_mm_s is not None or dart_mm_s is not None:
            raise ValueError("give the absolute thresholds in cm/s or mm/s, not both")
        freeze_mm_s = None if freeze_cm_s is None else float(freeze_cm_s) * _MM_PER_CM
        dart_mm_s = None if dart_cm_s is None else float(dart_cm_s) * _MM_PER_CM

    if not score_freezing and not score_darting:
        return {}

    wants_abs = freeze_mm_s is not None or dart_mm_s is not None
    wants_pct = freeze_pct is not None or dart_pct is not None
    wants_px = freeze_threshold is not None or dart_threshold is not None
    wants_cohort = cohort_thresholds is not None

    chosen = [
        n
        for n, on in (
            ("absolute", wants_abs),
            ("percentile", wants_pct),
            ("cohort", wants_cohort),
            ("native", wants_px),
        )
        if on
    ]
    if len(chosen) > 1:
        raise ValueError(
            "choose one threshold mode: absolute (cm/s or mm/s), percentile, or "
            f"native px/frame — got {' + '.join(chosen)}"
        )
    if not chosen:
        return {}

    rate = fps if fps is not None else _video_fps(video)

    # Which arena gate the cut-offs were derived under, for the caller to
    # compare against the CSV it is about to score. Only the cohort mode can
    # carry one: absolute cut-offs are not derived from poses at all, and
    # percentile ones come from the very CSV being scored.
    gate_provenance: dict | None = None

    if wants_px:
        if (score_freezing and freeze_threshold is None) or (
            score_darting and dart_threshold is None
        ):
            raise ValueError(
                "the speed axis needs both freeze_threshold and dart_threshold; "
                "one alone would silently disable it"
            )
        freeze_px = float(freeze_threshold) if score_freezing else _FREEZE_OFF
        dart_px = float(dart_threshold) if score_darting else _DART_OFF

    elif wants_cohort:
        # One physical cut-off derived from the whole cohort, converted here
        # through THIS video's scale and rate. Per-video percentiles would
        # judge each animal against only itself, which is circular in a
        # treatment study.
        from glider.analysis.behavior.cohort_speed import CohortSpeedThresholds

        cohort = CohortSpeedThresholds.load(cohort_thresholds)
        gate_provenance = cohort.gate_provenance
        scale = px_per_mm if px_per_mm is not None else load_px_per_mm(calibration_master, video)
        freeze_px, dart_px = cohort.to_px_per_frame(px_per_mm=scale, fps=rate)
        # The file always carries both; the run may still be about one.
        freeze_px = freeze_px if score_freezing else _FREEZE_OFF
        dart_px = dart_px if score_darting else _DART_OFF

    elif wants_pct:
        if (score_freezing and freeze_pct is None) or (score_darting and dart_pct is None):
            raise ValueError(
                "the speed axis needs both freeze_pct and dart_pct; "
                "one alone would silently disable it"
            )
        if score_freezing and score_darting and float(freeze_pct) >= float(dart_pct):
            raise ValueError(f"freeze_pct ({freeze_pct}) must be below dart_pct ({dart_pct})")
        from glider.analysis.behavior.classify.speed_state import (
            DART_PCT_DEFAULT,
            FREEZE_PCT_DEFAULT,
        )

        # Percentiles describe this video's own distribution, so they need no
        # calibration and no frame rate. Both are evaluated in the one pass
        # over the speed trace even when the run is about one of them; the
        # other is then switched off rather than reported.
        freeze_px, dart_px = _percentile_thresholds(
            video,
            pose_csv,
            float(freeze_pct) if score_freezing else FREEZE_PCT_DEFAULT,
            float(dart_pct) if score_darting else DART_PCT_DEFAULT,
        )
        freeze_px = freeze_px if score_freezing else _FREEZE_OFF
        dart_px = dart_px if score_darting else _DART_OFF

    else:
        if (score_freezing and freeze_mm_s is None) or (score_darting and dart_mm_s is None):
            raise ValueError(
                "the speed axis needs both freeze and dart thresholds; "
                "one alone would silently disable it"
            )
        if score_freezing and score_darting and float(freeze_mm_s) >= float(dart_mm_s):
            raise ValueError(
                f"the freezing threshold ({freeze_mm_s / _MM_PER_CM:g} cm/s) must be "
                f"below the darting threshold ({dart_mm_s / _MM_PER_CM:g} cm/s)"
            )
        scale = px_per_mm if px_per_mm is not None else load_px_per_mm(calibration_master, video)
        if not scale or scale <= 0:
            raise ValueError(
                "absolute (cm/s) thresholds need a pixel scale: pass px_per_mm, or a "
                "calibration_master whose master file covers this video — or switch "
                "to percentile thresholds, which need no calibration"
            )
        if not rate or rate <= 0:
            raise ValueError(
                f"absolute thresholds need the frame rate, and it could not be read "
                f"from {video}; pass fps explicitly"
            )
        freeze_px = (
            mm_per_s_to_px_per_frame(freeze_mm_s, px_per_mm=scale, fps=rate)
            if score_freezing
            else _FREEZE_OFF
        )
        dart_px = (
            mm_per_s_to_px_per_frame(dart_mm_s, px_per_mm=scale, fps=rate)
            if score_darting
            else _DART_OFF
        )
        if freeze_px is None or dart_px is None:  # pragma: no cover - guarded above
            raise ValueError("could not convert the thresholds to pixels per frame")

    out: dict[str, object] = {"freeze_threshold": freeze_px, "dart_threshold": dart_px}
    if gate_provenance is not None:
        out["gate_provenance"] = gate_provenance
    if freeze_min_s is not None:
        out["freeze_min_frames"] = _min_frames(freeze_min_s, rate, default=30)
    if dart_min_s is not None:
        out["dart_min_frames"] = _min_frames(dart_min_s, rate, default=3)
    return out


def _refuse_gate_mismatch(pose_csv, cohort_gate) -> None:
    """Raise if a track and the cut-offs about to score it were gated differently.

    Gating deletes out-of-arena detections, so a gated track has a lower speed
    distribution than the same track ungated. Cohort cut-offs are percentiles
    of a pooled distribution, so applying ones derived under the other gate
    shifts every freeze and dart call — by an amount nothing in the output
    reports. A hard error is the only version of this that an operator finds.

    Both halves of "differently" count. The gated/ungated flag is the coarse
    one. The settings are the fine one, and they matter for the same reason:
    ``min_detected_fraction`` decides how much of the track survives, so two
    gates that disagree on it leave two different speed distributions behind.
    The documented workflow produces exactly that pool — derive the cohort with
    defaults, read the report, re-gate the known-bad sessions at
    ``min_detected_fraction=1.0`` — and comparing only the boolean would call
    it a match.

    Settings are compared only when both sides are gated: with nothing gated
    they describe nothing that happened to the data.
    """
    from glider.vision.arena_gate import settings_from_block
    from glider.vision.pose.dlc import read_pose_meta

    # ``or {}`` at both hops, matching the reads in cohort_speed.py: a sidecar
    # may spell the absent block out as ``"arena_gate": null``, and a default
    # argument does not fire for a key that is present and None.
    csv_gate = (read_pose_meta(pose_csv) or {}).get("arena_gate") or {}
    cohort_gate = cohort_gate or {}
    csv_gated = bool(csv_gate.get("gated"))
    cohort_gated = bool(cohort_gate.get("gated"))
    if csv_gated != cohort_gated:
        raise ValueError(
            f"{Path(pose_csv).name} is {'gated' if csv_gated else 'ungated'} but "
            f"these thresholds were derived from "
            f"{'gated' if cohort_gated else 'ungated'} poses. Re-derive the cohort "
            f"thresholds from the same data you are scoring."
        )
    if not csv_gated:
        return
    csv_settings = settings_from_block(csv_gate)
    cohort_settings = settings_from_block(cohort_gate)
    if csv_settings != cohort_settings:
        raise ValueError(
            f"{Path(pose_csv).name} was gated with {csv_settings} but these "
            f"thresholds were derived from poses gated with {cohort_settings}. "
            f"How much of a track survives the gate is what these settings "
            f"decide, so the two describe different speed distributions. "
            f"Re-derive the cohort thresholds from the same data you are scoring."
        )


@dataclass
class EthogramResult:
    """Output of :func:`ethogram_from_labels`."""

    ethogram: pd.DataFrame  # per-frame: frame, time_ms, name
    intervals: pd.DataFrame  # RLE runs: object_id, state, start_ms, end_ms, duration_ms
    bouts: dict[str, pd.Series]  # per-state bout-duration Series (compute_bouts return shape)
    transitions: pd.DataFrame  # from_state, to_state, count


def ethogram_from_labels(labels, fps: float) -> EthogramResult:
    """Per-frame behavior labels -> ethogram/intervals/bouts/transitions,
    reusing glider.analysis.ethogram (no duplicate bout/transition logic)."""
    frames = list(range(len(labels)))
    time_ms = [f / fps * 1000.0 for f in frames]
    etho = pd.DataFrame({"frame": frames, "time_ms": time_ms, "name": list(labels)})
    tracking = pd.DataFrame(
        {
            "object_id": 0,
            "behavioral_state": list(labels),
            "flow_elapsed_ms": time_ms,
        }
    )
    intervals = compute_intervals(tracking)
    bouts = compute_bouts(intervals)  # dict[state -> Series of durations]
    transitions = compute_state_transitions(intervals)
    return EthogramResult(ethogram=etho, intervals=intervals, bouts=bouts, transitions=transitions)


def classify(
    video,
    model_path,
    yolo_path,
    keypoint_names,
    output_dir,
    *,
    device=None,
    freeze_cm_s=None,
    dart_cm_s=None,
    freeze_mm_s=None,
    dart_mm_s=None,
    freeze_pct=None,
    dart_pct=None,
    score_freezing=True,
    score_darting=True,
    pose_csv=None,
    freeze_min_s=None,
    dart_min_s=None,
    calibration_master=None,
    px_per_mm=None,
    cohort_thresholds=None,
    write_annotated=False,
    write_pose_csv=True,
    pose_csv_in=None,
    reuse_existing_poses=False,
    pose_dir=None,
    min_bout_s=None,
    start_s=None,
    end_s=None,
    model=None,
    **opts,
) -> EthogramResult | dict[int, Path]:
    """Run the headless apply pipeline over a recorded video and write outputs.

    Drives :class:`LiveInferencePipeline` with ``display=False`` to produce
    an annotated mp4 and a per-frame ethogram CSV (written by
    ``BehaviorClassifier``/``SequenceClassifier`` as ``frame, behavior[,
    speed]`` rows, emitted at the configured ``predict_every`` cadence — not
    one row per raw video frame). We read that CSV back to recover the
    ordered label sequence (assumption: rows are appended in increasing
    frame order, which holds because the classifier thread processes frames
    sequentially), then hand the label list to :func:`ethogram_from_labels`
    using the *effective* per-label sample rate (``producer.fps /
    predict_every``) so the reconstructed interval timings line up with the
    real video clock.

    Writes ``bouts.csv``, ``stats.csv``, and ``transitions.csv`` into
    ``output_dir`` (created if missing), alongside the pipeline's own
    ``annotated.mp4`` / ``ethogram_raw.csv``. Returns the
    :class:`EthogramResult`.

    A **multi-animal** session (more than one pose CSV under
    :func:`~glider.vision.pose.batch.animals_dir`, found only when
    ``reuse_existing_poses`` is set -- fresh tracking here is always
    single-animal) takes a different path: there is no single pose CSV or
    ethogram for ``LiveInferenceConfig``/``batch_apply`` to work with, so
    this loops :func:`~glider.analysis.behavior.classify.batch.write_animal_ethograms`
    over every slot instead and returns ``{slot: ethogram_path}``. Per-animal
    bouts/stats/transitions are deferred (D2 spec §5), and an annotated video
    or a speed-only run (no model) are refused rather than silently scoring
    one animal or none.

    ``model`` accepts an already-loaded bundle. Scoring many videos in one
    process otherwise re-reads it per video, which is both slow (seconds each)
    and, for bundles carrying an unrebuildable umap index, a way to corrupt
    native memory by unpickling the same broken object repeatedly.

    Both model paths are optional, for two independent reasons:

    ``model_path=None`` (and no ``model``) is a **speed-only** run: freezing
    and darting scored from the speed trace, with no behaviour classifier
    involved. Fear-conditioning work that only wants immobility should not
    have to train a classifier first. It needs both speed thresholds, and it
    goes through the vectorised path, so an annotated video cannot be
    requested at the same time.

    ``yolo_path=None`` is valid whenever the poses already exist — supplied
    through ``pose_csv_in``, or found by ``reuse_existing_poses``/``pose_dir``.
    Tracking is the only thing the weights are for, and re-deriving keypoints
    that are already on disk is the most expensive way to reproduce a number.

    ``score_freezing`` / ``score_darting`` pick which halves of the speed axis
    this run is about; see :func:`resolve_speed_thresholds`.

    Extra ``LiveInferenceConfig`` knobs (e.g. ``conf_threshold``,
    ``smooth_window``, ``predict_every``, ``behavior_confidence_threshold``,
    ``fps_override``) can be passed through ``**opts``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Encoding an annotated MP4 costs more wall-clock than the inference on a
    # long recording, and it is a spot-checking aid rather than an analysis
    # artifact -- so it is opt-in.
    output_video = output_dir / "annotated.mp4" if write_annotated else None
    ethogram_csv = output_dir / "ethogram_raw.csv"
    # Named the way Batch Pose Tracking names its output, so the same
    # discovery and cohort tooling recognises it. The poses are computed
    # regardless; keeping them saves the whole pass next time.
    pose_csv_out = (
        output_dir / f"{Path(video).stem}DLC_{Path(yolo_path).stem}.csv"
        if write_pose_csv and yolo_path is not None
        else None
    )

    # No classifier means a speed-only run: freezing and darting off the speed
    # trace. Decided here because it changes what the run needs (thresholds,
    # not a bundle) and what it can produce (no annotated video, since the
    # renderer draws predicted labels).
    speed_only = model is None and model_path is None
    if speed_only and output_video is not None:
        raise ValueError(
            "an annotated video draws the classifier's labels, so it cannot be "
            "written by a speed-only run"
        )

    # Reuse poses rather than re-deriving them. Running the pose model again
    # to reproduce numbers Batch Pose Tracking already wrote is the single
    # biggest avoidable cost in an apply run. Resolved before anything
    # expensive starts, so a missing file fails immediately.
    # ``pose_dir`` lets one folder of pose CSVs serve a whole cohort. Batch
    # Pose Tracking writes them wherever the operator pointed it, which is
    # routinely not beside the videos, and copying 30 CSVs by hand to satisfy
    # a default is a chore that invites mistakes.
    if pose_csv_in is None and reuse_existing_poses:
        pose_csv_in = find_pose_csv(video, pose_dir)
    # A multi-animal session has no single file for `find_pose_csv` to
    # return (D2 spec §2.1) -- `find_pose_csvs` returning more than one path
    # is the only signal that one exists. Looked up only alongside the same
    # `reuse_existing_poses` gate `find_pose_csv` uses above: tracking fresh
    # keypoints in this function is always single-animal
    # (`LiveInferencePipeline` / `_track_poses`), so a multi-animal session
    # can only be *found* here, never produced.
    animal_csvs: list[Path] = []
    if pose_csv_in is None and reuse_existing_poses:
        from glider.vision.pose.batch import find_pose_csvs

        animal_csvs = find_pose_csvs(video, pose_dir)
    if pose_csv_in is not None:
        pose_csv_in = Path(pose_csv_in)
        if not pose_csv_in.exists():
            raise ValueError(f"pose CSV not found: {pose_csv_in}")
        # Nothing new was tracked, so there is nothing new to write.
        pose_csv_out = None
    elif animal_csvs:
        # Every slot's poses already exist under animals_dir(); nothing new
        # to track and nothing to write back either.
        pose_csv_out = None
    elif yolo_path is None:
        # The weights track keypoints and nothing else. Without them and
        # without poses there is no source of coordinates at all.
        raise ValueError(
            f"no poses for {Path(video).name}: pass pose weights to track them, "
            "or a pose CSV (pose_csv_in / pose_dir) to score the ones you have"
        )

    # A pixel scale is worth having even when the thresholds did not need one:
    # percentile mode derives its cut-offs from the video's own distribution,
    # but the operator still wants the ethogram's speed in real units.
    from glider.analysis.behavior.units import load_px_per_mm

    scale = px_per_mm if px_per_mm is not None else load_px_per_mm(calibration_master, video)
    rate = opts.get("fps_override") or _video_fps(video)
    if scale and scale > 0 and rate and rate > 0:
        # px/frame -> px/s -> mm/s -> cm/s, folded into one factor.
        opts.setdefault("cm_s_per_px_frame", rate / scale / 10.0)

    # Resolved before the pipeline starts so a bad threshold or a missing
    # calibration fails immediately, not after a full pass of inference.
    opts.update(
        resolve_speed_thresholds(
            video,
            freeze_cm_s=freeze_cm_s,
            dart_cm_s=dart_cm_s,
            freeze_mm_s=freeze_mm_s,
            dart_mm_s=dart_mm_s,
            freeze_pct=freeze_pct,
            dart_pct=dart_pct,
            pose_csv=pose_csv,
            cohort_thresholds=cohort_thresholds,
            freeze_min_s=freeze_min_s,
            dart_min_s=dart_min_s,
            calibration_master=calibration_master,
            px_per_mm=px_per_mm,
            fps=opts.get("fps_override"),
            freeze_threshold=opts.pop("freeze_threshold", None),
            dart_threshold=opts.pop("dart_threshold", None),
            score_freezing=score_freezing,
            score_darting=score_darting,
        )
    )
    # Before the batch/stream fork, because batch_apply declines two paths that
    # still read this CSV: an annotated output video, and a CNN sequence model.
    # Both fall through to LiveInferencePipeline, whose _make_tracker reads
    # config.pose_csv_in through PoseReplay -- so a check sited inside
    # batch_apply would let exactly those two score gated data against ungated
    # thresholds, silently, which is what this exists to stop.
    #
    # Only against cohort thresholds. Absolute cm/s cut-offs are not derived
    # from poses at all, and percentile ones come from the very CSV being
    # scored, so neither can disagree with it -- and since the post-hoc gating
    # pass rewrites every tracked session in a folder, checking those paths
    # would break every non-cohort scoring run.
    #
    # And only when the speed axis is on at all. With both sides off,
    # resolve_speed_thresholds returns {} before it opens the cohort file, so
    # no cut-off derived under any gate reaches this run -- but the absent
    # provenance reads as "ungated", which refused every gated CSV over
    # thresholds that were never used.
    # A multi-animal session has no `pose_csv_in`, but every slot came from
    # the same `run_batch` call and therefore the same gate, so checking the
    # first slot's provenance covers all of them.
    gate_check_csv = (
        pose_csv_in if pose_csv_in is not None else (animal_csvs[0] if animal_csvs else None)
    )
    if (
        gate_check_csv is not None
        and cohort_thresholds is not None
        and (score_freezing or score_darting)
    ):
        _refuse_gate_mismatch(gate_check_csv, opts.get("gate_provenance"))
    if speed_only and opts.get("freeze_threshold") is None:
        # Checked before anything expensive: with no classifier and no
        # thresholds there is nothing left to score, and finding that out
        # after a pass of pose tracking would be a waste of an hour.
        raise ValueError(
            "a speed-only run scores freezing and darting, so it needs a "
            "freezing or a darting threshold"
        )

    config = LiveInferenceConfig(
        source=str(video),
        keypoint_names=list(keypoint_names),
        yolo_model_path=yolo_path,
        behavior_model_path=model_path,
        display=False,
        output_video=output_video,
        ethogram_csv=ethogram_csv,
        pose_csv_out=pose_csv_out,
        pose_csv_in=pose_csv_in,
        device=device,
        **opts,
    )
    # With the poses already tracked and no annotated video to render, every
    # frame is known up front and there is nothing to stream. Scoring the
    # session in one vectorised pass is ~700x faster than pushing it through
    # the realtime threads, and it computes `body_angular_velocity` over the
    # whole session the way training does -- the five-frame streaming window
    # cannot, because angle unwrapping is cumulative, not a local stencil.
    # Analyzing a stretch of each recording — a drug window, the minutes after
    # a stimulus — rather than the whole thing. Resolved against this video's
    # own rate, so one setting means the same clock time on a 30 fps and a
    # 60 fps recording.
    frame_range = _frame_range(start_s, end_s, rate, Path(video).name)

    if animal_csvs:
        # The multi-animal door (D2 spec §5.4): classify_pose_tracks /
        # write_animal_ethograms already do the scoring -- exported, tested,
        # and unreachable until this branch. LiveInferenceConfig and
        # batch_apply are both built around one pose CSV and one ethogram
        # file, neither of which exists for a multi-animal session, so this
        # reads the per-animal CSVs into one PoseTracks and writes one
        # ethogram per slot instead of joining the single-animal dispatch
        # below.
        if speed_only:
            # classify_pose_tracks has no speed-only mode -- it always scores
            # with a model -- so there is nothing correct this run could
            # fall back to; the streaming pipeline is single-animal.
            raise NotImplementedError(
                "speed-only scoring is not implemented per animal yet; pass "
                "a trained model, or score one animal's pose CSV at a time "
                "with pose_csv_in"
            )
        if output_video is not None:
            raise ValueError(
                "an annotated video is not supported for a multi-animal "
                "session; unset write_annotated"
            )
        from glider.analysis.behavior.classify import batch as _batch
        from glider.analysis.behavior.classify.pipeline import _load_behavior_model
        from glider.vision.pose.dlc import from_dlc_csv
        from glider.vision.pose.tracks import PoseTracks

        if model is None:
            model = _load_behavior_model(model_path)
        if not all(hasattr(model, a) for a in ("spec", "window", "stats", "feature_names")):
            # classify_pose_tracks only knows the tabular scoring path
            # (batch.classify_pose_data) -- there is no per-animal streaming
            # pipeline to decline into the way batch_apply's single-animal
            # check does, so a CNN sequence model has nothing correct to run
            # here and must be refused before derive_stream_columns crashes
            # on the missing `stats` attribute.
            raise NotImplementedError(
                "a CNN sequence model is not supported for a multi-animal "
                "session yet; score one animal's pose CSV at a time with "
                "pose_csv_in instead"
            )
        # Every per-animal file was written from one shared video fps
        # (`_process_multi` passes the same `tracks.fps` to every slot), so
        # any one of them names it -- the same reasoning
        # `gui/pose_batch/export_actions.py` uses to rebuild a `PoseTracks`
        # from these files.
        slots = {int(p.stem.removeprefix("animal")): from_dlc_csv(p) for p in animal_csvs}
        tracks = PoseTracks(tracks=slots, fps=slots[min(slots)].fps)
        speed_axis = config.freeze_threshold is not None and config.dart_threshold is not None
        # write_animal_ethograms only uses this to name the directory (see
        # animals_dir): it wants the never-written "primary" path back, not
        # a per-animal file -- inverting the `<stem>_animals` naming.
        animal_dir = animal_csvs[0].parent
        primary = animal_dir.with_name(animal_dir.name.removesuffix("_animals") + ".csv")
        paths = _batch.write_animal_ethograms(
            primary,
            tracks,
            model,
            speed_axis=speed_axis,
            cm_s_per_px_frame=config.cm_s_per_px_frame,
            predict_every=config.predict_every,
            confidence_threshold=config.behavior_confidence_threshold,
            class_thresholds=config.behavior_class_thresholds,
            smooth_window=config.smooth_window,
            offline_smooth_window=config.offline_smooth_window,
            freeze_threshold=config.freeze_threshold,
            dart_threshold=config.dart_threshold,
            freeze_min_frames=config.freeze_min_frames,
            dart_min_frames=config.dart_min_frames,
            frame_range=frame_range,
            # A motion-feature model differences this video around each
            # animal in turn; every other model ignores it.
            video=video,
        )
        _write_run_manifest(
            output_dir,
            video=video,
            pose_csvs=[str(p) for p in animal_csvs],
            ethograms={str(slot): str(p) for slot, p in paths.items()},
            model_path=model_path,
            yolo_path=yolo_path,
            keypoint_names=keypoint_names,
            fps=tracks.fps,
            predict_every=config.predict_every,
            smooth_window=config.smooth_window,
            min_bout_s=min_bout_s,
            freeze_threshold=_reportable(config.freeze_threshold),
            dart_threshold=_reportable(config.dart_threshold),
            cm_s_per_px_frame=config.cm_s_per_px_frame,
            px_per_mm=scale,
            used_batch=True,
            speed_only=False,
        )
        # The manifest above lands in `output_dir`, but the ethograms
        # `SessionView` will actually be opened against live in `animal_dir`
        # (`session_view.py` reads `read_run_manifest(ethogram_csv.parent)`),
        # which is not `output_dir` for a multi-animal session. Without a
        # second copy there, opening `animal0_ethogram.csv` in Session Review
        # silently loses the applied freeze/dart thresholds, the recorded
        # `px_per_mm`, and the video association -- it still renders labels
        # and poses, so the loss is quiet. Same payload, same best-effort
        # semantics, just written where the reader actually looks.
        if animal_dir != output_dir:
            _write_run_manifest(
                animal_dir,
                video=video,
                pose_csvs=[str(p) for p in animal_csvs],
                ethograms={str(slot): str(p) for slot, p in paths.items()},
                model_path=model_path,
                yolo_path=yolo_path,
                keypoint_names=keypoint_names,
                fps=tracks.fps,
                predict_every=config.predict_every,
                smooth_window=config.smooth_window,
                min_bout_s=min_bout_s,
                freeze_threshold=_reportable(config.freeze_threshold),
                dart_threshold=_reportable(config.dart_threshold),
                cm_s_per_px_frame=config.cm_s_per_px_frame,
                px_per_mm=scale,
                used_batch=True,
                speed_only=False,
            )
        # No single EthogramResult exists for N animals -- per-animal bouts,
        # stats and transitions are exactly the reporting polish D2 spec §5
        # defers (run_report gains no per-animal sections either). What is
        # returned is where each animal's ethogram landed.
        return paths

    # Everything below reads "did an ethogram appear" as "the run produced
    # one". A file left by an earlier run into the same folder would answer
    # yes for a run that failed before writing a row, and the old run's labels
    # would be reported as this one's.
    ethogram_csv.unlink(missing_ok=True)

    pipeline = None
    used_batch = False
    if speed_only:
        from glider.analysis.behavior.classify import batch as _batch

        # A speed-only run still needs coordinates. With none on disk the
        # weights track them here, in one pass, and the result goes straight
        # into the vectorised scorer — the streaming pipeline can't serve this
        # mode at all, since every one of its frames goes to a classifier.
        pose = None if pose_csv_in is not None else _track_poses(config, pose_csv_out)
        used_batch = _batch.batch_apply(
            config, ethogram_csv, None, frame_range=frame_range, pose=pose
        )
    elif pose_csv_in is not None and output_video is None:
        from glider.analysis.behavior.classify import batch as _batch
        from glider.analysis.behavior.classify.pipeline import _load_behavior_model

        if model is None:
            model = _load_behavior_model(model_path)
        used_batch = _batch.batch_apply(config, ethogram_csv, model, frame_range=frame_range)
    if not used_batch:
        # Hand over the bundle only if we already loaded it: unpickling some
        # bundles twice in one process corrupts native memory.
        handover = {"model": model} if model is not None else {}
        pipeline = LiveInferencePipeline(config, **handover)
        pipeline.run()
        # A stage that fails mid-stream ends the run early but the classifier
        # still flushes what it had, so the ethogram exists and looks complete.
        # Checked before the file is, or a truncated run is reported as success.
        err = _pipeline_error(pipeline)
        if err:
            raise RuntimeError(f"classify(): the pipeline failed: {err}")
        if (
            config.freeze_threshold is not None
            and config.dart_threshold is not None
            and ethogram_csv.exists()
        ):
            poses_on_disk = pose_csv_in or (
                pose_csv_out if pose_csv_out is not None and pose_csv_out.exists() else None
            )
            _relabel_speed_axis_offline(ethogram_csv, poses_on_disk, config)

    # The classifier threads only write the ethogram CSV once at least one
    # prediction has been buffered. A too-short clip (never fills the feature
    # history) therefore leaves no file. Stage errors were raised above, so
    # treat it as an empty run and callers still get a valid (empty)
    # EthogramResult instead of an opaque FileNotFoundError.
    if ethogram_csv.exists():
        with ethogram_csv.open(newline="") as f:
            rows_in = list(csv.DictReader(f))
        if frame_range is not None and not used_batch:
            # The streaming path scored the whole video — it has to, since the
            # annotated frames come off the same queue — so the window is
            # applied to what it wrote. Same rows either way; only the batch
            # path also saves the work.
            rows_in = _rows_in_range(rows_in, frame_range)
            _rewrite_ethogram(ethogram_csv, rows_in)
        labels = [row["behavior"] for row in rows_in]
    else:
        labels = []

    video_fps = (
        getattr(getattr(pipeline, "producer", None), "fps", None) or config.fps_override or rate
    )
    if not video_fps:
        # Every duration below is frames divided by this. The batch path never
        # opens the video, so an unreadable header only surfaces here — as an
        # arithmetic error on None, unless it is named.
        raise RuntimeError(
            f"could not read the frame rate of {Path(video).name}, so no duration "
            "in the ethogram would mean anything; pass fps_override"
        )
    predict_every = max(1, int(config.predict_every))
    effective_fps = video_fps / predict_every

    result = ethogram_from_labels(labels, fps=effective_fps)

    # bouts.csv: one row per bout (state, duration_s). Unscored frames are the
    # absence of a label, not a behavior, so they get no bouts — otherwise
    # "how long is a grooming bout" is answered partly by tracking dropout.
    #
    # min_bout_s drops bouts below an ethological floor. It filters the
    # summaries only: ethogram_raw.csv keeps every frame as classified, so
    # the decision stays visible and reversible rather than baked into the
    # one artifact everything else is derived from.
    floor_ms = float(min_bout_s) * 1000.0 if min_bout_s else 0.0
    bout_rows = [
        {"state": state, "duration_s": duration_ms / 1000.0}
        for state, series in result.bouts.items()
        if state != UNSCORED
        for duration_ms in series
        if duration_ms >= floor_ms
    ]
    pd.DataFrame(bout_rows, columns=["state", "duration_s"]).to_csv(
        output_dir / "bouts.csv", index=False
    )

    # stats.csv: per-state summary. Unscored time is still reported, under an
    # explicit name rather than a blank one, so the fractions account for the
    # whole session and coverage is visible instead of implied.
    total_session_s = len(labels) / effective_fps if effective_fps else 0.0
    stats_rows = []
    for state, series in result.bouts.items():
        if floor_ms and state != UNSCORED:
            series = series[series >= floor_ms]
        if series.empty:
            continue
        total_s = series.sum() / 1000.0
        stats_rows.append(
            {
                "state": UNSCORED_LABEL if state == UNSCORED else state,
                "n_bouts": len(series),
                "total_s": total_s,
                "fraction": total_s / total_session_s if total_session_s else 0.0,
                "mean_s": series.mean() / 1000.0,
                "median_s": series.median() / 1000.0,
            }
        )
    pd.DataFrame(
        stats_rows, columns=["state", "n_bouts", "total_s", "fraction", "mean_s", "median_s"]
    ).to_csv(output_dir / "stats.csv", index=False)

    result.transitions.to_csv(output_dir / "transitions.csv", index=False)

    # No separate speed summary: freezing and darting are states of `behavior`
    # now, so bouts.csv and stats.csv already carry their bouts, totals and
    # fractions alongside every other behaviour. A second pair of files saying
    # the same thing is a second answer to a question that has one.

    # run.json: what produced these files. Written last, so it only appears
    # beside a complete set of outputs.
    #
    # The pose CSV is the load-bearing entry. Reusing existing poses means
    # nothing is copied into the output folder — right, since the CSV is tens
    # of megabytes — but it also left the session review window with nothing
    # to find, because it only ever looked beside the ethogram. Recording the
    # path is cheaper than a copy and says more.
    _write_run_manifest(
        output_dir,
        video=video,
        pose_csv=pose_csv_in,
        model_path=model_path,
        yolo_path=yolo_path,
        keypoint_names=keypoint_names,
        fps=video_fps,
        predict_every=predict_every,
        smooth_window=config.smooth_window,
        min_bout_s=min_bout_s,
        freeze_threshold=_reportable(config.freeze_threshold),
        dart_threshold=_reportable(config.dart_threshold),
        cm_s_per_px_frame=config.cm_s_per_px_frame,
        px_per_mm=scale,
        used_batch=used_batch,
        speed_only=speed_only,
    )

    return result


def classify_session(
    session, model_path, yolo_path, keypoint_names, **opts
) -> EthogramResult | dict[int, Path]:
    """Run :func:`classify` over a :class:`~glider.core.session.Session`.

    The recording, the pose track and the output folder all come from one
    object, so they cannot be pointed at three different sessions - and, more
    to the point, the pose CSV cannot be named without its sidecar coming with
    it. Passing them separately is how an ``exp-7`` CSV came to be scored
    against metadata parked in another folder, which left eleven recordings
    with no speed axis and nothing to say so.

    Every :func:`classify` keyword still works and takes precedence, so this is
    a shorter way to spell a correct call rather than a different pipeline.
    """
    video = session.video
    if video is None:
        raise FileNotFoundError(f"no recording found for session {session.session_id!r}")

    opts.setdefault("output_dir", session.folder / "analysis")
    # Only offer the existing pose track: naming one that is not there would
    # fail the run, and a session that has not been tracked yet should simply
    # be tracked as part of this one.
    pose_csv = session.pose_csv
    if pose_csv is not None:
        opts.setdefault("pose_csv_in", pose_csv)
        # The poses are already on disk; writing a second copy beside the
        # outputs would leave two tracks for one session and no record of
        # which produced the numbers.
        opts.setdefault("write_pose_csv", False)

    return classify(video, model_path, yolo_path, keypoint_names, **opts)


def _frame_range(
    start_s: float | None, end_s: float | None, fps: float | None, name: str
) -> tuple[int, int] | None:
    """``(first_frame, last_frame)`` inclusive for a time window, or None.

    Seconds rather than frames because a window is a fact about the
    experiment, not about the recording: "minutes two to seven" means the
    same stretch of an animal's session whether it was filmed at 30 or 60 fps.
    """
    if start_s is None and end_s is None:
        return None
    if not fps or fps <= 0:
        raise ValueError(
            f"a time range is in seconds and needs the frame rate, which could "
            f"not be read from {name}; pass fps_override"
        )
    first = int(round(float(start_s or 0.0) * fps))
    last = int(round(float(end_s) * fps)) - 1 if end_s is not None else 2**31
    if last < first:
        raise ValueError(
            f"the analysis window ends before it starts: "
            f"{float(start_s or 0.0):g} s to {float(end_s):g} s"
        )
    return max(0, first), last


def _rows_in_range(rows: list[dict], frame_range: tuple[int, int]) -> list[dict]:
    """Ethogram rows whose frame falls inside an inclusive window."""
    first, last = frame_range
    kept = []
    for row in rows:
        try:
            frame = int(row.get("frame", -1))
        except (TypeError, ValueError):
            continue
        if first <= frame <= last:
            kept.append(row)
    return kept


def _relabel_speed_axis_offline(ethogram_csv: Path, pose_csv: Path | None, config) -> None:
    """Give a streamed ethogram the batch path's whole-run freeze/dart labels.

    The live detector labels a bout only from its ``min_frames``-th frame, so
    a streamed run (e.g. ``write_annotated=True``) reported ~``min_frames-1``
    fewer frames per freeze than the batch path on the same poses. The
    offline labelling is a superset of the streamed one on the same speed
    signal, so relabelling only turns posture rows into speed rows and never
    needs the postural label the stream overwrote. Without poses on disk it
    cannot be done, which is warned rather than left to show up in stats.csv.
    """
    from glider.analysis.behavior.classify import batch as _batch
    from glider.vision.pose.dlc import from_dlc_csv

    if pose_csv is None:
        warnings.warn(
            "this run streamed its ethogram and kept no pose CSV, so freeze/dart "
            "bouts lack their first min_frames-1 frames (the live confirmation "
            "delay) and are shorter than a batch run would report. Write the "
            "pose CSV or skip the annotated video to get whole bouts.",
            stacklevel=3,
        )
        return
    with ethogram_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    pose = from_dlc_csv(Path(pose_csv))
    labels, _values = _batch._speed_axis(
        pose.xy,
        config.freeze_threshold,
        config.dart_threshold,
        config.freeze_min_frames,
        config.dart_min_frames,
    )
    for row in rows:
        try:
            frame = int(row["frame"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= frame < len(labels) and labels[frame]:
            row["behavior"] = labels[frame]
    _rewrite_ethogram(ethogram_csv, rows)


def _rewrite_ethogram(path: Path, rows: list[dict]) -> None:
    """Replace an ethogram with a subset of its own rows, header intact."""
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_run_manifest(output_dir: Path, **fields) -> Path | None:
    """Record how these outputs were produced, beside them.

    Best-effort: an unwritable manifest must not fail a finished run, and
    every reader treats it as optional.
    """
    import json

    payload = {"schema_version": 1}
    for key, value in fields.items():
        payload[key] = str(value) if isinstance(value, Path) else value
    path = output_dir / "run.json"
    try:
        path.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    except OSError as e:  # pragma: no cover - depends on filesystem state
        logger.info("could not write %s: %s", path, e)
        return None
    return path


def read_run_manifest(output_dir: Path | str) -> dict | None:
    """The ``run.json`` beside a set of outputs, or None if absent/unusable."""
    import json

    try:
        data = json.loads((Path(output_dir) / "run.json").read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


__all__ = [
    "LiveInferenceConfig",
    "LiveInferencePipeline",
    "EthogramResult",
    "ethogram_from_labels",
    "classify",
    "classify_session",
]
