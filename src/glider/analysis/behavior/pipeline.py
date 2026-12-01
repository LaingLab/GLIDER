"""End-to-end training orchestration.

Usage::

    result = train_model(
        sessions=[(Path("session_001_DLC.csv"), Path("session_001_annotations.csv"))],
        spec=FeatureSpec(body_axis=(0, 6)),
        window=30,
        fps=30.0,
    )
    result.model.save("behavior_model.pkl")
    print(result.summary)

What ``train_model`` does, in order:

1. For each session: load the pose CSV, compute per-frame features,
   apply ``window``-frame pandas rolling stats, build the per-frame
   label series from the annotation zones.
2. Concatenate the per-session windowed DataFrames + label series.
3. Drop rows that are unannotated, ambiguous (multi-behavior overlap),
   or contain NaN in any feature column (typically the first
   ``window-1`` rows of each session, where the rolling stat is
   undefined).
4. Optional train/test split for reporting.
5. Fit a ``RandomForestClassifier`` on the training portion.
6. Roll the result into a :class:`BehaviorModel` along with a
   diagnostic ``summary`` dict.

The function does **not** save to disk — the caller decides where to
write the bundle. This keeps the function easy to call from tests and
the live-inference CLI without side effects.
"""

from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from glider.analysis.behavior.hybrid import HybridModel
    from glider.analysis.behavior.image_lane import ImageLaneArtifact, ImageLaneConfig
    from glider.vision.pose.core import PoseData

from glider.analysis.behavior.annotations import AnnotationStore
from glider.analysis.behavior.benchmarks.metrics import macro_frame_f1
from glider.analysis.behavior.features import FeatureSpec, compute_features
from glider.analysis.behavior.image_lane import required_columns, resolve_config
from glider.analysis.behavior.labels import (
    AMBIGUOUS,
    build_label_and_group_series,
    split_label_counts,
)
from glider.analysis.behavior.model import BehaviorModel, capture_library_versions
from glider.analysis.behavior.trajectory import apply_trajectory_rolling
from glider.analysis.behavior.windowing import (
    DEFAULT_STATS,
    apply_rolling,
    apply_spectral_rolling,
)
from glider.vision.pose.batch import _animal_csvs
from glider.vision.pose.dlc import DEFAULT_FPS, fps_for_csv, from_dlc_csv

SessionPair = tuple[Path, Path]

#: Frame rates within this relative distance are treated as one recording rate.
#:
#: Container timestamps wobble: sidecars written off a single camera in one
#: session read 29.979620, 30.000000 and 30.000727 -- a 0.07% spread, which
#: over an 8-frame window is 0.19 ms. 29.97 against 30.0 is a naming
#: convention rather than a rate. Neither is expressible by a rolling window
#: measured in whole frames, and refusing them blocks training on a cohort
#: that is in fact uniform.
#:
#: The differences worth refusing are far away: 25 vs 30 is 20% and 30 vs 60
#: is 100%, so 2% leaves a wide gap on both sides.
FPS_REL_TOLERANCE = 0.02

#: A class with fewer scored frames than this is reported but kept out of the
#: macro average. Cross-validation showed why: a behaviour present in 4 of 34
#: sessions scored 0.0 in the folds that held none of it and pulled the mean
#: down by 0.06, measuring fold composition rather than the model. Shared by
#: cross-validation and :mod:`~glider.analysis.behavior.evaluation` so both
#: macro averages mean the same thing.
DEFAULT_SUPPORT_FLOOR = 100


def resolve_sessions_fps(
    sessions: list[SessionPair],
    fps: float | None,
    *,
    holdout_sessions: list[SessionPair] | None = None,
) -> float:
    """The frame rate these sessions' pose CSVs should be read at.

    An explicit *fps* always wins. Otherwise the rate comes from the sidecars
    the pose writer left beside each CSV, because every windowed feature is
    specified in seconds: reading 60 fps pose data as 30 silently computes
    every rolling window over half the intended span, and nothing downstream
    can detect that it happened.

    Sessions have to agree. Mixing rates would give one rolling window two
    different meanings inside a single model, which is a recording problem
    for the caller to resolve rather than something to quietly average.
    """
    if fps is not None:
        return float(fps)

    rates: list[tuple[float, str]] = []
    for pose_csv, _ann_csv in list(sessions) + list(holdout_sessions or []):
        rate = fps_for_csv(Path(pose_csv))
        if rate is not None:
            rates.append((float(rate), Path(pose_csv).name))

    if not rates:
        warnings.warn(
            f"no frame rate recorded beside these pose CSVs; assuming "
            f"{DEFAULT_FPS} fps. Re-run Batch Pose Tracking to record the "
            f"real rate, or pass fps= explicitly. Every window length in the "
            f"model is in seconds, so a wrong rate rescales all of them.",
            stacklevel=2,
        )
        return DEFAULT_FPS

    # Group rates that are the same recording rate wearing different decimals,
    # then refuse only if genuinely distinct rates remain. Sorted ascending, so
    # each group is measured from its own smallest member and cannot drift.
    rates.sort()
    groups: list[list[tuple[float, str]]] = [[rates[0]]]
    for rate, name in rates[1:]:
        floor = groups[-1][0][0]
        if rate - floor <= floor * FPS_REL_TOLERANCE:
            groups[-1].append((rate, name))
        else:
            groups.append([(rate, name)])

    if len(groups) > 1:
        detail = "; ".join(
            f"{sum(r for r, _n in group) / len(group):.4g} fps: "
            f"{', '.join(sorted(n for _r, n in group))}"
            for group in groups
        )
        raise ValueError(
            f"these sessions were recorded at different frame rates ({detail}). "
            f"A rolling window would mean a different duration in each one. "
            f"Train them as separate models, or pass fps= to force one rate."
        )

    # One rate, possibly spelled several ways. The mean is within the tolerance
    # of every member by construction, so no session is read at a rate it was
    # not recorded at to any degree a window could notice.
    return sum(r for r, _n in groups[0]) / len(groups[0])


@dataclass
class TrainResult:
    """Bundle returned by :func:`train_model` — model + diagnostics."""

    model: BehaviorModel
    summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class HybridTrainResult:
    """Bundle returned by :func:`train_hybrid_model`.

    ``model`` is the shipped :class:`~glider.analysis.behavior.hybrid.HybridModel`
    (final base refit on all kept rows, blended at the tuned ``lam``).
    ``per_lambda_f1`` maps each grid λ to its validation macro-F1;
    ``base_val_f1`` is the base model's (λ=0) validation macro-F1.
    """

    model: HybridModel  # imported under TYPE_CHECKING to avoid an import cycle
    lam: float
    per_lambda_f1: dict[float, float]
    n_val: int
    base_val_f1: float


@dataclass(frozen=True)
class LgbmReg:
    """LightGBM regularization knobs. Ignored by the RandomForest backend.

    Defaults are mildly regularized relative to stock LightGBM
    (``min_child_samples`` 20→50, row/column subsampling 1.0→0.8,
    ``reg_lambda`` 0→1) to pull the model off the 100%-train-accuracy
    memorization regime and improve cross-session generalization. Loosen
    or tighten per-knob to trade train fit against generalization.
    """

    num_leaves: int = 31
    min_child_samples: int = 50
    feature_fraction: float = 0.8
    bagging_fraction: float = 0.8
    reg_lambda: float = 1.0
    # Capacity limiters. Defaults are LightGBM stock so existing models
    # reproduce; lower learning_rate / cap max_depth / raise min_split_gain
    # to pull the model off the 100%-train-accuracy memorization regime.
    learning_rate: float = 0.1
    max_depth: int = -1
    min_split_gain: float = 0.0


def train_model(
    sessions: list[SessionPair],
    *,
    spec: FeatureSpec | None = None,
    window: int = 30,
    stats: tuple[str, ...] = DEFAULT_STATS,
    fps: float | None = None,
    n_estimators: int = 200,
    random_state: int = 42,
    test_split: float = 0.0,
    class_weight: str | None = None,
    include_background: bool = False,
    background_class_name: str = "background",
    background_subsample_ratio: float = 5.0,
    holdout_sessions: list[SessionPair] | None = None,
    classifier_type: str = "lightgbm",
    mirror_augment: bool = False,
    merge_map: dict[str, str] | None = None,
    exclude: set[str] | None = None,
    lgbm_reg: LgbmReg | None = None,
    embedding: str = "none",
    freq_features: bool = False,
    traj_features: bool = False,
    motion_features: bool = False,
    individuals: list[int | None] | None = None,
    holdout_individuals: list[int | None] | None = None,
    image_lane=None,
) -> TrainResult:
    """Fit a behavior classifier from one or more (pose, annotations) pairs.

    Parameters
    ----------
    sessions
        ``[(pose_csv_path, annotations_csv_path), ...]``. Each pose CSV
        must be DLC-formatted; each annotations CSV must be in the
        format the annotator writes.
    spec
        Feature extractor knobs. Defaults to a sensible
        :class:`FeatureSpec` (body axis = first ↔ last keypoint, all
        pairwise distances normalized).
    window
        Rolling-stat window length in frames. 30 frames @ 30 fps = 1 s.
    stats
        Rolling aggregations. Defaults to mean / std / max per the
        project plan.
    fps
        Recording frame rate, used to load the pose CSVs and recorded
        in the model bundle.
    n_estimators
        Forwarded to ``RandomForestClassifier``.
    random_state
        Forwarded to ``RandomForestClassifier`` AND used for the
        train/test split.
    test_split
        Fraction of samples to hold out for the test-accuracy report.
        ``0.0`` (default) = train on everything, no test split.
    class_weight
        Forwarded to ``RandomForestClassifier``. ``None`` (default) or
        ``"balanced"``.
    include_background
        When True, frames that aren't covered by any annotation zone
        are relabelled to ``background_class_name`` and used as
        training data instead of being dropped. This lets the live
        model emit ``background`` for "nothing of interest" instead of
        force-classifying every frame into one of the named behaviors.
        Pair with ``class_weight="balanced"`` if you don't want
        background (typically the most-frequent class) to swamp the
        annotated behaviors.
    background_class_name
        Label used when ``include_background`` is True. Defaults to
        ``"background"``.
    background_subsample_ratio
        When ``include_background`` is True, cap the background class
        at this many times the size of the largest non-background
        class. The default of 5.0 means background can be at most 5×
        the most-common annotated behavior — enough to teach the model
        what "no behavior" looks like without burying the named
        classes. Set to ``0`` to disable subsampling and keep every
        background frame (legacy behaviour; usually a bad idea on
        long videos where background outweighs labels 100:1).
    holdout_sessions
        Optional list of ``(pose_csv, annotations_csv)`` pairs to use
        as a held-out **test** set — disjoint from ``sessions``. This
        is the gold-standard generalization metric: train on session A,
        test on session B (a different mouse / day). When supplied,
        ``test_split`` is ignored.
    classifier_type
        ``"lightgbm"`` (default, ``lightgbm.LGBMClassifier``) or
        ``"rf"`` (``RandomForestClassifier``). LightGBM is
        usually a few percent better on tabular features and trains
        much faster; it is the default backend and falls back to RF
        only if not installed.
    mirror_augment
        When True, generate horizontally-mirrored copies of each
        training session (left/right keypoint pairs swapped, x-coords
        negated). Doubles the effective training set and teaches the
        model left/right invariance for free. Held-out test sessions
        are NOT mirrored — that would inflate the test number.
    lgbm_reg
        :class:`LgbmReg` regularization knobs for the LightGBM backend
        (num_leaves, min_child_samples, feature/row subsampling, L2).
        Ignored when ``classifier_type="rf"``. ``None`` uses the
        regularized defaults, which trade a little train accuracy for
        better cross-session generalization.
    exclude
        Behavior names to drop entirely from training (and any holdout).
        Their frames become unlabeled unless covered by another zone.
        Applied before ``merge_map``, so excluding a behavior overrides
        merging it. Useful for dropping a class the pose can't resolve
        (e.g. ``immobile``) so it doesn't contaminate the others.
    embedding
        Fit a 3D feature-space embedding and store it in the model bundle
        for the live "galaxy" view. ``"none"`` (default) skips it;
        ``"umap"`` (falls back to PCA if umap-learn is missing) or
        ``"pca"`` fits on the kept training rows.
    individuals
        Positionally aligned with ``sessions``: entry *i* selects which
        animal's zones session *i* trains on, or ``None`` for every zone in
        that session's annotations CSV. ``None`` (default) preserves the
        single-animal behaviour — every session sees every zone. A
        two-animal video becomes two sessions sharing one annotations
        CSV, differing only in this list. Does NOT apply to
        ``holdout_sessions`` — see ``holdout_individuals`` below;
        ``holdout_sessions`` can have a different length than ``sessions``
        (e.g. train on both animals of video A, hold out only one session
        of video B), so the two lists must never be conflated.
    holdout_individuals
        The ``individuals`` counterpart for ``holdout_sessions``: entry *i*
        selects the animal for holdout session *i*, positionally aligned
        with ``holdout_sessions`` and independent of ``individuals`` and its
        length. ``None`` (default) is today's behaviour — every holdout
        session sees every zone.
    image_lane
        Add the image embedding of the animal crop beside the keypoint
        features (:mod:`~glider.analysis.behavior.image_lane`). ``True`` uses
        :func:`~glider.analysis.behavior.image_lane.default_config`; an
        :class:`~glider.analysis.behavior.image_lane.ImageLaneConfig` sets it
        explicitly. Needs each session's source video. The lane's PCA is
        fitted on ``sessions`` only, never on ``holdout_sessions``.

    Returns
    -------
    TrainResult
        ``.model`` is the fitted :class:`BehaviorModel`; ``.summary``
        contains per-class sample counts, train/test accuracy, and the
        top-N feature importance.
    """
    if not sessions:
        raise ValueError("train_model requires at least one (pose, annotations) pair")

    spec = spec or FeatureSpec()
    fps = resolve_sessions_fps(sessions, fps, holdout_sessions=holdout_sessions)
    lane_config = resolve_config(image_lane)
    if lane_config is not None and mirror_augment:
        raise ValueError(_LANE_MIRROR_REFUSAL)
    # Fitted on the training sessions alone, before any holdout is assembled.
    lane = (
        _fit_image_lane(sessions, spec=spec, fps=fps, config=lane_config)
        if lane_config is not None
        else None
    )

    # ---- 1-2. Assemble features/labels, drop unusable rows, subsample bg ----
    assembled = _assemble_and_filter(
        sessions,
        spec=spec,
        window=window,
        stats=stats,
        fps=fps,
        mirror_augment=mirror_augment,
        merge_map=merge_map,
        exclude=exclude,
        freq_features=freq_features,
        traj_features=traj_features,
        motion_features=motion_features,
        include_background=include_background,
        background_class_name=background_class_name,
        background_subsample_ratio=background_subsample_ratio,
        random_state=random_state,
        individuals=individuals,
        image_lane=lane,
    )
    x_kept, y_kept, g_kept = assembled.x_kept, assembled.y_kept, assembled.g_kept
    n_total = assembled.n_total
    n_kept = assembled.n_kept
    per_session_counts = assembled.per_session_counts
    background_subsampled_to = assembled.background_subsampled_to

    # ---- 3. Train/test split strategy ----
    # Three modes, in priority order:
    #   1. Cross-session holdout (--holdout-session): train on `sessions`,
    #      test on `holdout_sessions`. The gold-standard generalization
    #      test — different mouse / day → realistic OOD performance.
    #   2. Zone-aware within-session split (test_split > 0). Splits zones
    #      so adjacent windows don't leak across train/test, but the
    #      test set is still from the same recording.
    #   3. No holdout (test_split = 0). Train on everything; no test
    #      metrics.
    split_strategy: str
    if holdout_sessions:
        # Mirror augmentation is NOT applied to held-out sessions; the
        # test set should reflect real un-augmented data. Assembled one
        # session at a time so the clean-window rule below counts runs
        # within each session, never across a session boundary.
        if holdout_individuals is not None and len(holdout_individuals) != len(holdout_sessions):
            raise ValueError(
                f"holdout_individuals has {len(holdout_individuals)} entries but "
                f"holdout_sessions has {len(holdout_sessions)}; they must be "
                f"positionally aligned, one entry per session"
            )
        test_parts: list[tuple[pd.DataFrame, pd.Series, np.ndarray]] = []
        for hi, pair in enumerate(holdout_sessions):
            x_h, y_h, _g_h, _c_h = _assemble_sessions(
                [pair],
                spec=spec,
                window=window,
                stats=stats,
                fps=fps,
                mirror_augment=False,
                merge_map=merge_map,
                exclude=exclude,
                freq_features=freq_features,
                traj_features=traj_features,
                motion_features=motion_features,
                individuals=(
                    [holdout_individuals[hi]] if holdout_individuals is not None else None
                ),
                image_lane=lane,
            )
            n_h = len(y_h)
            clean_h = _clean_window_rows(
                y_h.to_numpy(), np.zeros(n_h, dtype=int), np.arange(n_h), window
            )
            test_parts.append((x_h, y_h, clean_h))
        x_test_all = pd.concat([p[0] for p in test_parts], axis=0, ignore_index=True)
        y_test_all = pd.concat([p[1] for p in test_parts], axis=0, ignore_index=True)
        test_clean = np.concatenate([p[2] for p in test_parts])
        # Apply the same drop logic as training, plus the clean-window rule
        # cross-validation and evaluate_model score under, so this holdout
        # accuracy is comparable to theirs.
        test_keep = (
            (y_test_all != "") & (y_test_all != AMBIGUOUS) & ~_nan_rows(x_test_all) & test_clean
        )
        # Note: if include_background is on, we don't add background to
        # the test set — the test set's labels should only be the
        # behaviors we want to evaluate. The model will still predict
        # background, but those predictions will count against recall
        # of the named class if the truth is named.
        x_train = x_kept
        y_train = y_kept
        x_test = x_test_all.loc[test_keep].reset_index(drop=True)
        y_test = y_test_all.loc[test_keep].reset_index(drop=True)
        split_strategy = "cross_session"
    elif test_split and 0.0 < test_split < 1.0:
        from sklearn.model_selection import GroupShuffleSplit

        # Background rows (group -1 after subsampling) are split in
        # window-long blocks of their session -- otherwise the single group
        # -1 would force ALL of them to one side. Blocks rather than single
        # frames: neighbouring background frames share most of their window,
        # and a per-frame split scatters test frames so densely that the
        # purge below would leave almost nothing to train on.
        eff_groups = g_kept.to_numpy().copy()
        pos_kept = assembled.pos_kept
        bg_mask = eff_groups < 0
        if bg_mask.any():
            next_id = int(eff_groups.max()) + 1 if (eff_groups >= 0).any() else 0
            blocks = pos_kept[bg_mask, 0] * (int(pos_kept[:, 1].max()) // window + 1) + (
                pos_kept[bg_mask, 1] // window
            )
            _uniq, block_ids = np.unique(blocks, return_inverse=True)
            eff_groups[bg_mask] = next_id + block_ids

        gss = GroupShuffleSplit(n_splits=1, test_size=test_split, random_state=random_state)
        train_idx, test_idx = next(gss.split(x_kept, y_kept, groups=eff_groups))
        # Splitting by zone keeps a zone on one side, but a training row next
        # to a test zone still has the test zone's frames in its window (and
        # vice versa), so the test score was partly measured on data the
        # model was trained on. Drop those training rows.
        train_idx = _purge_shared_windows(train_idx, test_idx, pos_kept, window)
        if len(train_idx) == 0:
            raise ValueError(
                f"test_split={test_split} leaves no training rows whose {window}-frame "
                "window is clear of the test set; annotate more, lower test_split, or "
                "use holdout sessions"
            )
        x_train = x_kept.iloc[train_idx].reset_index(drop=True)
        x_test = x_kept.iloc[test_idx].reset_index(drop=True)
        y_train = y_kept.iloc[train_idx].reset_index(drop=True)
        y_test = y_kept.iloc[test_idx].reset_index(drop=True)
        split_strategy = "group_shuffle"
    else:
        x_train, x_test = x_kept, None
        y_train, y_test = y_kept, None
        split_strategy = "no_holdout"

    # ---- 4. Fit ----
    clf = _build_classifier(
        classifier_type=classifier_type,
        n_estimators=n_estimators,
        random_state=random_state,
        class_weight=class_weight,
        lgbm_reg=lgbm_reg,
    )
    clf.fit(x_train, y_train)
    classifier_label = _classifier_label_for(clf)

    # ---- 5. Diagnostics ----
    train_acc = float(clf.score(x_train, y_train))
    test_acc = float(clf.score(x_test, y_test)) if x_test is not None else None

    # Per-class precision/recall/F1 + confusion matrix on the test set.
    per_class_metrics: dict[str, dict[str, float]] = {}
    confusion: dict[str, list] = {}
    if x_test is not None and len(x_test) > 0:
        from sklearn.metrics import (
            confusion_matrix as _confusion,
        )
        from sklearn.metrics import (
            precision_recall_fscore_support,
        )

        y_pred = clf.predict(x_test)
        labels_seen = sorted(set(y_test.tolist()) | set(y_pred.tolist()))
        precision, recall, f1, support = precision_recall_fscore_support(
            y_test, y_pred, labels=labels_seen, zero_division=0
        )
        for lab, p, r, f, s in zip(labels_seen, precision, recall, f1, support, strict=False):
            per_class_metrics[str(lab)] = {
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
                "support": int(s),
            }
        cm = _confusion(y_test, y_pred, labels=labels_seen)
        confusion = {
            "labels": [str(lab) for lab in labels_seen],
            "matrix": cm.tolist(),
        }

    # Feature importance (works for both RF and LightGBM).
    if hasattr(clf, "feature_importances_"):
        importances = np.asarray(clf.feature_importances_, dtype=float)
        order = np.argsort(-importances)
        top_features = [
            {
                "feature": x_kept.columns[int(i)],
                "importance": float(importances[int(i)]),
            }
            for i in order[:20]
        ]
    else:
        top_features = []

    summary = {
        "n_sessions": len(sessions),
        "n_rows_total": n_total,
        "n_rows_kept": n_kept,
        "n_rows_dropped": n_total - n_kept,
        "per_session_label_counts": per_session_counts,
        "kept_label_counts": split_label_counts(y_kept),
        "train_size": int(len(x_train)),
        "test_size": int(len(x_test)) if x_test is not None else 0,
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "classes": [str(c) for c in clf.classes_],
        "n_features": int(x_kept.shape[1]),
        "top_features": top_features,
        "window": int(window),
        "stats": list(stats),
        "fps": float(fps),
        "background_subsampled_to": background_subsampled_to,
        "class_weight": class_weight,
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": confusion,
        "split_strategy": split_strategy,
        "n_holdout_sessions": len(holdout_sessions) if holdout_sessions else 0,
        "classifier_type": classifier_label,
        "mirror_augment": bool(mirror_augment),
        "lgbm_reg": (
            dataclasses.asdict(lgbm_reg or LgbmReg()) if classifier_label == "lightgbm" else None
        ),
        "image_lane": lane_config.to_dict() if lane_config is not None else None,
    }

    # Optional 3D embedding of the training feature space for the live
    # galaxy view. Fit on the rows the classifier actually trained on.
    embedding_artifact = None
    if embedding and embedding.lower() != "none":
        from glider.analysis.behavior import embedding as _embedding_mod

        # The embedding is a visualization add-on — never let a fit failure
        # (e.g. UMAP on a tiny/degenerate training set) abort training and
        # lose the model.
        try:
            embedding_artifact = _embedding_mod.fit_embedding(
                x_train, y_train, method=embedding, random_state=random_state
            )
        except Exception as e:  # noqa: BLE001
            import warnings

            warnings.warn(
                f"embedding fit failed ({e}); model saved without a 3D embedding view",
                stacklevel=2,
            )

    model = BehaviorModel(
        classifier=clf,
        feature_names=list(x_kept.columns),
        spec=spec,
        window=window,
        stats=tuple(stats),
        fps=fps,
        classes=[str(c) for c in clf.classes_],
        training_summary=summary,
        library_versions=capture_library_versions(),
        embedding=embedding_artifact,
        image_lane=lane,
    )
    return TrainResult(model=model, summary=summary)


def train_hybrid_model(
    sessions: list[SessionPair],
    *,
    tag_map: dict[str, frozenset[str]],
    spec: FeatureSpec | None = None,
    window: int = 30,
    stats: tuple[str, ...] = DEFAULT_STATS,
    fps: float | None = None,
    n_estimators: int = 200,
    random_state: int = 42,
    class_weight: str | None = None,
    lgbm_reg: LgbmReg | None = None,
    val_frac: float = 0.25,
    lam_grid: tuple[float, ...] | None = None,
    mirror_augment: bool = False,
    merge_map: dict[str, str] | None = None,
    exclude: set[str] | None = None,
    freq_features: bool = False,
    traj_features: bool = False,
    motion_features: bool = False,
    individuals: list[int | None] | None = None,
) -> HybridTrainResult:
    """Train a hybrid (LightGBM base + kinematic prior) model with λ tuning.

    The blend weight ``lam`` is selected on a held-out validation split that is
    carved out **before** the λ-selection base is fit, so the base never scores
    its own training rows on validation:

    1. Assemble + filter all sessions into pooled kept rows (shared with
       :func:`train_model`).
    2. Group-shuffle split those rows into ``train_core`` / ``val`` on the zone
       group ids (``val_frac`` held out).
    3. Fit a LightGBM base on ``train_core`` only.
    4. Build a :class:`~glider.analysis.behavior.prior.KinematicPrior` and
       calibrate it **once** on the pooled kept speed (unsupervised, leakage-free).
    5. For each λ in ``lam_grid`` (default ``0.0 … 1.0`` step ``0.1``), blend the
       ``train_core`` base with the prior and score ``val`` macro-F1. Pick the
       best λ; ties resolve to the smallest λ (so λ=0 wins on no improvement).
    6. Refit the shipped base on ALL kept rows and wrap it in the final
       :class:`~glider.analysis.behavior.hybrid.HybridModel` at the tuned λ.

    LightGBM is hard-required (``require=True``); the prior needs the graded
    freeze/dart kinematics that the RandomForest fallback would not change, but
    the hybrid design commits to the gradient-boosted base.

    ``individuals``, when given, is positionally aligned with ``sessions``:
    entry *i* selects which animal's zones session *i* trains on (``None``
    per entry, or the whole list ``None``, means every zone). There is no
    holdout here — ``train_hybrid_model`` has no ``holdout_sessions``.
    """
    from glider.analysis.behavior.hybrid import HybridModel
    from glider.analysis.behavior.prior import KinematicPrior

    if not sessions:
        raise ValueError("train_hybrid_model requires at least one (pose, annotations) pair")
    if not 0.0 < val_frac < 1.0:
        raise ValueError(f"val_frac must be in (0, 1), got {val_frac}")

    spec = spec or FeatureSpec()
    if lam_grid is None:
        lam_grid = tuple(round(0.1 * i, 1) for i in range(11))

    fps = resolve_sessions_fps(sessions, fps)

    # ---- 1. Assemble + filter (shared with train_model) ----
    assembled = _assemble_and_filter(
        sessions,
        spec=spec,
        window=window,
        stats=stats,
        fps=fps,
        mirror_augment=mirror_augment,
        merge_map=merge_map,
        exclude=exclude,
        freq_features=freq_features,
        traj_features=traj_features,
        motion_features=motion_features,
        include_background=False,
        background_class_name="background",
        background_subsample_ratio=0.0,
        random_state=random_state,
        individuals=individuals,
    )
    x_kept, y_kept, g_kept = assembled.x_kept, assembled.y_kept, assembled.g_kept

    # ---- 2. Split BEFORE fitting the λ-selection base ----
    from sklearn.model_selection import GroupShuffleSplit

    # Split on the zone group ids so adjacent windows from one labeled zone
    # can't leak across train_core/val. Background isn't handled here
    # (include_background=False above), so every kept row has group id >= 0 —
    # no unique-id remap for background rows is needed (unlike train_model).
    gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=random_state)
    train_idx, val_idx = next(gss.split(x_kept, y_kept, groups=g_kept.to_numpy()))
    x_train_core = x_kept.iloc[train_idx].reset_index(drop=True)
    y_train_core = y_kept.iloc[train_idx].reset_index(drop=True)
    x_val = x_kept.iloc[val_idx].reset_index(drop=True)
    y_val = y_kept.iloc[val_idx].reset_index(drop=True)

    def _fit_base(x, y) -> BehaviorModel:
        clf = _build_classifier(
            classifier_type="lightgbm",
            n_estimators=n_estimators,
            random_state=random_state,
            class_weight=class_weight,
            lgbm_reg=lgbm_reg,
            require=True,
        )
        clf.fit(x, y)
        return BehaviorModel(
            classifier=clf,
            feature_names=list(x_kept.columns),
            spec=spec,
            window=window,
            stats=tuple(stats),
            fps=fps,
            classes=[str(c) for c in clf.classes_],
            library_versions=capture_library_versions(),
        )

    # ---- 3. train_core-only base for λ selection ----
    base_core = _fit_base(x_train_core, y_train_core)

    # ---- 4. Calibrate the prior ONCE on the pooled kept speed ----
    prior = KinematicPrior(tag_map)
    prior.calibrate(x_kept)

    classes = [str(c) for c in base_core.classifier.classes_]

    # ---- 5. Score each λ on the held-out val split ----
    gt = y_val.tolist()
    per_lambda_f1: dict[float, float] = {}
    for lam in lam_grid:
        preds = HybridModel(base_core, prior, lam, tag_map).predict(x_val)
        per_lambda_f1[float(lam)] = macro_frame_f1(gt, preds.tolist(), classes)

    # Best λ, ties → smallest λ (so λ=0 wins on no improvement).
    best_lam = max(lam_grid, key=lambda lam: (per_lambda_f1[float(lam)], -float(lam)))
    # λ=0 is exactly the base, so reuse its already-computed val F1 when the
    # grid includes 0.0 (the default); only recompute if a caller omitted it.
    if 0.0 in per_lambda_f1:
        base_val_f1 = per_lambda_f1[0.0]
    else:
        base_val_f1 = macro_frame_f1(gt, base_core.predict(x_val).tolist(), classes)

    # ---- 6. Refit the shipped base on ALL kept rows; wrap at λ* ----
    shipped_base = _fit_base(x_kept, y_kept)
    final_model = HybridModel(shipped_base, prior, best_lam, tag_map)

    return HybridTrainResult(
        model=final_model,
        lam=float(best_lam),
        per_lambda_f1=per_lambda_f1,
        n_val=int(len(x_val)),
        base_val_f1=base_val_f1,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _assemble_sessions(
    sessions: list[SessionPair],
    *,
    spec: FeatureSpec,
    window: int,
    stats: tuple[str, ...],
    fps: float,
    mirror_augment: bool,
    merge_map: dict[str, str] | None = None,
    exclude: set[str] | None = None,
    freq_features: bool = False,
    traj_features: bool = False,
    motion_features: bool = False,
    individuals: list[int | None] | None = None,
    image_lane: ImageLaneArtifact | None = None,
    positions_out: list[np.ndarray] | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, list[dict[str, int]]]:
    """Load each (pose, annotations) pair, extract features + label series.

    ``positions_out``, when given, is extended with one ``(n, 2)`` array of
    ``(session index, frame)`` per row block, so a caller can tell which rows'
    windows overlap. A mirrored row carries its original's position: it is
    built from the same frames.

    With ``mirror_augment=True``, every session is processed twice: once
    on the original pose and once on a horizontally-flipped copy. The
    mirrored copies inherit the same labels and zone IDs. This doubles
    the training set and teaches the model left/right invariance for
    free — useful when behaviors look the same from either side but
    your annotations skew to one direction.

    ``individuals`` is positionally aligned with ``sessions``: entry *i* is
    the animal whose zones session *i* should train on, or ``None`` for every
    zone in the file. A two-animal video appears as TWO sessions sharing one
    annotations CSV and differing only in this list — which is why the loop
    body needs no notion of multiple animals at all.

    ``image_lane`` is an already-fitted lane; its columns are appended after
    the keypoint windows, since the lane has windows of its own.
    """
    if image_lane is not None and mirror_augment:
        raise ValueError(_LANE_MIRROR_REFUSAL)
    if motion_features and mirror_augment:
        raise ValueError(
            "motion features are not supported with mirror augmentation yet "
            "(the source video isn't mirrored)"
        )
    if spec.include_social and mirror_augment:
        raise ValueError(
            "social features are not supported with mirror augmentation "
            "(_mirror_pose flips the subject, but the other animals in "
            "`others` are not flipped, so every social column would measure "
            "the subject against a partner on the wrong side of the arena)"
        )
    if individuals is not None and len(individuals) != len(sessions):
        raise ValueError(
            f"individuals has {len(individuals)} entries but sessions has "
            f"{len(sessions)}; individuals must be positionally aligned "
            f"with sessions, one entry per session"
        )
    xs: list[pd.DataFrame] = []
    ys: list[pd.Series] = []
    groups_per_session: list[pd.Series] = []
    per_session_counts: list[dict[str, int]] = []
    group_offset = 0
    for i, (pose_csv, ann_csv) in enumerate(sessions):
        try:
            pose = from_dlc_csv(Path(pose_csv), fps=fps)
        except UnicodeDecodeError as e:
            raise ValueError(
                f"{pose_csv} is not readable as text — it looks like a "
                f"binary file (e.g. a video). The training step expects "
                f"the DLC-format pose CSV produced by GLIDER pose inference."
            ) from e
        except Exception as e:
            raise ValueError(f"failed to read DLC pose CSV {pose_csv}: {e}") from e
        individual = individuals[i] if individuals is not None else None
        store = AnnotationStore.load_csv(Path(ann_csv), individual=individual)
        if individual is None:
            # Same refusal as evaluate_model and cross-validation: a
            # multi-animal annotations CSV holds every animal's zones, and
            # training on all of them labels this animal with its partner's
            # behavior.
            slots = sorted({z.individual for z in store})
            if len(slots) > 1:
                raise ValueError(
                    f"{ann_csv} holds zones for more than one animal "
                    f"(individuals {slots}), and no `individuals` entry says "
                    f"which one {Path(pose_csv).name} is. Training on every "
                    f"animal's labels at once would mix the partner's behavior "
                    f"into this animal's ground truth. Pass "
                    f"train_model(sessions=..., individuals=[...]) (and "
                    f"holdout_individuals for holdout sessions)."
                )

        # Social features are measured against the OTHER animals in this
        # same session. mirror_augment is refused above when include_social
        # is set, so there is exactly one pose_variant below when `others`
        # is non-None -- it never needs mirroring itself.
        others: list[PoseData] | None = None
        if spec.include_social:
            others = _other_animal_poses(Path(pose_csv), fps=fps)

        # Bundle the original + optionally the mirrored copy.
        pose_variants = [pose]
        if mirror_augment:
            pose_variants.append(_mirror_pose(pose))

        # Labels and zone ids are computed ONCE per session and shared by the
        # mirrored copy, so a zone and its mirror always land in the same
        # GroupShuffleSplit group (otherwise the mirror leaks into test).
        labels, group_ids = build_label_and_group_series(
            store, n_frames=pose.n_frames, merge_map=merge_map, exclude=exclude
        )
        bumped = group_ids.copy()
        positive = bumped >= 0
        bumped[positive] = bumped[positive] + group_offset
        if positive.any():
            group_offset = int(bumped[positive].max()) + 1

        for variant in pose_variants:
            feats = compute_features(variant, spec=spec, others=others)
            if motion_features:
                feats = _append_motion(feats, pose_csv, variant, spec)
            windowed = apply_rolling(feats, window=window, stats=stats)
            if freq_features:
                spectral = apply_spectral_rolling(feats, window=window)
                windowed = pd.concat([windowed, spectral], axis=1)
            if traj_features:
                ba = spec.with_resolved_body_axis(variant.n_keypoints).body_axis
                traj = apply_trajectory_rolling(variant.xy, body_axis=ba, window=window)
                traj.index = windowed.index
                windowed = pd.concat([windowed, traj], axis=1)
            if image_lane is not None:
                raw = _image_lane_raw(pose_csv, variant, spec, image_lane.config)
                img = image_lane.frame_features(raw)
                img.index = windowed.index
                windowed = pd.concat([windowed, img], axis=1)
            if len(windowed) != len(labels):
                raise RuntimeError(
                    f"windowed length {len(windowed)} != labels length {len(labels)} for {pose_csv}"
                )
            xs.append(windowed)
            ys.append(labels)
            groups_per_session.append(bumped)
            per_session_counts.append(split_label_counts(labels))
            if positions_out is not None:
                n_rows = len(windowed)
                positions_out.append(
                    np.column_stack([np.full(n_rows, i), np.arange(n_rows)]).astype(np.int64)
                )

    x_all = pd.concat(xs, axis=0, ignore_index=True)
    y_all = pd.concat(ys, axis=0, ignore_index=True)
    g_all = pd.concat(groups_per_session, axis=0, ignore_index=True)
    return x_all, y_all, g_all, per_session_counts


def _purge_shared_windows(
    train_idx: np.ndarray, test_idx: np.ndarray, pos: np.ndarray, window: int
) -> np.ndarray:
    """``train_idx`` minus every row whose window shares a frame with a test row's.

    A row describes the trailing ``window`` frames ending at its own frame, so
    two rows of one session share frames exactly when their frames are fewer
    than ``window`` apart.
    """
    keep = np.ones(len(train_idx), dtype=bool)
    test_pos = pos[test_idx]
    train_pos = pos[train_idx]
    for sess in np.unique(test_pos[:, 0]):
        test_frames = np.sort(test_pos[test_pos[:, 0] == sess, 1])
        in_sess = np.flatnonzero(train_pos[:, 0] == sess)
        frames = train_pos[in_sess, 1]
        # Distance to the nearest test frame, from either side.
        j = np.searchsorted(test_frames, frames)
        after = test_frames[np.minimum(j, len(test_frames) - 1)]
        before = test_frames[np.maximum(j - 1, 0)]
        nearest = np.minimum(np.abs(after - frames), np.abs(frames - before))
        keep[in_sess[nearest < window]] = False
    return train_idx[keep]


@dataclass
class _AssembledData:
    """Kept windowed features / labels / group-ids + assembly diagnostics.

    Output of :func:`_assemble_and_filter` — the assemble → drop-mask →
    background-subsample block shared by :func:`train_model` and
    :func:`train_hybrid_model`.
    """

    x_kept: pd.DataFrame
    y_kept: pd.Series
    g_kept: pd.Series
    n_total: int
    n_kept: int
    per_session_counts: list[dict[str, int]]
    background_subsampled_to: int | None
    #: ``(session index, frame)`` per kept row; see ``_assemble_sessions``.
    pos_kept: np.ndarray | None = None


def _assemble_and_filter(
    sessions: list[SessionPair],
    *,
    spec: FeatureSpec,
    window: int,
    stats: tuple[str, ...],
    fps: float,
    mirror_augment: bool,
    merge_map: dict[str, str] | None,
    exclude: set[str] | None,
    freq_features: bool,
    traj_features: bool,
    motion_features: bool,
    include_background: bool,
    background_class_name: str,
    background_subsample_ratio: float,
    random_state: int,
    individuals: list[int | None] | None = None,
    image_lane: ImageLaneArtifact | None = None,
) -> _AssembledData:
    """Assemble sessions, drop unusable rows, and subsample background.

    Factors out the block both :func:`train_model` and
    :func:`train_hybrid_model` need. Rows are dropped when unannotated,
    :data:`AMBIGUOUS`, or NaN in any feature column; when
    ``include_background`` is set, unannotated frames are first promoted to
    ``background_class_name`` and (optionally) subsampled to
    ``background_subsample_ratio`` × the largest behavior class.

    ``individuals``, when given, is forwarded as-is to :func:`_assemble_sessions`
    — positionally aligned with ``sessions``, one entry per session.
    """
    # ---- 1. Per-session feature + label assembly ----
    positions: list[np.ndarray] = []
    x_all, y_all, g_all, per_session_counts = _assemble_sessions(
        sessions,
        spec=spec,
        window=window,
        stats=stats,
        fps=fps,
        mirror_augment=mirror_augment,
        merge_map=merge_map,
        exclude=exclude,
        freq_features=freq_features,
        traj_features=traj_features,
        motion_features=motion_features,
        individuals=individuals,
        image_lane=image_lane,
        positions_out=positions,
    )
    pos_all = np.concatenate(positions) if positions else np.zeros((0, 2), dtype=np.int64)

    # ---- 2. Optionally promote unannotated frames to a background class ----
    # Done BEFORE the drop-mask so the background label is treated as
    # ordinary supervision; AMBIGUOUS rows are still dropped because
    # we can't pick a single right answer for them.
    if include_background:
        if not background_class_name:
            raise ValueError("background_class_name must be non-empty")
        y_all = y_all.where(y_all != "", background_class_name)
    n_total = len(x_all)
    keep_mask = (y_all != "") & (y_all != AMBIGUOUS) & ~_nan_rows(x_all)
    n_kept = int(keep_mask.sum())
    if n_kept < 2:
        raise ValueError(
            f"only {n_kept} usable rows after filtering; "
            f"need at least 2. Check that your annotations CSV covers "
            f"the pose CSV's frame range."
        )

    x_kept = x_all.loc[keep_mask].reset_index(drop=True)
    y_kept = y_all.loc[keep_mask].reset_index(drop=True)
    g_kept = g_all.loc[keep_mask].reset_index(drop=True)
    pos_kept = pos_all[keep_mask.to_numpy()]

    # ---- 2b. Subsample the background class if it dominates ----
    # On long videos most frames are unannotated, so without this the
    # background class can be 100× the largest behavior class and the
    # forest just learns "always predict background".
    background_subsampled_to: int | None = None
    if (
        include_background
        and background_subsample_ratio > 0
        and background_class_name in set(y_kept)
    ):
        bg_mask = y_kept == background_class_name
        n_bg = int(bg_mask.sum())
        non_bg_counts = y_kept[~bg_mask].value_counts()
        if len(non_bg_counts):
            largest_non_bg = int(non_bg_counts.iloc[0])
            cap = max(1, int(round(background_subsample_ratio * largest_non_bg)))
            if n_bg > cap:
                rng = np.random.default_rng(random_state)
                bg_idx = np.flatnonzero(bg_mask.to_numpy())
                keep_bg = rng.choice(bg_idx, size=cap, replace=False)
                keep_indices = np.concatenate([np.flatnonzero(~bg_mask.to_numpy()), keep_bg])
                keep_indices.sort()
                x_kept = x_kept.iloc[keep_indices].reset_index(drop=True)
                y_kept = y_kept.iloc[keep_indices].reset_index(drop=True)
                g_kept = g_kept.iloc[keep_indices].reset_index(drop=True)
                pos_kept = pos_kept[keep_indices]
                background_subsampled_to = cap

    return _AssembledData(
        x_kept=x_kept,
        y_kept=y_kept,
        g_kept=g_kept,
        n_total=n_total,
        n_kept=n_kept,
        per_session_counts=per_session_counts,
        background_subsampled_to=background_subsampled_to,
        pos_kept=pos_kept,
    )


def _other_animal_poses(pose_csv: Path, *, fps: float) -> list[PoseData]:
    """Load every OTHER animal's pose beside *pose_csv*, for social features.

    Mirrors the layout :func:`glider.gui.behavior.window._individual_for_pose_csv`
    already reads: a per-animal pose CSV lives at
    ``<video_stem>_animals/animal<N>.csv``, and its siblings in that same
    directory (via :func:`glider.vision.pose.batch._animal_csvs`, in slot
    order) are the other animals tracked in the same session.

    Raises by NAME when *pose_csv* can't support this, rather than handing
    ``compute_features`` an empty/missing ``others`` and letting its generic
    "no others were given" fire -- that error has no session path to point
    at, and training can run over dozens of sessions at once.
    """
    animals_dir = pose_csv.parent
    if not animals_dir.name.endswith("_animals"):
        raise ValueError(
            f"spec.include_social is set, but {pose_csv} is not laid out as "
            f"a per-animal pose CSV -- its directory ({animals_dir}) does "
            f'not end in "_animals". Social features are measured against '
            f"another animal tracked in the SAME session, so this session "
            f"needs the multi-animal layout batch pose tracking writes for "
            f"a multi-animal video: <video_stem>_animals/animal<N>.csv."
        )
    siblings = _animal_csvs(animals_dir)
    resolved = pose_csv.resolve()
    others = [from_dlc_csv(p, fps=fps) for p in siblings if p.resolve() != resolved]
    if not others:
        raise ValueError(
            f"spec.include_social is set, but {animals_dir} has no OTHER "
            f"animal*.csv beside {pose_csv.name} -- social features need at "
            f"least one other animal in the session to measure against."
        )
    return others


def _append_motion(feats: pd.DataFrame, pose_csv: Path, pose, spec: FeatureSpec):
    """Concat per-frame egocentric motion-energy features onto ``feats``.

    Loaded (or computed + cached) from the session's source video. Joined
    BEFORE the rolling step so the motion columns pick up the same
    mean/std/max windowing as every other per-frame feature. Imported lazily
    so a plain (no ``--motion-features``) train never needs OpenCV.
    """
    from glider.analysis.behavior.motion import load_or_compute_motion, video_path_for

    ba = spec.with_resolved_body_axis(pose.n_keypoints).body_axis
    motion = load_or_compute_motion(pose_csv, video_path_for(pose_csv), pose.xy, ba)
    motion.index = feats.index
    return pd.concat([feats, motion], axis=1)


_LANE_MIRROR_REFUSAL = (
    "the image lane is not supported with mirror augmentation (the pose is "
    "mirrored but the video the lane is read from is not)"
)


def _nan_rows(x: pd.DataFrame) -> pd.Series:
    """Rows with a NaN keypoint feature. Image-lane NaN (a missed mask) does not count."""
    return x[required_columns(x.columns)].isna().any(axis=1)


def _image_lane_raw(pose_csv: Path, pose, spec: FeatureSpec, config: ImageLaneConfig):
    """The session's raw lane rows (memory-mapped cache), read from its source video."""
    from glider.analysis.behavior.image_lane import load_or_compute_raw
    from glider.analysis.behavior.motion import video_path_for

    ba = spec.with_resolved_body_axis(pose.n_keypoints).body_axis
    return load_or_compute_raw(Path(pose_csv), video_path_for(Path(pose_csv)), pose.xy, ba, config)


#: Every this-many frames of each session goes into the lane's PCA fit.
LANE_FIT_STRIDE = 5


def _fit_image_lane(
    sessions: list[SessionPair], *, spec: FeatureSpec, fps: float, config: ImageLaneConfig
) -> ImageLaneArtifact:
    """Fit the lane's standardisation + PCA on these (training) sessions."""
    from glider.analysis.behavior.image_lane import ImageLaneArtifact

    samples = []
    for pose_csv, _ann in sessions:
        pose = from_dlc_csv(Path(pose_csv), fps=fps)
        raw = _image_lane_raw(pose_csv, pose, spec, config)
        samples.append(np.asarray(raw[::LANE_FIT_STRIDE], dtype=np.float32))
    return ImageLaneArtifact.fit(samples, config, stride=1)


@dataclass
class _CvLane:
    """Raw lane rows per CV session, so each fold can fit its own PCA.

    ``raws[i]`` is session ``i``'s memory-mapped cache. A fold fits on its
    training sessions and projects every row, which keeps the held-out
    session out of the PCA that scores it, as in the research protocol.
    """

    config: ImageLaneConfig
    raws: list[np.ndarray]

    def fit(self, train_sessions) -> ImageLaneArtifact:
        from glider.analysis.behavior.image_lane import ImageLaneArtifact

        samples = [
            np.asarray(self.raws[int(i)][::LANE_FIT_STRIDE], dtype=np.float32)
            for i in train_sessions
        ]
        return ImageLaneArtifact.fit(samples, self.config, stride=1)

    def join(self, x: pd.DataFrame, artifact, sess: np.ndarray, frame: np.ndarray) -> pd.DataFrame:
        """``x`` with the lane columns for each row's (session, frame) appended."""
        lane = np.full((len(x), len(artifact.columns)), np.nan)
        for i in np.unique(sess):
            rows = np.flatnonzero(sess == i)
            values = artifact.transform(self.raws[int(i)])
            lane[rows] = artifact.window(values, np.arange(len(values)), frame[rows])
        img = pd.DataFrame(lane, columns=artifact.columns, index=x.index)
        return pd.concat([x, img], axis=1)


def _mirror_pose(pose):
    """Return a copy of ``pose`` with x-coords mirrored + L/R keypoints swapped.

    Detects L/R pairs by name (``left_*`` / ``right_*``). For everything
    else we just leave the keypoint in place. The x-coord flip uses the
    session's median keypoint x as a single fixed pivot — we don't know the
    source frame width. A fixed pivot is a true reflection (v' = -v), so it
    preserves all distances, angles AND speeds; a per-frame pivot would
    move with the animal and distort every velocity feature.
    """
    from glider.vision.pose.core import PoseData

    names = list(pose.keypoint_names)
    swap_map: dict[int, int] = {}
    for i, name in enumerate(names):
        if name.startswith("left_"):
            mate = "right_" + name[len("left_") :]
            if mate in names:
                j = names.index(mate)
                swap_map[i] = j
                swap_map[j] = i
    xy = pose.xy.copy()
    confidence = pose.confidence.copy()
    # Mirror around ONE pivot for the whole session (see docstring).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN pose
        pivot_x = np.nanmedian(xy[..., 0])
    xy[..., 0] = 2.0 * pivot_x - xy[..., 0]
    # Apply left/right keypoint swap.
    if swap_map:
        new_xy = xy.copy()
        new_conf = confidence.copy()
        for i, j in swap_map.items():
            new_xy[:, i] = xy[:, j]
            new_conf[:, i] = confidence[:, j]
        xy, confidence = new_xy, new_conf
    return PoseData(
        xy=xy,
        confidence=confidence,
        keypoint_names=list(pose.keypoint_names),
        fps=pose.fps,
        metadata=dict(pose.metadata) if hasattr(pose, "metadata") else None,
    )


def cross_validate_sessions(
    sessions: list[SessionPair],
    *,
    spec: FeatureSpec | None = None,
    window: int = 30,
    stats: tuple[str, ...] = DEFAULT_STATS,
    fps: float | None = None,
    n_estimators: int = 200,
    random_state: int = 42,
    class_weight: str | None = None,
    classifier_type: str = "lightgbm",
    mirror_augment: bool = False,
    merge_map: dict[str, str] | None = None,
    exclude: set[str] | None = None,
    lgbm_reg: LgbmReg | None = None,
    n_folds: int = 5,
    include_background: bool = False,
    background_class_name: str = "background",
    background_ratio: float = 5.0,
    threshold_curve: bool = False,
    freq_features: bool = False,
    traj_features: bool = False,
    motion_features: bool = False,
    image_lane=None,
) -> dict[str, Any]:
    """Session-grouped K-fold cross-validation — a robust cross-session
    generalization estimate.

    Splits *whole sessions* across folds (never within a session), so
    every fold's test rows come from recordings the model never saw —
    the same realism as ``holdout_sessions`` but averaged over ``n_folds``
    splits instead of trusting a single hand-picked holdout. When
    ``n_folds`` >= number of sessions this is leave-one-session-out.

    Mirror-augmented copies (when ``mirror_augment=True``) stay with their
    parent session's fold and are used only for training; scoring is
    always on un-mirrored rows, mirroring the real training pipeline.

    With ``include_background=True``, unannotated frames are promoted to a
    background class (same as :func:`train_model`), subsampled to
    ``background_ratio`` × the largest behavior class so they can't swamp
    training or the held-out folds. The held-out folds then include
    background, so the returned ``false_alarm_rate`` measures how often the
    model false-fires a real behavior on a "nothing happening" frame — the
    metric that decides whether a background-aware detector is deployable.
    The surviving background is a representative random sample, so that
    rate is an unbiased estimate even though background is subsampled.

    Returns a dict of per-fold and aggregate accuracy / macro-F1, pooled
    per-class metrics + confusion, and (with background) the false-alarm
    rate. Does not fit or return a final model — it only measures.

    ``classifier_type`` defaults to ``"lightgbm"`` (matching
    :func:`train_model`) so CV measures the same backend that gets
    deployed; pass ``"rf"`` to evaluate the RandomForest backend instead.

    ``image_lane`` is as for :func:`train_model`; each fold fits the lane's
    PCA on its own training sessions.
    """
    spec = spec or FeatureSpec()
    fps = resolve_sessions_fps(sessions, fps)
    data = _assemble_for_cv(
        sessions,
        spec=spec,
        window=window,
        stats=stats,
        fps=fps,
        mirror_augment=mirror_augment,
        merge_map=merge_map,
        exclude=exclude,
        freq_features=freq_features,
        traj_features=traj_features,
        motion_features=motion_features,
        include_background=include_background,
        background_class_name=background_class_name,
        background_ratio=background_ratio,
        random_state=random_state,
        image_lane=resolve_config(image_lane),
    )
    return _run_cv_folds(
        data,
        n_folds=n_folds,
        n_estimators=n_estimators,
        random_state=random_state,
        class_weight=class_weight,
        classifier_type=classifier_type,
        lgbm_reg=lgbm_reg,
        include_background=include_background,
        background_class_name=background_class_name,
        threshold_curve=threshold_curve,
    )


def cross_validate_and_train(
    sessions: list[SessionPair],
    *,
    spec: FeatureSpec | None = None,
    window: int = 30,
    stats: tuple[str, ...] = DEFAULT_STATS,
    fps: float | None = None,
    n_estimators: int = 200,
    random_state: int = 42,
    class_weight: str | None = None,
    classifier_type: str = "lightgbm",
    mirror_augment: bool = False,
    merge_map: dict[str, str] | None = None,
    exclude: set[str] | None = None,
    lgbm_reg: LgbmReg | None = None,
    n_folds: int = 5,
    include_background: bool = False,
    background_class_name: str = "background",
    background_ratio: float = 5.0,
    threshold_curve: bool = False,
    freq_features: bool = False,
    traj_features: bool = False,
    motion_features: bool = False,
    embedding: str = "none",
    image_lane=None,
) -> tuple[dict[str, Any], TrainResult]:
    """Cross-validate, then refit on everything — one feature pass for both.

    Returns ``(cv_result, train_result)``.

    Cross-validation cannot itself hand back a model: it fits ``n_folds`` of
    them, each on a fraction of the sessions, and none is the one you would
    deploy. The usual answer is to measure with CV and then refit on all the
    data, which is what this does — and the CV estimate is *conservative* for
    the returned model, since that model saw every session while each fold
    model saw only ``(n_folds - 1) / n_folds`` of them.

    Doing it as two separate calls means assembling the feature matrix twice.
    That is the dominant cost of both, and with ``motion_features`` it means
    decoding every source video twice. Here it is paid once.

    The CV metrics are written into the model's ``training_summary``, so the
    saved bundle carries a real cross-session estimate instead of the
    ``no_holdout`` / 1.000-train-accuracy that a plain fit records.
    """
    spec = spec or FeatureSpec()
    fps = resolve_sessions_fps(sessions, fps)
    data = _assemble_for_cv(
        sessions,
        spec=spec,
        window=window,
        stats=stats,
        fps=fps,
        mirror_augment=mirror_augment,
        merge_map=merge_map,
        exclude=exclude,
        freq_features=freq_features,
        traj_features=traj_features,
        motion_features=motion_features,
        include_background=include_background,
        background_class_name=background_class_name,
        background_ratio=background_ratio,
        random_state=random_state,
        image_lane=resolve_config(image_lane),
    )
    cv_result = _run_cv_folds(
        data,
        n_folds=n_folds,
        n_estimators=n_estimators,
        random_state=random_state,
        class_weight=class_weight,
        classifier_type=classifier_type,
        lgbm_reg=lgbm_reg,
        include_background=include_background,
        background_class_name=background_class_name,
        threshold_curve=threshold_curve,
    )

    # Refit on every row, mirrored copies included — augmentation is training
    # data, and it is only held out of *scoring* so the folds measure real
    # frames.
    clf = _build_classifier(
        classifier_type=classifier_type,
        n_estimators=n_estimators,
        random_state=random_state,
        class_weight=class_weight,
        lgbm_reg=lgbm_reg,
    )
    # The deployed lane is fitted on every session, like the classifier.
    lane = data.lane.fit(np.unique(data.sess)) if data.lane is not None else None
    x_all = data.lane.join(data.x, lane, data.sess, data.frame) if lane is not None else data.x
    clf.fit(x_all, data.y)

    summary = {
        "split_strategy": "cross_validated",
        "n_sessions": len(sessions),
        "n_folds": cv_result.get("n_folds"),
        "n_rows_kept": int(len(data.y)),
        "train_size": int(len(data.y)),
        "test_size": int(cv_result.get("n_rows_kept") or 0),
        # Rows the metrics were actually computed on. Without it a report can
        # only say how many rows were assembled, leaving the reader to infer
        # the real denominator from the per-class supports.
        "n_rows_scored": cv_result.get("n_rows_scored"),
        "train_accuracy": float(clf.score(x_all, data.y)),
        # The honest headline: measured across folds, not on the fit itself.
        "test_accuracy": cv_result.get("mean_accuracy"),
        # The names every reader looks for -- run_report.TrainingRun,
        # summary_text, the Review tab. Prefixing these "cv_" left the run
        # knowing it was cross-validated with no score to show for it, and the
        # tab rendered a dash where the headline number belongs.
        "mean_macro_f1": cv_result.get("mean_macro_f1"),
        "fold_macro_f1": cv_result.get("fold_macro_f1"),
        "macro_f1": cv_result.get("macro_f1"),
        "thin_classes": cv_result.get("thin_classes") or [],
        "support_floor": cv_result.get("support_floor"),
        "mean_accuracy": cv_result.get("mean_accuracy"),
        "std_accuracy": cv_result.get("std_accuracy"),
        "per_class_metrics": cv_result.get("per_class_metrics") or {},
        "confusion_matrix": cv_result.get("confusion_matrix") or {},
        "bout_metrics": cv_result.get("bout_metrics") or {},
        "false_alarm_rate": cv_result.get("false_alarm_rate"),
        "classes": [str(c) for c in clf.classes_],
        "n_features": int(x_all.shape[1]),
        "kept_label_counts": split_label_counts(data.y),
        "window": int(window),
        "stats": list(stats),
        "fps": float(fps),
        "class_weight": class_weight,
        "classifier_type": _classifier_label_for(clf),
        "mirror_augment": bool(mirror_augment),
        "lgbm_reg": (
            dataclasses.asdict(lgbm_reg or LgbmReg())
            if _classifier_label_for(clf) == "lightgbm"
            else None
        ),
        "image_lane": lane.config.to_dict() if lane is not None else None,
    }
    if hasattr(clf, "feature_importances_"):
        importances = np.asarray(clf.feature_importances_, dtype=float)
        order = np.argsort(-importances)
        summary["top_features"] = [
            {"feature": x_all.columns[int(i)], "importance": float(importances[int(i)])}
            for i in order[:20]
        ]

    # Optional 3D embedding of the feature space, same contract as
    # train_model: a visualisation add-on that must never cost the model. A
    # cross-validated bundle could not carry one at all before, so the Review
    # tab had nothing to render for exactly the runs worth reviewing.
    embedding_artifact = None
    if embedding and embedding.lower() != "none":
        from glider.analysis.behavior import embedding as _embedding_mod

        try:
            embedding_artifact = _embedding_mod.fit_embedding(
                x_all, data.y, method=embedding, random_state=random_state
            )
        except Exception as e:  # noqa: BLE001 - never lose a fit over a chart
            warnings.warn(
                f"embedding fit failed ({e}); model saved without a 3D embedding view",
                stacklevel=2,
            )

    model = BehaviorModel(
        classifier=clf,
        feature_names=list(x_all.columns),
        spec=spec,
        window=window,
        stats=tuple(stats),
        fps=fps,
        classes=[str(c) for c in clf.classes_],
        training_summary=summary,
        library_versions=capture_library_versions(),
        embedding=embedding_artifact,
        image_lane=lane,
    )
    return cv_result, TrainResult(model=model, summary=summary)


@dataclasses.dataclass
class _CvData:
    """One assembled feature matrix plus the row metadata folding needs.

    ``sess`` groups rows by recording so folds split whole sessions;
    ``mirror`` marks augmented copies so they train but never score;
    ``frame`` is the within-session frame index, needed to stitch rows back
    into bouts for bout-level metrics.
    """

    x: pd.DataFrame
    y: pd.Series
    sess: np.ndarray
    mirror: np.ndarray
    frame: np.ndarray
    #: Rolling-window length these features were built with. Carried here so
    #: scoring can tell which rows have a window free of bout boundaries
    #: without the caller having to pass it twice.
    window: int = 1
    #: Per-row "trailing window lies inside one bout" flag, computed over
    #: every frame BEFORE rows were filtered or background was thinned (the
    #: same run counting evaluation uses). ``None`` recomputes it over the
    #: kept rows.
    clean: np.ndarray | None = None
    #: Raw image-lane rows per session; ``None`` when the lane is off. The lane
    #: columns are not in ``x``: each fold appends its own (see _CvLane).
    lane: _CvLane | None = None


def _assemble_for_cv(
    sessions: list[SessionPair],
    *,
    spec: FeatureSpec,
    window: int,
    stats: tuple[str, ...],
    fps: float,
    mirror_augment: bool,
    merge_map: dict[str, str] | None,
    exclude: set[str] | None,
    freq_features: bool,
    traj_features: bool,
    motion_features: bool,
    include_background: bool,
    background_class_name: str,
    background_ratio: float,
    random_state: int,
    image_lane: ImageLaneConfig | None = None,
) -> _CvData:
    """Feature matrix + per-row session / mirror / frame metadata.

    Split out of :func:`cross_validate_sessions` so the assembly can be paid
    for once and used twice — see :func:`cross_validate_and_train`. Reading
    thirty sessions is the dominant cost of both, and with
    ``motion_features`` it decodes every source video, so doing it twice for
    "measure, then fit" turned a ten-minute wait into twenty.
    """
    if not sessions:
        raise ValueError("cross-validation requires at least one session")
    if image_lane is not None and mirror_augment:
        raise ValueError(_LANE_MIRROR_REFUSAL)
    if motion_features and mirror_augment:
        raise ValueError(
            "motion features are not supported with mirror augmentation yet "
            "(the source video isn't mirrored)"
        )
    if spec.include_social:
        raise ValueError(
            "spec.include_social is not supported by cross-validation yet -- "
            "this assembly path never gathers the other animals a session "
            "needs `others` from, unlike train_model's _assemble_sessions. "
            "Train with train_model(spec=FeatureSpec(include_social=True), "
            "...) on a multi-animal session instead of cross_validate_sessions "
            "or cross_validate_and_train."
        )
    multi = [str(p) for p, _a in sessions if Path(p).parent.name.endswith("_animals")]
    if multi:
        # The annotations CSV for a multi-animal session holds EVERY animal's
        # zones, and this path loads it with no `individual` filter -- unlike
        # _assemble_sessions, which takes `individuals` and filters. So each
        # animal would be trained and scored against both animals' labels,
        # and with "fit a model on all sessions" ticked CrossValidateWorker
        # writes that mislabelled bundle to disk. A loud refusal beats a
        # silent wrong number.
        raise ValueError(
            "cross-validation does not support a multi-animal session yet: "
            f"{multi[0]} is a per-animal pose CSV, and the annotations beside "
            "it hold every animal's zones. This path has no way to say which "
            "animal is the subject, so it would train and score on both "
            "animals' labels at once. Use train_model(sessions=..., "
            "individuals=[...]), which filters each session's annotations to "
            "its own animal."
        )

    xs: list[pd.DataFrame] = []
    ys: list[pd.Series] = []
    sess_ids: list[np.ndarray] = []
    is_mirror: list[np.ndarray] = []
    frame_ids: list[np.ndarray] = []
    lane_raws: list[np.ndarray] = []
    for sidx, (pose_csv, ann_csv) in enumerate(sessions):
        pose = from_dlc_csv(Path(pose_csv), fps=fps)
        store = AnnotationStore.load_csv(Path(ann_csv))
        if image_lane is not None:
            lane_raws.append(_image_lane_raw(pose_csv, pose, spec, image_lane))
        variants = [(pose, False)]
        if mirror_augment:
            variants.append((_mirror_pose(pose), True))
        for variant, mirrored in variants:
            feats = compute_features(variant, spec=spec)
            if motion_features:
                feats = _append_motion(feats, pose_csv, variant, spec)
            windowed = apply_rolling(feats, window=window, stats=stats)
            if freq_features:
                spectral = apply_spectral_rolling(feats, window=window)
                windowed = pd.concat([windowed, spectral], axis=1)
            if traj_features:
                ba = spec.with_resolved_body_axis(variant.n_keypoints).body_axis
                traj = apply_trajectory_rolling(variant.xy, body_axis=ba, window=window)
                traj.index = windowed.index
                windowed = pd.concat([windowed, traj], axis=1)
            labels, _groups = build_label_and_group_series(
                store, n_frames=variant.n_frames, merge_map=merge_map, exclude=exclude
            )
            xs.append(windowed)
            ys.append(labels)
            sess_ids.append(np.full(len(windowed), sidx, dtype=int))
            is_mirror.append(np.full(len(windowed), mirrored, dtype=bool))
            # Per-row frame index within the session — needed to stitch
            # consecutive frames back into bouts for bout-level metrics.
            frame_ids.append(np.arange(len(windowed), dtype=int))

    x_all = pd.concat(xs, axis=0, ignore_index=True)
    y_all = pd.concat(ys, axis=0, ignore_index=True)
    sess_all = np.concatenate(sess_ids)
    mirror_all = np.concatenate(is_mirror)
    frame_all_rows = np.concatenate(frame_ids)

    # Promote unannotated frames to a background class so the held-out
    # folds can measure target false-positives on "nothing" frames.
    if include_background:
        if not background_class_name:
            raise ValueError("background_class_name must be non-empty")
        y_all = y_all.where(y_all != "", background_class_name)

    # Clean-window runs are counted over EVERY frame, before the NaN-feature
    # rows at a session start and the thinned background are removed. Counting
    # over kept rows instead dropped an extra window-1 rows after each session
    # start or NaN gap (evaluation counts over all frames), and thinned
    # background almost never has window-1 consecutive survivors, so it was
    # never scored at all.
    clean_all = _clean_window_rows(
        y_all.to_numpy(), sess_all, frame_all_rows, window, mirror=mirror_all
    )

    keep = ((y_all != AMBIGUOUS) & ~_nan_rows(x_all)).to_numpy()
    if not include_background:
        keep = keep & (y_all != "").to_numpy()
    x = x_all.loc[keep].reset_index(drop=True)
    y = y_all.loc[keep].reset_index(drop=True)
    sess = sess_all[keep]
    mirror = mirror_all[keep]
    frame = frame_all_rows[keep]
    clean = clean_all[keep]

    # Subsample background to background_ratio × the largest behavior class
    # (same policy as train_model). The survivors stay a representative
    # random sample, so the false-alarm rate measured on held-out folds is
    # unbiased even though absolute background counts are capped.
    if include_background and background_ratio > 0:
        bg_mask = (y == background_class_name).to_numpy()
        non_bg = y[~bg_mask].value_counts()
        if len(non_bg) and int(bg_mask.sum()) > 0:
            cap = max(1, int(round(background_ratio * int(non_bg.iloc[0]))))
            if int(bg_mask.sum()) > cap:
                rng = np.random.default_rng(random_state)
                keep_bg = rng.choice(np.flatnonzero(bg_mask), size=cap, replace=False)
                sel = np.concatenate([np.flatnonzero(~bg_mask), keep_bg])
                sel.sort()
                x = x.iloc[sel].reset_index(drop=True)
                y = y.iloc[sel].reset_index(drop=True)
                sess = sess[sel]
                mirror = mirror[sel]
                frame = frame[sel]
                clean = clean[sel]

    lane = _CvLane(image_lane, lane_raws) if image_lane is not None else None
    return _CvData(
        x=x, y=y, sess=sess, mirror=mirror, frame=frame, window=window, clean=clean, lane=lane
    )


def _run_cv_folds(
    data: _CvData,
    *,
    n_folds: int,
    n_estimators: int,
    random_state: int,
    class_weight: str | None,
    classifier_type: str,
    lgbm_reg: LgbmReg | None,
    include_background: bool,
    background_class_name: str,
    threshold_curve: bool,
    support_floor: int = DEFAULT_SUPPORT_FLOOR,
) -> dict[str, Any]:
    """Fold, fit, and score an already-assembled matrix.

    The half of cross-validation that is cheap. Separated from
    :func:`_assemble_for_cv` so the expensive half can be shared.
    """
    from sklearn.metrics import f1_score
    from sklearn.model_selection import GroupKFold

    x, y = data.x, data.y
    sess, mirror, frame = data.sess, data.mirror, data.frame
    scorable = data.clean
    if scorable is None:
        scorable = _clean_window_rows(y.to_numpy(), sess, frame, data.window, mirror=mirror)

    n_unique = int(len(np.unique(sess)))
    if n_unique < 2:
        raise ValueError(
            f"need at least 2 sessions with usable labels for cross-validation; got {n_unique}"
        )
    n_splits = min(n_folds, n_unique)

    gkf = GroupKFold(n_splits=n_splits)
    fold_acc: list[float] = []
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    # Every un-mirrored held-out row, window-contaminated ones included: bouts
    # are stitched from these so a true bout shorter than the window still
    # counts (the clean-window filter would erase it and inflate recall).
    bout_sess: list[np.ndarray] = []
    bout_frame: list[np.ndarray] = []
    bout_true: list[np.ndarray] = []
    bout_pred: list[np.ndarray] = []
    all_proba: list[tuple[np.ndarray, list]] = []  # (proba, fold class order)
    for train_idx, test_idx in gkf.split(x, y, groups=sess):
        # Score only on un-mirrored rows of the held-out session(s), and only
        # where the trailing feature window lies inside one bout -- see
        # _clean_window_rows. Training still sees every row.
        real_idx = test_idx[~mirror[test_idx]]
        clean_sel = scorable[real_idx]
        eval_idx = real_idx[clean_sel]
        if len(eval_idx) == 0:
            continue
        clf = _build_classifier(
            classifier_type=classifier_type,
            n_estimators=n_estimators,
            random_state=random_state,
            class_weight=class_weight,
            lgbm_reg=lgbm_reg,
        )
        xf = x
        if data.lane is not None:
            # This fold's PCA, fitted without the held-out session(s).
            fold_lane = data.lane.fit(np.unique(sess[train_idx]))
            xf = data.lane.join(x, fold_lane, sess, frame)
        clf.fit(xf.iloc[train_idx], y.iloc[train_idx])
        real_pred = clf.predict(xf.iloc[real_idx])
        y_true = y.iloc[eval_idx].to_numpy()
        y_pred = real_pred[clean_sel]
        fold_acc.append(float((y_pred == y_true).mean()))
        all_true.append(y_true)
        all_pred.append(y_pred)
        bout_sess.append(sess[real_idx])
        bout_frame.append(frame[real_idx])
        bout_true.append(y.iloc[real_idx].to_numpy())
        bout_pred.append(real_pred)
        if threshold_curve:
            all_proba.append((clf.predict_proba(xf.iloc[eval_idx]), [str(c) for c in clf.classes_]))

    # Aggregate per-class metrics + confusion over ALL folds. GroupKFold
    # test sets are disjoint and cover every kept row exactly once, so
    # pooling predictions is a clean full-dataset cross-session estimate.
    per_class_metrics: dict[str, dict[str, float]] = {}
    confusion: dict[str, Any] = {}
    false_alarm_rate: float | None = None
    if all_true:
        from sklearn.metrics import (
            confusion_matrix as _confusion,
        )
        from sklearn.metrics import (
            precision_recall_fscore_support,
        )

        y_true_all = np.concatenate(all_true)
        y_pred_all = np.concatenate(all_pred)
        # False-alarm rate: of true-background frames, the fraction
        # predicted as some (non-background) behavior — the deployable
        # detector's headline "fires on nothing" rate.
        if include_background:
            true_bg = y_true_all == background_class_name
            if int(true_bg.sum()) > 0:
                false_alarm_rate = float((y_pred_all[true_bg] != background_class_name).mean())
        labels_seen = sorted(set(y_true_all.tolist()) | set(y_pred_all.tolist()))
        precision, recall, f1s, support = precision_recall_fscore_support(
            y_true_all, y_pred_all, labels=labels_seen, zero_division=0
        )
        for lab, p, r, f, sup in zip(labels_seen, precision, recall, f1s, support, strict=False):
            per_class_metrics[str(lab)] = {
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
                "support": int(sup),
            }
        cm = _confusion(y_true_all, y_pred_all, labels=labels_seen)
        confusion = {
            "labels": [str(lab) for lab in labels_seen],
            "matrix": cm.tolist(),
        }

    # Macro F1 under evaluation's rule: only classes with >= support_floor
    # pooled true frames count. Each fold averages those classes that are
    # actually present in its test truth, so a class a fold never held no
    # longer scores 0 there (fold composition, not the model).
    macro_classes = [c for c, m in per_class_metrics.items() if m["support"] >= support_floor]
    thin_classes = [c for c in per_class_metrics if c not in macro_classes]
    pooled_macro = (
        float(np.mean([per_class_metrics[c]["f1"] for c in macro_classes]))
        if macro_classes
        else None
    )
    fold_f1: list[float] = []
    for y_true, y_pred in zip(all_true, all_pred, strict=True):
        present = [c for c in macro_classes if (y_true == c).any()]
        if present:
            fold_f1.append(
                float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))
            )

    # Per-class probability-threshold curves (one-vs-rest). For each class,
    # sweep the firing threshold and report recall, precision, and the
    # fires-on-rest rate (FP against confirmed non-target labels). This is
    # the operating curve you pick a deployment threshold from — built only
    # from confirmed labels, so sparse/sampled annotation can't poison it.
    threshold_curves: dict[str, list[dict[str, float]]] = {}
    tuned: dict[str, Any] = {}
    if threshold_curve and all_proba:
        col = {c: i for i, c in enumerate([str(lab) for lab in labels_seen])}
        aligned = []
        for proba, classes in all_proba:
            m = np.zeros((proba.shape[0], len(labels_seen)))
            for j, c in enumerate(classes):
                m[:, col[c]] = proba[:, j]
            aligned.append(m)
        proba_all = np.concatenate(aligned, axis=0)
        thresholds = [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        for c in (str(lab) for lab in labels_seen):
            p = proba_all[:, col[c]]
            pos = y_true_all == c
            n_pos = int(pos.sum())
            n_neg = int((~pos).sum())
            rows: list[dict[str, float]] = []
            for t in thresholds:
                fire = p >= t
                tp = int((fire & pos).sum())
                fp = int((fire & ~pos).sum())
                rows.append(
                    {
                        "threshold": t,
                        "recall": tp / n_pos if n_pos else 0.0,
                        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
                        "fires_on_rest": fp / n_neg if n_neg else 0.0,
                    }
                )
            threshold_curves[c] = rows
        tuned = _tuned_threshold_eval(
            proba_all, y_true_all, [str(lab) for lab in labels_seen], thresholds
        )

    # Bout-level recall: per-frame metrics understate how many behavior
    # BOUTS the model catches, because a partially-detected bout is still a
    # detected bout once predictions are smoothed at inference. Stitch the
    # held-out predictions back into bouts and report what fraction are hit.
    bouts: dict[str, dict[str, float]] = {}
    if all_true:
        bouts = bout_metrics(
            np.concatenate(bout_sess),
            np.concatenate(bout_frame),
            np.concatenate(bout_true),
            np.concatenate(bout_pred),
        )

    acc = np.array(fold_acc, dtype=float)
    f1 = np.array(fold_f1, dtype=float)
    return {
        "n_folds": len(fold_acc),
        "n_sessions": n_unique,
        "fold_accuracies": fold_acc,
        "fold_macro_f1": fold_f1,
        "mean_accuracy": float(acc.mean()) if len(acc) else None,
        "std_accuracy": float(acc.std()) if len(acc) else None,
        "mean_macro_f1": float(f1.mean()) if len(f1) else None,
        # Pooled over every fold's predictions, same definition as
        # evaluate_model's macro_f1, so the two are directly comparable.
        "macro_f1": pooled_macro,
        "macro_classes": macro_classes,
        "thin_classes": thin_classes,
        "support_floor": int(support_floor),
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": confusion,
        "false_alarm_rate": false_alarm_rate,
        "background_class_name": background_class_name if include_background else None,
        "threshold_curves": threshold_curves,
        "tuned_thresholds": tuned,
        "bout_metrics": bouts,
        "n_rows_kept": int(len(y)),
        # Rows the metrics were actually computed on. Lower than n_rows_kept by
        # the frames whose trailing window crossed a bout boundary (and by the
        # mirrored copies, which train but never score), so a reader is not
        # invited to divide by the wrong denominator.
        "n_rows_scored": int(sum(len(t) for t in all_true)),
    }


def _clean_window_rows(
    y: np.ndarray,
    sess: np.ndarray,
    frame: np.ndarray,
    window: int,
    mirror: np.ndarray | None = None,
) -> np.ndarray:
    """Rows whose whole trailing feature window sits inside one bout.

    The rolling window is causal: row *i*'s features summarise frames
    ``i-window+1 .. i``. For the first ``window-1`` frames of a bout that span
    still covers the *previous* behavior, so the model is asked to name a
    behavior from features that mostly describe a different one. Scoring those
    measures where the annotator drew the boundary, not the classifier.

    Only the leading edge is affected -- the end of a bout is fine, its window
    lies wholly inside it. Roughly ``(window-1)/mean_bout_length`` of frames go:
    on 25-frame bouts at window 8 that is about a quarter, and they are frames
    no model can get right by construction.

    Training is deliberately left alone. A partly-filled window is still a real
    input the deployed model will meet, and dropping those rows would shrink
    the training set for no gain.
    """
    # Mirror augmentation appends a second copy of a session under the SAME
    # session id and the SAME frame numbers. Without splitting on it, sorting
    # by (session, frame) interleaves the copies -- frame 0 real, frame 0
    # mirror, frame 1 real -- so no row ever follows its own predecessor, no
    # run reaches window-1, and every fold scores nothing.
    mir = np.zeros(len(y), dtype=bool) if mirror is None else np.asarray(mirror, dtype=bool)
    order = np.lexsort((frame, mir, sess))
    ys, ss, fs, ms = y[order], sess[order], frame[order], mir[order]
    # A row continues the previous one when it is the next frame of the same
    # session and the same copy, carrying the same label; anything else
    # restarts the run.
    same = np.zeros(len(ys), dtype=bool)
    if len(ys) > 1:
        same[1:] = (
            (ss[1:] == ss[:-1])
            & (ms[1:] == ms[:-1])
            & (fs[1:] == fs[:-1] + 1)
            & (ys[1:] == ys[:-1])
        )
    run = np.zeros(len(ys), dtype=int)
    for i in range(1, len(ys)):
        run[i] = run[i - 1] + 1 if same[i] else 0
    out = np.zeros(len(ys), dtype=bool)
    out[order] = run >= window - 1
    return out


def bout_metrics(
    sess: np.ndarray,
    frame: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Bout-level detection recall, precision, and F1 per behavior.

    Public because :mod:`glider.analysis.behavior.evaluation` scores saved
    models with it. Evaluation and cross-validation must agree on what counts
    as a detected bout, so they share one definition rather than keeping two
    that can drift apart.

    A *bout* is a maximal run of consecutive frames (within one session)
    sharing the same label. Two views:

    * **Recall** — over *true* bouts (a stand-in for annotated zones): a
      true bout of behavior ``X`` counts as detected at criterion ``c`` if
      ``>= c`` of its frames were predicted ``X``.
    * **Precision** — over *predicted* bouts: a predicted ``X`` bout counts
      as correct at criterion ``c`` if ``>= c`` of its frames are truly
      ``X``. This is what recall alone can't see — bouts the model
      hallucinates.
    * **F1** — harmonic mean of the two at each criterion.

    Criteria: ``any`` (≥1 frame), ``25`` (≥25%), ``50`` (majority). Uses
    argmax predictions, so it's conservative — a tuned firing threshold
    would shift these.
    """
    order = np.lexsort((frame, sess))
    s, f, t, p = sess[order], frame[order], y_true[order], y_pred[order]
    n = len(s)

    def _bouts(label: np.ndarray, other: np.ndarray) -> dict[str, list[int]]:
        """Per-behavior [count, hit_any, hit_25, hit_50], where a bout is a
        run of constant ``label`` and a 'hit' is the fraction of its frames
        whose ``other`` array equals that behavior."""
        agg: dict[str, list[int]] = {}
        i = 0
        while i < n:
            j = i + 1
            while j < n and s[j] == s[i] and f[j] == f[j - 1] + 1 and label[j] == label[i]:
                j += 1
            beh = str(label[i])
            frac = float((other[i:j] == label[i]).mean())
            a = agg.setdefault(beh, [0, 0, 0, 0])
            a[0] += 1
            if frac > 0:
                a[1] += 1
            if frac >= 0.25:
                a[2] += 1
            if frac >= 0.5:
                a[3] += 1
            i = j
        return agg

    true_bouts = _bouts(t, p)  # recall: true runs hit by predictions
    pred_bouts = _bouts(p, t)  # precision: predicted runs that are correct

    def _f1(prec: float, rec: float) -> float:
        return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    out: dict[str, dict[str, float]] = {}
    for beh, a in true_bouts.items():
        nt = a[0]
        rec = {"any": a[1] / nt, "25": a[2] / nt, "50": a[3] / nt}
        pb = pred_bouts.get(beh, [0, 0, 0, 0])
        npb = pb[0]
        prec = {k: (pb[idx] / npb if npb else 0.0) for k, idx in (("any", 1), ("25", 2), ("50", 3))}
        out[beh] = {
            "n_bouts": nt,
            "n_pred_bouts": npb,
            "recall_any": rec["any"],
            "recall_25": rec["25"],
            "recall_50": rec["50"],
            "precision_any": prec["any"],
            "precision_25": prec["25"],
            "precision_50": prec["50"],
            "f1_any": _f1(prec["any"], rec["any"]),
            "f1_25": _f1(prec["25"], rec["25"]),
            "f1_50": _f1(prec["50"], rec["50"]),
        }
    return out


def _tuned_threshold_eval(
    proba_all: np.ndarray,
    y_true: np.ndarray,
    labels: list[str],
    grid: list[float],
) -> dict[str, Any]:
    """Pick the F1-maximizing one-vs-rest threshold per class, then score
    the combined decision rule against the argmax baseline.

    Combined rule: a frame fires the highest-probability class that clears
    its OWN threshold; if none clear theirs, it abstains ("unknown"). This
    lets a clean minority class (e.g. dig) fire low while a noisy class
    sits high — something one global threshold + argmax can't do.

    Returns the per-class thresholds, the tuned per-class precision/recall/
    F1, the tuned vs argmax macro-F1, and the abstain rate. NOTE: the
    thresholds are chosen on the same pooled data they're scored on, so the
    tuned macro-F1 is mildly optimistic — read it as the rebalancing
    ceiling, not a held-out number.
    """
    y_true = np.asarray(y_true)
    thr: dict[str, float] = {}
    for j, c in enumerate(labels):
        p = proba_all[:, j]
        pos = y_true == c
        n_pos = int(pos.sum())
        best_f1, best_t = -1.0, 0.5
        for t in grid:
            fire = p >= t
            tp = int((fire & pos).sum())
            fp = int((fire & ~pos).sum())
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / n_pos if n_pos else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            if f1 > best_f1:
                best_f1, best_t = f1, t
        thr[c] = float(best_t)

    lab_arr = np.array(labels)
    thr_vec = np.array([thr[c] for c in labels])
    above = proba_all >= thr_vec
    masked = np.where(above, proba_all, -np.inf)
    pred = np.where(above.any(axis=1), lab_arr[np.argmax(masked, axis=1)], "__unknown__")
    argmax_pred = lab_arr[np.argmax(proba_all, axis=1)]

    def _f1(pred_arr: np.ndarray, c: str) -> tuple[float, float, float]:
        tp = int(((pred_arr == c) & (y_true == c)).sum())
        fp = int(((pred_arr == c) & (y_true != c)).sum())
        fn = int(((pred_arr != c) & (y_true == c)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        return prec, rec, f1

    per_class: dict[str, dict[str, float]] = {}
    tuned_f1s, argmax_f1s = [], []
    for c in labels:
        prec, rec, f1 = _f1(pred, c)
        per_class[c] = {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "threshold": thr[c],
        }
        tuned_f1s.append(f1)
        argmax_f1s.append(_f1(argmax_pred, c)[2])
    return {
        "thresholds": thr,
        "per_class": per_class,
        "macro_f1": float(np.mean(tuned_f1s)) if tuned_f1s else 0.0,
        "argmax_macro_f1": float(np.mean(argmax_f1s)) if argmax_f1s else 0.0,
        "abstain_rate": float((pred == "__unknown__").mean()),
    }


def _build_classifier(
    *,
    classifier_type: str,
    n_estimators: int,
    random_state: int,
    class_weight: str | None,
    lgbm_reg: LgbmReg | None = None,
    require: bool = False,
):
    """Construct an RF or LightGBM classifier. Falls back to RF if
    LightGBM is requested but not installed, unless ``require`` is True
    (used by the hybrid model, which hard-requires LightGBM)."""
    classifier_type = (classifier_type or "rf").lower()
    if classifier_type == "lightgbm":
        try:
            from lightgbm import LGBMClassifier

            reg = lgbm_reg or LgbmReg()
            return LGBMClassifier(
                n_estimators=n_estimators,
                random_state=random_state,
                n_jobs=-1,
                class_weight=class_weight,
                num_leaves=reg.num_leaves,
                min_child_samples=reg.min_child_samples,
                colsample_bytree=reg.feature_fraction,
                subsample=reg.bagging_fraction,
                subsample_freq=1 if reg.bagging_fraction < 1.0 else 0,
                reg_lambda=reg.reg_lambda,
                learning_rate=reg.learning_rate,
                max_depth=reg.max_depth,
                min_split_gain=reg.min_split_gain,
                verbosity=-1,
            )
        except ImportError as e:
            if require:
                raise RuntimeError(
                    "lightgbm is required for the hybrid model; pip install lightgbm"
                ) from e
            import warnings

            warnings.warn(
                "lightgbm not installed; falling back to RandomForestClassifier. "
                "pip install lightgbm to enable.",
                stacklevel=2,
            )
            classifier_type = "rf"
    if classifier_type != "rf":
        raise ValueError(
            f"unknown classifier_type {classifier_type!r}; expected 'rf' or 'lightgbm'"
        )
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
        class_weight=class_weight,
    )


def _classifier_label_for(clf) -> str:
    """Friendly name for the classifier (used in the training summary)."""
    name = type(clf).__name__
    if name == "RandomForestClassifier":
        return "rf"
    if name == "LGBMClassifier":
        return "lightgbm"
    return name
