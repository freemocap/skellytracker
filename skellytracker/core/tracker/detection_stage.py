from __future__ import annotations

from contextlib import ExitStack

import concurrent.futures
import time
from dataclasses import dataclass, field, replace

from numpy.typing import NDArray
import numpy as np

from skellytracker.core.config.detection_stage_config import DetectionStageConfig
from skellytracker.core.data_primitives import BoundingBox, Keypoints
from skellytracker.core.detectors.detection_context import DetectionContext
from skellytracker.core.detectors.detector_base_classes import (
    KeypointDetector,
    ObjectDetector,
    build_keypoint_detector,
    build_object_detector,
)
from skellytracker.core.data_primitives.observation import StageObservation
from skellytracker.core.sessions.session import Session
from skellytracker.core.temporal_processing.bbox_policy import BBoxPolicy, predict_bbox_from_keypoints
from skellytracker.core.temporal_processing.bbox_smoothing import apply_bbox_one_euro
from skellytracker.core.temporal_processing.temporal_processing_config import BBoxSmoothingConfig
from skellytracker.core.temporal_processing.keypoint_filtering import (
    KalmanFilter,
    OneEuroFilter,
    make_keypoint_filter,
)
from skellytracker.core.temporal_processing.keypoint_reset_policy import KeypointResetPolicy
from skellytracker.core.tracker.tracker_state import BBoxSmoothingState, KeypointSmoothingState, StageState


@dataclass
class RawStageDetection:
    """A candidate person's raw (pre-smoothing) detection at one DetectionStage.

    Produced by DetectionStage.detect_raw_at_bbox() and consumed by
    DetectionStage.finalize_track() once cross-frame association has decided
    which person track (if any) this candidate belongs to — carrying the crop
    forward avoids re-running inference for the winning match.
    """

    bbox: BoundingBox
    crop: NDArray[np.uint8]
    crop_bbox: BoundingBox
    keypoints: list[Keypoints]
    source_image: NDArray[np.uint8]


@dataclass
class DetectionStage:
    """Compositional unit of the detection pipeline.

    Binds one optional ObjectDetector with one or more KeypointDetectors.
    Child stages receive the same source image and image-space keypoints and run
    their own detection subtree, enabling hierarchical top-down pipelines
    (e.g., body stage → face child stage).

    Temporal processing (bbox reuse policy, One Euro crop smoothing, one-euro keypoint
    filtering) is configured per stage and applied inside run() using StageState.
    """

    name: str
    keypoint_detectors: list[KeypointDetector]
    object_detector: ObjectDetector | None = None
    children: list[DetectionStage] = field(default_factory=list)
    bbox_policy: BBoxPolicy = field(default_factory=BBoxPolicy)
    bbox_smoothing: BBoxSmoothingConfig | None = None
    keypoint_filter: OneEuroFilter | KalmanFilter | None = None
    keypoint_reset_policy: KeypointResetPolicy = field(default_factory=KeypointResetPolicy)
    # Per-camera detector instances for non-ONNX (stateful) keypoint detectors.
    # Index matches keypoint_detectors; inner dict maps cam_id → detector instance.
    # Populated lazily in run_batch so each camera stream gets its own state.
    _cam_kp_detectors: list[dict[str, KeypointDetector]] = field(
        default_factory=list, init=False, repr=False
    )
    # Persistent thread pool for run_batch's per-camera parallelism (preprocess +
    # non-ONNX detection). Created lazily on first use and reused across frames —
    # avoids the OS thread spawn/teardown cost of a fresh pool every call. Sized
    # once from the first batch's camera count, which is assumed stable for the
    # life of this stage.
    _executor: concurrent.futures.ThreadPoolExecutor | None = field(
        default=None, init=False, repr=False
    )

    def __post_init__(self) -> None:
        self._cam_kp_detectors = [{} for _ in self.keypoint_detectors]

    def _get_executor(self, max_workers: int) -> concurrent.futures.ThreadPoolExecutor:
        if self._executor is None:
            self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
        return self._executor

    def run(
        self,
        image: NDArray[np.uint8],
        state: StageState,
        parent_keypoints: Keypoints | None = None,
        context: DetectionContext | None = None,
    ) -> tuple[StageObservation, StageState]:
        """Run this stage and all child stages.

        Args:
            image: Source image, in the same coordinate system as parent_keypoints.
            state: Current temporal state for this stage.
            parent_keypoints: Keypoints from the parent stage, available for
                              computing crop regions (e.g., wrist → hand crop).

        Returns:
            (StageObservation, updated StageState)
        """
        frame_number = context.frame_number if context is not None else 0
        dt = _dt_from_context(context, state)

        bbox_state = state.bbox_state
        detector_ran = False
        if self.object_detector is not None:
            if image.size == 0:
                # Degenerate parent crop (e.g. an ancestor's keypoint-derived
                # box landed fully outside the frame) — nothing to detect.
                bboxes = []
            elif self.bbox_policy.should_redetect(frame_number, state):
                bboxes = self.object_detector.detect(image, context, parent_keypoints)
                bbox_state = replace(bbox_state,
                    keypoint_tracked_bbox=None,
                    last_detection_frame=frame_number,
                    last_detected_bbox=bboxes[0] if bboxes else None,
                )
                detector_ran = True
            else:
                predicted = self.bbox_policy.predict_bbox(state)
                bboxes = [predicted] if predicted is not None else []
        else:
            h, w = image.shape[:2]
            bboxes = [BoundingBox.full_image(h, w)]

        raw_bbox = bboxes[0] if bboxes else None

        smoothed_bbox, bbox_state = self._smooth_bbox(raw_bbox, bbox_state, dt)

        h, w = image.shape[:2]
        crop_bbox = smoothed_bbox.clipped_pixels(h, w) if smoothed_bbox is not None else None
        crop = crop_bbox.to_crop(image) if crop_bbox is not None else image[:0, :0]
        raw_keypoints, updated_misses, updated_resets = self._detect_raw_keypoints(
            crop, crop_bbox, state, context
        )

        if self.bbox_policy.keypoint_bbox_expansion is not None:
            measured = any(self._has_pose_extent(points) for points in raw_keypoints)
            bbox_state = replace(bbox_state, pose_measured=measured,
                                 retry_after_loss=state.bbox_state.pose_measured and not measured)

        merged, updated_kp_states = self._smooth_keypoints(raw_keypoints, state, dt)

        # Refresh the keypoint-tracked bbox every frame (detect or skip) from
        # this frame's actual keypoints — see BBoxSmoothingState.keypoint_tracked_bbox.
        if self.bbox_policy.keypoint_bbox_expansion is not None and merged is not None and crop_bbox is not None:
            fresh_tracked = predict_bbox_from_keypoints(
                merged,
                self.bbox_policy.keypoint_bbox_expansion,
                self.bbox_policy.keypoint_bbox_min_visibility,
            )
            if fresh_tracked is not None:
                bbox_state = replace(bbox_state, keypoint_tracked_bbox=fresh_tracked)

        # Parent keypoints have already been translated to source-image coordinates.
        # Children must crop that same image, not index a smaller parent crop.
        child_observations, updated_child_states = self._run_children(image, state, merged, context)

        obs = StageObservation(
            name=self.name,
            bounding_boxes=[crop_bbox] if crop_bbox is not None else [],
            keypoints=merged,
            children=child_observations,
            detector_ran=detector_ran,
        )
        updated_state = StageState(
            last_timestamp_ms=context.timestamp_ms if context is not None else None,
            bbox_state=bbox_state,
            keypoint_states=updated_kp_states,
            child_states=updated_child_states,
            last_keypoints=merged,
            consecutive_misses=updated_misses,
            consecutive_resets=updated_resets,
        )
        return obs, updated_state

    def _has_pose_extent(self, points: Keypoints) -> bool:
        """A reusable pose needs measured, visible points spanning both image axes."""
        valid = (np.isfinite(points.xyz).all(axis=1) & (points.visibility > 0)
                 & (points.visibility >= self.bbox_policy.keypoint_bbox_min_visibility))
        xy = points.xy[valid]
        return len(xy) >= 2 and bool(np.all(np.ptp(xy, axis=0) > 0))

    def _smooth_bbox(self, raw_bbox: BoundingBox | None,
                     bbox_state: BBoxSmoothingState, dt: float | None):
        if self.bbox_smoothing is not None:
            return apply_bbox_one_euro(raw_bbox, bbox_state, self.bbox_smoothing, dt)
        return raw_bbox, replace(bbox_state, smooth_bbox=raw_bbox)

    def _detect_raw_keypoints(
        self,
        crop: NDArray[np.uint8],
        crop_bbox: BoundingBox | None,
        state: StageState,
        context: DetectionContext | None,
    ) -> tuple[list[Keypoints], list[int], list[int]]:
        """Run all keypoint_detectors on `crop`, translate to full-frame coords,
        and apply miss-driven detector-reset bookkeeping — no temporal smoothing.

        `state` supplies the consecutive-miss/-reset history used by the reset
        policy. Passing a fresh (empty) StageState — as MultiPersonTracker does
        when probing candidate boxes ahead of track association — effectively
        disables the reset policy for that call, since it has no miss history
        to act on yet.
        """
        raw_keypoints = self._detect_and_translate(crop, crop_bbox, context)
        updated_misses, updated_resets = self._apply_reset_policy(raw_keypoints, state)
        return raw_keypoints, updated_misses, updated_resets

    def _detect_and_translate(
        self,
        crop: NDArray[np.uint8],
        crop_bbox: BoundingBox | None,
        context: DetectionContext | None,
    ) -> list[Keypoints]:
        """Run all keypoint_detectors on `crop` and translate to full-frame coords.

        A degenerate (zero-area) crop — e.g. a keypoint-derived child crop
        (wrist → hand) whose box landed fully outside the frame — is treated
        as "nothing detected" rather than handed to a detector, which would
        crash on an empty image.
        """
        raw_keypoints: list[Keypoints] = []
        for detector in self.keypoint_detectors:
            if crop.size == 0:
                kpts = Keypoints.empty(detector.point_names)
            else:
                kpts = detector.detect(crop, context)
            if crop_bbox is not None:
                kpts = kpts.translated(crop_bbox.x1, crop_bbox.y1)
            raw_keypoints.append(kpts)
        return raw_keypoints

    def _apply_reset_policy(
        self,
        raw_keypoints: list[Keypoints],
        state: StageState,
    ) -> tuple[list[int], list[int]]:
        """Miss-driven detector-reset bookkeeping, given already-detected keypoints.

        Reset detector's internal temporal state after a run of misses (e.g.
        MediaPipe VIDEO-mode tracking getting silently stuck). Checked before
        any confidence filtering — a raw zero-keypoint result is what defines
        a miss here. consecutive_resets backs off the effective threshold each
        time a reset fires with no real detection in between, so a subject
        genuinely out of frame doesn't trigger a reset every
        max_consecutive_misses frames forever; it's cleared by any real
        (non-empty) detection.
        """
        updated_misses: list[int] = []
        updated_resets: list[int] = []
        for i, (detector, kpts) in enumerate(zip(self.keypoint_detectors, raw_keypoints, strict=True)):
            prev_misses = state.consecutive_misses[i] if i < len(state.consecutive_misses) else 0
            prev_resets = state.consecutive_resets[i] if i < len(state.consecutive_resets) else 0
            if kpts.n_valid == 0:
                misses = prev_misses + 1
                resets = prev_resets
            else:
                misses = 0
                resets = 0
            if self.keypoint_reset_policy.should_reset(misses, resets):
                detector.reset_temporal_state()
                misses = 0
                resets = resets + 1
            updated_misses.append(misses)
            updated_resets.append(resets)
        return updated_misses, updated_resets

    def _smooth_keypoints(
        self,
        raw_keypoints: list[Keypoints],
        state: StageState,
        dt: float | None,
    ) -> tuple[Keypoints | None, list[KeypointSmoothingState]]:
        """Apply this stage's keypoint temporal filter per detector, then merge."""
        smoothed: list[Keypoints] = []
        updated_kp_states: list[KeypointSmoothingState] = []
        for i, kpts in enumerate(raw_keypoints):
            kp_state = (
                state.keypoint_states[i]
                if i < len(state.keypoint_states)
                else KeypointSmoothingState()
            )
            if dt is None:
                kp_state = KeypointSmoothingState()
            elif self.keypoint_filter is not None:
                kpts, kp_state = self.keypoint_filter.smooth(kpts, kp_state, dt)
            smoothed.append(kpts)
            updated_kp_states.append(kp_state)
        merged = (smoothed[0] if len(smoothed) == 1
                  else Keypoints.concatenate(smoothed) if smoothed else None)
        return merged, updated_kp_states

    def _run_children(
        self,
        source_image: NDArray[np.uint8],
        state: StageState,
        parent_keypoints: Keypoints | None,
        context: DetectionContext | None,
    ) -> tuple[dict[str, StageObservation], dict[str, StageState]]:
        child_observations: dict[str, StageObservation] = {}
        updated_child_states: dict[str, StageState] = {}
        for child in self.children:
            child_state = state.child_states.get(child.name, StageState())
            child_obs, child_state = child.run(
                source_image, child_state, parent_keypoints=parent_keypoints, context=context
            )
            child_observations[child.name] = child_obs
            updated_child_states[child.name] = child_state
        return child_observations, updated_child_states

    def detect_raw_at_bbox(
        self,
        image: NDArray[np.uint8],
        bbox: BoundingBox,
        context: DetectionContext | None = None,
    ) -> RawStageDetection:
        """Crop at an externally supplied bbox and run this stage's own keypoint
        detectors (no smoothing, no children) — used by MultiPersonTracker to
        probe each frame's candidate person boxes ahead of track association,
        without committing to any track's temporal state yet.
        """
        h, w = image.shape[:2]
        crop_bbox = bbox.clipped_pixels(h, w)
        crop = crop_bbox.to_crop(image)
        raw_keypoints = self._detect_and_translate(crop, crop_bbox, context)
        return RawStageDetection(bbox=bbox, crop=crop, crop_bbox=crop_bbox,
                                 keypoints=raw_keypoints, source_image=image)

    def finalize_track(
        self,
        raw_detection: RawStageDetection,
        state: StageState,
        context: DetectionContext | None = None,
    ) -> tuple[StageObservation, StageState]:
        """Apply this stage's temporal smoothing + reset policy + child stages to a
        raw candidate detection matched to a specific person track.

        Reuses the keypoints already computed by detect_raw_at_bbox (no repeat
        inference); only bbox filtering, keypoint filtering, reset-policy bookkeeping,
        and child-stage recursion are (re-)applied here, now keyed to the
        track's own accumulated StageState.
        """
        dt = _dt_from_context(context, state)

        # Reset-policy bookkeeping is recomputed here (against the track's real
        # miss history) from the keypoints detect_raw_at_bbox already produced —
        # no repeat inference.
        updated_misses, updated_resets = self._apply_reset_policy(raw_detection.keypoints, state)

        smoothed_bbox, bbox_state = self._smooth_bbox(raw_detection.bbox, state.bbox_state, dt)
        merged, updated_kp_states = self._smooth_keypoints(raw_detection.keypoints, state, dt)

        if self.bbox_policy.keypoint_bbox_expansion is not None and merged is not None:
            fresh_tracked = predict_bbox_from_keypoints(
                merged,
                self.bbox_policy.keypoint_bbox_expansion,
                self.bbox_policy.keypoint_bbox_min_visibility,
            )
            if fresh_tracked is not None:
                bbox_state = replace(bbox_state, keypoint_tracked_bbox=fresh_tracked)
        elif smoothed_bbox is not None:
            bbox_state = replace(bbox_state, last_detected_bbox=raw_detection.bbox)

        child_observations, updated_child_states = self._run_children(
            raw_detection.source_image, state, merged, context
        )

        obs = StageObservation(
            name=self.name,
            bounding_boxes=[raw_detection.crop_bbox],
            keypoints=merged,
            children=child_observations,
            detector_ran=True,
        )
        updated_state = StageState(
            last_timestamp_ms=context.timestamp_ms if context is not None else None,
            bbox_state=bbox_state,
            keypoint_states=updated_kp_states,
            child_states=updated_child_states,
            last_keypoints=merged,
            consecutive_misses=updated_misses,
            consecutive_resets=updated_resets,
        )
        return obs, updated_state

    def _detect_single_camera_non_onnx(
        self,
        cam_id: str,
        detector: KeypointDetector,
        i: int,
        crop: NDArray[np.uint8],
        crop_bbox: BoundingBox | None,
        context: DetectionContext | None,
    ) -> tuple[Keypoints, KeypointDetector]:
        """Run one camera's non-ONNX detector on its crop.

        Defined as a method rather than a nested closure inside ``run_batch``:
        ``beartype_this_package()`` bytecode-wraps nested functions once per call,
        and the per-call wrapper retained the closure's crops (and therefore every
        full-resolution source frame) on each frame.
        """
        cam_detectors = self._cam_kp_detectors[i]
        if cam_id not in cam_detectors:
            cam_detectors[cam_id] = type(detector).create(detector.config, detector.session)
        cam_detector = cam_detectors[cam_id]
        if crop.size == 0:
            kpts = Keypoints.empty(cam_detector.point_names)
        else:
            kpts = cam_detector.detect(crop, context)
        if crop_bbox is not None:
            kpts = kpts.translated(crop_bbox.x1, crop_bbox.y1)
        return kpts, cam_detector

    def _record_detector_misses(
        self,
        *,
        cam_id: str,
        detector: KeypointDetector,
        kpts: Keypoints,
        i: int,
        prior_state: StageState,
        pose_measured: dict[str, bool],
        misses_per_cam: dict[str, list[int]],
        resets_per_cam: dict[str, list[int]],
    ) -> None:
        """Update consecutive-miss/-reset bookkeeping for one detector result."""
        if self.bbox_policy.keypoint_bbox_expansion is not None and self._has_pose_extent(kpts):
            pose_measured[cam_id] = True
        prev_misses = (
            prior_state.consecutive_misses[i]
            if i < len(prior_state.consecutive_misses)
            else 0
        )
        prev_resets = (
            prior_state.consecutive_resets[i]
            if i < len(prior_state.consecutive_resets)
            else 0
        )
        if kpts.n_valid == 0:
            misses = prev_misses + 1
            resets = prev_resets
        else:
            misses = 0
            resets = 0
        if self.keypoint_reset_policy.should_reset(misses, resets):
            detector.reset_temporal_state()
            misses = 0
            resets = resets + 1
        misses_per_cam[cam_id].append(misses)
        resets_per_cam[cam_id].append(resets)

    def run_batch(
        self,
        images: dict[str, NDArray[np.uint8]],
        states: dict[str, StageState],
        context: DetectionContext | None = None,
        parent_keypoints_per_cam: dict[str, Keypoints | None] | None = None,
    ) -> tuple[dict[str, StageObservation], dict[str, StageState]]:
        """Run this stage on N cameras simultaneously.

        For ONNX-backed detectors, all cameras are processed in a single batched
        ORT call. For non-ONNX detectors (MediaPipe, Charuco, ArUco), each camera
        is processed in a thread pool to exploit parallelism without holding the GIL.

        States for cameras not present in ``states`` default to empty StageState.

        Parameters
        ----------
        images:
            Mapping from camera ID to BGR image array (H, W, 3).
        states:
            Mapping from camera ID to current StageState. Keys may be a subset
            of images.keys() — missing cameras get a fresh StageState.
        context:
            Shared detection context (frame number, timestamp).
        parent_keypoints_per_cam:
            Per-camera Keypoints from the parent stage, available for
            computing crop regions (e.g. wrist → hand crop). None (or a
            missing/None entry) for a top-level stage with no parent.

        Returns
        -------
        (per-camera StageObservation dict, per-camera updated StageState dict)
        """
        # The session's `kind` identifies an ONNX session without importing the
        # OnnxSession class, whose module-level onnxruntime import would break
        # MediaPipe/OpenCV-only installations.
        frame_number = context.frame_number if context is not None else 0
        dt_per_camera = {cam_id: _dt_from_context(context, states.get(cam_id, StageState()))
                         for cam_id in images}
        cam_ids = list(images.keys())

        # ── 1. Object detection ───────────────────────────────────────────────
        bboxes_per_cam: dict[str, list[BoundingBox]] = {}
        bbox_states_per_cam: dict[str, object] = {}  # BBoxSmoothingState per cam
        detector_ran_per_cam: dict[str, bool] = {}

        # For ONNX-batched detectors, synchronize redetection: if any camera
        # needs a fresh detection, redetect all cameras together.  This keeps
        # the batch size at exactly 0 or N (never a partial subset), which
        # avoids repeated JIT recompilation on CoreML and TRT.
        onnx_object_detector = (
            self.object_detector
            if self.object_detector is not None
            and self.object_detector.session.kind == "onnx"
            else None
        )
        any_needs_redetect = onnx_object_detector is not None and any(
            self.bbox_policy.should_redetect(frame_number, states.get(c, StageState()))
            for c in cam_ids
        )

        for cam_id in cam_ids:
            state = states.get(cam_id, StageState())
            bbox_state = state.bbox_state

            if self.object_detector is not None:
                if onnx_object_detector is not None:
                    # Batched ONNX path: redetect decision is synchronized above.
                    if any_needs_redetect:
                        bboxes_per_cam[cam_id] = None  # type: ignore[assignment]
                        bbox_states_per_cam[cam_id] = replace(bbox_state,
                            keypoint_tracked_bbox=None,
                            last_detection_frame=frame_number,
                        )
                        detector_ran_per_cam[cam_id] = True
                    else:
                        predicted = self.bbox_policy.predict_bbox(state)
                        bboxes_per_cam[cam_id] = [predicted] if predicted is not None else []
                        bbox_states_per_cam[cam_id] = bbox_state
                        detector_ran_per_cam[cam_id] = False
                elif images[cam_id].size == 0:
                    # Degenerate parent crop for this camera — nothing to detect.
                    bboxes_per_cam[cam_id] = []
                    bbox_states_per_cam[cam_id] = bbox_state
                    detector_ran_per_cam[cam_id] = False
                elif self.bbox_policy.should_redetect(frame_number, state):
                    parent_kpts = (
                        parent_keypoints_per_cam.get(cam_id) if parent_keypoints_per_cam else None
                    )
                    bboxes_per_cam[cam_id] = self.object_detector.detect(
                        images[cam_id], context, parent_kpts
                    )
                    bbox_states_per_cam[cam_id] = replace(bbox_state,
                        keypoint_tracked_bbox=None,
                        last_detection_frame=frame_number,
                        last_detected_bbox=bboxes_per_cam[cam_id][0] if bboxes_per_cam[cam_id] else None,
                    )
                    detector_ran_per_cam[cam_id] = True
                else:
                    predicted = self.bbox_policy.predict_bbox(state)
                    bboxes_per_cam[cam_id] = [predicted] if predicted is not None else []
                    bbox_states_per_cam[cam_id] = bbox_state
                    detector_ran_per_cam[cam_id] = False
            else:
                h, w = images[cam_id].shape[:2]
                bboxes_per_cam[cam_id] = [BoundingBox.full_image(h, w)]
                bbox_states_per_cam[cam_id] = bbox_state
                detector_ran_per_cam[cam_id] = False

        # Batched ONNX object detection for cameras needing redetect
        if onnx_object_detector is not None:
            cams_needing_detect = [
                c for c in cam_ids if bboxes_per_cam[c] is None and images[c].size > 0
            ]
            for cam_id in cam_ids:
                # Degenerate parent crop — exclude from the batch entirely,
                # nothing to detect.
                if bboxes_per_cam[cam_id] is None and images[cam_id].size == 0:
                    bboxes_per_cam[cam_id] = []
            if cams_needing_detect:
                tensors = {}
                metas = {}
                _t = time.perf_counter()
                pool = self._get_executor(len(cam_ids))
                fut_map = {cam_id: pool.submit(self.object_detector.preprocess, images[cam_id]) for cam_id in cams_needing_detect}
                for cam_id, fut in fut_map.items():
                    tensors[cam_id], metas[cam_id] = fut.result()
                if context is not None and context.timings is not None:
                    context.timings.stop(f"{self.name}.obj_preprocess", _t)
                model_name = self.object_detector.config.model_name
                _t = time.perf_counter()
                raw_batch = self.object_detector.session.run_batched(model_name, tensors)
                if context is not None and context.timings is not None:
                    context.timings.stop(f"{self.name}.obj_infer", _t)
                for cam_id in cams_needing_detect:
                    bboxes_per_cam[cam_id] = self.object_detector.postprocess(raw_batch[cam_id], metas[cam_id])
                    bbox_states_per_cam[cam_id] = replace(
                        bbox_states_per_cam[cam_id],
                        last_detected_bbox=bboxes_per_cam[cam_id][0] if bboxes_per_cam[cam_id] else None,
                    )

        # ── 2. BBox smoothing (One Euro) per camera ───────────────────────────────
        smoothed_bboxes: dict[str, BoundingBox | None] = {}
        for cam_id in cam_ids:
            raw_bbox = bboxes_per_cam[cam_id][0] if bboxes_per_cam[cam_id] else None
            bbox_state = bbox_states_per_cam[cam_id]
            smoothed_bboxes[cam_id], bbox_state = self._smooth_bbox(
                raw_bbox, bbox_state, dt_per_camera[cam_id])
            bbox_states_per_cam[cam_id] = bbox_state

        # ── 3. Compute crops per camera ───────────────────────────────────────
        # crop_bboxes are clipped to image bounds — to_crop() clamps internally
        # when slicing, so translating keypoints back by the unclamped bbox
        # origin would offset them whenever the bbox extends past the frame edge.
        crop_bboxes: dict[str, BoundingBox | None] = {}
        crops: dict[str, NDArray[np.uint8]] = {}
        for cam_id in cam_ids:
            sb = smoothed_bboxes[cam_id]
            h, w = images[cam_id].shape[:2]
            crop_bboxes[cam_id] = sb.clipped_pixels(h, w) if sb is not None else None
            crops[cam_id] = crop_bboxes[cam_id].to_crop(images[cam_id]) if crop_bboxes[cam_id] is not None else images[cam_id][:0, :0]

        # ── 4. Keypoint detection ─────────────────────────────────────────────
        # Collect per-detector results: list indexed by detector index, each a
        # dict from cam_id → (Keypoints, KeypointSmoothingState)
        all_detector_results: list[dict[str, tuple[Keypoints, KeypointSmoothingState]]] = []
        # Per-camera consecutive-miss/-reset counters, appended to in detector order
        # (index i) so misses_per_cam[cam_id][i] lines up with keypoint_detectors[i].
        misses_per_cam: dict[str, list[int]] = {cam_id: [] for cam_id in cam_ids}
        resets_per_cam: dict[str, list[int]] = {cam_id: [] for cam_id in cam_ids}
        pose_measured = dict.fromkeys(cam_ids, False)

        for i, detector in enumerate(self.keypoint_detectors):
            detector_results: dict[str, tuple[Keypoints, KeypointSmoothingState]] = {}

            if detector.session.kind == "onnx":
                # Batched ONNX path — preprocess all cameras in parallel (cv2/numpy release the GIL).
                # Cameras with a degenerate (zero-area) crop — e.g. a
                # keypoint-derived child crop that landed outside the frame —
                # are excluded from the batch entirely; preprocessing an empty
                # image would crash, so they get an empty result directly.
                batch_cam_ids = [c for c in cam_ids if crops[c].size > 0]
                pool = self._get_executor(len(cam_ids))
                _t = time.perf_counter()
                custom_results = None
                if type(detector).detect_batch is not KeypointDetector.detect_batch:
                    custom_results = detector.detect_batch(
                        {c: crops[c] for c in batch_cam_ids}, context, executor=pool
                    ) if batch_cam_ids else {}
                if custom_results is not None:
                    if custom_results.keys() != set(batch_cam_ids):
                        raise ValueError("Batched detector results must match input camera identities")
                    if context is not None and context.timings is not None:
                        context.timings.stop(f"{self.name}.kp_detect_batch", _t)
                else:
                    tensors = {}
                    metas = {}
                    _t = time.perf_counter()
                    fut_map = {cam_id: pool.submit(detector.preprocess, crops[cam_id]) for cam_id in batch_cam_ids}
                    for cam_id, fut in fut_map.items():
                        tensors[cam_id], metas[cam_id] = fut.result()
                    if context is not None and context.timings is not None:
                        context.timings.stop(f"{self.name}.kp_preprocess", _t)
                    model_name = detector.config.model_name
                    _t = time.perf_counter()
                    raw_batch = detector.session.run_batched(model_name, tensors) if batch_cam_ids else {}
                    if context is not None and context.timings is not None:
                        context.timings.stop(f"{self.name}.kp_infer", _t)
                for cam_id in cam_ids:
                    if cam_id not in batch_cam_ids:
                        kpts = Keypoints.empty(detector.point_names)
                    elif custom_results is not None:
                        kpts = custom_results[cam_id]
                    else:
                        kpts = detector.postprocess(raw_batch[cam_id], metas[cam_id])
                    cb = crop_bboxes[cam_id]
                    if cb is not None:
                        kpts = kpts.translated(cb.x1, cb.y1)
                    self._record_detector_misses(
                        cam_id=cam_id, detector=detector, kpts=kpts, i=i,
                        prior_state=states.get(cam_id, StageState()),
                        pose_measured=pose_measured, misses_per_cam=misses_per_cam,
                        resets_per_cam=resets_per_cam,
                    )
                    state = states.get(cam_id, StageState())
                    kp_state = (
                        state.keypoint_states[i]
                        if i < len(state.keypoint_states)
                        else KeypointSmoothingState()
                    )
                    if dt_per_camera[cam_id] is None:
                        kp_state = KeypointSmoothingState()
                    elif self.keypoint_filter is not None:
                        kpts, kp_state = self.keypoint_filter.smooth(kpts, kp_state, dt_per_camera[cam_id])
                    detector_results[cam_id] = (kpts, kp_state)
            else:
                # Non-ONNX path — per-camera detector instances + thread pool.
                # Each camera needs its own detector so stateful backends (e.g.
                # MediaPipe VIDEO mode) can maintain independent timestamp streams.
                # The worker is a bound method (not a nested closure) so beartype
                # wraps it once at import rather than once per frame.
                executor = self._get_executor(len(cam_ids))
                future_to_cam = {
                    executor.submit(
                        self._detect_single_camera_non_onnx,
                        cam_id, detector, i,
                        crops[cam_id], crop_bboxes[cam_id], context,
                    ): cam_id
                    for cam_id in cam_ids
                }
                for fut in concurrent.futures.as_completed(future_to_cam):
                    cam_id = future_to_cam[fut]
                    kpts, cam_detector = fut.result()
                    self._record_detector_misses(
                        cam_id=cam_id, detector=cam_detector, kpts=kpts, i=i,
                        prior_state=states.get(cam_id, StageState()),
                        pose_measured=pose_measured, misses_per_cam=misses_per_cam,
                        resets_per_cam=resets_per_cam,
                    )
                    state = states.get(cam_id, StageState())
                    kp_state = (
                        state.keypoint_states[i]
                        if i < len(state.keypoint_states)
                        else KeypointSmoothingState()
                    )
                    if dt_per_camera[cam_id] is None:
                        kp_state = KeypointSmoothingState()
                    elif self.keypoint_filter is not None:
                        kpts, kp_state = self.keypoint_filter.smooth(kpts, kp_state, dt_per_camera[cam_id])
                    detector_results[cam_id] = (kpts, kp_state)

            all_detector_results.append(detector_results)

        # ── 5. Assemble merged keypoints + kp_states per camera ──────────────
        merged_per_cam: dict[str, Keypoints | None] = {}
        kp_states_per_cam: dict[str, list[KeypointSmoothingState]] = {}

        for cam_id in cam_ids:
            all_kpts = []
            kp_states = []
            for det_results in all_detector_results:
                kpts, kp_state = det_results[cam_id]
                all_kpts.append(kpts)
                kp_states.append(kp_state)
            merged_per_cam[cam_id] = (all_kpts[0] if len(all_kpts) == 1
                                      else Keypoints.concatenate(all_kpts) if all_kpts else None)
            kp_states_per_cam[cam_id] = kp_states

        # ── 5b. Refresh the keypoint-tracked bbox every frame (detect or skip) ──
        if self.bbox_policy.keypoint_bbox_expansion is not None:
            for cam_id in cam_ids:
                bbox_state = bbox_states_per_cam[cam_id]
                bbox_states_per_cam[cam_id] = replace(
                    bbox_state, pose_measured=pose_measured[cam_id],
                    retry_after_loss=bbox_state.pose_measured and not pose_measured[cam_id],
                )
                merged = merged_per_cam[cam_id]
                if merged is None or crop_bboxes[cam_id] is None:
                    continue
                fresh_tracked = predict_bbox_from_keypoints(
                    merged,
                    self.bbox_policy.keypoint_bbox_expansion,
                    self.bbox_policy.keypoint_bbox_min_visibility,
                )
                if fresh_tracked is not None:
                    bbox_states_per_cam[cam_id] = replace(
                        bbox_states_per_cam[cam_id], keypoint_tracked_bbox=fresh_tracked
                    )

        # ── 6. Child stages ───────────────────────────────────────────────────
        child_obs_per_cam: dict[str, dict[str, StageObservation]] = {c: {} for c in cam_ids}
        child_states_per_cam: dict[str, dict[str, StageState]] = {c: {} for c in cam_ids}

        for child in self.children:
            child_stage_states = {
                cam_id: states.get(cam_id, StageState()).child_states.get(child.name, StageState())
                for cam_id in cam_ids
            }
            child_obs_batch, child_states_batch = child.run_batch(
                images, child_stage_states, context, parent_keypoints_per_cam=merged_per_cam
            )
            for cam_id in cam_ids:
                child_obs_per_cam[cam_id][child.name] = child_obs_batch[cam_id]
                child_states_per_cam[cam_id][child.name] = child_states_batch[cam_id]

        # ── 7. Build output dicts ─────────────────────────────────────────────
        obs_out: dict[str, StageObservation] = {}
        states_out: dict[str, StageState] = {}

        for cam_id in cam_ids:
            obs_out[cam_id] = StageObservation(
                name=self.name,
                bounding_boxes=[crop_bboxes[cam_id]] if crop_bboxes[cam_id] is not None else [],
                keypoints=merged_per_cam[cam_id],
                children=child_obs_per_cam[cam_id],
                detector_ran=detector_ran_per_cam[cam_id],
            )
            states_out[cam_id] = StageState(
                last_timestamp_ms=context.timestamp_ms if context is not None else None,
                bbox_state=bbox_states_per_cam[cam_id],
                keypoint_states=kp_states_per_cam[cam_id],
                child_states=child_states_per_cam[cam_id],
                last_keypoints=merged_per_cam[cam_id],
                consecutive_misses=misses_per_cam[cam_id],
                consecutive_resets=resets_per_cam[cam_id],
            )

        return obs_out, states_out

    def close(self) -> None:
        """Release resources owned by all detectors in this stage and its children."""
        if self.object_detector is not None:
            self.object_detector.close()
        for detector in self.keypoint_detectors:
            detector.close()
        for cam_detectors in self._cam_kp_detectors:
            for cam_detector in cam_detectors.values():
                cam_detector.close()
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        for child in self.children:
            child.close()

    def reset_temporal_state(self) -> None:
        """Reset internal temporal state on all detectors in this stage and its children."""
        if self.object_detector is not None:
            self.object_detector.reset_temporal_state()
        for detector in self.keypoint_detectors:
            detector.reset_temporal_state()
        # Close and clear per-camera instances so they're recreated fresh on the next
        # run_batch call (necessary for VIDEO-mode backends whose timestamp state
        # must restart from scratch between independent recordings).
        for cam_detectors in self._cam_kp_detectors:
            for cam_detector in cam_detectors.values():
                cam_detector.close()
            cam_detectors.clear()
        for child in self.children:
            child.reset_temporal_state()

    @classmethod
    def create(
        cls,
        config: DetectionStageConfig,
        sessions: dict[str, Session],
    ) -> DetectionStage:
        """Build a DetectionStage and its full subtree from config."""
        with ExitStack() as cleanup:
            object_detector = None
            if config.object_detector is not None:
                object_detector = build_object_detector(
                    config.object_detector, sessions
                )
                cleanup.callback(object_detector.close)
            keypoint_detectors = []
            for detector_config in config.keypoint_detectors:
                detector = build_keypoint_detector(detector_config, sessions)
                cleanup.callback(detector.close)
                keypoint_detectors.append(detector)
            children = []
            for child_config in config.children:
                child = cls.create(child_config, sessions)
                cleanup.callback(child.close)
                children.append(child)
            stage_type = cls
            if any(getattr(d.config, "independent_hand_count", None) for d in keypoint_detectors):
                from skellytracker.core.tracker.hand_tracking_stage import HandTrackingStage
                if object_detector or children or len(keypoint_detectors) != 1:
                    raise ValueError("Independent hand tracking requires a single full-frame hand detector")
                stage_type = HandTrackingStage
            stage = stage_type(
                name=config.name,
                object_detector=object_detector,
                keypoint_detectors=keypoint_detectors,
                children=children,
                bbox_policy=BBoxPolicy.from_config(config.bbox_policy),
                bbox_smoothing=config.bbox_smoothing,
                keypoint_filter=(
                    make_keypoint_filter(config.keypoint_smoothing)
                    if config.keypoint_smoothing is not None
                    else None
                ),
                keypoint_reset_policy=KeypointResetPolicy.from_config(
                    config.keypoint_reset_policy
                ),
            )
            cleanup.pop_all()
        return stage


def _dt_from_context(context: DetectionContext | None, state: StageState) -> float | None:
    """Elapsed source seconds, or no history on missing/repeated/backwards time.

    Callers replaying recordings must supply recorded timestamps or frame/FPS
    timestamps. Processing wall-clock speed is not the recording's timebase.
    """
    current = context.timestamp_ms if context is not None else None
    previous = state.last_timestamp_ms
    if current is None or previous is None or current <= previous:
        return None
    return (current - previous) / 1000.0
