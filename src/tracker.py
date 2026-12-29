#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ByteTrack multi-object tracker for People Counter E-Gates.

ByteTrack's key innovation over SORT: two-stage association.
  Stage 1: Match high-confidence detections to tracks using IoU
  Stage 2: Match LOW-confidence detections to remaining unmatched tracks
This recovers occluded or partially visible people that SORT would drop.

ID locking (for flickering overhead head detections), on top of ByteTrack:
  - association falls back from IoU to centre distance (gate grows while lost)
  - depth height gate: boxes whose heights differ > max_height_diff_mm never match
  - low-confidence detections also re-find recently lost tracks
  - lost tracks coast (keep their ID on screen at the predicted spot) for a few
    frames; no history is recorded while coasting, so nothing is counted from it
  - lost tracks' velocity decays so predictions don't run away
  - new tracks get a few frames to be confirmed instead of one

State space: [cx, cy, aspect_ratio, height, vx, vy, va, vh]

Reference: Zhang et al., "ByteTrack: Multi-Object Tracking by Associating
           Every Detection Box", ECCV 2022.

Usage:
    tracker = ByteTracker(track_thresh=0.45, track_buffer=30, match_thresh=0.8)
    tracks = tracker.update(detections)  # list[Track]
"""

import logging

import numpy as np
from scipy.optimize import linear_sum_assignment

logger = logging.getLogger(__name__)


# =============================================================================
# Kalman Filter (8-dim state: cx, cy, a, h, vx, vy, va, vh)
# =============================================================================

class KalmanFilter:
    """
    Kalman filter for bounding box tracking in image space.

    State: [cx, cy, aspect_ratio, height, vx, vy, va, vh]
    Measurement: [cx, cy, aspect_ratio, height]

    Constant velocity motion model.
    Based on the ByteTrack / Deep SORT Kalman filter.
    """

    def __init__(self):
        ndim, dt = 4, 1.0

        # State transition matrix (constant velocity)
        self._motion_mat = np.eye(2 * ndim, 2 * ndim)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt

        # Measurement matrix
        self._update_mat = np.eye(ndim, 2 * ndim)

        # Uncertainty weights (relative to state)
        self._std_weight_position = 1.0 / 20
        self._std_weight_velocity = 1.0 / 160

    def initiate(self, measurement):
        """
        Create track from unassociated measurement.

        Args:
            measurement: [cx, cy, aspect_ratio, height]

        Returns:
            (mean, covariance): Initial state estimate
        """
        mean_pos = measurement
        mean_vel = np.zeros_like(mean_pos)
        mean = np.r_[mean_pos, mean_vel]

        std = [
            2 * self._std_weight_position * measurement[3],
            2 * self._std_weight_position * measurement[3],
            1e-2,
            2 * self._std_weight_position * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            1e-5,
            10 * self._std_weight_velocity * measurement[3],
        ]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def predict(self, mean, covariance):
        """Run Kalman filter prediction step."""
        std = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-2,
            self._std_weight_position * mean[3],
            self._std_weight_velocity * mean[3],
            self._std_weight_velocity * mean[3],
            1e-5,
            self._std_weight_velocity * mean[3],
        ]
        motion_cov = np.diag(np.square(std))

        mean = self._motion_mat @ mean
        covariance = self._motion_mat @ covariance @ self._motion_mat.T + motion_cov

        return mean, covariance

    def update(self, mean, covariance, measurement):
        """Run Kalman filter correction step."""
        std = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-2,
            self._std_weight_position * mean[3],
        ]
        innovation_cov = np.diag(np.square(std))

        projected_mean = self._update_mat @ mean
        projected_cov = self._update_mat @ covariance @ self._update_mat.T + innovation_cov

        # Kalman gain K = P H^T S^-1 (S symmetric, so solve S K^T = (P H^T)^T)
        kalman_gain = np.linalg.solve(
            projected_cov, (covariance @ self._update_mat.T).T
        ).T

        innovation = measurement - projected_mean
        new_mean = mean + kalman_gain @ innovation
        new_covariance = covariance - kalman_gain @ projected_cov @ kalman_gain.T

        return new_mean, new_covariance

    def multi_predict(self, mean, covariance):
        """Vectorized prediction for multiple tracks."""
        for i in range(len(mean)):
            mean[i], covariance[i] = self.predict(mean[i], covariance[i])
        return mean, covariance


# =============================================================================
# Track State
# =============================================================================

class TrackState:
    New = 0
    Tracked = 1
    Lost = 2
    Removed = 3


# =============================================================================
# STrack — Single track object (ByteTrack tracklet)
# =============================================================================

class STrack:
    """
    Single tracked object with Kalman filter state.

    Uses shared Kalman filter instance for efficiency.
    """

    shared_kalman = KalmanFilter()
    _next_id = 0

    def __init__(self, tlwh, score, height_mm=None, head_offset=(0.0, 0.0)):
        """
        Args:
            tlwh: [top, left, width, height] bounding box
            score: Detection confidence
            height_mm: Height from floor (from depth sensor)
            head_offset: (dx, dy) from the tracked (ground) box to the head box
        """
        self._tlwh = np.asarray(tlwh, dtype=np.float64)
        self.kalman_filter = None
        self.mean = None
        self.covariance = None
        self.is_activated = False

        self.score = score
        self.height_mm = height_mm
        self.head_offset = head_offset
        self.tracklet_len = 0

        self.state = TrackState.New
        self.track_id = 0
        self.frame_id = 0
        self.start_frame = 0

        # Centroid history for counting
        self.history = []

    @staticmethod
    def next_id():
        STrack._next_id += 1
        return STrack._next_id

    @staticmethod
    def reset_id():
        STrack._next_id = 0

    def activate(self, kalman_filter, frame_id):
        """Start a new tracklet."""
        self.kalman_filter = kalman_filter
        self.track_id = self.next_id()
        self.mean, self.covariance = self.kalman_filter.initiate(
            self.tlwh_to_xyah(self._tlwh)
        )
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        if frame_id == 1:
            self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id
        self._record_centroid()

    def re_activate(self, new_track, frame_id, new_id=False):
        """Re-activate a lost track with a new detection."""
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_track.tlwh)
        )
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        if new_id:
            self.track_id = self.next_id()
        self.score = new_track.score
        self.height_mm = new_track.height_mm
        self.head_offset = new_track.head_offset
        self._record_centroid()

    def update(self, new_track, frame_id):
        """Update matched track with new detection."""
        self.frame_id = frame_id
        self.tracklet_len += 1

        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_track.tlwh)
        )
        self.state = TrackState.Tracked
        self.is_activated = True
        self.score = new_track.score
        if new_track.height_mm is not None:
            self.height_mm = new_track.height_mm
        self.head_offset = new_track.head_offset
        self._record_centroid()

    def predict(self):
        """Predict next position using Kalman filter."""
        mean_state = self.mean.copy()
        if self.state != TrackState.Tracked:
            mean_state[7] = 0
        self.mean, self.covariance = self.kalman_filter.predict(mean_state, self.covariance)

    @staticmethod
    def multi_predict(stracks):
        """Batch prediction for all active tracks."""
        if len(stracks) == 0:
            return
        multi_mean = np.asarray([st.mean.copy() for st in stracks])
        multi_covariance = np.asarray([st.covariance for st in stracks])
        for i, st in enumerate(stracks):
            if st.state != TrackState.Tracked:
                multi_mean[i][7] = 0
                multi_mean[i][4:6] *= 0.7  # lost: slow down instead of drifting off
        multi_mean, multi_covariance = STrack.shared_kalman.multi_predict(
            multi_mean, multi_covariance
        )
        for i, (mean, cov) in enumerate(zip(multi_mean, multi_covariance)):
            stracks[i].mean = mean
            stracks[i].covariance = cov

    @property
    def tlwh(self):
        """Get bbox in [top-left-x, top-left-y, width, height] format."""
        if self.mean is None:
            return self._tlwh.copy()
        ret = self.mean[:4].copy()
        ret[2] *= ret[3]  # aspect_ratio * height = width
        ret[:2] -= ret[2:] / 2  # center to top-left
        return ret

    @property
    def tlbr(self):
        """Get bbox in [x1, y1, x2, y2] format."""
        ret = self.tlwh
        ret[2:] += ret[:2]
        return ret

    @property
    def cx(self):
        tlbr = self.tlbr
        return (tlbr[0] + tlbr[2]) / 2.0

    @property
    def cy(self):
        tlbr = self.tlbr
        return (tlbr[1] + tlbr[3]) / 2.0

    @staticmethod
    def tlwh_to_xyah(tlwh):
        """Convert [t, l, w, h] to [cx, cy, aspect_ratio, height]."""
        ret = np.asarray(tlwh, dtype=np.float64).copy()
        ret[:2] += ret[2:] / 2  # top-left to center
        ret[2] /= max(ret[3], 1e-6)  # width → aspect ratio
        return ret

    @staticmethod
    def tlbr_to_tlwh(tlbr):
        """Convert [x1, y1, x2, y2] to [t, l, w, h]."""
        ret = np.asarray(tlbr, dtype=np.float64).copy()
        ret[2:] -= ret[:2]
        return ret

    def _record_centroid(self):
        """Record current centroid position for counting."""
        self.history.append((self.cx, self.cy))
        if len(self.history) > 100:
            self.history = self.history[-50:]

    def __repr__(self):
        return f"STrack(id={self.track_id}, state={self.state}, score={self.score:.2f})"


# =============================================================================
# Track — Output object for counter compatibility
# =============================================================================

class Track:
    """
    Output track object for the counter and anomaly detector.

    Simplified view of STrack with the interface expected by counter.py.
    """

    def __init__(self, track_id, bbox, height_mm=None, history=None, head_offset=(0.0, 0.0),
                 coasting=False):
        self.id = track_id
        self.coasting = coasting  # True: detection missing this frame, position is predicted
        self.bbox = bbox  # [x1, y1, x2, y2]; with parallax correction, centred on the ground point
        self.height_mm = height_mm
        self.history = history or []
        self.head_offset = head_offset  # (dx, dy): head box = bbox shifted by this

    @property
    def head_bbox(self):
        dx, dy = self.head_offset
        x1, y1, x2, y2 = self.bbox
        return [x1 + dx, y1 + dy, x2 + dx, y2 + dy]

    @property
    def cx(self):
        return (self.bbox[0] + self.bbox[2]) / 2.0

    @property
    def cy(self):
        return (self.bbox[1] + self.bbox[3]) / 2.0

    @property
    def centroid(self):
        return (self.cx, self.cy)

    def __repr__(self):
        return f"Track(id={self.id}, pos=({self.cx:.0f},{self.cy:.0f}), height={self.height_mm})"


# =============================================================================
# ByteTracker — Main tracker with two-stage association
# =============================================================================

class ByteTracker:
    """
    ByteTrack multi-object tracker with ID locking.

    Two-stage association strategy:
      1. High-confidence detections matched to tracked + lost tracks
      2. Low-confidence detections matched to the remaining tracks

    Costs combine IoU with a centre-distance fallback and a depth height gate
    (see association_cost), so a flickering head keeps its ID.
    """

    def __init__(self, track_thresh=0.45, track_buffer=30, match_thresh=0.8,
                 low_thresh=0.1, coast_frames=5, confirm_frames=3,
                 max_center_dist=0.5, max_center_growth=0.5, lost_match_frames=5,
                 max_height_diff_mm=250.0, ghost_px=60.0):
        """
        Args:
            track_thresh: Confidence threshold to split high/low detections (and start tracks)
            track_buffer: Frames to keep a lost track alive
            match_thresh: Max IoU distance (1 - IoU) for an IoU match
            low_thresh: Minimum confidence to consider a detection at all
            coast_frames: Frames a lost track stays visible at its predicted position
            confirm_frames: Frames a new track has to be matched again before it is dropped
            max_center_dist: Centre-distance gate in box diagonals (0 = IoU only)
            max_center_growth: How far the gate may grow while a track is lost (0.5 = up to 1.5x)
            lost_match_frames: Lost tracks older than this only match by IoU (no distance fallback)
            max_height_diff_mm: Detections whose depth height differs more never match a track
            ghost_px: A lost track this close to a tracked one is the same person under a new ID:
                      it is removed instead of coasting next to it (it would look like 2 people)
        """
        self.track_thresh = track_thresh
        self.track_buffer = track_buffer
        self.match_thresh = match_thresh
        self.low_thresh = low_thresh
        self.coast_frames = coast_frames
        self.confirm_frames = confirm_frames
        self.max_center_dist = max_center_dist
        self.max_center_growth = max_center_growth
        self.lost_match_frames = lost_match_frames
        self.max_height_diff_mm = max_height_diff_mm
        self.ghost_px = ghost_px

        self.kalman_filter = KalmanFilter()
        self.frame_id = 0

        # Track pools
        self.tracked_stracks = []   # Currently active and tracked (incl. unconfirmed)
        self.lost_stracks = []      # Recently lost (within buffer)
        self.removed_stracks = []   # Permanently removed

    def _cost(self, tracks, dets):
        return association_cost(tracks, dets, self.frame_id, self.match_thresh,
                                self.max_center_dist, self.max_height_diff_mm,
                                self.max_center_growth, self.lost_match_frames)

    def update(self, detections):
        """
        Update tracker with new detections from YOLOX.

        Args:
            detections: list[Detection] from YOLOXDetector.detect()
                        (pass low-confidence ones too: they keep tracks alive)

        Returns:
            list[Track]: Confirmed tracks (coasting ones flagged).
        """
        self.frame_id += 1
        activated, refound, lost, removed = [], [], [], []

        high_dets, low_dets = [], []
        for det in detections:
            tlwh = STrack.tlbr_to_tlwh([det.x1, det.y1, det.x2, det.y2])
            dx, dy = getattr(det, "ground_offset", (0.0, 0.0))
            # Track the ground position (parallax-free); remember where the head is for drawing
            strack = STrack(tlwh + np.array([dx, dy, 0.0, 0.0]), det.score, det.height_mm, (-dx, -dy))
            if det.score >= self.track_thresh:
                high_dets.append(strack)
            elif det.score >= self.low_thresh:
                low_dets.append(strack)

        unconfirmed = [t for t in self.tracked_stracks if not t.is_activated]
        tracked = [t for t in self.tracked_stracks if t.is_activated]
        pool = joint_stracks(tracked, self.lost_stracks)
        STrack.multi_predict(pool)
        STrack.multi_predict(unconfirmed)

        def assign(track, det):
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refound.append(track)

        # Stage 1: high-confidence detections <-> tracked + lost
        matches, u_tracks, u_high = linear_assignment(self._cost(pool, high_dets), thresh=COST_GATE)
        for it, idet in matches:
            assign(pool[it], high_dets[idet])

        # Stage 2: low-confidence detections <-> remaining tracked + recently lost (ID locking)
        remaining = [pool[i] for i in u_tracks
                     if pool[i].state == TrackState.Tracked
                     or self.frame_id - pool[i].frame_id <= max(self.coast_frames, 1) * 2]
        matches_low, u_rem, _ = linear_assignment(self._cost(remaining, low_dets), thresh=COST_GATE)
        for it, idet in matches_low:
            assign(remaining[it], low_dets[idet])
        matched_ids = {id(remaining[it]) for it, _ in matches_low} | {id(pool[it]) for it, _ in matches}
        for t in pool:
            if id(t) not in matched_ids and t.state == TrackState.Tracked:
                t.state = TrackState.Lost
                lost.append(t)

        # Unconfirmed tracks: matched by leftover high dets within confirm_frames, else dropped
        rest_high = [high_dets[i] for i in u_high]
        matches_unc, u_unc, u_new = linear_assignment(self._cost(unconfirmed, rest_high), thresh=COST_GATE)
        for it, idet in matches_unc:
            unconfirmed[it].update(rest_high[idet], self.frame_id)
            activated.append(unconfirmed[it])
        for i in u_unc:
            t = unconfirmed[i]
            if self.frame_id - t.frame_id >= self.confirm_frames:
                t.state = TrackState.Removed
                removed.append(t)

        # New tracks from leftover high-confidence detections
        for i in u_new:
            det = rest_high[i]
            det.activate(self.kalman_filter, self.frame_id)
            activated.append(det)

        # Lost too long -> removed
        for t in self.lost_stracks:
            if self.frame_id - t.frame_id > self.track_buffer:
                t.state = TrackState.Removed
                removed.append(t)

        # Update pools
        self.tracked_stracks = [t for t in self.tracked_stracks
                                if t.state == TrackState.Tracked or t in unconfirmed and t.state != TrackState.Removed]
        self.tracked_stracks = joint_stracks(self.tracked_stracks, activated)
        self.tracked_stracks = joint_stracks(self.tracked_stracks, refound)
        self.tracked_stracks = [t for t in self.tracked_stracks if t.state != TrackState.Lost]
        self.lost_stracks = sub_stracks(self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost)
        self.lost_stracks = sub_stracks(self.lost_stracks, removed)
        self.lost_stracks = [t for t in self.lost_stracks if t.state == TrackState.Lost]
        self.removed_stracks.extend(removed)
        if len(self.removed_stracks) > 1000:
            self.removed_stracks = self.removed_stracks[-500:]

        # Lost tracks sitting on a tracked person are that person under a new ID: remove them
        if self.ghost_px:
            live = [t.tlbr for t in self.tracked_stracks if t.state == TrackState.Tracked and t.is_activated]
            ghosts = []
            for t in self.lost_stracks:
                x1, y1, x2, y2 = t.tlbr
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                if any(np.hypot(cx - (b[0] + b[2]) / 2, cy - (b[1] + b[3]) / 2) < self.ghost_px for b in live):
                    t.state = TrackState.Removed
                    ghosts.append(t)
            if ghosts:
                self.lost_stracks = [t for t in self.lost_stracks if t.state != TrackState.Removed]
                self.removed_stracks.extend(ghosts)

        # Output: confirmed tracks, plus recently lost ones coasting at their predicted spot
        output_tracks = []
        for t in self.tracked_stracks:
            if t.is_activated and t.state == TrackState.Tracked:
                output_tracks.append(self._to_output(t, coasting=False))
        for t in self.lost_stracks:
            if t.is_activated and self.frame_id - t.frame_id <= self.coast_frames:
                output_tracks.append(self._to_output(t, coasting=True))

        logger.debug(
            f"ByteTrack: frame={self.frame_id}, tracked={len(self.tracked_stracks)}, "
            f"lost={len(self.lost_stracks)}, output={len(output_tracks)}"
        )
        return output_tracks

    @staticmethod
    def _to_output(t, coasting):
        return Track(
            track_id=t.track_id,
            bbox=t.tlbr,
            height_mm=t.height_mm,
            history=list(t.history),
            head_offset=t.head_offset,
            coasting=coasting,
        )

    def reset(self):
        """Clear all tracks."""
        self.tracked_stracks.clear()
        self.lost_stracks.clear()
        self.removed_stracks.clear()
        self.frame_id = 0
        STrack.reset_id()


# =============================================================================
# Helper functions
# =============================================================================

def joint_stracks(tlista, tlistb):
    """Combine two track lists, avoiding duplicates by track_id."""
    exists = {t.track_id for t in tlista}
    result = list(tlista)
    for t in tlistb:
        if t.track_id not in exists:
            exists.add(t.track_id)
            result.append(t)
    return result


def sub_stracks(tlista, tlistb):
    """Remove tracks in tlistb from tlista."""
    ids_b = {t.track_id for t in tlistb}
    return [t for t in tlista if t.track_id not in ids_b]


COST_GATE = 0.99  # costs above this never match


def association_cost(tracks, dets, frame_id, match_thresh=0.8, max_center_dist=0.5,
                     max_height_diff_mm=250.0, max_center_growth=0.5, lost_match_frames=5):
    """
    Track <-> detection cost in [0, 1].

    IoU distance where the boxes overlap enough (<= match_thresh); otherwise a
    centre-distance fallback in (match_thresh, COST_GATE] if the centres are
    within max_center_dist box diagonals (gate grows by up to max_center_growth
    while a track is lost, and is off for tracks lost > lost_match_frames);
    1.0 (no match) beyond that or if depth heights disagree.
    """
    if len(tracks) == 0 or len(dets) == 0:
        return np.zeros((len(tracks), len(dets)), dtype=np.float64)

    cost = iou_distance(tracks, dets)
    t_boxes = np.asarray([t.tlbr for t in tracks])
    d_boxes = np.asarray([d.tlbr for d in dets])
    t_c = (t_boxes[:, :2] + t_boxes[:, 2:]) / 2
    d_c = (d_boxes[:, :2] + d_boxes[:, 2:]) / 2
    diag = np.hypot(t_boxes[:, 2] - t_boxes[:, 0], t_boxes[:, 3] - t_boxes[:, 1])
    gap = np.asarray([max(0, frame_id - t.frame_id - 1) for t in tracks], dtype=float)
    limit = np.maximum(diag, 1.0) * max_center_dist * (1.0 + np.minimum(0.25 * gap, max_center_growth))
    limit[gap > lost_match_frames] = 0.0

    dist = np.linalg.norm(t_c[:, None, :] - d_c[None, :, :], axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        norm = np.where(limit[:, None] > 0, dist / limit[:, None], np.inf)
    fallback = match_thresh + (COST_GATE - match_thresh) * np.minimum(norm, 1.0)
    use_fallback = (cost > match_thresh) & (norm <= 1.0)
    cost = np.where(use_fallback, fallback, cost)
    cost[(cost > match_thresh) & ~use_fallback] = 1.0

    if max_height_diff_mm:
        for i, t in enumerate(tracks):
            if t.height_mm is None:
                continue
            for j, d in enumerate(dets):
                if d.height_mm is not None and abs(t.height_mm - d.height_mm) > max_height_diff_mm:
                    cost[i, j] = 1.0
    return cost


def iou_distance(atracks, btracks):
    """
    Compute IoU cost matrix between two lists of tracks/detections.

    Returns:
        np.ndarray: (len(atracks), len(btracks)) cost matrix (1 - IoU)
    """
    if len(atracks) == 0 or len(btracks) == 0:
        return np.zeros((len(atracks), len(btracks)), dtype=np.float64)

    atlbrs = [t.tlbr for t in atracks]
    btlbrs = [t.tlbr for t in btracks]

    ious = _ious(np.asarray(atlbrs), np.asarray(btlbrs))
    cost_matrix = 1.0 - ious
    return cost_matrix


def _ious(atlbrs, btlbrs):
    """
    Vectorized IoU computation between two bbox arrays.

    Args:
        atlbrs: (N, 4) array [x1, y1, x2, y2]
        btlbrs: (M, 4) array [x1, y1, x2, y2]

    Returns:
        (N, M) IoU matrix
    """
    n = len(atlbrs)
    m = len(btlbrs)
    ious = np.zeros((n, m), dtype=np.float64)

    for i in range(n):
        for j in range(m):
            x1 = max(atlbrs[i, 0], btlbrs[j, 0])
            y1 = max(atlbrs[i, 1], btlbrs[j, 1])
            x2 = min(atlbrs[i, 2], btlbrs[j, 2])
            y2 = min(atlbrs[i, 3], btlbrs[j, 3])

            inter = max(0, x2 - x1) * max(0, y2 - y1)
            area_a = (atlbrs[i, 2] - atlbrs[i, 0]) * (atlbrs[i, 3] - atlbrs[i, 1])
            area_b = (btlbrs[j, 2] - btlbrs[j, 0]) * (btlbrs[j, 3] - btlbrs[j, 1])
            union = area_a + area_b - inter

            ious[i, j] = inter / max(union, 1e-6)

    return ious


def linear_assignment(cost_matrix, thresh):
    """
    Solve linear assignment problem with threshold gating.

    Args:
        cost_matrix: (N, M) cost matrix
        thresh: Maximum cost for a valid match

    Returns:
        matches: list of (row, col) pairs
        unmatched_a: list of unmatched row indices
        unmatched_b: list of unmatched col indices
    """
    if cost_matrix.size == 0:
        return [], list(range(cost_matrix.shape[0])), list(range(cost_matrix.shape[1]))

    row_indices, col_indices = linear_sum_assignment(cost_matrix)

    matches = []
    unmatched_a = list(range(cost_matrix.shape[0]))
    unmatched_b = list(range(cost_matrix.shape[1]))

    for r, c in zip(row_indices, col_indices):
        if cost_matrix[r, c] <= thresh:
            matches.append((r, c))
            if r in unmatched_a:
                unmatched_a.remove(r)
            if c in unmatched_b:
                unmatched_b.remove(c)

    return matches, unmatched_a, unmatched_b


# Backwards compatibility alias
SORTTracker = ByteTracker

