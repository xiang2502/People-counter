"""Kalman filter maths and ByteTracker association."""

import numpy as np
import pytest

from src.tracker import ByteTracker, KalmanFilter
from src.yolox_detector import Detection


def test_kalman_update_shapes_and_convergence():
    kf = KalmanFilter()
    mean, cov = kf.initiate(np.array([100.0, 100.0, 1.0, 50.0]))
    for _ in range(5):
        mean, cov = kf.predict(mean, cov)
        mean, cov = kf.update(mean, cov, np.array([110.0, 100.0, 1.0, 50.0]))
    assert mean.shape == (8,)
    assert cov.shape == (8, 8)
    assert abs(mean[0] - 110.0) < 5.0


def test_kalman_gain_matches_reference():
    """Compare against the textbook K = P H^T (H P H^T + R)^-1."""
    kf = KalmanFilter()
    mean, cov = kf.initiate(np.array([50.0, 60.0, 0.8, 40.0]))
    mean, cov = kf.predict(mean, cov)
    z = np.array([55.0, 62.0, 0.8, 41.0])

    H = kf._update_mat
    std = [kf._std_weight_position * mean[3]] * 2 + [1e-2, kf._std_weight_position * mean[3]]
    S = H @ cov @ H.T + np.diag(np.square(std))
    K = cov @ H.T @ np.linalg.inv(S)
    expected = mean + K @ (z - H @ mean)

    new_mean, _ = kf.update(mean, cov, z)
    np.testing.assert_allclose(new_mean, expected, rtol=1e-6)


def _det(cx, cy, size=60, score=0.9):
    h = size / 2
    return Detection(cx - h, cy - h, cx + h, cy + h, score)


def test_tracker_keeps_one_id_for_moving_object():
    tracker = ByteTracker()
    ids = set()
    for i in range(15):
        tracks = tracker.update([_det(320, 100 + i * 10)])
        ids.update(t.id for t in tracks)
    assert len(ids) == 1
    assert len(tracks) == 1
    assert len(tracks[0].history) >= 2


def test_tracker_two_objects_get_distinct_ids():
    tracker = ByteTracker()
    for i in range(10):
        tracks = tracker.update([_det(150, 100 + i * 10), _det(450, 400 - i * 10)])
    assert len({t.id for t in tracks}) == 2


def test_tracker_handles_empty_frames_and_reset():
    tracker = ByteTracker()
    for i in range(5):
        tracker.update([_det(320, 200 + i * 5)])
    for _ in range(5):
        assert isinstance(tracker.update([]), list)
    tracker.reset()
    assert tracker.update([]) == []


# --- ID locking -------------------------------------------------------------

def _box(cx, cy, size=100, score=0.9, height=None):
    h = size / 2
    return Detection(cx - h, cy - h, cx + h, cy + h, score, height_mm=height)


def test_flickering_confidence_keeps_one_id():
    """Scores dipping below the start threshold must not break or restart the track."""
    tracker = ByteTracker(track_thresh=0.45, low_thresh=0.1)
    ids = set()
    for i in range(30):
        score = 0.6 if i % 3 == 0 else 0.25  # mostly low-confidence, like overhead heads
        for t in tracker.update([_box(100 + i * 8, 240, score=score)]):
            ids.add(t.id)
    assert len(ids) == 1


def test_missed_detections_coast_with_same_id():
    tracker = ByteTracker(coast_frames=5)
    for i in range(6):
        tid = tracker.update([_box(100 + i * 10, 240)])[0].id
    coasting = [tracker.update([]) for _ in range(3)]  # detector misses 3 frames
    assert all(len(ts) == 1 and ts[0].coasting and ts[0].id == tid for ts in coasting)
    history_len = len(coasting[-1][0].history)
    back = tracker.update([_box(100 + 9 * 10, 240)])
    assert back[0].id == tid and not back[0].coasting
    assert len(back[0].history) == history_len + 1  # nothing recorded while coasting


def test_coasting_ends_after_coast_frames():
    tracker = ByteTracker(coast_frames=2)
    for i in range(5):
        tracker.update([_box(100 + i * 10, 240)])
    assert len(tracker.update([])) == 1
    assert len(tracker.update([])) == 1
    assert tracker.update([]) == []


def test_low_frame_rate_jump_without_overlap_keeps_id():
    """At ~7 fps a head can move most of its own width: IoU ~0, centre distance still close."""
    tracker = ByteTracker()
    ids = set()
    for i in range(10):
        for t in tracker.update([_box(100 + i * 45, 240)]):  # 45 px steps, 100 px boxes
            ids.add(t.id)
    assert len(ids) == 1


def test_far_detection_starts_a_new_id_instead_of_teleporting():
    tracker = ByteTracker()
    for i in range(5):
        first = tracker.update([_box(100 + i * 5, 240)])[0].id
    tracker.update([])
    ids = {t.id for t in tracker.update([_box(500, 400)]) + tracker.update([_box(505, 400)])
           if not t.coasting}
    assert first not in ids and len(ids) == 1


def test_depth_height_prevents_id_swap_between_people():
    """A tall and a short person pass close to each other; heights keep the IDs apart."""
    tracker = ByteTracker()
    tall = short = None
    for i in range(12):
        a = _box(100 + i * 20, 240, height=1850)   # moving right
        b = _box(420 - i * 20, 250, height=1550)   # moving left, crossing
        for t in tracker.update([a, b]):
            if t.coasting:
                continue
            if abs(t.cy - 240) < abs(t.cy - 250) and t.height_mm == 1850:
                tall = tall or t.id
                assert t.id == tall
            if t.height_mm == 1550:
                short = short or t.id
                assert t.id == short
    assert tall and short and tall != short


def test_pipeline_feeds_low_confidence_boxes_and_slider_drives_tracker(replay_config):
    from src.pipeline import Pipeline

    pipeline = Pipeline(replay_config)
    fusion_min = replay_config.get("fusion", {}).get("yolox_min_conf", 1.0)
    assert pipeline.detector.min_output_conf == pytest.approx(min(replay_config.tracking["low_thresh"], fusion_min))
    assert pipeline.tracker.track_thresh == pipeline.detector.conf_threshold
    pipeline.set_conf_threshold(0.3)
    assert pipeline.tracker.track_thresh == 0.3


def test_lost_track_next_to_a_new_id_is_removed_not_a_second_person():
    """An ID switch leaves the old track coasting beside the new one: that looked like two
    people (false tailgating, occupancy 2). The ghost is removed."""
    tracker = ByteTracker(max_center_dist=0.0)      # force the switch: overlap-only matching
    for i in range(5):
        first = tracker.update([_box(100 + i * 5, 240, size=40)])[0].id
    tracks = tracker.update([_box(165, 250, size=40)])   # 45 px jump, no overlap: new ID
    tracks = tracker.update([_box(170, 252, size=40)])
    assert len(tracks) == 1 and not tracks[0].coasting and tracks[0].id != first
    no_ghost_removal = ByteTracker(max_center_dist=0.0, ghost_px=0)
    for i in range(5):
        no_ghost_removal.update([_box(100 + i * 5, 240, size=40)])
    no_ghost_removal.update([_box(165, 250, size=40)])
    assert len(no_ghost_removal.update([_box(170, 252, size=40)])) == 2   # what happened before


def test_real_second_person_is_not_a_ghost():
    tracker = ByteTracker()
    for i in range(5):
        tracks = tracker.update([_box(100 + i * 5, 240), _box(300, 240)])
    tracks = tracker.update([_box(125, 240)])        # second person missed for a frame
    assert len(tracks) == 2 and sum(t.coasting for t in tracks) == 1
