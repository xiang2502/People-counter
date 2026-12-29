"""Anomaly alerts go to the GUI dashboard in plain language, never into the video stream."""

import numpy as np

from src.anomaly import AnomalyEvent, describe_anomaly


def test_wrong_direction_description():
    e = AnomalyEvent("WRONG_DIRECTION", "gate_01", [12], details={
        "detected_direction": "OUT", "allowed_direction": "IN"})
    title, detail = describe_anomaly(e.to_dict())
    assert title == "WRONG DIRECTION"
    assert detail == "Person walked OUT at gate_01 (only IN allowed), track 12"


def test_tailgating_descriptions():
    t = AnomalyEvent("TAILGATING", "gate_01", [3, 4], details={"frame_gap": 2, "method": "temporal"})
    s = AnomalyEvent("TAILGATING", "gate_01", [3, 4], details={"separation_mm": 310, "method": "spatial"})
    assert describe_anomaly(t.to_dict()) == ("TAILGATING", "Two people crossed 2 frames apart at gate_01, tracks 3 & 4")
    assert describe_anomaly(s.to_dict())[1].startswith("Two people only 310 mm apart")


def test_loitering_and_unknown_descriptions():
    l = AnomalyEvent("LOITERING", "gate_01", [7], details={"dwell_seconds": 42.3})
    assert describe_anomaly(l.to_dict()) == ("LOITERING", "Person staying in the gate for 42 s, track 7")
    assert describe_anomaly({"type": "SOMETHING_NEW"})[0] == "SOMETHING NEW"


def test_gui_stream_has_no_alert_text(replay_config):
    from src.pipeline import Pipeline

    pipeline = Pipeline(replay_config)
    frame = np.full((480, 640, 3), 90, dtype=np.uint8)
    clean = pipeline._render_commissioning_view(frame.copy(), None, [])
    pipeline._recent_anomalies = [
        AnomalyEvent("WRONG_DIRECTION", "gate_01", [1], severity="CRITICAL"),
        AnomalyEvent("TAILGATING", "gate_01", [1, 2], severity="CRITICAL"),
    ]
    with_alerts = pipeline._render_commissioning_view(frame.copy(), None, [])
    assert np.array_equal(clean, with_alerts)


# --- tailgating by people count ------------------------------------------------------

def _people(n, x0=200):
    from src.tracker import Track
    return [Track(i + 1, [x0 + 60 * i, 200, x0 + 60 * i + 40, 240]) for i in range(n)]


def _occupancy_detector(**cfg):
    from src.anomaly import AnomalyDetector
    zones = {"gate_01": {"roi_zone": {"polygon": [[100, 100], [540, 100], [540, 400], [100, 400]]}}}
    return AnomalyDetector({"tailgating": {"enabled": True, **cfg},
                            "wrong_direction": {"enabled": False}, "loitering": {"enabled": False}}, zones)


def _tailgates(det, counts):
    out = []
    for n in counts:
        out += [e for e in det.check(_people(n), []) if e.anomaly_type == "TAILGATING"]
    return out


def test_two_people_in_the_gate_is_tailgating():
    det = _occupancy_detector()
    events = _tailgates(det, [1, 1, 2, 2, 2, 2, 2])
    assert len(events) == 1 and events[0].details == {"people": 2, "method": "occupancy"}


def test_one_frame_glitch_does_not_alert_and_more_people_alert_again():
    det = _occupancy_detector()
    assert _tailgates(det, [1, 2, 1, 1, 1, 1, 1, 2, 1, 1]) == []     # single-frame glitches
    events = _tailgates(det, [2, 2, 2, 3, 3, 3, 3])
    assert [e.details["people"] for e in events] == [2, 3]           # a third person joins


def test_second_person_seen_every_other_frame_still_alerts():
    """Close behind someone, the second person is often visible only every other frame."""
    det = _occupancy_detector()
    assert len(_tailgates(det, [1, 2, 1, 2, 1])) == 1


def test_depth_heads_count_when_yolox_sees_one_person():
    det = _occupancy_detector()
    events = [e for _ in range(4) for e in det.check(_people(1), [], depth_people=2)
              if e.anomaly_type == "TAILGATING"]
    assert len(events) == 1 and events[0].details["people"] == 2


def test_tailgating_re_arms_after_the_gate_clears():
    det = _occupancy_detector()
    first = _tailgates(det, [2, 2, 2, 2])
    again = _tailgates(det, [1, 1, 1, 1, 2, 2, 2])   # gate back to one person for 4 frames
    assert len(first) == 1 and len(again) == 1


def test_people_outside_the_roi_do_not_count():
    det = _occupancy_detector()
    assert _tailgates(det, [0] * 3) == []
    from src.tracker import Track
    outside = [Track(1, [300, 200, 340, 240]), Track(2, [10, 10, 40, 40])]
    assert [e for _ in range(5) for e in det.check(outside, []) if e.anomaly_type == "TAILGATING"] == []


def test_describe_occupancy_tailgating():
    from src.anomaly import describe_anomaly
    alert = {"type": "TAILGATING", "gate": "gate_01", "details": {"people": 3, "method": "occupancy"}}
    assert describe_anomaly(alert) == ("TAILGATING", "3 people in the gate at gate_01")


def test_bidirectional_mode_allows_out_without_wrong_direction():
    from src.anomaly import AnomalyDetector
    from src.counter import CountEvent
    det = AnomalyDetector({"tailgating": {"enabled": False},
                           "wrong_direction": {"enabled": True},
                           "loitering": {"enabled": False}}, {})
    out_event = CountEvent("LINE_CROSSING", "gate_01", 1, direction="OUT", total_out=1)
    assert det.check([], [out_event], allowed_direction="BOTH") == []
    assert len(det.check([], [out_event], allowed_direction="IN")) == 1
