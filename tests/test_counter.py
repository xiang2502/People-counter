"""Line-crossing and occupancy counting."""

from src.counter import Counter
from src.tracker import Track

ZONES = {
    "gate_01": {
        "counting_line": {"start": [100, 240], "end": [540, 240], "direction_in": "top_to_bottom"},
        "roi_zone": {"polygon": [[80, 60], [560, 60], [560, 420], [80, 420]], "max_occupancy": 2},
    }
}


def _track(track_id, history):
    x, y = history[-1]
    return Track(track_id, [x - 20, y - 20, x + 20, y + 20], history=list(history))


def _walk(counter, track_id, ys, x=320):
    history = []
    for y in ys:
        history.append((x, y))
        counter.update([_track(track_id, history)])


def test_top_to_bottom_counts_in():
    c = Counter(ZONES)
    _walk(c, 1, range(150, 330, 20))
    assert c.get_state()["total_in"] == 1
    assert c.get_state()["total_out"] == 0


def test_bottom_to_top_counts_out():
    c = Counter(ZONES)
    _walk(c, 1, range(330, 150, -20))
    assert c.get_state()["total_out"] == 1
    assert c.get_state()["total_in"] == 0


def test_same_id_can_go_in_and_later_out():
    c = Counter(ZONES)
    _walk(c, 1, list(range(150, 330, 20)) + [330] * 10 + list(range(330, 150, -20)))
    assert (c.total_in, c.total_out) == (1, 1)


def test_quick_turn_back_is_not_counted_twice():
    """Cooldown: stepping over the line and straight back is one count, not two."""
    c = Counter(ZONES, cooldown_frames=10)
    _walk(c, 1, [180, 200, 220, 270, 290, 300, 220, 190, 170])
    assert c.total_in + c.total_out == 1


def test_exit_during_cooldown_does_not_drop_out_and_double_count_in():
    """A track leaving during cooldown must not flip side silently and later double-count IN."""
    c = Counter(ZONES, cooldown_frames=10)
    # Cross IN, immediately move back OUT, wait past cooldown on OUT, then cross IN again.
    _walk(c, 1, [180, 200, 270, 290] + [200] * 12 + [270, 290])
    assert (c.total_in, c.total_out) == (1, 1)

    c2 = Counter(ZONES, cooldown_frames=10)
    # Cross IN, briefly dip OUT inside cooldown, return IN, then later repeat: still (1, 0).
    _walk(c2, 1, [180, 200, 270, 290, 200, 200] + [290] * 12)
    assert (c2.total_in, c2.total_out) == (1, 0)


def test_standing_on_the_line_never_counts():
    c = Counter(ZONES)
    _walk(c, 1, [200, 220] + [235, 245, 232, 250, 238, 255] * 5)  # jitter inside the dead band
    assert c.total_in + c.total_out == 0


def test_jitter_across_the_dead_band_needs_settling():
    c = Counter(ZONES)
    _walk(c, 1, [200, 210] + [205, 275] * 6)  # alternate sides every frame
    assert c.total_in + c.total_out == 0


def test_pausing_on_the_line_then_walking_on_counts_once_in_the_right_direction():
    c = Counter(ZONES)
    _walk(c, 1, [180, 200, 215] + [240, 238, 244, 236] * 5 + [270, 290, 310])
    assert (c.total_in, c.total_out) == (1, 0)


def test_coasting_positions_do_not_count():
    c = Counter(ZONES)
    for i, y in enumerate([180, 200, 220, 280, 300, 320]):
        t = _track(1, [(320, y)])
        t.coasting = i >= 3            # the tracker only predicted these
        c.update([t])
    assert c.total_in + c.total_out == 0


def test_passing_beyond_the_ends_of_the_line_does_not_count():
    c = Counter(ZONES)
    _walk(c, 1, range(150, 330, 20), x=600)  # line spans x 100..540
    assert c.total_in + c.total_out == 0


def test_diagonal_line_direction():
    zones = {"g": {"counting_line": {"start": [100, 100], "end": [500, 400], "direction_in": "left_to_right"},
                   "roi_zone": {"polygon": []}}}
    c = Counter(zones)
    for i, x in enumerate(range(200, 440, 20)):
        c.update([_track(1, [(x, 250)])])
    assert (c.total_in, c.total_out) == (1, 0)


def test_warns_when_people_walk_along_the_line():
    c = Counter(ZONES, forget_frames=2)
    for tid in range(1, 7):     # everyone walks left to right, parallel to the horizontal line
        for x in range(120, 520, 40):
            c.update([_track(tid, [(x, 200)])])
        for _ in range(3):
            c.update([])
    assert c.line_warning and "along the counting line" in c.line_warning
    assert c.total_in + c.total_out == 0


def test_no_warning_when_people_cross_the_line():
    c = Counter(ZONES, forget_frames=2)
    for tid in range(1, 7):
        _walk(c, tid, range(120, 380, 20))
        for _ in range(3):
            c.update([])
    assert c.line_warning is None and c.total_in == 6


def test_no_count_without_crossing():
    c = Counter(ZONES)
    _walk(c, 1, range(100, 220, 10))
    assert c.get_state()["total_in"] == 0


def test_occupancy_and_reset():
    c = Counter(ZONES)
    c.update([_track(1, [(300, 200)]), _track(2, [(400, 300)]), _track(3, [(10, 10)])])
    assert c.get_state()["occupancy"] == 2
    c.reset()
    assert c.get_state() == {"total_in": 0, "total_out": 0, "occupancy": 0, "net": 0}


def test_warns_when_people_are_lost_just_before_the_line():
    """Line at the edge of the tracked area (e.g. at the kiosk): tracks end short of it."""
    c = Counter(ZONES, forget_frames=2)
    for tid in range(1, 7):
        _walk(c, tid, range(120, 230, 10))     # walk down towards the line at y=240, then vanish
        for _ in range(3):
            c.update([])
    assert c.line_warning and "only tracked on one side" in c.line_warning
    assert c.total_in + c.total_out == 0


def _lost_at_the_line(counter, first_ids=(1,), gap=3, second_start=265):
    """Track 1 walks down to just before the line and is lost; after `gap` empty frames a new
    track appears just past the line and walks on."""
    for y in range(150, 235, 15):
        counter.update([_track(first_ids[0], [(320, y)])])
    for _ in range(gap):
        counter.update([])
    for y in range(second_start, 340, 15):
        counter.update([_track(2, [(320, y)])])


def test_track_lost_at_the_line_is_handed_over_and_counted():
    c = Counter(ZONES)
    _lost_at_the_line(c)
    assert (c.total_in, c.total_out) == (1, 0)


def test_no_handover_after_too_long_or_too_far():
    late = Counter(ZONES, handover_frames=5)
    _lost_at_the_line(late, gap=10)
    far = Counter(ZONES)
    for y in range(150, 235, 15):
        far.update([_track(1, [(150, y)])])
    for y in range(265, 340, 15):
        far.update([_track(2, [(480, y)])])       # someone else, 330 px away
    assert late.total_in + late.total_out == 0
    assert far.total_in + far.total_out == 0


def test_handover_happens_once():
    c = Counter(ZONES)
    _lost_at_the_line(c)
    for y in range(265, 340, 15):               # a third track appears there too
        c.update([_track(3, [(330, y)])])
    assert c.total_in == 1
