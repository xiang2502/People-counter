"""LiveFeed: the live view follows the camera, not the (slow) detector."""

import time

from src.live_feed import LiveFeed


class _Camera:
    def __init__(self):
        self.n = 0
        self.fail_at = None

    def get_frames(self, with_depth=True):
        time.sleep(0.005)
        self.n += 1
        if self.n == self.fail_at:
            raise RuntimeError("unplugged")
        return ("depth" if with_depth else None), self.n


def test_every_frame_is_shown_while_the_consumer_gets_only_the_newest():
    shown, cam = [], _Camera()
    feed = LiveFeed(cam, lambda d, c: shown.append(c))
    feed.start()
    first = feed.next(1.0)[1]
    time.sleep(0.2)  # slow detector
    second = feed.next(1.0)[1]
    feed.stop()
    assert second > first + 5                # skipped the stale frames
    assert shown == list(range(1, cam.n + 1))  # the view did not
    reads = cam.n
    time.sleep(0.05)
    assert cam.n == reads                    # nothing reads the camera after stop()


def test_frames_that_are_only_displayed_skip_depth():
    shown, cam = [], _Camera()
    feed = LiveFeed(cam, lambda d, c: shown.append(d), view_needs_depth=lambda: False)
    feed.start()
    assert feed.next(1.0)[0] == "depth"  # the pipeline always gets depth
    time.sleep(0.1)
    feed.stop()
    assert shown.count("depth") <= 2 and shown.count(None) > 5


def test_camera_and_display_errors_do_not_stop_the_feed():
    cam = _Camera()
    cam.fail_at = 2
    feed = LiveFeed(cam, lambda d, c: 1 / 0)
    feed.start()
    time.sleep(1.2)
    assert feed.next(1.0)[1] > 2
    feed.stop()
