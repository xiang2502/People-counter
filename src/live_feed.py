"""
Live camera feed for the GUI: reads the camera on its own thread.

Head detection takes far longer than one camera frame on a CPU. Reading and showing the
camera here keeps the video smooth, while the pipeline always processes the newest frame.
"""

import logging
import threading

logger = logging.getLogger(__name__)


class LiveFeed:
    def __init__(self, sensor, on_frame, view_needs_depth=lambda: True):
        """
        Args:
            sensor: connected sensor; only this thread reads it until stop()
            on_frame: called on this thread with (depth, color) for every camera frame
            view_needs_depth: False lets frames that are only displayed skip the depth work
        """
        self._sensor = sensor
        self._on_frame = on_frame
        self._view_needs_depth = view_needs_depth
        self._wanted = False
        self._latest = None
        self._ready = threading.Condition()
        self._stop = threading.Event()
        self._abandoned = False
        self._thread = threading.Thread(target=self._run, name="LiveFeed", daemon=True)

    def start(self):
        self._thread.start()

    def next(self, timeout=0.1):
        """The next (depth, color) the camera delivers; (None, None) if there is none in time."""
        with self._ready:
            self._wanted = True
            if self._latest is None:
                self._ready.wait(timeout)
            frames, self._latest = self._latest, None
        return frames or (None, None)

    def stop(self, timeout=3.0):
        """Stop reading. Afterwards the caller may disconnect the sensor."""
        self._stop.set()
        self._thread.join(timeout)
        self._abandoned = self._thread.is_alive()  # stuck reconnecting: it cleans up itself

    def _run(self):
        display_error_logged = False
        while not self._stop.is_set():
            wanted = self._wanted
            try:
                depth, color = self._sensor.get_frames(with_depth=wanted or self._view_needs_depth())
            except Exception as e:  # unplugged and reconnecting failed: keep trying
                logger.error(f"Camera read failed: {e}")
                self._stop.wait(1.0)
                continue
            if color is None:
                self._stop.wait(0.005)
                continue
            if wanted:
                with self._ready:
                    self._wanted = False
                    self._latest = (depth, color)
                    self._ready.notify()
            try:
                self._on_frame(depth, color)
            except Exception:  # a display problem must not stop counting
                if not display_error_logged:
                    logger.exception("Could not draw the live view")
                    display_error_logged = True
        if self._abandoned:
            self._sensor.disconnect()
