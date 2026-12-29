#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Orbbec Femto Bolt depth sensor driver.

Handles connection, frame capture, depth-to-color alignment,
and USB reconnection for the Orbbec Femto Bolt (time-of-flight depth + RGB, USB 3).

The Bolt has no 640x480 mode, so it streams a native mode and the aligned pair is
scaled to sensor.output_resolution. Zones and the pixel thresholds in config.json
refer to that output size.

Requirements:
    - pip install pyorbbecsdk2  (Orbbec SDK v2 Python wrapper; bundles the
      native libOrbbecSDK, no separate SDK install needed)
    - Linux: install the Orbbec udev rules once (see README), otherwise opening the
      camera fails with "openUsbDevice failed"
    - macOS: run with sudo, otherwise opening the camera fails with
      "uvc_open failed ... Return Code: -3" (the OS UVC driver owns the device)

Usage:
    sensor = FemtoBoltSensor(config.sensor)
    sensor.connect()
    while True:
        depth, color = sensor.get_frames()
        if depth is not None:
            process(depth, color)
    sensor.disconnect()
"""

import sys
import time
import logging
import os

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Femto Bolt modes used when config.json does not say (narrow-view depth, 4:3 color)
DEFAULT_RESOLUTION = {"depth": [640, 576], "color": [1280, 960]}


class FemtoBoltSensor:
    """
    Orbbec Femto Bolt time-of-flight depth sensor driver.

    Designed for overhead mounting at e-gates. Provides depth + color frames
    via the Orbbec SDK v2 (pyorbbecsdk2).
    """

    def __init__(self, sensor_config):
        """
        Args:
            sensor_config: DotDict with sensor section from config.json
                - depth_resolution: [640, 576]
                - depth_fps: 30
                - color_resolution: [1280, 960]
                - color_fps: 30
                - output_resolution: [640, 480]  (size of the frames returned)
                - floor_distance_mm: 2800
                - reconnect_attempts: 5
                - reconnect_delay_sec: 2
        """
        self.config = sensor_config
        self.floor_distance_mm = sensor_config.get("floor_distance_mm", 2800)
        self.reconnect_attempts = sensor_config.get("reconnect_attempts", 5)
        self.reconnect_delay = sensor_config.get("reconnect_delay_sec", 2)

        # SDK objects (initialized on connect)
        self._pipeline = None
        self._config = None
        self._align = None
        self._output_size = tuple(sensor_config.get("output_resolution", [640, 480]))
        self._ob = None
        self._connected = False
        self._closed = False
        self.intrinsics = None  # calibration.Intrinsics of the (color-aligned) frames

    def connect(self):
        """
        Initialize the Orbbec Femto Bolt and start streaming.

        Raises:
            RuntimeError: If sensor cannot be found or initialized.
        """
        try:
            import pyorbbecsdk as ob
        except ImportError:
            raise ImportError(
                "pyorbbecsdk is not installed.\n"
                "Install the Orbbec SDK v2 Python wrapper:  pip install pyorbbecsdk2\n"
                "(on macOS, run the program with sudo to access the camera)"
            )
        self._ob = ob

        self._closed = False
        for attempt in range(1, self.reconnect_attempts + 1):
            try:
                logger.info(f"Connecting to Orbbec Femto Bolt (attempt {attempt}/{self.reconnect_attempts})...")

                self._pipeline = ob.Pipeline()
                self._config = ob.Config()
                self._warn_if_slow_usb()

                # Configure depth stream (required)
                depth_profiles = self._pipeline.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR)
                depth_profile = self._pick_profile(depth_profiles, "depth")
                self._config.enable_stream(depth_profile)
                logger.info(f"Depth stream: {depth_profile.get_width()}x{depth_profile.get_height()} "
                            f"@ {depth_profile.get_fps()}fps ({depth_profile.get_format()})")

                # Configure color stream (optional)
                has_color = False
                try:
                    color_profiles = self._pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
                    color_profile = self._pick_profile(color_profiles, "color")
                    self._config.enable_stream(color_profile)
                    has_color = True
                    logger.info(f"Color stream: {color_profile.get_width()}x{color_profile.get_height()} "
                                f"@ {color_profile.get_fps()}fps ({color_profile.get_format()})")
                except Exception as e:
                    logger.warning(f"Color stream not available: {e}. Running depth-only.")

                # Deliver depth + color together, then map depth onto the color
                # image so detector bboxes index the same pixels in the height map.
                if has_color:
                    try:
                        self._pipeline.enable_frame_sync()
                    except Exception as e:
                        logger.debug(f"Frame sync not supported: {e}")
                    self._align = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
                else:
                    self._align = None

                self._pipeline.start(self._config)
                self.intrinsics = self._read_intrinsics(color_profile if has_color else depth_profile)
                self._connected = True
                logger.info("Orbbec Femto Bolt connected successfully.")
                return

            except Exception as e:
                logger.error(f"Connection attempt {attempt} failed: {e}")
                self._pipeline = None

                # Access denied (libusb -3): retrying cannot help, fail immediately.
                if "uvc_open" in str(e) and "Return Code: -3" in str(e):
                    raise RuntimeError(
                        f"Camera access denied: {e}\n"
                        f"On macOS the camera needs root. Run with the env's python under sudo, e.g.:\n"
                        f"  sudo {sys.executable} main.py"
                    )

                if sys.platform.startswith("linux") and "openUsbDevice failed" in str(e):
                    raise RuntimeError(
                        f"Camera access denied: {e}\n"
                        f"Install the Orbbec udev rules once (see README, 'Linux'), then replug the camera."
                    )

                if attempt < self.reconnect_attempts:
                    time.sleep(self.reconnect_delay)
                else:
                    raise RuntimeError(
                        f"Failed to connect to Orbbec Femto Bolt after {self.reconnect_attempts} attempts.\n"
                        f"Last error: {e}\n"
                        f"Check: USB connection, pyorbbecsdk2 installation."
                    )

    def _warn_if_slow_usb(self):
        """On USB 2 the Bolt still connects, but its depth arrives corrupted or not at all."""
        try:
            link = self._pipeline.get_device().get_device_info().get_connection_type()
        except Exception as e:
            logger.debug(f"Could not read the USB connection type: {e}")
            return
        if link.startswith("USB2"):
            logger.warning(f"Camera is connected as {link}: depth will be missing or corrupt. "
                           f"Use a USB 3 port and cable, and push the plug fully in.")

    def _read_intrinsics(self, profile):
        """Factory intrinsics from the SDK (depth is aligned to color, so use the color stream)."""
        from src.calibration import Intrinsics

        try:
            k = profile.get_intrinsic()
            if k.fx > 0 and k.width > 0:
                logger.info(f"Camera intrinsics (factory): fx={k.fx:.1f} fy={k.fy:.1f} "
                            f"cx={k.cx:.1f} cy={k.cy:.1f} {k.width}x{k.height}")
                return Intrinsics(k.fx, k.fy, k.cx, k.cy, k.width, k.height, "sdk").scaled_to(*self._output_size)
        except Exception as e:
            logger.warning(f"Could not read camera intrinsics: {e}")
        return None

    def _pick_profile(self, profiles, kind):
        """Choose the configured resolution/fps if the camera offers it, else the default."""
        width, height = self.config.get(f"{kind}_resolution", DEFAULT_RESOLUTION[kind])
        fps = self.config.get(f"{kind}_fps", 30)
        # MJPG first for color: raw formats use many times the USB bandwidth depth also needs
        formats = [self._ob.OBFormat.MJPG] if kind == "color" else []
        for fmt in formats + [self._ob.OBFormat.UNKNOWN_FORMAT]:
            try:
                return profiles.get_video_stream_profile(width, height, fmt, fps)
            except Exception:
                continue
        else:
            logger.info(f"{kind} {width}x{height}@{fps} not offered; using camera default.")
            return profiles.get_default_video_stream_profile()

    def get_frames(self, with_depth=True):
        """
        Capture one aligned depth + color frame pair.

        Args:
            with_depth: False skips aligning and reading depth (display-only frames)

        Returns:
            tuple: (depth_frame, color_frame)
                - depth_frame: np.ndarray (H, W) uint16 in millimeters, or None
                - color_frame: np.ndarray (H, W, 3) uint8 BGR, or None
        """
        if self._closed:
            return None, None  # disconnected on purpose (shutdown): do not reopen the camera
        if not self._connected or self._pipeline is None:
            logger.warning("Sensor not connected. Attempting reconnect...")
            self.connect()

        try:
            frameset = self._pipeline.wait_for_frames(100)  # 100ms timeout
            if frameset is None:
                return None, None
            # Drain any older buffered frames so display & detection stay near real time
            for _ in range(10):
                newer = self._pipeline.wait_for_frames(1)
                if newer is None:
                    break
                frameset = newer

            if self._align is not None and with_depth:
                aligned = self._align.process(frameset)
                if aligned is None:
                    return None, None
                frameset = aligned.as_frame_set()

            depth_frame = None
            color_frame = None

            # Extract depth, converted to millimetres via the device depth scale
            depth = frameset.get_depth_frame() if with_depth else None
            if depth is not None:
                depth_data = np.frombuffer(depth.get_data(), dtype=np.uint16)
                depth_data = depth_data.reshape((depth.get_height(), depth.get_width()))
                scale = depth.get_depth_scale()
                if scale and scale != 1.0:
                    depth_data = (depth_data.astype(np.float32) * scale).astype(np.uint16)
                depth_frame = depth_data

            # Extract color
            color = frameset.get_color_frame()
            if color is not None:
                color_frame = self._convert_color_format(color)

            return self._to_output_size(depth_frame, color_frame)

        except Exception as e:
            logger.error(f"Frame capture error: {e}")
            self._connected = False
            return None, None

    def _to_output_size(self, depth, color):
        """Scale an aligned pair to the output size; depth is picked, never averaged across edges."""
        size = self._output_size
        if depth is not None and depth.shape[1::-1] != size:
            depth = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST)
        if color is not None and color.shape[1::-1] != size:
            color = cv2.resize(color, size, interpolation=cv2.INTER_AREA)
        return depth, color

    def _convert_color_format(self, color_frame_obj):
        """Convert an SDK color frame (RGB/BGR/MJPG/YUYV/UYVY/NV12/I420) to BGR."""
        fmt = self._ob.OBFormat
        try:
            data = np.frombuffer(color_frame_obj.get_data(), dtype=np.uint8)
            h = color_frame_obj.get_height()
            w = color_frame_obj.get_width()
            f = color_frame_obj.get_format()

            if f == fmt.RGB:
                return cv2.cvtColor(data.reshape((h, w, 3)), cv2.COLOR_RGB2BGR)
            if f == fmt.BGR:
                return data.reshape((h, w, 3)).copy()
            if f == fmt.MJPG:
                return cv2.imdecode(data, cv2.IMREAD_COLOR)
            if f == fmt.YUYV:
                return cv2.cvtColor(data.reshape((h, w, 2)), cv2.COLOR_YUV2BGR_YUYV)
            if f == fmt.UYVY:
                return cv2.cvtColor(data.reshape((h, w, 2)), cv2.COLOR_YUV2BGR_UYVY)
            if f == fmt.NV12:
                return cv2.cvtColor(data.reshape((h * 3 // 2, w)), cv2.COLOR_YUV2BGR_NV12)
            if f == fmt.I420:
                return cv2.cvtColor(data.reshape((h * 3 // 2, w)), cv2.COLOR_YUV2BGR_I420)

            logger.warning(f"Unsupported color format: {f}")
            return None
        except Exception as e:
            logger.warning(f"Color format conversion failed: {e}")
            return None

    def get_height_map(self, depth_frame):
        """
        Convert depth frame to height-from-floor map.

        For overhead mount: height = floor_distance_mm - depth_value.
        Pixels with depth=0 (invalid) are set to height=0.

        Args:
            depth_frame: np.ndarray (H, W) uint16 depth in mm

        Returns:
            np.ndarray (H, W) float32 height from floor in mm
        """
        if depth_frame is None:
            return None

        # Convert to float, handle invalid pixels (depth == 0)
        depth_float = depth_frame.astype(np.float32)
        valid_mask = depth_float > 0

        height_map = np.zeros_like(depth_float)
        height_map[valid_mask] = self.floor_distance_mm - depth_float[valid_mask]

        # Clamp negative heights (depth > floor_distance means floor or below)
        height_map = np.clip(height_map, 0, self.floor_distance_mm)

        return height_map

    def disconnect(self):
        """Stop streaming and release sensor resources."""
        self._closed = True
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
                logger.info("Orbbec Femto Bolt disconnected.")
            except Exception as e:
                logger.warning(f"Error during disconnect: {e}")
            finally:
                self._pipeline = None
                self._connected = False

    @property
    def is_connected(self):
        return self._connected

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()
        return False


VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".m4v")


def expand_video_sources(source):
    """
    Turn a file, a folder, or a list of files/folders into an ordered list of video paths.

    Folders contribute their video files (by extension) in name order; an RGB + depth
    recording folder (src/recorder.py), or a folder of them, contributes its color.mp4.
    """
    import os

    from src.recorder import is_recording

    items = [source] if isinstance(source, (str, os.PathLike)) else list(source)
    paths = []
    for item in items:
        item = os.fspath(item)
        if os.path.isdir(item) and is_recording(item):
            paths.append(os.path.join(item, "color.mp4"))
        elif os.path.isdir(item):
            for f in sorted(os.listdir(item)):
                full = os.path.join(item, f)
                if f.startswith("."):
                    continue
                if f.lower().endswith(VIDEO_EXTENSIONS):
                    paths.append(full)
                elif os.path.isdir(full) and is_recording(full):
                    paths.append(os.path.join(full, "color.mp4"))
        else:
            paths.append(item)
    return paths


class FileSensor:
    """
    Replay sensor for development: plays one or more video files.

    Simulates depth by converting to grayscale (for pipeline testing
    without a physical sensor), so the depth height filter should be
    disabled during replay.

    By default each clip plays once and the playlist stops at the end
    (finished == True); with loop=True the playlist restarts.

    Usage:
        sensor = FileSensor("test_video.mp4", floor_distance_mm=2800)
        sensor = FileSensor("tests/test_clips/")            # every video in a folder
        sensor = FileSensor(["a.mp4", "b.mp4"], loop=True)
        sensor.connect()
        depth, color = sensor.get_frames()
    """

    def __init__(self, source, floor_distance_mm=2800, loop=False):
        self.playlist = expand_video_sources(source)
        self.floor_distance_mm = floor_distance_mm
        self.loop = loop

        self.clip_index = 0      # index into playlist
        self.frame_index = 0     # frames read from the current clip
        self.frame_count = 0     # frames in the current clip (0 if unknown)
        self.finished = False    # True once the last clip has ended (no loop)
        self.clip_changed = False  # set when a new clip starts; the pipeline clears it

        self._cap = None
        self._connected = False
        self.intrinsics = None  # unknown for video; calibration's saved intrinsics are used
        self.real_depth = False  # True while playing an RGB + depth recording
        self.recording_dir = None

    @property
    def video_path(self):
        return self.playlist[self.clip_index] if self.playlist else ""

    def connect(self):
        if not self.playlist:
            raise RuntimeError("No video files to play")
        self._open_clip(0)
        self._connected = True

    def _open_clip(self, index):
        if self._cap is not None:
            self._cap.release()
        self.clip_index = index
        self._cap = cv2.VideoCapture(self.video_path)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open video: {self.video_path}")
        self.frame_index = 0
        self.frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.clip_changed = True
        self._set_recording(self.video_path)
        logger.info(f"FileSensor playing clip {index + 1}/{len(self.playlist)}: {self.video_path}")

    def get_frames(self):
        if not self._connected or self.finished:
            return None, None

        ret, frame = self._cap.read()
        while not ret:
            # Current clip ended: next clip, loop, or finish
            if self.clip_index + 1 < len(self.playlist):
                self._open_clip(self.clip_index + 1)
            elif self.loop:
                self._open_clip(0)
            else:
                self.finished = True
                logger.info("FileSensor: end of playlist.")
                return None, None
            ret, frame = self._cap.read()
            if not ret and self.frame_count == 0 and len(self.playlist) == 1:
                self.finished = True  # unreadable single clip: avoid spinning
                return None, None

        self.frame_index += 1
        color_frame = frame

        if self.real_depth:
            depth_frame = cv2.imread(os.path.join(self.recording_dir, "depth", f"{self.frame_index - 1:06d}.png"),
                                     cv2.IMREAD_UNCHANGED)
            if depth_frame is None or depth_frame.shape[:2] != color_frame.shape[:2]:
                depth_frame = np.zeros(color_frame.shape[:2], np.uint16)
            return depth_frame, color_frame

        # Simulate depth: grayscale scaled to plausible depth range
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.uint16)
        # Map 0-255 → ~1000-3000mm (simulated overhead depth)
        depth_frame = (gray * 8 + 1000).astype(np.uint16)

        return depth_frame, color_frame

    def _set_recording(self, path):
        """Real depth + intrinsics when the clip is an RGB + depth recording."""
        from src.calibration import Intrinsics
        from src.recorder import is_recording, load_meta

        self.real_depth = is_recording(path)
        self.recording_dir = os.path.dirname(path) if self.real_depth else None
        self.intrinsics = None
        if self.real_depth:
            k = load_meta(self.recording_dir).get("intrinsics")
            self.intrinsics = Intrinsics(**k) if k else None
            logger.info(f"FileSensor: RGB + depth recording ({self.recording_dir})")

    @property
    def progress(self):
        """Replay position for status displays."""
        import os

        return {
            "clip": os.path.basename(self.video_path),
            "clip_index": self.clip_index + 1,
            "clip_total": len(self.playlist),
            "frame": self.frame_index,
            "frame_total": self.frame_count,
            "finished": self.finished,
        }

    def get_height_map(self, depth_frame):
        if depth_frame is None:
            return None
        depth_float = depth_frame.astype(np.float32)
        valid_mask = depth_float > 0
        height_map = np.zeros_like(depth_float)
        height_map[valid_mask] = self.floor_distance_mm - depth_float[valid_mask]
        height_map = np.clip(height_map, 0, self.floor_distance_mm)
        return height_map

    def disconnect(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            self._connected = False
            logger.info("FileSensor disconnected.")

    @property
    def is_connected(self):
        return self._connected

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()
        return False


class RTSPSensor:
    """
    RTSP / Hikvision IP camera driver (RGB-only, no depth channel).

    Provides color frames via OpenCV FFmpeg backend and returns depth=None
    so the pipeline automatically disables depth-dependent filtering/fusion.
    """

    real_depth = False
    intrinsics = None

    def __init__(self, sensor_config):
        self.config = sensor_config
        self.floor_distance_mm = sensor_config.get("floor_distance_mm", 2800)
        self.reconnect_attempts = sensor_config.get("reconnect_attempts", 5)
        self.reconnect_delay = sensor_config.get("reconnect_delay_sec", 2)
        self._output_size = tuple(sensor_config.get("output_resolution", [640, 480]))
        self.url = self._build_url(sensor_config)
        self._cap = None
        self._connected = False
        self._closed = False

    @staticmethod
    def _build_url(cfg):
        url = cfg.get("url") or cfg.get("rtsp_url") or cfg.get("source")
        if url:
            return url
        ip = cfg.get("ip", "192.168.1.64")
        port = int(cfg.get("port", 554))
        user = cfg.get("username", "admin")
        password = cfg.get("password", "")
        channel = cfg.get("channel", "102")
        auth = f"{user}:{password}@" if user else ""
        return f"rtsp://{auth}{ip}:{port}/Streaming/Channels/{channel}"

    @staticmethod
    def _safe_url_for_log(url):
        if "://" in url and "@" in url:
            scheme, rest = url.split("://", 1)
            _, host = rest.rsplit("@", 1)
            return f"{scheme}://***@{host}"
        return url

    def _open_capture(self):
        if "OPENCV_FFMPEG_CAPTURE_OPTIONS" not in os.environ:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def connect(self):
        self._closed = False
        safe_url = self._safe_url_for_log(self.url)
        for attempt in range(1, self.reconnect_attempts + 1):
            try:
                logger.info(f"Connecting to RTSP camera {safe_url} (attempt {attempt}/{self.reconnect_attempts})...")
                cap = self._open_capture()
                if not cap.isOpened():
                    cap.release()
                    raise RuntimeError(f"Failed to open RTSP stream: {safe_url}")
                ok, frame = cap.read()
                if not ok or frame is None:
                    cap.release()
                    raise RuntimeError(f"RTSP stream opened but returned no frames: {safe_url}")
                self._cap = cap
                self._connected = True
                h, w = frame.shape[:2]
                logger.info(f"RTSP camera connected ({w}x{h} -> {self._output_size[0]}x{self._output_size[1]}).")
                return
            except Exception as e:
                logger.error(f"RTSP connection attempt {attempt} failed: {e}")
                if attempt < self.reconnect_attempts:
                    time.sleep(self.reconnect_delay)
        raise RuntimeError(f"Failed to connect to RTSP camera {safe_url} after {self.reconnect_attempts} attempts.")

    def grab_frame(self):
        """Discard one buffered frame without decoding (keeps RTSP stream real-time)."""
        if not self._connected or self._closed or self._cap is None:
            return False
        return bool(self._cap.grab())

    def get_frames(self, with_depth=True):
        if not self._connected or self._closed or self._cap is None:
            return None, None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            logger.warning("RTSP frame read failed; attempting reconnect...")
            self._cap.release()
            self._cap = None
            self._connected = False
            try:
                self.connect()
                ok, frame = self._cap.read()
            except Exception as e:
                logger.error(f"RTSP reconnect failed: {e}")
                return None, None
            if not ok or frame is None:
                return None, None

        ow, oh = self._output_size
        if frame.shape[1] != ow or frame.shape[0] != oh:
            frame = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
        return None, frame

    def get_height_map(self, depth_frame):
        return None

    def disconnect(self):
        self._closed = True
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._connected = False
        logger.info("RTSPSensor disconnected.")

    @property
    def is_connected(self):
        return self._connected

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()
        return False
