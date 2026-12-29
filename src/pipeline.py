#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Main processing pipeline for People Counter E-Gates.

Orchestrates: Sensor → YOLOX Detection → Depth Filter → ByteTrack Tracking
              → Counter → Anomaly Detector → Queues (GUI) / Headless Logging

Architecture:
    ┌─────────┐     ┌──────────────┐     ┌───────────┐     ┌─────────┐
    │  Sensor  │────▶│ YOLOX Detect │────▶│  Tracker  │────▶│ Counter │
    │(depth+  │     │ + depth      │     │(ByteTrack)│     │ (IN/OUT │
    │ color)  │     │   filter     │     │           │     │ + zone) │
    └─────────┘     └──────────────┘     └───────────┘     └────┬────┘
                                                                │
                                                          ┌─────▼─────┐
                                                          │  Anomaly  │
                                                          │ Detector  │
                                                          └─────┬─────┘
                                                                │
                        ┌───────────────────────────────────────┴───────────────────────────────────────┐
                        ▼ (Headless)                                                                    ▼ (GUI Mode)
                CSV & JSONL Loggers                                                   Bounded Queues (maxsize=1)
                                                                                        Frame Queue  Stats Queue
                                                                                        Alert Queue (unbounded)

Usage:
    pipeline = Pipeline(config)
    pipeline.run()  # Blocking loop (headless)
"""

import os
import json
import time
import logging
from collections import Counter as TallyCounter
from datetime import datetime
import signal
import copy
import queue
import threading
from typing import Optional, Tuple

import cv2
import numpy as np

from src.config_loader import ConfigLoader
from src.live_feed import LiveFeed
from src.sensor import FemtoBoltSensor, FileSensor, RTSPSensor
from src.yolox_detector import YOLOXDetector
from src.tracker import ByteTracker, SORTTracker
from src.counter import Counter
from src.anomaly import AnomalyDetector
from src.calibration import (CalibrationError, Intrinsics, fit_floor, load_calibration,
                             save_calibration)
from src.depth_analysis import DepthAnalyzer, load_background, median_depth, save_background
from src.fusion import DetectionFuser
from src.recorder import DepthRecorder
from src.utils import (
    draw_overlay, colorize_depth, setup_logging,
    CSVLogger, JSONLLogger, restore_sudo_owner,
)

logger = logging.getLogger(__name__)

_NO_SWITCH = object()  # sentinel: no source change pending


class Pipeline:
    """
    Main processing pipeline.

    Processes frames continuously:
    1. Grabs depth + color frames from sensor
    2. Runs YOLOX head detection on color frame
    3. Filters detections by depth height-from-floor
    4. Updates ByteTrack multi-object tracker
    5. Updates counter (line crossings + zone occupancy)
    6. Evaluates anomalies (tailgating, wrong-direction, loitering)
    7. Emits structured logs and populates GUI queues
    """

    def __init__(
        self,
        config: ConfigLoader,
        frame_queue: Optional[queue.Queue] = None,
        stats_queue: Optional[queue.Queue] = None,
        alert_queue: Optional[queue.Queue] = None,
    ):
        """
        Args:
            config: ConfigLoader instance
            frame_queue: Optional bounded queue (maxsize=1) for commissioning GUI preview
            stats_queue: Optional bounded queue (maxsize=1) for real-time stats
            alert_queue: Optional queue for anomaly events
        """
        self.config = config
        self.frame_queue = frame_queue
        self.stats_queue = stats_queue
        self.alert_queue = alert_queue

        self._running = False
        self._paused = False
        self._frame_id = 0
        self._shut_down = False
        self._worker_thread = threading.current_thread()  # set again by run()
        self._pending_reset = None
        self._reset_lock = threading.Lock()
        self._frame_errors = 0
        self.recorder = None             # RGB + depth recording in progress (live camera)
        self._record_request = False
        self._last_recording = None

        # View configuration for GUI live viewer
        self.view_mode = "rgb"           # "rgb" | "depth" | "side_by_side"
        self.show_crosshair = False      # Alignment guide for commissioning
        self.preview_size = (800, 600)   # Pre-rendered resolution for GUI canvas

        # Setup logging
        setup_logging(config.logging)

        # Initialize core components
        self._init_sensor()
        self._init_detector()
        self._init_calibration()
        self._init_tracker()
        self._init_counter()
        self._init_anomaly()
        self._init_loggers()

        # Performance tracking
        self._fps = 0.0
        self._frame_count = 0
        self._fps_timer = time.time()
        self._last_latency_ms = 0.0

        # Recent anomalies for on-screen watermark
        self._recent_anomalies = []

    def _init_sensor(self):
        """Initialize depth sensor (Femto Bolt or FileSensor)."""
        self.sensor_error = None           # set when the sensor cannot be opened
        self.wait_for_source = False       # GUI: keep running (and wait for Add Video) if the camera fails
        self.exit_on_finish = False        # headless replay: stop when the videos end
        self._pending_source = _NO_SWITCH
        self._source_lock = threading.Lock()
        self._feed = None                  # LiveFeed while the GUI shows the live camera
        self._live_tracks = []             # copy of the latest tracks, drawn on the live view
        self._replay = None                # replay bookkeeping (clips, anomaly tally), video only

        sensor_type = self.config.sensor.get("type", "orbbec_femto_bolt")
        if sensor_type == "orbbec_femto_bolt":
            self._set_sensor(None)
        elif sensor_type in ("rtsp", "hikvision"):
            self.sensor = RTSPSensor(self.config.sensor)
            self.source_kind = "camera"
            self._replay = None
        elif sensor_type == "file":
            self._set_sensor(self.config.sensor.get("source", ""))
        else:
            raise ValueError(f"Unknown sensor type: {sensor_type}")

        logger.info(f"Sensor initialized: {sensor_type}")

    def _set_sensor(self, source):
        """Create (not connect) the sensor: None = live camera, else video file(s)/folder."""
        if source is None:
            self.sensor = FemtoBoltSensor(self.config.sensor)
            self.source_kind = "camera"
            self._replay = None
        else:
            self.sensor = FileSensor(
                source,
                self.config.sensor.get("floor_distance_mm", 2800),
                loop=self.config.sensor.get("loop", False),
            )
            self.source_kind = "video"
            self._replay = {"clips": [], "anomalies": TallyCounter(), "summary_written": False,
                            "started": datetime.now()}

    def _connect_sensor(self):
        self.sensor.connect()
        self._live_tracks = []
        if self.source_kind == "camera" and self.frame_queue is not None:
            self._feed = LiveFeed(self.sensor, self._show_live,
                                  view_needs_depth=lambda: self.view_mode != "rgb")
            self._feed.start()

    def _disconnect_sensor(self):
        if self._feed is not None:
            self._feed.stop()
            self._feed = None
        self.sensor.disconnect()

    def _show_live(self, depth_frame, color_frame):
        """Live view (LiveFeed thread): the camera frame with the latest known tracks on it."""
        if self.frame_queue.empty():  # the GUI took the last one; otherwise drawing is wasted work
            self._push_frame(self._render_commissioning_view(color_frame, depth_frame, self._live_tracks))

    def _push_frame(self, rendered_rgb):
        """Latest frame for the GUI (bounded queue, discard stale)."""
        try:
            self.frame_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self.frame_queue.put_nowait(rendered_rgb)
        except queue.Full:
            pass

    @property
    def has_depth(self):
        """Real depth: the live camera, or a replayed RGB + depth recording (plain video has none)."""
        if self.source_kind == "camera":
            return bool(getattr(self.sensor, "real_depth", True))
        return bool(getattr(self.sensor, "real_depth", False))

    def _apply_depth_filter_for_source(self):
        """Plain video depth is simulated from grayscale, so the height filter is off for it."""
        configured = self.config.get("depth_filter", {}).get("enabled", True)
        self.detector.depth_filter_enabled = configured and self.has_depth
        if configured and not self.has_depth:
            logger.info("Depth filter disabled for video replay (simulated depth).")

    def _init_detector(self):
        """Initialize YOLOX head detector."""
        depth_cfg = self.config.get("depth_filter", {})
        self.detector = YOLOXDetector(self.config.detector, depth_cfg)
        self.detector.load_model(str(self.config.project_root))
        self._apply_depth_filter_for_source()
        logger.info("YOLOX head detector loaded.")

    # =========================================================================
    # Floor calibration & parallax correction
    # =========================================================================

    def _init_calibration(self):
        """Load etc/calibration.json (floor plane + intrinsics) if present."""
        cal_cfg = self.config.get("calibration", {})
        path = cal_cfg.get("file", "etc/calibration.json")
        if not os.path.isabs(path):
            path = os.path.join(str(self.config.project_root), path)
        self.calibration_path = path
        self.ground_correction = cal_cfg.get("ground_correction", True)
        self.default_head_height_mm = float(cal_cfg.get("default_head_height_mm", 1600))
        self.calibration = load_calibration(path)
        self.calibration_job = None      # floor calibration capture in progress / result
        self._last_height_map = None
        self._last_depth = None
        if self.calibration:
            c = self.calibration
            logger.info(f"Floor calibration loaded: height {c.camera_height_mm:.0f} mm, "
                        f"tilt {c.tilt_deg:.1f} deg ({c.created_at})")
        else:
            logger.info("No floor calibration: parallax correction off until calibrated.")

        # Depth analysis (objects / people seen by depth), uses the empty-gate background
        da_cfg = self.config.get("depth_analysis", {})
        bg_path = da_cfg.get("background_file", "etc/background_depth.npz")
        if not os.path.isabs(bg_path):
            bg_path = os.path.join(str(self.config.project_root), bg_path)
        self.background_path = bg_path
        df = self.config.get("depth_filter", {})
        self.depth_analyzer = DepthAnalyzer(
            da_cfg,
            head_min_mm=df.get("min_head_height_mm", 1200),
            head_max_mm=df.get("max_head_height_mm", 2100),
            min_separation_mm=self.config.get("anomaly", {}).get("tailgating", {}).get("min_separation_mm", 400),
        )
        self.depth_analyzer.set_background(load_background(bg_path))
        self.depth_result = None

    def _calibration_for(self, w, h):
        return self.calibration.scaled_to(w, h) if self.calibration else None

    def _height_map(self, depth_frame):
        """Height above floor per pixel: calibrated plane if available, else fixed floor distance."""
        if depth_frame is None:
            return None
        calib = self._calibration_for(depth_frame.shape[1], depth_frame.shape[0])
        if calib is not None:
            return calib.height_map(depth_frame)
        return self.sensor.get_height_map(depth_frame)

    def _apply_ground_correction(self, detections, height_map):
        """Set each detection's offset from its head to the floor point below it."""
        if not (self.ground_correction and self.calibration and self.frame_size):
            return
        calib = self._calibration_for(*self.frame_size)
        use_depth = self.has_depth and height_map is not None
        for d in detections:
            h = d.height_mm
            if h is None and use_depth:
                h = self.detector._compute_head_height(height_map, int(d.x1), int(d.y1), int(d.x2), int(d.y2))
                d.height_mm = h
            if h is None or not (500 <= h < calib.camera_height_mm - 100):
                h = self.default_head_height_mm  # no usable depth on the head (or video replay)
            gx, gy = calib.ground_pixel(d.cx, d.cy, h)
            d.ground_offset = (gx - d.cx, gy - d.cy)

    def _depth_geometry(self, depth_frame):
        """(intrinsics for this frame size, camera height above floor in mm)."""
        h, w = depth_frame.shape
        k = (self.calibration.intrinsics if self.calibration else None) \
            or getattr(self.sensor, "intrinsics", None) or Intrinsics.from_fov(w, h)
        cam_h = (self.calibration.camera_height_mm if self.calibration
                 else float(self.config.sensor.get("floor_distance_mm", 2800)))
        return k.scaled_to(w, h), cam_h

    def _fuse_with_depth(self, depth_frame, height_map, detections):
        """YOLOX + depth heads -> one detection per person for ByteTrack (see src/fusion.py)."""
        reason = None
        if not self.fuser.enabled:
            reason = "fusion off"
        elif not self.has_depth or depth_frame is None or height_map is None:
            reason = "no depth in this source"
        elif not self.depth_analyzer.ready(depth_frame.shape):
            reason = ("depth analysis off" if not self.depth_analyzer.enabled
                      else "run Calibrate Floor (needs the empty-gate depth)")
        if reason:
            self.tracking_mode = f"YOLOX only ({reason})"
            for d in detections:
                d.source = "yolox"
            return detections
        k, cam_h = self._depth_geometry(depth_frame)
        heads, _ = self.depth_analyzer.detect_heads(depth_frame, height_map, k, self._roi_polygons, cam_h)
        self.tracking_mode = "YOLOX + depth"
        return self.fuser.fuse(
            detections, heads, k, cam_h, self.tracker.track_thresh, self.tracker.low_thresh,
            is_foreground=lambda box: self.depth_analyzer.is_foreground(depth_frame, box),
            head_in_box=lambda box: self.depth_analyzer.head_in_box(depth_frame, height_map, box),
            default_head_height_mm=self.default_head_height_mm)

    # =========================================================================
    # RGB + depth recording (live camera)
    # =========================================================================

    def start_recording(self):
        """Ask the worker to start recording the live camera (RGB + depth). Thread-safe."""
        self._record_request = True

    def stop_recording(self):
        self._record_request = False

    @property
    def recording_status(self):
        r = self.recorder
        return {"active": True, "folder": r.folder, "frames": r.frames, "seconds": round(r.seconds)} if r \
            else {"active": False, "last": self._last_recording}

    def _step_recording(self, color_frame, depth_frame):
        want = self._record_request and self.source_kind == "camera"
        if want and self.recorder is None:
            root = self.config.get("recording", {}).get("dir", "recordings")
            if not os.path.isabs(root):
                root = os.path.join(str(self.config.project_root), root)
            k = getattr(self.sensor, "intrinsics", None) or (self.calibration.intrinsics if self.calibration else None)
            self.recorder = DepthRecorder(root, fps=self._fps or 15.0, intrinsics=k,
                                          calibration_path=self.calibration_path if self.calibration else None,
                                          background_path=self.background_path)
            self.jsonl_logger.log({"event": "RECORDING_STARTED", "folder": self.recorder.folder})
        elif not want and self.recorder is not None:
            self._close_recording()
        if self.recorder is not None:
            self.recorder.write(color_frame, depth_frame)

    def _close_recording(self):
        if self.recorder is not None:
            self._last_recording = self.recorder.close()
            self.jsonl_logger.log({"event": "RECORDING_SAVED", "folder": self._last_recording})
            self.recorder = None
        self._record_request = False

    def _report_line_setup(self):
        """Tell the operator once when people walk along the counting line instead of across it."""
        warning = self.counter.line_warning
        if warning == self._line_warning_sent:
            return
        self._line_warning_sent = warning
        if warning:
            logger.warning(warning)
            self.jsonl_logger.log({"event": "LINE_SETUP_WARNING", "details": warning})
            if self.alert_queue is not None:
                self.alert_queue.put({"type": "LINE_SETUP", "gate": next(iter(self._zones_config_raw), ""),
                                      "tracks": [], "details": {"message": warning}})

    def _run_depth_analysis(self, depth_frame, height_map, tracks):
        if not self.has_depth or depth_frame is None or height_map is None:
            self.depth_result = None
            self.anomaly_detector.spatial_enabled = True
            return []
        h, w = depth_frame.shape
        k, cam_h = self._depth_geometry(depth_frame)
        self.depth_result = self.depth_analyzer.update(
            depth_frame, height_map, k.scaled_to(w, h), tracks, self._roi_polygons, cam_h,
            gate_id=next(iter(self._zones_config_raw), "gate_01"))
        # Real mm distances from depth replace the pixel-distance tailgating proxy
        self.anomaly_detector.spatial_enabled = not self.depth_result.active
        return self.depth_result.events

    def request_floor_calibration(self, frames=30):
        """Start capturing depth frames of the empty gate; result appears in calibration_job."""
        self.calibration_job = {"state": "capturing", "needed": int(frames), "frames": [], "result": None,
                                "error": None}

    def _step_calibration_job(self, depth_frame):
        job = self.calibration_job
        if not job or job["state"] != "capturing":
            return
        if self.source_kind != "camera":
            job.update(state="error", error="Floor calibration needs the live depth camera (not video).")
            return
        if depth_frame is None:
            return
        job["frames"].append(depth_frame.copy())
        if len(job["frames"]) < job["needed"]:
            return
        job["state"] = "fitting"
        h, w = depth_frame.shape
        k = getattr(self.sensor, "intrinsics", None) \
            or (self.calibration.intrinsics if self.calibration else None) \
            or Intrinsics.from_fov(w, h)
        try:
            job["result"] = fit_floor(job["frames"], k.scaled_to(w, h))
            job["background"] = median_depth(job["frames"])  # empty gate, for object detection
            job["state"] = "done"
        except CalibrationError as e:
            job.update(state="error", error=str(e))
        job["frames"] = []

    def apply_calibration(self, calib, background=None):
        """Use and save a calibration (and the empty-gate background depth captured with it)."""
        save_calibration(calib, self.calibration_path)
        self.calibration = calib
        if background is not None:
            save_background(background, self.background_path)
            self.depth_analyzer.set_background(background)
        self.calibration_job = None
        info = calib.to_dict()
        logger.info(f"Floor calibration saved: height {calib.camera_height_mm:.0f} mm, tilt {calib.tilt_deg:.1f} deg")
        self.jsonl_logger.log({"event": "CALIBRATION_UPDATED", **info})

    def clear_calibration(self):
        """Stop using the calibration and remove the file (kept as .bak)."""
        for path in (self.calibration_path, self.background_path):
            if os.path.exists(path):
                os.replace(path, path + ".bak")
        self.calibration = None
        self.depth_analyzer.set_background(None)
        self.jsonl_logger.log({"event": "CALIBRATION_CLEARED"})
        logger.info("Floor calibration cleared.")

    def measure_at(self, u, v, radius=3):
        """Height above floor and depth (mm) around pixel (u, v) of the last camera frame."""
        hm, depth = self._last_height_map, self._last_depth
        if hm is None or depth is None:
            return None
        h, w = hm.shape
        u, v = int(round(u)), int(round(v))
        if not (0 <= u < w and 0 <= v < h):
            return None
        y1, y2, x1, x2 = max(0, v - radius), v + radius + 1, max(0, u - radius), u + radius + 1
        dz = depth[y1:y2, x1:x2]
        valid = dz > 0
        if not valid.any():
            return {"height_mm": None, "depth_mm": None}
        return {"height_mm": float(np.median(hm[y1:y2, x1:x2][valid])),
                "depth_mm": float(np.median(dz[valid]))}

    def _init_tracker(self):
        """Initialize ByteTrack tracker."""
        trk_cfg = self.config.tracking
        low = trk_cfg.get("low_thresh", 0.1)
        self.tracker = ByteTracker(
            # The GUI confidence slider (detector.conf_threshold) decides when a head starts a track
            track_thresh=self.detector.conf_threshold,
            track_buffer=trk_cfg.get("track_buffer", trk_cfg.get("max_age", 30)),
            match_thresh=trk_cfg.get("match_thresh", trk_cfg.get("iou_threshold", 0.8)),
            low_thresh=low,
            coast_frames=trk_cfg.get("coast_frames", 5),
            confirm_frames=trk_cfg.get("confirm_frames", 3),
            max_center_dist=trk_cfg.get("max_center_dist", 0.5),
            max_center_growth=trk_cfg.get("max_center_growth", 0.5),
            lost_match_frames=trk_cfg.get("lost_match_frames", 5),
            max_height_diff_mm=trk_cfg.get("max_height_diff_mm", 250),
            ghost_px=trk_cfg.get("ghost_px", 60),
        )
        # Low-confidence boxes go to the tracker (ByteTrack stage 2) instead of being dropped.
        # YOLOX reports down to fusion.yolox_min_conf: a weak box on a depth head still confirms it.
        fusion_cfg = self.config.get("fusion", {})
        self.detector.min_output_conf = min(low, float(fusion_cfg.get("yolox_min_conf", low)))
        self.fuser = DetectionFuser(fusion_cfg)
        self.tracking_mode = "YOLOX only"
        logger.info("ByteTrack tracker initialized (ID locking on).")

    def _init_counter(self):
        """Initialize counter with gate zones."""
        self.roi_filter = self.config.counting.get("roi_filter", True)
        self.show_zones = True       # GUI hides baked-in zones while the operator edits them
        self._pending_zones = None   # zones handed over by the GUI, applied on the worker thread
        self._zones_lock = threading.Lock()
        self.frame_size = None       # (w, h) of the last color frame
        self._set_zones(self.config.load_zones())
        logger.info("Counter initialized with gate definitions.")

    def _set_zones(self, zones_config):
        """(Re)build counter geometry and ROI polygons, keeping the running counts."""
        old = getattr(self, "counter", None)
        c = self.config.counting
        self.counter = Counter(zones_config, dead_band_px=c.get("line_dead_band_px", 20),
                               settle_frames=c.get("settle_frames", 2),
                               cooldown_frames=c.get("count_cooldown_frames", 10),
                               handover_frames=c.get("handover_frames", 15),
                               handover_px=c.get("handover_px", 150),
                               count_point=c.get("count_point", "head"))
        self._line_warning_sent = None
        if old is not None:
            self.counter.total_in = old.total_in
            self.counter.total_out = old.total_out
        self._zones_config_raw = zones_config

        # ROI filter: drop detections whose centre is outside every drawn ROI polygon
        self._roi_polygons = [
            np.array(g["roi_zone"]["polygon"], dtype=float)
            for g in zones_config.values()
            if len(g.get("roi_zone", {}).get("polygon", [])) >= 3
        ]
        if self.roi_filter and self._roi_polygons:
            logger.info(f"ROI filter active ({len(self._roi_polygons)} polygon(s)).")

    def _init_anomaly(self):
        """Initialize anomaly detector."""
        self.anomaly_detector = AnomalyDetector(
            self.config.get("anomaly", {}),
            self._zones_config_raw,
        )
        # With people-count tailgating, depth does not raise its own distance-based one
        self.depth_analyzer.distance_tailgating = self.anomaly_detector.tailgate_mode != "occupancy"
        logger.info("Anomaly detector initialized.")

    def update_zones(self, zones_config):
        """
        Hand new zones (e.g. just drawn in the GUI) to the pipeline.

        Thread-safe: applied at the start of the next frame on the worker
        thread. Counts are kept; the change is written to the audit log.
        """
        with self._zones_lock:
            self._pending_zones = zones_config

    def _apply_pending_zones(self):
        with self._zones_lock:
            zones, self._pending_zones = self._pending_zones, None
        if zones is None:
            return
        self._set_zones(zones)
        self.anomaly_detector = AnomalyDetector(self.config.get("anomaly", {}), zones)
        logger.info("Zones updated from commissioning GUI.")
        self.jsonl_logger.log({"event": "ZONES_UPDATED", "frame": self._frame_id, "zones": zones})

    def _init_loggers(self):
        """Initialize CSV and JSONL loggers (video replay logs go to their own folder)."""
        log_dir = self.config.logging.get("dir", "log")
        if self.source_kind == "video":
            first = os.path.splitext(os.path.basename(self.sensor.playlist[0]))[0] if self.sensor.playlist else "video"
            name = first if len(self.sensor.playlist) == 1 else f"{first}_plus{len(self.sensor.playlist) - 1}"
            log_dir = os.path.join(log_dir, "replay", f"{datetime.now():%Y%m%d_%H%M%S}_{name}")
        self.log_dir = log_dir
        self.csv_logger = CSVLogger(f"{log_dir}/counts.csv")
        self.jsonl_logger = JSONLLogger(f"{log_dir}/events")
        logger.info(f"Event loggers initialized: {log_dir}")

    # =========================================================================
    # Source switching (GUI "Add Video" / "Live Camera") and replay summary
    # =========================================================================

    def switch_source(self, source):
        """
        Switch input while running: a video file, list of files or folder; None = live camera.

        Thread-safe: applied at the start of the next frame on the worker thread.
        Counters are reset (audit-logged) so the counts belong to the new source.
        """
        with self._source_lock:
            self._pending_source = source

    def _apply_pending_source(self):
        with self._source_lock:
            source, self._pending_source = self._pending_source, _NO_SWITCH
        if source is _NO_SWITCH:
            return

        self._finish_replay()  # summary for a video that was stopped part-way
        self._close_recording()
        try:
            self._disconnect_sensor()
        except Exception as e:
            logger.warning(f"Error disconnecting previous source: {e}")

        self.reset_counters("source_changed", reset_tracks=True)
        self._set_sensor(source)
        self._apply_depth_filter_for_source()
        self._init_loggers()
        self.sensor_error = None
        try:
            self._connect_sensor()
        except Exception as e:
            self.sensor_error = str(e)
            logger.error(f"Cannot open source: {e}")
        self.jsonl_logger.log({
            "event": "SOURCE_CHANGED",
            "kind": self.source_kind,
            "source": getattr(self.sensor, "playlist", None),
            "error": self.sensor_error,
        })

    def _on_clip_start(self):
        """New replay clip: close the previous clip's tally and start fresh tracks."""
        self.sensor.clip_changed = False
        self._close_clip()
        self._replay["clips"].append({
            "clip": self.sensor.video_path,
            "_start": (self.counter.total_in, self.counter.total_out),
            "frames": 0,
        })
        self.tracker.reset()  # people in one clip are not the same tracks as in the next
        self.fuser.reset()
        self._apply_depth_filter_for_source()
        self._use_recording_calibration()

    def _use_recording_calibration(self):
        """Replaying an RGB + depth recording: use its floor calibration / empty-gate depth when
        none is loaded here (in memory only, the files in etc/ are not touched)."""
        folder = getattr(self.sensor, "recording_dir", None)
        if not folder:
            return
        if self.calibration is None:
            calib = load_calibration(os.path.join(folder, "calibration.json"))
            if calib is not None:
                self.calibration = calib
                logger.info("Using the recording's floor calibration.")
        if self.depth_analyzer.background is None:
            bg = load_background(os.path.join(folder, "background.npz"))
            if bg is not None:
                self.depth_analyzer.set_background(bg)
                logger.info("Using the recording's empty-gate depth.")

    def _close_clip(self):
        clips = self._replay["clips"] if self._replay else []
        if clips and "_start" in clips[-1]:
            clip = clips[-1]
            start_in, start_out = clip.pop("_start")
            clip["in"] = self.counter.total_in - start_in
            clip["out"] = self.counter.total_out - start_out
            clip["net"] = clip["in"] - clip["out"]

    def _finish_replay(self):
        """Write summary.json for the replay (once), when videos end or the source changes."""
        if not self._replay or self._replay["summary_written"] or not self._replay["clips"]:
            return
        self._close_clip()
        self._replay["summary_written"] = True
        summary = {
            "finished": bool(getattr(self.sensor, "finished", False)),
            "started_at": self._replay["started"].isoformat(timespec="seconds"),
            "ended_at": datetime.now().isoformat(timespec="seconds"),
            "clips": self._replay["clips"],
            "total": self.counter.get_state(),
            "anomalies": dict(self._replay["anomalies"]),
            "log_dir": self.log_dir,
        }
        self.replay_summary = summary
        path = os.path.join(self.log_dir, "summary.json")
        os.makedirs(self.log_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        restore_sudo_owner(path)
        self.jsonl_logger.log({"event": "REPLAY_SUMMARY", **summary})

        t = summary["total"]
        lines = [f"Replay summary ({'finished' if summary['finished'] else 'stopped'}):"]
        for c in summary["clips"]:
            lines.append(f"  {os.path.basename(c['clip'])}: IN={c.get('in', 0)} OUT={c.get('out', 0)} "
                         f"NET={c.get('net', 0)} frames={c['frames']}")
        lines.append(f"  TOTAL: IN={t['total_in']} OUT={t['total_out']} NET={t['net']}")
        if summary["anomalies"]:
            lines.append("  Anomalies: " + ", ".join(f"{k}={v}" for k, v in summary["anomalies"].items()))
        lines.append(f"  Saved: {path}")
        logger.info("\n".join(lines))

    @property
    def replay_finished(self):
        return self.source_kind == "video" and bool(getattr(self.sensor, "finished", False))

    def source_status(self):
        """Source info for the GUI status bar."""
        status = {"kind": self.source_kind, "error": self.sensor_error,
                  "calibrated": self.calibration is not None}
        r = self.depth_result
        status["depth"] = ({"active": True, "people": r.people, "objects": len(r.objects)} if r and r.active
                           else {"active": False, "reason": r.reason if r else
                                 ("video has no depth" if not self.has_depth else "waiting for depth")})
        s = self.fuser.stats
        status["tracking"] = {"mode": self.tracking_mode, "both": s.both, "depth": s.depth,
                              "yolox": s.yolox, "dropped": s.dropped}
        status["recording"] = self.recording_status
        status["line_warning"] = self.counter.line_warning
        if self.source_kind == "video":
            status.update(self.sensor.progress)
        return status

    # =========================================================================
    # Commissioning & Control API (with Audit Logging)
    # =========================================================================

    def pause(self):
        """Pause pipeline counting and log audit event."""
        if not self._paused:
            self._paused = True
            logger.info("Pipeline counting PAUSED.")
            self.jsonl_logger.log({
                "event": "PIPELINE_PAUSE",
                "frame": self._frame_id,
                "counts": self.counter.get_state(),
            })

    def resume(self):
        """Resume pipeline counting and log audit event."""
        if self._paused:
            self._paused = False
            logger.info("Pipeline counting RESUMED.")
            self.jsonl_logger.log({
                "event": "PIPELINE_RESUME",
                "frame": self._frame_id,
                "counts": self.counter.get_state(),
            })

    def is_paused(self) -> bool:
        """Return True if counting is paused."""
        return self._paused

    def reset_counters(self, reason: str = "manual_commissioning", reset_tracks: bool = False):
        """
        Reset counter state with mandatory audit log. Safe from any thread: from the GUI it is
        applied by the worker at the start of its next frame, never in the middle of one.

        Args:
            reason: Explanation for reset
            reset_tracks: also forget the people being tracked (new source); a manual reset
                          keeps tracking them so their IDs and positions stay valid
        """
        if threading.current_thread() is not self._worker_thread:
            with self._reset_lock:
                self._pending_reset = (reason, reset_tracks or bool(self._pending_reset and self._pending_reset[1]))
            return
        self._do_reset(reason, reset_tracks)

    def _apply_pending_reset(self):
        with self._reset_lock:
            pending, self._pending_reset = self._pending_reset, None
        if pending:
            self._do_reset(*pending)

    def _do_reset(self, reason, reset_tracks):
        prev_counts = self.counter.get_state()
        logger.warning(f"Resetting counters (Reason: {reason}). Previous state: {prev_counts}")

        self.jsonl_logger.log({
            "event": "COUNTER_RESET",
            "reason": reason,
            "frame": self._frame_id,
            "prev_counts": prev_counts,
        })

        self.counter.reset()
        self.anomaly_detector.reset()
        if hasattr(self, "depth_analyzer"):
            self.depth_analyzer.reset()
        if reset_tracks:
            self.tracker.reset()
            if hasattr(self, "fuser"):
                self.fuser.reset()
        self._line_warning_sent = None
        self._recent_anomalies.clear()

    @property
    def conf_threshold(self) -> float:
        return self.detector.conf_threshold

    def set_conf_threshold(self, value: float):
        """Change the detection confidence threshold live (audit-logged)."""
        value = round(min(max(float(value), 0.01), 0.99), 2)
        old = self.detector.conf_threshold
        if value == old:
            return
        self.detector.conf_threshold = value  # read once per detect(); float swap is atomic
        self.tracker.track_thresh = value     # heads at/above this start and confirm tracks
        self.config.detector["conf_threshold"] = value
        logger.info(f"Confidence threshold changed: {old} -> {value}")
        self.jsonl_logger.log({"event": "CONF_THRESHOLD_CHANGED", "frame": self._frame_id,
                               "old": old, "new": value})

    def save_conf_threshold(self):
        """Persist the current confidence threshold to the loaded config file (formatting kept)."""
        import re

        path = str(self.config.config_path)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        value = self.detector.conf_threshold
        text, n = re.subn(r'("conf_threshold"\s*:\s*)[0-9.]+', rf"\g<1>{value}", text, count=1)
        if n == 0:
            raise ValueError(f"No conf_threshold key in {path}")
        json.loads(text)  # never write an invalid config
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        restore_sudo_owner(path)
        logger.info(f"Saved conf_threshold={self.detector.conf_threshold} to {path}")
        return path

    def set_view_mode(self, mode: str):
        """Set preview mode ('rgb', 'depth', 'side_by_side')."""
        if mode in ("rgb", "depth", "side_by_side"):
            self.view_mode = mode

    def set_crosshair(self, enabled: bool):
        """Enable or disable center crosshair alignment guide."""
        self.show_crosshair = enabled

    # =========================================================================
    # Pipeline Execution
    # =========================================================================

    def run(self, show_window: bool = True):
        """
        Main processing loop. Blocks until stopped.

        Args:
            show_window: If True, show OpenCV window (headless debug)
        """
        self._running = True
        self._worker_thread = threading.current_thread()
        # signal handlers can only be installed from the main thread; in GUI mode
        # the pipeline runs in a worker thread and the GUI handles shutdown.
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, self._signal_handler)

        try:
            self._connect_sensor()
        except Exception as e:
            if not self.wait_for_source:
                raise
            self.sensor_error = str(e)
            logger.error(f"Sensor unavailable, waiting for another source (Add Video): {e}")
        logger.info("Pipeline loop started.")

        try:
            while self._running:
                try:
                    self._process_frame(show_window)
                except Exception:
                    # One bad frame (camera hiccup, odd data) must not stop counting
                    self._frame_errors += 1
                    logger.exception(f"Error processing frame {self._frame_id}; continuing")
                    if self._frame_errors > 50 and self._frame_errors > self._frame_id // 2:
                        raise
                    time.sleep(0.01)
                if self.exit_on_finish and self.replay_finished:
                    logger.info("Replay finished.")
                    break
        except KeyboardInterrupt:
            logger.info("Interrupted by user.")
        finally:
            self._running = False
            self.close(windows_opened=show_window)

    def _process_frame(self, show_window: bool = True):
        """Process a single frame through the full pipeline."""
        t_start = time.perf_counter()
        self._frame_id += 1
        self._apply_pending_zones()
        self._apply_pending_reset()
        self._apply_pending_source()

        # 1. Grab frames from sensor
        if self.sensor_error:
            if self.calibration_job and self.calibration_job["state"] == "capturing":
                self.calibration_job.update(state="error", error=f"Camera not available: {self.sensor_error}")
            self._push_stats(0)
            time.sleep(0.1)
            return
        depth_frame, color_frame = (self._feed.next() if self._feed is not None
                                    else self.sensor.get_frames())
        if color_frame is None:
            if self.replay_finished:
                self._finish_replay()
                self._push_stats(0)
                time.sleep(0.05)
            else:
                time.sleep(0.005)
            return
        self.frame_size = (color_frame.shape[1], color_frame.shape[0])
        if self.source_kind == "video":
            if self.sensor.clip_changed:
                self._on_clip_start()
            self._replay["clips"][-1]["frames"] += 1
        self._step_calibration_job(depth_frame)
        self._step_recording(color_frame, depth_frame)

        tracks = []
        count_events = []
        anomaly_events = []

        # 2. If NOT paused, execute detection, tracking, counting & anomaly detection
        if not self._paused:
            height_map = self._height_map(depth_frame)
            if self.has_depth:
                self._last_height_map, self._last_depth = height_map, depth_frame

            # YOLOX head detection, then map each head to the floor point below it
            detections = self.detector.detect(color_frame, depth_frame, height_map)
            detections = self._fuse_with_depth(depth_frame, height_map, detections)
            self._apply_ground_correction(detections, height_map)
            if self.tracking_mode == "YOLOX + depth":
                # Only heights depth measured on a head feed the tracker's height gate; a YOLOX-only
                # box (head cut off at the edge of the depth view) gives unsteady heights that
                # would split the ID
                for d in detections:
                    if d.source == "yolox":
                        d.height_mm = None
            if self.roi_filter and self._roi_polygons:
                detections = [
                    d for d in detections
                    if any(Counter._point_in_polygon(d.cx + d.ground_offset[0], d.cy + d.ground_offset[1], poly)
                           for poly in self._roi_polygons)
                ]

            # ByteTrack association
            tracks = self.tracker.update(detections)

            # Line crossing and occupancy
            count_events = self.counter.update(tracks)
            self._report_line_setup()

            # Depth analysis: objects and people seen by depth, cross-checked with the tracks
            depth_events = self._run_depth_analysis(depth_frame, height_map, tracks)

            # Security anomaly detection
            depth_people = len(self.depth_result.heads) if self.depth_result and self.depth_result.active else 0
            allowed_direction = ("BOTH" if self.config.counting.get("mode", "bidirectional") == "bidirectional"
                                 else "IN")
            anomaly_events = self.anomaly_detector.check(tracks, count_events,
                                                         allowed_direction=allowed_direction,
                                                         depth_people=depth_people) + depth_events
            if anomaly_events:
                self._recent_anomalies.extend(anomaly_events)
                self._recent_anomalies = self._recent_anomalies[-10:]

            # Log events to disk
            for event in count_events:
                self.csv_logger.log(event)
                self.jsonl_logger.log_count_event(event)

            for event in anomaly_events:
                if self._replay is not None:
                    self._replay["anomalies"][event.anomaly_type] += 1
                self.jsonl_logger.log_anomaly_event(event)
                # Queue alert for GUI notification
                if self.alert_queue is not None:
                    self.alert_queue.put(event.to_dict())

        # 3. Update FPS and latency
        self._frame_count += 1
        elapsed = time.time() - self._fps_timer
        if elapsed >= 1.0:
            self._fps = self._frame_count / elapsed
            self._frame_count = 0
            self._fps_timer = time.time()

        t_elapsed = time.perf_counter() - t_start
        # smoothed: a single slow frame should not make the display jump
        ms = t_elapsed * 1000.0
        self._last_latency_ms = ms if not self._last_latency_ms else 0.8 * self._last_latency_ms + 0.2 * ms

        # 4. Push stats to GUI (bounded queue, discard stale)
        self._push_stats(len(tracks))

        # 5. Render commissioning frame for GUI (bounded queue, maxsize=1)
        if self._feed is not None:
            self._live_tracks = copy.deepcopy(tracks)  # LiveFeed draws them; the tracker edits its own
        elif self.frame_queue is not None:
            self._push_frame(self._render_commissioning_view(color_frame, depth_frame, tracks))

        # 6. Optional OpenCV debug window (used in headless/testing mode)
        if show_window:
            annotated = draw_overlay(
                color_frame, tracks, self.counter.get_state(),
                self._zones_config_raw if self.show_zones else {}, self._recent_anomalies, self._fps,
            )
            cv2.imshow("People Counter E-Gate (Headless Debug)", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                self._running = False
            elif key == ord("r"):
                self.reset_counters("headless_key_r")
            elif key == ord("p"):
                if self._paused:
                    self.resume()
                else:
                    self.pause()

    def _push_stats(self, tracks_count):
        """Latest stats for the GUI (bounded queue, discard stale)."""
        if self.stats_queue is None:
            return
        stat_packet = {
            "counts": self.counter.get_state(),
            "fps": self._fps,
            "latency_ms": round(self._last_latency_ms, 1),
            "is_paused": self._paused,
            "tracks_count": tracks_count,
            "frame_id": self._frame_id,
            "source": self.source_status(),
        }
        try:
            self.stats_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self.stats_queue.put_nowait(stat_packet)
        except queue.Full:
            pass

    def _render_commissioning_view(
        self,
        color_frame: np.ndarray,
        depth_frame: Optional[np.ndarray],
        tracks: list,
    ) -> np.ndarray:
        """
        Pre-render and resize the frame inside the worker thread.
        Returns RGB array ready for PhotoImage buffer without UI thread conversion.
        """
        # Annotated RGB color frame. Alerts are shown on the GUI dashboard, not in the stream.
        annotated_color = draw_overlay(
            color_frame, tracks, self.counter.get_state(),
            self._zones_config_raw if self.show_zones else {}, None, self._fps,
        )

        if self._paused:
            # Watermark PAUSED banner
            h, w = annotated_color.shape[:2]
            cv2.rectangle(annotated_color, (w // 2 - 120, 20), (w // 2 + 120, 70), (0, 0, 200), -1)
            cv2.putText(annotated_color, "COUNTING PAUSED", (w // 2 - 105, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Depth visualization
        depth_colored = None
        if depth_frame is not None and self.view_mode != "rgb":
            # Colour range from the floor (far) to above head height (near), so people stand out
            cam_h = (self.calibration.camera_height_mm if self.calibration
                     else float(self.config.sensor.get("floor_distance_mm", 2800)))
            depth_colored = colorize_depth(depth_frame, min_depth=max(300.0, cam_h - 2300.0),
                                           max_depth=cam_h + 150.0)
            self._draw_depth_analysis(depth_colored)

        # View selection
        if self.view_mode == "depth" and depth_colored is not None:
            canvas = depth_colored
        elif self.view_mode == "side_by_side" and depth_colored is not None:
            # Match heights and horizontally stack
            h_c, w_c = annotated_color.shape[:2]
            h_d, w_d = depth_colored.shape[:2]
            if h_d != h_c:
                depth_colored = cv2.resize(depth_colored, (int(w_d * (h_c / h_d)), h_c))
            canvas = np.hstack([annotated_color, depth_colored])
        else:
            canvas = annotated_color

        # Draw physical alignment crosshair if enabled
        if self.show_crosshair:
            h, w = canvas.shape[:2]
            cx, cy = w // 2, h // 2
            # Crosshair center lines
            cv2.line(canvas, (cx, 0), (cx, h), (0, 255, 255), 1, cv2.LINE_AA)
            cv2.line(canvas, (0, cy), (w, cy), (0, 255, 255), 1, cv2.LINE_AA)
            # Center target box
            cv2.rectangle(canvas, (cx - 40, cy - 40), (cx + 40, cy + 40), (0, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, "CAMERA CENTER", (cx + 45, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

        # Resize to target preview size in background thread
        canvas_resized = cv2.resize(canvas, self.preview_size, interpolation=cv2.INTER_LINEAR)

        # Convert BGR to RGB so the GUI thread does no color conversion
        return cv2.cvtColor(canvas_resized, cv2.COLOR_BGR2RGB)

    def _draw_depth_analysis(self, img):
        """Depth view diagnostics: foreign objects (magenta outline) and heads seen by depth
        (green = also detected by the camera, red = depth only, grey = height peak that is not a
        head: arm, hand, backpack). The RGB view stays clean."""
        r = self.depth_result
        if not r or not r.active:
            return
        for o in r.objects:
            if o.contour is not None:
                cv2.polylines(img, [o.contour], True, (255, 0, 255), 2)
            cv2.putText(img, f"{o.height_mm / 1000:.2f} m", (int(o.u) - 20, int(o.v)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1, cv2.LINE_AA)
        for h in r.heads:
            color = (0, 220, 0) if h.matched else (0, 0, 255)
            cv2.circle(img, (int(h.u), int(h.v)), 14, color, 2)
            cv2.putText(img, f"{h.height_mm / 1000:.2f}", (int(h.u) + 16, int(h.v) + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        for h in r.rejected:
            u, v = int(h.u), int(h.v)
            cv2.drawMarker(img, (u, v), (160, 160, 160), cv2.MARKER_TILTED_CROSS, 14, 2)
            cv2.putText(img, h.reason, (u + 10, v + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (160, 160, 160), 1, cv2.LINE_AA)

    def stop(self):
        """
        Ask the processing loop to stop. Safe to call from any thread.

        Only signals: the thread running run() finishes its current frame and then
        releases the sensor itself (close()), so the camera is never disconnected
        underneath a frame that is still being read.
        """
        if self._running:
            logger.info("Stopping pipeline...")
        self._running = False

    def close(self, windows_opened=False):
        """Release everything once: replay summary, sensor, OpenCV windows. Idempotent."""
        if self._shut_down:
            return
        self._shut_down = True
        self._running = False
        try:
            self._finish_replay()
        except Exception as e:
            logger.warning(f"Could not write replay summary: {e}")
        try:
            self._close_recording()
        except Exception as e:
            logger.warning(f"Could not finish the recording: {e}")
        try:
            self._disconnect_sensor()
        except Exception as e:
            logger.warning(f"Error disconnecting sensor: {e}")
        if hasattr(self, "detector") and hasattr(self.detector, "close"):
            try:
                self.detector.close()
            except Exception as e:
                logger.warning(f"Error closing detector: {e}")
        if windows_opened:  # only the headless debug window; never touch HighGUI otherwise
            try:
                cv2.destroyAllWindows()
                cv2.waitKey(1)
            except Exception:
                pass
        logger.info("Pipeline stopped, sensor released.")

    def _signal_handler(self, sig, frame):
        """Handle Ctrl+C: stop after the current frame."""
        logger.info("Pipeline received shutdown signal.")
        self.stop()
