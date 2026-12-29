#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CustomTkinter Desktop Commissioning GUI for People Counter E-Gates.

Features:
    - High-performance, crash-isolated ~15 FPS live viewer (pre-rendered in worker)
    - RGB, Depth Map, and Side-by-Side stream toggles
    - Physical camera alignment crosshair overlay
    - ROI / counting-line drawing on the live view (4-point or drag), saved to zones.json
    - Add Video: replay video file(s) through the full pipeline; Live Camera switches back
    - Calibration tab: one-click floor calibration (height/tilt), parallax correction, height check
    - Large real-time counter metric cards (TOTAL IN, TOTAL OUT, OCCUPANCY)
    - Live Anomaly Alert Log stream (tailgating, wrong-direction, loitering)
    - Audit-logged Pause / Resume and Reset controls (with confirmation)
    - Clean WM_DELETE_WINDOW hardware release (no locked USB handles)
"""

import os
import time
import queue
import logging
import threading
from datetime import datetime
from typing import Optional

import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import customtkinter as ctk
from PIL import Image, ImageTk

from src.config_loader import ConfigLoader
from src.pipeline import Pipeline
from src.system_monitor import SystemMonitor
from src.sensor import VIDEO_EXTENSIONS
from src.anomaly import describe_anomaly
from src.utils import restore_sudo_owner
from src.zone_editor import GRAB_RADIUS, ZoneEditor
from src.facecam.worker import FaceCamWorker

logger = logging.getLogger(__name__)


class PeopleCounterApp(ctk.CTk):
    """
    Desktop commissioning interface for People Counter E-Gates.
    """

    def __init__(self, config: ConfigLoader):
        super().__init__()

        self.config = config
        gui_cfg = config.get("gui", {})

        # Appearance configuration
        theme = gui_cfg.get("theme", "dark")
        color_theme = gui_cfg.get("color_theme", "blue")
        ctk.set_appearance_mode(theme)
        ctk.set_default_color_theme(color_theme)

        # Window properties
        self.title("People Counter E-Gates — Commissioning & Diagnostics")
        win_size = gui_cfg.get("window_size", [1280, 840])
        self.geometry(f"{win_size[0]}x{win_size[1]}")
        self.minsize(1100, 720)

        # How often the window picks up a new frame and stats
        self.refresh_rate_ms = gui_cfg.get("refresh_rate_ms", 66)

        # Communication queues between background pipeline thread & GUI
        self.frame_queue = queue.Queue(maxsize=1)  # Bounded: drops stale frames
        self.stats_queue = queue.Queue(maxsize=1)  # Bounded: latest state only
        self.alert_queue = queue.Queue()           # Unbounded: capture every audit event

        # Initialize background pipeline
        self.pipeline = Pipeline(
            config=self.config,
            frame_queue=self.frame_queue,
            stats_queue=self.stats_queue,
            alert_queue=self.alert_queue,
        )

        # If the camera cannot be opened, keep the GUI up so a video can be added
        self.pipeline.wait_for_source = True
        self._last_video_dir = None
        self._reported_summary = None  # log dir of the replay whose summary was shown
        self._reported_recording = None  # folder of the last recording announced in the log
        self._fps_badge_at = 0.0

        # Rendering cache for Canvas PhotoImage reuse
        self._photo_image: Optional[ImageTk.PhotoImage] = None
        self._canvas_image_id: Optional[int] = None
        self._last_frame_rgb = None
        self._is_closing = False

        # Zone editing session (None when not editing)
        self.zone_editor: Optional[ZoneEditor] = None
        self._disp_size = (800, 600)  # (w, h) of the video as shown on the canvas

        # Face Looking / ICAO background worker (Hikvision RTSP)
        face_rtsp = os.environ.get(
            "FACECAM_RTSP",
            "rtsp://admin:Password12345@192.168.1.64:554/Streaming/Channels/102",
        )
        self.face_worker = FaceCamWorker(rtsp_url=face_rtsp)
        self._face_photo_image: Optional[ImageTk.PhotoImage] = None
        self._face_canvas_image_id: Optional[int] = None
        self._icao_photo_image: Optional[ImageTk.PhotoImage] = None

        # Build UI layout
        self._build_layout()

        # Intercept window close for safe hardware release
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

        # Start pipeline worker thread
        self.worker_thread = threading.Thread(
            target=self._run_pipeline_worker,
            name="PipelineWorker",
            daemon=True,
        )
        self.worker_thread.start()

        # Start Hikvision Face Looking worker thread
        self.face_worker.start()

        # Start GUI polling loop
        self._poll_after_id = self.after(self.refresh_rate_ms, self._poll_queues)

    def _run_pipeline_worker(self):
        """Worker thread entry point."""
        try:
            self.pipeline.run(show_window=False)
        except Exception as e:
            logger.exception(f"Unhandled exception in pipeline worker: {e}")

    # =========================================================================
    # UI Layout Construction
    # =========================================================================

    def _build_layout(self):
        """Construct the two-tab layout: People Counter (Orbbec) and Face Looking (Hikvision)."""
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.main_tabs = ctk.CTkTabview(self, corner_radius=10)
        self.main_tabs.grid(row=0, column=0, padx=10, pady=(6, 10), sticky="nsew")

        self._tab_counter = self.main_tabs.add("People Counter (Orbbec)")
        self._tab_face = self.main_tabs.add("Face Looking (Hikvision)")
        self.main_tabs.set("People Counter (Orbbec)")

        self._tab_counter.grid_columnconfigure(0, weight=3)
        self._tab_counter.grid_columnconfigure(1, weight=2)
        self._tab_counter.grid_rowconfigure(0, weight=1)

        self._build_left_panel(self._tab_counter)
        self._build_right_panel(self._tab_counter)
        self._build_face_tab(self._tab_face)

    def _build_left_panel(self, parent):
        """Construct the left video feed viewer and commissioning tools."""
        left_frame = ctk.CTkFrame(parent, corner_radius=10)
        left_frame.grid(row=0, column=0, padx=(15, 8), pady=15, sticky="nsew")
        left_frame.grid_rowconfigure(1, weight=1)
        left_frame.grid_columnconfigure(0, weight=1)

        # Header Title
        title_box = ctk.CTkFrame(left_frame, fg_color="transparent")
        title_box.grid(row=0, column=0, padx=15, pady=(12, 6), sticky="ew")
        
        lbl_title = ctk.CTkLabel(
            title_box,
            text="LIVE COMMISSIONING VIEWPORT",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#94a3b8"
        )
        lbl_title.pack(side="left")

        # Fixed width + monospace digits: changing numbers must not move the buttons beside it
        self.lbl_fps_badge = ctk.CTkLabel(
            title_box,
            text=" 0.0 FPS |    0 ms",
            width=150,
            font=ctk.CTkFont(family="Menlo", size=12, weight="bold"),
            fg_color="#1e293b",
            corner_radius=6,
            padx=8,
            pady=2
        )
        self.lbl_fps_badge.pack(side="right")

        # Input source: replay video file(s) or the live camera
        self.btn_live_camera = ctk.CTkButton(
            title_box, text="Live Camera", width=100, height=28,
            command=self._on_live_camera_clicked, fg_color="#334155", hover_color="#475569",
        )
        self.btn_live_camera.pack(side="right", padx=(0, 10))
        self.btn_add_video = ctk.CTkButton(
            title_box, text="Add Video", width=100, height=28,
            command=self._on_add_video_clicked, fg_color="#7c3aed", hover_color="#6d28d9",
        )
        self.btn_add_video.pack(side="right", padx=(0, 6))

        # Live Feed Canvas: sized to fit its container (see _fit_canvas); the
        # worker pre-renders frames at exactly this size.
        self.canvas_width = 800
        self.canvas_height = 600
        self.pipeline.preview_size = (self.canvas_width, self.canvas_height)

        self.canvas_container = ctk.CTkFrame(left_frame, fg_color="#090d16", corner_radius=8)
        self.canvas_container.grid(row=1, column=0, padx=15, pady=6, sticky="nsew")
        self.canvas_container.bind("<Configure>", lambda e: self._fit_canvas())

        self.video_canvas = tk.Canvas(
            self.canvas_container,
            width=self.canvas_width,
            height=self.canvas_height,
            bg="#090d16",
            highlightthickness=0,
            cursor="crosshair",
        )
        self.video_canvas.place(relx=0.5, rely=0.5, anchor="center")

        # Zone drawing mouse bindings (only act during an editing session)
        self.video_canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.video_canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.video_canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        for seq in ("<Button-2>", "<Button-3>", "<Control-Button-1>"):  # right click (macOS / others)
            self.video_canvas.bind(seq, self._on_canvas_right_click)

        # Commissioning Toolbar
        toolbar = ctk.CTkFrame(left_frame, fg_color="#131c2e", corner_radius=8)
        toolbar.grid(row=2, column=0, padx=15, pady=6, sticky="ew")
        toolbar.grid_columnconfigure(1, weight=1)

        # View Mode Segmented Control
        self.view_mode_seg = ctk.CTkSegmentedButton(
            toolbar,
            values=["RGB View", "Depth View", "Side-by-Side"],
            command=self._on_view_mode_change,
        )
        self.view_mode_seg.set("RGB View")
        self.view_mode_seg.pack(side="left", padx=10, pady=8)

        # Crosshair alignment switch
        self.crosshair_switch = ctk.CTkSwitch(
            toolbar,
            text="Center Crosshair",
            command=self._on_crosshair_toggle,
        )
        self.crosshair_switch.pack(side="left", padx=15, pady=8)

        # Snapshot Button
        btn_snapshot = ctk.CTkButton(
            toolbar,
            text="Capture Snapshot",
            width=130,
            command=self._on_snapshot_clicked,
            fg_color="#334155",
            hover_color="#475569"
        )
        btn_snapshot.pack(side="right", padx=10, pady=8)

        # RGB + depth recording of the live camera (replay it later with Add Video)
        self.btn_record = ctk.CTkButton(
            toolbar, text="● Record", width=110,
            command=self._on_record_clicked, fg_color="#334155", hover_color="#475569",
        )
        self.btn_record.pack(side="right", padx=(10, 0), pady=8)

        self._build_zone_toolbar(left_frame)

    def _build_zone_toolbar(self, parent):
        """ROI / counting line drawing controls under the viewer toolbar."""
        bar = ctk.CTkFrame(parent, fg_color="#131c2e", corner_radius=8)
        bar.grid(row=3, column=0, padx=15, pady=(0, 15), sticky="ew")

        ctk.CTkLabel(bar, text="ROI", font=ctk.CTkFont(size=12, weight="bold"),
                     text_color="#94a3b8").pack(side="left", padx=(12, 6), pady=8)

        def btn(text, action, color="#334155", hover="#475569", width=96):
            b = ctk.CTkButton(bar, text=text, width=width, height=30, fg_color=color, hover_color=hover,
                              command=lambda: self._on_zone_action(action))
            b.pack(side="left", padx=3, pady=8)
            return b

        self.zone_buttons = {
            "roi_4pt": btn("4-Point ROI", "roi_4pt", "#1d4ed8", "#1e40af"),
            "roi_drag": btn("Drag ROI", "roi_drag", "#1d4ed8", "#1e40af"),
            "clear_roi": btn("Clear ROI", "clear_roi", "#7f1d1d", "#991b1b", width=84),
            "line": btn("Draw Line", "line", width=84),
            "direction": btn("Direction", "direction", width=80),
        }
        self.btn_zone_cancel = btn("Cancel", "cancel", width=70)
        self.btn_zone_save = btn("Save", "save", "#059669", "#047857", width=70)

        self.lbl_zone_status = ctk.CTkLabel(bar, text="", font=ctk.CTkFont(size=11), text_color="#94a3b8")
        self.lbl_zone_status.pack(side="left", padx=10)
        self._refresh_zone_ui()

    def _build_right_panel(self, parent):
        """Construct metrics, audit-logged controls, and alert stream."""
        self.tabs = ctk.CTkTabview(parent, corner_radius=10)
        self.tabs.grid(row=0, column=1, padx=(8, 15), pady=(5, 15), sticky="nsew")
        right_frame = self.tabs.add("Monitor")
        self._build_calibration_tab(self.tabs.add("Calibration"))
        self.tabs.set("Monitor")
        right_frame.grid_columnconfigure(0, weight=1)
        right_frame.grid_rowconfigure(5, weight=1)  # alert log takes the spare height

        # 1. System Status Pill Card
        status_card = ctk.CTkFrame(right_frame, fg_color="#131c2e", corner_radius=8)
        status_card.grid(row=0, column=0, padx=15, pady=(15, 8), sticky="ew")
        status_card.grid_columnconfigure(1, weight=1)

        self.status_pill = ctk.CTkLabel(
            status_card,
            text="● INITIALIZING",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#38bdf8",
            padx=12,
            pady=8
        )
        self.status_pill.grid(row=0, column=0, sticky="w")

        sensor_desc = f"{self.config.sensor.type} | Floor: {self.config.sensor.floor_distance_mm}mm"
        self.lbl_sensor = lbl_sensor = ctk.CTkLabel(
            status_card,
            text=sensor_desc,
            font=ctk.CTkFont(size=11),
            text_color="#64748b",
            padx=12,
            pady=8
        )
        lbl_sensor.grid(row=0, column=1, sticky="e")
        self._build_system_meters(status_card)

        # 2. Real-Time Counter Cards (3 columns)
        cards_frame = ctk.CTkFrame(right_frame, fg_color="transparent")
        cards_frame.grid(row=1, column=0, padx=15, pady=6, sticky="ew")
        cards_frame.grid_columnconfigure((0, 1, 2), weight=1)

        # Total IN Card
        in_card = ctk.CTkFrame(cards_frame, fg_color="#064e3b", corner_radius=8, border_width=1, border_color="#059669")
        in_card.grid(row=0, column=0, padx=(0, 5), pady=0, sticky="ew")
        ctk.CTkLabel(in_card, text="TOTAL IN", font=ctk.CTkFont(size=11, weight="bold"), text_color="#a7f3d0").pack(pady=(8, 0))
        self.lbl_count_in = ctk.CTkLabel(in_card, text="0", font=ctk.CTkFont(size=38, weight="bold"), text_color="#ffffff")
        self.lbl_count_in.pack(pady=(0, 8))

        # Total OUT Card
        out_card = ctk.CTkFrame(cards_frame, fg_color="#1e3a8a", corner_radius=8, border_width=1, border_color="#2563eb")
        out_card.grid(row=0, column=1, padx=5, pady=0, sticky="ew")
        ctk.CTkLabel(out_card, text="TOTAL OUT", font=ctk.CTkFont(size=11, weight="bold"), text_color="#bfdbfe").pack(pady=(8, 0))
        self.lbl_count_out = ctk.CTkLabel(out_card, text="0", font=ctk.CTkFont(size=38, weight="bold"), text_color="#ffffff")
        self.lbl_count_out.pack(pady=(0, 8))

        # Occupancy Card
        occ_card = ctk.CTkFrame(cards_frame, fg_color="#581c87", corner_radius=8, border_width=1, border_color="#9333ea")
        occ_card.grid(row=0, column=2, padx=(5, 0), pady=0, sticky="ew")
        ctk.CTkLabel(occ_card, text="OCCUPANCY", font=ctk.CTkFont(size=11, weight="bold"), text_color="#e9d5ff").pack(pady=(8, 0))
        self.lbl_count_occ = ctk.CTkLabel(occ_card, text="0", font=ctk.CTkFont(size=38, weight="bold"), text_color="#ffffff")
        self.lbl_count_occ.pack(pady=(0, 8))

        # Active alert banner (wrong direction / tailgating / loitering), auto-dismissing
        self.alert_display_s = float(self.config.get("gui", {}).get("alert_display_seconds", 5))
        self._active_alerts = {}  # type -> {"title", "detail", "count", "expires"}
        self.alert_banner = ctk.CTkFrame(right_frame, fg_color="#0f172a", corner_radius=8,
                                         border_width=1, border_color="#1e293b")
        self.alert_banner.grid(row=2, column=0, padx=15, pady=(8, 0), sticky="ew")
        self.alert_banner.grid_columnconfigure(0, weight=1)
        self._alert_rows = []
        self._render_alert_banner()

        # 3. Control Actions (Pause/Resume & Reset with Audit Confirmation)
        ctrl_card = ctk.CTkFrame(right_frame, fg_color="#131c2e", corner_radius=8)
        ctrl_card.grid(row=3, column=0, padx=15, pady=8, sticky="ew")
        ctrl_card.grid_columnconfigure((0, 1), weight=1)

        self.btn_pause = ctk.CTkButton(
            ctrl_card,
            text="❚❚ Pause Counting",
            command=self._on_pause_clicked,
            fg_color="#d97706",
            hover_color="#b45309",
            font=ctk.CTkFont(size=13, weight="bold"),
            height=36
        )
        self.btn_pause.grid(row=0, column=0, padx=(10, 5), pady=10, sticky="ew")

        self.btn_reset = ctk.CTkButton(
            ctrl_card,
            text="↺ Reset Counters",
            command=self._on_reset_clicked,
            fg_color="#dc2626",
            hover_color="#b91c1c",
            font=ctk.CTkFont(size=13, weight="bold"),
            height=36
        )
        self.btn_reset.grid(row=0, column=1, padx=(5, 10), pady=10, sticky="ew")

        # Detection confidence threshold (live), with "Save as Default" to config.json
        conf_row = ctk.CTkFrame(ctrl_card, fg_color="transparent")
        conf_row.grid(row=1, column=0, columnspan=2, padx=10, pady=(0, 10), sticky="ew")
        conf_row.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(conf_row, text="Detection Confidence", font=ctk.CTkFont(size=12, weight="bold"),
                     text_color="#94a3b8").grid(row=0, column=0, sticky="w")
        self.lbl_conf_value = ctk.CTkLabel(conf_row, text="", width=44,
                                           font=ctk.CTkFont(size=13, weight="bold"))
        self.lbl_conf_value.grid(row=0, column=2, sticky="e", padx=(8, 0))

        self.conf_slider = ctk.CTkSlider(conf_row, from_=0.05, to=0.95, number_of_steps=90,
                                         command=self._on_conf_slider)
        self.conf_slider.set(self.pipeline.conf_threshold)
        self.conf_slider.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        self.conf_slider.bind("<ButtonRelease-1>", lambda e: self._apply_conf_threshold())

        self.btn_conf_save = ctk.CTkButton(conf_row, text="Save as Default", width=110, height=26,
                                           command=self._on_conf_save, fg_color="#334155",
                                           hover_color="#475569", font=ctk.CTkFont(size=11))
        self.btn_conf_save.grid(row=1, column=2, sticky="e", padx=(8, 0), pady=(4, 0))
        self._conf_pending = None
        self._update_conf_label(self.pipeline.conf_threshold)

        # 4. Anomaly Alert Log Feed
        alerts_header = ctk.CTkFrame(right_frame, fg_color="transparent")
        alerts_header.grid(row=4, column=0, padx=15, pady=(8, 4), sticky="ew")
        
        lbl_alerts = ctk.CTkLabel(
            alerts_header,
            text="LIVE SECURITY & ANOMALY ALERTS",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#94a3b8"
        )
        lbl_alerts.pack(side="left")

        btn_clear_alerts = ctk.CTkButton(
            alerts_header,
            text="Clear Log",
            width=70,
            height=24,
            command=self._on_clear_alerts,
            fg_color="#334155",
            hover_color="#475569",
            font=ctk.CTkFont(size=11)
        )
        btn_clear_alerts.pack(side="right")

        self.alerts_box = ctk.CTkTextbox(
            right_frame,
            fg_color="#090d16",
            text_color="#e2e8f0",
            font=ctk.CTkFont(family="Courier", size=11),
            corner_radius=8,
            wrap="word",
        )
        self.alerts_box.grid(row=5, column=0, padx=15, pady=(0, 15), sticky="nsew")
        self.alerts_box.insert("end", "[System Ready] Awaiting gate events...\n")
        self.alerts_box.configure(state="disabled")

    # =========================================================================
    # Polling & Frame Rendering (~15 FPS, Crash-Isolated)
    # =========================================================================

    # =========================================================================
    # Calibration Tab
    # =========================================================================

    def _build_calibration_tab(self, tab):
        """Floor calibration, parallax correction and height check."""
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(0, weight=1)
        body = ctk.CTkScrollableFrame(tab, fg_color="transparent")
        body.grid(row=0, column=0, sticky="nsew")
        body.grid_columnconfigure(0, weight=1)

        def card(row, title):
            f = ctk.CTkFrame(body, fg_color="#131c2e", corner_radius=8)
            f.grid(row=row, column=0, padx=6, pady=6, sticky="ew")
            f.grid_columnconfigure(0, weight=1)
            ctk.CTkLabel(f, text=title, font=ctk.CTkFont(size=12, weight="bold"),
                         text_color="#94a3b8").grid(row=0, column=0, columnspan=3, padx=12, pady=(10, 4), sticky="w")
            return f

        muted = "#94a3b8"

        # 1. Current calibration
        c = card(0, "CURRENT CALIBRATION")
        self.lbl_cal_state = ctk.CTkLabel(c, text="", font=ctk.CTkFont(size=16, weight="bold"))
        self.lbl_cal_state.grid(row=1, column=0, columnspan=3, padx=12, sticky="w")
        self.lbl_cal_details = ctk.CTkLabel(c, text="", justify="left", anchor="w", text_color="#e2e8f0",
                                            font=ctk.CTkFont(size=12))
        self.lbl_cal_details.grid(row=2, column=0, columnspan=3, padx=12, pady=(2, 10), sticky="w")

        # 2. Calibrate floor
        c = card(1, "CALIBRATE FLOOR")
        steps = ("1. Use the live camera (on macOS run with sudo).\n"
                 "2. Clear the gate: no people, bags or trolleys in view.\n"
                 "3. Click Calibrate Floor and keep the gate clear for ~2 s.\n"
                 "This also records the empty gate, so depth can spot objects later.")
        ctk.CTkLabel(c, text=steps, justify="left", anchor="w", text_color="#e2e8f0",
                     font=ctk.CTkFont(size=12)).grid(row=1, column=0, columnspan=3, padx=12, sticky="w")
        self.btn_calibrate = ctk.CTkButton(c, text="Calibrate Floor", height=36,
                                           font=ctk.CTkFont(size=13, weight="bold"),
                                           fg_color="#1d4ed8", hover_color="#1e40af",
                                           command=self._on_calibrate_clicked)
        self.btn_calibrate.grid(row=2, column=0, columnspan=3, padx=12, pady=(10, 6), sticky="ew")
        self.cal_progress = ctk.CTkProgressBar(c, height=8)
        self.cal_progress.set(0)
        self.cal_progress.grid(row=3, column=0, columnspan=3, padx=12, pady=(0, 6), sticky="ew")
        self.lbl_cal_result = ctk.CTkLabel(c, text="", justify="left", anchor="w", text_color=muted,
                                           font=ctk.CTkFont(size=12), wraplength=380)
        self.lbl_cal_result.grid(row=4, column=0, columnspan=3, padx=12, sticky="w")
        btns = ctk.CTkFrame(c, fg_color="transparent")
        btns.grid(row=5, column=0, columnspan=3, padx=12, pady=(6, 12), sticky="ew")
        btns.grid_columnconfigure((0, 1), weight=1)
        self.btn_cal_apply = ctk.CTkButton(btns, text="Apply & Save", fg_color="#059669", hover_color="#047857",
                                           command=self._on_calibration_apply)
        self.btn_cal_apply.grid(row=0, column=0, padx=(0, 4), sticky="ew")
        self.btn_cal_discard = ctk.CTkButton(btns, text="Discard", fg_color="#334155", hover_color="#475569",
                                             command=self._on_calibration_discard)
        self.btn_cal_discard.grid(row=0, column=1, padx=(4, 0), sticky="ew")

        # 3. Parallax correction
        c = card(2, "PARALLAX CORRECTION")
        self.switch_ground = ctk.CTkSwitch(c, text="Count people at their floor position",
                                           command=self._on_ground_toggle)
        if self.pipeline.ground_correction:
            self.switch_ground.select()
        self.switch_ground.grid(row=1, column=0, columnspan=3, padx=12, sticky="w")
        ctk.CTkLabel(c, text=("Heads away from the image centre appear shifted outward from where the "
                              "person stands. With this on, each head is mapped to the floor point below "
                              "it (yellow marker) before ROI and line checks. Needs a floor calibration."),
                     justify="left", anchor="w", wraplength=380, text_color=muted,
                     font=ctk.CTkFont(size=11)).grid(row=2, column=0, columnspan=3, padx=12, pady=(4, 6), sticky="w")
        ctk.CTkLabel(c, text="Default head height", font=ctk.CTkFont(size=12)).grid(
            row=3, column=0, padx=12, sticky="w")
        self.lbl_head_h = ctk.CTkLabel(c, text="", font=ctk.CTkFont(size=12, weight="bold"))
        self.lbl_head_h.grid(row=3, column=2, padx=12, sticky="e")
        self.slider_head_h = ctk.CTkSlider(c, from_=1200, to=2000, number_of_steps=80,
                                           command=self._on_head_height)
        self.slider_head_h.set(self.pipeline.default_head_height_mm)
        self.slider_head_h.grid(row=4, column=0, columnspan=3, padx=12, sticky="ew")
        ctk.CTkLabel(c, text="Used when a head has no depth reading, and for video replay.",
                     text_color=muted, font=ctk.CTkFont(size=11)).grid(
            row=5, column=0, columnspan=3, padx=12, pady=(2, 12), sticky="w")
        self._on_head_height(self.pipeline.default_head_height_mm)

        # 4. Check with a known height
        c = card(3, "CHECK HEIGHT")
        self.switch_measure = ctk.CTkSwitch(c, text="Click the video to measure height",
                                            command=self._on_measure_toggle)
        self.switch_measure.grid(row=1, column=0, columnspan=3, padx=12, sticky="w")
        ctk.CTkLabel(c, text=("Place something of known height (e.g. a 1 m box) in view and click its top. "
                              "The floor should read about 0 mm."),
                     justify="left", anchor="w", wraplength=380, text_color=muted,
                     font=ctk.CTkFont(size=11)).grid(row=2, column=0, columnspan=3, padx=12, pady=(4, 2), sticky="w")
        self.lbl_measure = ctk.CTkLabel(c, text="", font=ctk.CTkFont(size=14, weight="bold"))
        self.lbl_measure.grid(row=3, column=0, columnspan=3, padx=12, pady=(2, 12), sticky="w")

        # 5. Remove
        self.btn_cal_clear = ctk.CTkButton(body, text="Remove Calibration", fg_color="#7f1d1d",
                                           hover_color="#991b1b", command=self._on_calibration_clear)
        self.btn_cal_clear.grid(row=6, column=0, padx=6, pady=(6, 12), sticky="ew")

        # 5. Depth analysis
        c = card(4, "DEPTH ANALYSIS")
        self.switch_depth = ctk.CTkSwitch(c, text="Detect objects and people with depth",
                                          command=self._on_depth_toggle)
        if self.pipeline.depth_analyzer.enabled:
            self.switch_depth.select()
        self.switch_depth.grid(row=1, column=0, columnspan=3, padx=12, sticky="w")
        ctk.CTkLabel(c, text=("Compares the live depth with the empty gate. Alerts OBJECT IN GATE for "
                              "things left in the ROI (chair, bag), EXTRA PERSON when depth sees more "
                              "people than the camera detected, and TAILGATING when two heads are "
                              "closer than the tailgating distance. Depth View shows what it sees: "
                              "magenta = object, green = person, red = person only depth saw, grey × = "
                              "ignored (arm, hand, backpack)."),
                     justify="left", anchor="w", wraplength=380, text_color=muted,
                     font=ctk.CTkFont(size=11)).grid(row=2, column=0, columnspan=3, padx=12, pady=(4, 4), sticky="w")
        self.lbl_depth_status = ctk.CTkLabel(c, text="", justify="left", anchor="w",
                                             font=ctk.CTkFont(size=13, weight="bold"))
        self.lbl_depth_status.grid(row=3, column=0, columnspan=3, padx=12, pady=(2, 12), sticky="w")

        self.measure_mode = False
        self._update_calibration_ui()

    @staticmethod
    def _describe_calibration(c):
        k = c.intrinsics
        src = "factory (Orbbec SDK)" if k.source == "sdk" else "estimated from field of view"
        return (f"Camera height:  {c.camera_height_mm:.0f} mm\n"
                f"Tilt from vertical:  {c.tilt_deg:.1f}°\n"
                f"Floor fit:  {c.inlier_ratio:.0%} of view, noise {c.rms_mm:.0f} mm\n"
                f"Lens:  fx {k.fx:.0f}, fy {k.fy:.0f}, centre ({k.cx:.0f}, {k.cy:.0f}), {src}")

    @staticmethod
    def _calibration_warnings(c, configured_floor_mm):
        warn = []
        if c.tilt_deg > 10:
            warn.append(f"Camera is tilted {c.tilt_deg:.0f}°: mounting it closer to vertical reduces blind spots.")
        if c.inlier_ratio < 0.6:
            warn.append("Floor covers little of the view: make sure the gate is clear and recalibrate.")
        if c.rms_mm > 20:
            warn.append("Noisy depth: check lighting and the lens, then recalibrate.")
        if abs(c.camera_height_mm - configured_floor_mm) > 300:
            warn.append(f"Measured height differs from config floor_distance_mm ({configured_floor_mm} mm); "
                        f"the measured value will be used.")
        return warn

    def _update_calibration_ui(self):
        """Refresh the Calibration tab from pipeline state (called every poll)."""
        p = self.pipeline
        c = p.calibration
        job = p.calibration_job
        sig = (id(c), id(job), job and job["state"], job and len(job["frames"]))
        if sig == getattr(self, "_cal_ui_sig", None):
            return
        self._cal_ui_sig = sig
        if c:
            self.lbl_cal_state.configure(text="✓ Calibrated", text_color="#10b981")
            self.lbl_cal_details.configure(text=self._describe_calibration(c) + f"\nSaved:  {c.created_at}")
            self.btn_cal_clear.configure(state="normal")
        else:
            self.lbl_cal_state.configure(text="Not calibrated", text_color="#f59e0b")
            self.lbl_cal_details.configure(text="Parallax correction is off and heights use the fixed\n"
                                                f"floor distance ({self.config.sensor.floor_distance_mm} mm) "
                                                "assuming a vertical camera.")
            self.btn_cal_clear.configure(state="disabled")

        state = job["state"] if job else None
        busy = state in ("capturing", "fitting")
        self.btn_calibrate.configure(state="disabled" if busy else "normal",
                                     text="Capturing..." if busy else "Calibrate Floor")
        has_result = state == "done"
        self.btn_cal_apply.configure(state="normal" if has_result else "disabled")
        self.btn_cal_discard.configure(state="normal" if (has_result or state == "error") else "disabled")

        if state == "capturing":
            self.cal_progress.set(len(job["frames"]) / job["needed"])
            self.lbl_cal_result.configure(text=f"Capturing depth: {len(job['frames'])}/{job['needed']} frames. "
                                               "Keep the gate clear.", text_color="#e2e8f0")
        elif state == "fitting":
            self.lbl_cal_result.configure(text="Fitting floor plane...", text_color="#e2e8f0")
        elif state == "done":
            r = job["result"]
            self.cal_progress.set(1)
            text = "New measurement:\n" + self._describe_calibration(r)
            warn = self._calibration_warnings(r, self.config.sensor.floor_distance_mm)
            if warn:
                text += "\n\n⚠ " + "\n⚠ ".join(warn)
            self.lbl_cal_result.configure(text=text + "\n\nApply & Save to use it.",
                                          text_color="#fbbf24" if warn else "#10b981")
        elif state == "error":
            self.cal_progress.set(0)
            self.lbl_cal_result.configure(text=f"✗ {job['error']}", text_color="#ef4444")

    def _on_calibrate_clicked(self):
        if self.pipeline.source_kind != "camera" or self.pipeline.sensor_error:
            self.lbl_cal_result.configure(
                text="✗ Floor calibration needs the live depth camera. Click Live Camera "
                     "(run the app with sudo on macOS).", text_color="#ef4444")
            return
        self.pipeline.request_floor_calibration(frames=30)
        self._update_calibration_ui()

    def _on_calibration_apply(self):
        job = self.pipeline.calibration_job
        if not job or job["state"] != "done":
            return
        c = job["result"]
        try:
            self.pipeline.apply_calibration(c, job.get("background"))
        except OSError as e:
            messagebox.showerror("Save failed", f"Could not save calibration:\n{e}")
            return
        self.lbl_cal_result.configure(text="✓ Calibration saved and in use.", text_color="#10b981")
        self.cal_progress.set(0)
        self._append_alert({"type": "CALIBRATION", "gate": "all",
                            "details": f"Floor calibrated: height {c.camera_height_mm:.0f} mm, tilt {c.tilt_deg:.1f}°"})
        self._update_calibration_ui()

    def _on_calibration_discard(self):
        self.pipeline.calibration_job = None
        self.cal_progress.set(0)
        self.lbl_cal_result.configure(text="")
        self._update_calibration_ui()

    def _on_calibration_clear(self):
        if not messagebox.askyesno("Remove calibration",
                                   "Stop using the floor calibration?\n\nParallax correction turns off. "
                                   "The file is kept as calibration.json.bak.", icon="warning"):
            return
        self.pipeline.clear_calibration()
        self._append_alert({"type": "CALIBRATION", "gate": "all", "details": "Floor calibration removed"})
        self._update_calibration_ui()

    def _on_depth_toggle(self):
        self.pipeline.depth_analyzer.enabled = bool(self.switch_depth.get())
        self.pipeline.depth_analyzer.reset()
        state = "on" if self.pipeline.depth_analyzer.enabled else "off"
        self._append_alert({"type": "DEPTH", "gate": "all", "details": f"Depth analysis {state}"})

    def _update_depth_card(self, depth):
        if depth.get("active"):
            text, color = (f"● Active: {depth['people']} people, {depth['objects']} objects in the ROI",
                           "#10b981")
        else:
            text, color = f"○ Inactive: {depth.get('reason', 'waiting for depth')}", "#f59e0b"
        if self.lbl_depth_status.cget("text") != text:
            self.lbl_depth_status.configure(text=text, text_color=color)

    def _on_ground_toggle(self):
        self.pipeline.ground_correction = bool(self.switch_ground.get())
        state = "on" if self.pipeline.ground_correction else "off"
        self._append_alert({"type": "CALIBRATION", "gate": "all", "details": f"Parallax correction {state}"})

    def _on_head_height(self, value):
        self.pipeline.default_head_height_mm = float(round(value / 10) * 10)
        self.lbl_head_h.configure(text=f"{self.pipeline.default_head_height_mm:.0f} mm")

    def _on_measure_toggle(self):
        self.measure_mode = bool(self.switch_measure.get())
        self.video_canvas.delete("measure")
        self.lbl_measure.configure(text="Click the video..." if self.measure_mode else "")

    def _measure_click(self, event):
        if self.pipeline.frame_size is None:
            return
        u, v = self._to_frame(event.x, event.y)
        m = self.pipeline.measure_at(u, v)
        c = self.video_canvas
        c.delete("measure")
        c.create_oval(event.x - 5, event.y - 5, event.x + 5, event.y + 5, outline="#f472b6", width=2, tags="measure")
        if m is None:
            text = "No depth (live camera needed)"
        elif m["height_mm"] is None:
            text = "No depth reading here"
        else:
            text = f"Height {m['height_mm']:.0f} mm  ·  depth {m['depth_mm']:.0f} mm"
        c.create_text(event.x + 10, event.y - 10, text=text, fill="#f472b6", anchor="w",
                      font=("Helvetica", 12, "bold"), tags="measure")
        self.lbl_measure.configure(text=text)

    def _poll_queues(self):
        """
        Poll bounded queues from the pipeline thread.
        Crash-isolated: wrapped in try/except so rendering errors cannot halt counting.
        """
        if self._is_closing:
            return
        started = time.monotonic()

        try:
            # 1. Update Video Frame
            try:
                frame_rgb = self.frame_queue.get_nowait()
                self._render_frame(frame_rgb)
                self._last_frame_rgb = frame_rgb
            except queue.Empty:
                pass

            # Auto-dismiss alerts on the banner
            self._expire_alerts()

            # Calibration tab state (capture progress / results)
            self._update_calibration_ui()

            # Face Looking tab (Hikvision RTSP)
            self._poll_face_tab()

            # 2. Update Stats
            try:
                stat_packet = self.stats_queue.get_nowait()
                self._update_stats(stat_packet)
            except queue.Empty:
                pass

            # 3. Drain and Display Anomaly Alerts
            while True:
                try:
                    alert = self.alert_queue.get_nowait()
                    self._on_anomaly(alert)
                except queue.Empty:
                    break

        except Exception as e:
            logger.error(f"Error during GUI poll cycle: {e}")

        # Schedule next cycle
        if not self._is_closing:
            spent_ms = int((time.monotonic() - started) * 1000)
            self._poll_after_id = self.after(max(5, self.refresh_rate_ms - spent_ms), self._poll_queues)

    def _render_frame(self, frame_rgb):
        """Render RGB numpy array onto Tkinter Canvas with buffer recycling."""
        img = Image.fromarray(frame_rgb)
        if self._photo_image is not None and (self._photo_image.width(), self._photo_image.height()) == img.size:
            self._photo_image.paste(img)  # same size: refill the image already on the canvas
            return
        self._photo_image = ImageTk.PhotoImage(image=img)

        if self._canvas_image_id is None:
            self._canvas_image_id = self.video_canvas.create_image(
                0, 0, image=self._photo_image, anchor="nw",
            )
            self.video_canvas.tag_lower(self._canvas_image_id)
            self._fit_canvas()
        else:
            self.video_canvas.itemconfig(self._canvas_image_id, image=self._photo_image)
            if (frame_rgb.shape[1], frame_rgb.shape[0]) != self._disp_size:
                self._fit_canvas()

    def _fit_canvas(self):
        """Size the video to the largest frame-aspect box that fits the container (no cropping)."""
        avail_w = self.canvas_container.winfo_width() - 8
        avail_h = self.canvas_container.winfo_height() - 8
        if avail_w < 50 or avail_h < 50:
            return

        fw, fh = self.pipeline.frame_size or (640, 480)
        aspect = fw / fh
        if self.pipeline.view_mode == "side_by_side":
            aspect *= 2
        w = min(avail_w, int(avail_h * aspect))
        h = int(w / aspect)

        if (w, h) != self._disp_size:
            self._disp_size = (w, h)
            self.canvas_width, self.canvas_height = w, h
            self.video_canvas.configure(width=w, height=h)
            self.pipeline.preview_size = (w, h)
            self._draw_zone_overlay()

    # =========================================================================
    # ROI / Counting Line Drawing
    # =========================================================================

    def _zones_path(self):
        from pathlib import Path

        path = Path(self.config.counting.get("zones_file", "etc/zones.json"))
        return str(path if path.is_absolute() else Path(self.config.project_root) / path)

    def _to_frame(self, x, y):
        fw, fh = self.pipeline.frame_size
        return x * fw / self._disp_size[0], y * fh / self._disp_size[1]

    def _to_canvas(self, x, y):
        fw, fh = self.pipeline.frame_size
        return x * self._disp_size[0] / fw, y * self._disp_size[1] / fh

    def _grab_radius(self):
        return GRAB_RADIUS * self.pipeline.frame_size[0] / self._disp_size[0]

    def _on_zone_action(self, action):
        if action == "cancel":
            self._end_zone_edit()
            return

        if self.zone_editor is None:
            if action == "save":
                return
            if self.pipeline.frame_size is None:
                self.lbl_zone_status.configure(text="Waiting for camera frames...")
                return
            gate_id = next(iter(self.pipeline._zones_config_raw), "gate_01")
            self.zone_editor = ZoneEditor(self._zones_path(), gate_id, self.pipeline.frame_size)
            # Draw on the plain RGB view, without the old zones baked into the frame
            self.pipeline.show_zones = False
            self.view_mode_seg.set("RGB View")
            self._on_view_mode_change("RGB View")

        if action == "save":
            zones = self.zone_editor.save()
            if zones is None:  # invalid, message explains why
                self._refresh_zone_ui()
                return
            self.pipeline.update_zones(zones)
            ed = self.zone_editor
            self._append_alert({
                "type": "ZONES_UPDATED", "gate": ed.gate_id,
                "details": f"ROI {len(ed.polygon_points)} pts, line {ed.line_points}, IN={ed.direction_in}",
            })
            self._end_zone_edit(message="Saved. Counting uses the new zones.")
            return

        self.zone_editor.action(action)
        self._refresh_zone_ui()

    def _end_zone_edit(self, message=""):
        self.zone_editor = None
        self.pipeline.show_zones = True
        self._refresh_zone_ui(message)

    def _refresh_zone_ui(self, message=""):
        """Update button states, status text and the on-canvas overlay."""
        ed = self.zone_editor
        editing = ed is not None
        self.btn_zone_save.configure(state="normal" if editing else "disabled")
        self.btn_zone_cancel.configure(state="normal" if editing else "disabled")

        active = {"ROI_4PT": "roi_4pt", "ROI_DRAG": "roi_drag", "LINE": "line"}.get(ed.mode) if editing else None
        for name, b in self.zone_buttons.items():
            b.configure(border_width=2 if name == active else 0, border_color="#fbbf24")

        if editing:
            text = ed.status + ("  •  UNSAVED" if ed.dirty else "")
            if ed.message:
                text += f"  •  {ed.message}"
            self.lbl_zone_status.configure(text=text, text_color="#fbbf24" if ed.dirty else "#94a3b8")
        else:
            self.lbl_zone_status.configure(text=message, text_color="#10b981" if message else "#94a3b8")
        self._draw_zone_overlay()

    def _draw_zone_overlay(self):
        """Draw the zones being edited as canvas items above the video."""
        c = self.video_canvas
        c.delete("zone_edit")
        ed = self.zone_editor
        if ed is None or self.pipeline.frame_size is None:
            return

        roi_color, line_color = "#3b82f6", "#22c55e"
        pts = [self._to_canvas(x, y) for x, y in ed.polygon_points]
        if len(pts) >= 3 and ed.mode != "ROI_4PT":
            c.create_polygon(*sum(pts, ()), outline=roi_color, fill=roi_color, stipple="gray25",
                             width=2, tags="zone_edit")
        elif len(pts) >= 2:
            c.create_line(*sum(pts, ()), fill=roi_color, width=2, tags="zone_edit")
        for x, y in pts:
            c.create_oval(x - 6, y - 6, x + 6, y + 6, fill=roi_color, outline="white", tags="zone_edit")
        if pts:
            c.create_text(pts[0][0] + 8, pts[0][1] - 12, text="ROI", fill=roi_color, anchor="w",
                          font=("Helvetica", 12, "bold"), tags="zone_edit")

        if ed.rect_preview:
            (x1, y1), (x2, y2) = [self._to_canvas(*p) for p in ed.rect_preview]
            c.create_rectangle(x1, y1, x2, y2, outline=roi_color, width=2, dash=(6, 4), tags="zone_edit")

        lpts = [self._to_canvas(x, y) for x, y in ed.line_points]
        for x, y in lpts:
            c.create_oval(x - 6, y - 6, x + 6, y + 6, fill=line_color, outline="white", tags="zone_edit")
        if len(lpts) == 2:
            (x1, y1), (x2, y2) = lpts
            c.create_line(x1, y1, x2, y2, fill=line_color, width=3, tags="zone_edit")
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            dx, dy = {"top_to_bottom": (0, 35), "bottom_to_top": (0, -35),
                      "left_to_right": (35, 0), "right_to_left": (-35, 0)}[ed.direction_in]
            c.create_line(mx, my, mx + dx, my + dy, fill=line_color, width=3, arrow="last",
                          arrowshape=(12, 14, 5), tags="zone_edit")
            c.create_text(mx + dx + 10, my + dy, text="IN", fill=line_color, anchor="w",
                          font=("Helvetica", 12, "bold"), tags="zone_edit")

    def _on_canvas_press(self, event):
        if self.zone_editor is None and self.measure_mode:
            self._measure_click(event)
            return
        if self.zone_editor:
            self.zone_editor.press(*self._to_frame(event.x, event.y), radius=self._grab_radius())
            self._refresh_zone_ui()

    def _on_canvas_drag(self, event):
        if self.zone_editor:
            self.zone_editor.move(*self._to_frame(event.x, event.y))
            self._draw_zone_overlay()

    def _on_canvas_release(self, event):
        if self.zone_editor:
            self.zone_editor.release(*self._to_frame(event.x, event.y))
            self._refresh_zone_ui()

    def _on_canvas_right_click(self, event):
        if self.zone_editor:
            self.zone_editor.right_click(*self._to_frame(event.x, event.y), radius=self._grab_radius())
            self._refresh_zone_ui()

    # --- CPU / GPU / RAM --------------------------------------------------

    def _build_system_meters(self, parent):
        """CPU, GPU and RAM usage of this computer, refreshed once a second."""
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.grid(row=1, column=0, columnspan=2, padx=12, pady=(0, 10), sticky="ew")
        row.grid_columnconfigure((0, 1, 2), weight=1, uniform="meters")
        self._meters = {}
        for col, name in enumerate(("CPU", "GPU", "RAM")):
            cell = ctk.CTkFrame(row, fg_color="transparent")
            cell.grid(row=0, column=col, padx=(0 if col == 0 else 6, 0 if col == 2 else 6), sticky="ew")
            label = ctk.CTkLabel(cell, text=name, font=ctk.CTkFont(size=11, weight="bold"),
                                 text_color="#94a3b8", height=18, anchor="w")
            label.pack(fill="x")
            bar = ctk.CTkProgressBar(cell, height=6, width=60)
            bar.set(0)
            bar.pack(fill="x")
            self._meters[name] = (label, bar)
        self._system_monitor = SystemMonitor()
        self.after(1000, self._update_system_meters)

    def _update_system_meters(self):
        if self._is_closing:
            return
        try:
            s = self._system_monitor.sample()
            self._set_meter("CPU", s["cpu"], f"CPU {s['cpu']:.0f}% (app {s['app_cpu']:.0f}%)")
            self._set_meter("GPU", s["gpu"], "GPU n/a" if s["gpu"] is None else f"GPU {s['gpu']:.0f}%")
            self._set_meter("RAM", s["ram"], f"RAM {s['ram_used_gb']:.1f} / {s['ram_total_gb']:.1f} GB")
        except Exception as e:  # a missing reading must not disturb the dashboard
            logger.debug(f"System usage not available: {e}")
        self.after(1000, self._update_system_meters)

    def _set_meter(self, name, percent, text):
        label, bar = self._meters[name]
        label.configure(text=text)
        percent = percent or 0.0
        bar.configure(progress_color="#ef4444" if percent >= 90 else "#f59e0b" if percent >= 75 else "#10b981")
        bar.set(percent / 100.0)

    def _update_stats(self, stats: dict):
        """Update metric cards and FPS badge."""
        counts = stats.get("counts", {})
        self.lbl_count_in.configure(text=str(counts.get("total_in", 0)))
        self.lbl_count_out.configure(text=str(counts.get("total_out", 0)))
        self.lbl_count_occ.configure(text=str(counts.get("occupancy", 0)))

        fps = stats.get("fps", 0.0)
        lat = stats.get("latency_ms", 0.0)
        now = time.monotonic()
        if now - self._fps_badge_at >= 0.5:  # readable, not flickering
            self._fps_badge_at = now
            text = f"{fps:4.1f} FPS | {lat:4.0f} ms"
            if self.lbl_fps_badge.cget("text") != text:
                self.lbl_fps_badge.configure(text=text)

        is_paused = stats.get("is_paused", False)
        if is_paused:
            self.btn_pause.configure(text="▶ Resume Counting", fg_color="#059669", hover_color="#047857")
        else:
            self.btn_pause.configure(text="❚❚ Pause Counting", fg_color="#d97706", hover_color="#b45309")

        src = stats.get("source") or {}
        floor = f"Floor: {self.config.sensor.floor_distance_mm}mm"
        if src.get("error"):
            text, color = "● SOURCE UNAVAILABLE: click Add Video", "#ef4444"
            self.lbl_sensor.configure(text=src["error"][:60])
        elif src.get("kind") == "video":
            clip = f"clip {src['clip_index']}/{src['clip_total']}" if src.get("clip_total", 1) > 1 else ""
            if src.get("finished"):
                text, color = "● REPLAY FINISHED", "#a78bfa"
                self._report_replay_summary()
            else:
                total = src.get("frame_total") or 0
                pct = f" ({100 * src['frame'] // total}%)" if total else ""
                text = f"● REPLAY {src['frame']}/{total or '?'}{pct} {clip}".rstrip()
                color = "#a78bfa"
            track = (src.get("tracking") or {}).get("mode", "")
            self.lbl_sensor.configure(text=f"video: {src.get('clip', '')} | {floor} | {track}")
        else:
            text, color = "● LIVE MONITORING", "#10b981"
            depth = src.get("depth") or {}
            if depth.get("active"):
                d_txt = f"depth: {depth['people']} people, {depth['objects']} objects"
            else:
                d_txt = "depth analysis off"
            track = (src.get("tracking") or {}).get("mode", "")
            self.lbl_sensor.configure(text=f"{self.config.sensor.type} | {floor} | {d_txt} | {track}")
        self._update_depth_card(src.get("depth") or {})
        self._update_record_button(src.get("recording") or {})
        if is_paused:
            text, color = "● COUNTING PAUSED", "#f59e0b"
        self.status_pill.configure(text=text, text_color=color)

    # --- active alert banner ----------------------------------------------

    ALERT_COLORS = {"WRONG DIRECTION": ("#7f1d1d", "#fecaca"), "TAILGATING": ("#9a3412", "#fed7aa"),
                    "LOITERING": ("#854d0e", "#fef08a"), "OBJECT IN GATE": ("#6b21a8", "#e9d5ff"),
                    "EXTRA PERSON": ("#9f1239", "#fecdd3"), "CHECK COUNTING LINE": ("#1e3a8a", "#bfdbfe")}

    def _on_anomaly(self, alert: dict):
        """Anomaly from the pipeline: show it on the banner and in the log (never in the stream)."""
        title, detail = describe_anomaly(alert)
        entry = self._active_alerts.get(title)
        count = entry["count"] + 1 if entry else 1
        self._active_alerts[title] = {"title": title, "detail": detail, "count": count,
                                      "expires": time.monotonic() + self.alert_display_s}
        self._render_alert_banner()
        self._append_alert({"type": title, "gate": alert.get("gate", ""), "details": detail})

    def _expire_alerts(self):
        now = time.monotonic()
        expired = [k for k, a in self._active_alerts.items() if a["expires"] <= now]
        for k in expired:
            del self._active_alerts[k]
        if expired:
            self._render_alert_banner()

    def _dismiss_alert(self, title=None):
        if title is None:
            self._active_alerts.clear()
        else:
            self._active_alerts.pop(title, None)
        self._render_alert_banner()

    def _render_alert_banner(self):
        for w in self._alert_rows:
            w.destroy()
        self._alert_rows = []

        if not self._active_alerts:
            self.alert_banner.configure(fg_color="#0f172a", border_color="#1e293b")
            lbl = ctk.CTkLabel(self.alert_banner, text="✓  No active alerts", text_color="#64748b",
                               font=ctk.CTkFont(size=13, weight="bold"))
            lbl.grid(row=0, column=0, padx=12, pady=10, sticky="w")
            self._alert_rows.append(lbl)
            return

        self.alert_banner.configure(fg_color="transparent", border_color="#1e293b")
        for i, a in enumerate(sorted(self._active_alerts.values(), key=lambda a: -a["expires"])):
            bg, fg = self.ALERT_COLORS.get(a["title"], ("#7f1d1d", "#fecaca"))
            row = ctk.CTkFrame(self.alert_banner, fg_color=bg, corner_radius=8)
            row.grid(row=i, column=0, padx=0, pady=(0 if i == 0 else 6, 0), sticky="ew")
            row.grid_columnconfigure(0, weight=1)
            times = f"  ×{a['count']}" if a["count"] > 1 else ""
            title = ctk.CTkLabel(row, text=f"⚠  {a['title']}{times}", text_color="#ffffff",
                                 font=ctk.CTkFont(size=18, weight="bold"))
            title.grid(row=0, column=0, padx=12, pady=(8, 0), sticky="w")
            detail = ctk.CTkLabel(row, text=a["detail"], text_color=fg, font=ctk.CTkFont(size=12),
                                  wraplength=420, justify="left")
            detail.grid(row=1, column=0, padx=12, pady=(0, 8), sticky="w")
            for w in (row, title, detail):  # click to dismiss
                w.bind("<Button-1>", lambda e, t=a["title"]: self._dismiss_alert(t))
            self._alert_rows.append(row)

    def _append_alert(self, alert: dict):
        """Append an anomaly alert entry to the scrollable text feed."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        atype = alert.get("type", "UNKNOWN")
        gate = alert.get("gate", "gate_01")
        details = alert.get("details", "")

        msg = f"[{timestamp}] [{atype}] Gate: {gate} — {details}\n"

        self.alerts_box.configure(state="normal")
        self.alerts_box.insert("end", msg)
        self.alerts_box.see("end")
        self.alerts_box.configure(state="disabled")

    # =========================================================================
    # Toolbar & Control Handlers (with Audit Logging)
    # =========================================================================

    def _video_start_dir(self):
        """Folder the Add Video dialog opens in: last used, else the first project folder with videos."""
        if self._last_video_dir and os.path.isdir(self._last_video_dir):
            return self._last_video_dir
        root = str(self.config.project_root)
        for sub in ("tests/test_clips", "tools", "videos", ""):
            folder = os.path.join(root, sub)
            if os.path.isdir(folder) and any(f.lower().endswith(VIDEO_EXTENSIONS) for f in os.listdir(folder)):
                return folder
        return root

    def _on_add_video_clicked(self):
        """Pick one or more videos and replay them through the full pipeline."""
        patterns = " ".join(f"*{ext}" for ext in VIDEO_EXTENSIONS)
        paths = filedialog.askopenfilenames(
            parent=self,
            title="Add video(s) to replay",
            initialdir=self._video_start_dir(),
            filetypes=[("Video files", patterns), ("All files", "*.*")],
        )
        if not paths:
            return
        paths = sorted(paths)
        self._last_video_dir = os.path.dirname(paths[0])
        self._reported_summary = None
        self.pipeline.switch_source(list(paths))
        names = ", ".join(os.path.basename(p) for p in paths)
        self._append_alert({"type": "SOURCE", "gate": "all",
                            "details": f"Replaying {len(paths)} video(s): {names}. Counters reset."})

    def _on_record_clicked(self):
        """Start / stop recording the live camera as RGB + depth."""
        p = self.pipeline
        if p.recording_status["active"] or p._record_request:
            p.stop_recording()
            return
        if p.source_kind != "camera" or p.sensor_error:
            self._append_alert({"type": "RECORDING", "gate": "all",
                                "details": "Recording needs the live camera: click Live Camera first."})
            return
        p.start_recording()
        self._append_alert({"type": "RECORDING", "gate": "all",
                            "details": "Recording RGB + depth. Click Stop to save; replay it with Add Video."})

    def _update_record_button(self, rec):
        if rec.get("active"):
            s = rec.get("seconds", 0)
            text, colors = f"■ Stop {s // 60:02d}:{s % 60:02d}", ("#b91c1c", "#991b1b")
        else:
            text, colors = "● Record", ("#334155", "#475569")
            last = rec.get("last")
            if last and last != self._reported_recording:
                self._reported_recording = last
                self._append_alert({"type": "RECORDING", "gate": "all",
                                    "details": f"Saved {last}. Replay: Add Video -> its color.mp4"})
        if self.btn_record.cget("text") != text:
            self.btn_record.configure(text=text, fg_color=colors[0], hover_color=colors[1])

    def _on_live_camera_clicked(self):
        """Switch back to the live Orbbec camera."""
        if self.pipeline.source_kind == "camera" and not self.pipeline.sensor_error:
            return
        self.pipeline.switch_source(None)
        self._append_alert({"type": "SOURCE", "gate": "all",
                            "details": "Switching to live camera. Counters reset."})

    def _report_replay_summary(self):
        """Show the replay summary in the alert log once per replay."""
        summary = getattr(self.pipeline, "replay_summary", None)
        if not summary or summary.get("log_dir") == self._reported_summary:
            return
        self._reported_summary = summary.get("log_dir")
        t = summary["total"]
        for c in summary["clips"]:
            self._append_alert({"type": "REPLAY_CLIP", "gate": "all",
                                "details": f"{os.path.basename(c['clip'])}: IN={c.get('in', 0)} "
                                           f"OUT={c.get('out', 0)} frames={c['frames']}"})
        anomalies = ", ".join(f"{k}={v}" for k, v in summary["anomalies"].items()) or "none"
        self._append_alert({"type": "REPLAY_FINISHED", "gate": "all",
                            "details": f"TOTAL IN={t['total_in']} OUT={t['total_out']} NET={t['net']} | "
                                       f"anomalies: {anomalies} | summary: {summary['log_dir']}/summary.json"})

    # --- confidence threshold ---------------------------------------------

    def _update_conf_label(self, value):
        self.lbl_conf_value.configure(text=f"{value:.2f}")

    def _on_conf_slider(self, value):
        """Slider moved: show the value; apply shortly after movement stops."""
        value = round(value, 2)
        self._update_conf_label(value)
        if self._conf_pending is not None:
            self.after_cancel(self._conf_pending)
        self._conf_pending = self.after(250, self._apply_conf_threshold)

    def _apply_conf_threshold(self):
        if self._conf_pending is not None:
            self.after_cancel(self._conf_pending)
            self._conf_pending = None
        value = round(self.conf_slider.get(), 2)
        old = self.pipeline.conf_threshold
        if value != old:
            self.pipeline.set_conf_threshold(value)
            self._append_alert({"type": "CONF_THRESHOLD", "gate": "all",
                                "details": f"Detection confidence {old:.2f} -> {value:.2f}"})

    def _on_conf_save(self):
        self._apply_conf_threshold()
        try:
            path = self.pipeline.save_conf_threshold()
        except OSError as e:
            messagebox.showerror("Save failed", f"Could not write config.json:\n{e}")
            return
        self._append_alert({"type": "CONF_THRESHOLD", "gate": "all",
                            "details": f"Saved {self.pipeline.conf_threshold:.2f} as default in {os.path.basename(path)}"})

    def _on_view_mode_change(self, mode: str):
        """Handle view mode toggle (RGB, Depth, Side-by-Side)."""
        mode_map = {
            "RGB View": "rgb",
            "Depth View": "depth",
            "Side-by-Side": "side_by_side",
        }
        self.pipeline.set_view_mode(mode_map.get(mode, "rgb"))
        self._fit_canvas()

    def _on_crosshair_toggle(self):
        """Toggle physical alignment crosshair."""
        self.pipeline.set_crosshair(bool(self.crosshair_switch.get()))

    def _on_snapshot_clicked(self):
        """Save a snapshot of the current commissioning frame to disk."""
        if self._last_frame_rgb is None:
            messagebox.showinfo("Snapshot", "No video frame available to save.")
            return

        os.makedirs("log/snapshots", exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = f"log/snapshots/snapshot_{ts}.png"
        img = Image.fromarray(self._last_frame_rgb)
        img.save(out_path)
        restore_sudo_owner("log/snapshots", out_path)
        logger.info(f"Commissioning snapshot saved: {out_path}")
        messagebox.showinfo("Snapshot Saved", f"Saved snapshot to:\n{out_path}")

    def _on_pause_clicked(self):
        """Toggle pipeline pause state with audit event."""
        if self.pipeline.is_paused():
            self.pipeline.resume()
        else:
            self.pipeline.pause()

    def _on_reset_clicked(self):
        """
        Request user confirmation before resetting counters and emitting audit record.
        """
        confirmed = messagebox.askyesno(
            "Confirm Counter Reset",
            "Are you sure you want to reset all counts to 0?\n\n"
            "This action is recorded in the permanent audit log (JSONL).",
            icon="warning"
        )
        if confirmed:
            self.pipeline.reset_counters("manual_commissioning_reset")
            self._dismiss_alert()
            self.lbl_count_in.configure(text="0")
            self.lbl_count_out.configure(text="0")
            self.lbl_count_occ.configure(text="0")
            self._append_alert({"type": "COUNTER_RESET", "gate": "all", "details": "Reset confirmed by operator"})

    def _on_clear_alerts(self):
        """Clear local alert display textbox."""
        self.alerts_box.configure(state="normal")
        self.alerts_box.delete("1.0", "end")
        self.alerts_box.insert("end", "[Log cleared by operator]\n")
        self.alerts_box.configure(state="disabled")

    # =========================================================================
    # Tab 2: Face Looking / ICAO (Hikvision RTSP)
    # =========================================================================

    def _build_face_tab(self, parent):
        """Construct the Hikvision Face Looking & ICAO capture tab."""
        parent.grid_columnconfigure(0, weight=3)
        parent.grid_columnconfigure(1, weight=2)
        parent.grid_rowconfigure(0, weight=1)

        # Left: Hikvision Live Feed
        left = ctk.CTkFrame(parent, corner_radius=10)
        left.grid(row=0, column=0, padx=(10, 8), pady=10, sticky="nsew")
        left.grid_rowconfigure(1, weight=1)
        left.grid_columnconfigure(0, weight=1)

        hdr = ctk.CTkFrame(left, fg_color="transparent")
        hdr.grid(row=0, column=0, padx=15, pady=(12, 6), sticky="ew")
        ctk.CTkLabel(
            hdr, text="HIKVISION FACE LOOKING (RTSP)",
            font=ctk.CTkFont(size=14, weight="bold"), text_color="#94a3b8",
        ).pack(side="left")

        self.lbl_face_fps = ctk.CTkLabel(
            hdr, text=" 0.0 FPS | 0 ms", width=150,
            font=ctk.CTkFont(family="Menlo", size=12, weight="bold"),
            fg_color="#1e293b", corner_radius=6, padx=8, pady=2,
        )
        self.lbl_face_fps.pack(side="right")

        self.btn_face_stop = ctk.CTkButton(
            hdr, text="Stop", width=80, height=28,
            command=self._on_face_stop, fg_color="#dc2626", hover_color="#b91c1c",
        )
        self.btn_face_stop.pack(side="right", padx=(0, 8))

        self.btn_face_start = ctk.CTkButton(
            hdr, text="Start", width=80, height=28,
            command=self._on_face_start, fg_color="#16a34a", hover_color="#15803d",
        )
        self.btn_face_start.pack(side="right", padx=(0, 6))

        face_box = ctk.CTkFrame(left, fg_color="#090d16", corner_radius=8)
        face_box.grid(row=1, column=0, padx=15, pady=(6, 15), sticky="nsew")
        self.face_canvas = tk.Canvas(
            face_box, width=640, height=480, bg="#090d16", highlightthickness=0,
        )
        self.face_canvas.place(relx=0.5, rely=0.5, anchor="center")

        # Right: Face Tracking & ICAO Controls
        right = ctk.CTkFrame(parent, corner_radius=10)
        right.grid(row=0, column=1, padx=(8, 10), pady=10, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(3, weight=1)

        status_card = ctk.CTkFrame(right, fg_color="#131c2e", corner_radius=8)
        status_card.grid(row=0, column=0, padx=15, pady=(15, 8), sticky="ew")
        status_card.grid_columnconfigure(1, weight=1)

        self.lbl_face_status = ctk.CTkLabel(
            status_card, text="● CONNECTING...",
            font=ctk.CTkFont(size=13, weight="bold"), text_color="#38bdf8", padx=12, pady=8,
        )
        self.lbl_face_status.grid(row=0, column=0, sticky="w")

        self.lbl_face_backend = ctk.CTkLabel(
            status_card, text=f"Detector: {self.face_worker._detector.backend}",
            font=ctk.CTkFont(size=11), text_color="#94a3b8", padx=12, pady=8,
        )
        self.lbl_face_backend.grid(row=0, column=1, sticky="e")

        count_card = ctk.CTkFrame(right, fg_color="#1e293b", corner_radius=8)
        count_card.grid(row=1, column=0, padx=15, pady=8, sticky="ew")
        ctk.CTkLabel(
            count_card, text="TRACKED FACES",
            font=ctk.CTkFont(size=12, weight="bold"), text_color="#94a3b8",
        ).pack(pady=(10, 2))
        self.lbl_face_count = ctk.CTkLabel(
            count_card, text="0",
            font=ctk.CTkFont(size=38, weight="bold"), text_color="#34d399",
        )
        self.lbl_face_count.pack(pady=(0, 10))

        ctrl_card = ctk.CTkFrame(right, fg_color="#131c2e", corner_radius=8)
        ctrl_card.grid(row=2, column=0, padx=15, pady=8, sticky="ew")
        self.face_save_switch = ctk.CTkSwitch(
            ctrl_card, text="Save new faces automatically",
            command=self._on_face_save_toggle,
        )
        self.face_save_switch.pack(anchor="w", padx=15, pady=(12, 8))

        self.btn_icao_capture = ctk.CTkButton(
            ctrl_card, text="Capture & Check ICAO Photo", height=36,
            command=self._on_face_icao_capture, fg_color="#2563eb", hover_color="#1d4ed8",
        )
        self.btn_icao_capture.pack(fill="x", padx=15, pady=(4, 12))

        icao_card = ctk.CTkFrame(right, fg_color="#131c2e", corner_radius=8)
        icao_card.grid(row=3, column=0, padx=15, pady=(8, 15), sticky="nsew")
        icao_card.grid_rowconfigure(1, weight=1)
        icao_card.grid_columnconfigure(0, weight=1)

        self.lbl_icao_result = ctk.CTkLabel(
            icao_card, text="ICAO: No capture yet",
            font=ctk.CTkFont(size=13, weight="bold"), text_color="#94a3b8",
        )
        self.lbl_icao_result.grid(row=0, column=0, padx=12, pady=(10, 4), sticky="w")

        self.lbl_icao_preview = ctk.CTkLabel(icao_card, text="", fg_color="#090d16", corner_radius=6)
        self.lbl_icao_preview.grid(row=1, column=0, padx=12, pady=(4, 12), sticky="nsew")

    def _poll_face_tab(self):
        """Update Hikvision Face Looking canvas and stats from FaceCamWorker."""
        try:
            rgb = self.face_worker.frame_queue.get_nowait()
            img = Image.fromarray(rgb)
            cw = max(1, self.face_canvas.winfo_width())
            ch = max(1, self.face_canvas.winfo_height())
            if cw > 10 and ch > 10:
                img.thumbnail((cw, ch), Image.Resampling.BILINEAR)
            self._face_photo_image = ImageTk.PhotoImage(image=img)
            if self._face_canvas_image_id is None:
                self._face_canvas_image_id = self.face_canvas.create_image(
                    cw // 2 if cw > 10 else 320,
                    ch // 2 if ch > 10 else 240,
                    image=self._face_photo_image,
                    anchor="center",
                )
            else:
                self.face_canvas.coords(
                    self._face_canvas_image_id,
                    cw // 2 if cw > 10 else 320,
                    ch // 2 if ch > 10 else 240,
                )
                self.face_canvas.itemconfig(self._face_canvas_image_id, image=self._face_photo_image)
        except queue.Empty:
            pass

        try:
            st = self.face_worker.stats_queue.get_nowait()
            self.lbl_face_count.configure(text=str(st.get("faces", 0)))
            self.lbl_face_fps.configure(text=f"{st.get('fps', 0.0):4.1f} FPS | {st.get('latency_ms', 0.0):3.0f} ms")
            status = st.get("status", "")
            color = "#ef4444" if status.startswith("Error") else "#34d399" if "Live" in status else "#38bdf8"
            self.lbl_face_status.configure(text=f"● {status.upper()}", text_color=color)
        except queue.Empty:
            pass

    def _on_face_start(self):
        self.face_worker.start()
        self.lbl_face_status.configure(text="● CONNECTING...", text_color="#38bdf8")

    def _on_face_stop(self):
        self.face_worker.stop()
        self.lbl_face_status.configure(text="● STOPPED", text_color="#94a3b8")

    def _on_face_save_toggle(self):
        self.face_worker.set_save_on_change(bool(self.face_save_switch.get()))

    def _on_face_icao_capture(self):
        res = self.face_worker.capture_icao()
        if res is None:
            self.lbl_icao_result.configure(text="ICAO: No face currently tracked", text_color="#f59e0b")
            return
        color = "#34d399" if res.passed else "#f87171"
        self.lbl_icao_result.configure(text=f"ICAO: {res.summary}", text_color=color)
        if res.crop_bgr is not None:
            rgb = cv2.cvtColor(res.crop_bgr, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            img.thumbnail((220, 220), Image.Resampling.BILINEAR)
            self._icao_photo_image = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
            self.lbl_icao_preview.configure(image=self._icao_photo_image, text="")

    # =========================================================================
    # Clean Hardware Shutdown (WM_DELETE_WINDOW)
    # =========================================================================

    def on_closing(self):
        """
        Close gracefully: ask the pipeline to stop, let its worker thread finish the
        current frame and release the camera itself (no locked USB handle), keep the
        window responsive while waiting, then tear down Tk without stray callbacks.
        """
        if self._is_closing:
            return
        self._is_closing = True
        logger.info("Closing application: releasing sensor hardware...")

        # Stop polling and any pending slider debounce
        for after_id in (getattr(self, "_poll_after_id", None), self._conf_pending):
            if after_id:
                try:
                    self.after_cancel(after_id)
                except (tk.TclError, ValueError):
                    pass

        try:
            self.status_pill.configure(text="● CLOSING...", text_color="#ef4444")
        except tk.TclError:
            pass

        self.pipeline.stop()
        self.face_worker.stop()
        self._wait_for_worker(time.monotonic() + 5.0)

    def _wait_for_worker(self, deadline):
        """Poll (without blocking the UI) until the pipeline thread has exited."""
        if self.worker_thread.is_alive() and time.monotonic() < deadline:
            self.after(50, lambda: self._wait_for_worker(deadline))
            return
        if self.worker_thread.is_alive():
            logger.warning("Pipeline did not stop within 5 s; closing anyway.")
        else:
            self.pipeline.close()  # no-op if the worker already cleaned up
        self._destroy_quietly()

    def _destroy_quietly(self):
        """Cancel every pending Tk 'after' callback (ours and CustomTkinter's), then destroy."""
        try:
            for after_id in self.tk.splitlist(self.tk.call("after", "info")):
                try:
                    self.after_cancel(after_id)
                except (tk.TclError, ValueError):
                    pass
        except tk.TclError:
            pass
        try:
            self.quit()
            self.destroy()
        except tk.TclError:
            pass
        logger.info("Application shutdown complete.")
