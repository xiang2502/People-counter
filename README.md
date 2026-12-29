# People Counter E-Gates

Overhead people counting and anti-tailgating system for e-gates using **YOLOX-S** (head detection, `kepala_version3.pth`) + **ByteTrack** (multi-object tracker) + **Orbbec Femto Bolt** depth camera (depth filtering & privacy).

Includes a **CustomTkinter Commissioning GUI** (live view, ROI drawing, counter cards, anomaly stream) and a low-overhead **Headless Production Mode** (`--no-gui`).

---

## Features

- **YOLOX Head Detection**: YOLOX-S, single class (head), trained for overhead e-gate footage
- **Depth Filtering**: height-from-floor check rejects bags, trolleys, luggage and carts
- **Floor Calibration**: one click measures camera height and tilt from the depth image (Calibration tab)
- **Depth Analysis**: the depth camera checks the gate independently of YOLOX: objects left in the ROI
  (chair, bag), people the camera missed, and tailgating measured in real millimetres
- **Apple GPU**: YOLOX runs on the Mac GPU (MPS) automatically (`detector.device: auto`)
- **Parallax Correction**: people are counted at the floor point below their head, not where the head appears in the cone-shaped view
- **YOLOX + Depth Fusion**: depth head peaks confirmed by YOLOX are what ByteTrack follows, so a
  flickering YOLOX box or one box around two people no longer loses or merges people
- **ByteTrack Tracking with ID locking**: IDs survive missed frames, low frame rates and people
  passing close to each other
- **Bidirectional Counting**: IN / OUT by which side of the line a person is on, with a dead band
  (standing on the line never counts) and a warning when the line is drawn along the walking path
- **RGB + Depth Recording**: **Record** the live camera and replay it later with real depth
- **Hand-drawn ROI**: draw the gate ROI (4-point or drag) and counting line on the live view; saved to `etc/zones.json` and remembered between runs
- **ROI Filtering**: detections outside the drawn ROI are ignored
- **Zone Occupancy**: live count of people inside the ROI
- **Security Anomaly Detection**: tailgating, wrong-direction walking and loitering alerts, shown on the
  GUI dashboard as an auto-dismissing banner (never drawn into the live video)
- **Commissioning GUI**: live viewer, alignment crosshair, snapshots, audit-logged pause/reset,
  live detection-confidence slider
- **CPU / GPU / RAM meters**: usage of the computer on the Monitor tab, refreshed every second
- **Headless Production Mode**: service mode for cabinet/ceiling deployment (`--no-gui`)
- **Video Replay**: **Add Video** in the GUI or `--source`; plays files/folders through the full pipeline with a per-clip summary
- **Tests + pre-commit hook**: the test suite runs before every commit

---

## Quick Start (macOS, Apple Silicon)

macOS 26 / M-series with Python 3.9. The camera is an **Orbbec Femto Bolt** on a USB 3 port.
For Linux see [Windows / Linux](#windows--linux).

### 1. Environment

```bash
git clone https://github.com/FareedJapar/People_counter_e_gates.git
cd People_counter_e_gates

conda create -n yolox_fix python=3.9 -y
conda activate yolox_fix

pip install -r requirements.txt        # torch, torchvision, opencv, customtkinter, pyorbbecsdk2, ...
pip install -r requirements-dev.txt    # pytest
```

> `torch` and `torchvision` must be matching versions. A mismatch shows up as
> `Couldn't load custom C++ ops` when the detector runs NMS.

### 2. Weights

Copy the trained weights into `weights/` (they are gitignored):

```
weights/kepala_version3.pth
```

See [weights/README.md](weights/README.md).

### 3. Camera (Orbbec SDK v2)

`pip install pyorbbecsdk2` (already in `requirements.txt`) bundles the native Orbbec SDK
(`libOrbbecSDK 2.9.3`), so **nothing needs to be copied from the SDK download folder**.

On macOS the camera must be opened as **root**, otherwise you get
`uvc_open failed ... Return Code: -3`. `sudo` resets `PATH`, so always pass the full path of the
environment's Python:

```bash
sudo "$(which python)" tools/demo_depth.py     # check depth + color streams
```

### 4. Run

```bash
# Commissioning GUI (live view, ROI drawing, counters)
sudo "$(which python)" main.py

# Headless production mode
sudo "$(which python)" main.py --no-gui
sudo "$(which python)" main.py --no-gui --no-window   # no OpenCV debug window

# Replay a video instead of the camera (no sudo needed), see "Video Replay" below
python main.py --source path/to/video.mp4
```

Files the app creates while running under `sudo` (zones, logs, snapshots) are handed back to
your user automatically.

### Windows / Linux

Same steps without `sudo`. On Windows install the Orbbec camera driver from
[developer.orbbec.com](https://developer.orbbec.com/) first. On Linux install the udev rules
shipped with the Orbbec SDK once, so the camera is accessible without root:

```bash
RULES=$(python -c "import importlib.util as u, os; print(os.path.dirname(u.find_spec('pyorbbecsdk').origin))")/shared/99-obsensor-libusb.rules
sudo cp "$RULES" /etc/udev/rules.d/
sudo udevadm control --reload && sudo udevadm trigger
```

---

## Video Replay

Run recorded videos through the full pipeline (detector, ROI, tracker, counter, anomalies)
to test the model and the zones without the camera.

### From the GUI

Click **Add Video** (top of the live view) and pick one or more videos. The dialog opens in
`tests/test_clips/` or `tools/` if they contain videos. The app switches to the video at once:

- counters are reset (audit-logged) so the counts belong to the video
- the status bar shows progress, e.g. `● REPLAY 812/3974 (20%)`
- the depth height filter is switched off (video has no real depth)
- each video plays once; at the end the status shows `● REPLAY FINISHED` and the
  alert log lists IN / OUT per clip and the totals

**Live Camera** switches back to the Orbbec camera. If the camera cannot be opened at start-up
(for example when not running with `sudo`), the GUI stays open with
`● SOURCE UNAVAILABLE: click Add Video`.

### From the command line

```bash
python main.py --source tools/webcam_recording.mp4           # GUI, replay one video
python main.py --source tests/test_clips/ --no-gui           # every video in a folder, headless
python main.py --source clip.mp4 --loop                      # loop instead of stopping
```

Headless replay exits when the videos end and prints a summary.

### Replay logs and summary

Replay results never mix with production logs. Each replay writes to its own folder:

```
log/replay/<YYYYmmdd_HHMMSS>_<video name>/
  counts.csv        IN / OUT crossings
  events/*.jsonl    audit + anomaly events
  summary.json      per-clip and total IN / OUT / NET, anomaly counts
```

Compare `summary.json` with a manual count to measure accuracy.

> Replay processes **every frame**, so it runs at the detector's speed, not the video's.
> On a MacBook Air CPU a 20 fps clip plays at roughly 3–7 fps.

Video files (`*.mp4`, `*.avi`, `*.mov`, ...) are gitignored; keep them local.

## Floor Calibration & Parallax Correction

### Why

The camera sees a cone. A head is much closer to the lens than the floor, so away from the
image centre a head appears shifted **outward** from where the person stands. At a 2.8 m mount,
a 1.7 m head near the image edge is about 1 m from the floor point under the same pixel, and the
error differs for tall and short people. The ROI and counting line are drawn on the floor, so
without correction people near the edges are counted or filtered at the wrong place.

A single homography or offset multiplier cannot fix this (heads are not on one plane). Instead,
each head is mapped to the floor point directly below it using the depth camera and a one-time
floor calibration.

| What | Calibration needed? |
|---|---|
| Lens intrinsics (focal length, centre) | No: factory values read from the Orbbec SDK |
| Depth-to-color alignment | No: done by the SDK with factory calibration |
| Floor plane (camera height + tilt) | **Yes, once per installation**, one click, see below |

### How to calibrate (Calibration tab)

1. Start the GUI with the live camera (`sudo "$(which python)" main.py` on macOS).
2. Clear the gate: no people, bags or trolleys in view.
3. Open the **Calibration** tab and click **Calibrate Floor**. It captures ~30 depth frames (about 2 s)
   and fits the floor plane.
4. Check the result (camera height, tilt, floor fit, noise; warnings if the camera is very tilted or
   the view was not clear) and click **Apply & Save**. It is stored in `etc/calibration.json`
   and loaded on every start.
5. Optional: turn on **Click the video to measure height**, put something of known height in view
   and click its top. The floor should read about 0 mm.

Recalibrate after moving or re-angling the camera. **Remove Calibration** turns correction off
(the file is kept as `calibration.json.bak`).

### What changes once calibrated

- **Heights** are measured above the real (possibly tilted) floor, so the depth filter is correct
  everywhere in the image. The measured camera height replaces `sensor.floor_distance_mm`.
- **Parallax correction** (switch in the tab, on by default): each head is mapped to its floor point
  using its measured height; the ROI filter, tracker, counting line and loitering use that point.
  The live view shows the head box plus a yellow line to a yellow marker at the floor point.
- **Default head height** (slider, 1600 mm): used when a head has no depth reading (e.g. black hair)
  and for video replay, which has no depth.

Tip: even without calibration, a counting line through the **image centre** (use Center Crosshair)
has no parallax: heads cross it at the same moment their feet do.

## Depth Analysis

YOLOX only sees heads in the color image. Depth analysis uses the depth camera to check what is
physically in the gate and cross-checks it with the YOLOX tracks.

**Setup:** run **Calibrate Floor** (Calibration tab) with the gate empty. Besides the floor plane it
records the empty gate's depth (`etc/background_depth.npz`), so fixed structures such as cabinets
and turnstiles are ignored. Recalibrate if the gate furniture changes.

Every live frame, anything at least `min_object_height_mm` (15 cm) closer than the empty gate inside
the ROI is grouped into blobs with a real height and footprint, and height peaks between the depth
filter's head heights (1.2-2.1 m) are counted as people:

| Alert | When |
|---|---|
| **OBJECT IN GATE** | A blob with no person in it stays for `object_alert_seconds` (3 s), e.g. a chair or a bag left behind |
| **EXTRA PERSON** | Depth sees more people than YOLOX detected (e.g. two people, one detection) |
| **TAILGATING** (depth) | Only with `anomaly.tailgating.mode: distance`: two heads closer than `min_separation_mm`, measured in mm by depth. The default `occupancy` mode alerts on 2+ people in the gate instead (see Alerts) |

Each condition must hold for `confirm_frames` (5) frames and alerts once until it clears. Alerts
appear on the dashboard banner. **Depth View** shows what depth analysis sees: magenta outline =
object (with its height), green circle = person also detected by the camera, red circle = person
only depth saw. The Calibration tab shows live counts and has an on/off switch.

**Head check** (`validate_heads`): a height peak only counts as a person if it looks like a head
seen from above, so stretched arms, raised hands and backpacks do not raise EXTRA PERSON or
TAILGATING:

| Check | A head | Rejected as |
|---|---|---|
| Cap (top 6 cm) shape | Round, 11-26 cm wide, at most 33 cm long | `thin` (hand, arm), `long` (stretched arm), `wide` (backpack, box) |
| Edge | Height drops 8 cm or more within 17 cm in at least 7 of 8 directions | `no edge` (level arm, bag against the back) |
| Shoulders | Something 10-60 cm lower around the point below the head (parallax corrected) | `no shoulders` (hand held out over the floor) |
| Dip to a taller head | Between two people the height dips to shoulder level | `attached` (tall backpack above the shoulders) |

Rejected peaks are drawn in the Depth View as a grey × with the reason. A child carried on the
shoulders or in the arms still counts as an extra person.

Depth analysis needs the live camera: video replay has no real depth, so it is inactive there.

## Alerts

Wrong-direction, tailgating and loitering alerts appear on the **Monitor** tab, under the
IN / OUT / Occupancy cards, in plain language, for example:

> ⚠ **WRONG DIRECTION**: Person walked OUT at gate_01 (only IN allowed), track 12
> ⚠ **TAILGATING**: 2 people in the gate at gate_01

**Tailgating = 2 or more people in the gate ROI at once** (`anomaly.tailgating.mode: occupancy`,
the default). No distances are measured: the gate is for one person, so a second person inside
the ROI is the alert. The count must hold for `confirm_frames` (3) frames, so a one-frame glitch
does not alert. It alerts once per episode, again if a third person joins, and re-arms when the
gate is back to one person. `mode: distance` restores the older checks (crossings close in time,
heads closer than `min_separation_mm`).

This relies on one box per person, which the detector and tracker now make sure of:

- **YOLOX duplicates**: a box mostly inside (or around) a more confident box is the same person
  (`detector.containment_threshold`, 0.6). In gate recordings YOLOX added a whole-lane ghost box
  and a leg box at the image edge next to the real one in 6-8% of frames; NMS kept them because
  their overlap (IoU) is low
- **One detection per head** after fusion (`fusion.duplicate_mm`, 22 cm)
- **Ghost tracks**: when a person gets a new ID, the old lost track no longer coasts beside them
  (`tracking.ghost_px`, 60 px), which looked like a second person
- the tracker's depth height gate only uses heights depth measured on a head, so a person
  entering at the edge of the depth view (head partly visible) keeps one ID

On the two gate recordings (one person walking through 6 times each) this gives 6 IDs per
recording, one per pass, and no frame with two people.

- The banner clears itself after `gui.alert_display_seconds` (5 s); click an alert to dismiss it sooner.
- Repeats while it is showing are counted (`×2`, `×3`).
- Every alert is also written to the alert log below and to the JSONL audit log.
- Nothing is drawn on the live video. (The headless `--no-gui` debug window still shows alert
  text, since it has no dashboard.)

## Detection Flow: YOLOX + Depth → ByteTrack

```
Depth frame ──► head peaks + head check ──┐
                (real mm, see Depth Analysis) ├──► fusion ──► ByteTrack ──► IN/OUT + occupancy
RGB frame ────► YOLOX heads ──────────────┘   (src/fusion.py)
```

Overhead depth separates people well and does not care about light; YOLOX confirms a peak is a
person. `src/fusion.py` turns both into one detection per person, scored by how much to trust it:

| Depth head | YOLOX box | Score | Meaning |
|---|---|---|---|
| ✅ | ✅ | ≥ 0.9 | Surely a person: starts and keeps tracks |
| ✅ | ❌ | just below the confidence slider | YOLOX flickered: keeps an existing track alive; after `depth_confirm_frames` (5) in a row it may start one |
| ❌ | ✅ | YOLOX's score | Placed on the top of what depth sees in the box, at that height (a head cut off at the edge of the depth view, or a low camera where the box covers the body); kept when depth sees something there or cannot tell (dark hair returns no depth); **dropped** when depth sees only the empty gate (kiosk, poster) |

Placing YOLOX-only boxes on the head matters: in a gate recording a person entering at the edge
was first YOLOX-only (box height = shoulders, ~1.3 m), then depth found the head (1.7 m); the
tracker's height gate refused to join them, a new ID started right at the line and nobody was
counted. With the box on the head, both recordings count every pass.

When one YOLOX box covers two people, it confirms one depth head and the other continues as a
depth head, so both keep their own track. Every detection is handed to ByteTrack as a box of the
same real size (`head_box_mm`, 25 cm) centred on the head, so the tracker's gates mean the same
distance everywhere in the view.

Fusion runs on the live camera and on RGB + depth recordings once **Calibrate Floor** has captured
the empty gate. Otherwise (plain video, no calibration) tracking uses YOLOX alone; the status bar
shows which (`YOLOX + depth` / `YOLOX only (reason)`).

On synthetic scenes the tests show the difference: when YOLOX sees a walking head in only 1 of 7
frames, YOLOX alone loses the person at the line (0 counted) and fusion counts them; when YOLOX
draws one box around two people while they cross, YOLOX alone makes 3 IDs and counts 1, fusion
keeps 2 IDs and counts 2.

## RGB + Depth Recording

Plain videos have no depth, so fusion and depth analysis cannot be tested on them. Record the
real gate instead:

1. Live camera, **Calibrate Floor** done (so the recording carries the empty-gate depth)
2. Click **● Record** (bottom bar, next to Capture Snapshot; or start with `main.py --record`); click **■ Stop** to save
3. Replay: **Add Video** → pick `recordings/rec_.../color.mp4` (or `--source recordings/rec_...`,
   or `--source recordings/` for all of them)

A recording is a folder with `color.mp4`, lossless 16-bit depth PNGs (`depth/`), `meta.json`
(intrinsics, timestamps) and copies of the calibration and empty-gate depth in use. Replay returns
the real depth, so fusion, depth analysis and alerts run as on the camera. If no calibration is
loaded, the recording's own is used (in memory only). About 150-250 KB per frame.

## Tracking (ID locking)

Overhead head detections flicker: on the test video the median detection score is 0.37, so boxes
drop above and below the 0.45 threshold from frame to frame. Plain IoU tracking then loses people
and hands out new IDs. The tracker therefore:

- receives boxes down to `tracking.low_thresh` (0.25). Boxes at or above the **Detection
  Confidence** slider start and confirm tracks; weaker boxes only keep existing tracks alive
  (ByteTrack's second stage). With fusion, YOLOX boxes down to `fusion.yolox_min_conf` (0.1) can
  still confirm a depth head
- forgets a lost track after `track_buffer` (10) frames and only matches boxes overlapping at least
  30% (`match_thresh` 0.7), so a new person stepping where someone just left gets a new ID
  (earlier, more aggressive settings handed the old ID over, and that person was never counted)
- falls back from box overlap to **centre distance** (half a box diagonal, growing while a track is
  lost) so a head that moved far between frames keeps its ID, but never jumps across the image
- uses **depth height**: two boxes more than 25 cm apart in height are never the same person
- **coasts** a track for a few frames when its detection is missed: the ID stays on screen (grey box)
  at the predicted spot; nothing is counted from predicted positions
- gives new tracks a few frames to be confirmed instead of one

On the test video (ROI applied), at the live camera's ~7 processed frames/s this went from 13 IDs
with a median track of 10 frames to 7 IDs with a median of 79 frames, with no teleports.
Tracking cannot recover people YOLOX never detects; depth analysis reports those as EXTRA PERSON.

## IN / OUT Counting

Each track has a **side** of the counting line. A count happens when a track settles on the other
side:

- within `line_dead_band_px` (20 px) of the line nothing changes: standing on the line or box
  jitter never counts
- the new side must hold for `settle_frames` (2) frames in a row
- IN or OUT follows from the side reached (the IN side is set by `direction_in`), not from one
  frame's movement, so the line can be at any angle
- **hand-over**: when a track is lost at the line and a new one appears just past it (within
  `handover_frames` / `handover_px`), the new track takes over and the crossing counts, so an ID
  change right at the line no longer loses the count
- the same person can go IN and later OUT; `count_cooldown_frames` (10) stops a step over the line
  and straight back from counting twice
- coasting tracks (predicted positions) never count; passing beyond the ends of the line does not
  count

**Draw the line across the lane, in the middle of the area where people are tracked**: a person
must be seen on both sides of it. The dashboard shows **CHECK COUNTING LINE** when

- most people walk along the line instead of across it, or
- most people are only tracked on one side of it: lost just before it, or first seen just after
  it. A line at the kiosk / gate entrance does this, because people disappear into the gate
  passage. On the test video such a line counted 0 people; the same tracks with the line in the
  middle of the taped square counted 17 IN and 20 OUT.

The IN/OUT line is compared with each person's **floor position** (the yellow marker when parallax
correction is on), not the head, so place it relative to where people stand.

## Detection Confidence

The **Detection Confidence** slider in the GUI (right panel, under Pause / Reset) changes the
detector threshold live, on camera or video. Lower values catch more heads but add false
detections; higher values are stricter. Each change is written to the audit log
(`CONF_THRESHOLD_CHANGED`).

**Save as Default** writes the value to `detector.conf_threshold` in `etc/config.json`
(only that value; the file's formatting is kept), so it is used on the next start.

Tip: tune it with **Add Video** on a recorded clip, then compare `summary.json` with a manual count.

## Drawing the ROI and Counting Line

Zones are drawn by hand on a live frame and saved to `etc/zones.json`. The saved zones are
loaded again on the next start, so you only adjust what changed.

### In the commissioning GUI

Use the **ROI** bar under the live view:

| Button | Action |
|---|---|
| **4-Point ROI** | Click 4 corners on the video; the ROI closes automatically |
| **Drag ROI** | Press, drag and release to draw a rectangle |
| **Clear ROI** | Remove the ROI (the counting line is kept) |
| **Draw Line** | Click 2 points for the counting line |
| **Direction** | Cycle the IN direction (arrow shows which way counts as IN) |
| **Save** | Write `etc/zones.json`; counting switches to the new zones immediately, counts are kept |
| **Cancel** | Discard the edit |

While editing, drag any point to adjust it, and right-click (or Control-click) a corner to delete it.
The view switches to RGB and the old zones are hidden until you Save or Cancel.
Every save is recorded in the alert log and the JSONL audit log (`ZONES_UPDATED`).

### Standalone editor

For setting up zones without the GUI (same buttons, OpenCV window):

```bash
sudo "$(which python)" tools/define_zones.py          # frame from the camera
python tools/define_zones.py --source video.mp4       # frame from a video
python tools/define_zones.py --image frame.png        # frame from an image
python tools/define_zones.py --gate-id gate_02        # edit another gate
python main.py --draw-zones                           # draw/edit, then start counting
```

Keyboard shortcuts: `4` 4-point ROI, `G` drag ROI, `C` clear ROI, `L` line, `D` direction,
`U` undo, `R` revert to saved, `S` save, `Q` quit.

### zones.json format

```json
{
  "gate_01": {
    "frame_size": [640, 480],
    "counting_line": { "start": [120, 240], "end": [520, 240], "direction_in": "top_to_bottom" },
    "roi_zone": { "polygon": [[80, 60], [560, 60], [560, 420], [80, 420]], "max_occupancy": 2 }
  }
}
```

Coordinates are camera-frame pixels. `frame_size` records the resolution the zones were drawn on;
if the camera resolution changes, points are rescaled when the editor loads them.
Saving one gate keeps the other gates in the file.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          MAIN PROCESS (main.py)                             │
│                                                                             │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                    PIPELINE WORKER THREAD                             │  │
│  │                                                                       │  │
│  │  Femto Bolt   ──▶ YOLOX-S + depth heads ──▶ fusion ──▶ ROI filter     │  │
│  │  (depth aligned     (head check)                         │            │  │
│  │   to color)                          ByteTrack (2-stage) ◀┘            │  │
│  │                                            │                          │  │
│  │                                            ▼                          │  │
│  │  CSV & JSONL Event Logs ◀────────── Counter & Anomaly Detector        │  │
│  │  (IN/OUT, PAUSE, RESET, ZONES_UPDATED, TAILGATING, ...)               │  │
│  │                                  │                                    │  │
│  │       ┌──────────────────────────┴──────────────────────────┐         │  │
│  │       ▼ (Queue maxsize=1, drop old)                         ▼         │  │
│  │   Frame Queue (pre-resized to the viewer)        Stats & Alert Queue  │  │
│  └───────┬─────────────────────────────────────────────────────┬─────────┘  │
│          ▼                                                     ▼            │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │             COMMISSIONING GUI THREAD (CustomTkinter, ~15 FPS)         │  │
│  │                                                                       │  │
│  │  - Live viewport scaled to fit (RGB / Depth / Side-by-Side)           │  │
│  │  - ROI bar: draw ROI + counting line; Save hands new zones to the     │  │
│  │    pipeline (applied on the next frame, counts kept)                  │  │
│  │  - Stat cards (IN / OUT / Occupancy / FPS / latency)                  │  │
│  │  - Crosshair, snapshot, audit-logged Pause/Resume and Reset           │  │
│  │  - Crash-isolated polling; clean camera release on window close       │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
main.py                 Entry point (GUI / headless, --source, --loop, --draw-zones, --record)
etc/
  config.json           Master configuration
  config.schema.json    JSON Schema documentation
  zones.json            Hand-drawn counting line & ROI polygon (per gate)
  calibration.json      Floor plane + lens intrinsics (created by the Calibration tab)
  .env.example          Environment overrides template
src/
  live_feed.py          Reads and shows the live camera on its own thread (smooth GUI video)
  sensor.py             Orbbec Femto Bolt driver (SDK v2) + FileSensor video/playlist replay
  yolox_detector.py     YOLOX head detection + depth height filter
  tracker.py            ByteTrack multi-object tracker
  counter.py            IN/OUT line counter + zone occupancy
  anomaly.py            Tailgating, wrong-direction, loitering
  pipeline.py           Main processing loop (ROI filter, live zone updates)
  gui.py                CustomTkinter commissioning GUI (incl. ROI bar)
  zone_editor.py        ROI / line editing logic + zones.json load/save
  calibration.py        Floor plane fit (RANSAC), height map, head -> floor point
  depth_analysis.py     Empty-gate background, objects and people seen by depth
  fusion.py             YOLOX + depth heads -> one scored detection per person
  recorder.py           RGB + depth recording of the live camera
  config_loader.py      JSON config loader + env overrides
  system_monitor.py     CPU / GPU / RAM usage for the GUI
  utils.py              Drawing, logging, file-ownership helpers
model/
  yolox_voc_s.py        YOLOX-S experiment, 1 class (matches kepala_version3.pth)
weights/                Model weights (.pth, gitignored)
tools/
  define_zones.py       Standalone ROI / counting line editor
  demo_depth.py         Camera check (depth + color)
  benchmark.py          Throughput benchmark
tests/                  pytest suite
.githooks/pre-commit    Runs the tests before every commit
log/                    Runtime logs (CSV, JSONL, app.log, snapshots)
recordings/             RGB + depth recordings (gitignored)
yolox/                  Core YOLOX modules (from Megvii-BaseDetection/YOLOX)
LICENSE_YOLOX.txt       Apache 2.0 license for YOLOX modules
```

---

## Configuration Reference (`etc/config.json`)

All configuration is stored in `etc/config.json` and documented by `etc/config.schema.json`.

| Section | Key | Type | Description |
|---------|-----|------|-------------|
| `sensor` | `type` | string | `orbbec_femto_bolt` (camera) or `file` (video replay) |
| `sensor` | `source` | string | Replay video file or folder (set by `--source`) |
| `sensor` | `loop` | boolean | Replay: loop instead of stopping at the end (`--loop`, default `false`) |
| `sensor` | `depth_resolution` / `color_resolution` | [w, h] | Requested stream size; camera default used if unavailable. Femto Bolt: depth 640x576, color 1280x960 |
| `sensor` | `output_resolution` | [w, h] | Size the aligned depth + color frames are scaled to (default 640x480). Zones and pixel thresholds refer to this size |
| `sensor` | `floor_distance_mm` | number | Distance from sensor lens to floor (mm) |
| `detector` | `exp_file` | string | YOLOX experiment (`model/yolox_voc_s.py`) |
| `detector` | `weights` | string | Weights (`weights/kepala_version3.pth`) |
| `detector` | `input_size` | [h, w] | Inference size, multiple of 32 (`[480, 640]` fits 4:3 frames at the trained scale without padding) |
| `detector` | `num_classes` | integer | Must equal `num_classes` in the exp file (`1`) |
| `detector` | `conf_threshold` | number | Confidence threshold (default `0.45`; adjustable live with the GUI slider) |
| `detector` | `device` | string | `auto` (CUDA, then Apple GPU, then CPU), `mps`, `cuda:0` or `cpu` |
| `depth_filter` | `enabled` | boolean | Reject detections outside the head-height range. Set `false` for video replay (replay depth is simulated) |
| `depth_filter` | `min_head_height_mm` / `max_head_height_mm` | number | Accepted head height range (default `1200`–`2100`) |
| `calibration` | `file` | string | Saved floor calibration (`etc/calibration.json`) |
| `calibration` | `ground_correction` | boolean | Count people at their floor point (parallax correction, default `true`) |
| `calibration` | `default_head_height_mm` | number | Head height used without a depth reading / for video (`1600`) |
| `depth_analysis` | `enabled` | boolean | Depth-based object / person checks (default `true`) |
| `depth_analysis` | `min_object_height_mm` | number | How much closer than the empty gate counts as something new (`150`) |
| `depth_analysis` | `min_object_area_cm2` | number | Ignore smaller blobs (`250`) |
| `depth_analysis` | `object_alert_seconds` | number | How long an object must stay before OBJECT IN GATE (`3`) |
| `depth_analysis` | `head_separation_mm` | number | Minimum distance between two depth heads (`250`) |
| `depth_analysis` | `validate_heads` | boolean | Head check: ignore arms, hands and backpacks (`true`) |
| `depth_analysis` | `confirm_frames` | integer | Frames a depth condition must hold before alerting (`5`) |
| `fusion` | `enabled` | boolean | Track depth heads confirmed by YOLOX (`true`) |
| `fusion` | `head_box_mm` | number | Real size of every box given to the tracker (`250`) |
| `fusion` | `depth_confirm_frames` | integer | Frames a depth head without YOLOX must last before it may start a track (`5`) |
| `fusion` | `drop_yolox_on_background` | boolean | Drop YOLOX boxes where depth sees only the empty gate (`true`) |
| `fusion` | `yolox_min_conf` | number | Weakest YOLOX box that can confirm a depth head (`0.1`) |
| `recording` | `dir` | string | Folder for RGB + depth recordings (`recordings`) |
| `tracking` | `track_buffer` | integer | Frames a lost track is kept (default `10`) |
| `tracking` | `match_thresh` | number | Stage 1 IoU match threshold (default `0.7`) |
| `tracking` | `low_thresh` | number | Lowest detection score passed to the tracker (stage 2, default `0.25`) |
| `tracking` | `coast_frames` | integer | ID locking: frames a track keeps its ID on screen when its detection is missed (`5`) |
| `tracking` | `confirm_frames` | integer | ID locking: frames a new track may go unmatched before it is dropped (`3`) |
| `tracking` | `max_center_dist` | number | ID locking: match by centre distance (box diagonals) when boxes don't overlap (`0.5`, `0` = IoU only) |
| `tracking` | `max_center_growth` / `lost_match_frames` | number / integer | How far that gate grows while lost (`0.5`) / after how many lost frames only overlap counts (`5`) |
| `tracking` | `max_height_diff_mm` | number | ID locking: never join boxes whose depth heights differ more (`250`) |
| `counting` | `mode` | string | `bidirectional` or `unidirectional` |
| `counting` | `zones_file` | string | Gate definitions file (`etc/zones.json`) |
| `counting` | `roi_filter` | boolean | Ignore detections whose centre is outside the ROI (default `true`) |
| `counting` | `line_dead_band_px` | number | Positions this close to the line never change a track's side (`20`) |
| `counting` | `settle_frames` | integer | Frames on the new side before a crossing counts (`2`) |
| `counting` | `count_cooldown_frames` | integer | Frames between two counts of the same track (`10`) |
| `anomaly.tailgating` | `mode` | string | `occupancy` (2+ people in the gate = tailgating, default) or `distance` |
| `anomaly.tailgating` | `min_people` / `confirm_frames` | integer | occupancy mode: people count (`2`) held for N frames (`3`) |
| `anomaly.tailgating` | `min_gap_frames` | integer | distance mode: crossings < N frames apart trigger tailgating (default `5`) |
| `anomaly.tailgating` | `min_separation_mm` | number | distance mode: distance threshold between 2 heads (default `400` mm) |
| `detector` | `containment_threshold` | number | Drop a box mostly inside / around a more confident one (`0.6`, `0` = off) |
| `fusion` | `duplicate_mm` | number | Two detections closer than this are one head (`220`) |
| `tracking` | `ghost_px` | number | Remove a lost track this close to a tracked person (`60`) |
| `counting` | `handover_frames` / `handover_px` | integer / number | A new track appearing past the line within N frames (`15`) and P px (`150`) of a track lost at the line takes it over and the crossing counts |
| `anomaly.loitering` | `max_dwell_seconds` | number | Seconds inside the ROI before a loitering alert (`30`) |
| `gui` | `enabled` | boolean | Launch the GUI by default (`true`) |
| `gui` | `refresh_rate_ms` | integer | How often the window picks up a new frame (`33` ms). The live view follows the camera; the FPS shown is detection speed |
| `gui` | `alert_display_seconds` | number | How long an alert stays on the dashboard banner (`5`) |

Any value can be overridden with `EGATE_<SECTION>_<KEY>`, e.g. `EGATE_DETECTOR_DEVICE=cuda:0`.

> The detector refuses to start if `exp_file` and `weights` do not match layer-for-layer
> (for example a Tiny/Nano exp with YOLOX-S weights, or a wrong `num_classes`), instead of
> silently running with randomly initialised layers.

---

## Testing

```bash
python -m pytest
```

The suite covers:

- `exp_file` and `weights` match layer-for-layer, and the detector runs
- torch / torchvision compatibility (NMS ops load)
- Kalman filter maths and ByteTrack IDs
- IN / OUT counting and occupancy: in then out, standing on the line, jitter, coasting, diagonal
  lines, line drawn along the walking path
- YOLOX + depth fusion: merged YOLOX box, YOLOX flicker at the line, kiosk false detection,
  dark hair without depth (compared with YOLOX alone)
- RGB + depth recording: lossless replay in sync, unfinished recordings, camera-only recording
- Zone editor (4-point, drag, clear, save/load, rescaling) and ROI filtering
- Live zone updates keep counts
- Video replay: folders/playlists, stop at end, source switching, summary.json, headless exit
- Sensor color-format conversion and height map
- Floor calibration on synthetic scenes (height, tilt, walls, noise) and parallax correction
- Depth analysis on synthetic scenes: chair, missed person, depth tailgating, ROI limits,
  head check (stretched arm, raised hand, backpack, short next to tall person)
- End-to-end replay of the pipeline, including from a worker thread as the GUI runs it
- ID locking: flicker, missed frames (coasting), low frame rate jumps, no teleports, height gate
- Graceful GUI close (real window, subprocess): shutdown order, worker stopped, sensor released,
  no warnings or Tk errors. Skip with `SKIP_GUI_TESTS=1` on machines without a display

Tests that need the weights are skipped if `weights/*.pth` is absent.

### Pre-commit hook

`.githooks/pre-commit` runs the suite before every commit and aborts the commit if a test fails.
Enable it once per clone:

```bash
git config core.hooksPath .githooks
git config hooks.python "$(which python)"   # the env with torch + pytest
```

Skip it in an emergency with `git commit --no-verify`.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `uvc_open failed ... Return Code: -3` | macOS camera access needs root: `sudo "$(which python)" main.py` |
| `openUsbDevice failed` / `Access denied` (Linux) | Install the udev rules, see [Windows / Linux](#windows--linux) |
| `Camera is connected as USB2...` / no depth | The Bolt needs USB 3: use a USB 3 port and cable, and push the plug fully in |
| `sudo python main.py` → `No module named torch` | `sudo` uses the system Python; pass the env's Python path as above |
| `pyorbbecsdk is not installed` | `pip install pyorbbecsdk2` in the active env |
| `Couldn't load custom C++ ops` | torch / torchvision version mismatch; reinstall matching versions |
| `Weights ... do not match experiment ...` | `exp_file` doesn't fit the weights; `kepala_version3.pth` needs `model/yolox_voc_s.py` with `num_classes = 1` |
| `CustomTkinter GUI unavailable` | `pip install customtkinter` (falls back to headless mode without it) |
| `PermissionError ... etc/zones.json` (tests / commit fail) | File left root-owned by an older version: `sudo chown -R $(whoami):staff etc/zones.json log/ && chmod 644 etc/zones.json` |
| Chair / bag in the gate but no alert | Depth analysis needs a background: run **Calibrate Floor** with the gate empty (Calibration tab → Depth Analysis shows why it is inactive) |
| Calibrate Floor: "needs the live depth camera" | Switch to **Live Camera** (with sudo); video has no depth |
| Calibrate Floor: "Floor covers only N% of the view" | Clear people/objects from the gate and try again |
| `● SOURCE UNAVAILABLE` in the GUI | Camera could not be opened (usually no `sudo` on macOS); run with sudo or use **Add Video** |

---

## License & Attribution

This project incorporates modules from **[Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX)** licensed under the Apache License, Version 2.0.
Full license text is available in [LICENSE_YOLOX.txt](LICENSE_YOLOX.txt) and [yolox/LICENSE](yolox/LICENSE).
