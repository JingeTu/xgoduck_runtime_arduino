# XGO-Duck Head Face Tracking Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make XGO-Duck's head yaw/pitch follow the user's face using the USB camera in its eye, with all computation on the board and no H offload in the loop.

**Architecture:** A subprocess worker polls the existing 9528 media service for JPEG frames, runs YuNet at 256×256, and emits small JSON detections. A main-process `FaceTracker` feeds normalized face-centre errors into a pure `HeadTracking` state machine. `Controller.step()` replaces only the four head joint targets (ID30–33) after policy inference; the walking policy keeps the legs. All exits (disable, walking, fall, faults, worker crash) hand back at a bounded slew rate.

**Tech Stack:** Python 3.13, OpenCV `opencv-python-headless==4.13.0.92` (YuNet via `cv2.FaceDetectorYN`), Arduino UNO Q App runtime, FastAPI WebUI, `unittest`.

**Spec:** `docs/superpowers/specs/2026-12-06-duck-face-tracking-design.md`

## Global Constraints

- v1 tracks **only while stationary**: `controller.twist == [0, 0, 0]` and upright `recovery.phase == 'walk'`. Walking starts → tracking suspends and hands back; walking continues.
- Head joints are IDs **30–33**, indices **10–13** in `MOTOR_IDS` order: neck pitch, head pitch, yaw, roll. Mouth ID34 is index 14. Never touch legs (indices 0–9) or mouth from tracking.
- Control loop is **50 Hz** (`CONTROL_PERIOD = 0.02`). Vision must not run inside the control loop.
- Camera frames come from the **9528 media service** (`http://127.0.0.1:9528`), never by opening `/dev/video0` from the tracker. Send `X-Device-Test: 1` on media requests.
- Use **YuNet 256×256**; camera is 640×480 MJPG at ~15 fps. Do not add an NPU/GPU/H dependency.
- **Never** use the policy head command channel for tracking. `controller.command(head=...)` must raise while tracking is enabled.
- Every tracking exit must be **slew-limited** at `max_slew_dps`; no single-tick jump. This includes disable, walking, mode change, fall/recovery, action start, fault, low battery, camera stop, and worker crash.
- Tracking is **disabled by default**. It is enabled only through `POST /api/face-track {"enabled": true}`.
- Requirement pin: `opencv-python-headless==4.13.0.92`.
- YuNet asset SHA-256: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` (232,589 bytes).
- `provenance/motion.json` must be refreshed for modified pinned files (`controller.py`, `main.py`, `motion_access.py`, `policy.py`). Do not leave `test_motion_baseline.py` failing.
- The duck is powered off at plan time. Tasks 1–10 are local/testable; Task 11 is the on-board deployment and calibration checklist.

## Review Focus

1. **Media service down or camera stopped mid-tracking** — the worker must surface an error and the controller must suspend and hand back; it must not spin, block the 50 Hz loop, or silently keep a stale target. Test in Task 3/5/7.
2. **Face lost then reacquired** — hold briefly, return to home, then reacquire from the measured angle with no jump. Test in Task 2.
3. **Walking/mode/action/fall starts while tracking** — tracking suspends, head handback is slew-limited, legs are unaffected. Test in Task 2/7.
4. **Head servo feedback missing or stale** — suspend rather than compute from a stale measured angle. Test in Task 7.
5. **External head command while tracking** — web, cockpit, gamepad, voice/MCP `SetHead` must be rejected with a clear error, not silently ignored. Test in Task 8.

---

## File Map

Create:

- `python/face_track_config.py` — config defaults, loading, validation.
- `python/head_tracking.py` — pure tracking/handback state machine.
- `python/face_track_worker.py` — media-service frame source, YuNet detector, JSON worker.
- `python/face_tracker.py` — worker subprocess manager and latest-detection state.
- `python/face_track_api.py` — small API body validator.
- `python/models/face_detection_yunet_2023mar.onnx` — YuNet model.
- `python/models/YUNET_LICENSE.txt` — MIT license and source note.
- `tests/test_face_track_config.py`
- `tests/test_head_tracking.py`
- `tests/test_face_track_worker.py`
- `tests/test_face_tracker.py`
- `tests/test_policy_freeze.py`
- `tests/test_face_tracking_controller.py`
- `tests/test_face_tracking_commands.py`
- `tests/test_face_track_api.py`

Modify:

- `python/requirements.txt` — add OpenCV pin.
- `python/policy.py` — `infer(..., freeze_head=False)`.
- `python/controller.py` — attach tracker, suspend decision, head target override, head-command gate, status.
- `python/motion_access.py` — `set_face_tracking`.
- `python/main.py` — instantiate tracker, wire access, API route, shutdown.
- `provenance/motion.json` — hashes/adaptations.

Before Task 1, create a branch/worktree because the working tree already contains unrelated changes:

```bash
git switch -c feat/face-tracking
# or: git worktree add ../xgoduck-face-tracking feat/face-tracking
```

---

### Task 1: Configuration Loader

**Files:**
- Create: `python/face_track_config.py`
- Test: `tests/test_face_track_config.py`

**Interfaces:**
- Produces: `DEFAULT_CONFIG: dict`, `load_face_track_config(path: Path | str | None = None) -> dict`, `validate_face_track_config(raw: dict) -> dict`

- [ ] **Step 1: Write the failing test**

```python
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
import face_track_config as cfg


class FaceTrackConfigTest(unittest.TestCase):
    def test_missing_file_returns_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(cfg.load_face_track_config(Path(d) / 'missing.json'), cfg.DEFAULT_CONFIG)

    def test_partial_file_merges_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'face-track.json'
            path.write_text(json.dumps({'detect_size': 320, 'sign_yaw': -1}))
            out = cfg.load_face_track_config(path)
            self.assertEqual(out['detect_size'], 320)
            self.assertEqual(out['sign_yaw'], -1)
            self.assertEqual(out['score_threshold'], cfg.DEFAULT_CONFIG['score_threshold'])

    def test_rejects_invalid_values(self):
        for raw in ({'detect_size': 0}, {'score_threshold': 1.1},
                    {'yaw_min_deg': 20, 'yaw_max_deg': -20},
                    {'pitch_split': 1.5}, {'sign_pitch': 0},
                    {'max_slew_dps': float('nan')}, {'score_threshold': True}):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                cfg.validate_face_track_config(raw)


if __name__ == '__main__':
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 tests/test_face_track_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'face_track_config'`.

- [ ] **Step 3: Implement `python/face_track_config.py`**

Defaults (all values are final unless marked calibration):

```python
DEFAULT_CONFIG = {
    'detect_size': 256,
    'score_threshold': 0.6,
    'nms_threshold': 0.3,
    'min_face_px': 24,
    'hfov_deg': 70.0,
    'vfov_deg': 54.0,
    'yaw_min_deg': -60.0,
    'yaw_max_deg': 60.0,
    'neck_min_deg': 0.0,
    'neck_max_deg': 45.0,
    'head_pitch_min_deg': 0.0,
    'head_pitch_max_deg': 45.0,
    'max_slew_dps': 90.0,
    'deadband_deg': 1.5,
    'lost_hold_s': 0.3,
    'lost_return_s': 0.8,
    'return_time_s': 1.5,
    'sign_yaw': 1.0,
    'sign_pitch': 1.0,
    'pitch_split': 0.5,
}
```

`validate_face_track_config` merges `DEFAULT_CONFIG` with the supplied dict and rejects: unknown keys, non-numeric/bool values, non-finite values, `detect_size` outside 128–640, score/NMS outside 0–1, `min_face_px` outside 8–200, FOV outside 20–150, min ≥ max for each joint pair, `max_slew_dps` outside 10–360, `deadband_deg` outside 0–10, `lost_hold_s` outside 0–2, `lost_return_s` below `lost_hold_s`, `return_time_s` outside 0.2–5, signs not ±1, `pitch_split` outside 0–1. Raise `ValueError` with the field name.

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 tests/test_face_track_config.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add python/face_track_config.py tests/test_face_track_config.py
git commit -m "feat: add face tracking config"
```

---

### Task 2: Head Tracking State Machine

**Files:**
- Create: `python/head_tracking.py`
- Test: `tests/test_head_tracking.py`

**Interfaces:**
- Consumes: config dict from Task 1.
- Produces:

```python
HEAD_HOME_DEG = (20.0, 20.0, 0.0, 0.0)

def bearing_deg(error_x: float, error_y: float,
                hfov_deg: float, vfov_deg: float) -> tuple[float, float]

class HeadTracking:
    def __init__(self, config: dict, control_period: float,
                 home_deg: tuple[float, float, float, float] = HEAD_HOME_DEG)
    def compute(self, policy_head: list[float], measured_head: list[float],
                error: tuple[float, float] | None, now: float, *,
                enabled: bool, suspended_reason: str | None) -> list[float] | None
    def status(self) -> dict
```

- [ ] **Step 1: Write the failing tests**

```python
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from head_tracking import HeadTracking, bearing_deg, HEAD_HOME_DEG

CONFIG = {
    'hfov_deg': 90.0, 'vfov_deg': 90.0,
    'yaw_min_deg': -60.0, 'yaw_max_deg': 60.0,
    'neck_min_deg': 0.0, 'neck_max_deg': 45.0,
    'head_pitch_min_deg': 0.0, 'head_pitch_max_deg': 45.0,
    'max_slew_dps': 90.0, 'deadband_deg': 1.5,
    'lost_hold_s': 0.3, 'lost_return_s': 0.8, 'return_time_s': 1.5,
    'sign_yaw': 1.0, 'sign_pitch': 1.0, 'pitch_split': 0.5,
}

def error_for(yaw_deg, pitch_deg):
    t = math.tan(math.radians(45.0))
    return math.tan(math.radians(yaw_deg)) / t, math.tan(math.radians(pitch_deg)) / t


class HeadTrackingTest(unittest.TestCase):
    def test_bearing_from_normalized_error(self):
        ex, ey = error_for(10.0, 5.0)
        yaw, pitch = bearing_deg(ex, ey, 90.0, 90.0)
        self.assertAlmostEqual(yaw, 10.0, places=4)
        self.assertAlmostEqual(pitch, 5.0, places=4)

    def test_first_tick_starts_from_measured_and_slews(self):
        t = HeadTracking(CONFIG, 0.02)
        measured = [20.0, 20.0, 0.0, 0.0]
        out = t.compute([20.0]*4, measured, error_for(10.0, 5.0), 1.0,
                        enabled=True, suspended_reason=None)
        self.assertAlmostEqual(out[2], 1.8, places=3)   # yaw: 1.8 deg/tick
        self.assertAlmostEqual(out[0], 21.8, places=3)  # neck: half of 5 deg, slewed
        self.assertAlmostEqual(out[1], 21.8, places=3)
        self.assertEqual(out[3], 0.0)

    def test_deadband_holds(self):
        t = HeadTracking(CONFIG, 0.02)
        measured = [20.0, 20.0, 0.0, 0.0]
        first = t.compute([20.0]*4, measured, error_for(10.0, 5.0), 1.0,
                          enabled=True, suspended_reason=None)
        out = t.compute([20.0]*4, first, error_for(0.1, 0.0), 1.02,
                        enabled=True, suspended_reason=None)
        self.assertEqual(out, first)

    def test_lost_face_holds_then_returns_home(self):
        t = HeadTracking(CONFIG, 0.02)
        measured = [20.0, 20.0, 0.0, 0.0]
        t.compute([20.0]*4, measured, error_for(10.0, 0.0), 1.0,
                  enabled=True, suspended_reason=None)
        held = t.compute([20.0]*4, measured, None, 1.5,
                         enabled=True, suspended_reason=None)
        self.assertEqual(held, t.status()['target'])
        for i in range(200):
            out = t.compute([20.0]*4, measured, None, 1.5 + i * 0.02,
                            enabled=True, suspended_reason=None)
            if out is None:
                break
        self.assertIsNone(out)

    def test_disable_handback_is_slewed_not_a_jump(self):
        t = HeadTracking(CONFIG, 0.02)
        measured = [20.0, 20.0, 0.0, 0.0]
        t.compute([20.0]*4, measured, error_for(30.0, 20.0), 1.0,
                  enabled=True, suspended_reason=None)
        out = t.compute([10.0, 12.0, -20.0, 0.0], measured, None, 1.02,
                        enabled=False, suspended_reason='disabled')
        self.assertLess(abs(out[2] - (-20.0)), 60.0)  # ramping, not snapped
        self.assertGreater(out[2], -20.0)

    def test_suspended_reason_hands_back(self):
        t = HeadTracking(CONFIG, 0.02)
        measured = [20.0, 20.0, 0.0, 0.0]
        t.compute([20.0]*4, measured, error_for(10.0, 0.0), 1.0,
                  enabled=True, suspended_reason=None)
        out = t.compute([20.0]*4, measured, error_for(10.0, 0.0), 1.02,
                        enabled=True, suspended_reason='walking')
        self.assertIsNotNone(out)
        self.assertEqual(t.status()['state'], 'handoff')


if __name__ == '__main__':
    unittest.main()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 tests/test_head_tracking.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `python/head_tracking.py`**

Rules:

- `bearing_deg` = `degrees(atan(error * tan(radians(fov/2))))` per axis.
- `compute` returns 4 targets in ID30–33 order or `None` when no override is active.
- On first fresh bearing, seed `_last_target = measured_head` so the first output is at most one slew step away.
- Desired target: yaw = `measured[2] + sign_yaw * bearing_yaw`; pitch delta = `sign_pitch * bearing_pitch`; neck = `measured[0] + pitch_split * delta`; head pitch = `measured[1] + (1 - pitch_split) * delta`; roll = `home[3]`. Clamp each to config limits.
- If `abs(desired - last)` is below `deadband_deg`, keep last.
- Slew each axis by `max_slew_dps * control_period`.
- Missing/stale error: hold for `lost_hold_s`, then ramp to `home_deg` over `return_time_s` (capped by `max_slew_dps`); when within deadband, clear override and return `None`.
- `enabled=False` or `suspended_reason` not `None`: if override active, ramp toward `policy_head` at `max_slew_dps`; clear when within deadband. Never snap.
- `status()` returns `{'state', 'override', 'target', 'suspended_reason', 'lost_s'}`; states are `idle`, `tracking`, `hold`, `return`, `handoff`, `suspended`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 tests/test_head_tracking.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add python/head_tracking.py tests/test_head_tracking.py
git commit -m "feat: add head tracking state machine"
```

---

### Task 3: Worker Frame Source, Face Selection, JSON Loop

**Files:**
- Create: `python/face_track_worker.py`
- Test: `tests/test_face_track_worker.py`

**Interfaces:**
- Produces: `CameraUnavailable`, `MediaFrameSource`, `select_face`, `error_from_box`, `run_worker` (Task 4 adds `FaceDetector` and `main`).
- `MediaFrameSource.__init__(base_url: str, session=None, timeout: float = 2.0)`; `ensure_started()`, `read_jpeg()`, `camera_running()`.
- `select_face(faces: list[list[float]], previous_center=None, min_face_px: int = 24) -> list[float] | None`
- `error_from_box(box, width: int, height: int) -> tuple[float, float]`
- `run_worker(source, detector, out, *, fps: float = 15.0, stop_event=None, max_frames: int | None = None) -> None`

- [ ] **Step 1: Write the failing tests**

```python
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from face_track_worker import (CameraUnavailable, MediaFrameSource, run_worker,
                               select_face, error_from_box)


class FakeSource:
    def __init__(self, jpeg=b'jpeg'):
        self.jpeg = jpeg
    def read_jpeg(self):
        return self.jpeg


class FakeDetector:
    def __init__(self, faces):
        self.faces = faces
    def detect(self, jpeg):
        return self.faces


class WorkerTest(unittest.TestCase):
    def test_error_from_box_normalizes_centre(self):
        self.assertEqual(error_from_box([10, 20, 100, 80], 640, 480),
                         ((10 + 50 - 320) / 320, (20 + 40 - 240) / 240))

    def test_select_face_prefers_largest(self):
        faces = [[0, 0, 20, 20, .9], [100, 100, 100, 80, .8]]
        self.assertEqual(select_face(faces)[2:4], [100, 80])

    def test_select_face_ignores_small(self):
        self.assertIsNone(select_face([[0, 0, 10, 10, .9]], min_face_px=24))

    def test_run_worker_emits_one_json_line(self):
        out = io.StringIO()
        run_worker(FakeSource(), FakeDetector([[10, 20, 100, 80, .9]]), out, max_frames=1)
        row = json.loads(out.getvalue())
        self.assertTrue(row['found'])
        self.assertEqual(row['box'], [10, 20, 100, 80])
        self.assertAlmostEqual(row['error_x'], (10 + 50 - 320) / 320)

    def test_camera_unavailable_is_fatal(self):
        class DeadSource:
            def read_jpeg(self):
                raise CameraUnavailable('camera stopped')
        out = io.StringIO()
        with self.assertRaises(CameraUnavailable):
            run_worker(DeadSource(), FakeDetector([]), out, max_frames=1)

    def test_source_restarts_camera_once_on_503(self):
        frame_503 = Mock(status_code=503)
        status_ok = Mock(status_code=200)
        status_ok.json.return_value = {'camera': {'running': False}}
        frame_ok = Mock(status_code=200, content=b'jpeg')
        session = Mock()
        session.get.side_effect = [frame_503, status_ok, frame_ok]
        session.post.return_value = Mock(status_code=200, content=b'{}')
        source = MediaFrameSource('http://127.0.0.1:9528', session=session)
        self.assertEqual(source.read_jpeg(), b'jpeg')
        self.assertEqual(session.post.call_count, 1)


if __name__ == '__main__':
    unittest.main()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 tests/test_face_track_worker.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement the source, selection, and loop**

- `MediaFrameSource` uses `requests.Session` with `headers={'X-Device-Test': '1'}`; `ensure_started()` POSTs `{base_url}/api/camera/start`; `read_jpeg()` GETs `/api/camera/frame`; `camera_running()` GETs `/api/status` and returns `bool(body.get('camera', {}).get('running'))`.
  - On 503: query `camera_running()`; if false, call `ensure_started()` once and retry `read_jpeg`; if still 503, raise `CameraUnavailable('camera stopped')`.
  - On connection error, raise `CameraUnavailable(str(exc))`.
- `select_face` returns the largest face by `w*h`; if `previous_center` is given, prefer a face within 25% of frame width/height of it when its area is at least 70% of the largest; drop faces with `min(w,h) < min_face_px`; return the face row as a list.
- `error_from_box` returns normalized centre offsets as shown in the test.
- `run_worker` loops at `fps`, calls `source.read_jpeg()`, `detector.detect(jpeg)`, `select_face`, builds a row:
  `{'ts': time.monotonic(), 'found': True, 'box': box[:4], 'score': float(box[4]), 'error_x': ex, 'error_y': ey, 'detect_ms': ms, 'fps': measured}`.
  Not found: `found: False` with null fields. Write `json.dumps(row) + '\n'`, flush. `max_frames` is for tests; `stop_event` exits.
- Do not import `cv2` in this task; the detector is injected.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 tests/test_face_track_worker.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add python/face_track_worker.py tests/test_face_track_worker.py
git commit -m "feat: add face tracking worker frame source"
```

---

### Task 4: YuNet Detector, Model Asset, Worker Main

**Files:**
- Modify: `python/face_track_worker.py` (add `FaceDetector`, `decode_jpeg`, `main`)
- Modify: `python/requirements.txt`
- Create: `python/models/face_detection_yunet_2023mar.onnx`
- Create: `python/models/YUNET_LICENSE.txt`
- Modify: `tests/test_face_track_worker.py`
- Test: `tests/test_face_track_worker.py`

**Interfaces:**
- Produces: `FaceDetector(model_path, input_size, score_threshold, nms_threshold)` with `detect(jpeg: bytes) -> list[list[float]]`; `main(argv=None) -> int`.

- [ ] **Step 1: Add the model, license, and requirement**

```bash
curl -L https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx \
  -o python/models/face_detection_yunet_2023mar.onnx
shasum -a 256 python/models/face_detection_yunet_2023mar.onnx
# expected: 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4
```

Copy the OpenCV Zoo MIT license text into `python/models/YUNET_LICENSE.txt` with the source URL and model name. Add to `python/requirements.txt`:

```text
opencv-python-headless==4.13.0.92
```

- [ ] **Step 2: Write the failing tests**

Append to `tests/test_face_track_worker.py`:

```python
import hashlib
import numpy as np

MODEL = ROOT / 'python/models/face_detection_yunet_2023mar.onnx'

class ModelAssetTest(unittest.TestCase):
    def test_model_hash(self):
        self.assertEqual(hashlib.sha256(MODEL.read_bytes()).hexdigest(),
                         '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4')

    def test_requirement_pins_headless_opencv(self):
        text = (ROOT / 'python/requirements.txt').read_text()
        self.assertIn('opencv-python-headless==4.13.0.92', text)

    def test_detector_loads_and_runs_on_blank_frame(self):
        try:
            import cv2
        except ImportError:
            self.skipTest('cv2 not installed in this test environment')
        if not hasattr(cv2, 'FaceDetectorYN'):
            self.skipTest('cv2 has no dnn/FaceDetectorYN in this test environment')
        det = FaceDetector(MODEL, 256, 0.6, 0.3)
        ok, buf = cv2.imencode('.jpg', np.zeros((480, 640, 3), np.uint8))
        self.assertTrue(ok)
        self.assertEqual(det.detect(buf.tobytes()), [])
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `python3 tests/test_face_track_worker.py -v`
Expected: FAIL because `FaceDetector` is not defined or the model/requirement is missing.

- [ ] **Step 4: Implement `FaceDetector`, `decode_jpeg`, and `main`**

- `decode_jpeg` lazily imports `cv2` and `numpy`; `cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)`; raise `ValueError('invalid JPEG frame')` when `None`.
- `FaceDetector.__init__` creates `cv2.FaceDetectorYN.create(str(model_path), '', (size, size), score, nms, 5000)`; `detect` decodes, resizes to `(size, size)`, calls `setInputSize`, returns `[]` or `faces.tolist()`.
- `main`: load config from `DUCK_FACE_TRACK_CONFIG` or `ROOT/data/face-track.json`; `source = MediaFrameSource(os.environ.get('DUCK_MEDIA_URL', 'http://127.0.0.1:9528'))`; `detector = FaceDetector(MODEL_PATH, config['detect_size'], ...)`; call `run_worker`; on `CameraUnavailable`, print `json.dumps({'found': False, 'error': str(exc)})` to stdout and return 2; on other exceptions print the same with `fatal` and return 1.
- `MODEL_PATH = Path(__file__).resolve().parent / 'models' / 'face_detection_yunet_2023mar.onnx'`.
- Set `cv2.setNumThreads(2)` in `main`.

- [ ] **Step 5: Run tests and the model smoke check**

Run: `python3 tests/test_face_track_worker.py -v`
Expected: PASS (detector test may skip on a machine without full OpenCV).

On a machine with full OpenCV, verify:
`python3 -c "import cv2; print(cv2.__version__, hasattr(cv2, 'FaceDetectorYN'))"`
Expected: a version and `True`.

- [ ] **Step 6: Commit**

```bash
git add python/face_track_worker.py python/requirements.txt \
  python/models/face_detection_yunet_2023mar.onnx python/models/YUNET_LICENSE.txt \
  tests/test_face_track_worker.py
git commit -m "feat: add YuNet face detector and worker entry"
```

---

### Task 5: FaceTracker Subprocess Manager

**Files:**
- Create: `python/face_tracker.py`
- Test: `tests/test_face_tracker.py`

**Interfaces:**
- Produces:

```python
class FaceTracker:
    def __init__(self, config: dict, *, worker_cmd=None, media_url=None,
                 config_path: Path | None = None,
                 popen=subprocess.Popen, clock=time.monotonic)
    @property
    def enabled(self) -> bool
    def enable(self) -> None
    def disable(self) -> None
    def close(self) -> None
    def bearing(self, now: float | None = None) -> tuple[float, float] | None
    def status(self) -> dict
```

- [ ] **Step 1: Write the failing tests**

```python
import json
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from face_tracker import FaceTracker
from face_track_config import DEFAULT_CONFIG


class FaceTrackerTest(unittest.TestCase):
    def test_line_updates_status_and_bearing(self):
        t = FaceTracker(DEFAULT_CONFIG)
        t._handle_line(json.dumps({'found': True, 'box': [10, 20, 100, 80],
                                   'score': 0.9, 'error_x': 0.1, 'error_y': -0.2,
                                   'fps': 15.0, 'detect_ms': 40.0}))
        self.assertTrue(t.status()['face_found'])
        self.assertEqual(t.bearing(now=time.monotonic()), (0.1, -0.2))

    def test_stale_bearing_is_none(self):
        t = FaceTracker(DEFAULT_CONFIG)
        t._handle_line(json.dumps({'found': True, 'box': [0, 0, 10, 10],
                                   'score': .9, 'error_x': .1, 'error_y': .2,
                                   'fps': 15, 'detect_ms': 40}))
        self.assertIsNone(t.bearing(now=time.monotonic() + 1.0))

    def test_error_line_is_reported(self):
        t = FaceTracker(DEFAULT_CONFIG)
        t._handle_line(json.dumps({'found': False, 'error': 'camera stopped'}))
        self.assertEqual(t.status()['last_error'], 'camera stopped')

    def test_enable_disable_with_a_fake_worker(self):
        cmd = [sys.executable, '-u', '-c',
               "import json,time; print(json.dumps({'found':True,'box':[0,0,20,20],"
               "'score':.9,'error_x':.0,'error_y':.0,'fps':15,'detect_ms':1}),flush=True);"
               "time.sleep(5)"]
        t = FaceTracker(DEFAULT_CONFIG, worker_cmd=cmd)
        t.enable()
        try:
            for _ in range(100):
                if t.status()['face_found']:
                    break
                time.sleep(.02)
            self.assertTrue(t.status()['face_found'])
        finally:
            t.disable()
        self.assertFalse(t.enabled)


if __name__ == '__main__':
    unittest.main()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 tests/test_face_tracker.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `python/face_tracker.py`**

- Default `worker_cmd = [sys.executable, '-u', str(Path(__file__).with_name('face_track_worker.py'))]`.
- `enable()`: if already enabled, return. Spawn with `stdout=PIPE`, `stderr=DEVNULL`, `text=True`, `bufsize=1`; env includes `DUCK_MEDIA_URL`, `DUCK_FACE_TRACK_CONFIG` (when `config_path` is set), `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`. Set `enabled=True`, clear `last_error`, start a daemon reader thread.
- Reader: iterate `stdout` lines; `_handle_line` each; on EOF set `worker_alive=False`, `last_error='worker exited'`, `face_found=False`, `latest=None`.
- `disable()`: set `enabled=False`, `latest=None`, terminate the process, join the reader; keep the last error.
- `bearing(now)`: return `latest['error_x','error_y']` only if enabled, latest exists, and `now - received_at <= 0.3`; else `None`.
- `_handle_line`: parse JSON; if `error`, set `last_error`, clear latest; if `found` false, clear latest; if found, store `received_at=clock()`, `box`, `score`, `error_x/y`, `fps`, `detect_ms`.
- `status()`: `{enabled, worker_alive, face_found, score, box, error_x, error_y, fps, detection_ms, age_ms, last_error}`. `age_ms` from receipt time.
- `close()`: disable, idempotent.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 tests/test_face_tracker.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add python/face_tracker.py tests/test_face_tracker.py
git commit -m "feat: manage face tracking worker subprocess"
```

---

### Task 6: Policy Head Freeze

**Files:**
- Modify: `python/policy.py` (`infer`)
- Create: `tests/test_policy_freeze.py`

**Interfaces:**
- `Policy.infer(..., freeze_head: bool = False)` — when true, zero `action[5:9]` before `prev_action` and the action filter, so no hidden head action accumulates during tracking.

- [ ] **Step 1: Write the failing test**

```python
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
import policy


class PolicyFreezeTest(unittest.TestCase):
    def make_policy(self):
        p = policy.Policy()
        p.session = Mock()
        p.session.run.return_value = [np.ones((1, 14), dtype=np.float32)]
        p.in_name, p._outputs = 'obs', ['act']
        p._feed = {'obs': p._obs.reshape(1, policy.OBS_DIM)}
        p.prev_action = np.ones(14, dtype=np.float32)
        return p

    def test_freeze_head_zeroes_head_state(self):
        p = self.make_policy()
        out = p.infer([0,0,-1], [0,0,0], [0]*14, [0]*14,
                      np.zeros(3), np.zeros(4), freeze_head=True)
        np.testing.assert_array_equal(out[5:9], np.zeros(4))
        np.testing.assert_array_equal(p.prev_action[5:9], np.zeros(4))

    def test_default_keeps_head_action(self):
        p = self.make_policy()
        out = p.infer([0,0,-1], [0,0,0], [0]*14, [0]*14,
                      np.zeros(3), np.zeros(4))
        self.assertTrue(np.all(out[5:9] > 0))


if __name__ == '__main__':
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 tests/test_policy_freeze.py -v`
Expected: FAIL with `TypeError: infer() got an unexpected keyword argument 'freeze_head'`.

- [ ] **Step 3: Implement the change**

In `Policy.infer`, add `freeze_head: bool = False`; after the finite check and before `self.prev_action[:] = action`:

```python
if freeze_head:
    action = action.copy()
    action[5:9] = 0.0
```

The existing filter loop then writes zero into the head slice of `_act_filt`, and `prev_action` stores zero for the head.

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 tests/test_policy_freeze.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add python/policy.py tests/test_policy_freeze.py
git commit -m "feat: allow freezing policy head action during tracking"
```

---

### Task 7: Controller Integration

**Files:**
- Modify: `python/controller.py`:
  - `__init__`: add `self.face_tracker = None`, `self.head_tracking = None`.
  - New `attach_face_tracker(self, tracker, config)`.
  - New `_face_tracking_suspend_reason(...)`.
  - New `_apply_face_tracking(target, fb, now, enabled, suspend_reason)`.
  - `step()`: compute suspend/active, zero the head observation, pass `freeze_head`, apply the head targets after the target list is built.
  - `status()`: add `face_tracking`.
- Test: `tests/test_face_tracking_controller.py`

**Interfaces:**
- `attach_face_tracker(tracker, config)` creates `HeadTracking(config, CONTROL_PERIOD)`.
- `_face_tracking_suspend_reason(fb, recent_mask, now, mode, phase, rolling, picking, sitting, kicking, policy_missing) -> str | None`.
- `_apply_face_tracking(target, fb, now, enabled, suspend_reason) -> None` mutates `target[10:14]`.

- [ ] **Step 1: Write the failing tests**

Use the existing controller fixture:

```python
import importlib.util
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from head_tracking import HeadTracking
import wire

spec = importlib.util.spec_from_file_location('web_fixture', ROOT / 'tools/test-web-control.py')
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


class FaceTrackingControllerTest(unittest.TestCase):
    def setUp(self):
        setup = fixture.WebControlTest()
        setup.setUp()
        self.c = setup.c
        self.c.mode = 'policy'
        self.c.twist = [0, 0, 0]
        self.c.recovery.phase = 'walk'
        self.c.feedback.mask = wire.ALL_MASK
        self.c.face_tracker = SimpleNamespace(enabled=True, bearing=lambda now=None: (0.1, 0.05))
        self.c.head_tracking = HeadTracking({'hfov_deg': 90, 'vfov_deg': 90, 'yaw_min_deg': -60,
            'yaw_max_deg': 60, 'neck_min_deg': 0, 'neck_max_deg': 45,
            'head_pitch_min_deg': 0, 'head_pitch_max_deg': 45, 'max_slew_dps': 90,
            'deadband_deg': 1.5, 'lost_hold_s': .3, 'lost_return_s': .8,
            'return_time_s': 1.5, 'sign_yaw': 1, 'sign_pitch': 1, 'pitch_split': .5}, 0.02)

    def test_suspend_reason_walking(self):
        self.c.twist = [0.1, 0, 0]
        reason = self.c._face_tracking_suspend_reason(
            self.c.feedback, wire.ALL_MASK, 10.0, 'policy', 'walk',
            False, False, False, False, False)
        self.assertEqual(reason, 'walking')

    def test_apply_tracking_changes_only_head(self):
        target = [0.0] * 15
        self.c.feedback.angles = [0.0] * 15
        self.c.feedback.angles[10:14] = [20.0, 20.0, 0.0, 0.0]
        self.c._apply_face_tracking(target, self.c.feedback, 10.0, True, None)
        self.assertEqual(target[:10], [0.0] * 10)
        self.assertEqual(target[14], 0.0)
        self.assertNotEqual(target[10:14], [20.0, 20.0, 0.0, 0.0])

    def test_status_includes_face_tracking(self):
        self.c.face_tracker.status = lambda: {'enabled': True, 'face_found': True}
        status = self.c.status()
        self.assertTrue(status['face_tracking']['enabled'])


if __name__ == '__main__':
    unittest.main()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 tests/test_face_tracking_controller.py -v`
Expected: FAIL with `AttributeError` for the new methods.

- [ ] **Step 3: Implement the controller changes**

- Import `from head_tracking import HeadTracking` and `from motion_feedback import HEAD_IDS, feedback_mask`; define `HEAD_FEEDBACK_MASK = feedback_mask(HEAD_IDS)` (or compute in `__init__`).
- `attach_face_tracker`: under `self.lock`, set the tracker and `HeadTracking(config, CONTROL_PERIOD)`.
- `_face_tracking_suspend_reason`: return a short reason in this order:
  `disabled` (tracker None or not enabled), `mode` (`mode != 'policy'`), `roller`,
  `degraded` (`degraded_stand_hold` or `policy_missing`), `recovery` (`phase != 'walk'`),
  `arming`, `sitstand`, `pick`, `roulade`, `kick`, `preparation`, `fault`
  (`fault_hold` or `bridge_recovery`), `stall` (`stall.phase in ('retreat','disarmed')`),
  `battery` (`battery_phase != 'normal'`), `walking` (`any(self.twist)`),
  `feedback` (no `fb`, `now - self.rx_time > .15`, or `not fb.imu_ok`),
  `head_feedback` (`(recent_mask & HEAD_FEEDBACK_MASK) != HEAD_FEEDBACK_MASK`), else `None`.
  Use `getattr(self, 'roller_mode', False)` and similar defaults for optional attributes so unit-test fixtures that use `Controller.__new__` do not need every field.
- In `step()`, after the action branches and before the `inferring` block:
  ```python
  face_enabled = bool(self.face_tracker and self.face_tracker.enabled)
  face_suspend = self._face_tracking_suspend_reason(
      fb, recent_mask, now, mode, phase, rolling, picking, sitting, kicking, policy_missing)
  face_active = face_enabled and face_suspend is None
  if face_active:
      head = [0.0] * 4
  ```
  Pass `freeze_head=face_active` in the `selected.infer(...)` call.
- After `target = list(target)` and the `if fb is None: return` guard, before `self.last_action`:
  ```python
  self._apply_face_tracking(target, fb, time.monotonic(), face_enabled, face_suspend)
  ```
- `_apply_face_tracking`:
  ```python
  if self.head_tracking is None:
      return
  error = self.face_tracker.bearing(now) if enabled and self.face_tracker is not None else None
  tracked = self.head_tracking.compute(target[10:14], list(fb.angles[10:14]), error, now,
                                       enabled=enabled, suspended_reason=suspend_reason)
  if tracked is not None:
      target[10:14] = tracked
  ```
- `status()`: add
  ```python
  if self.face_tracker is not None:
      face = self.face_tracker.status()
      if self.head_tracking is not None:
          face['tracking'] = self.head_tracking.status()
      result['face_tracking'] = face
  else:
      result['face_tracking'] = {'enabled': False}
  ```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 tests/test_face_tracking_controller.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add python/controller.py tests/test_face_tracking_controller.py
git commit -m "feat: apply head tracking in controller"
```

---

### Task 8: Head Command Gate and MotionAccess Enable

**Files:**
- Modify: `python/controller.py` (`command`)
- Modify: `python/motion_access.py` (`__init__`, `set_face_tracking`)
- Test: `tests/test_face_tracking_commands.py`

**Interfaces:**
- `Controller.command(...)` raises `ValueError('face tracking owns the head; disable face tracking first')` when `head is not None` and `self.face_tracker.enabled`.
- `MotionAccess.set_face_tracking(enabled: bool) -> dict`.
- `MotionAccess.face_tracker` attribute is set by `main.py`.

- [ ] **Step 1: Write the failing tests**

```python
import importlib.util
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
import wire

spec = importlib.util.spec_from_file_location('web_fixture', ROOT / 'tools/test-web-control.py')
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


class FaceTrackingCommandsTest(unittest.TestCase):
    def setUp(self):
        setup = fixture.WebControlTest()
        setup.setUp()
        self.c = setup.c
        self.c.face_tracker = SimpleNamespace(enabled=True)
        self.c.mode = 'policy'
        self.c.twist = [0, 0, 0]
        self.c.feedback.mask = wire.ALL_MASK

    def test_head_command_rejected_while_tracking(self):
        with self.assertRaises(ValueError) as ctx:
            self.c.command(head=[0, 0, 0, 0])
        self.assertIn('face tracking owns the head', str(ctx.exception))

    def test_head_command_allowed_when_tracking_disabled(self):
        self.c.face_tracker.enabled = False
        self.assertEqual(self.c.command(head=[0, 0, 0, 0]), {'ok': True})

    def test_enable_requires_stationary_policy(self):
        from motion_access import MotionAccess
        tracker = Mock()
        tracker.status.return_value = {'enabled': True}
        access = MotionAccess(self.c, clock=lambda: 10.0)
        access.face_tracker = tracker
        self.c.status = Mock(return_value={'mode': 'policy', 'full_robot_ready': True,
                                           'fault_hold': False, 'bridge_recovery': None,
                                           'feedback_age_ms': 1})
        self.c.twist = [0.1, 0, 0]
        with self.assertRaises(ValueError):
            access.set_face_tracking(True)
        self.c.twist = [0, 0, 0]
        self.assertEqual(access.set_face_tracking(True), {'enabled': True})
        tracker.enable.assert_called_once()


if __name__ == '__main__':
    unittest.main()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 tests/test_face_tracking_commands.py -v`
Expected: FAIL because the gate and method do not exist.

- [ ] **Step 3: Implement**

- In `Controller.command`, after `h = ...` and before `with self.lock`:
  ```python
  if h is not None and self.face_tracker is not None and self.face_tracker.enabled:
      raise ValueError('face tracking owns the head; disable face tracking first')
  ```
- In `MotionAccess.__init__`, add `self.face_tracker = None`.
- Add `set_face_tracking`:
  ```python
  def set_face_tracking(self, enabled):
      if not isinstance(enabled, bool):
          raise ValueError('enabled must be true or false')
      with self.lock:
          tracker = self.face_tracker
          if tracker is None:
              raise ValueError('face tracking is unavailable')
          if enabled:
              status = self.controller.status()
              if self.controller.mode != 'policy':
                  raise ValueError('stand in policy mode before enabling face tracking')
              if any(self.controller.twist):
                  raise ValueError('stop walking before enabling face tracking')
              if not status.get('full_robot_ready'):
                  raise ValueError('robot feedback is not ready')
              if status.get('fault_hold') or status.get('bridge_recovery'):
                  raise ValueError('robot is in a protected state')
              from motion_feedback import HEAD_IDS, feedback_ready
              if not feedback_ready(status, HEAD_IDS):
                  raise ValueError('head servo feedback is not ready')
              tracker.enable()
          else:
              tracker.disable()
          return tracker.status()
  ```
  `MotionAccess.lock` is the controller RLock, so `controller.status()` is reentrant.
- The gate covers web `/api/command`, cockpit `head_*` poses, gamepad head, voice/MCP `SetHead` (all call `controller.command`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 tests/test_face_tracking_commands.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add python/controller.py python/motion_access.py tests/test_face_tracking_commands.py
git commit -m "feat: gate head commands and add face tracking API"
```

---

### Task 9: API Route and Main Wiring

**Files:**
- Create: `python/face_track_api.py`
- Modify: `python/main.py`
- Test: `tests/test_face_track_api.py`

**Interfaces:**
- `face_track_api.set_face_tracking(access, body: dict) -> dict`.
- `main.py` creates `FaceTracker(load_face_track_config(DATA/'face-track.json'), config_path=...)`, attaches it to the controller and access, registers `POST /api/face-track`, and closes the tracker on exit.

- [ ] **Step 1: Write the failing test**

```python
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from face_track_api import set_face_tracking


class FaceTrackApiTest(unittest.TestCase):
    def test_valid_body_calls_access(self):
        access = Mock()
        access.set_face_tracking.return_value = {'enabled': True}
        self.assertEqual(set_face_tracking(access, {'enabled': True}), {'enabled': True})
        access.set_face_tracking.assert_called_once_with(True)

    def test_invalid_body_is_rejected(self):
        for body in ({}, {'enabled': 1}, {'enabled': 'yes'}, None):
            with self.subTest(body=body), self.assertRaises(ValueError):
                set_face_tracking(Mock(), body)


if __name__ == '__main__':
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 tests/test_face_track_api.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement the validator and wiring**

`python/face_track_api.py`:

```python
def set_face_tracking(access, body):
    if not isinstance(body, dict):
        raise ValueError('request body must be an object')
    enabled = body.get('enabled')
    if not isinstance(enabled, bool):
        raise ValueError('enabled must be true or false')
    return access.set_face_tracking(enabled)
```

`python/main.py`:

- Import `FaceTracker`, `load_face_track_config`, `set_face_tracking`.
- After `os.environ['DUCK_MEDIA_URL'] = ...`:
  ```python
  face_config = load_face_track_config(DATA / 'face-track.json')
  face_tracker = FaceTracker(face_config, config_path=DATA / 'face-track.json')
  controller.attach_face_tracker(face_tracker, face_config)
  access.face_tracker = face_tracker
  ```
- Add:
  ```python
  def face_track(body: dict):
      try:
          return set_face_tracking(access, body)
      except (KeyError, ValueError) as exc:
          raise HTTPException(400, str(exc))
  ```
- Register `ui.expose_api('POST', '/api/face-track', face_track)`.
- In the `finally` block, before `access.close()`, call `face_tracker.close()`.

- [ ] **Step 4: Run test and the app import smoke check**

Run: `python3 tests/test_face_track_api.py -v`
Expected: PASS.

Run: `python3 -c "import sys; sys.path.insert(0,'python'); import face_track_api; print('ok')"`
Expected: `ok`.

- [ ] **Step 5: Commit**

```bash
git add python/face_track_api.py python/main.py tests/test_face_track_api.py
git commit -m "feat: wire face tracking API into the app"
```

---

### Task 10: Provenance Refresh and Full Regression

**Files:**
- Modify: `provenance/motion.json`

- [ ] **Step 1: Run the baseline test to see the expected failures**

Run: `python3 tests/test_motion_baseline.py -v`
Expected: FAIL on SHA-256 for `python/controller.py`, `python/main.py`, `python/motion_access.py`, and `python/policy.py`; possibly on `stable_exact_files` for `policy.py`.

- [ ] **Step 2: Refresh the manifest**

- Update top-level `sha256` for `python/controller.py`, `python/main.py`, `python/motion_access.py`, `python/policy.py` to the current file hashes.
- Remove `python/policy.py` from `stable_exact_files` because `infer` intentionally gained `freeze_head`.
- Add a `policy_adaptations` note documenting the `freeze_head` change.
- Add `controller_adaptations` entries for `__init__`, `command`, `step`, `status`, `attach_face_tracker`, `_face_tracking_suspend_reason`, `_apply_face_tracking`.
- Do not change `stable_controller_methods` hashes; the pinned methods (`run`, `_models`, etc.) are unchanged.

Use a script that preserves two-space JSON formatting:

```bash
python3 - <<'PY'
import hashlib, json
from pathlib import Path
root = Path('.')
path = root / 'provenance/motion.json'
m = json.loads(path.read_text())
for name in ('python/controller.py', 'python/main.py', 'python/motion_access.py', 'python/policy.py'):
    m['sha256'][name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
m['stable_exact_files'] = [n for n in m['stable_exact_files'] if n != 'python/policy.py']
m['policy_adaptations'] = {
    'infer': 'Optional freeze_head zeroes action[5:9] before prev_action and the action filter for face tracking.'
}
path.write_text(json.dumps(m, indent=2) + '\n')
PY
```

- [ ] **Step 3: Run the baseline and face tracking tests**

Run: `python3 tests/test_motion_baseline.py -v`
Expected: PASS.

Run: `python3 tests/test_face_track_config.py -v && python3 tests/test_head_tracking.py -v && python3 tests/test_face_track_worker.py -v && python3 tests/test_face_tracker.py -v && python3 tests/test_policy_freeze.py -v && python3 tests/test_face_tracking_controller.py -v && python3 tests/test_face_tracking_commands.py -v && python3 tests/test_face_track_api.py -v`
Expected: PASS (detector tests may skip without full OpenCV).

- [ ] **Step 4: Run the broader suite**

Run: `python3 -m unittest discover -s tests -p 'test_*.py' -v`
Expected: PASS, or the same pre-existing failures as before the change. Record any unrelated failure separately.

- [ ] **Step 5: Commit**

```bash
git add provenance/motion.json
git commit -m "chore: refresh motion provenance for face tracking"
```

---

### Task 11: On-Board Deployment, Calibration, Acceptance (Manual)

**Files:** none; operates on the duck. The duck is powered off at plan time.

- [ ] **Step 1: Power on, SSH, deploy**

Power on the duck, connect SSH as `arduino`. Rebuild/redeploy the App per `docs/deployment.md` so the venv installs `opencv-python-headless==4.13.0.92`. Verify inside the app container:

```bash
docker exec <app-container> /app/.cache/.venv/bin/python -c \
  "import cv2; print(cv2.__version__, hasattr(cv2, 'FaceDetectorYN'))"
```

Expected: `4.13.0 True`.

- [ ] **Step 2: Verify the camera source**

```bash
curl -s -X POST -H 'X-Device-Test: 1' -H 'Content-Type: application/json' \
  -d '{}' http://127.0.0.1:9528/api/camera/start
curl -s -o /tmp/frame.jpg -w '%{http_code} %{size_download}\n' \
  -H 'X-Device-Test: 1' http://127.0.0.1:9528/api/camera/frame
```

Expected: HTTP 200 and a non-empty JPEG.

- [ ] **Step 3: Calibrate signs, pitch split, and limits**

Start the app in `policy` mode, stand the duck on a supported surface, keep `twist = [0,0,0]`. Enable tracking:

```bash
curl -s -X POST -H 'Content-Type: application/json' \
  -d '{"enabled": true}' http://127.0.0.1:9527/api/face-track
```

Write `data/face-track.json` with the measured `sign_yaw`, `sign_pitch`, `pitch_split`, and safe per-joint limits. Start conservative (`yaw ±60°`, neck/head pitch `0–45°`, `max_slew_dps=90`, `deadband_deg=1.5`) and expand only after observing the real mechanical range. Do **not** test large head commands through `controller.command(head=...)`; the policy head channel caused the 2026-12-06 incident.

- [ ] **Step 4: Acceptance checklist**

- Face at 0.5–1.5 m stays within the central ±10% of frame width while moving slowly; lag < 0.5 s; no oscillation.
- Start walking (`twist` non-zero): tracking suspends, head handback is smooth, walking continues.
- Cover the face: hold, then return home after ~0.8 s; uncover: reacquire without a jump.
- Stop the camera from the web preview: tracking suspends with a clear status; re-enable works.
- Unplug/replug the camera: worker exits, status shows the error, no 50 Hz loop stall.
- While tracking, `POST /api/command {"head":[...]}`, cockpit head buttons, gamepad head, and voice `SetHead` all return a clear "face tracking owns the head" error.
- Disable tracking: head hands back to the policy at `max_slew_dps`; legs are unaffected.
- `/api/status` `inference_hz` stays ~48–50; `loop_missed` does not grow materially.

- [ ] **Step 5: Record results**

Add the measured calibration values and any acceptance failures to `docs/CHANGELOG.md` or the PR description. Do not commit `data/face-track.json` if it contains machine-specific calibration.

---

## Self-Review Notes

- Spec coverage: camera source, worker, detector, config, state machine, controller override, handback, head-command gate, suspend conditions, stationary-only gate, status, API, dependency, provenance, calibration, acceptance all have a task.
- Type consistency: `bearing` is normalized `(error_x, error_y)` everywhere in the main process; `HeadTracking.compute` converts to degrees. Head arrays are always ID30–33 order. `target[10:14]` is the write point.
- Review Focus tests are placed in Tasks 2, 3, 5, 7, and 8.
- The plan intentionally does not include the actual image/box rendering or a cockpit toggle; those are follow-ups.
