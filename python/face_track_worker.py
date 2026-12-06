"""Face tracking worker: media-service frames -> detector -> JSON lines."""

import json
import os
from pathlib import Path
import sys
import time

FRAME_WIDTH = 640
FRAME_HEIGHT = 480
DEFAULT_MEDIA_URL = 'http://127.0.0.1:9528'
MODEL_PATH = Path(__file__).resolve().parent / 'models' / 'face_detection_yunet_2023mar.onnx'


class CameraUnavailable(RuntimeError):
    pass


class MediaFrameSource:
    def __init__(self, base_url, session=None, timeout=2.0):
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        if session is None:
            import requests
            session = requests.Session()
        self.session = session
        try:
            self.session.headers.update({'X-Device-Test': '1'})
        except Exception:
            pass

    def _request(self, method, path, **kwargs):
        try:
            return getattr(self.session, method)(
                f'{self.base_url}{path}', timeout=self.timeout, **kwargs)
        except Exception as exc:
            raise CameraUnavailable(str(exc)) from exc

    def ensure_started(self):
        response = self._request('post', '/api/camera/start', json={})
        if response.status_code != 200:
            raise CameraUnavailable(f'camera start failed: HTTP {response.status_code}')

    def camera_running(self):
        response = self._request('get', '/api/status')
        if response.status_code != 200:
            return False
        try:
            return bool(response.json().get('camera', {}).get('running'))
        except Exception:
            return False

    def read_jpeg(self):
        response = self._request('get', '/api/camera/frame')
        if response.status_code == 503:
            if not self.camera_running():
                self.ensure_started()
                response = self._request('get', '/api/camera/frame')
            if response.status_code == 503:
                raise CameraUnavailable('camera stopped')
        if response.status_code != 200 or not response.content:
            raise CameraUnavailable(f'camera frame failed: HTTP {response.status_code}')
        return response.content


def decode_jpeg(jpeg):
    import cv2
    import numpy as np
    frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError('invalid JPEG frame')
    return frame


def scale_face_rows(rows, input_size, width=FRAME_WIDTH, height=FRAME_HEIGHT):
    scale_x = width / float(input_size)
    scale_y = height / float(input_size)
    scaled = []
    for row in rows:
        row = list(row)
        if len(row) >= 4:
            row[0] *= scale_x
            row[1] *= scale_y
            row[2] *= scale_x
            row[3] *= scale_y
        for index in range(4, min(len(row) - 1, 14), 2):
            row[index] *= scale_x
            if index + 1 < len(row) - 1:
                row[index + 1] *= scale_y
        scaled.append(row)
    return scaled


class FaceDetector:
    def __init__(self, model_path, input_size, score_threshold, nms_threshold):
        import cv2
        self._size = int(input_size)
        self._detector = cv2.FaceDetectorYN.create(
            str(model_path), '', (self._size, self._size),
            float(score_threshold), float(nms_threshold), 5000)

    def detect(self, jpeg):
        import cv2
        frame = decode_jpeg(jpeg)
        small = cv2.resize(frame, (self._size, self._size))
        self._detector.setInputSize((self._size, self._size))
        _, faces = self._detector.detect(small)
        return [] if faces is None else scale_face_rows(faces.tolist(), self._size)


def select_face(faces, previous_center=None, min_face_px=24):
    candidates = []
    for face in faces or []:
        if len(face) < 5:
            continue
        x, y, w, h = (float(v) for v in face[:4])
        if min(w, h) < min_face_px:
            continue
        candidates.append((x, y, w, h, face))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[2] * item[3], reverse=True)
    best = candidates[0]
    if previous_center is not None:
        px, py = previous_center
        largest = best[2] * best[3]
        nearby = []
        for item in candidates:
            cx, cy = item[0] + item[2] / 2.0, item[1] + item[3] / 2.0
            if (abs(cx - px) <= FRAME_WIDTH * 0.25
                    and abs(cy - py) <= FRAME_HEIGHT * 0.25
                    and item[2] * item[3] >= largest * 0.7):
                nearby.append(item)
        if nearby:
            best = min(nearby, key=lambda item: (
                item[0] + item[2] / 2.0 - px) ** 2 + (item[1] + item[3] / 2.0 - py) ** 2)
    return list(best[4])


def error_from_box(box, width, height):
    x, y, w, h = (float(v) for v in box[:4])
    return ((x + w / 2.0 - width / 2.0) / (width / 2.0),
            (y + h / 2.0 - height / 2.0) / (height / 2.0))


def run_worker(source, detector, out, *, fps=15.0, stop_event=None, max_frames=None,
               min_face_px=24, max_failures=5, retry_delay=0.1):
    interval = 1.0 / fps
    frames = 0
    failures = 0
    started = time.monotonic()
    next_frame = started
    previous_center = None
    while not (stop_event is not None and stop_event.is_set()):
        begin = time.monotonic()
        try:
            jpeg = source.read_jpeg()
        except CameraUnavailable as exc:
            failures += 1
            out.write(json.dumps({
                'ts': time.monotonic(), 'found': False, 'box': None, 'score': None,
                'error_x': None, 'error_y': None, 'error': str(exc),
                'fatal': failures >= max_failures,
                'detect_ms': 0.0, 'fps': 0.0,
            }) + '\n')
            out.flush()
            if failures >= max_failures:
                raise
            if retry_delay > 0:
                time.sleep(retry_delay * failures)
            continue
        failures = 0
        faces = detector.detect(jpeg)
        box = select_face(faces, previous_center, min_face_px)
        detect_ms = (time.monotonic() - begin) * 1000.0
        now = time.monotonic()
        measured_fps = frames / max(1e-6, now - started)
        if box is not None:
            error_x, error_y = error_from_box(box, FRAME_WIDTH, FRAME_HEIGHT)
            previous_center = (box[0] + box[2] / 2.0, box[1] + box[3] / 2.0)
            row = {
                'ts': now, 'found': True,
                'box': [float(v) for v in box[:4]],
                'score': float(box[-1]) if len(box) > 4 else None,
                'error_x': error_x, 'error_y': error_y,
                'detect_ms': detect_ms, 'fps': measured_fps,
            }
        else:
            previous_center = None
            row = {
                'ts': now, 'found': False, 'box': None, 'score': None,
                'error_x': None, 'error_y': None,
                'detect_ms': detect_ms, 'fps': measured_fps,
            }
        out.write(json.dumps(row) + '\n')
        out.flush()
        frames += 1
        if max_frames is not None and frames >= max_frames:
            return
        next_frame += interval
        delay = next_frame - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        else:
            next_frame = time.monotonic()


def main(argv=None):
    from face_track_config import load_face_track_config_or_defaults
    config_path = os.environ.get('DUCK_FACE_TRACK_CONFIG')
    if not config_path:
        config_path = Path(__file__).resolve().parents[1] / 'data' / 'face-track.json'
    config = load_face_track_config_or_defaults(config_path)
    config['detect_size'] = int(os.environ.get('DUCK_FACE_DETECT_SIZE', config['detect_size']))
    config['score_threshold'] = float(os.environ.get('DUCK_FACE_SCORE', config['score_threshold']))
    source = MediaFrameSource(os.environ.get('DUCK_MEDIA_URL', DEFAULT_MEDIA_URL))
    try:
        import cv2
        cv2.setNumThreads(2)
        detector = FaceDetector(MODEL_PATH, config['detect_size'],
                                config['score_threshold'], config['nms_threshold'])
        run_worker(source, detector, sys.stdout, min_face_px=config['min_face_px'])
    except CameraUnavailable as exc:
        print(json.dumps({'found': False, 'error': str(exc)}), flush=True)
        return 2
    except Exception as exc:
        print(json.dumps({'found': False, 'error': str(exc), 'fatal': True}), flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
