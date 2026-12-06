"""Manage the face tracking worker subprocess and expose its latest detection."""

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

STALE_S = 0.3
DEFAULT_MEDIA_URL = 'http://127.0.0.1:9528'


class FaceTracker:
    def __init__(self, config, *, worker_cmd=None, media_url=None,
                 config_path=None, popen=subprocess.Popen, clock=time.monotonic):
        self.config = dict(config)
        self.worker_cmd = list(worker_cmd) if worker_cmd is not None else [
            sys.executable, '-u', str(Path(__file__).with_name('face_track_worker.py'))]
        self.media_url = media_url or os.environ.get('DUCK_MEDIA_URL', DEFAULT_MEDIA_URL)
        self.config_path = Path(config_path) if config_path else None
        self.popen = popen
        self.clock = clock
        self._lock = threading.Lock()
        self._enabled = False
        self._process = None
        self._thread = None
        self._latest = None
        self._received_at = None
        self._worker_alive = False
        self._last_error = ''

    @property
    def enabled(self):
        with self._lock:
            return self._enabled

    def enable(self):
        with self._lock:
            if self._enabled:
                return
            self._enabled = True
            self._last_error = ''
            self._latest = None
            self._received_at = None
        env = dict(os.environ)
        env['DUCK_MEDIA_URL'] = self.media_url
        if self.config_path is not None:
            env['DUCK_FACE_TRACK_CONFIG'] = str(self.config_path)
        env['OPENBLAS_NUM_THREADS'] = '1'
        env['OMP_NUM_THREADS'] = '1'
        try:
            process = self.popen(
                self.worker_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, bufsize=1, env=env)
        except Exception as exc:
            with self._lock:
                self._enabled = False
                self._last_error = str(exc)
            raise
        thread = threading.Thread(target=self._reader, args=(process,),
                                  name='face-track-reader', daemon=True)
        with self._lock:
            self._process = process
            self._thread = thread
            self._worker_alive = True
        thread.start()

    def disable(self):
        with self._lock:
            self._enabled = False
            process, thread = self._process, self._thread
            self._process = None
            self._thread = None
            self._worker_alive = False
            self._latest = None
            self._received_at = None
        if process is not None:
            try:
                if process.poll() is None:
                    process.terminate()
                process.wait(timeout=1)
            except Exception:
                try:
                    process.kill()
                    process.wait(timeout=1)
                except Exception:
                    pass
            try:
                if process.stdout is not None:
                    process.stdout.close()
            except Exception:
                pass
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1)

    def close(self):
        self.disable()

    def bearing(self, now=None):
        with self._lock:
            if self._latest is None or self._received_at is None:
                return None
            now = self.clock() if now is None else now
            if now - self._received_at > STALE_S:
                return None
            return (self._latest['error_x'], self._latest['error_y'])

    def status(self):
        with self._lock:
            latest = self._latest
            age_ms = ((self.clock() - self._received_at) * 1000.0
                      if self._received_at is not None else None)
            return {
                'enabled': self._enabled,
                'worker_alive': self._worker_alive,
                'face_found': latest is not None,
                'score': latest['score'] if latest else None,
                'box': list(latest['box']) if latest else None,
                'error_x': latest['error_x'] if latest else None,
                'error_y': latest['error_y'] if latest else None,
                'fps': latest['fps'] if latest else None,
                'detection_ms': latest['detect_ms'] if latest else None,
                'age_ms': age_ms,
                'last_error': self._last_error,
            }

    def _reader(self, process):
        try:
            for line in process.stdout:
                line = line.strip()
                if line:
                    self._handle_line(line)
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
        finally:
            with self._lock:
                if self._process is process:
                    self._process = None
                    self._worker_alive = False
                    self._latest = None
                    self._received_at = None
                    if self._enabled:
                        self._enabled = False
                        if not self._last_error:
                            self._last_error = 'worker exited'
            try:
                if process.stdout is not None:
                    process.stdout.close()
            except Exception:
                pass
            try:
                process.wait(timeout=1)
            except Exception:
                pass

    def _handle_line(self, line):
        try:
            row = json.loads(line)
        except (TypeError, json.JSONDecodeError) as exc:
            with self._lock:
                self._last_error = f'invalid worker output: {exc}'
            return
        if not isinstance(row, dict):
            with self._lock:
                self._last_error = 'invalid worker output'
            return
        with self._lock:
            if row.get('error'):
                self._last_error = str(row['error'])
                self._latest = None
                self._received_at = None
                return
            self._last_error = ''
            if not row.get('found'):
                self._latest = None
                self._received_at = None
                return
            required = ('box', 'score', 'error_x', 'error_y')
            if any(name not in row for name in required):
                self._last_error = 'worker detection is missing fields'
                self._latest = None
                self._received_at = None
                return
            self._latest = {
                'box': list(row['box']),
                'score': row['score'],
                'error_x': float(row['error_x']),
                'error_y': float(row['error_y']),
                'fps': row.get('fps'),
                'detect_ms': row.get('detect_ms'),
            }
            self._received_at = self.clock()
