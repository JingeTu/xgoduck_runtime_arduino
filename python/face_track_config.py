"""Face tracking calibration and limits, loaded from data/face-track.json."""

import json
import math
from pathlib import Path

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
    'pitch_slew_dps': 90.0,
    'deadband_deg': 1.5,
    'lost_hold_s': 0.3,
    'lost_return_s': 0.8,
    'return_time_s': 1.5,
    'sign_yaw': 1.0,
    'sign_pitch': 1.0,
    'pitch_split': 0.5,
}

_INT_FIELDS = {'detect_size', 'min_face_px'}
_ANGLE_FIELDS = {'yaw_min_deg', 'yaw_max_deg', 'neck_min_deg', 'neck_max_deg',
                 'head_pitch_min_deg', 'head_pitch_max_deg'}
_PAIRS = (('yaw_min_deg', 'yaw_max_deg'), ('neck_min_deg', 'neck_max_deg'),
          ('head_pitch_min_deg', 'head_pitch_max_deg'))


def _number(name, value, low=None, high=None, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a number')
    if integer and not isinstance(value, int):
        raise ValueError(f'{name} must be an integer')
    if not math.isfinite(value):
        raise ValueError(f'{name} must be finite')
    if low is not None and value < low:
        raise ValueError(f'{name} must be at least {low}')
    if high is not None and value > high:
        raise ValueError(f'{name} must be at most {high}')
    return int(value) if integer else float(value)


def validate_face_track_config(raw):
    if not isinstance(raw, dict):
        raise ValueError('face tracking config must be an object')
    unknown = set(raw) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f'unknown face tracking config: {sorted(unknown)}')
    merged = dict(DEFAULT_CONFIG, **raw)
    for name in _INT_FIELDS:
        merged[name] = _number(name, merged[name],
                               128 if name == 'detect_size' else 8,
                               640 if name == 'detect_size' else 200,
                               integer=True)
    for name in ('score_threshold', 'nms_threshold'):
        merged[name] = _number(name, merged[name], 0.0, 1.0)
    for name in ('hfov_deg', 'vfov_deg'):
        merged[name] = _number(name, merged[name], 20.0, 150.0)
    for name in _ANGLE_FIELDS:
        merged[name] = _number(name, merged[name], -180.0, 180.0)
    merged['max_slew_dps'] = _number('max_slew_dps', merged['max_slew_dps'], 10.0, 360.0)
    merged['pitch_slew_dps'] = _number('pitch_slew_dps', merged['pitch_slew_dps'], 10.0, 360.0)
    merged['deadband_deg'] = _number('deadband_deg', merged['deadband_deg'], 0.0, 10.0)
    merged['lost_hold_s'] = _number('lost_hold_s', merged['lost_hold_s'], 0.0, 2.0)
    merged['lost_return_s'] = _number('lost_return_s', merged['lost_return_s'], 0.0, 5.0)
    merged['return_time_s'] = _number('return_time_s', merged['return_time_s'], 0.2, 5.0)
    for name in ('sign_yaw', 'sign_pitch'):
        value = _number(name, merged[name], -1.0, 1.0)
        if value not in (-1.0, 1.0):
            raise ValueError(f'{name} must be -1 or 1')
        merged[name] = value
    merged['pitch_split'] = _number('pitch_split', merged['pitch_split'], 0.0, 1.0)
    for low, high in _PAIRS:
        if merged[low] >= merged[high]:
            raise ValueError(f'{low} must be less than {high}')
    if merged['lost_return_s'] < merged['lost_hold_s']:
        raise ValueError('lost_return_s must be at least lost_hold_s')
    return merged


def load_face_track_config(path=None):
    if path is None:
        return validate_face_track_config({})
    path = Path(path)
    if not path.is_file():
        return validate_face_track_config({})
    try:
        raw = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f'could not read {path}: {exc}') from exc
    return validate_face_track_config(raw)


def load_face_track_config_or_defaults(path=None):
    try:
        return load_face_track_config(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return validate_face_track_config({})
