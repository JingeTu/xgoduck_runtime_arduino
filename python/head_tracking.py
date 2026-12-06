"""Pure head tracking, lost-face return, and handback state machine."""

import math

HEAD_HOME_DEG = (20.0, 20.0, 0.0, 0.0)


def bearing_deg(error_x, error_y, hfov_deg, vfov_deg):
    def axis(error, fov):
        return math.degrees(math.atan(error * math.tan(math.radians(fov / 2.0))))
    return axis(error_x, hfov_deg), axis(error_y, vfov_deg)


def _clamp(value, low, high):
    return max(low, min(high, value))


class HeadTracking:
    def __init__(self, config, control_period, home_deg=HEAD_HOME_DEG):
        self.config = dict(config)
        self.control_period = float(control_period)
        self.pitch_slew_dps = float(self.config.get('pitch_slew_dps', self.config['max_slew_dps']))
        self.home = tuple(float(v) for v in home_deg)
        self._last = None
        self._override = False
        self._state = 'idle'
        self._lost_since = None
        self._lost_s = 0.0
        self._suspended_reason = None

    @property
    def _step(self):
        return float(self.config['max_slew_dps']) * self.control_period

    @property
    def _steps(self):
        pitch = self.pitch_slew_dps * self.control_period
        return pitch, pitch, self._step, self._step

    def _limits(self):
        c = self.config
        return ((c['neck_min_deg'], c['neck_max_deg']),
                (c['head_pitch_min_deg'], c['head_pitch_max_deg']),
                (c['yaw_min_deg'], c['yaw_max_deg']),
                (None, None))

    def _clamp_goal(self, values):
        return [value if low is None else _clamp(value, low, high)
                for value, (low, high) in zip(values, self._limits())]

    def _slew(self, goal):
        out = []
        for current, target, step in zip(self._last, goal, self._steps):
            delta = target - current
            out.append(current + max(-step, min(step, delta)))
        self._last = out
        return list(out)

    def _handback(self, policy_head, reason):
        self._suspended_reason = reason
        if not self._override or self._last is None:
            self._state = 'suspended'
            return None
        goal = [float(v) for v in policy_head]
        out = self._slew(goal)
        self._state = 'handoff'
        if max(abs(out[i] - goal[i]) for i in range(4)) <= self.config['deadband_deg']:
            self._override = False
        return out

    def _hold(self):
        self._state = 'hold'
        return list(self._last)

    def _return_home(self):
        self._state = 'return'
        home = list(self.home)
        ticks = max(1.0, float(self.config['return_time_s']) / self.control_period)
        distance = max(abs(self._last[i] - home[i]) for i in range(4))
        out = []
        for current, target, max_step in zip(self._last, home, self._steps):
            step = min(max_step, distance / ticks) if distance > 0 else max_step
            out.append(current + max(-step, min(step, target - current)))
        self._last = out
        if max(abs(out[i] - home[i]) for i in range(4)) <= self.config['deadband_deg']:
            self._override = False
            self._state = 'idle'
            return None
        return list(out)

    def compute(self, policy_head, measured_head, error, now, *,
                enabled, suspended_reason):
        if len(policy_head) != 4 or len(measured_head) != 4:
            raise ValueError('head vectors must have four axes')
        measured = [float(v) for v in measured_head]
        if not enabled or suspended_reason is not None:
            reason = suspended_reason or ('disabled' if not enabled else None)
            return self._handback(policy_head, reason)

        self._suspended_reason = None
        if error is None:
            if self._lost_since is None:
                self._lost_since = now
            self._lost_s = max(0.0, now - self._lost_since)
            if not self._override or self._last is None:
                self._state = 'idle'
                return None
            if (self._lost_s < self.config['lost_hold_s']
                    or self._lost_s < self.config['lost_return_s']):
                return self._hold()
            return self._return_home()

        self._lost_since = None
        self._lost_s = 0.0
        if not self._override or self._last is None:
            self._override = True
            self._last = list(measured)

        yaw_bearing, pitch_bearing = bearing_deg(
            error[0], error[1], self.config['hfov_deg'], self.config['vfov_deg'])
        pitch_delta = float(self.config['sign_pitch']) * pitch_bearing
        split = float(self.config['pitch_split'])
        desired = self._clamp_goal([
            measured[0] + split * pitch_delta,
            measured[1] + (1.0 - split) * pitch_delta,
            measured[2] + float(self.config['sign_yaw']) * yaw_bearing,
            self.home[3],
        ])
        self._state = 'tracking'
        if max(abs(desired[i] - self._last[i]) for i in range(3)) < self.config['deadband_deg']:
            return list(self._last)
        return self._slew(desired)

    def status(self):
        return {
            'state': self._state,
            'override': self._override,
            'target': list(self._last) if self._last is not None else None,
            'suspended_reason': self._suspended_reason,
            'lost_s': self._lost_s,
        }
