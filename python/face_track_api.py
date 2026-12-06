"""Validate the face tracking API body before touching motion state."""


def set_face_tracking(access, body):
    if not isinstance(body, dict):
        raise ValueError('request body must be an object')
    enabled = body.get('enabled')
    if not isinstance(enabled, bool):
        raise ValueError('enabled must be true or false')
    return access.set_face_tracking(enabled)
