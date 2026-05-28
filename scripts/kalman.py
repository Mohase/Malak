#!/usr/bin/env python3
"""
Lightweight Kalman filter helper for smoothing CSI position predictions.

State: [cx, cy, vx, vy]   Observation: [cx, cy]
When conf < 0.4, predict-only (no measurement update).

No CLI — imported by evaluate_detector.py and live_detector.py.
"""

import numpy as np

DT = 1.0 / 29.0   # ~video frame rate

_F = np.array([
    [1, 0, DT, 0],
    [0, 1, 0, DT],
    [0, 0, 1,  0],
    [0, 0, 0,  1],
], dtype=np.float64)

_H = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0],
], dtype=np.float64)

_Q = np.diag([1e-4, 1e-4, 1e-3, 1e-3])
_R = np.diag([0.02, 0.02])
_P0 = np.eye(4) * 0.1


def kalman_init() -> dict:
    return {
        "x": np.array([0.5, 0.5, 0.0, 0.0], dtype=np.float64),
        "P": _P0.copy(),
    }


def kalman_update(state: dict, cx: float, cy: float, conf: float) -> tuple:
    x = state["x"]
    P = state["P"]

    # predict
    x = _F @ x
    P = _F @ P @ _F.T + _Q

    if conf >= 0.4:
        z = np.array([cx, cy], dtype=np.float64)
        S = _H @ P @ _H.T + _R
        K = P @ _H.T @ np.linalg.inv(S)
        x = x + K @ (z - _H @ x)
        P = (np.eye(4) - K @ _H) @ P

    state["x"] = x
    state["P"] = P
    return float(x[0]), float(x[1])
