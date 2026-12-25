"""Three RGB-D views of the 05 free-motion model, never a real camera.

Camera images, estimated self-occlusion and visible points all use one copy of
the accepted joints and jaw widths. Only one pending request is kept. Camera
age starts when the snapshot was submitted, not when rendering/retrieval ends.
"""
import threading
import time

import cv2
import numpy as np

from quest_s5_shelf.camera_stream import (
    HEIGHT, POINT, WIDTH, _Sensors, _Snapshot, _cloud_view, _fuse,
)
from .controls import TO_SHOULDERS


def _numbers(x, shape):
    a = np.array(x, copy=True)
    if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"Expected finite array of shape {shape}")
    return a.astype(float, copy=False)


def _request(state, sampled):
    if not isinstance(state, dict) or state.get("source") != "sim" or type(state.get("seq")) is not int:
        raise ValueError("Expected a simulation controller snapshot")
    q = _numbers(state.get("q"), (2, 6))
    gaps = _numbers(state.get("gaps"), (2,))
    if np.any(gaps < 0) or np.any(gaps > 80.000001):
        raise ValueError("Invalid 05 finger opening")
    # No task geometry or target information is read. None selects the 05
    # free-motion table; 53 deg is the pilot's hypothetical downward mount.
    snap = _Snapshot(q.ravel(), gaps, None, state["seq"], 53, True, sampled)
    meta = dict(source="sim", bodies=_numbers(state.get("bodies"), (512,)).tolist(),
                actual=_numbers(state.get("actual"), (2, 7)).tolist(),
                q=q.tolist(), gaps=gaps.tolist(), depth=[None]*3, pixels=[],
                force=[None, None], calibratedForce=[False, False],
                cloudSource="sim-rgbd-top-left-right")
    return snap, meta


def _render(renderer, snap, meta):
    images, views = [], []
    for view in renderer.capture(snap):
        # _cloud_view back-projects depth only in front of the robot-only
        # depth image. It does not use IDs, object poses or a task state.
        views.append(_cloud_view(*view))
        rgb = view[0]
        if rgb.shape != (HEIGHT, WIDTH, 3):
            raise RuntimeError("Unexpected simulation image dimensions")
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError("Simulation JPEG encoding failed")
        images.append(buf.tobytes())
    if len(images) != 3:
        raise RuntimeError("Missing simulation camera")
    points = np.frombuffer(_fuse(views), dtype=POINT)
    cloud = np.empty((len(points), 6), dtype="<f4")
    cloud[:, :3] = points["xyz"] + TO_SHOULDERS
    cloud[:, 3:] = points["rgba"][:, :3] / 255.
    return dict(i=snap.seq, t=snap.sampled, images=images, cloud=cloud.tobytes(),
                complete=True, meta=meta)


class SimCamera:
    """Single GL owner. Call reset before switching sessions or reference frames."""
    def __init__(self):
        self._cv = threading.Condition()
        self._pending = self._frame = None
        self._epoch = 0
        self._closed = False
        self.error = ""
        self._thread = threading.Thread(target=self._run, name="S5 simulated RGB-D", daemon=True)
        self._thread.start()

    def _clear(self, reason=""):
        self._pending = self._frame = None
        self.error = reason
        self._epoch += 1
        self._cv.notify_all()

    def reset(self):
        with self._cv:
            self._clear()

    def submit(self, snapshot):
        sampled = time.monotonic()
        with self._cv:
            if self._closed:
                return False
            try:
                self._pending = _request(snapshot, sampled)
            except (TypeError, ValueError, OverflowError) as exc:
                self._clear(f"Invalid simulation camera input: {exc}")
                return False
            self._cv.notify()
            return True

    def get(self):
        with self._cv:
            return self._frame

    def _run(self):
        renderer = None
        earliest = 0.
        try:
            while True:
                with self._cv:
                    while not self._closed:
                        # Avoid quantizing the frame limiter to Windows'
                        # coarse monotonic tick. Packet times stay monotonic.
                        remaining = earliest - time.perf_counter()
                        if self._pending is None:
                            self._cv.wait()
                        elif remaining > 0:
                            self._cv.wait(remaining)
                        else:
                            break
                    if self._closed:
                        return
                    epoch = self._epoch
                try:
                    if renderer is None:
                        renderer = _Sensors()
                    # Loading the model can take longer than an input cycle.
                    # Retrieve the newest request after GL initialization.
                    with self._cv:
                        if self._closed:
                            return
                        if self._pending is None:
                            continue
                        epoch = self._epoch
                        snap, meta = self._pending
                        self._pending = None
                    now = time.perf_counter()
                    # Keep the cadence across a late scheduler wake-up but
                    # never catch up with a burst after a long idle interval.
                    earliest = max(earliest + 1/30, now + 1/60)
                    frame = _render(renderer, snap, meta)
                    with self._cv:
                        if self._epoch == epoch and not self._closed:
                            self._frame, self.error = frame, ""
                except Exception as exc:
                    with self._cv:
                        if self._epoch == epoch:
                            self._clear(f"{type(exc).__name__}: {exc}")
                    if renderer is not None:
                        renderer.close()
                        renderer = None
                    earliest = time.perf_counter() + .5
        finally:
            if renderer is not None:
                renderer.close()

    def close(self):
        with self._cv:
            self._closed = True
            self._clear()
        self._thread.join()
