"""One bounded silent MP4 of the rendered simulation, with receipt verification."""
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
import threading
import time

import numpy as np

FPS = 12
SIDE = 832
SECONDS = 20
IDLE_TIMEOUT = SECONDS + 5.
MAX_FRAME = 240 * 1024
MAX_TOTAL = 20 * 1024 * 1024

# A 20 s recording should cover at least 19 s with several original images
# per second, including when the client uses its lower-rate fallback.
MIN_SPAN_MS = 19_000
MIN_SAMPLES = 60
MAX_GAP_MS = 1000
_FIELDS = ("gpu_fallback", "jpeg_fallback", "retries", "failed", "http_status",
           "max_gpu_ms", "max_jpeg_ms", "max_send_ms")


def _stats(data):
    """Only retain bounded counters. No URLs, headset or device identifiers."""
    try:
        stats = json.loads(data) if isinstance(data, str) and len(data) < 512 else None
    except (ValueError, RecursionError):
        return {}
    if not isinstance(stats, dict):
        return {}
    return {k: stats[k] for k in _FIELDS
            if type(stats.get(k)) is int and 0 <= stats[k] <= 120_000}


class EyeClip:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.lock = threading.Lock()
        self._reset(None)

    def _reset(self, uid):
        self.owner = uid
        self.writer = self.path = self.previous = None
        self.count = self.received = self.samples = 0
        self.first_ms = self.last_ms = self.max_gap_ms = 0
        self.last_slot = -1
        self.stage, self.reason = "idle", ""
        self.last = 0.
        self.client_stats = {}

    def summary(self, uid=None):
        with self.lock:
            if uid is not None and uid != self.owner:
                return dict(stage="idle", frames=0, received_frames=0, span_ms=0,
                            reason="no_frames")
            return dict(stage=self.stage, frames=self.count, received_frames=self.samples,
                        span_ms=self.last_ms-self.first_ms, max_gap_ms=self.max_gap_ms,
                        reason=self.reason, diagnostics=self.client_stats.copy())

    def _verify(self):
        import cv2
        cap = cv2.VideoCapture(str(self.path))
        try:
            if not cap.isOpened() or round(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != self.count:
                return False
            for i in ((0,) if self.count==1 else (0, self.count-1)):
                if i and not cap.set(cv2.CAP_PROP_POS_FRAMES, i):
                    return False
                ok, frame = cap.read()
                if not ok or frame.shape != (SIDE, SIDE, 3):
                    return False
            return True
        finally:
            cap.release()

    def _finish(self, reason=""):
        if self.writer is None:
            return
        writer, self.writer = self.writer, None
        self.previous = None
        self.stage, self.reason = "error", "encode"
        try:
            writer.release()
            if not self.count or not self._verify():
                self.reason = "decode"
                return
        except Exception:
            self.reason = "verify"
            return
        # Never infer success from output length alone. Repeated images used
        # to preserve the frame clock are excluded from the source count.
        self.stage = "partial"
        if self.samples < 2:
            self.reason = "single_frame"
        elif reason:
            self.reason = reason
        elif self.last_ms-self.first_ms < MIN_SPAN_MS:
            self.reason = "short_capture"
        elif self.max_gap_ms > MAX_GAP_MS:
            self.reason = "large_gap"
        elif self.samples < MIN_SAMPLES:
            self.reason = "low_rate"
        else:
            self.stage, self.reason = "saved", ""

    def finish(self, uid=None, timeout=None, client_stats=None):
        with self.lock:
            if uid is not None and uid != self.owner:
                return
            # A slow first upload must not close a still-active 20 s session.
            if timeout is not None and time.monotonic()-self.last < max(timeout, IDLE_TIMEOUT):
                return
            if client_stats:
                self.client_stats = _stats(client_stats)
            self._finish("timeout" if timeout is not None else "")

    def frame(self, uid, t_ms, data):
        if (type(uid) is not int or type(t_ms) is not int or not 0 <= t_ms < 1000*SECONDS
                or not 0 < len(data) <= MAX_FRAME):
            raise ValueError("invalid session, size or time")
        with self.lock:
            if uid == self.owner:
                # A lost HTTP acknowledgement may cause a retry. Ignore old
                # timestamps without advancing the clock or inflating coverage.
                if self.writer is None or t_ms <= self.last_ms:
                    return self.stage
                if self.received+len(data) > MAX_TOTAL:
                    self._finish("byte_limit")
                    return self.stage
            import cv2
            from PIL import Image
            # Reject a damaged packet without closing the whole movie.
            with Image.open(BytesIO(data), formats=["JPEG"]) as picture:
                if picture.size != (SIDE, SIDE):
                    raise ValueError("invalid shape")
                img = cv2.cvtColor(np.asarray(picture.convert("RGB")), cv2.COLOR_RGB2BGR)
            try:
                if uid != self.owner:
                    self._finish("interrupted")
                    self._reset(uid)
                    self.folder.mkdir(parents=True, exist_ok=True)
                    self.path = self.folder/f"{datetime.now():%Y%m%d-%H%M%S-%f}-eye.mp4"
                    self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"),
                                                  FPS, (SIDE, SIDE))
                    if not self.writer.isOpened():
                        raise OSError("video encoder unavailable")
                    self.stage, self.first_ms = "recording", t_ms
                self.last = time.monotonic()
                self.received += len(data)
                slot = (t_ms-self.first_ms)*FPS//1000
                if slot <= self.last_slot:
                    return self.stage
                if self.previous is not None:
                    gap = t_ms-self.last_ms
                    self.max_gap_ms = max(self.max_gap_ms, gap)
                    # Do not turn large gaps into seconds of fake still footage.
                    if gap <= MAX_GAP_MS:
                        for _ in range(self.last_slot+1, slot):
                            self.writer.write(self.previous)
                            self.count += 1
                self.writer.write(img)
                self.count += 1
                self.samples += 1
                self.last_ms, self.last_slot, self.previous = t_ms, slot, img
                if self.count >= FPS*SECONDS:
                    self._finish()
                return self.stage
            except Exception:
                if self.writer is not None:
                    self.writer.release()
                self.writer = self.previous = None
                self.stage, self.reason = "error", "encode"
                raise
