"""Full resolution depth for the recorded top colour image.

The two WebGL textures use top-left row order. For pixel (u,v), multiply
(ray.x, ray.y, 1) by its optical Z in metres. Zero Z means no measurement.
This module neither loads a private recording on import nor writes a cache.
"""
from pathlib import Path
import threading
import zipfile

import cv2
import numpy as np


WIDTH, HEIGHT = 848, 480
SHAPE = HEIGHT, WIDTH


def _project(xyz, camera):
    """Nearest source sample per distorted colour pixel, in millimetres.

    Use the same float32 projection and rounding as the recorded PNGs.
    Multiple returns at a silhouette must not be averaged.
    """
    T = np.asarray(camera["T_color_from_depth"], np.float32)
    K = np.asarray(camera["color"]["K"], np.float32)
    D = np.asarray(camera["color"]["D"], np.float32)
    # Test bounds before the integer conversion so nonfinite or behind-camera
    # samples cannot create a spurious edge pixel.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        pts = xyz[xyz[:, :, 2] > 0] @ T[:3, :3].T + T[:3, 3]
        x, y, z = pts.T
        x, y = x/z, y/z
        k1, k2, p1, p2, k3, k4, k5, k6 = D
        r = x*x + y*y
        s = 1+r*(k1+r*(k2+k3*r))
        if k4 or k5 or k6:
            s /= 1+r*(k4+r*(k5+k6*r))
        xd = x*s + 2*p1*x*y + p2*(r+2*x*x)
        yd = y*s + p1*(r+2*y*y) + 2*p2*x*y
        u = np.rint(xd*K[0, 0] + K[0, 2])
        v = np.rint(yd*K[1, 1] + K[1, 2])
    valid = (u >= 0) & (u < WIDTH) & (v >= 0) & (v < HEIGHT) & (z > 0) & (z <= 65.535)
    image = np.full(WIDTH*HEIGHT, np.inf, np.float32)
    index = v[valid].astype(np.int32)*WIDTH + u[valid].astype(np.int32)
    np.minimum.at(image, index, z[valid])
    image[~np.isfinite(image)] = 0
    return np.rint(image * 1000).astype("<u2").reshape(SHAPE)


class Depth:
    """Independent, thread-safe reader for a sensors.Recording. Caller owns rec."""

    def __init__(self, rec, *, use_cache=True):
        self._rows = rec.src.SYNC
        self._cam = rec.src.CAMS["top"]
        self._path = Path(rec.src.SOURCE) / "top_xyz_m.npz"
        self._lock = threading.Lock()
        self._closed = False
        self._png = self._raw = self._rays = None
        self._last = self._data = None
        if use_cache:
            try:
                self._png = zipfile.ZipFile(self._path.parent.parent / "checks" / "rgb_top_depth.zip")
            except (OSError, zipfile.BadZipFile):
                pass

    def ray_bytes(self):
        """RG32F, little-endian normalized optical coordinates at RGB pixel centres."""
        with self._lock:
            if self._closed:
                raise ValueError("Depth reader closed")
            if self._rays is None:
                cam = self._cam["color"]
                xy = np.mgrid[:HEIGHT, :WIDTH][::-1].transpose(1, 2, 0)
                pixels = np.ascontiguousarray(xy, np.float32).reshape(-1, 1, 2)
                rays = cv2.undistortPoints(pixels, np.asarray(cam["K"], float),
                                           np.asarray(cam["D"], float))
                if not np.isfinite(rays).all():
                    raise ValueError("Invalid top camera calibration")
                self._rays = rays.astype("<f4", copy=False).tobytes()
            return self._rays

    def _read(self, i):
        row = self._rows[i]
        if int(row["top_frame"]) != i:
            raise ValueError("Top frame and sync row disagree")
        key = row["top_cloud"]
        if not key:
            return bytes(HEIGHT * WIDTH * 2)
        if self._png is not None:
            try:
                buf = np.frombuffer(self._png.read(str(i)), np.uint8)
                image = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
                if image is not None and image.shape == SHAPE and image.dtype == np.uint16:
                    return image.astype("<u2", copy=False).tobytes()
            except (KeyError, OSError, zipfile.BadZipFile, cv2.error):
                pass
        if self._raw is None:
            self._raw = np.load(self._path, allow_pickle=False)
        return _project(self._raw[key], self._cam).tobytes()

    def read(self, i):
        """R16UI, little-endian optical Z in mm at the specified colour sync row."""
        if isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= i < len(self._rows):
            raise IndexError("Frame outside the recording")
        with self._lock:
            if self._closed:
                raise ValueError("Depth reader closed")
            if self._last != i:
                self._data = self._read(int(i))
                self._last = int(i)
            return self._data

    def close(self):
        with self._lock:
            self._closed = True
            self._rays = self._data = None
            for src in (self._raw, self._png):
                if src is not None:
                    src.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
