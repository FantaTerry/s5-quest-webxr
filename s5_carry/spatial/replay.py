"""Portable, offline RGB-D playback. No recorder, actuator or robot connection.

index.bin is UTF-8 JSON with version, example, times (s), duration (s), K and
D. Each 000000.bin, 000001.bin, ... contains four little-endian uint32 lengths
(JSON and three JPEGs), their payloads in that order, then the top colour
camera's registered 848 x 480 little-endian uint16 Z in mm (0 unknown).
Names are derived exclusively from bounded indices. No archive, pickle or
file references. A locally exported take still contains private measurements.
"""
from __future__ import annotations

import copy
from io import BytesIO
import json
import math
from pathlib import Path
import struct
import threading

import cv2
import numpy as np
from PIL import Image

from . import sensors as s

W, H = 848, 480
NDEPTH = W * H * 2
HEADER = struct.Struct("<4I")
MAX_COUNT, MAX_INDEX, MAX_META, MAX_IMAGE = 36_000, 1_048_576, 65_536, 2_000_000


def _dump(obj):
    return json.dumps(obj, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()


def _file(root, name, limit):
    path = root / name
    if path.is_symlink() or not path.is_file() or path.resolve().parent != root:
        raise ValueError("Missing or indirect replay file")
    with path.open("rb") as f:
        data = f.read(limit+1)
    if not 0 < len(data) <= limit:
        raise ValueError("Replay file outside size limit")
    return data


def _object(data):
    try:
        obj = json.loads(data.decode("utf-8"))
    except (UnicodeError, RecursionError, ValueError) as e:
        raise ValueError("Invalid replay JSON") from e
    if not isinstance(obj, dict):
        raise ValueError("Missing replay object")
    return obj


def _number(v):
    if type(v) not in (float, int) or not -1e10 < v < 1e10:
        raise ValueError("Invalid replay number")
    return float(v)


def _list(a, size):
    if not isinstance(a, list) or len(a) != size:
        raise ValueError("Invalid replay channel count")
    return a


def _matches(m):
    result = []
    for row in _list(m, 2):
        if not isinstance(row, dict):
            raise ValueError("Invalid channel times")
        entry = {}
        for key in ("q", "ft", "tcp"):
            sample = row.get(key)
            if sample is None:
                entry[key] = None
            elif isinstance(sample, dict):
                entry[key] = dict(sample=s._integer(sample.get("sample"), "sample"),
                                  dt_ms=_number(sample.get("dt_ms")))
            else:
                raise ValueError("Invalid channel timestamp")
        result.append(entry)
    return result


def _meta(m, example):
    """Whitelist visual data. Even a file claiming calibration grants no trust."""
    if (not isinstance(m, dict) or m.get("frame") != s.FRAME
            or m.get("example") is not example):
        raise ValueError("Wrong coordinate frame or inconsistent example flag")
    bodies = s._matrix(m.get("bodies"), (512,), "bodies")
    transforms = bodies.reshape(32, 4, 4).transpose(0, 2, 1)
    rot = transforms[:, :3, :3]
    if (not np.allclose(transforms[:, 3], [0, 0, 0, 1], atol=1e-5)
            or not np.allclose(rot.transpose(0, 2, 1) @ rot, np.eye(3), atol=1e-5)
            or np.min(np.linalg.det(rot)) < .9999 or np.max(np.abs(transforms)) > 100):
        raise ValueError("Invalid FK transform")
    if m.get("bodyIds") != s.VALID_BODIES:
        raise ValueError("Unexpected FK body order")
    q = s._matrix(m.get("q"), (2, 6), "joint angles")
    wrist = [None if w is None else s._matrix(w, (6,), "raw wrench").tolist()
             for w in _list(m.get("wrench", [None, None]), 2)]
    pixels = s._matrix(m.get("pixels", [[424, 240]]*3), (3, 2), "markers")
    if np.any(pixels < 0) or np.any(pixels >= [W, H]):
        raise ValueError("Marker outside image")
    depth = [None if z is None else _number(z) for z in _list(m.get("depth", [None]*3), 3)]
    frames = [None if i is None else s._integer(i, "video index")
              for i in _list(m.get("cameraFrames", [None]*3), 3)]
    dt = [None if d is None else _number(d) for d in _list(m.get("cameraDtMs", [None]*3), 3)]
    return dict(source="replay", frame=s.FRAME, example=example, registered=False,
                tcpVerified=False, topVerified=False, force=[None, None], calibratedForce=[False]*2,
                wrench=wrist, gaps=[None, None], tcp=None, rot=None, q=q.tolist(),
                channelMatch=_matches(m.get("channelMatch")), bodies=bodies.tolist(),
                bodyIds=list(s.VALID_BODIES), top_T=s._pose(m.get("top_T")).tolist(),
                pixels=pixels.astype(int).tolist(), depth=depth, cameraFrames=frames, cameraDtMs=dt,
                cloudSource="top", registration="合成样例" if example else "离线回放，配准未核验")


def _pictures(images):
    for blob in _list(images, 3):
        if blob is None:
            continue
        if type(blob) is not bytes or not 0 < len(blob) <= MAX_IMAGE:
            raise ValueError("Invalid JPEG size")
        try:
            with Image.open(BytesIO(blob), formats=("JPEG",)) as image:
                if image.size != (W, H) or image.mode != "RGB":
                    raise ValueError("Expected an 848 x 480 colour JPEG")
                image.load()
        except (OSError, Image.DecompressionBombError) as exc:
            raise ValueError("Bad JPEG") from exc
    if not images[0]:
        raise ValueError("Missing primary colour image")


def _synthetic():
    """One stationary 05 scene, including a virtual force readout for UI checks."""
    from quest_s5_lab.teach_model import Sim
    from quest_s5_shelf.camera_stream import _Sensors, _Snapshot
    from .controls import TO_SHOULDERS
    sim = Sim()
    task = dict(kind="gauge", points=[[.55, .1, .98], [.55, -.1, .98]], widths=[48, 72])
    snap = _Snapshot(sim.q.ravel(), sim.gaps, task, 0, 53, True)
    renderer = _Sensors()
    try:
        views = list(renderer.capture(snap))
    finally:
        renderer.close()
    rgb, z, _, pos, axes, fovy, far = views[0]
    h, w = rgb.shape[:2]
    f = .5*h/np.tan(np.radians(.5*fovy))
    k = [[f*W/w, 0, (W-1)/2], [0, f*H/h, (H-1)/2], [0, 0, 1]]
    top = np.eye(4)
    top[:3, :3] = axes @ np.diag([1, -1, -1])
    top[:3, 3] = pos+TO_SHOULDERS
    cad = np.eye(4)
    cad[:3, 3] = TO_SHOULDERS
    mm = np.where((z > 0) & (z < min(65., .999*far)), np.rint(z*1000), 0).astype("<u2")
    zbytes = cv2.resize(mm, (W, H), interpolation=cv2.INTER_NEAREST_EXACT).tobytes()
    pictures = [s._jpeg(cv2.resize(v[0], (W, H))) for v in views]
    centers = [float(v[1][h//2, w//2]) for v in views]
    row = dict(frame=s.FRAME, example=True, top_T=top.tolist(), depth=centers,
               bodies=s._body_matrices(sim.s, sim.q, cad), bodyIds=s.VALID_BODIES,
               q=sim.q.reshape(2, 6).tolist(), cameraDtMs=[0.]*3)
    # Stay well inside the 250 ms discontinuity threshold even if one
    # duplicate sample is skipped on a slow browser.
    info = dict(version=1, example=True, times=[i/8 for i in range(48)],
                duration=6., K=k, D=[0.]*8)
    return info, (pictures, zbytes, row)


class Replay:
    """Replay(None) generates an explicitly synthetic diagnostic clip in memory."""
    def __init__(self, path=None):
        self._lock = threading.Lock()
        self._cached = self._sample = self._rays = None
        self._closed = False
        if path is None:
            info, self._sample = _synthetic()
        else:
            self._root = Path(path).resolve(strict=True)
            info = _object(_file(self._root, "index.bin", MAX_INDEX))
        times = info.get("times")
        if (s._integer(info.get("version"), "version") != 1 or type(info.get("example")) is not bool
                or not isinstance(times, list) or not 1 <= len(times) <= MAX_COUNT):
            raise ValueError("Invalid replay header")
        self.example = info["example"]
        self.count = len(times)
        self.times = s._matrix(times, (self.count,), "timestamps")
        self.times.setflags(write=False)
        self.duration = _number(info.get("duration"))
        if self.times[0] != 0 or np.any(np.diff(self.times) <= 0) or self.times[-1] >= self.duration:
            raise ValueError("Expected ordered frame times from zero, in seconds")
        self.k = s._matrix(info.get("K"), (3, 3), "K")
        self.d = s._matrix(info.get("D"), (8,), "D")
        if (not np.allclose(self.k[2], [0, 0, 1]) or min(self.k[0, 0], self.k[1, 1]) < 1.
                or np.max(np.abs(self.k)) > 1e6 or np.max(np.abs(self.d)) > 1e6):
            raise ValueError("Invalid intrinsics")
        self.read(0, cloud=False)

    def index(self, t):
        if not math.isfinite(t):
            raise ValueError("Invalid replay time")
        return int(np.clip(self.times.searchsorted(t, side="right")-1, 0, self.count-1))

    def _row(self, i):
        if self._sample is not None:
            pictures, z, base = self._sample
            m = dict(base, cameraFrames=[i]*3,
                     channelMatch=[dict(q=dict(sample=i, dt_ms=0), ft=dict(sample=i, dt_ms=0))]*2,
                     wrench=[[0, 6., -2., 0, 0, 0], [0, -6., -2., 0, 0, 0]])
            return m, pictures, z, True
        data = _file(self._root, f"{i:06d}.bin", HEADER.size+MAX_META+MAX_IMAGE*3+NDEPTH)
        if len(data) < HEADER.size:
            raise ValueError("Truncated frame")
        n, *sizes = HEADER.unpack_from(data)
        if (not 0 < n <= MAX_META or max(sizes) > MAX_IMAGE
                or len(data) != HEADER.size+n+sum(sizes)+NDEPTH):
            raise ValueError("Incorrect frame sizes")
        pos = HEADER.size+n
        row = _object(data[HEADER.size:pos])
        if (s._integer(row.get("i"), "frame") != i or _number(row.get("t")) != self.times[i]
                or type(row.get("complete")) is not bool):
            raise ValueError("Mismatched frame")
        images = []
        for size in sizes:
            images.append(data[pos:pos+size] or None)
            pos += size
        _pictures(images)
        return row.get("meta"), images, data[pos:], row["complete"]

    def _read(self, i):
        if self._closed:
            raise ValueError("Replay closed")
        if isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= i < self.count:
            raise IndexError("Frame outside replay")
        i = int(i)
        if self._cached is None or self._cached[0]["i"] != i:
            row, images, z, complete = self._row(i)
            m = _meta(row, self.example)
            m.update(K=self.k.tolist(), D=self.d.tolist())
            images = list(images)
            for j, image in enumerate(images):
                dt = m["cameraDtMs"][j]
                if j == 0 and (dt is None or abs(dt) > 25):
                    raise ValueError("Unsynchronized top image")
                if image is None or dt is None or abs(dt) > 25:
                    images[j] = None
                    m["cameraFrames"][j] = m["depth"][j] = m["cameraDtMs"][j] = None
            packet = dict(i=i, t=float(self.times[i]), meta=m, images=images,
                          complete=bool(complete and all(images)), cloud=b"")
            self._cached = packet, z
        return self._cached

    def read(self, i, cloud=True):
        with self._lock:
            p, z = self._read(i)
            if cloud and not p["cloud"]:
                rgb = cv2.imdecode(np.frombuffer(p["images"][0], np.uint8),
                                   cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                rays = s._field_rays(tuple(self.k.flat), tuple(self.d))
                p["cloud"] = s._cloud(rgb[:, :, ::-1], np.frombuffer(z, "<u2").reshape(H, W),
                                      np.asarray(p["meta"]["top_T"]), rays)
            result = copy.deepcopy(p)
            if not cloud:
                result["cloud"] = b""
            return result

    frame = read

    def read_depth(self, i):
        with self._lock:
            return self._read(i)[1]

    def ray_bytes(self):
        with self._lock:
            if self._closed:
                raise ValueError("Replay closed")
            if self._rays is None:
                xy = np.mgrid[:H, :W][::-1].transpose(1, 2, 0)
                uv = np.ascontiguousarray(xy, np.float32).reshape(-1, 1, 2)
                rays = cv2.undistortPoints(uv, self.k, self.d)
                if not np.isfinite(rays).all():
                    raise ValueError("Invalid optical ray")
                self._rays = rays.astype("<f4", copy=False).tobytes()
            return self._rays

    def close(self):
        with self._lock:
            self._closed = True
            self._cached = self._rays = self._sample = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def export(directory, rec, depth, start=0, count=None):
    """Write a new directory. The caller owns the readers. No existing files replaced."""
    if count is None:
        count = rec.count-start
    if (type(start) is not int or type(count) is not int or not 1 <= count <= MAX_COUNT
            or start < 0 or start+count > rec.count):
        raise ValueError("Invalid export range")
    times = (np.asarray(rec.times[start:start+count])-rec.times[start]).tolist()
    end = rec.duration if start+count == rec.count else rec.times[start+count]
    first = rec.read(start, cloud=False)["meta"]
    index = _dump(dict(version=1, times=times, duration=float(end-rec.times[start]),
                       K=first["K"], D=first["D"], example=first["example"]))
    if len(index) > MAX_INDEX or type(first["example"]) is not bool:
        raise ValueError("Invalid replay index")
    root = Path(directory)
    root.mkdir()
    for j, t in enumerate(times):
        i = j+start
        packet = rec.read(i, cloud=False)
        m = packet["meta"]
        if (packet["i"] != i or packet["t"] != rec.times[i]
                or m["K"] != first["K"] or m["D"] != first["D"]):
            raise ValueError("Frame or calibration changed")
        meta = _meta(m, first["example"])
        header = _dump(dict(i=j, t=t, complete=packet["complete"], meta=meta))
        _pictures(packet["images"])
        images = [blob or b"" for blob in packet["images"]]
        z = depth.read_depth(i) if hasattr(depth, "read_depth") else depth.read(i)
        if len(header) > MAX_META or not isinstance(z, bytes) or len(z) != NDEPTH:
            raise ValueError("Invalid replay payload")
        with (root/f"{j:06d}.bin").open("xb") as f:
            f.write(HEADER.pack(len(header), *map(len, images)))
            f.write(header)
            for image in images:
                f.write(image)
            f.write(z)
    # Publish the index only when every frame has been written.
    with (root/"index.bin").open("xb") as f:
        f.write(index)
    return root


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", type=Path, required=True, help="New directory for a synthetic clip")
    opts = parser.parse_args()
    with Replay(None) as sample:
        print(export(opts.example, sample, sample))
