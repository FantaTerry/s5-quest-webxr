"""Read-only source for the real 2026-12-25 take or an atomic local snapshot.

Coordinates are metres, +X forward, +Y left, +Z up. A_T_B maps B to A.
TCP rotations and camera matrices are row arrays. Only WebGL bodies are a
flat list of 32 column-major 4x4 matrices (IDs 44..75, only 44..50 and
60..66 are displayed for this take). Raw force readings never drive a model.

Run python -B -m s5_carry.spatial.sensors --prepare for the optional local
preview cache. It contains private image data. Do not distribute this cache.
"""
from __future__ import annotations

import base64
import copy
import csv
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
import zipfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
TAKE = HERE.parent / "real_1225"
CACHE = HERE / "cache" / "real-1225.zip"
FRAME = "s5-midpoint-x-forward-y-left-z-up-m"
SIDES = ("left", "right")
CAMS = ("top", "left_wrist", "right_wrist")
VALID_BODIES = [*range(44, 51), *range(60, 67)]
CACHE_VERSION = 1


def _matrix(value, shape, name):
    try:
        raw = np.asarray(value)
        if raw.shape != shape or raw.dtype.kind not in "iuf" or not np.isfinite(raw).all():
            raise ValueError(name)
        return raw.astype(float)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("Invalid " + name) from exc


def _rotation(value):
    mat = _matrix(value, (3, 3), "rotation")
    if not np.allclose(mat.T @ mat, np.eye(3), atol=1e-5) or np.linalg.det(mat) < 0.9999:
        raise ValueError("Expected a proper rotation")
    return mat


def _pose(value):
    pose = _matrix(value, (4, 4), "transform")
    _rotation(pose[:3, :3])
    if not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-7):
        raise ValueError("Invalid homogeneous transform")
    return pose


def _body_matrices(scene, q, world_T_cad):
    """FK only. The unknown fingers, camera mounts and tool meshes must be hidden."""
    scene.fk(np.asarray(q).reshape(12))
    bodies = np.tile(np.eye(4), (32, 1, 1))
    bodies[:, :3, :3] = scene.d.xmat[44:76].reshape(-1, 3, 3)
    bodies[:, :3, 3] = scene.d.xpos[44:76]
    return (world_T_cad @ bodies).transpose(0, 2, 1).round(7).ravel().tolist()


def _jpeg(rgb):
    ok, data = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("JPEG encode failed")
    return data.tobytes()


def _rays(k, d, width=848, height=480):
    # Registered depth is indexed by the *distorted RGB* pixel.
    y, x = np.mgrid[:height:3, :width:3].reshape(2, -1)
    uv = np.column_stack((x, y)).astype(np.float32)
    xy = cv2.undistortPoints(uv, np.asarray(k, float), np.asarray(d, float)).reshape(-1, 2)
    return y, x, np.column_stack((xy, np.ones(len(xy), np.float32)))


@lru_cache(maxsize=4)
def _field_rays(k, d):
    return _rays(np.array(k).reshape(3, 3), np.array(d))


def _cloud(rgb, depth_mm, world_T_camera, ray_table):
    v, u, rays = ray_table
    z = depth_mm[v, u].astype(np.float32) * .001
    p = rays * z[:, None]
    # Camera-local crop only. Do not infer occluded surfaces or fuse the wrists
    # using the calibration of a single static box.
    mask = ((z >= .20) & (z < 1.40) & (np.abs(p[:, 0]) <= .65)
            & (np.abs(p[:, 1]) <= .35))
    a = np.empty((np.count_nonzero(mask), 6), dtype="<f4")
    a[:, :3] = p[mask] @ world_T_camera[:3, :3].T + world_T_camera[:3, 3]
    a[:, 3:] = rgb[v[mask], u[mask]] / 255.
    return a.tobytes()


def _source_id(src):
    # Include source characteristics and calibration/measurement content.
    h = hashlib.sha256(str(CACHE_VERSION).encode())
    for path in sorted(src.SOURCE.glob("*")):
        if path.is_file():
            stat = path.stat()
            h.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    for name in ("alignment.json", "model_check.json", "rgb_view/measurements.csv"):
        h.update((TAKE / name).read_bytes())
    return h.hexdigest()


class Recording:
    """Read a single original sync row, no interpolation, imitation or control.

    read(i) returns {i,t,complete,images,cloud,meta}. t is the original
    top-colour timestamp in seconds from the recording start, not a host clock.
    images are three JPEG byte strings (top, left, right), None if absent.
    cloud is packed little-endian float32 XYZ RGB, colours in [0,1].
    """
    def __init__(self, use_cache=True):
        from ..real_1225 import measured
        self.src = measured
        self.count = len(measured.SYNC)
        timing = json.loads((measured.SOURCE / "summary.json").read_text("utf8"))["timing"]
        self.duration = float(timing["duration"])
        self.times = np.array([int(row["t_ns"]) * 1.e-9 for row in measured.SYNC])
        if self.count != 899 or np.any(np.diff(self.times) <= 0):
            raise ValueError("Expected the December 25 take in capture order")
        self._id = _source_id(measured)
        self._lock = threading.Lock()
        self._closed = False
        self._archive = self._raw = self._depth = None
        if use_cache and CACHE.is_file():
            try:
                with zipfile.ZipFile(CACHE) as cache:
                    match = cache.read("source").decode() == self._id
                if match:
                    self._archive = zipfile.ZipFile(CACHE)
                    return
            except (KeyError, OSError, zipfile.BadZipFile):
                pass
        self._setup_raw(timing)

    @property
    def cached(self):
        return self._archive is not None

    def _setup_raw(self, timing):
        from quest_s5_lab.routes import Scene
        from ..real_1225 import depth_video
        src = self.src
        info = json.loads((TAKE / "alignment.json").read_text("utf8"))
        self.top = _pose(info["user1_T_color"]["top"])
        self.cad = _pose(info["user1_T_CAD"])
        self.scene = Scene()
        if self.scene.hash != json.loads((TAKE / "model_check.json").read_text("utf8"))["model_xml_sha256"]:
            raise ValueError("The model used for registration changed")
        self.cam = src.CAMS["top"]["color"]
        self.rays = _rays(self.cam["K"], self.cam["D"])
        with depth_video.MEASURE.open(encoding="utf8", newline="") as f:
            self.measures = list(csv.DictReader(f))
        self._channels = {}
        for side in SIDES:
            arm = src.ARMS[side]
            self._channels[side] = {
                channel: np.array([int(row[channel + "_ns"]) - timing["start_mono_ns"]
                                   for row in arm], dtype=np.int64)
                for channel in ("q", "tcp", "ft")
            }
            if any(np.any(np.diff(times) <= 0) for times in self._channels[side].values()):
                raise ValueError("Nonmonotonic channel")
        self._raw = src.Recording()
        if depth_video.CACHE.is_file():
            self._depth = zipfile.ZipFile(depth_video.CACHE)

    def index(self, t):
        if not math.isfinite(t):
            raise ValueError("Invalid replay time")
        return int(np.clip(self.times.searchsorted(t, side="right") - 1, 0, self.count - 1))

    def _meta(self, i):
        src = self.src
        row, measures = src.SYNC[i], self.measures[i]
        if row["t_ns"] != measures["t_ns"] or int(measures["top_frame"]) != i:
            raise ValueError("Depth table does not match the image")
        ns = int(row["t_ns"])
        q, tcp, rot, wrench, matches = [], [], [], [], []
        for side in SIDES:
            # A single SDK cycle reads the channels at different times. Use
            # each channel's midpoint in the common host clock for playback.
            match = {}
            for channel, times in self._channels[side].items():
                k = int(np.argmin(np.abs(times - ns)))
                match[channel] = dict(sample=k, dt_ms=float(times[k] - ns) / 1.e6)
            matches.append(match)
            t = src.ARMS[side][match["tcp"]["sample"]]
            f = src.ARMS[side][match["ft"]["sample"]]
            q.append(src.Q[side][match["q"]["sample"]].tolist())
            tcp.append([float(t[axis + "_mm"]) / 1000 for axis in "xyz"])
            rpy = [float(t["r" + axis + "_rad"]) for axis in "xyz"]
            rot.append(Rotation.from_euler("xyz", rpy).as_matrix().tolist())
            wrench.append([float(f[k]) for k in ("fx", "fy", "fz", "tx", "ty", "tz")]
                          if (f["ft_rc"], f["ft_status"], f["ft_error"]) == ("0", "1", "0") else None)
        pixels = [[int(measures[n + key]) for key in ("_x", "_y")] for n in CAMS]
        depth = [float(measures[n + "_z_mm"]) / 1000 if measures[n + "_z_mm"] else None for n in CAMS]
        if any(bool(row[n + "_cloud"]) != (d is not None) for n, d in zip(CAMS, depth)):
            raise ValueError("Depth presence mismatch")
        return dict(source="real-1225", frame=FRAME, example=False, registered=False, tcpVerified=False,
                    topVerified=False, calibratedForce=[False, False], force=[None, None], wrench=wrench,
                    q=q, tcp=tcp, rot=rot, channelMatch=matches, top_T=self.top.tolist(),
                    K=self.cam["K"], D=self.cam["D"], depth=depth, pixels=pixels, gaps=[None, None],
                    cameraFrames=[int(row[n+"_frame"]) if row[n+"_frame"] else None for n in CAMS],
                    cameraDtMs=[float(row[n+"_dt_ms"]) if row[n+"_frame"] else None for n in CAMS],
                    bodies=_body_matrices(self.scene, q, self.cad), bodyIds=VALID_BODIES,
                    registration="单姿态估计，TCP 公共系未核验，腕力未补偿", cloudSource="top")

    def _uncached(self, i, cloud):
        from ..real_1225 import depth_video
        imgs, _ = self._raw.read(i, ())
        jpeg = [_jpeg(imgs[n]) if n in imgs else None for n in CAMS]
        points = b""
        if cloud:
            if self._depth is None:
                # Full original recording also works without the derived z-buffer ZIP.
                key = self.src.SYNC[i]["top_cloud"]
                depth = np.rint(depth_video.project(self._raw.npz["top"][key], "top") * 1000).astype(np.uint16)
            else:
                depth = depth_video.depth_at(self._depth, i)
            points = _cloud(imgs["top"], depth, self.top, self.rays)
        return jpeg, points, self._meta(i)

    def read(self, i, cloud=True):
        if isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= i < self.count:
            raise IndexError("Frame outside the recording")
        i = int(i)
        with self._lock:
            if self._closed:
                raise ValueError("Closed source")
            zf = self._archive
            if zf is None:
                jpeg, points, meta = self._uncached(i, cloud)
            else:
                jpeg = [zf.read(f"{i}/{j}") or None for j in range(3)]
                points = zf.read(f"{i}/cloud") if cloud else b""
                meta = json.loads(zf.read(f"{i}/meta"))
        return dict(i=i, t=float(self.times[i]), complete=self.src.SYNC[i]["complete"] == "1",
                    images=jpeg, cloud=points, meta=meta)

    frame = read

    def close(self):
        with self._lock:
            self._closed = True
            for reader in (self._raw, self._depth, self._archive):
                if reader is not None:
                    reader.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def prepare():
    """Build an indexed, atomic cache. No source files are written."""
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with Recording(use_cache=False) as rec:
        with tempfile.NamedTemporaryFile(dir=CACHE.parent, suffix=".part", delete=False) as tmp:
            path = Path(tmp.name)
        try:
            with zipfile.ZipFile(path, "w") as zf:
                for i in range(rec.count):
                    packet = rec.read(i)
                    for j, image in enumerate(packet["images"]):
                        zf.writestr(f"{i}/{j}", image or b"")
                    zf.writestr(f"{i}/cloud", packet["cloud"])
                    zf.writestr(f"{i}/meta", json.dumps(packet["meta"], allow_nan=False,
                                ensure_ascii=False, separators=(",", ":")).encode())
                zf.writestr("source", rec._id)
            path.replace(CACHE)
        finally:
            path.unlink(missing_ok=True)


def _integer(value, key):
    if type(value) is not int or value < 0:
        raise ValueError("Invalid " + key)
    return value


def _identifier(value):
    return isinstance(value, str) and 0 < len(value.strip()) <= 128


def compensated_force(world_R_tcp, raw, calibration):
    """External force acting on the tool, expressed in the common frame in N.

    Static gravity and additive transducer bias only. No inertial or torque
    correction. Requires a verified positive tool-on-sensor force convention.
    raw is [Fx,Fy,Fz,Tx,Ty,Tz] in sensor axes (N, N m). Positive +Z is up.
    A null field must not be coerced into a zero-force arrow.
    """
    c = calibration
    if (not isinstance(c, dict) or c.get("verified") is not True or not _identifier(c.get("id"))
            or c.get("convention") != "tool-on-sensor-N-Nm"):
        raise ValueError("Unverified force calibration")
    mass = c.get("massKg")
    if type(mass) not in (float, int) or not math.isfinite(mass) or mass < 0:
        raise ValueError("Invalid mass")
    bias = _matrix(c.get("biasN"), (3,), "force bias")
    rotation = _rotation(world_R_tcp) @ _rotation(c.get("tcp_R_sensor"))
    sensor = _matrix(raw, (6,), "wrench")[:3]
    ext = rotation @ (sensor - bias) - np.array([0., 0., -9.80665 * mass])
    if not np.all(np.isfinite(ext)):
        raise ValueError("Invalid force")
    return ext.tolist()


def example_snapshot(seq=0, now_ns=None):
    """Synthetic fixture for local display tests only. Never label as a measurement."""
    stamp = time.monotonic_ns() if now_ns is None else now_ns
    poses = [Rotation.from_euler("z", a, degrees=True).as_matrix() for a in (90., -90.)]
    mounting = Rotation.from_euler("x", 90., degrees=True).as_matrix()
    bias = np.array([1., 2., -3.])
    payload = dict(version=1, seq=seq, t_ns=stamp, frame=FRAME, example=True,
                   tcp=[[.80, .20, -.2], [.80, -.20, -.2]], rot=[r.tolist() for r in poses],
                   tcpVerified=True, calibrationId="example-only", wrist=[])
    for idx, r in enumerate(poses):
        external = np.array([0., 6. if idx == 0 else -6., -2.])
        raw = (r @ mounting).T @ (external + [0., 0., -9.80665]) + bias
        payload["wrist"].append(dict(t_ns=stamp, ok=True, quasiStatic=True,
                       wrench=raw.tolist()+[0., 0., 0.],
                       calibration=dict(id=f"example-{idx}", verified=True,
                           convention="tool-on-sensor-N-Nm", massKg=1., biasN=bias.tolist(),
                           tcp_R_sensor=mounting.tolist())))
    return payload


def _decode(text, depth=False):
    if not isinstance(text, str) or not 0 < len(text) < 2_500_000:
        raise ValueError("Expected a base64 image")
    data = base64.b64decode(text, validate=True)
    if not data.startswith(b"\x89PNG\r\n\x1a\n" if depth else b"\xff\xd8\xff"):
        raise ValueError("Unexpected image encoding")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    shape = (480, 848) if depth else (480, 848, 3)
    if img is None or img.shape != shape or img.dtype != (np.uint16 if depth else np.uint8):
        raise ValueError("Expected a registered 848x480 frame")
    return data, img


def _reading(row, now, stamp, max_age_ns):
    ts = _integer(row.get("t_ns"), "reading clock")
    return 0 <= now-ts < max_age_ns and abs(ts-stamp) <= 25_000_000


def _wrist(row, rotation, registered, now, stamp, max_age_ns):
    """An absent, untrusted or delayed sensor is unknown, not zero."""
    if not isinstance(row, dict) or row.get("ok") is not True:
        return None, None
    try:
        if not _reading(row, now, stamp, max_age_ns):
            return None, None
        raw = _matrix(row.get("wrench"), (6,), "wrench").tolist()
    except ValueError:
        return None, None
    if registered and row.get("quasiStatic") is True:
        try:
            return raw, compensated_force(rotation, raw, row.get("calibration"))
        except (TypeError, OverflowError, ValueError):
            pass
    return raw, None


def _cameras(data, meta, now, stamp, limit):
    images, depth_maps, dt = [None]*3, [None]*3, [None]*3
    cameras = data.get("cameras", [None]*3)
    if not isinstance(cameras, list) or len(cameras) != 3:
        raise ValueError("Expected [top, left_wrist, right_wrist]")
    for i, camera in enumerate(cameras):
        if camera is None:
            continue
        if not isinstance(camera, dict):
            raise ValueError("Invalid camera")
        if not _reading(camera, now, stamp, limit):
            continue
        images[i], bgr = _decode(camera.get("jpeg"))
        dt[i] = (camera["t_ns"]-stamp)/1.e6
        if i == 0:
            top_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if (not camera.get("depthPng") or camera.get("aligned") is not True
                or not _identifier(camera.get("calibrationId"))):
            continue
        t = _integer(camera.get("depth_ns"), "depth timestamp")
        if not 0 <= now-t < limit or abs(t-camera["t_ns"]) > 5_000_000:
            continue
        _, z = _decode(camera["depthPng"], depth=True)
        depth_maps[i] = z
        xy = camera.get("pixel", [424, 240])
        if (not isinstance(xy, list) or len(xy) != 2
                or not (5 <= _integer(xy[0], "u") < 843 and 5 <= _integer(xy[1], "v") < 475)):
            raise ValueError("Invalid depth marker")
        meta["pixels"][i] = xy
        u, v = xy
        region = z[v-5:v+6, u-5:u+6]
        values = region[region>0]
        if values.size >= 36 and np.ptp(np.percentile(values, [10, 90])) <= 35:
            meta["depth"][i] = float(np.median(values)) / 1000
    meta["cameraDtMs"] = dt
    points = b""
    if images[0] is not None and meta["registered"] and cameras[0].get("topVerified") is True:
        cam = cameras[0]
        if not _identifier(cam.get("calibrationId")):
            raise ValueError("Missing camera calibration ID")
        top = _pose(cam.get("top_T"))
        k = _matrix(cam.get("K"), (3, 3), "camera matrix")
        d = _matrix(cam.get("D"), (8,), "Brown-Conrady coefficients")
        if not np.allclose(k[2], [0, 0, 1]) or min(k[0, 0], k[1, 1]) <= 0:
            raise ValueError("Invalid camera intrinsics")
        meta.update(top_T=top.tolist(), K=k.tolist(), D=d.tolist(), topVerified=True)
        if depth_maps[0] is not None:
            points = _cloud(top_rgb, depth_maps[0], top, _field_rays(tuple(k.flat), tuple(d)))
            meta["cloudSource"] = "top"
    complete = bool(points) and all(a is not None and a.any() for a in depth_maps)
    dense = b""
    if meta["topVerified"] and depth_maps[0] is not None:
        dense = depth_maps[0].astype("<u2", copy=False).tobytes()
    return images, points, complete, dense


class Field:
    """Read a local, atomically replaced UTF-8 JSON. Never writes to hardware.

    Required fields: version=1, monotonically increasing integer seq, t_ns
    (this host's monotonic_ns, TCP capture time), frame=FRAME, tcp (2,3) m,
    rot (2,3,3), both ordered [left,right]. Registration also needs
    tcpVerified=true and non-empty calibrationId. See example_snapshot().

    Optional q (2,6) rad is co-sampled. To generate CAD overlays, set
    modelVerified=true and supply world_T_cad (4,4). Optional wrist array
    (see example) carries raw N and Nm, its own t_ns, ok, quasiStatic, and
    per-arm mounting + mass + offset. Each valid external force is a
    3-vector in the common frame, never an estimate of finger pressure.

    Optional cameras=[top,left,right], each null or {t_ns, jpeg (base64),
    depth_ns, depthPng (base64, 16-bit mm, 0 unknown), aligned:true,
    calibrationId, pixel:[u,v]}. 848x480, depth in the distorted colour
    optical frame. A registered top also carries topVerified:true,
    top_T (world_T_top_color), K (3,3), D (8 Brown-Conrady coefficients).
    No field defaults to the December recording or to a simulated result.
    """
    def __init__(self, path, max_age_ms=250):
        self.path = Path(path)
        if not 0 < max_age_ms <= 250:
            raise ValueError("Max snapshot age must be in (0,250] ms")
        self._age = int(max_age_ms*1.e6)
        self._seq = self._stamp = -1
        self._digest = self._scene = None
        self._packet = None
        self._expiry = -1
        self._lock = threading.Lock()

    def prepare_model(self):
        """Optional warmup before reading the first co-sampled joint frame."""
        if self._scene is None:
            from quest_s5_lab.routes import Scene
            self._scene = Scene()

    def read(self, now_ns=None):
        with self._lock:
            try:
                # A Windows atomic rename can briefly deny a concurrent open.
                # Only retry opening the actual file. Freshness and sequence
                # validation still run after the read. Never reuse an old blob.
                for attempt in range(3):
                    try:
                        stream = self.path.open("rb")
                        break
                    except PermissionError:
                        if attempt == 2:
                            raise
                        time.sleep(.002)
                with stream as source:
                    size = os.fstat(source.fileno()).st_size
                    if not 0 < size <= 14_000_000:
                        raise ValueError("Snapshot empty or too large")
                    blob = source.read(size+1)
                if len(blob) != size:
                    raise ValueError("Snapshot changed during read")
                digest = hashlib.sha256(blob).digest()
                now = time.monotonic_ns() if now_ns is None else _integer(now_ns, "host clock")
                if self._packet and self._digest == digest and self._stamp <= now < self._expiry:
                    out = copy.deepcopy(self._packet)
                    out["meta"]["ageMs"] = (now-self._stamp)*1.e-6
                    out["meta"]["remainingMs"] = (self._expiry-now)*1.e-6
                    return out
                raw = json.loads(blob.decode("utf-8-sig"))
                if not isinstance(raw, dict):
                    raise ValueError("Expected object")
                packet = self._read(raw, digest, now)
                # Camera and force samples can precede the TCP sample. Never
                # extend a subchannel's freshness by reusing a snapshot.
                deadlines = [raw["t_ns"] + self._age]
                for row in raw.get("wrist", []) + raw.get("cameras", []):
                    if isinstance(row, dict):
                        for key in ("t_ns", "depth_ns"):
                            ts = row.get(key)
                            if type(ts) is int and ts+self._age > now:
                                deadlines.append(ts if ts>now else ts+self._age)
                end = time.monotonic_ns() if now_ns is None else now
                if end - raw["t_ns"] >= self._age:
                    raise ValueError("Snapshot expired while decoding")
                self._expiry = min(deadlines)
                if end >= self._expiry:
                    raise ValueError("Sensor time boundary passed while decoding")
                packet["meta"]["ageMs"] = (end-raw["t_ns"])*1.e-6
                packet["meta"]["remainingMs"] = (self._expiry-end)*1.e-6
                self._seq, self._stamp, self._digest = raw["seq"], raw["t_ns"], digest
                self._packet = copy.deepcopy(packet)
                return packet
            except (OSError, TypeError, IndexError, OverflowError, KeyError, cv2.error) as exc:
                raise ValueError("Unavailable or invalid local snapshot") from exc

    def _read(self, row, digest, now):
        if row.get("frame") != FRAME or _integer(row.get("version"), "version") != 1:
            raise ValueError("Wrong frame or schema version")
        seq = _integer(row.get("seq"), "sequence")
        stamp = _integer(row.get("t_ns"), "timestamp")
        if not 0 <= now-stamp < self._age:
            raise ValueError("Stale or future snapshot")
        if (seq < self._seq or seq == self._seq and digest != self._digest
                or seq > self._seq and stamp <= self._stamp):
            raise ValueError("Reordered or replaced snapshot")
        tcp = _matrix(row.get("tcp"), (2, 3), "TCP positions").tolist()
        rot = _matrix(row.get("rot"), (2, 3, 3), "TCP rotations")
        for r in rot:
            _rotation(r)
        registered = row.get("tcpVerified") is True and _identifier(row.get("calibrationId"))
        wrist = row.get("wrist", [None, None])
        if not isinstance(wrist, list) or len(wrist) != 2:
            raise ValueError("Expected left and right wrist")
        signals = [_wrist(w, r, registered, now, stamp, self._age) for w, r in zip(wrist, rot)]
        q = bodies = None
        if row.get("q") is not None:
            q = _matrix(row["q"], (2, 6), "joint angles").tolist()
            if row.get("modelVerified") is True and registered:
                self.prepare_model()
                bodies = _body_matrices(self._scene, q, _pose(row.get("world_T_cad")))
        meta = dict(source="field", frame=FRAME, registered=registered, tcpVerified=registered,
                    calibrationId=row["calibrationId"] if registered else None,
                    example=row.get("example") is True, topVerified=False,
                    calibratedForce=[v is not None for _, v in signals],
                    force=[v for _, v in signals], wrench=[w for w, _ in signals],
                    q=q, tcp=tcp, rot=rot.tolist(), channelMatch=None,
                    top_T=None, K=None, D=None, depth=[None]*3, pixels=[[424, 240] for _ in CAMS],
                    gaps=[None, None], cameraFrames=[None]*3, bodies=bodies,
                    bodyIds=VALID_BODIES if bodies is not None else [],
                    registration="公共坐标由现场声明" if registered else "公共坐标未核验",
                    cloudSource=None, capture_ns=stamp, ageMs=(now-stamp)*1.e-6)
        images, cloud, complete, z16 = _cameras(row, meta, now, stamp, self._age)
        if z16:
            meta["zBytes"] = len(z16)
            # Display this exposure with its own matched readback, not a
            # separately polled (possibly newer) wrist or TCP.
            meta["reference"] = dict(actual=np.column_stack((tcp, Rotation.from_matrix(rot).as_quat())).tolist(),
                                     force=meta["force"])
        return dict(i=seq, t=stamp*1.e-9, complete=complete, images=images, cloud=cloud, meta=meta, z16=z16)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    if parser.parse_args().prepare:
        prepare()
        print(CACHE)
