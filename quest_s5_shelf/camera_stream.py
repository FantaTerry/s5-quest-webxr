"""05-compatible synthetic RGB-D stream for a shelf, with a model-based self mask.

Only the image renderer reads task geometry. The reconstruction receives RGB,
metric depth and a separate robot-only depth image at the measured pose.
The simulation assumes aligned depth, exact camera calibration, joint angles
and finger opening. The small erosion margin is illustrative. Calibration
or time errors can hide real surfaces or leak the robot into the cloud.
"""
from dataclasses import dataclass, field
import copy
import time

import cv2
import mujoco as mj
import numpy as np

from quest_s5_lab.camera_stream import (
    CAMERAS, HEADER, HEIGHT, MAX_POINTS, POINT, WIDTH,
    CameraStream as _PilotStream, _Sensors as _PilotSensors,
    _Snapshot as _PilotSnapshot, _environment as _pilot_environment,
)


SELF_MARGIN = .004  # m along camera Z, illustrative, not a real sensor guarantee
NEAR = .015
FAR = 2.
VOXEL = .006


@dataclass(frozen=True)
class _Snapshot(_PilotSnapshot):
    sampled: float = field(default_factory=time.monotonic)


def _environment(scene, task):
    if not task or task.get("kind") != "shelf":
        return _pilot_environment(scene, task)
    for prop in task["props"]:
        geom = scene.geoms[scene.ngeom]
        rotation = np.asarray(prop.get("rotation", np.eye(3)), dtype=float)
        mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_BOX, .5 * np.asarray(prop["size"]),
                        np.asarray(prop["center"], dtype=float), rotation.flatten(),
                        np.asarray((*prop["color"], 1.), dtype=np.float32))
        # mjv_initGeom leaves these fields untouched in reused scene slots.
        # MuJoCo 3.4 depth rendering skips segid=-1 even when RGB is visible.
        # A single non-negative value includes every prop in the depth pass.
        # No per-object identity or ID image is returned to reconstruction.
        geom.objtype, geom.objid = mj.mjtObj.mjOBJ_UNKNOWN, -1
        geom.segid, geom.category = 0, mj.mjtCatBit.mjCAT_DECOR
        geom.transparent, geom.camdist = 0, 0.
        geom.specular = .05
        scene.ngeom += 1


def _valid_depth(depth, robot_depth, far):
    """Keep returns strictly in front of the nearest model silhouette.

    Unknown model pixels cannot establish visibility. A far-plane return in
    the model just means no robot here. In the observation it means no data.
    """
    reference = np.where(np.isfinite(robot_depth), robot_depth, 0.)
    reference = cv2.erode(reference, np.ones((3, 3), np.uint8))
    return (np.isfinite(depth) & (depth > NEAR) & (depth < min(FAR, far * .999))
            & (depth + SELF_MARGIN < reference))


def _cloud_view(rgb, depth, robot_depth, position, rotation, fovy, far):
    """Back-project visible samples in the base frame using OpenGL camera axes."""
    rows, cols = np.nonzero(_valid_depth(depth, robot_depth, far)[::2, ::2])
    rows *= 2
    cols *= 2
    z = depth[rows, cols]
    h, w = depth.shape
    f = .5 * h / np.tan(np.radians(.5 * fovy))
    rays = np.column_stack(((cols + .5 - w * .5) / f,
                            (h * .5 - rows - .5) / f, -np.ones_like(z)))
    xyz = (rays * z[:, None]) @ rotation.T + position
    # Static workspace crop only. No box, shelf or contact coordinates.
    x, y, z = xyz.T
    keep = ((x > .05) & (x < 1.2) & (np.abs(y) < .7) & (z > .50) & (z < 1.65))
    return xyz[keep], rgb[rows[keep], cols[keep]]


def _fuse(views):
    """One observed sample per 6 mm voxel. Do not reconstruct hidden faces."""
    if not views:
        return b""
    xyz, rgb = (np.concatenate(parts) for parts in zip(*views))
    i, j, k = np.floor(xyz.T / VOXEL).astype(np.int32)
    _, ids = np.unique(i * 1024**2 + j * 1024 + k, return_index=True)
    if len(ids) > MAX_POINTS:
        ids = ids[np.linspace(0, len(ids) - 1, MAX_POINTS, dtype=int)]
    points = np.empty(len(ids), dtype=POINT)
    points["xyz"] = xyz[ids]
    points["rgba"][:, :3] = rgb[ids]
    points["rgba"][:, 3] = 255
    return points.tobytes()


class _Sensors(_PilotSensors):
    def _depth(self):
        self.renderer.enable_depth_rendering()
        try:
            return self.renderer.render()
        finally:
            self.renderer.disable_depth_rendering()

    def capture(self, snapshot):
        """One synchronous trio. Yield RGB, scene and model depth, calibration."""
        d, m, renderer = self.scene.d, self.scene.m, self.renderer
        # The shelf has its own floor at Z=0. Drawing the model's infinite
        # plane there too would create alternating stripes at grazing angles.
        shelf = snapshot.task and snapshot.task.get("kind") == "shelf"
        m.geom("inspection_floor").rgba[3] = 0. if shelf else 1.
        d.qpos[self.scene.iq] = snapshot.q
        d.qpos[self.fingers] = snapshot.gaps[:, None] * .0005
        mj.mj_forward(m, d)
        if snapshot.tilt == 53:
            a = np.deg2rad(snapshot.tilt)
            c, s = np.cos(a), np.sin(a)
            d.cam_xmat[self.ids[0]] = [0, s, -c, -1, 0, 0, 0, c, s]
        far = m.vis.map.zfar * m.stat.extent
        for camera in self.ids:
            renderer.update_scene(d, camera=camera)
            renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
            # Render the robot before adding anything from the task.
            reference = self._depth() if snapshot.cloud else None
            _environment(renderer.scene, snapshot.task)
            image = renderer.render()
            depth = self._depth() if snapshot.cloud else None
            yield (image, depth, reference, d.cam_xpos[camera].copy(),
                   d.cam_xmat[camera].reshape(3, 3).copy(), m.cam_fovy[camera], far)

    def render(self, snapshot):
        images, clouds = [], []
        for view in self.capture(snapshot):
            images.append(view[0])
            if snapshot.cloud:
                clouds.append(_cloud_view(*view))
        bgr = cv2.cvtColor(np.concatenate(images, axis=1), cv2.COLOR_RGB2BGR)
        ok, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 86])
        if not ok:
            raise RuntimeError("Camera strip encoding failed")
        return data.tobytes() + b"\0" * (-data.size % 4), _fuse(clouds)


class CameraStream(_PilotStream):
    """Keep the 05 wire format. Re-reading a stale snapshot never resets its age."""
    def submit(self, q, gaps, task, seq, tilt=18, cloud=True):
        if tilt not in (18, 53):
            raise ValueError("Camera tilt must be 18 or 53")
        snap = _Snapshot(np.array(q, copy=True), np.array(gaps, copy=True),
                         copy.deepcopy(task), int(seq), int(tilt), bool(cloud))
        with self._cv:
            old = self._pose
            if old and (old.tilt, old.cloud) != (snap.tilt, snap.cloud):
                self._frame = None
            self._pose = snap
            self._cv.notify()

    def _run(self):
        renderer, rendered, next_frame = None, None, 0.
        try:
            while True:
                with self._cv:
                    while not self._closed:
                        now = time.monotonic()
                        if self._pose is None or self._pose is rendered or now >= self._demand_until:
                            self._cv.wait()
                        elif now < next_frame:
                            self._cv.wait(next_frame - now)
                        else:
                            break
                    if self._closed:
                        return
                try:
                    if renderer is None:
                        renderer = _Sensors()
                    with self._cv:
                        snap = self._pose
                    next_frame = time.monotonic() + 1/18
                    jpeg, points = renderer.render(snap)
                    with self._cv:
                        if (self._pose.tilt, self._pose.cloud) == (snap.tilt, snap.cloud):
                            self._frame = snap, snap.sampled, jpeg, points
                        rendered = snap
                        self.error = ""
                except Exception as exc:
                    self.error = f"{type(exc).__name__}: {exc}"
                    if renderer is not None:
                        renderer.close()
                        renderer = None
                    next_frame = time.monotonic() + 2.
        finally:
            if renderer is not None:
                renderer.close()
