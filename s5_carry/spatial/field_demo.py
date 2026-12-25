"""Opt-in, synthetic field snapshots for offline display tests only.

All imagery and kinematics come from one stationary 05 rendering. Wrist
loads are prescribed test vectors, independent of any simulated contact.
No recorded frames, files, hardware input or actuator output are used.
"""
from base64 import b64encode
from copy import deepcopy
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from . import sensors
from .controls import TO_SHOULDERS
from .intent import reference
from .replay import H, W, Replay


def snapshot_factory():
    """Render and encode once. Call the returned build(seq) at about 15 Hz."""
    with Replay(None) as replay:
        packet = replay.read(0, cloud=False)
        z = np.frombuffer(replay.read_depth(0), "<u2").reshape(H, W)
    meta = packet["meta"]
    if meta["example"] is not True or not all(packet["images"]):
        raise ValueError("Expected the synthetic three-camera scene")

    ok, png = cv2.imencode(".png", z, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise ValueError("Failed to encode synthetic top depth")
    cameras = [dict(jpeg=b64encode(jpeg).decode("ascii")) for jpeg in packet["images"]]
    cameras[0].update(aligned=True, topVerified=True, calibrationId="example-only",
                      K=meta["K"], D=meta["D"], top_T=meta["top_T"],
                      depthPng=b64encode(png).decode("ascii"))

    # The nominal 05 flange-to-TCP transform is known in this fixture.
    poses = np.asarray(reference(meta)["actual"])
    rotations = Rotation.from_quat(poses[:, 3:]).as_matrix()
    cad = np.eye(4)
    cad[:3, 3] = TO_SHOULDERS
    template = sensors.example_snapshot(now_ns=0)
    template.update(example=True, calibrationId="example-only", cameras=cameras,
                    modelVerified=True, world_T_cad=cad.tolist(), q=meta["q"],
                    tcp=poses[:, :3].tolist(), rot=rotations.tolist())
    for j, wrist in enumerate(template["wrist"]):
        # Rebuild a sensor-frame sample for this wrist orientation. The
        # standard field decoder must recover the desired common-frame force.
        c = wrist["calibration"]
        world_R_sensor = rotations[j] @ np.asarray(c["tcp_R_sensor"])
        load = np.array([0., 6. if j == 0 else -6., -2.])
        gravity = np.array([0., 0., -9.80665*c["massKg"]])
        raw = world_R_sensor.T @ (load + gravity) + c["biasN"]
        wrist["wrench"][:3] = raw.tolist()

    def build(seq):
        # Independent mutable metadata. Immutable base64 strings stay shared.
        sample = deepcopy(template)
        sample["seq"] = sensors._integer(seq, "sequence")
        stamp = sample["t_ns"] = time.monotonic_ns()
        for channel in sample["wrist"] + sample["cameras"]:
            channel["t_ns"] = stamp
        sample["cameras"][0]["depth_ns"] = stamp
        return sample

    return build
