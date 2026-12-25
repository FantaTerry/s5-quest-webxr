"""Offline JAKA S5 dual-arm MJCF and PGI simulation utilities."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

MODEL = Path(__file__).resolve().parent / "models" / "mobile_kinematic.xml"
SIDES = ("left", "right")


def load_model(root=None):
    """Load with an in-memory asset table, including on Windows with Chinese paths."""
    if root is None:
        root = ET.parse(MODEL).getroot()
    files = {}
    for mesh in root.findall("asset/mesh[@file]"):
        path = MODEL.parent / mesh.get("file")
        key = mesh.get("name") + path.suffix.lower()
        files[key] = path.read_bytes()
        mesh.set("file", key)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=files)


def reset(model, data, pose="walkaround"):
    mj.mj_resetDataKeyframe(model, data, model.key(pose).id)
    mj.mj_forward(model, data)


def set_opening(data, side, mm):
    """Set the full inner face gap, in mm. The two sliders share the command."""
    if side not in SIDES or not 0 <= mm <= 80:
        raise ValueError("Expected left/right and a gap of 0 to 80 mm")
    data.actuator(side + "_opening").ctrl[0] = mm * 0.001


def gap_mm(data, side):
    """Distance between points on the two actual inside faces, after mj_forward."""
    a, b = (data.site(f"{side}_finger_{finger}_inside").xpos for finger in SIDES)
    return float(np.linalg.norm(a - b) * 1000)
