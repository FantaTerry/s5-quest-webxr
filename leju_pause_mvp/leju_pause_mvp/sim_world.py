"""Physics scene derived from the workstation's JAKA S5 mobile MJCF."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


SIDES = ("left", "right")
BASE_JOINTS = ("sim_base_x", "sim_base_y", "sim_base_yaw")
ARM_JOINTS = tuple(tuple(f"{side}_joint_{i}" for i in range(1, 7)) for side in SIDES)
ARM_ACTUATORS = tuple(tuple(f"sim_{joint}" for joint in joints) for joints in ARM_JOINTS)
PAD_GEOMS = ("sim_left_pad", "sim_right_pad")
PAD_SITES = ("sim_left_pad_site", "sim_right_pad_site")
TABLE_GEOMS = ("sim_station_1_top", "sim_station_2_top")
BOX_BODY = "sim_box"
BOX_GEOM = "sim_box_geom"
BOX_JOINT = "sim_box_free"
OVERVIEW_CAMERA = "sim_overview"
OPERATOR_CAMERA = "sim_operator_camera"
STOCK_TOP_CAMERA = "top_camera"

# The frozen tool calibration gives 160 mm and left/right 45/135 degrees.
# The same fixture notes give 220 mm between bases. SDK Y=110 mm is centerline.
SDK_ORIGIN_M = (-0.0302, -0.110, 1.304)
STATION_X = (0.0, 1.25)
STATION_YAW = math.pi / 2
INITIAL_BASE_X = -0.22
BOX_APPROACH_OFFSET_M = 0.015
BOX_HALF_SIZE = (0.120, 0.2373 / 2, 0.080)

# The copied fallback is postures.json, taught VERTICAL revision 14. A supplied
# posture file takes precedence and is checked against its own TCP read-back.
TAUGHT_VERTICAL = {
    "joints_rad": {
        "left": (-1.135, 2.269, 1.709, 0.336, -0.875, 1.367),
        "right": (-2.006, 0.873, -1.709, 2.806, 0.875, -1.367),
    },
    "tcp_mm": {"left": (618.0, 243.5, -358.0), "right": (618.0, -23.5, -358.0)},
}


@dataclass(frozen=True)
class SimWorld:
    model: mujoco.MjModel
    data: mujoco.MjData
    station_x: tuple[float, float]
    station_yaw: float
    station_top_z: float
    station_box_centers: tuple[tuple[float, float, float], ...]
    box_half_size: tuple[float, float, float]
    sdk_origin_m: tuple[float, float, float]
    taught_tcp_error_mm: tuple[float, float]
    taught_tcp_mm: tuple[tuple[float, float, float], ...]

    @property
    def pad_ids(self) -> tuple[int, int]:
        return tuple(self.model.geom(name).id for name in PAD_GEOMS)

    @property
    def box_geom_id(self) -> int:
        return self.model.geom(BOX_GEOM).id


def _numbers(values) -> str:
    return " ".join(f"{x:.12g}" for x in values)


def _yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))


def _body(root: ET.Element, name: str) -> ET.Element:
    body = root.find(f".//body[@name='{name}']")
    if body is None:
        raise ValueError(f"Expected JAKA S5 mobile body {name!r} is missing")
    return body


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def _camera_axes(origin, target) -> str:
    forward = _unit(np.subtract(target, origin))
    right = _unit(np.cross(forward, (0.0, 0.0, 1.0)))
    up = np.cross(right, forward)
    return _numbers(np.r_[right, up])


def _load(model_file: Path) -> tuple[ET.Element, dict[str, bytes]]:
    root = ET.parse(model_file).getroot()
    assets = {}
    for mesh in root.findall("./asset/mesh[@file]"):
        path = (model_file.parent / mesh.attrib["file"]).resolve()
        key = f"{mesh.attrib['name']}{path.suffix.lower()}"
        assets[key] = path.read_bytes()
        mesh.set("file", key)
    return root, assets


def _configure_robot(root: ET.Element) -> None:
    base = _body(root, "base_link")
    if base.attrib.pop("mocap", None) != "true" or base.find("joint") is not None:
        raise ValueError("Expected the vendor mobile_kinematic MJCF with a mocap base_link")
    base.insert(0, ET.Element("inertial", pos="0 0 .30", mass="80", diaginertia="12 16 8"))
    for i, (name, axis) in enumerate(zip(BASE_JOINTS, ("1 0 0", "0 1 0", "0 0 1")), 1):
        base.insert(i, ET.Element("joint", name=name, axis=axis, type="hinge" if i == 3 else "slide",
                                  limited="false", damping="0", armature="0"))

    option = root.find("option")
    option.set("gravity", "0 0 -9.81")
    option.set("cone", "elliptic")
    option.set("iterations", "60")
    # Stiffen the tangential contact constraints for a long stationary hold.
    # This is numerical contact tuning. The box retains all six free DOFs.
    option.set("impratio", "300")
    flag = option.find("flag")
    if flag is not None:
        flag.attrib.pop("contact", None)
    keyframes = root.find("keyframe")
    if keyframes is not None:
        root.remove(keyframes)
    equality = root.find("equality")
    if equality is not None:
        for mimic in equality.findall("joint"):
            if "_finger_" in mimic.get("joint1", "") or "_finger_" in mimic.get("joint2", ""):
                equality.remove(mimic)
    actuators = root.find("actuator")
    if actuators is None:
        actuators = ET.SubElement(root, "actuator")

    for side, sign, tool_rotation, joints, motor_names in zip(SIDES, (1, -1), (45, 135), ARM_JOINTS, ARM_ACTUATORS):
        for name in (f"{side}_Link_00", f"{side}_base_plate"):
            mount = _body(root, name)
            x, _, z = map(float, mount.attrib["pos"].split())
            mount.set("pos", _numbers((x, sign * 0.110, z)))

        tcp = _body(root, f"{side}_tcp")
        tcp.set("pos", "0 0 .160")
        tcp.set("quat", _numbers(_yaw_quat(math.radians(tool_rotation))))
        for finger in ("left", "right"):
            body = _body(root, f"{side}_finger_{finger}")
            joint = body.find("joint")
            body.remove(joint)
            position = np.fromstring(body.attrib["pos"], sep=" ")
            axis = np.fromstring(joint.attrib["axis"], sep=" ")
            body.set("pos", _numbers(position + 0.040 * axis))
            # Preserve the open PGI shape while shortening the visual distal
            # finger sections to line up with the measured 160 mm TCP.
            for geom in body.findall("geom"):
                offset = np.fromstring(geom.attrib["pos"], sep=" ")
                if offset[2] > 0:
                    offset[2] *= 0.54
                    geom.set("pos", _numbers(offset))
                    if geom.get("type") == "box":
                        size = np.fromstring(geom.attrib["size"], sep=" ")
                        size[2] *= 0.54
                        geom.set("size", _numbers(size))
        for joint_name, motor_name in zip(joints, motor_names):
            joint = root.find(f".//joint[@name='{joint_name}']")
            ET.SubElement(actuators, "position", name=motor_name, joint=joint_name,
                          kp="1100", kv="65", ctrlrange=joint.attrib["range"],
                          forcerange="-120 120")

    # The vendor model has numerical inertias. Cancel the simulated robot's
    # own gravity load while retaining reaction and box weight in MuJoCo.
    for link in base.iter("body"):
        if link.find("inertial") is not None:
            link.set("gravcomp", "1")
    for name in ("amr_lower_bumper_collision_0", "amr_shell_collision_0",
                 "control_cabinet_collision_0", "main_tower_collision_0"):
        geom = base.find(f".//geom[@name='{name}']")
        geom.set("contype", "16")
        geom.set("conaffinity", "8")


def _arm_seed(model, data, posture: dict) -> None:
    for side, joints, motors in zip(SIDES, ARM_JOINTS, ARM_ACTUATORS):
        values = np.asarray(posture["joints_rad"][side], dtype=float)
        if values.shape != (6,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid taught VERTICAL joint vector for {side}")
        for name, motor, value in zip(joints, motors, values):
            low, high = model.joint(name).range
            if not low < value < high:
                raise ValueError(f"Taught joint {name} is outside the model range")
            data.joint(name).qpos[0] = value
            data.ctrl[model.actuator(motor).id] = value
    mujoco.mj_forward(model, data)


def _add_pads(root: ET.Element, taught_data) -> None:
    for side, geom_name, site_name, sign in zip(SIDES, PAD_GEOMS, PAD_SITES, (1, -1)):
        tcp = _body(root, f"{side}_tcp")
        base_aligned_pad = taught_data.site(f"{side}_tcp").xmat.reshape(3, 3).T
        rotation = np.zeros(4)
        mujoco.mju_mat2Quat(rotation, np.ascontiguousarray(base_aligned_pad.ravel()))
        center = base_aligned_pad @ (0.0, sign * 0.004, 0.0)
        ET.SubElement(tcp, "geom", name=geom_name, type="box", pos=_numbers(center),
                      quat=_numbers(rotation), size=".030 .004 .034", rgba=".07 .28 .27 1",
                      mass="0", contype="2", conaffinity="4", priority="1", condim="4",
                      friction=".82 .008 .0001", solref=".012 1", solimp=".8 .95 .004")
        ET.SubElement(tcp, "site", name=site_name, size=".003", rgba=".17 .91 .7 1")


def _add_stations(root: ET.Element, nominal_tcp_xyz: np.ndarray):
    world = root.find("worldbody")
    floor = world.find("geom[@name='inspection_floor']")
    floor.set("contype", "8")
    floor.set("conaffinity", "4")
    location = (0.9, -3.20, 2.70)
    ET.SubElement(world, "camera", name=OVERVIEW_CAMERA, pos=_numbers(location), fovy="40",
                  xyaxes=_camera_axes(location, (0.65, 0.30, 0.85)))

    base = _body(root, "base_link")
    operator_camera = (0.077, 0, 1.66)
    ET.SubElement(base, "camera", name=OPERATOR_CAMERA, pos=_numbers(operator_camera), fovy="74",
                  xyaxes=_camera_axes(operator_camera, (0.95, 0.0, 0.94)))
    # Docking yaw is 90 degrees, leaving an X-direction aisle clear of tables.
    # The 15 mm fore/aft offset provides a deliberate remote fine-alignment step.
    dock_box = nominal_tcp_xyz + (BOX_APPROACH_OFFSET_M, 0.0, 0.0)
    table_height = float(dock_box[2] - BOX_HALF_SIZE[2])
    box_centers = tuple((float(x - dock_box[1]), float(dock_box[0]), float(dock_box[2]))
                        for x in STATION_X)
    station_colors = (".23 .39 .58 1", ".61 .35 .16 1")
    for i, (center, color, top_name) in enumerate(zip(box_centers, station_colors, TABLE_GEOMS), 1):
        table = ET.SubElement(world, "body", name=f"sim_station_{i}",
                              pos=_numbers((center[0], center[1], 0.0)), quat=_numbers(_yaw_quat(STATION_YAW)))
        ET.SubElement(table, "geom", name=top_name, type="box", size=".163 .230 .025",
                      pos=_numbers((0.0, 0.0, table_height - 0.025)), rgba=color,
                      contype="8", conaffinity="20", friction=".52 .01 .0001", condim="4")
        for branch, y in enumerate((-0.197, 0.197), 1):
            leg_z = (table_height - 0.05) / 2
            ET.SubElement(table, "geom", name=f"sim_station_{i}_leg_{branch}", type="box",
                          size=_numbers((0.025, 0.025, leg_z)), pos=_numbers((0.123, y, leg_z)),
                          rgba=".22 .23 .25 1", contype="8", conaffinity="16")

    start_box = box_centers[0]
    box = ET.SubElement(world, "body", name=BOX_BODY,
                        pos=_numbers((start_box[0], start_box[1], start_box[2] + 0.0002)),
                        quat=_numbers(_yaw_quat(STATION_YAW)))
    ET.SubElement(box, "freejoint", name=BOX_JOINT)
    ET.SubElement(box, "geom", name=BOX_GEOM, type="box", size=_numbers(BOX_HALF_SIZE), mass="0.5",
                  rgba=".78 .59 .32 1", contype="4", conaffinity="10", friction=".62 .006 .0001", condim="4")
    # A narrow stripe makes box motion and yaw visible from the survey camera.
    ET.SubElement(box, "geom", name="sim_box_tape", type="box", size=".1202 .018 .0005",
                  pos="0 0 .0803", rgba=".92 .77 .49 1", mass="0", contype="0", conaffinity="0")
    return table_height, box_centers


def build_world(model_path: str | Path, posture_path: str | Path | None = None) -> SimWorld:
    """Compile a derived scene entirely in memory, with no vendor-file writes."""
    posture = TAUGHT_VERTICAL
    if posture_path is not None:
        source = json.loads(Path(posture_path).read_text(encoding="utf-8-sig"))
        posture = source["postures"]["VERTICAL"]
    root, assets = _load(Path(model_path))
    _configure_robot(root)

    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets)
    data = mujoco.MjData(model)
    _arm_seed(model, data, posture)
    points = np.array([data.site(f"{side}_tcp").xpos.copy() for side in SIDES])
    sdk_tcp = (points - SDK_ORIGIN_M) * 1000.0
    taught_tcp = np.array([posture["tcp_mm"][side] for side in SIDES])
    residual = np.linalg.norm(sdk_tcp - taught_tcp, axis=1)
    if not np.isfinite(residual).all() or max(residual) > 12:
        raise ValueError(f"Taught posture and the mounted TCP model differ by {residual.round(2)} mm")

    _add_pads(root, data)
    table_height, box_centers = _add_stations(root, points.mean(axis=0))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets)
    data = mujoco.MjData(model)
    data.joint(BASE_JOINTS[0]).qpos[0] = INITIAL_BASE_X
    _arm_seed(model, data, posture)
    return SimWorld(model, data, STATION_X, STATION_YAW, table_height, box_centers, BOX_HALF_SIZE,
                    SDK_ORIGIN_M, tuple(residual.tolist()), tuple(map(tuple, sdk_tcp.tolist())))
