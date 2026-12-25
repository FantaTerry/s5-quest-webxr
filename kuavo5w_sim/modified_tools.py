"""Two alternative fixed tools for offline trials. All dimensions in m are
hypothetical, including the lip, ledges and the flange-to-tool transforms.
Robot wrist orientation and arm IK use the existing V2 kinematic proxy.
No gripper joint. No payload weld or direct payload pose update in motion.
"""

from functools import lru_cache
import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .vacuum import Vacuum
from .world_v2 import World, _scene


SIDES = [("left", 1), ("right", -1)]
CUP = np.array([0.14, 0.0, -0.06])
HALF_PAD = 0.041
TOP = 0.210
GREEN = ".27 .68 .095 1"
STEEL = ".23 .28 .33 1"


def geom(parent, size, pos, color, shape="box", visual=False, **kwargs):
    attrs = dict(type=shape, pos=pos, rgba=color, **kwargs)
    if size:
        attrs.update(size=size)
    if visual:
        attrs.update(contype="0", conaffinity="0", mass="0")
    ET.SubElement(parent, "geom", **attrs)


def tote(body):
    body.set("pos", ".65 0 .83")
    ET.SubElement(body, "inertial", mass="1.4", pos="0 0 -.008", diaginertia=".038 .022 .048")
    geom(body, ".18 .245 .006", "0 0 -.074", GREEN, name="payload")
    for _, s in SIDES:
        geom(body, ".006 .233 .074", f"{s * 0.174} 0 .006", GREEN)
        geom(body, ".18 .006 .074", f"0 {s * 0.239} .006", GREEN)
        geom(body, ".18 .015 .010", f"0 {s * 0.255} .05", GREEN, name=f"rim_{s}")
        geom(body, ".18 .015 .005", f"0 {s * 0.255} .075", GREEN)
        for y in (-0.20, -0.14, -0.09, 0.09, 0.14, 0.20):
            geom(body, ".003 .002 .073", f"{s * 0.182} {y} .006", GREEN, visual=True)
        geom(body, ".004 .24 .006", f"{s * 0.182} 0 .052", GREEN, visual=True)
        for x in (-0.16, -0.11, 0.11, 0.16):
            geom(body, ".003 .012 .069", f"{x} {s * 0.255} 0", GREEN)
    # Front label is decorative. Detection is done on synthetic patches.
    geom(body, ".001 .05 .05", "-.183 0 .005", ".97 .97 .94 1", visual=True)


def wedge(body, asset, side, sign, raw_mesh):
    # Inward-pointing slim tip, flat upper bearing face, sloped underside.
    vertices = [
        (x, sign * y, z)
        for x in (-0.055, 0.055)
        for y, low in [(-0.037, -0.004), (0.010, -0.024)]
        for z in (low, 0.0)
    ]
    ET.SubElement(
        asset, "mesh", name=side + "_wedge", vertex=" ".join(str(v) for point in vertices for v in point)
    )
    if raw_mesh:
        geom(
            body,
            None,
            "0 0 0",
            ".86 .54 .14 1",
            "mesh",
            mesh=side + "_wedge",
            name=side + "_pad",
            friction="1.25 .01 .001",
            condim="4",
        )
    else:
        # Resolve the flat top separately for stable planar support. The
        # triangular underside retains collision, below the thin flat pad.
        geom(body, None, "0 0 -.002", ".86 .54 .14 1", "mesh", mesh=side + "_wedge")
        geom(
            body,
            ".055 .0235 .001",
            f"0 {-sign * 0.0135} -.001",
            ".91 .65 .20 1",
            name=side + "_pad",
            friction="1.25 .01 .001",
            condim="4",
        )
    geom(body, ".054 .009 .037", f"0 {sign * 0.009} .013", STEEL)
    geom(body, ".05 .013 .013", f"-.05 {sign * 0.009} .004", STEEL)


def cup(body, side):
    geom(body, ".126 .020 .014", ".024 0 .01", STEEL, visual=True, name=side + "_pad")
    geom(body, ".016 .014", ".14 0 -.016", ".60 .64 .69 1", "cylinder", True)
    geom(body, ".025 .012", ".14 0 -.040", ".05 .06 .07 1", "cylinder", True)
    # Two concentric rubber rings on ONE cup per arm.
    for j in range(2):
        geom(
            body,
            f"{0.027 + 0.003 * j} .002",
            f".14 0 {-0.054 - 0.004 * j}",
            ".1 .42 .57 1",
            "cylinder",
            True,
            name=f"{side}_seal_{j}",
        )


@lru_cache(maxsize=4)
def build(task, drop, raw_mesh):
    xml, assets = _scene(task)
    root = ET.fromstring(xml)
    payload = root.find(".//body[@name='box']")
    if task == "box":
        for el in list(payload):
            if el.tag != "freejoint":
                payload.remove(el)
        tote(payload)
    elif drop:
        payload.set("pos", f".76 0 {0.95 - drop}")
        for n in (1, 2):
            stand = root.find(f".//body[@name='station_{n}']")
            x, y, z = map(float, stand.get("pos").split())
            stand.set("pos", f"{x} {y} {z - drop}")
    for side, s in SIDES:
        tool = root.find(f".//body[@name='{side}_palm']")
        for el in tool.findall("geom"):
            tool.remove(el)
        ET.SubElement(tool, "inertial", mass=".7", pos="0 0 0", diaginertia=".002 .002 .002")
        if task == "box":
            wedge(tool, root.find("asset"), side, s, raw_mesh)
        else:
            # Small horizontal landing boss on top of the shell, plus a foot.
            geom(payload, ".055 .035 .010", f"-.011 {s * 0.32} .18", STEEL)
            geom(
                payload,
                f"{HALF_PAD} {HALF_PAD} .015",
                f".018 {s * 0.32} {TOP - 0.015}",
                ".80 .82 .85 1",
                name=side + "_boss",
            )
            cup(tool, side)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=assets)


class TopVacuum(Vacuum):
    """Normal is +Z. One finite compliant bond per head, attached where it lands."""

    def __init__(self, model, data):
        super().__init__(model, data, [[0.018, s * 0.32, TOP] for _, s in SIDES])
        self.landings = self.anchors.copy()
        self.failed_right = False

    def step(self, dt):
        rot = self.data.xmat[self.body].reshape(3, 3)
        center = self.data.xpos[self.body]
        vel = self._velocity(self.body)
        total = 0.0
        for i, palm in enumerate(self.palms):
            r = self.data.xmat[palm].reshape(3, 3)
            tip = self.data.xpos[palm] + r @ CUP
            local = rot.T @ (tip - center)
            offset = local - self.anchors[i]
            alignment = r[:, 2] @ rot[:, 2]
            if not self.enabled or (i == 1 and self.failed_right):
                self.sealed[i] = False
            elif (
                not self.failed
                and not self.sealed[i]
                and abs(offset[2]) < 0.004
                and max(abs(offset[:2])) + self.RADIUS <= HALF_PAD
                and alignment > math.cos(math.radians(12))
            ):
                self.sealed[i] = True
                self.landings[i, :2] = local[:2]
            target = self.NOMINAL_KPA if self.sealed[i] else 0.0
            self.pressure[i] += (target - self.pressure[i]) * (1 - math.exp(-dt / 0.30))
            point = center + rot @ self.landings[i]
            self.seal_gap_m[i] = float(np.linalg.norm(tip - point))
            if not self.sealed[i]:
                continue
            pv = self._velocity(palm)
            vp = pv[3:] + np.cross(pv[:3], tip - self.data.xipos[palm])
            vo = vel[3:] + np.cross(vel[:3], point - self.data.xipos[self.body])
            force = 5000.0 * (tip - point) + 68.0 * (vp - vo)
            cap = self.pressure[i] * 1000 * math.pi * self.RADIUS**2 * self.EFFICIENCY
            axes = cap * np.array([self.SHEAR_FACTOR, self.SHEAR_FACTOR, 1.0])
            ratio = float(np.linalg.norm((r.T @ force) / np.maximum(axes, 0.01)))
            force /= max(1.0, ratio)
            for obj, pt, f in [(self.body, point, force), (palm, tip, -force)]:
                mujoco.mj_applyFT(self.model, self.data, f, np.zeros(3), pt, obj, self.data.qfrc_applied)
            total += float(np.linalg.norm(force))
            self.overload_s[i] = (
                self.overload_s[i] + dt if ratio > 1.15 else max(0.0, self.overload_s[i] - dt)
            )
            if (
                self.seal_gap_m[i] > 0.03
                or alignment < math.cos(math.radians(20))
                or self.overload_s[i] > 0.12
            ):
                self.sealed[i] = False
                self.failed = True
        self.attached = bool(self.sealed.all() and (self.pressure > 5.0).all())
        self.applied_force_N = total
        self.max_force_N = max(self.max_force_N, total)

    def status(self):
        status = super().status()
        status.update(model="one top cup per side, uncalibrated pressure-limited point forces")
        for key in ("capacity_N", "shear_capacity_N"):
            status[key] *= 0.5
        return status


class Rig(World):
    def model_factory(self, task):
        return build(task, self.drop, self.raw_mesh)

    def __init__(self, task, variant):
        self.raw_mesh = variant == "raw_mesh"
        self.drop = 0.14 if task == "bumper" and variant != "high_stand" else 0.0
        super().__init__(task=task)
        if task == "box":
            self.source[2] = 0.83
        else:
            self.source[2] -= self.drop
            self.vacuum = TopVacuum(self.model, self.data)
        self.hand[:] = self.task_plan()[0][3]
        self.targets()
        mujoco.mj_forward(self.model, self.data)

    def task_plan(self):
        if self.task == "box":
            approach, reach = [0.58, 0.97, 0.72], [0.65, 0.858, 0.72]
            insert = [("INSERT", 1.6, [0.65, 0.858, 0.572])]
            grasp, lift = [0.65, 0.874, 0.572], [0.65, 1.067, 0.572]
            place = [0.65, 0.858, 0.572]
        else:
            approach, reach = [0.48, 1.30 - self.drop, 0.64], [0.638, 1.31 - self.drop, 0.64]
            insert = []
            grasp, lift = [0.638, 1.22 - self.drop, 0.64], [0.638, 1.34 - self.drop, 0.64]
            place = grasp
        steps = [
            ("APPROACH", 2.5, approach),
            ("REACH", 2.0, reach),
            *insert,
            ("GRASP", 1.8, grasp),
            ("LIFT", 2.5, lift),
            ("CARRY", 8.0, lift),
            ("PLACE", 2.8, place),
            ("RELEASE", 2.0, reach),
            ("RETREAT", 2.5, approach),
            ("VERIFY", 1.0, approach),
        ]
        return [(name, duration, [0.0, 0.0, 0.0], hand.copy()) for name, duration, hand in steps]
