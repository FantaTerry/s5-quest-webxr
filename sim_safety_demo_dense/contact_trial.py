"""Dense-rack extraction and supported pickup using native MuJoCo contact."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "contact_results"
DT = .002
HALF = np.array([.110, .090, .080])
FLOOR = .900
JAW_Z = FLOOR + HALF[2]
OPEN = .142
SEAT = .121
CLOSE = .1130
PULL = .243
LIFT = .086
SIDES = ("left", "right")
SIGN = np.array([1., -1.])
AXES = ("x", "y", "z")
CORNERS = np.array([[a, b, c] for a in (-1., 1.) for b in (-1., 1.) for c in (-1., 1.)]) * HALF


@dataclass(frozen=True)
class Configuration:
    side_gap: float
    top_gap: float
    projection: float
    com_x: float = 0.
    com_y: float = 0.


CASES = {
    "nominal": Configuration(.010, .012, .045),
    "tight": Configuration(.007, .009, .037, .014, -.007),
}


def vector(values):
    return " ".join(f"{float(value):.9g}" for value in values)


def geom(parent, name, center, half, color, *, friction=.22, **attributes):
    return ET.SubElement(parent, "geom", name=name, type="box", pos=vector(center),
                         size=vector(half), rgba=vector(color), friction=vector((friction, .001, .0001)),
                         **attributes)


def tool_geometries(sign):
    return (
        ("housing", (-.180, sign*.045, 0.), (.037, .030, .043), (.19, .24, .30, 1.)),
        ("shaft", (-.084, sign*.011, 0.), (.081, .010, .013), (.20, .25, .30, 1.)),
        ("knuckle", (-.010, -sign*.001, 0.), (.026, .016, .021), (.20, .25, .30, 1.)),
        ("toe_bracket", (-.0025, -sign*.009, -.043), (.0175, .007, .043), (.20, .25, .30, 1.)),
        ("toe", (0., -sign*.037, -.088), (.019, .014, .004), (.20, .69, .52, 1.)),
        ("pad_front", (-.011, -sign*.021, 0.), (.006, .006, .031), (.32, .72, .74, 1.)),
        ("pad_back", (.011, -sign*.021, 0.), (.006, .006, .031), (.32, .72, .74, 1.)),
    )


def model_xml(case):
    root = ET.Element("mujoco", model="Dense shelf with passive receiver")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(root, "option", timestep=str(DT), integrator="implicitfast", cone="elliptic",
                  iterations="80", tolerance="1e-11")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="720")
    default = ET.SubElement(root, "default")
    ET.SubElement(default, "geom", condim="3", solref=".006 1", solimp=".93 .98 .001")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="-.5 -1.2 2.6", dir="0 1 -1", directional="true")
    ET.SubElement(world, "light", pos="-.8 1.2 2.2", dir=".3 -1 -1", directional="true")
    geom(world, "floor", (0., 0., -.030), (2.0, 2.0, .030), (.91, .92, .93, 1.))
    rack = (.29, .42, .59, 1.)
    roof = (.42, .55, .70, .77)
    geom(world, "rack_deck", (.150, 0., FLOOR-.016), (.150, .321, .016), rack)
    geom(world, "rack_lip", (.004, 0., FLOOR-.031), (.004, .315, .012), rack)
    geom(world, "rack_roof", (.150, 0., FLOOR + 2*HALF[2] + case.top_gap + .014),
         (.150, .321, .014), roof)
    geom(world, "rack_back", (.305, 0., FLOOR + .096), (.008, .321, .098), rack)
    for side, sign in zip(SIDES, SIGN):
        for station, x in (("front", .006), ("rear", .289)):
            geom(world, f"rack_post_{side}_{station}", (x, sign*.308, .568), (.014, .014, .56), rack)
        geom(world, f"neighbor_{side}", (HALF[0], sign*(2*HALF[1]+case.side_gap), JAW_Z),
             HALF, (.76, .71, .63, 1.))
    geom(world, "receiver_deck", (-.2015, 0., FLOOR-.014), (.1985, .061, .014),
         (.26, .57, .43, 1.))
    for name, x in (("front", -.355), ("rear", -.058)):
        geom(world, f"receiver_leg_{name}", (x, 0., .435), (.018, .041, .435),
             (.29, .44, .37, 1.))

    payload = ET.SubElement(world, "body", name="payload",
                            pos=vector((HALF[0]-case.projection, 0., JAW_Z)))
    ET.SubElement(payload, "freejoint", name="payload_free")
    mass = 1.02
    inertia = [(mass/3)*sum(HALF[k]**2 for k in range(3) if k != i) for i in range(3)]
    ET.SubElement(payload, "inertial", pos=vector((case.com_x, case.com_y, 0.)),
                  mass=str(mass), diaginertia=vector(inertia))
    geom(payload, "payload_box", (0., 0., 0.), HALF, (.77, .41, .14, 1.))

    actuator = ET.SubElement(root, "actuator")
    for side, sign in zip(SIDES, SIGN):
        body = ET.SubElement(world, "body", name=f"{side}_carrier", gravcomp="1")
        ET.SubElement(body, "inertial", pos="-.07 0 0", mass=".80", diaginertia=".003 .003 .003")
        for axis, direction, max_force in zip(AXES, np.eye(3), (80., 25., 85.)):
            joint = f"{side}_slide_{axis}"
            ET.SubElement(body, "joint", name=joint, type="slide", axis=vector(direction), damping="1.0")
            ET.SubElement(actuator, "motor", name=f"{side}_motor_{axis}", joint=joint,
                          ctrllimited="true", ctrlrange=vector((-max_force, max_force)))
        for name, center, half, color in tool_geometries(sign):
            if name.startswith("pad"):
                geom(body, f"{side}_{name}", center, half, color, friction=.78, priority="1", solmix=".8")
            else:
                geom(body, f"{side}_{name}", center, half, color, friction=.48)
    ET.indent(root)
    return ET.tostring(root, encoding="unicode")


@dataclass
class Reading:
    support: np.ndarray
    pads: np.ndarray
    pad_contacts: np.ndarray
    toes: np.ndarray
    toes_contacts: np.ndarray
    forbidden: list


class Workcell:
    def __init__(self, case, xml):
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.jaws = np.array([[self.model.joint(f"{side}_slide_{axis}").qposadr.item()
                               for axis in AXES] for side in SIDES])
        self.dofs = np.array([[self.model.joint(f"{side}_slide_{axis}").dofadr.item()
                               for axis in AXES] for side in SIDES])
        self.box_index = self.model.joint("payload_free").qposadr.item()
        self.box_dof = self.model.joint("payload_free").dofadr.item()
        self.names = [self.model.geom(i).name for i in range(self.model.ngeom)]
        self.target = self.names.index("payload_box")
        self.pads = {self.names.index(f"{side}_pad_{station}"): (i, j)
                     for i, side in enumerate(SIDES) for j, station in enumerate(("front", "back"))}
        self.toes = {self.names.index(f"{side}_toe"): i for i, side in enumerate(SIDES)}
        self.supports = {self.names.index(name): i for i, name in enumerate(("rack_deck", "receiver_deck"))}
        self.tools = {i for i, name in enumerate(self.names) if name.startswith(SIDES)}
        self.force = np.empty(6)
        self.front_x = -case.projection + .013
        self.start = self.pose(self.front_x-.110, OPEN, JAW_Z)
        self.data.qpos[self.jaws] = self.start
        self.data.qpos[self.box_index:self.box_index+7] = [HALF[0]-case.projection, 0., JAW_Z, 1., 0., 0., 0.]
        mujoco.mj_forward(self.model, self.data)

    @staticmethod
    def pose(x, opening, z, center=0.):
        return np.column_stack((np.full(2, x), center+SIGN*opening, np.full(2, z)))

    def drive(self, demand):
        rate = self.data.qvel[self.dofs]
        error = demand - self.data.qpos[self.jaws]
        effort = np.array([7000., 6500., 9500.])*error - np.array([83., 78., 94.])*rate
        self.data.ctrl[:] = np.clip(effort, [-80.,-25.,-85.], [80.,25.,85.]).ravel()
        mujoco.mj_step(self.model, self.data)

    def read(self):
        result = Reading(np.zeros(2), np.zeros((2,2)), np.zeros((2,2), dtype=int),
                         np.zeros(2), np.zeros(2, dtype=int), [])
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            a, b = int(c.geom1), int(c.geom2)
            if c.dist > 0.:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, self.force)
            normal = float(self.force[0])
            if normal <= 1e-5:
                continue
            if self.target in (a, b):
                other = b if a == self.target else a
                if other in self.supports:
                    result.support[self.supports[other]] += normal
                elif other in self.pads:
                    result.pads[self.pads[other]] += normal
                    result.pad_contacts[self.pads[other]] += 1
                elif other in self.toes:
                    result.toes[self.toes[other]] += normal
                    result.toes_contacts[self.toes[other]] += 1
                else:
                    result.forbidden.append((self.names[a], self.names[b], normal))
            elif a in self.tools or b in self.tools:
                result.forbidden.append((self.names[a], self.names[b], normal))
        return result

    def house(self):
        q = self.data.qpos[self.box_index:self.box_index+7]
        corner = Rotation.from_quat(q[3:], scalar_first=True).apply(CORNERS) + q[:3]
        return q, corner


@dataclass
class Transition:
    name: str
    time: float
    start: np.ndarray
    goal: np.ndarray
    ramp: float
    dwell: float = 0.

    def target(self, now):
        a = float(np.clip((now-self.time)/self.ramp, 0., 1.))
        blend = a*a*a*(10. + a*(-15. + 6.*a))
        return self.start + blend*(self.goal-self.start)

    def ready(self, now):
        return now-self.time >= self.ramp

    def stable(self, condition):
        self.dwell = self.dwell+DT if condition else 0.
        return self.dwell >= .075


def run(case, notes):
    xml = model_xml(case)
    notes.mkdir(parents=True, exist_ok=True)
    (notes/"scene.xml").write_text(xml, encoding="utf-8")
    cell = Workcell(case, xml)
    data = cell.data
    front = cell.front_x
    rear = front-PULL
    phase = Transition("approach", 0., cell.start, cell.pose(front, OPEN, JAW_Z), 1.25)
    logs = {name: [] for name in ("time_s", "qpos", "phase", "jaw_xyz", "joint_control_n", "support_n",
                                  "pad_n", "pad_each_n", "pad_contacts", "toe_n", "toe_contacts",
                                  "payload_xyz", "payload_quat", "payload_bounding_min",
                                  "payload_bounding_max", "forbidden_contacts")}
    events = [{"phase": phase.name, "time_s": phase.time}]
    collisions = []
    complete = False
    stalled = None
    peak_applied_wrench = 0.
    for step in range(int(22./DT)):
        cell.drive(phase.target(data.time))
        peak_applied_wrench = max(peak_applied_wrench, float(np.abs(data.xfrc_applied).max()))
        read = cell.read()
        now = data.time
        box, corner = cell.house()
        jaw = data.qpos[cell.jaws].copy()
        box_speed = float(np.linalg.norm(data.qvel[cell.box_dof:cell.box_dof+3]))
        name = phase.name
        touching = np.all(read.pads > .12) and np.min(read.pads.sum(axis=1)) > 8.
        resting = read.support[1] > 6. and read.support[0] < .10 and box_speed < .025
        toes = np.min(read.toes) > 1. and read.support[1] < .5
        off_shelf = np.max(corner[:,0]) < -.035
        settled = now-phase.time > .1 and phase.ready(now) and np.max(np.abs(jaw-phase.goal)) < .008
        upcoming = None
        if name == "approach" and settled:
            upcoming = "engage_front", cell.pose(front, CLOSE, JAW_Z), .50
        elif name == "engage_front" and phase.ready(now) and phase.stable(touching):
            upcoming = "supported_pull", cell.pose(rear, CLOSE, JAW_Z), 2.65
        elif name == "supported_pull" and phase.ready(now) and phase.stable(resting and off_shelf):
            upcoming = "open_on_receiver", cell.pose(rear, OPEN, JAW_Z), .48
        elif name == "open_on_receiver" and settled and phase.stable(resting):
            upcoming = "recenter", cell.pose(box[0], OPEN, JAW_Z, box[1]), .93
        elif name == "recenter" and settled:
            upcoming = "insert_toes", cell.pose(box[0], SEAT, JAW_Z, box[1]), .50
        elif name == "insert_toes" and settled:
            upcoming = "seat_toes", cell.pose(box[0], SEAT, JAW_Z+.009, box[1]), .48
        elif name == "seat_toes" and phase.ready(now) and phase.stable(toes and box_speed < .025):
            upcoming = "engage_center", cell.pose(box[0], CLOSE, JAW_Z+.009, box[1]), .45
        elif name == "engage_center" and phase.ready(now) and phase.stable(touching and toes):
            upcoming = "lift", cell.pose(box[0], CLOSE, JAW_Z+LIFT, box[1]), 1.30
        elif name == "lift" and settled and phase.stable(toes and np.min(corner[:,2]) > FLOOR+.062):
            upcoming = "hold", phase.goal, .15
        elif name == "hold" and phase.stable(toes and np.min(corner[:,2]) > FLOOR+.062) and now-phase.time > 1.:
            complete = True

        for key, value in (
            ("time_s", now), ("qpos", data.qpos.copy()), ("phase", name), ("jaw_xyz", jaw),
            ("joint_control_n", data.ctrl.reshape(2,3).copy()), ("support_n", read.support),
            ("pad_n", read.pads.sum(axis=1)), ("pad_each_n", read.pads), ("pad_contacts", read.pad_contacts),
            ("toe_n", read.toes), ("toe_contacts", read.toes_contacts), ("payload_xyz", box[:3].copy()),
            ("payload_quat", box[3:].copy()), ("payload_bounding_min", corner.min(axis=0)),
            ("payload_bounding_max", corner.max(axis=0)), ("forbidden_contacts", len(read.forbidden)),
        ):
            logs[key].append(value)
        if read.forbidden:
            if len(collisions) < 25:
                collisions.append({"time_s": now, "phase": name, "contacts": read.forbidden})
        if complete:
            break
        if upcoming is not None:
            next_name, goal, ramp = upcoming
            phase = Transition(next_name, now, jaw, goal, ramp)
            events.append({"phase": next_name, "time_s": now})
        elif now-phase.time > phase.ramp+2.4:
            stalled = name
            break

    a = {name: np.asarray(values) for name, values in logs.items()}
    np.savez_compressed(notes/"trace.npz", **a, t=a["time_s"])
    angle = Rotation.from_quat(a["payload_quat"], scalar_first=True).magnitude()*180/np.pi
    supported = a["phase"] == "supported_pull"
    carry = np.isin(a["phase"], ["lift", "hold"])
    shell = a["forbidden_contacts"] > 0
    x_rad = a["payload_bounding_max"][:,0]
    hold = a["phase"] == "hold"
    pull_support = a["support_n"][supported].sum(axis=1)
    pull_bottom_mm = 1000.*(a["payload_bounding_min"][supported,2]-FLOOR)
    kernel = np.ones(12)/12.  # 24 ms average retains the support handover and smooths contact chatter.
    report = {
        "case": asdict(case), "dt_s": DT, "finished": complete,
        "passed": bool(complete and not shell.any()), "stalled_phase": stalled,
        "phase_events": events, "duration_s": float(a["time_s"][-1]),
        "native_contact_only": True, "free_box_joint": True, "contact_dimension": 3,
        "equality_constraint_count": int(cell.model.neq),
        "external_box_wrench_peak_n_nm": peak_applied_wrench,
        "unpermitted_contact_steps": int(shell.sum()), "first_collisions": collisions[:4],
        "peak_box_rotation_deg": float(angle.max()),
        "peak_extract_rotation_deg": float(angle[supported].max()) if supported.any() else None,
        "peak_lift_rotation_deg": float(angle[carry].max()) if carry.any() else None,
        "supported_pull_min_24ms_mean_plane_support_n": (float(np.convolve(pull_support, kernel, "valid").min())
                                                           if len(pull_support) >= len(kernel) else None),
        "supported_pull_mean_plane_support_n": float(pull_support.mean()) if len(pull_support) else None,
        "supported_pull_plane_contact_zeros_2ms": int(np.count_nonzero(pull_support <= 1e-5)),
        "supported_pull_box_bottom_range_mm": ([float(pull_bottom_mm.min()), float(pull_bottom_mm.max())]
                                                if supported.any() else None),
        "box_longitudinal_extraction_mm": float((a["payload_xyz"][0,0]-a["payload_xyz"][-1,0])*1000.),
        "final_box_back_of_lip_mm": float(-x_rad[-1]*1000.),
        "max_box_bottom_lift_mm": float((a["payload_bounding_min"][:,2].max()-FLOOR)*1000.),
        "hold_duration_s": float(DT*np.count_nonzero(hold)),
        "mean_hold_toe_n": np.mean(a["toe_n"][hold], axis=0).tolist() if hold.any() else None,
        "mins_hold_toe_n": np.min(a["toe_n"][hold], axis=0).tolist() if hold.any() else None,
        "peak_pad_contact_n": a["pad_n"].max(axis=0).tolist(),
        "full_four_pad_steps": int(np.count_nonzero(np.all(a["pad_contacts"] > 0, axis=(1,2)))),
        "final_support_n": a["support_n"][-1].tolist(),
        "final_pad_n": a["pad_n"][-1].tolist(), "final_toe_n": a["toe_n"][-1].tolist(),
        "observation_scope": ("Native contact reactions and carrier joint feedback. Perfect simulated box "
                              "pose and velocity proxy post-extraction vision for regrasp and state checks."),
        "plant_scope": ("Independent actuated XYZ tool carriages and a rigid box. Does not model arm "
                        "torque limits, jaw flex, cardboard crush, or real camera errors."),
    }
    (notes/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="nominal")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = run(CASES[args.case], args.out or RESULTS/args.case)
    print(json.dumps({key: value for key, value in report.items() if key != "phase_events"}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
