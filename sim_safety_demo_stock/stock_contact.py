"""Contact-only validation using the calibrated stock PGI geometry.

The two archived tool subtrees are attached to Cartesian simulation carriers.
These kinematic carriers stand in for wrists during isolated contact tests.
The payload has six free DOFs. There is no auxiliary support in front.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from leju_pause_mvp.leju_pause_mvp.shelf_ik import contact_rotation
from sim_safety_demo_dense.contact_trial import CASES, DT, FLOOR, HALF, model_xml
from unified_mm.model import _scene_xml, _values


HERE = Path(__file__).resolve().parent
SIDES = ("left", "right")
LEVEL = contact_rotation(0., 0.)
FRONT_PRESS_DEPTH = .018
FRONT_SUPPORT_DEPTH = .026
REINSERT_DEPTH = .082
REINSERT_ANGLE = np.deg2rad(-25.)
LOADED_Z_TRAVEL = .0115
CORNER_SIGNS = np.array(np.meshgrid([-1., 1.], [-1., 1.], [-1., 1.])).reshape(3, -1).T


def build_xml(case):
    dense = ET.fromstring(model_xml(case))
    world = dense.find("worldbody")
    for geom in world.findall("geom"):
        if geom.get("name", "").startswith("receiver_"):
            world.remove(geom)
    for body in world.findall("body"):
        if body.get("name", "").endswith("_carrier"):
            world.remove(body)
    dense.remove(dense.find("actuator"))
    dense.set("model", "Stock PGI rack-contact trial")
    actuators = ET.SubElement(dense, "actuator")
    source, _, _, _ = _scene_xml(0)
    for side in SIDES:
        carrier = ET.SubElement(world, "body", name=f"{side}_cartesian")
        ET.SubElement(carrier, "inertial", pos="0 0 0", mass=".15", diaginertia=".001 .001 .001")
        for label, axis in zip("xyz", np.eye(3)):
            joint = f"{side}_slide_{label}"
            ET.SubElement(carrier, "joint", name=joint, type="slide", axis=_values(axis),
                          damping="1.0", armature=".01")
            ET.SubElement(actuators, "motor", name=f"{joint}_motor", joint=joint,
                          ctrlrange="-65 65", ctrllimited="true")
        wrist = ET.SubElement(carrier, "body", name=f"{side}_pivot")
        joint = f"{side}_pitch"
        ET.SubElement(wrist, "joint", name=joint, type="hinge", axis="0 1 0",
                      damping=".20", armature=".012")
        ET.SubElement(actuators, "motor", name=f"{joint}_motor", joint=joint,
                      ctrlrange="-18 18", ctrllimited="true")
        tool = deepcopy(source.find(f".//body[@name='{side}_tool_mount']"))
        tool.set("quat", _values(Rotation.from_matrix(LEVEL).as_quat(scalar_first=True)))
        ET.SubElement(tool, "inertial", pos="0 0 .060", mass="1.55", diaginertia=".004 .004 .002")
        for geom in tool.iter("geom"):
            geom.attrib.pop("material", None)
        wrist.append(tool)
    ET.indent(dense)
    return ET.tostring(dense, encoding="unicode")


def smooth(s):
    t = np.clip(s, 0., 1.)
    return t*t*(3. - 2.*t)


class Cell:
    def __init__(self, case, xml):
        self.case = case
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        self.names = {i: self.m.geom(i).name for i in range(self.m.ngeom)}
        self.mounts = [self.m.body(f"{side}_tool_mount").id for side in SIDES]
        self.fingers = [{i for i, n in self.names.items() if n.startswith(f"{side}_finger_")
                         and "_collision_" in n and not n.endswith("_0")} for side in SIDES]
        self.tool_bits = [{i for i, n in self.names.items() if n.startswith(f"{side}_")
                           and "_collision_" in n} for side in SIDES]
        self.qindices = np.array([[self.m.joint(f"{side}_{name}").qposadr[0] for name in
                                   ("slide_x", "slide_y", "slide_z", "pitch")]
                                  for side in SIDES])
        self.dindices = np.array([[self.m.joint(f"{side}_{name}").dofadr[0] for name in
                                   ("slide_x", "slide_y", "slide_z", "pitch")]
                                  for side in SIDES])
        self.payload = self.m.geom("payload_box").id
        self.shelf = self.m.geom("rack_deck").id
        self.payload_q = self.m.joint("payload_free").qposadr[0]
        self.force = np.zeros(6)
        self.local = {}
        mujoco.mj_kinematics(self.m, self.d)
        for side in range(2):
            vertices = []
            # Use the distal work faces for placing the contact reference.
            for gid in self.fingers[side]:
                if not self.names[gid].endswith("_2"):
                    continue
                rotation = self.d.geom_xmat[gid].reshape(3, 3)
                vertices.append((CORNER_SIGNS*self.m.geom_size[gid]) @ rotation.T + self.d.geom_xpos[gid])
            self.local[side] = np.concatenate(vertices)

    def targets(self, top_x, bottom_x, top_z, bottom_z, pitch=0.):
        poses = np.zeros((2, 4))
        for side, x, z, angle in ((0, top_x, top_z, 0.), (1, bottom_x, bottom_z, pitch)):
            r = Rotation.from_euler("y", angle).as_matrix()
            points = self.local[side] @ r.T
            extremum = np.min(points[:, 2]) if side == 0 else np.max(points[:, 2])
            tip = np.max(points[np.abs(points[:, 2]-extremum)<1e-7, 0])
            poses[side] = x-tip, 0., z-extremum, angle
        return poses

    def corners(self, box):
        rotation = Rotation.from_quat(box[3:], scalar_first=True).as_matrix()
        return (CORNER_SIGNS*HALF) @ rotation.T + box[:3]

    def drive(self, desired):
        q, dq = self.d.qpos[self.qindices], self.d.qvel[self.dindices]
        effort = (desired-q)*np.array([1600., 1900., 1750., 130.]) - dq*np.array([61., 65., 64., 7.])
        effort += self.d.qfrc_bias[self.dindices]
        self.d.ctrl[:] = np.clip(effort.reshape(-1), self.m.actuator_ctrlrange[:, 0],
                                 self.m.actuator_ctrlrange[:, 1])

    def evidence(self):
        force = np.zeros((2, 3))
        moment = np.zeros((2, 3))
        finger_load = np.zeros((2, 2))
        forbidden, pads = [], [set(), set()]
        deck = 0.
        for i, contact in enumerate(self.d.contact):
            ga, gb = map(int, contact.geom)
            if contact.dist > 0.:
                continue
            if self.payload in (ga, gb):
                other = ga if gb == self.payload else gb
                if other == self.shelf:
                    mujoco.mj_contactForce(self.m, self.d, i, self.force)
                    deck += self.force[0]
                    continue
                for side, ids in enumerate(self.fingers):
                    if other in ids:
                        mujoco.mj_contactForce(self.m, self.d, i, self.force)
                        f = contact.frame.reshape(3, 3).T @ self.force[:3]
                        f = f if gb == self.payload else -f
                        force[side] += f
                        moment[side] += np.cross(contact.pos-self.d.xpos[self.mounts[side]], f)
                        finger = int("_finger_right_" in self.names[other])
                        finger_load[side, finger] += f[2]
                        if self.force[0] > .1:
                            pads[side].add(other)
                        break
                else:
                    forbidden.append([self.names[ga], self.names[gb], float(contact.dist)])
            elif any(ga in group or gb in group for group in self.tool_bits):
                forbidden.append([self.names[ga], self.names[gb], float(contact.dist)])
        # Joint replay needs the equal and opposite wrist reaction.
        return force, -np.concatenate((force, moment), axis=1), finger_load, deck, [len(g) for g in pads], forbidden

    def tool_readback(self):
        return (self.d.xpos[self.mounts].copy(),
                Rotation.from_matrix(self.d.xmat[self.mounts].reshape(-1, 3, 3)).as_quat(scalar_first=True))


def execute(case_name, output, *, pull=.062, depth=REINSERT_DEPTH, render_blocked=False):
    case = CASES[case_name]
    xml = build_xml(case)
    c = Cell(case, xml)
    output.mkdir(parents=True, exist_ok=True)
    (output/"scene.xml").write_text(xml, encoding="utf-8")
    front = -case.projection
    top, bottom = FLOOR + 2*HALF[2], FLOOR
    initial = c.targets(front-.032, front-.034, top+.034, bottom-.018)
    c.d.qpos[c.qindices] = initial
    mujoco.mj_forward(c.m, c.d)
    timeline = {
        "approach": (1.15, initial),
        "clamp": (.8, initial),
        "pull_supported": (2.15, initial),
        "unload_lower": (.55, initial),
        "insert_lower": (1.05, initial),
        "recontact": (.55, initial),
        "lift_while_inside": (1.05, initial),
        "retreat": (2.6, initial),
        "raise_clear": (1.0, initial),
        "hold": (1.0, initial),
    }
    stages = list(timeline)
    stage, when, entry = 0, 0., initial
    filtered = np.zeros(2)
    dz = np.zeros(2)
    stable = 0.
    pulled_front = None
    actual_pull = 0.
    evidence = []
    logs = {k: [] for k in ("time_s", "qpos", "phase", "tool_mount_xyz", "tool_mount_quat",
                            "payload_pose", "contact_n", "shelf_n", "pad_count", "commanded_wrench",
                            "qvel", "ctrl", "contact_forces_world", "tool_contact_wrench", "finger_load_z")}
    complete, failure = False, None
    first_forbidden = None

    for _ in range(round(22/DT)):
        now = c.d.time
        phase = stages[stage]
        ramp, _ = timeline[phase]
        s = smooth((now-when)/ramp)
        applied = np.array([0., 0.])
        forward = front if pulled_front is None else pulled_front
        x_u, x_l = forward+FRONT_PRESS_DEPTH, forward+FRONT_SUPPORT_DEPTH
        z_u, z_l = top, bottom
        pitch = 0.
        force_enabled = np.zeros(2, dtype=bool)
        if phase == "approach":
            z_u += .008
            z_l -= .007
        elif phase == "clamp":
            applied = np.array([5.5, 10.0])
            force_enabled[:] = True
        elif phase == "pull_supported":
            x_u -= pull*s
            x_l -= pull*s
            applied = np.array([5.5, 10.])
            force_enabled[:] = True
        elif phase == "unload_lower":
            z_l -= .006
            applied[:] = [.5, 0.]
            force_enabled[0] = True
        elif phase == "insert_lower":
            fraction = (now-when)/ramp
            pitch = REINSERT_ANGLE*smooth(fraction/.40)
            x_l = forward + (FRONT_SUPPORT_DEPTH + (depth-FRONT_SUPPORT_DEPTH)*smooth((fraction-.40)/.60))
            z_l -= .009
            applied[:] = [.5, 0.]
            force_enabled[0] = True
        else:
            pitch = REINSERT_ANGLE
            x_l = forward + depth
            box = c.d.qpos[c.payload_q:c.payload_q+7]
            angle = Rotation.from_quat(box[3:], scalar_first=True).as_euler("xyz")[1]
            down = np.clip(5.0 + 75.*angle, 2., 10.)
            applied[:] = [down, 1.]
            force_enabled[0] = True
            if phase == "recontact":
                applied[1] = min(2.5, down+.2)
                force_enabled[1] = True
            elif phase == "lift_while_inside":
                z_l += LOADED_Z_TRAVEL*s
                z_u += .0045*s
            elif phase == "retreat":
                move = (forward + 2*HALF[0] + .035)*s
                x_l -= move
                x_u -= move
                z_l += LOADED_Z_TRAVEL
                z_u += .0045
            elif phase in ("raise_clear", "hold"):
                move = forward + 2*HALF[0] + .035
                x_l -= move
                x_u -= move
                dz_free = .045*(s if phase == "raise_clear" else 1.)
                z_l += LOADED_Z_TRAVEL+dz_free
                z_u += .0045+dz_free
        desired = c.targets(x_u, x_l, z_u, z_l, pitch)
        if phase in ("approach", "clamp", "unload_lower", "recontact", "lift_while_inside"):
            desired = entry*(1.-s) + desired*s
        # Upper and lower probe the local normal with bounded position offsets.
        directions = np.array([-1., 1.])
        for side in range(2):
            if force_enabled[side]:
                dz[side] += DT*.009*(applied[side]-filtered[side])
                dz[side] = np.clip(dz[side], -.006, .016)
                desired[side, 2] += dz[side]*directions[side]
            elif side == 1 and phase not in ("unload_lower", "insert_lower", "approach"):
                desired[side, 2] += dz[side]
        c.drive(desired)
        mujoco.mj_step(c.m, c.d)
        f, wrist, finger_load, deck, pad_count, forbidden = c.evidence()
        box = c.d.qpos[c.payload_q:c.payload_q+7].copy()
        xyz, quat = c.tool_readback()
        measured = np.maximum(0., f[:, 2]*directions)
        filtered += .12*(measured-filtered)
        corners = c.corners(box)
        now = c.d.time
        for k, v in zip(logs, (now, c.d.qpos.copy(), phase, xyz, quat, box, f[:,2], deck, pad_count, applied,
                               c.d.qvel.copy(), c.d.ctrl.copy(), f, wrist, finger_load)):
            logs[k].append(v)
        if forbidden and first_forbidden is None:
            first_forbidden = {"time_s": now, "phase": phase, "pairs": forbidden}
            if not render_blocked:
                failure = phase+"_nonpermitted_contact"
                break
        finished = now-when >= ramp - 1e-6
        current_front = corners[:,0].min()
        if phase == "approach":
            condition = finished
        elif phase == "clamp":
            condition = finished and filtered[0] >= 2. and filtered[1] >= 4.
        elif phase == "pull_supported":
            actual_pull = front-current_front
            condition = finished and actual_pull >= pull-.011 and filtered[0]+filtered[1] >= 6.
        elif phase == "unload_lower":
            condition = finished and filtered[1] < .7
        elif phase == "insert_lower":
            condition = finished
        elif phase == "recontact":
            condition = finished and filtered[1] >= .9
        elif phase == "lift_while_inside":
            condition = finished and corners[:,2].min() > FLOOR+.0012
        elif phase == "retreat":
            condition = finished and corners[:,0].max() < -.008
        else:
            condition = finished and (phase != "hold" or corners[:,2].min() > FLOOR+.025)
        stable = stable + DT if condition else 0.
        if stable >= .04:
            evidence.append({"phase": phase, "time_s": now, "front_mm": current_front*1000.,
                             "bottom_mm": (corners[:,2].min()-FLOOR)*1000., "filtered_load_n": filtered.tolist()})
            if phase == "pull_supported":
                pulled_front = current_front
            if phase in ("approach", "unload_lower", "insert_lower"):
                dz[1] = 0.
            if phase == "hold":
                complete = True
                break
            stage += 1
            when = now
            entry = c.d.qpos[c.qindices].copy()
            stable = 0.
        elif now-when > ramp+1.65:
            failure = phase+"_no_transition"
            break

    trace = {k: np.asarray(v) for k,v in logs.items()}
    np.savez_compressed(output/"trace.npz", **trace)
    angle = np.rad2deg(Rotation.from_quat(trace["payload_pose"][:,3:], scalar_first=True).magnitude())
    summary = {
        "case": case_name,
        "complete": complete and first_forbidden is None,
        "first_forbidden": first_forbidden,
        "phase_stop": failure,
        "fixture": {"side_gap_m": case.side_gap, "roof_gap_m": case.top_gap, "overhang_m": case.projection},
        "phase_events": evidence,
        "actual_supported_pull_mm": actual_pull*1000.,
        "final_box_rear_x_mm": float(corners[:,0].max()*1000.),
        "peak_box_rotation_deg": float(angle.max()),
        "last_bottom_mm": float((corners[:,2].min()-FLOOR)*1000.),
        "peak_contact_n": np.abs(trace["contact_n"]).max(axis=0).tolist(),
        "externally_applied_payload_wrench_peak": float(np.abs(c.d.xfrc_applied).max()),
        "equality_constraint_count": int(c.m.neq),
        "stock_source": "unified_mm._scene_xml calibrated 160 mm PGI left and right tool subtrees",
        "scope": "Actuated Cartesian wrist simulators, direct simulated optical box pose, native contacts.",
    }
    (output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(json.dumps(summary, indent=2, allow_nan=False))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=CASES, default="tight")
    p.add_argument("--out", type=Path)
    p.add_argument("--pull", type=float, default=.062)
    p.add_argument("--depth", type=float, default=REINSERT_DEPTH)
    p.add_argument("--diagnostic-continue", action="store_true")
    args = p.parse_args()
    result = execute(args.case, args.out or HERE/f"contact_{args.case}", pull=args.pull,
                     depth=args.depth, render_blocked=args.diagnostic_continue)
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
