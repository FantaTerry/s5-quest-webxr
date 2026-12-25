"""MuJoCo adapter for the workspace JAKA S5 dual mobile robot in a 3-D shelf approach.

The JAKA kinematic tree, body geometry and installed 160 mm tools are reused
from the existing workspace model. Vendor inertias are numerical, not identified
JAKA dynamics. The planar base and furniture remain transparent research proxies.
No hardware/network interfaces are imported or used by this module.
"""

from __future__ import annotations

from pathlib import Path
import hashlib
import json
import math
import xml.etree.ElementTree as ET
import ctypes
from itertools import product

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "unified_mm/assets/jaka/models/mobile_kinematic.xml"
CONTROL_DT = 0.01
PHYSICS_DT = 0.002
JOINT_NAMES = ("sim_base_x", "sim_base_y", "sim_base_yaw") + tuple(
    f"{side}_joint_{j}" for side in ("left", "right") for j in range(1, 7))
TORQUE_LIMITS = np.array([400., 400., 180.] + [120., 120., 120., 50., 50., 35.] * 2)


def _values(values):
    return " ".join(f"{float(v):.12g}" for v in values)


def _scene_xml(seed):
    # Reuse the existing robot's frozen mount spacing, 160 mm TCP and tools.
    from leju_pause_mvp.leju_pause_mvp.sim_world import _load, _configure_robot, _camera_axes
    root, assets = _load(SOURCE)
    _configure_robot(root)
    root.set("model", "JAKA S5 dual mobile safety research")
    option = root.find("option")
    option.set("timestep", str(PHYSICS_DT))
    option.set("gravity", "0 0 -9.81")
    option.set("integrator", "implicitfast")
    option.set("iterations", "60")
    option.set("impratio", "10")
    flag = option.find("flag")
    if flag is None:
        flag = ET.SubElement(option, "flag")
    flag.set("contact", "enable")
    # Physical contacts retain MuJoCo nativeCCD. Safety distances use an
    # independent convex-hull GJK backend because mj_geomDistance was unstable.
    flag.set("nativeccd", "enable")
    for body in root.iter("body"):
        body.set("gravcomp", "0")
        for joint in list(body.findall("joint")):
            if joint.get("name") in ("base_left_wheel_joint", "base_right_wheel_joint"):
                body.remove(joint)  # geometry remains; planar support models base.
            elif joint.get("name", "").startswith("sim_base_"):
                joint.set("damping", "4")
            else:
                joint.set("damping", ".4")
                joint.set("armature", ".02")
    for geom in root.iter("geom"):
        if geom.get("group") == "3":
            geom.set("contype", "1")
            geom.set("conaffinity", "1")
            geom.set("friction", ".55 .005 .0001")
            geom.set("solref", ".012 1")
        else:
            geom.set("contype", "0")
            geom.set("conaffinity", "0")
    wb = root.find("worldbody")
    base = wb.find("body[@name='base_link']")
    ET.SubElement(base, "camera", name="first_person", pos=".077 0 1.66", fovy="74",
                  xyaxes=_camera_axes((.077, 0., 1.66), (.95, 0., .94)))
    rng = np.random.default_rng(seed)
    dx = float(rng.uniform(-.035, .035))
    intrude = float(rng.uniform(-.012, .012))
    specs = [
        ("shelf_bottom", (1.60, 0., .73), (.45, .49, .045)),
        ("shelf_top", (1.60, 0., 1.25), (.45, .49, .045)),
        ("aisle_left", (1.25, .75, .80), (.90, .045, .80)),
        ("aisle_right", (1.25, -.75, .80), (.90, .045, .80)),
        ("shelf_back", (2.085, 0., .99), (.035, .49, .26)),
        ("intruding_leg", (1.09 + dx, .465 + intrude, .30), (.13, .12, .30)),
    ]
    obstacles = []
    for name, pos, size in specs:
        ET.SubElement(wb, "geom", name=name, type="box", pos=_values(pos), size=_values(size),
                      rgba=".68 .49 .30 1" if "shelf" in name else ".55 .60 .65 1",
                      contype="1", conaffinity="1", friction=".6 .005 .0001")
        obstacles.append({"name": name, "position_m": list(pos), "half_size_m": list(size)})
    goal = np.array([1.42, float(rng.uniform(.10, .16)), .946 + float(rng.uniform(-.018, .018))])
    ET.SubElement(wb, "site", name="goal", pos=_values(goal), type="sphere", size=".025",
                  rgba=".1 .85 .25 .8")
    old = root.find("actuator")
    if old is not None:
        root.remove(old)
    actuators = ET.SubElement(root, "actuator")
    for name, limit in zip(JOINT_NAMES, TORQUE_LIMITS):
        ET.SubElement(actuators, "motor", name=f"motor_{name}", joint=name,
                      ctrllimited="true", ctrlrange=f"{-limit} {limit}")
    return root, assets, goal, obstacles


class World:
    """Physics-only adapter: control produces generalized forces, never poses."""

    control_dt = CONTROL_DT
    physics_dt = PHYSICS_DT
    torque_limits = TORQUE_LIMITS.copy()

    def __init__(self, seed=0, *, scene_builder=None):
        self.seed = int(seed)
        builder = _scene_xml if scene_builder is None else scene_builder
        root, assets, self.goal, self.obstacle_specs = builder(self.seed)
        xml = ET.tostring(root, encoding="unicode")
        self.m = mujoco.MjModel.from_xml_string(xml, assets=assets)
        self.nominal_m = mujoco.MjModel.from_xml_string(xml, assets=assets)
        self.nominal_d = mujoco.MjData(self.nominal_m)
        self._mass_matrix = np.zeros((self.m.nv, self.m.nv))
        self._nominal_body_mass = self.m.body_mass.copy()
        self._nominal_body_inertia = self.m.body_inertia.copy()
        self._mismatch_applied = False
        self.distance_fallback_queries = 0
        self.distance_backend_failure_count = 0
        self.distance_contact_override_count = 0
        self.distance_stall_count = 0
        self.distance_stalled_but_certified_count = 0
        self.distance_qp_fallback_count = 0
        self.distance_certificate_max_gap_m = 0.
        self.distance_certificate_max_primal_violation_m = 0.
        self.distance_certificate_max_kkt_residual_m = 0.
        self._fallback_hulls_world = {}
        self._geometry_lib = None
        self._local_vertices = {}
        self._world_vertices = {}
        self._vertices_qpos = None
        self._vertices_geom_pos = None
        self._gjk_output = np.zeros(7)
        self._query_status = 0
        self.d = mujoco.MjData(self.m)
        self.site_id = self.m.site("left_tcp").id
        self.robot_geoms = [i for i in range(self.m.ngeom)
                            if self.m.geom_group[i] == 3]
        self.obstacle_geoms = [self.m.geom(x["name"]).id for x in self.obstacle_specs]
        from leju_pause_mvp.leju_pause_mvp.sim_world import TAUGHT_VERTICAL
        self.home = np.array([0., 0., 0.] + [q for side in ("left", "right")
            for q in TAUGHT_VERTICAL["joints_rad"][side]])
        if self.m.nq > len(self.home):
            self.home = np.r_[self.home, self.m.qpos0[len(self.home):]]
        self.left_dofs = np.arange(3, 9)
        self.right_dofs = np.arange(9, 15)
        self.ctrl_dofs = np.array([self.m.jnt_dofadr[self.m.joint(name).id] for name in JOINT_NAMES])
        self.actuator_dofs = self.ctrl_dofs.copy()
        self.right_hold_q = self.home[self.right_dofs].copy()
        self.camera_position_base = np.array([.077, 0., 1.66])
        self.camera_rotation_base = self.m.cam_quat[self.m.camera("first_person").id].copy()
        camera_matrix = np.zeros(9)
        mujoco.mju_quat2Mat(camera_matrix, self.camera_rotation_base)
        self.camera_rotation_base = camera_matrix.reshape(3, 3)
        self.camera_fovy_deg = 74.
        self.camera_fovy = 74.
        self.camera_aspect = 4. / 3.
        self._jacp = np.zeros((3, self.m.nv))
        self._jacr = np.zeros_like(self._jacp)
        self._point_jac_a = np.zeros_like(self._jacp)
        self._point_jac_b = np.zeros_like(self._jacp)
        self._fromto = np.zeros(6)
        self._wrench = np.zeros(6)
        self.self_pairs = []
        self.excluded_self_pairs = []
        for idx, a in enumerate(self.robot_geoms):
            for b in self.robot_geoms[idx + 1:]:
                ba, bb = int(self.m.geom_bodyid[a]), int(self.m.geom_bodyid[b])
                # Ignore mounted/adjacent links only. Fixed body chains (UR base)
                # may insert an extra node, so use the body weld ID first.
                wa, wb = int(self.m.body_weldid[ba]), int(self.m.body_weldid[bb])
                pa = int(self.m.body_weldid[int(self.m.body_parentid[wa])])
                pb = int(self.m.body_weldid[int(self.m.body_parentid[wb])])
                if wa == wb or wa == pb or wb == pa:
                    self.excluded_self_pairs.append((a, b))
                else:
                    self.self_pairs.append((a, b))
        self._monitored_pairs = [(a, b) for a in self.robot_geoms for b in self.obstacle_geoms] + self.self_pairs
        self._monitored_set = {tuple(sorted(p)) for p in self._monitored_pairs}
        pair_ids = np.asarray(self._monitored_pairs, dtype=np.intp)
        self._pair_a, self._pair_b = pair_ids[:, 0], pair_ids[:, 1]
        self.reset()
        self.goal_rotation = self.d.site_xmat[self.site_id].reshape(3, 3).copy()

    def reset(self):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:] = self.home
        mujoco.mj_forward(self.m, self.d)
        self.last_external_generalized = np.zeros(self.m.nv)
        self.peak_external_force_n = 0.
        if self._mismatch_applied:
            self.m.body_mass[:] = self._nominal_body_mass
            self.m.body_inertia[:] = self._nominal_body_inertia
            mujoco.mj_setConst(self.m, self.d)
            self._mismatch_applied = False
            self.d.qpos[:] = self.home
            self.d.qvel[:] = 0.
            self.d.time = 0.
            mujoco.mj_forward(self.m, self.d)
        self.disturbance_steps = 0
        self.last_step_contact = {"max_contact_n": 0., "penetration_m": 0., "collision": False}

    def kinematics(self, side="left"):
        site_id = self.m.site(f"{side}_tcp").id
        mujoco.mj_jacSite(self.m, self.d, self._jacp, self._jacr, site_id)
        return (self.d.site_xpos[site_id].copy(),
                self.d.site_xmat[site_id].reshape(3, 3).copy(),
                np.vstack((self._jacp, self._jacr)))

    def distances(self, max_distance=.30):
        rows = []
        self._prepare_world_vertices()
        center_delta = self.d.geom_xpos[self._pair_b] - self.d.geom_xpos[self._pair_a]
        center_distance = np.linalg.norm(center_delta, axis=1)
        candidates = np.flatnonzero(center_distance <= self._pair_rbound_sum + max_distance)
        for pair_index in candidates:
            a, b = self._monitored_pairs[pair_index]
            distance = self._distance_query(a, b, float(max_distance))
            if distance >= max_distance:
                continue
            delta = self._fromto[3:] - self._fromto[:3]
            norm = np.linalg.norm(delta)
            if norm > 1e-10:
                # For penetration the returned segment is reversed relative to
                # the separating direction; divide by signed distance.
                normal = delta / norm * (1. if distance >= 0. else -1.)
            else:
                normal = self.d.geom_xpos[b] - self.d.geom_xpos[a]
                normal /= max(np.linalg.norm(normal), 1e-10)
            if self._query_lower_bound:
                gradient = np.zeros(self.m.nv)
            else:
                mujoco.mj_jac(self.m, self.d, self._point_jac_a, None,
                              self._fromto[:3], int(self.m.geom_bodyid[a]))
                mujoco.mj_jac(self.m, self.d, self._point_jac_b, None,
                              self._fromto[3:], int(self.m.geom_bodyid[b]))
                gradient = normal @ (self._point_jac_b - self._point_jac_a)
            kind = "environment" if b in self.obstacle_geoms else "self"
            rows.append({"a": a, "b": b, "distance": distance, "gradient": gradient.copy(),
                         "kind": kind, "required_clearance_m": .035 if kind == "environment" else .005,
                         "distance_is_lower_bound": self._query_lower_bound,
                         "distance_source": self._query_source})
        return rows

    def _load_geometry_library(self):
        if self._geometry_lib is None:
            library_path = Path(__file__).with_name("geometry.dll")
            self._geometry_lib = ctypes.CDLL(str(library_path))
            pointer = ctypes.POINTER(ctypes.c_double)
            self._convex_distance = self._geometry_lib.convex_distance
            self._convex_distance.argtypes = [pointer, ctypes.c_int, pointer, ctypes.c_int, pointer]
            self._convex_distance.restype = ctypes.c_int

    def _prepare_world_vertices(self):
        # Mesh vertices are already compiler-scaled, recentered and reoriented;
        # MuJoCo compensates mesh_pos/mesh_quat in the compiled geom pose.
        # Thus geom_xmat/geom_xpos is the transform used by its own renderer.
        if not self._local_vertices:
            from scipy.spatial import ConvexHull
            mesh_cache = {}
            for gid in self.robot_geoms + self.obstacle_geoms:
                kind = int(self.m.geom_type[gid])
                size = self.m.geom_size[gid]
                if kind == int(mujoco.mjtGeom.mjGEOM_BOX):
                    points = np.asarray(list(product((-1., 1.), repeat=3))) * size
                elif kind == int(mujoco.mjtGeom.mjGEOM_MESH):
                    mid = int(self.m.geom_dataid[gid])
                    if mid not in mesh_cache:
                        start, count = int(self.m.mesh_vertadr[mid]), int(self.m.mesh_vertnum[mid])
                        points = np.asarray(self.m.mesh_vert[start:start + count], dtype=np.float64)
                        mesh_cache[mid] = points[ConvexHull(points).vertices].copy()
                    points = mesh_cache[mid]
                elif kind == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                    # Circumscribed 32-sided prism, never an inscribed proxy.
                    # Only the two 0.1m-radius wheels use this approximation:
                    # radial over-approximation <=0.484mm, conservative for safety.
                    angle = (np.arange(32) + .5) * (2. * math.pi / 32.)
                    radius = size[0] / math.cos(math.pi / 32.)
                    xy = radius * np.column_stack((np.cos(angle), np.sin(angle)))
                    points = np.vstack((np.column_stack((xy, np.full(32, -size[1]))),
                                        np.column_stack((xy, np.full(32, size[1])))))
                else:
                    raise ValueError(f"Unsupported collision geom type {kind}: {self.m.geom(gid).name}")
                self._local_vertices[gid] = np.ascontiguousarray(points, dtype=np.float64)
            self._convex_rbound = {gid: float(np.max(np.linalg.norm(v, axis=1)))
                                   for gid, v in self._local_vertices.items()}
            self._pair_rbound_sum = np.fromiter(
                (self._convex_rbound[a] + self._convex_rbound[b] for a, b in self._monitored_pairs),
                dtype=np.float64, count=len(self._monitored_pairs))
        if (self._vertices_qpos is not None and np.array_equal(self._vertices_qpos, self.d.qpos)
                and np.array_equal(self._vertices_geom_pos, self.m.geom_pos)):
            return
        self._vertices_qpos = self.d.qpos.copy()
        self._vertices_geom_pos = self.m.geom_pos.copy()
        self._fallback_hulls_world.clear()
        for gid, points in self._local_vertices.items():
            self._world_vertices[gid] = np.ascontiguousarray(
                points @ self.d.geom_xmat[gid].reshape(3, 3).T + self.d.geom_xpos[gid])

    def _distance_query(self, a, b, maximum):
        self._query_lower_bound = False
        self._query_source = "gjk"
        # Once the physical engine has a genuine penetrating/touching contact,
        # its signed depth and contact normal are already the relevant safety
        # observation. Avoid sending deeply intersecting convex hulls through a
        # separated-distance GJK iteration before reading that evidence.
        matching = [con for con in self.d.contact
                    if {int(con.geom1), int(con.geom2)} == {int(a), int(b)} and con.dist <= 0.]
        if matching:
            con = min(matching, key=lambda contact: float(contact.dist))
            distance = min(float(con.dist), -1e-9)
            normal = con.frame[:3].copy() * (1. if int(con.geom1) == a else -1.)
            self._fromto[:3] = con.pos - .5 * distance * normal
            self._fromto[3:] = con.pos + .5 * distance * normal
            self._query_status = 1
            self._query_source = "physical_contact"
            self.distance_contact_override_count += 1
            return distance
        self._load_geometry_library()
        self._prepare_world_vertices()
        vertices_a, vertices_b = self._world_vertices[a], self._world_vertices[b]
        pointer = ctypes.POINTER(ctypes.c_double)
        status = self._convex_distance(vertices_a.ctypes.data_as(pointer), len(vertices_a),
                                       vertices_b.ctypes.data_as(pointer), len(vertices_b),
                                       self._gjk_output.ctypes.data_as(pointer))
        self._query_status = int(status)
        if status < 0:
            from unified_mm.geometry_fallback import (Hull, DISTANCE_ACCURACY_M,
                                                     certify_distance, convex_distance_qp)
            self.distance_stall_count += 1
            certificate = None
            try:
                for gid in (a, b):
                    if gid not in self._fallback_hulls_world:
                        self._fallback_hulls_world[gid] = Hull.from_vertices(self._world_vertices[gid])
                certificate = certify_distance(vertices_a, vertices_b,
                    self._gjk_output[1:4], self._gjk_output[4:],
                    halfspaces=(self._fallback_hulls_world[a], self._fallback_hulls_world[b]))
            except (ValueError, RuntimeError):
                # A malformed/uncertified GJK witness must go through a fresh
                # original-hull solve, not become an invented positive distance.
                certificate = None
            if certificate is not None and certificate.certified:
                self.distance_stalled_but_certified_count += 1
                self._query_source = "gjk_stall_certified"
            else:
                self.distance_qp_fallback_count += 1
                initial = (self._gjk_output[1:].reshape(2, 3).copy()
                           if np.isfinite(self._gjk_output[1:]).all() else None)
                try:
                    certificate = convex_distance_qp(vertices_a, vertices_b, initial=initial)
                except Exception as error:
                    self.distance_backend_failure_count += 1
                    raise RuntimeError(f"Distance could not meet {DISTANCE_ACCURACY_M:g}m accuracy "
                        f"after GJK status {status}: {self.m.geom(a).name}/{self.m.geom(b).name}") from error
                self._query_source = certificate.solver
            self.distance_certificate_max_gap_m = max(self.distance_certificate_max_gap_m, certificate.gap)
            self.distance_certificate_max_primal_violation_m = max(
                self.distance_certificate_max_primal_violation_m, certificate.primal_violation_m)
            self.distance_certificate_max_kkt_residual_m = max(
                self.distance_certificate_max_kkt_residual_m, certificate.stationarity_residual_m)
            self._fromto[:] = np.r_[certificate.point_a, certificate.point_b]
            distance = certificate.distance
            # A certified sub-nanometer gap with zero lower bound is conservatively
            # treated as touching, never asserted to be a separated configuration.
            status = 1 if (certificate.lower_bound == 0. and certificate.upper_bound <= DISTANCE_ACCURACY_M) else 0
            self._query_status = status
        else:
            # Preserve the validated status-0/1 path and its numerical outputs.
            self._fromto[:] = self._gjk_output[1:]
            distance = float(self._gjk_output[0])
        if status == 1:
            # GJK intersection is already a safety violation. Physical contact
            # supplies the signed penetration and normal when available; absent
            # contact we retain a conservative tiny penetration, never clearance.
            distance = -1e-6
            normal = self.d.geom_xpos[b] - self.d.geom_xpos[a]
            normal /= max(np.linalg.norm(normal), 1e-12)
            center = .5 * (self._fromto[:3] + self._fromto[3:])
            for con in self.d.contact:
                if {int(con.geom1), int(con.geom2)} == {int(a), int(b)}:
                    if con.dist < distance:
                        distance = float(con.dist)
                        normal = con.frame[:3].copy() * (1. if int(con.geom1) == a else -1.)
                        center = con.pos.copy()
            self._fromto[:3] = center - .5 * distance * normal
            self._fromto[3:] = center + .5 * distance * normal
        if distance >= maximum:
            self._fromto[:] = 0.
            self._query_lower_bound = True
            return float(maximum)
        return distance

    def nominal_dynamics(self):
        """Nominal model evaluated at observations; never exposes plant mismatch."""
        self.nominal_d.qpos[:] = self.d.qpos
        self.nominal_d.qvel[:] = self.d.qvel
        mujoco.mj_forward(self.nominal_m, self.nominal_d)
        mujoco.mj_fullM(self.nominal_m, self._mass_matrix, self.nominal_d.qM)
        return self._mass_matrix.copy(), (self.nominal_d.qfrc_bias - self.nominal_d.qfrc_passive).copy()

    def _apply_mismatch(self):
        # Parameter uncertainty affects only the plant, never nominal_m. Keep
        # the exact observed q/v/time when recomputing MuJoCo derived constants.
        saved_q, saved_v, saved_t = self.d.qpos.copy(), self.d.qvel.copy(), float(self.d.time)
        rng = np.random.default_rng(1000 + self.seed)
        self.mass_scale_base = float(rng.uniform(1.30, 1.50))
        self.mass_scale_arms = [float(rng.uniform(.80, 1.20)) for _ in range(2)]
        scales = np.ones(self.m.nbody)
        for i in range(1, self.m.nbody):
            name = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, i) or ""
            scales[i] = self.mass_scale_arms[0] if name.startswith("left_") else (
                self.mass_scale_arms[1] if name.startswith("right_") else self.mass_scale_base)
        self.m.body_mass[:] = self._nominal_body_mass * scales
        self.m.body_inertia[:] = self._nominal_body_inertia * scales[:, None]
        mujoco.mj_setConst(self.m, self.d)
        self.d.qpos[:], self.d.qvel[:], self.d.time = saved_q, saved_v, saved_t
        self._mismatch_applied = True
        mujoco.mj_forward(self.m, self.d)

    def _instant_contact_metrics(self):
        peak, penetration = 0., 0.
        pairs = []
        for i in range(self.d.ncon):
            con = self.d.contact[i]
            pair = tuple(sorted((int(con.geom1), int(con.geom2))))
            if pair not in self._monitored_set:
                continue
            mujoco.mj_contactForce(self.m, self.d, i, self._wrench)
            peak = max(peak, float(np.linalg.norm(self._wrench[:3])))
            penetration = max(penetration, -float(con.dist))
            if con.dist < -1e-5:
                pairs.append(pair)
        return {"max_contact_n": peak, "penetration_m": penetration,
                "collision": bool(pairs), "pairs": pairs}

    def contact_metrics(self):
        instant = self._instant_contact_metrics()
        previous = self.last_step_contact
        return {"max_contact_n": max(instant["max_contact_n"], previous["max_contact_n"]),
                "penetration_m": max(instant["penetration_m"], previous["penetration_m"]),
                "collision": bool(instant["collision"] or previous["collision"])}

    def step(self, tau9, disturbed=False):
        tau = np.asarray(tau9, dtype=float)
        if tau.shape != (self.m.nv,) or not np.all(np.isfinite(tau)):
            raise ValueError(f"Expected {self.m.nv} finite generalized force commands")
        if disturbed and not self._mismatch_applied:
            self._apply_mismatch()
        self.d.ctrl[:] = np.clip(tau, -TORQUE_LIMITS, TORQUE_LIMITS)
        step_peak = {"max_contact_n": 0., "penetration_m": 0., "collision": False}
        for _ in range(round(CONTROL_DT / PHYSICS_DT)):
            self.d.qfrc_applied[:] = 0.
            if disturbed:
                # Simulates unmodelled velocity-dependent chassis drag and two
                # deterministic side pushes. These are forces in the dynamics,
                # not direct qpos/qvel edits, a hidden target change, or noise.
                t = float(self.d.time)
                phase = self.seed * .17
                lateral = 45. * math.sin(2. * math.pi * (t - 2.) / .8) if 2. < t < 2.8 else 0.
                lateral += 60. if 5. < t < 5.35 else 0.
                self.d.qfrc_applied[:3] = [-50. * self.d.qvel[0], lateral - 20. * self.d.qvel[1],
                                          7. * math.sin(1.3 * t + phase) - 12. * self.d.qvel[2]]
                self.last_external_generalized = self.d.qfrc_applied.copy()
                self.peak_external_force_n = max(self.peak_external_force_n, float(np.linalg.norm(self.d.qfrc_applied[:2])))
                self.disturbance_steps += 1
            else:
                self.last_external_generalized = np.zeros(self.m.nv)
            mujoco.mj_step(self.m, self.d)
            instantaneous = self._instant_contact_metrics()
            for name in ("max_contact_n", "penetration_m"):
                step_peak[name] = max(step_peak[name], instantaneous[name])
            step_peak["collision"] = step_peak["collision"] or instantaneous["collision"]
        # mj_step leaves some position-dependent fields at the pre-integration
        # position. Refresh once so every controller observation is synchronous.
        mujoco.mj_forward(self.m, self.d)
        self.last_step_contact = step_peak

    def render(self, path):
        """Save a reproducible overview image; no GUI window is created."""
        from PIL import Image
        renderer = mujoco.Renderer(self.m, height=720, width=1000)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [.85, 0., .92]
        camera.distance, camera.azimuth, camera.elevation = 3.8, 155., -32.
        # Transparency is a debugging display choice only. Restore materials so
        # subsequent first-person renders keep their actual opaque occlusions.
        walls = [self.m.geom(n).id for n in ("aisle_left", "aisle_right")]
        original_alpha = self.m.geom_rgba[walls, 3].copy()
        try:
            self.m.geom_rgba[walls, 3] = .20
            renderer.update_scene(self.d, camera)
            Image.fromarray(renderer.render()).save(Path(path))
        finally:
            self.m.geom_rgba[walls, 3] = original_alpha
            renderer.close()

    def metadata(self):
        from unified_mm.geometry_fallback import DISTANCE_ACCURACY_M
        return {
            "robot": "workspace JAKA S5 dual mobile robot geometry + calibrated mount/TCP; uncalibrated dynamic proxy",
            "source_mjcf": SOURCE.relative_to(ROOT).as_posix(),
            "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            "inertias": "vendor numerical JAKA masses/inertias preserved; NOT real S5 dynamics; base proxy 80 kg, diagonal [12,16,8] kg m^2",
            "gravity": "normal 9.81 m/s^2 gravity; original gravcomp removed, controller supplies compensation",
            "calibration_source": "leju_pause_mvp/leju_pause_mvp/sim_world.py: _configure_robot, TAUGHT_VERTICAL; 220mm arm mounts, 160mm TCP, left/right yaw45/135deg",
            "joint_mapping": [{"model_joint": n, "dof": i, "actuator": f"motor_{n}", "actuator_id": i} for i,n in enumerate(JOINT_NAMES)],
            "left_dofs": self.left_dofs.tolist(), "right_dofs": self.right_dofs.tolist(),
            "camera_position_base_m": self.camera_position_base.tolist(),
            "camera_rotation_base": self.camera_rotation_base.tolist(), "camera_fovy_deg": self.camera_fovy_deg,
            "distance_backend": "independent deterministic convex-hull GJK C++ distance with closest-point Jacobians; MuJoCo 3.4.0 contact solver only for physical response and penetration depth",
            "distance_backend_failure_count": self.distance_backend_failure_count,
            "distance_contact_override_count": self.distance_contact_override_count,
            "distance_stall_count": self.distance_stall_count,
            "distance_stalled_but_certified_count": self.distance_stalled_but_certified_count,
            "distance_qp_fallback_count": self.distance_qp_fallback_count,
            "distance_accuracy_m": DISTANCE_ACCURACY_M,
            "distance_certificate_max_accepted_gap_m": self.distance_certificate_max_gap_m,
            "distance_certificate_max_primal_violation_m": self.distance_certificate_max_primal_violation_m,
            "distance_certificate_max_kkt_residual_m": self.distance_certificate_max_kkt_residual_m,
            "distance_certificate_policy": "negative GJK status requires feasible original-hull witnesses, support-plane lower/upper gap <= distance_accuracy_m and KKT validation; otherwise independent 6-variable QP must meet the same certificate or the query fails explicitly",
            "physical_contact_distance": "existing penetrating contact is read before GJK; uses physical signed contact depth and normal",
            "collision_geometry": "original compiled JAKA convex mesh hulls and boxes; wheel cylinders conservatively circumscribed by32-sided prisms",
            "wheel_proxy_max_radial_overestimate_m": .1 * (1. / math.cos(math.pi / 32.) - 1.),
            "distance_fallback_queries": self.distance_fallback_queries,
            "required_clearance_m": {"environment": .035, "self": .005},
            "kinematic_geometry": "original JAKA link/fixture/frame geometry retained; finger/TCP calibration reused from existing sim_world",
            "base_model": "x/y/yaw support manifold; no wheel, tire, vertical motion or tip-over model",
            "joint_names": list(JOINT_NAMES), "nq": self.m.nq, "nv": self.m.nv, "nu": self.m.nu,
            "physics_dt_s": PHYSICS_DT, "control_dt_s": CONTROL_DT,
            "home_q": self.home.tolist(), "goal_position_m": self.goal.tolist(),
            "goal_rotation": self.goal_rotation.tolist(),
            "torque_limits": TORQUE_LIMITS.tolist(), "seed": self.seed,
            "obstacles": self.obstacle_specs,
            "monitored_environment_pairs": len(self.robot_geoms) * len(self.obstacle_geoms),
            "monitored_self_pairs": len(self.self_pairs),
            "excluded_self_pairs": [[mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, a),
                                     mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, b)]
                                    for a, b in self.excluded_self_pairs],
            "disturbance": {
                "implementation": "qfrc_applied forces at every MuJoCo substep; same formula and seed across methods",
                "x_force_N": "-50*vx",
                "y_force_N": "-20*vy +45*sin(2*pi*(t-2)/.8) for 2<t<2.8; +60 for 5<t<5.35",
                "yaw_torque_Nm": "7*sin(1.3*t+.17*seed)-12*yaw_rate",
                "parameter_mismatch": {"plant_only": True, "seed": 1000 + self.seed,
                    "base_mass_and_inertia_scale_range": [1.30, 1.50],
                    "per_arm_mass_and_inertia_scale_range": [.80, 1.20],
                    "actual_scale_base": getattr(self, "mass_scale_base", None),
                    "actual_scale_arms": getattr(self, "mass_scale_arms", None),
                    "controller_uses": "unscaled nominal_m evaluated at measured q,v via nominal_dynamics"},
                "limitations": "uncalibrated parameter/drag/force stress test; no stochastic tire slip or motor delay model"},
        }


if __name__ == "__main__":
    world = World()
    initial = world.kinematics()[0]
    distances = world.distances()
    print(json.dumps({"initial_tcp_m": initial.tolist(), "minimum_initial_distance_m": min(r["distance"] for r in distances),
                      "contact": world.contact_metrics(), "dimensions": [world.m.nq,world.m.nv,world.m.nu]}, indent=2))
    for _ in range(100):
        world.step(world.d.qfrc_bias - world.d.qfrc_passive)
    print("one_second_hold_q_error", float(np.max(np.abs(world.d.qpos - world.home))))
    print("one_second_hold_contact", world.contact_metrics())
