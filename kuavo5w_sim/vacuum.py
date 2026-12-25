"""Finite-force, breakable four-cup vacuum surrogate (not CFD or calibration).

F_normal = pressure_difference * effective_area * efficiency. Lateral capacity
uses an assumed friction factor. Springs/dampers act at four physical anchors;
no payload pose assignment or payload weld is used. Negative gauge pressure is
reported in kPa. Geometry, pressure time constants and loads are assumptions.
"""
from __future__ import annotations
import math
import mujoco
import numpy as np
from .task_assets import bumper_sealable


class Vacuum:
    RADIUS = .03
    EFFICIENCY = .65
    SHEAR_FACTOR = .5
    NOMINAL_KPA = 45.
    MIN_READY_KPA = 32.

    def __init__(self, model, data, anchors):
        self.model, self.data = model, data
        self.body = model.body('box').id
        self.palms = [model.body(f'{side}_palm').id for side in ['left','right']]
        self.anchors = np.asarray(anchors, dtype=float)
        self.pressure = np.zeros(2)
        self.sealed = np.zeros(2, dtype=bool)
        self.overload_s = np.zeros(2)
        self.enabled = False
        self.leak = False
        self.attached = False
        self.failed = False
        self.max_force_N = 0.
        self.applied_force_N = 0.
        self.seal_gap_m = [1., 1.]

    def _velocity(self, body):
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
        return velocity

    def _points(self, side):
        palm = self.palms[side]
        rotation = self.data.xmat[palm].reshape(3,3)
        body_rotation = self.data.xmat[self.body].reshape(3,3)
        tool_points = [self.data.xpos[palm] + rotation @ np.array([0.,0.,z]) for z in [-.06,.06]]
        object_points = [self.data.xpos[self.body] + body_rotation @ a for a in self.anchors[side]]
        return tool_points, object_points, rotation, body_rotation

    def step(self, dt):
        body_velocity = self._velocity(self.body)
        total_force = 0.
        for side in range(2):
            tool, obj, rotation, body_rotation = self._points(side)
            gap = max(np.linalg.norm(a-b) for a,b in zip(tool,obj))
            self.seal_gap_m[side] = float(gap)
            normal_alignment = float(np.dot(rotation[:,0], body_rotation[:,0]))
            # Seal requires both cups close to their material surface patches.
            landing = all(bumper_sealable(a[1],a[2],self.RADIUS) for a in self.anchors[side])
            if self.enabled and not self.failed and not self.sealed[side] and landing and gap < .010 and normal_alignment > math.cos(math.radians(12)):
                self.sealed[side] = True
            if not self.enabled:
                self.sealed[side] = False
            target = (18. if self.leak else self.NOMINAL_KPA) if self.enabled and self.sealed[side] else 0.
            tau = .35 if target > self.pressure[side] else .65
            self.pressure[side] += (target-self.pressure[side])*(1-math.exp(-dt/tau))
            if not self.sealed[side]:
                continue
            # Per-cup force ellipsoid, with lower shear than normal capacity.
            capacity = self.pressure[side]*1000*math.pi*self.RADIUS**2*self.EFFICIENCY
            palm_velocity = self._velocity(self.palms[side])
            peak_ratio = 0.
            for tool_point, object_point in zip(tool,obj):
                vp = palm_velocity[3:] + np.cross(palm_velocity[:3], tool_point-self.data.xpos[self.palms[side]])
                vo = body_velocity[3:] + np.cross(body_velocity[:3], object_point-self.data.xpos[self.body])
                force = 1800.*(tool_point-object_point) + 42.*(vp-vo)
                local = rotation.T@force
                axes = np.array([capacity, capacity*self.SHEAR_FACTOR, capacity*self.SHEAR_FACTOR])
                ratio = float(np.linalg.norm(local/np.maximum(axes, .01)))
                peak_ratio = max(peak_ratio, ratio)
                # No invisible infinite-strength attachment: saturate the actual
                # applied force, and detach after sustained overload or peel.
                force /= max(1., ratio)
                mujoco.mj_applyFT(self.model, self.data, force, np.zeros(3), object_point, self.body, self.data.qfrc_applied)
                mujoco.mj_applyFT(self.model, self.data, -force, np.zeros(3), tool_point, self.palms[side], self.data.qfrc_applied)
                total_force += float(np.linalg.norm(force))
            self.overload_s[side] = self.overload_s[side]+dt if peak_ratio > 1.15 else max(0.,self.overload_s[side]-dt)
            if gap > .045 or normal_alignment < math.cos(math.radians(20)) or self.overload_s[side] > .12:
                self.sealed[side] = False
                self.failed = True
        self.attached = bool(self.sealed.all() and (self.pressure > 5.).all())
        self.applied_force_N = total_force
        self.max_force_N = max(self.max_force_N,total_force)

    @property
    def ready(self):
        return self.attached and bool((self.pressure >= self.MIN_READY_KPA).all()) and not self.failed

    def status(self):
        area = 2*math.pi*self.RADIUS**2  # two cups per arm
        capacity = float(np.sum(self.pressure*self.sealed)*1000*area*self.EFFICIENCY) if self.enabled else 0.
        return {'enabled':self.enabled,'sealed':self.sealed.tolist(),'attached':self.attached,
                'left_kpa':-float(self.pressure[0]),'right_kpa':-float(self.pressure[1]),
                'capacity_N':capacity,'shear_capacity_N':capacity*self.SHEAR_FACTOR,
                'load_N':float(self.model.body_mass[self.body]*9.81),
                'applied_force_N':self.applied_force_N,'leak':self.leak,
                'failed':self.failed,'ready':self.ready,'seal_gap_m':self.seal_gap_m,
                'model':'four anchor spring-damper, force saturated by delta_p*A; uncalibrated'}
