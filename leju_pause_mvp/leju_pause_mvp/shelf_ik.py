"""Six-dimensional, branch-continuous MuJoCo IK for the asymmetric rack grasp."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math
from typing import Callable, Iterable

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .sim_world import ARM_JOINTS, BASE_JOINTS, SIDES


CHARACTERISTIC_LENGTH_M = 0.5
POSITION_TOLERANCE_MM = 0.5
ROTATION_TOLERANCE_DEG = 0.4


@dataclass(frozen=True)
class Waypoint:
    name: str
    upper_xyz: tuple[float, float, float]
    lower_xyz: tuple[float, float, float]


@dataclass(frozen=True)
class ArmResult:
    side: str
    q_rad: np.ndarray
    position_mm: float
    rotation_deg: float
    sigma_min: float
    condition: float
    wrist_margin_deg: float
    joint_margin_deg: float
    nearest_joint: str

    @property
    def ok(self) -> bool:
        return self.position_mm <= POSITION_TOLERANCE_MM and self.rotation_deg <= ROTATION_TOLERANCE_DEG


@dataclass(frozen=True)
class PairResult:
    qpos: np.ndarray  # full MuJoCo qpos order, including all unmodified non-arm positions
    upper: ArmResult
    lower: ArmResult

    @property
    def ok(self) -> bool:
        return self.upper.ok and self.lower.ok


@dataclass(frozen=True)
class PathResult:
    samples: tuple[PairResult, ...]
    waypoints: tuple[Waypoint, ...]
    max_step_deg: float
    failed_at: str | None
    failure: str | None

    @property
    def ok(self) -> bool:
        return self.failed_at is None and bool(self.samples)

    @property
    def min_sigma(self) -> float:
        return min((min(s.upper.sigma_min, s.lower.sigma_min) for s in self.samples), default=0.0)

    @property
    def min_wrist_margin_deg(self) -> float:
        return min((min(s.upper.wrist_margin_deg, s.lower.wrist_margin_deg) for s in self.samples), default=0.0)

    @property
    def min_joint_margin_deg(self) -> float:
        return min((min(s.upper.joint_margin_deg, s.lower.joint_margin_deg) for s in self.samples), default=0.0)

    @property
    def max_condition(self) -> float:
        return max((max(s.upper.condition, s.lower.condition) for s in self.samples), default=math.inf)


def contact_rotation(pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Tool +Z follows +X and pitches down, roll turns around that tool axis.

    Zero roll has tool +X toward the robot's +Y. This is a declared rack-work
    convention in base coordinates, not the vendor's Euler-angle API convention.
    """
    pitch, roll = np.deg2rad((pitch_deg, roll_deg))
    tool_z = np.array((math.cos(pitch), 0.0, -math.sin(pitch)))
    tool_x = np.array((0.0, 1.0, 0.0))
    tool_y = np.cross(tool_z, tool_x)
    return np.column_stack((tool_x * math.cos(roll) + tool_y * math.sin(roll),
                            -tool_x * math.sin(roll) + tool_y * math.cos(roll),
                            tool_z))


@dataclass(frozen=True)
class _Arm:
    names: tuple[str, ...]
    pos: np.ndarray
    dof: np.ndarray
    low: np.ndarray
    high: np.ndarray
    site: int
    seed: np.ndarray


def _log_derivative(rotvec: np.ndarray) -> np.ndarray:
    """Derivative of log(exp(delta) exp(rotvec)) for spatial angular increments."""
    x, y, z = rotvec
    skew = np.array(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)))
    theta = np.linalg.norm(rotvec)
    coefficient = (1.0 / 12.0 if theta < 1e-5 else
                   (1.0 - theta / (2.0 * math.tan(theta / 2.0))) / (theta * theta))
    return np.eye(3) - 0.5 * skew + coefficient * (skew @ skew)


class DualIK:
    """Fixed-base arm kinematics, with separate left/right solutions and shared qpos."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self._data = mujoco.MjData(model)
        self.default_seed = data.qpos.copy()
        for name in BASE_JOINTS:
            self.default_seed[model.joint(name).qposadr[0]] = 0.0
        self._data.qpos[:] = self.default_seed
        self._jp = np.zeros((3, model.nv))
        self._jr = np.zeros_like(self._jp)
        self.arms = {}
        for side, names in zip(SIDES, ARM_JOINTS):
            joint_ids = [model.joint(name).id for name in names]
            q_indices = model.jnt_qposadr[joint_ids]
            limits = model.jnt_range[joint_ids]
            self.arms[side] = _Arm(names, q_indices, model.jnt_dofadr[joint_ids],
                                   limits[:, 0], limits[:, 1], model.site(f"{side}_tcp").id,
                                   self.default_seed[q_indices].copy())
        self.arm_qpos = np.r_[self.arms["left"].pos, self.arms["right"].pos]

    def _check_seed(self, seed) -> np.ndarray:
        if seed is None:
            return self.default_seed.copy()
        qpos = np.asarray(seed, dtype=float)
        if qpos.shape != (self.model.nq,) or not np.isfinite(qpos).all():
            raise ValueError("seed must be a finite full MuJoCo qpos vector")
        return qpos.copy()

    def _solve_arm(self, side, xyz, target_rotation, seed, max_nfev=52):
        arm = self.arms[side]
        xyz = np.asarray(xyz, dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError("TCP target must be a finite XYZ vector in model metres")
        previous = residual = jacobian = rotvec = None

        def evaluate(q):
            nonlocal previous, residual, jacobian, rotvec
            if previous is not None and np.array_equal(previous, q):
                return
            previous = q.copy()
            self._data.qpos[arm.pos] = q
            mujoco.mj_kinematics(self.model, self._data)
            mujoco.mj_comPos(self.model, self._data)
            current = self._data.site_xmat[arm.site].reshape(3, 3)
            error_xyz = self._data.site_xpos[arm.site] - xyz
            rotvec = Rotation.from_matrix(current @ target_rotation.T).as_rotvec()
            residual = np.r_[error_xyz / CHARACTERISTIC_LENGTH_M, rotvec]
            mujoco.mj_jacSite(self.model, self._data, self._jp, self._jr, arm.site)
            linear = self._jp[:, arm.dof] / CHARACTERISTIC_LENGTH_M
            angular = _log_derivative(rotvec) @ self._jr[:, arm.dof]
            jacobian = np.vstack((linear, angular))

        def fun(q):
            evaluate(q)
            return residual

        def jac(q):
            evaluate(q)
            return jacobian

        safe_seed = np.clip(seed, arm.low + 1e-6, arm.high - 1e-6)
        fit = least_squares(fun, safe_seed, jac=jac, bounds=(arm.low, arm.high), max_nfev=max_nfev,
                            gtol=2e-9, ftol=2e-9, xtol=2e-9)
        evaluate(fit.x)
        spectrum = np.linalg.svd(np.vstack((self._jp[:, arm.dof] / CHARACTERISTIC_LENGTH_M,
                                             self._jr[:, arm.dof])), compute_uv=False)
        nearest = np.rad2deg(np.minimum(fit.x - arm.low, arm.high - fit.x))
        j_min = int(np.argmin(nearest))
        wrist = abs((fit.x[4] + math.pi / 2) % math.pi - math.pi / 2)
        return ArmResult(
            side, fit.x.copy(), float(np.linalg.norm(residual[:3]) * CHARACTERISTIC_LENGTH_M * 1000.0),
            math.degrees(float(np.linalg.norm(rotvec))), float(spectrum[-1]),
            float(spectrum[0] / max(spectrum[-1], np.finfo(float).eps)), math.degrees(wrist),
            float(nearest[j_min]), arm.names[j_min],
        )

    def solve_pair(self, wp_upper_xyz, wp_lower_xyz, upper_side, upper_roll_deg, lower_roll_deg, seed=None):
        if upper_side not in SIDES:
            raise ValueError("upper_side must be 'left' or 'right'")
        qpos = self._check_seed(seed)
        self._data.qpos[:] = qpos
        lower_side = "right" if upper_side == "left" else "left"
        upper = self._solve_arm(upper_side, wp_upper_xyz, contact_rotation(45.0, upper_roll_deg),
                                qpos[self.arms[upper_side].pos])
        lower = self._solve_arm(lower_side, wp_lower_xyz, contact_rotation(0.0, lower_roll_deg),
                                qpos[self.arms[lower_side].pos])
        qpos[self.arms[upper_side].pos] = upper.q_rad
        qpos[self.arms[lower_side].pos] = lower.q_rad
        return PairResult(qpos, upper, lower)

    def _seeds(self, side, qpos):
        arm = self.arms[side]
        near = qpos[arm.pos]
        # Analytic shoulder/elbow/wrist flips are only numerical seeds. Each
        # actual branch is accepted by the constrained pose solver.
        direct_flips = (
            (1, 1, 1, 1, 1, 1), (1, 1, -1, 1, 1, 1), (1, 1, 1, 1, -1, 1),
            (1, 1, -1, 1, -1, 1), (-1, 1, 1, 1, 1, 1), (-1, 1, -1, 1, -1, 1),
        )
        for flip in direct_flips:
            yield near * flip
        for shoulder, elbow, wrist in product((-1, 1), repeat=3):
            yield np.array((shoulder * 1.45, 1.2, elbow * 1.85, 1.1, wrist * 1.15, 0.0))
        yield (arm.low + arm.high) / 2.0

    def _arm_candidates(self, side, xyz, orientation, qpos):
        results = []
        self._data.qpos[:] = qpos
        for seed in self._seeds(side, qpos):
            solved = self._solve_arm(side, xyz, orientation, seed, max_nfev=68)
            if not solved.ok:
                continue
            for index, prior in enumerate(results):
                physical_difference = (prior.q_rad - solved.q_rad + math.pi) % (2.0 * math.pi) - math.pi
                if np.max(np.abs(physical_difference)) < 0.06:
                    # Equivalent revolutions do not increase geometric coverage.
                    # Keep the representation with the most joint-limit reserve.
                    if solved.joint_margin_deg > prior.joint_margin_deg:
                        results[index] = solved
                    break
            else:
                results.append(solved)
        return results

    def pair_candidates(self, wp_upper_xyz, wp_lower_xyz, upper_side, upper_roll_deg, lower_roll_deg,
                        seed=None, max_pairs=12):
        """Enumerate successful independent arm branches before collision filtering."""
        if upper_side not in SIDES:
            raise ValueError("upper_side must be 'left' or 'right'")
        qpos = self._check_seed(seed)
        lower_side = "right" if upper_side == "left" else "left"
        results_u = self._arm_candidates(upper_side, wp_upper_xyz, contact_rotation(45.0, upper_roll_deg), qpos)
        results_l = self._arm_candidates(lower_side, wp_lower_xyz, contact_rotation(0.0, lower_roll_deg), qpos)
        candidates = []
        for upper, lower in product(results_u, results_l):
            candidate = qpos.copy()
            candidate[self.arms[upper_side].pos] = upper.q_rad
            candidate[self.arms[lower_side].pos] = lower.q_rad
            candidates.append(PairResult(candidate, upper, lower))
        # Preserve repeatable branch coverage and prefer larger joint reserve.
        candidates.sort(key=lambda p: (-min(p.upper.joint_margin_deg, p.lower.joint_margin_deg),
                                       -min(p.upper.sigma_min, p.lower.sigma_min),
                                       np.linalg.norm(p.qpos[self.arm_qpos] - qpos[self.arm_qpos])))
        return candidates[:max_pairs]

    def solve_path(self, waypoints: Iterable[Waypoint], upper_side, upper_roll_deg, lower_roll_deg,
                   seed=None, callback: Callable[[Waypoint, PairResult], None] | None = None,
                   max_allowed_step_deg=15.0):
        """Track one branch with previous-sample seeding; refuse discontinuous jumps."""
        old = self._check_seed(seed)
        samples = []
        visited = []
        step = 0.0
        for wp in waypoints:
            result = self.solve_pair(wp.upper_xyz, wp.lower_xyz, upper_side, upper_roll_deg, lower_roll_deg, seed=old)
            if samples:
                latest = math.degrees(float(np.max(np.abs(result.qpos[self.arm_qpos] - old[self.arm_qpos]))))
                step = max(step, latest)
            else:
                latest = 0.0
            samples.append(result)
            visited.append(wp)
            if callback is not None:
                callback(wp, result)
            if not result.ok:
                return PathResult(tuple(samples), tuple(visited), step, wp.name, "ik_residual")
            if latest > max_allowed_step_deg:
                return PathResult(tuple(samples), tuple(visited), step, wp.name, "joint_step")
            old = result.qpos
        return PathResult(tuple(samples), tuple(visited), step, None, None)
