"""Certified rare fallback for convex-geometry distance stalls.

The optimization has six point coordinates rather than one variable per mesh
vertex. It does not depend on MuJoCo distance queries and never changes robot
geometry. This module is prepared separately; importing it does not modify the
active model, DLL, controller, or experiment configuration.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.optimize import LinearConstraint, minimize, nnls
from scipy.spatial import ConvexHull


DISTANCE_ACCURACY_M = 1e-9


@dataclass
class Hull:
    vertices: np.ndarray
    normals: np.ndarray
    offsets: np.ndarray
    interior: np.ndarray
    scale: float

    @classmethod
    def from_vertices(cls, vertices):
        values = np.asarray(vertices, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 3 or len(values) < 4 or not np.isfinite(values).all():
            raise ValueError("Expected finite full-dimensional convex vertices with shape (N,3)")
        hull = ConvexHull(values)
        points = np.ascontiguousarray(values[hull.vertices])
        normals = np.ascontiguousarray(hull.equations[:, :3])
        offsets = np.ascontiguousarray(hull.equations[:, 3])
        interior = points.mean(axis=0)
        scale = max(float(np.linalg.norm(np.ptp(points, axis=0))), 1e-3)
        if np.max(normals @ interior + offsets) >= 0.:
            raise ValueError("A strictly interior hull centroid could not be established")
        return cls(points, normals, offsets, interior, scale)

    def feasible_point(self, candidate):
        """Pull a candidate infinitesimally into the true hull halfspaces."""
        point = np.asarray(candidate, dtype=np.float64)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("Nonfinite candidate witness")
        residual = self.normals @ point + self.offsets
        guard = max(32. * np.finfo(float).eps * max(1., np.max(np.abs(point))), 1e-13 * self.scale)
        if residual.max() <= -guard:
            return point.copy()
        center_residual = self.normals @ self.interior + self.offsets
        if center_residual.max() >= -guard:
            raise ValueError("Hull is too thin for the requested feasible-point guard")
        affected = residual > -guard
        mixing = float(np.max((residual[affected] + guard) /
                              (residual[affected] - center_residual[affected])))
        mixing = min(1., max(0., mixing) + 8. * np.finfo(float).eps)
        result = (1. - mixing) * point + mixing * self.interior
        if np.max(self.normals @ result + self.offsets) > guard:
            raise RuntimeError("Witness feasibility restoration failed")
        return result


@dataclass
class DistanceCertificate:
    distance: float
    point_a: np.ndarray
    point_b: np.ndarray
    lower_bound: float
    upper_bound: float
    gap: float
    accuracy_m: float
    primal_violation_m: float
    stationarity_residual_m: float
    complementarity_m2: float
    kkt_passed: bool
    certified: bool
    solver: str = "witness_certificate"
    solver_status: str = ""
    iterations: int = 0
    elapsed_s: float = 0.

    def as_dict(self):
        result = asdict(self)
        result["point_a"] = self.point_a.tolist()
        result["point_b"] = self.point_b.tolist()
        return result


def certify_witnesses(hull_a, hull_b, point_a, point_b, accuracy_m=DISTANCE_ACCURACY_M):
    """Bound true distance with feasible witnesses and a support-plane lower bound.

    Solver success alone is insufficient. The upper bound comes from feasible
    original-hull points; the lower bound comes from original-vertex supports.
    KKT residuals are independently checked using nonnegative active-face duals.
    """
    if accuracy_m <= 0 or not np.isfinite(accuracy_m):
        raise ValueError("Distance accuracy must be finite and positive")
    a = hull_a if isinstance(hull_a, Hull) else Hull.from_vertices(hull_a)
    b = hull_b if isinstance(hull_b, Hull) else Hull.from_vertices(hull_b)
    pa, pb = a.feasible_point(point_a), b.feasible_point(point_b)
    difference = pa - pb
    distance = float(np.linalg.norm(difference))
    coordinate_scale = max(1., float(np.max(np.abs(a.vertices))), float(np.max(np.abs(b.vertices))))
    arithmetic_guard = 64. * np.finfo(float).eps * coordinate_scale
    upper = distance + arithmetic_guard
    residual_a, residual_b = a.normals @ pa + a.offsets, b.normals @ pb + b.offsets
    primal = max(0., float(np.max(residual_a)), float(np.max(residual_b)))
    geometry_scale = max(1., a.scale, b.scale)
    active_band = max(20. * accuracy_m, 1e-7 * geometry_scale)
    ia, ib = residual_a >= -active_band, residual_b >= -active_band
    # Any unit separating direction supplies a valid lower bound. Near a tiny
    # gap, subtracting two meter-scale witness positions can poorly determine
    # their direction even when the witnesses themselves are accurate. Active
    # face normals and edge-edge cross products avoid that cancellation, and
    # improve the bound without relaxing the single distance-accuracy target.
    directions = []
    if distance > arithmetic_guard:
        directions.append(difference / distance)
    directions.extend(-a.normals[ia])
    directions.extend(b.normals[ib])
    tangents = []
    for normals_active in (a.normals[ia], b.normals[ib]):
        if len(normals_active):
            _, singular, vt = np.linalg.svd(normals_active, full_matrices=True)
            rank = int((singular > 1e-8).sum())
            tangents.append(vt[-1] if rank == 2 else None)
        else:
            tangents.append(None)
    if all(tangent is not None for tangent in tangents):
        cross = np.cross(tangents[0], tangents[1])
        if np.linalg.norm(cross) > 1e-10:
            cross /= np.linalg.norm(cross)
            directions.extend((cross, -cross))
    lower = 0.
    for direction in directions:
        lower = max(lower, float(np.min(a.vertices @ direction) - np.max(b.vertices @ direction))
                    - arithmetic_guard)
    lower = max(0., lower)
    gap = max(0., upper - lower)
    constraints = np.zeros((int(ia.sum() + ib.sum()), 6))
    constraints[:ia.sum(), :3] = a.normals[ia]
    constraints[ia.sum():, 3:] = b.normals[ib]
    gradient = np.r_[difference, -difference]
    if len(constraints):
        dual, _ = nnls(constraints.T, -gradient, maxiter=max(300, len(constraints) * 20))
        stationarity = float(np.max(np.abs(gradient + constraints.T @ dual)))
        active_residual = np.r_[residual_a[ia], residual_b[ib]]
        complementarity = float(np.max(np.abs(dual * active_residual)))
    else:
        stationarity = float(np.max(np.abs(gradient)))
        complementarity = 0.
    kkt = (stationarity <= max(1e-7 * geometry_scale, 10. * accuracy_m)
           and complementarity <= max(1e-8 * geometry_scale ** 2, 10. * accuracy_m))
    certified = bool(primal <= arithmetic_guard and gap <= accuracy_m and kkt)
    return DistanceCertificate(distance, pa, pb, lower, upper, gap, accuracy_m, primal,
                               stationarity, complementarity, kkt, certified)


def certify_distance(vertices_a, vertices_b, point_a, point_b, halfspaces=None,
                     accuracy_m=DISTANCE_ACCURACY_M):
    """Public certificate entry point; halfspaces may cache a pair of Hull objects."""
    if halfspaces is None:
        a, b = vertices_a, vertices_b
    else:
        if len(halfspaces) != 2 or not all(isinstance(value, Hull) for value in halfspaces):
            raise ValueError("halfspaces must be a pair of cached Hull objects")
        a, b = halfspaces
    return certify_witnesses(a, b, point_a, point_b, accuracy_m)


def convex_distance_qp(vertices_a, vertices_b, initial=None, accuracy_m=DISTANCE_ACCURACY_M):
    """Return a certified closest-point result, or raise rather than invent clearance.

    OSQP is the first six-variable solve. SLSQP provides a separate convex-QP
    solve if its candidate does not satisfy the independent distance certificate.
    Both optimize exactly the original hulls; no distance-margin approximation,
    shape inflation, barycentric regularization or hidden mesh substitution is
    used. The feasibility restoration in certify_witnesses only moves points
    inward and is included in the final upper/lower-bound check.
    """
    started = perf_counter()
    a, b = Hull.from_vertices(vertices_a), Hull.from_vertices(vertices_b)
    center = .5 * (a.interior + b.interior)
    scale = max(1e-3, a.scale, b.scale)
    normals = np.zeros((len(a.normals) + len(b.normals), 6))
    normals[:len(a.normals), :3] = a.normals
    normals[len(a.normals):, 3:] = b.normals
    limits = -np.r_[a.normals @ center + a.offsets,
                    b.normals @ center + b.offsets] / scale
    matrix = np.block([[np.eye(3), -np.eye(3)], [-np.eye(3), np.eye(3)]])
    if initial is None:
        initial_points = np.r_[a.interior, b.interior]
    else:
        values = np.asarray(initial, dtype=float).reshape(2, 3)
        initial_points = np.r_[a.feasible_point(values[0]), b.feasible_point(values[1])]
    initial_scaled = (initial_points - np.tile(center, 2)) / scale
    attempts = []

    def evaluate(candidate, solver, status, iterations):
        if candidate is None or not np.isfinite(candidate).all():
            return None
        points = np.asarray(candidate) * scale + np.tile(center, 2)
        try:
            result = certify_witnesses(a, b, points[:3], points[3:], accuracy_m)
        except (ValueError, RuntimeError) as error:
            attempts.append(f"{solver}: certificate error {error}")
            return None
        result.solver, result.solver_status = solver, str(status)
        result.iterations, result.elapsed_s = int(iterations), perf_counter() - started
        attempts.append(f"{solver}: gap={result.gap:.6g}, KKT={result.kkt_passed}, status={status}")
        return result if result.certified else None

    import osqp
    solver = osqp.OSQP()
    solver.setup(P=sparse.csc_matrix(np.triu(matrix)), q=np.zeros(6),
                 A=sparse.csc_matrix(normals), l=np.full(len(limits), -np.inf), u=limits,
                 verbose=False, eps_abs=1e-11, eps_rel=1e-11, max_iter=30000,
                 polishing=True, check_termination=25)
    solver.warm_start(x=initial_scaled)
    solution = solver.solve(raise_error=False)
    certified = evaluate(solution.x, "osqp_6var", solution.info.status, solution.info.iter)
    if certified is not None:
        return certified

    def objective(point):
        delta = point[:3] - point[3:]
        return .5 * float(delta @ delta)

    def jacobian(point):
        return matrix @ point

    result = minimize(objective, initial_scaled, jac=jacobian, method="SLSQP",
                      constraints=[LinearConstraint(normals, -np.inf, limits)],
                      options={"ftol": 1e-14, "maxiter": 1000, "disp": False})
    certified = evaluate(result.x, "slsqp_6var", result.message, result.nit)
    if certified is not None:
        return certified
    raise RuntimeError("Convex distance fallback could not certify the requested accuracy: "
                       + "; ".join(attempts))
