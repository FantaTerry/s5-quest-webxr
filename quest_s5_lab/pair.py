"""One-dimensional, two-free-part approach proxy on the dual-S5 MJCF.

Millimetres for allocation, SI in MuJoCo. No hardware, payload or contact task.
Run from the workspace root with python -B -m quest_s5_lab.pair.
"""
import json

import numpy as np
from scipy.spatial.transform import Rotation

from .routes import GAP, OUT, Scene, ToolGaps, angle_deg


CASES = {"left": (200, 300), "right": (300, 200), "center": (250, 250)}
REQUEST = np.r_[0:202:2, np.full(20, 200), 198:-1:-2]
RESERVE_MM = 2  # along Y after last valid 1 mm sample, not a surface clearance
LIMIT_MM = 50
DIRECTORY = OUT / "pair"
TILT = np.deg2rad(75.)
FRAMES = np.array([[[0., -v, 0.],
                    [-v*np.sin(TILT), 0., -v*np.cos(TILT)],
                    [np.cos(TILT), 0., -np.sin(TILT)]] for v in (1, -1)])
FRAMES[1, :, :2] *= -1  # roll the right tool so its camera faces away


def solve(s, q, side, y_mm):
    q = q.copy()
    idx = slice(6*side, 6*side+6)
    b = (s.left, s.right)[side]
    pos = np.array([.46, (1-2*side)*y_mm/1000., 1.04])
    for _ in range(48):
        s.fk(q)
        err = np.r_[pos - s.d.xpos[b],
                    Rotation.from_matrix(FRAMES[side] @ s.d.xmat[b].reshape(3, 3).T).as_rotvec()]
        if err @ err < 1e-18:
            return q
        step = np.linalg.solve(s.jac(bool(side)), err)
        q[idx] += step/max(1., np.max(np.abs(step))/.23)
    raise RuntimeError(f"IK failed at side {side}, |Y| {y_mm}")


def calibrate(s):
    """Scan one branch with partner parked. Recheck every combined pose later."""
    seed = s.home.copy()
    seed[11] -= np.pi
    for side in (0, 1):
        seed = solve(s, seed, side, 300)
    tables, limits = [], []
    for side in (0, 1):
        q, table = seed, {}
        idx = slice(6*side, 6*side+6)
        for y in range(300, 99, -1):
            q = solve(s, q, side, y)
            reason = s.quality(q[idx], bool(side)) or s.collision()
            if reason:
                limits.append(dict(first_rejected_abs_y_mm=y, reason=reason,
                                   stop_abs_y_mm=y+1+RESERVE_MM))
                break
            table[y] = q[idx].copy()
        else:
            raise RuntimeError("Did not find the expected limit. Review the test slice.")
        tables.append(table)
    return tables, limits


def allocate(d, caps, mode="project", budget=LIMIT_MM, peak=200):
    """Maximize total closure, then minimize |midpoint displacement|."""
    a, b = caps
    if min(d, a, b, budget) < 0:
        raise ValueError("Negative travel or tolerance")
    if mode == "independent":
        return min(d/2, a), min(d/2, b)
    if mode == "fixed":
        # Best constant split per start with knowledge of the maximum request.
        if peak <= 0 or peak > min(a+b, 2*(min(a, b)+budget)) or peak < d:
            raise ValueError("No valid full-stroke split")
        l = d*np.clip(.5, 1-b/peak, a/peak)
        return l, d-l
    if mode == "equal":
        budget = 0
    elif mode != "project":
        raise ValueError(mode)
    g = min(d, a+b, 2*(min(a, b)+budget))
    l = np.clip(g/2, max(0., g-b, g/2-budget), min(a, g, g/2+budget))
    return l, g-l


def pose(s, tables, targets):
    # Integer lookup for symmetric and adaptive splits. Refine fractional
    # targets of the constant split, avoiding a quantization disadvantage.
    q = np.concatenate([t[round(y)] for t, y in zip(tables, targets)])
    for side, y in enumerate(targets):
        if abs(y-round(y)) > 1e-8:
            q = solve(s, q, side, y)
    return q


def validate(s, q):
    s.fk(q)
    reason = s.quality(q[:6]) or s.quality(q[6:], True) or s.collision()
    if reason:
        raise RuntimeError(reason)
    gap = ToolGaps(s).path([s.d.xpos[s.left]])[0]
    if gap < GAP:
        raise RuntimeError("Insufficient tool separation")
    p = s.d.xpos[[s.left, s.right]].copy()
    r = s.d.xmat[[s.left, s.right]].reshape(2, 3, 3)
    return p, max(angle_deg(a, b) for a, b in zip(r, FRAMES)), min(s.sigma(), s.sigma(True)), gap


def evaluate(s, tables, start, caps, mode, budget=LIMIT_MM):
    commands = np.array([allocate(float(d), caps, mode, budget) for d in REQUEST])
    qs = np.array([pose(s, tables, start-move) for move in commands])
    q_deg = np.rad2deg(qs)
    step = np.abs(np.diff(q_deg, axis=0)).max()
    if step > 15.:
        raise RuntimeError("Discontinuous IK")
    positions, angles, sigma, gaps = zip(*(validate(s, q) for q in qs))
    p = 1000*np.array(positions)
    travel = (p[:, :, 1] - p[0, :, 1])*[-1., 1.]
    closure = travel.sum(axis=1)
    shift = (travel[:, 1]-travel[:, 0])/2
    if (np.max(abs(travel-commands)) > .001 or max(angles) > .001
            or np.max(abs(p[:, :, [0, 2]]-[460., 1040.])) > .001):
        raise RuntimeError("Unexpected pose error")
    peak_idx = int(np.argmax(REQUEST))
    rev = int(np.flatnonzero(np.diff(REQUEST) < 0)[0])
    first_motion = rev+1+int(np.flatnonzero(closure[rev+1:] < closure[rev]-.001)[0])
    stats = dict(closure_mm=closure[peak_idx], midpoint_at_peak_mm=shift[peak_idx],
                 mean_abs_midpoint_forward_mm=np.abs(shift[:peak_idx+1]).mean(),
                 reverse_idle_total_mm=float(REQUEST[rev]-REQUEST[first_motion-1]),
                 return_error_mm=np.max(abs(travel[-1])), max_step_deg=step,
                 max_angle_error_deg=max(angles), min_sigma=min(sigma),
                 min_tool_gap_bound_mm=1000*min(gaps))
    return ({k: round(float(v), 7) for k, v in stats.items()},
            dict(q_deg=q_deg.round(9).tolist(), closure_mm=closure.round(6).tolist(),
                 center_shift_mm=shift.round(6).tolist()))


def main():
    s = Scene()
    tables, limits = calibrate(s)
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    summary = dict(model_sha256=s.hash, margin_mm=1000*GAP, reserve_y_mm=RESERVE_MM,
                   limits=limits, max_shift_mm=LIMIT_MM, cases={})
    for name, start in CASES.items():
        caps = [y-lim["stop_abs_y_mm"] for y, lim in zip(start, limits)]
        case = dict(start_abs_y_mm=start, caps_mm=caps, methods={})
        summary["cases"][name] = case
        trace = dict(request_mm=REQUEST.tolist(), start_abs_y_mm=start)
        for label in ("equal", "independent", "fixed", "project20", "project"):
            stats, trace[label] = evaluate(s, tables, start, caps,
                                           "project" if label == "project20" else label,
                                           20 if label == "project20" else LIMIT_MM)
            case["methods"][label] = stats
            print(name, label, stats["closure_mm"], stats["midpoint_at_peak_mm"])
        if name == "left":
            (DIRECTORY / "left.json").write_text(json.dumps(trace, separators=(",", ":"))+"\n")
    (DIRECTORY / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    main()
