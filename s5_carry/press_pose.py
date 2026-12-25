"""Kinematic reach study only. No calls to site control software.

Tool frames follow the simulation's PGI TCP, not a verified mapping to the
frozen site's calibration. Finger edge contact is a model hypothesis.
"""
import numpy as np

from quest_s5_lab.shelf_entry import branch, candidate
from quest_s5_lab.teach_model import JOINT_STEP

from .kin import ArmPair, _rotations
from .cell import task, yaw
from .squeeze import DOWN

# Both local X axes point along base -X. The local +Z axes point inward
# and down by 45 deg. The nearest corner of a 20 mm wide pad is 7.07 mm
# closer to the carton than the TCP when both inner edges are aligned.
C = 2. ** -.5
TILTED = np.array([[[-1., 0., 0.], [0., C, -C], [0., -C, -C]],
                   [[-1., 0., 0.], [0., C, C], [0., C, -C]]])
EDGE = .010*C
PRESS = np.array([[[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]],
                  [[0., -1., 0.], [0., 0., 1.], [-1., 0., 0.]]])


class PressPair(ArmPair):
    """Start from the existing Pilot 05 branch for inward-facing wrists."""
    def __init__(self, fixtures=()):
        super().__init__(fixtures)
        self._press_seed = self.q.copy()

    def place(self, p, r=TILTED, gaps=(80., 80.)):
        """Set the initial simulated pose only. No trajectory from home."""
        p, r = np.asarray(p, float), np.asarray(r, float)
        if (p.shape != (2, 3) or r.shape != (2, 3, 3) or
                not np.isfinite(p).all() or not _rotations(r)):
            raise ValueError("Invalid initial TCP pose")
        old = self.gaps.copy()
        self.set_gaps(gaps)
        q, reason = candidate(self, p, r, self._press_seed)
        reason = reason or self._check(q)
        if reason:
            self.set_gaps(old)
            self._restore("")
            raise ValueError("无可用试操起点 · "+reason)
        self._accept(q)
        self.wanted = self.gaps.copy()
        return self


def reach(posture="tilted", variant=0, offset=None, travel=.150, lift=.100):
    """Nominal dual-TCP envelope without the carton. All lengths in metres.

    The hypothetical 2.5 mm per-side compression is *only* a clearance
    check for the robot and fixtures. It does not establish pressure.
    """
    rotation, depth, default_offset = {
        "tilted": (TILTED, EDGE, .010),
        "down": (DOWN, .054, .042),
        "inward": (PRESS, 0., .016),
    }[posture]
    if offset is None:
        offset = default_offset
    model = ArmPair if posture == "down" else PressPair
    fixtures = task("squeeze", variant).fixtures
    sign = 1-2*variant
    src = np.array([.54, -travel*sign, .90+offset])
    dest = np.array([.59, travel*sign, .90+offset])
    contact = .1205+depth
    free, held = contact+.030, contact-.0025
    entry, up = np.array([0., 0., .095]), np.array([0., 0., lift])
    angle = 15.*sign
    segments = [
        (src+entry, 0., free), (src, 0., free),
        (src, 0., held), (src+up, 0., held),
        (dest+up, angle, held), (dest, angle, held),
        (dest, angle, free), (dest+entry, angle, free),
    ]

    def tcp(center, deg, half):
        h = yaw(deg)
        return center+np.array([[0., half, 0.], [0., -half, 0.]])@h.T, h@rotation

    sim = model(fixtures).place(*tcp(*segments[0]))
    seed = branch(sim.s, sim.q)
    sigma, peak, samples = np.inf, 0., 1
    for previous, target in zip(segments, segments[1:]):
        start, end = np.r_[previous], np.r_[target]
        n = max(1, int(np.ceil(np.max(abs(end-start)/[.003, .003, .003, .35, .002]))))
        for point in np.linspace(start, end, n+1)[1:]:
            p, r = tcp(point[:3], point[3], point[4])
            q = sim.q.copy()
            sim.step(p, r)
            if sim.diagnostic:
                raise ValueError((point.tolist(), sim.diagnostic))
            peak = max(peak, float(abs(sim.q-q).max()))
            assert peak <= JOINT_STEP and branch(sim.s, sim.q) == seed
            assert max(abs(p-sim.p).max(), abs(r-sim.r).max()) < 1.e-7
            assert np.all(sim.gaps == 80.)
            sigma = min(sigma, sim.s.sigma(False), sim.s.sigma(True))
            samples += 1
    return dict(posture=posture, variant=variant, travel_half_m=travel, z_offset_m=offset,
                approach_half_m=free, loaded_half_m=held, samples=samples,
                min_sigma=round(sigma, 5), max_joint_step_deg=round(float(np.rad2deg(peak)), 4))


if __name__ == "__main__":
    for variant in (0, 1):
        for z in (0., .010, .020):
            print(reach("tilted", variant, offset=z))
        print(reach("down", variant))
        print(reach("inward", variant))
