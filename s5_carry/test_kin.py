"""Nominal *unloaded* work envelope and guard checks. These do not score a carry."""
import unittest

import numpy as np

from quest_s5_lab.shelf_entry import branch
from quest_s5_lab.teach_model import JOINT_STEP, STEP_M

from .cell import task, yaw
from .kin import ArmPair, FORWARD


def _envelope(cell):
    """Nominal TCP positions at article approach, turn and local retreat."""
    a, b, angle = cell.start, cell.end, cell.angle
    lift = np.array([0., 0., cell.rise])
    away = np.array([-cell.approach, 0., 0.])
    yield a + away, 0, 80
    yield a, 0, 80
    yield a, 0, 28
    yield a + lift, 0, 28
    if cell.mode == "shelf":
        # Bring the rear face past the divider before moving sideways.
        yield a + lift - [.233, 0., 0.], 0, 28
        yield b + lift - [.233, 0., 0.], 0, 28
    yield b + lift, angle, 28
    yield b, angle, 28
    yield b, angle, 80
    yield b + yaw(angle) @ away, angle, 80


def _path(cell):
    start = None
    for p, ang, gap in _envelope(cell):
        end = np.r_[p, ang, gap]
        if start is not None:
            increments = [.003, .003, .003, .3, 2.]
            n = max(1, int(np.ceil(np.max(np.abs((end-start)/increments)))))
            for step in np.linspace(start, end, n+1)[1:]:
                rot = yaw(step[3])
                yield cell.offset @ rot.T + step[:3], rot @ FORWARD, step[4]
        start = end


class TestCarryKinematics(unittest.TestCase):
    def test_do_not_switch_elbow_or_skip_failed_segments(self):
        for mode in ("fixed", "shelf", "long"):
            for variant in (0, 1):
                with self.subTest(mode=mode, variant=variant):
                    cell = task(mode, variant)
                    sim = ArmPair(cell.fixtures).place(cell.initial)
                    original = branch(sim.s, sim.q)
                    for p, r, gap in _path(cell):
                        before = sim.q.copy()
                        sim.set_gaps([gap, gap])
                        sim.step(p, r)
                        self.assertFalse(sim.diagnostic, (p, sim.diagnostic))
                        self.assertLess(np.max(abs(sim.p-p)), 1.e-7)
                        self.assertLess(np.max(abs(sim.r-r)), 1.e-7)
                        self.assertLessEqual(np.max(abs(sim.q-before)), JOINT_STEP)
                        self.assertEqual(branch(sim.s, sim.q), original)

    def test_table_clearance_negative_control(self):
        # With just 58 mm under the centreline, the outer PGI housing
        # reaches the table margin. Neither arm can continue alone.
        table = dict(name="table", center=[.818, 0., .92], size=[.61, 1.04, .044])
        start = np.array([[.59, .156, 1.], [.59, -.304, 1.]])
        sim = ArmPair([table]).place(start)
        for _ in range(10):
            before = sim.q.copy()
            sim.step(start + [.04, 0., 0.], FORWARD)
            if sim.diagnostic:
                break
        self.assertEqual(sim.diagnostic["fixture"], "table")
        self.assertIn("gripper_body", sim.diagnostic["robot_part"])
        np.testing.assert_array_equal(sim.q, before)
        np.testing.assert_allclose(sim.s.d.xpos[[sim.s.left, sim.s.right]], sim.p)
        sim.step(start, FORWARD)
        self.assertFalse(sim.diagnostic)

    def test_pillar_limit_and_retreat(self):
        start = np.array([[.55, .178, 1.], [.55, .042, 1.]])
        sim = ArmPair().place(start)
        for _ in range(15):
            before = sim.q.copy()
            sim.step(start - [.075, 0., 0.], FORWARD)
            if sim.diagnostic:
                break
        self.assertIn("立柱", sim.diagnostic["cause"])
        np.testing.assert_array_equal(sim.q, before)
        sim.step(start, FORWARD)
        self.assertFalse(sim.diagnostic)

    def test_shared_rate_and_parked_hand(self):
        cell = task("fixed")
        sim = ArmPair(cell.fixtures).place(cell.initial)
        p = sim.p.copy()
        sim.step(p+np.array([[.02, 0., 0.], [.01, 0., 0.]]), FORWARD)
        np.testing.assert_allclose(sim.p[:, 0]-p[:, 0], [STEP_M, STEP_M*.5], atol=1.e-7)
        parked = sim.q[6:].copy()
        sim.step(p, FORWARD, active=(True, False))
        sim.jaws([1., 1.], .02, (True, False))
        np.testing.assert_array_equal(sim.q[6:], parked)
        np.testing.assert_allclose(sim.gaps, [76.4, 80.])

    def test_rotated_fixture_and_invalid_pose(self):
        cell = task("fixed")
        bad = dict(name="bar", center=cell.initial[0] - [.10, 0., 0.],
                   size=[.01, .02, .08], rotation=yaw(35))
        sim = ArmPair([bad])
        with self.assertRaisesRegex(ValueError, "bar"):
            sim.place(cell.initial, gaps=[34., 34.])
        np.testing.assert_allclose(sim.gaps, [80., 80.])
        with self.assertRaises(ValueError):
            sim.place(cell.initial, -FORWARD)
        q = sim.q.copy()
        sim.step(np.full((2, 3), np.nan), FORWARD)
        self.assertTrue(sim.diagnostic)
        np.testing.assert_array_equal(sim.q, q)


if __name__ == "__main__":
    unittest.main()
