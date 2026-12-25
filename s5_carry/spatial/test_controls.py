"""Offline XR samples through the actual 05 IK. No HMD or device access."""
import json
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .controls import Controller


def sample(seq, t, left=0., right=0., *, dx=0., ry=0., yaw=0.,
           trigger=0., right_trigger=0., regrip=False):
    orientation = Rotation.from_euler("z", yaw, degrees=True).as_quat().tolist()
    return dict(seq=seq, t=t, valid=True,
                left=dict(pose=[.4+dx, .2, 0., *orientation],
                          grip=left, trigger=trigger, regrip=regrip),
                right=dict(pose=[.4, -.2+ry, 0., 0., 0., 0., 1.],
                           grip=right, trigger=right_trigger))


class SpatialControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = Controller()

    def setUp(self):
        self.home = self.c.reset()
        self.i = 0
        self.now = 100.

    def packet(self, *args, **kwargs):
        self.i += 1
        self.now += 1/60
        return sample(self.i, self.now, *args, **kwargs)

    def send(self, *args, **kwargs):
        row = self.c.step(self.packet(*args, **kwargs), self.now)
        json.dumps(row, allow_nan=False)
        return row

    def check_hold(self, row, frozen):
        self.assertEqual(row["active"], [False, False])
        self.assertEqual(row["anchored"], [False, False])
        self.assertEqual(row["target"], row["actual"])
        self.assertEqual(row["wanted"], row["gaps"])
        self.assertEqual(row["lag"], [0., 0.])
        self.assertEqual(row["twist"], [0., 0.])
        for field in ("q", "gaps", "actual", "bodies"):
            self.assertEqual(row[field], frozen[field])

    def test_registration_and_handclutch(self):
        h = self.home
        self.assertEqual(h["source"], "sim")
        self.assertEqual(h["force"], [None, None])
        self.assertTrue(h["waitRelease"])
        self.check_hold(self.send(1, 1), h)
        self.check_hold(self.send(), h)
        row = self.send(1, 1, trigger=.5, right_trigger=1.)
        self.assertEqual(row["anchored"], [True, True])
        self.assertEqual(row["gaps"], h["gaps"])
        np.testing.assert_allclose(np.asarray(row["actual"])[:, :3],
                                   [[.4902, .25, -.264], [.4902, -.25, -.264]], atol=1e-7)
        for _ in range(30):
            row = self.send(1, 1, dx=.014, ry=-.021, yaw=6, trigger=.5, right_trigger=1.)
        self.assertEqual(row["active"], [True, True])
        self.assertEqual(row["state"], "following")
        np.testing.assert_allclose(row["gaps"], [40., 0.])
        actual = np.array(row["actual"])
        np.testing.assert_allclose(actual[:, :3] - np.array(h["actual"])[:, :3],
                                   [[.014, 0., 0.], [0., -.021, 0.]], atol=1e-7)
        tcp = np.array(row["bodies"]).reshape(32, 4, 4).transpose(0, 2, 1)[[15, 31]]
        np.testing.assert_allclose(tcp[:, :3, 3], actual[:, :3], atol=1e-7)
        rotation = Rotation.from_quat(actual[:, 3:])
        np.testing.assert_allclose(tcp[:, :3, :3], rotation.as_matrix(), atol=1e-7)
        initial = Rotation.from_quat(np.asarray(h["actual"])[:, 3:])
        delta = rotation * initial.inv()
        np.testing.assert_allclose(delta.as_rotvec(degrees=True), [[0., 0., 6.], [0., 0., 0.]], atol=1e-5)

    def test_rate_capture_release_and_reanchor(self):
        self.send()
        self.send(1, 1)
        first = self.send(1, 1, dx=.030, yaw=8, trigger=1.)
        self.assertEqual(first["state"], "limited")
        self.assertAlmostEqual(first["lag"][0], 25., delta=.001)
        self.assertGreater(first["twist"][0], 5.)
        self.assertAlmostEqual(first["gaps"][0], 77.)
        self.assertEqual(self.c.tick(self.now+.005)["q"], first["q"])
        second = self.send(1, 1, dx=.030, yaw=8, trigger=1.)
        self.assertAlmostEqual(second["lag"][0], 20., delta=.001)
        self.assertLess(second["twist"][0], first["twist"][0])
        reverse = self.send(1, 1, dx=-.005, trigger=.6)
        self.assertLess(reverse["actual"][0][0], second["actual"][0][0])
        held = self.send(0, 1, dx=.2, ry=-.003, trigger=.7)
        new = self.send(1, 1, dx=.24, ry=-.006, trigger=1.)
        self.assertEqual(new["anchored"], [True, False])
        for row in (held, new):
            self.assertEqual(row["q"][0], reverse["q"][0])
            self.assertEqual(row["gaps"][0], reverse["gaps"][0])
            self.assertEqual(row["wanted"][0], reverse["gaps"][0])
            self.assertEqual(row["lag"][0], 0.)
            self.assertNotEqual(row["q"][1], reverse["q"][1])
        row = self.send(1, 1, dx=.242, ry=-.006)
        self.assertAlmostEqual(row["actual"][0][0]-new["actual"][0][0], .002, places=6)
        skipped = self.send(1, 1, dx=-.2, ry=-.008, trigger=1., regrip=True)
        self.assertEqual(row["q"][0], skipped["q"][0])
        self.assertEqual(row["gaps"][0], skipped["gaps"][0])
        self.assertEqual(skipped["anchored"], [True, False])
        self.check_hold(self.send(), skipped)

    def test_actual_geometry_rejection_reverse_and_clear(self):
        self.send()
        self.send(1)
        for _ in range(60):
            row = self.send(1, dx=-.4, ry=.18, right_trigger=1.)
            if row["state"] == "blocked":
                break
        self.assertEqual(row["state"], "blocked")
        self.assertIn("间隙不足", row["diagnostic"]["cause"])
        self.assertIn("回", row["hint"])
        self.assertGreater(row["lag"][0], 300.)
        self.assertEqual(row["q"][1], self.home["q"][1])
        self.assertEqual(row["gaps"][1], 80.)
        self.assertFalse(self.c.sim._check(self.c.sim.q))
        # The 05 mapping is anchored to the hand. Reversing 10 mm reduces the
        # outstanding request, but has not brought it back past the guard.
        partial = self.send(1, dx=-.390)
        self.assertEqual(partial["state"], "blocked")
        self.assertEqual(partial["q"], row["q"])
        self.assertAlmostEqual(row["lag"][0] - partial["lag"][0], 10.)
        retreat = self.send(1, dx=-.085)
        self.assertGreater(retreat["actual"][0][0], row["actual"][0][0])
        self.assertEqual(retreat["diagnostic"], {})
        self.assertEqual(retreat["q"][1], self.home["q"][1])
        self.assertEqual(retreat["force"], [None, None])

    def test_reconnect_discards_old_targets_but_keeps_joints_and_jaws(self):
        self.send()
        self.send(1, 1)
        moving = self.send(1, 1, dx=.09, ry=-.07, yaw=15., trigger=.5, right_trigger=.7)
        self.assertTrue(all(x > 0. for x in moving["lag"]))
        self.assertTrue(all(g < 80. for g in moving["gaps"]))
        new = self.c.reconnect()
        self.assertEqual(new["seq"], -1)
        self.assertTrue(new["waitRelease"])
        self.check_hold(new, moving)
        self.now, self.i = 10., -1
        self.check_hold(self.send(1, 1, dx=.12, trigger=1.), moving)
        self.check_hold(self.send(0, 1, dx=.15), moving)
        self.check_hold(self.send(), moving)
        first = self.send(1, 0, dx=.18, trigger=1.)
        self.assertEqual(first["anchored"], [True, False])
        self.assertEqual(first["q"], moving["q"])
        self.assertEqual(first["gaps"], moving["gaps"])
        resumed = self.send(1, 0, dx=.181, trigger=1.)
        self.assertAlmostEqual(resumed["actual"][0][0]-first["actual"][0][0], .001, places=6)
        self.assertEqual(resumed["q"][1], first["q"][1])
        self.assertLess(resumed["gaps"][0], first["gaps"][0])

    def test_timeout_no_tick_and_external_stop(self):
        for event in ("watchdog", "next packet", "external"):
            with self.subTest(event=event):
                self.send()
                self.send(1)
                row = self.send(1, dx=.08, trigger=.9)
                if event == "watchdog":
                    self.now += .25
                    paused = self.c.tick(self.now)
                elif event == "next packet":
                    self.now += .32
                    paused = self.send(1, dx=.08)
                else:
                    paused = self.c.stop("配准失效")
                    self.assertEqual(paused["status"], "配准失效")
                self.check_hold(paused, row)
                self.assertTrue(paused["waitRelease"])
                self.check_hold(self.send(1, dx=-.08), row)
                self.check_hold(self.send(0, 1, ry=.15), row)
                self.check_hold(self.send(), row)
                resumed = self.send(1, dx=.32, trigger=.9)
                self.assertTrue(resumed["anchored"][0])
                self.assertEqual(resumed["q"], row["q"])
                self.assertEqual(resumed["gaps"], row["gaps"])

    def test_corrupt_stale_missing_and_button_packets(self):
        for change in (lambda p: p.update(valid=False), lambda p: p.pop("right"),
                       lambda p: p.update(t=p["t"]-.31),
                       lambda p: p.update(t=p["t"]+.01),
                       lambda p: p.update(seq=p["seq"]-1),
                       lambda p: p["left"].update(grip=1.2),
                       lambda p: p["left"].update(pose=[0]*7),
                       lambda p: p["right"].update(tracked=False),
                       lambda p: p["right"].update(trigger=float("nan")),
                       lambda p: p["left"].update(regrip="regrip"),
                       lambda p: p["left"].update(pose=[float("inf")]*7)):
            self.send()
            row = self.send(1)
            p = self.packet(1, 1, dx=.02, ry=.02, trigger=1.)
            p["right"].update(A=True, B=True)
            change(p)
            paused = self.c.step(p, self.now)
            self.assertTrue(paused["waitRelease"])
            self.check_hold(paused, row)
            self.check_hold(self.send(1, dx=.01), row)
            self.check_hold(self.send(), row)
            self.assertEqual(self.send(1)["q"], row["q"])
        bad = self.packet(1, dx=.1)
        bad["valid"] = False
        self.c.step(bad, self.now)
        bad.update(valid=True)
        self.assertEqual(self.c.step(bad, self.now)["state"], "waiting")
        self.check_hold(self.send(), row)
        self.assertEqual(self.send(0, 1)["active"], [False, True])


if __name__ == "__main__":
    unittest.main()
