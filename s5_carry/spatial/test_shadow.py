"""Synthetic packet tests only. Nothing is sent to a robot or network."""
from copy import deepcopy
import json
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .shadow import Shadow
from .sensors import FRAME
from .test_controls import sample


def measured(now, *, age=0., example=True, calibration="fixture"):
    r = Rotation.from_euler("x", [90, -90], degrees=True)
    return dict(source="field", frame=FRAME, example=example,
                registered=True, tcpVerified=True, calibrationId=calibration,
                capture_ns=round((now-age)*1.e9), ageMs=1000*age,
                tcp=[[.8, .21, -.20], [.8, -.21, -.20]], rot=r.as_matrix().tolist(),
                calibratedForce=[True, False], force=[[1., 2., 3.], [4., 5., 6.]])


class ShadowTests(unittest.TestCase):
    def setUp(self):
        self.shadow = Shadow()
        self.now = 100.
        self.seq = 0

    def send(self, *args, meta=None, **kwargs):
        self.now += .01
        self.seq += 1
        p = sample(self.seq, self.now, *args, **kwargs)
        if meta is None:
            meta = measured(self.now)
        state = self.shadow.step(p, self.now, meta)
        self.assertEqual(state["gaps"], [None, None])
        self.assertEqual(state["source"], "field")
        self.assertIn("仅预览", state["status"])
        json.dumps(state, allow_nan=False)
        return state

    def assert_disarmed(self, state):
        self.assertEqual(state["active"], [False, False])
        self.assertIsNone(state["bridge"])
        self.assertEqual(state["actual"], state["target"])
        self.assertEqual(state["wanted"], [None, None])

    def test_anchor_relative_pose_feedback_independent(self):
        self.assert_disarmed(self.send(1, 1))
        self.assert_disarmed(self.send())
        anchor = self.send(1, 1, dx=.05, yaw=7., trigger=.5)
        self.assertEqual(anchor["anchored"], [True, True])
        self.assertEqual(anchor["wanted"], [None, None])
        self.assertTrue(anchor["example"])
        self.assertTrue(anchor["bridge"]["preview"])
        self.assertTrue(anchor["bridge"]["example"])
        meta = measured(self.now+.01)
        meta["tcp"][0][0] += .002
        snapshot = deepcopy(meta)
        result = self.send(1, 1, dx=.075, ry=-.01, yaw=19., trigger=.5, right_trigger=1., meta=meta)
        self.assertEqual(meta, snapshot)
        self.assertEqual(result["state"], "preview")
        self.assertEqual(result["lag"], [23., 10.])
        self.assertEqual(result["twist"], [12., 0.])
        np.testing.assert_allclose(result["wanted"], [40., 0.])
        self.assertEqual(result["force"], [[1., 2., 3.], None])
        np.testing.assert_allclose(result["actual"][0][:3], meta["tcp"][0])
        np.testing.assert_allclose(result["target"][0][:3], [.825, .21, -.2])
        z = Rotation.from_euler("z", 12., degrees=True)
        expected = z * Rotation.from_euler("x", 90., degrees=True)
        actual = Rotation.from_quat(result["target"][0][3:])
        np.testing.assert_allclose(actual.as_matrix(), expected.as_matrix(), atol=1e-10)
        intent = result["bridge"]
        self.assertEqual(intent["seq"], self.seq)
        self.assertAlmostEqual(intent["expires"], self.now+.25)
        np.testing.assert_allclose(intent["left"]["delta"], [.025, 0., 0., *z.as_quat()], atol=1e-12)
        np.testing.assert_allclose(intent["right"]["delta"], [0., -.01, 0., 0., 0., 0., 1.])
        intent["left"]["delta"][0] = 999.
        self.assertAlmostEqual(self.shadow.snapshot()["bridge"]["left"]["delta"][0], .025)
        repeated = self.send(1, 1, dx=.075, ry=-.01, yaw=19., trigger=.5, right_trigger=1.)
        self.assertEqual(result["target"], repeated["target"])
        self.assertEqual(repeated["lag"], [25., 10.])
        left_only = self.send(1, 0, dx=.075, ry=.1, trigger=1., right_trigger=1.)
        self.assertIsNone(left_only["bridge"]["right"])
        self.assertEqual(left_only["wanted"], [0., None])
        self.assertEqual(left_only["lag"], [25., 0.])
        regrip = self.send(1, 0, dx=.4, regrip=True)
        self.assertEqual(regrip["lag"], [0., 0.])
        self.assertEqual(regrip["anchored"], [True, False])
        self.assert_disarmed(self.send())
        self.assert_disarmed(self.shadow.stop())

    def test_unverified_pose_and_recording_cannot_engage(self):
        for change in (dict(tcpVerified=False), dict(registered=False), dict(frame="other"),
                       dict(source="real-1225"), dict(ageMs=250.), dict(capture_ns=1),
                       dict(tcp=[[1, 2, 3]]), dict(rot=[[[-1., 0., 0.], [0., 1., 0.],
                                                        [0., 0., 1.]]]*2),
                       dict(tcp=[[float('nan'), 2., 3.]]*2)):
            self.send()
            self.assertIsNotNone(self.send(1, 1)["bridge"])
            meta = measured(self.now+.01)
            meta.update(change)
            held = self.send(1, 1, dx=.05, meta=meta)
            self.assert_disarmed(held)
            self.assertFalse(held["tcpVerified"])
            self.assertIsNone(held["actual"])
            self.assertEqual(held["force"], [None, None])
            self.assert_disarmed(self.send(1, 1))
            self.assert_disarmed(self.send(1, 0))
            self.assert_disarmed(self.send())

    def test_partial_metadata_does_not_count_as_evidence(self):
        for key in ("frame", "capture_ns", "registered", "source", "ageMs",
                    "calibrationId", "tcpVerified", "tcp", "rot"):
            meta = measured(self.now+.01)
            del meta[key]
            row = self.send(meta=meta)
            self.assert_disarmed(row)
            self.assertFalse(row["tcpVerified"])
            self.assertTrue(row["waitRelease"])

    def test_expiry_is_min_of_feedback_and_input(self):
        self.send()
        self.now += .20
        old = measured(self.now+.01, age=.19)
        report = self.send(1, 0, meta=old)
        expiry = self.now+.060
        self.assertAlmostEqual(report["bridge"]["expires"], expiry)
        for _ in range(4):
            report = self.send(1, 0, meta=old)
            self.assertAlmostEqual(report["bridge"]["expires"], expiry)
        self.now = expiry+.001
        stale = self.shadow.tick(self.now)
        self.assert_disarmed(stale)
        self.assertFalse(stale["tcpVerified"])
        self.assert_disarmed(self.send(1, meta=old))
        self.assert_disarmed(self.send(1))
        self.assert_disarmed(self.send())
        self.assertIsNotNone(self.send(1)["bridge"])
        self.now += .26
        self.assert_disarmed(self.shadow.tick(self.now))
        self.assert_disarmed(self.send(1))

    def test_rebind_and_late_input(self):
        self.send()
        self.send(1)
        stale = sample(self.seq+1, self.now-.03, 1, 1, trigger=1.)
        self.seq += 1
        self.assert_disarmed(self.shadow.step(stale, self.now, measured(self.now)))
        self.assert_disarmed(self.send(1, 1))
        self.send()
        self.assertIsNotNone(self.send(1, 1)["bridge"])
        rebound = self.send(1, 1, meta=measured(self.now+.01, calibration="fixture2"))
        self.assert_disarmed(rebound)
        self.assertTrue(rebound["waitRelease"])
        self.assert_disarmed(self.send(1, 1, meta=measured(self.now+.01, example=False)))


if __name__ == "__main__":
    unittest.main()
