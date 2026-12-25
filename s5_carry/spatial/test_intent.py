"""Recorded-frame preview and hand input. No device or network."""
from copy import deepcopy
import json
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from . import sensors
from .intent import Intent, reference
from .test_controls import sample
from .test_sensors import HAS_TAKE


def replay():
    bodies = np.tile(np.eye(4), (32, 1, 1))
    bodies[[6, 22], :3, :3] = Rotation.from_euler("x", [90, -90], degrees=True).as_matrix()
    bodies[[6, 22], :3, 3] = [[.55, .36, -.1], [.55, -.36, -.1]]
    channel = dict(q=dict(sample=8, dt_ms=-5.), ft=dict(sample=9, dt_ms=4.))
    return dict(source="replay", frame=sensors.FRAME, example=True,
                bodies=bodies.transpose(0, 2, 1).ravel().tolist(), bodyIds=sensors.VALID_BODIES,
                q=np.zeros((2, 6)).tolist(), channelMatch=[deepcopy(channel), deepcopy(channel)],
                wrench=[[3, 4, 0, 8, 9, 10], [0, -6, -8, 11, 12, 13]],
                tcp=[[99, 99, 99]]*2, force=[[1, 2, 3]]*2, gaps=[17, 18])


class IntentTests(unittest.TestCase):
    def setUp(self):
        self.intent = Intent()
        self.now, self.seq = 12., 0
        self.meta = replay()

    def send(self, *args, valid=True, **kwargs):
        self.now += .02
        self.seq += 1
        p = sample(self.seq, self.now, *args, **kwargs)
        p["valid"] = valid
        out = self.intent.step(p, self.now, self.meta)
        self.assertTrue(out["preview"])
        self.assertFalse(out["tcpVerified"])
        self.assertIsNone(out["bridge"])
        self.assertEqual(out["force"], [None, None])
        self.assertEqual(out["gaps"], [None, None])
        json.dumps(out, allow_nan=False)
        return out

    def disarmed(self, row):
        self.assertEqual(row["active"], [False, False])
        self.assertEqual(row["target"], row["actual"])
        self.assertEqual(row["wanted"], [None, None])

    def test_pose_from_column_major_flange_only(self):
        original = deepcopy(self.meta)
        ref = reference(self.meta)
        np.testing.assert_allclose(np.array(ref["flange"])[:, :3],
                                   [[.55, .36, -.1], [.55, -.36, -.1]])
        np.testing.assert_allclose(np.array(ref["actual"])[:, :3],
                                   [[.55, .2, -.1], [.55, -.2, -.1]])
        self.assertEqual(ref["toolOffsetMm"], 160.)
        self.assertEqual(ref["rawN"], [5., 10.])
        row = self.send(1, 1)
        self.disarmed(row)
        self.assertTrue(row["example"])
        self.assertIn("合成", row["status"])
        for key in ref:
            self.assertEqual(row[key], ref[key])
        row["actual"][0][0] = row["bodies"][0] = row["rawN"][0] = 777
        self.assertEqual(self.meta, original)
        self.assertEqual(self.intent.snapshot()["actual"], ref["actual"])
        self.assertEqual(self.intent.snapshot()["rawN"], ref["rawN"])

    def test_independent_preview_regrip_and_release(self):
        base = self.send()
        initial = self.send(1, 1, dx=.03, yaw=5.)
        self.assertEqual(initial["anchored"], [True, True])
        self.assertEqual(initial["wanted"], [None, None])
        out = self.send(1, 1, dx=.05, ry=-.04, yaw=18., trigger=.5, right_trigger=1.)
        self.assertEqual(out["lag"], [20., 40.])
        self.assertEqual(out["twist"], [13., 0.])
        self.assertEqual(out["wanted"], [40., 0.])
        np.testing.assert_allclose(np.array(out["target"])[:, :3],
                                   [[.57, .2, -.1], [.55, -.24, -.1]])
        for k in ("actual", "flange", "rawN", "q", "bodies"):
            self.assertEqual(out[k], base[k])
        left = self.send(1, dx=.09, yaw=-3.)
        self.assertEqual(left["active"], [True, False])
        self.assertEqual(left["wanted"], [80., None])
        self.assertEqual(left["lag"], [60., 0.])
        again = self.send(1, dx=.2, yaw=14., regrip=True)
        self.assertEqual(again["lag"], [0., 0.])
        self.assertEqual(again["twist"], [0., 0.])
        self.assertEqual(again["anchored"], [True, False])
        self.disarmed(self.send())

    def test_reference_follows_new_recorded_frame_while_target_stays_anchored(self):
        self.send()
        old = self.send(1)
        self.meta["bodies"][16 * 6 + 12] += .036
        self.meta["wrench"][0][:3] = [0., 0., -8.]
        moved = self.send(1)
        self.assertEqual(moved["target"], old["target"])
        self.assertEqual(moved["rawN"], [8., 10.])
        self.assertEqual(moved["lag"], [36., 0.])
        self.disarmed(self.send())
        self.assertEqual(self.send(1)["lag"], [0., 0.])

    def test_missing_force_is_not_zero_and_does_not_drop_other_channels(self):
        self.meta["wrench"][0] = None
        self.assertEqual(self.send()["rawN"], [None, 10.])
        self.meta["wrench"][0] = [0.]*6
        self.meta["channelMatch"][1]["ft"]["dt_ms"] = 25.1
        self.assertEqual(self.send(1)["rawN"], [0., None])
        self.meta["wrench"][0][0] = float("nan")
        out = self.send(1, dx=.02)
        self.assertEqual(out["rawN"], [None, None])
        self.assertEqual(out["active"], [True, False])
        self.meta.pop("wrench")
        self.assertEqual(reference(self.meta)["rawN"], [None, None])

    def test_feedback_rejection_and_source_change(self):
        for bad in [dict(source="field"), dict(source="sim"), dict(example=None),
                    dict(bodyIds=[50]), dict(frame="cabinet"), dict(q=None),
                    dict(bodies=[0.]*512), dict(channelMatch=[])]:
            self.send()
            self.send(1)
            self.meta.update(bad)
            with self.assertRaises(ValueError):
                reference(self.meta)
            out = self.send(1)
            self.disarmed(out)
            self.assertIsNone(out["actual"])
            self.meta = replay()
            self.disarmed(self.send(1))
        self.send()
        self.send(1)
        self.meta["example"] = False
        out = self.send(1)
        self.disarmed(out)
        self.assertTrue(out["waitRelease"])
        self.meta["channelMatch"][0]["q"]["dt_ms"] = -26.
        self.assertIsNone(self.send()["actual"])

    def test_input_failure_suppresses_goal_and_requires_new_anchor(self):
        self.send()
        self.send(1)
        moved = self.send(1, dx=.05)
        self.assertEqual(moved["lag"], [50., 0.])
        lost = self.send(1, dx=.1, valid=False)
        self.disarmed(lost)
        self.assertEqual(lost["actual"], moved["actual"])
        self.disarmed(self.send(1))
        self.send()
        self.assertEqual(self.send(1, dx=.2)["lag"], [0., 0.])
        self.now += .26
        self.disarmed(self.intent.tick(self.now))
        self.disarmed(self.send(1))
        self.send()
        self.send(1)
        duplicate = sample(self.seq, self.now, 1, dx=.3)
        self.disarmed(self.intent.step(duplicate, self.now+.001, self.meta))
        self.disarmed(self.intent.stop())

    @unittest.skipUnless(HAS_TAKE, "no local take")
    def test_local_recording_uses_nominal_fk_not_cabinet_coordinates(self):
        with sensors.Recording() as take:
            self.meta = take.read(take.count // 2)["meta"]
        self.assertFalse(self.meta["tcpVerified"])
        out = self.send()
        self.assertFalse(out["example"])
        model = np.asarray(self.meta["bodies"]).reshape(32, 4, 4).transpose(0, 2, 1)
        np.testing.assert_allclose(np.array(out["actual"])[:, :3], model[[15, 31], :3, 3],
                                   atol=1e-6)
        np.testing.assert_allclose(out["rawN"], np.linalg.norm(np.asarray(self.meta["wrench"])[:, :3], axis=1))
        self.meta.pop("tcp")
        self.meta.pop("rot")
        self.assertEqual(self.send(1)["actual"], out["actual"])
        self.assertEqual(self.send(1, dx=.015)["lag"], [15., 0.])


if __name__ == "__main__":
    unittest.main()
