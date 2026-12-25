"""Run python -B -m unittest s5_carry.spatial.test_sim_camera.

Offscreen MuJoCo only. Throughput here excludes network and headset work.
"""
import json
import threading
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from . import sim_camera as camera
from .controls import Controller
from .test_controls import sample


def wait_for(test):
    deadline = time.perf_counter()+10
    while not test():
        if time.perf_counter() > deadline:
            raise AssertionError("No completed simulation camera frame")
        time.sleep(.002)


def decode(row):
    return [cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
            for blob in row["images"]]


def difference(a, b):
    return [round(float(cv2.absdiff(x, y).mean()), 3) for x, y in zip(a, b)]


class SimulationCamera(unittest.TestCase):
    def test_offscreen_rgbd(self):
        control = Controller()
        cam = camera.SimCamera()
        self.addCleanup(cam.close)
        home = control.snapshot()
        self.assertIsNone(cam.get())

        def render(request):
            previous_error = cam.error
            start = time.monotonic()
            self.assertTrue(cam.submit(request))
            end = time.monotonic()
            wait_for(lambda: (cam.error and cam.error != previous_error) or
                     (cam.get() and cam.get()["i"] == request["seq"]))
            self.assertFalse(cam.error)
            frame = cam.get()
            self.assertTrue(frame["complete"])
            self.assertLessEqual(start, frame["t"])
            self.assertLessEqual(frame["t"], end)
            self.assertEqual(frame["meta"]["source"], "sim")
            for key in ("q", "actual", "gaps", "bodies"):
                self.assertEqual(frame["meta"][key], request[key])
            self.assertEqual(frame["meta"]["force"], [None, None])
            self.assertNotIn("target", frame["meta"])
            self.assertNotIn("task", frame["meta"])
            images = decode(frame)
            self.assertEqual(len(images), 3)
            for im in images:
                self.assertEqual(im.shape, (216, 384, 3))
                self.assertGreater(im.std(), 10.)
            points = np.frombuffer(frame["cloud"], "<f4").reshape(-1, 6)
            self.assertGreater(len(points), 500)
            self.assertTrue(np.isfinite(points).all())
            self.assertTrue(np.all((points[:, 3:] >= 0) & (points[:, 3:] <= 1)))
            # No arm, gripper, floor or blind surfaces should be in this
            # empty-table cloud. -0.464 m is the table in shoulder coordinates.
            np.testing.assert_allclose(points[:, 2], -.464, atol=.004)
            return images

        start = time.perf_counter()
        initial = render(home)
        warmup = time.perf_counter()-start
        for i in range(33):
            t = 10+i/60
            payload = (sample(i, t) if i == 0 else sample(i, t, 1) if i == 1
                       else sample(i, t, 1, dx=.060, yaw=6, trigger=.5))
            request = control.step(payload, t)
        left = render(request)
        a = difference(left, initial)
        self.assertTrue(a[0] > 1 and a[1] > 1 and a[2] < .1, a)
        for i in range(33, 65):
            t = 10+i/60
            payload = (sample(i, t, 0, 1) if i == 33
                       else sample(i, t, 0, 1, ry=-.04, right_trigger=.95))
            request = control.step(payload, t)
        right = render(request)
        b = difference(right, left)
        self.assertTrue(b[0] > 1 and b[1] < .1 and b[2] > 1, b)
        # Re-reading an old frame must not reset its clock. A resubmitted
        # stationary pose must still generate a fresh synchronized trio.
        before = cam.get()
        time.sleep(.050)
        self.assertEqual(cam.get()["t"], before["t"])
        cam.submit(request)
        wait_for(lambda: cam.get()["t"] > before["t"])
        frame = cam.get()
        self.assertEqual(frame["i"], before["i"])
        self.assertEqual(frame["images"], before["images"])
        self.assertEqual(frame["cloud"], before["cloud"])
        start = time.perf_counter()
        submit_ms = []
        for i in range(30):
            active = time.perf_counter()
            cam.submit({**request, "seq": 100+i})
            submit_ms.append(1000*(time.perf_counter()-active))
            wait_for(lambda: cam.error or cam.get()["i"]==100+i)
            self.assertFalse(cam.error)
        fps = 30/(time.perf_counter()-start)
        print(json.dumps(dict(scope="05 simulated RGB-D only", fps=round(fps, 1),
                              startup_s=round(warmup, 3), points=len(frame["cloud"])//24,
                              submit_p95_ms=round(float(np.percentile(submit_ms, 95)), 3),
                              mean_rgb_difference_left=a, mean_rgb_difference_right=b)))
        self.assertFalse(cam.submit({**request, "source": "real-1225"}))
        self.assertTrue(cam.error)
        self.assertIsNone(cam.get())
        invalid = {**request, "q": [[np.nan]*6]*2}
        self.assertFalse(cam.submit(invalid))
        self.assertIsNone(cam.get())
        render(home)
        cam.close()
        self.assertIsNone(cam.get())
        self.assertFalse(cam.submit(request))

    def test_drop_and_reset(self):
        snapshot = Controller().snapshot()
        started, release = threading.Event(), threading.Event()
        calls, threads = [], []

        class Renderer:
            def __init__(self):
                threads.append(threading.get_ident())

            def close(self):
                threads.append(threading.get_ident())

        def delayed(renderer, snap, meta):
            calls.append(snap.seq)
            threads.append(threading.get_ident())
            if snap.seq in (1, 5):
                started.set()
                if not release.wait(3):
                    raise RuntimeError("test barrier timeout")
            if snap.seq == 8:
                raise RuntimeError("render failure")
            return dict(i=snap.seq, t=snap.sampled, meta=meta)

        with patch.object(camera, "_Sensors", Renderer), patch.object(camera, "_render", delayed):
            cam = camera.SimCamera()
            try:
                submit = lambda seq: cam.submit({**snapshot, "seq": seq})
                submit(1)
                self.assertTrue(started.wait(3))
                for seq in [2, 3, 4]:
                    submit(seq)
                release.set()
                wait_for(lambda: cam.get() and cam.get()["i"] == 4)
                self.assertEqual(calls, [1, 4])
                started.clear()
                release.clear()
                submit(5)
                self.assertTrue(started.wait(3))
                submit(6)
                cam.reset()
                release.set()
                time.sleep(.1)
                self.assertIsNone(cam.get())
                self.assertEqual(calls, [1, 4, 5])
                submit(7)
                wait_for(lambda: cam.get() and cam.get()["i"] == 7)
                submit(8)
                wait_for(lambda: cam.error)
                self.assertIn("render failure", cam.error)
                self.assertIsNone(cam.get())
                submit(9)
                wait_for(lambda: cam.get() and cam.get()["i"] == 9)
                self.assertFalse(cam.error)
            finally:
                release.set()
                cam.close()
        self.assertNotIn(threading.get_ident(), threads)
        self.assertEqual(len(set(threads)), 1)


if __name__ == "__main__":
    unittest.main()
