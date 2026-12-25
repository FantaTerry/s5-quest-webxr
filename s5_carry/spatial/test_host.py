"""Local Station integration tests. No HTTP server, filesystem writes or XR device."""
from contextlib import ExitStack
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

from . import host, sensors
from .test_controls import sample


class Clocks:
    """Selectable coarse monotonic ticks and an independent high resolution clock."""
    def __init__(self):
        self.ns = 100_000_000_000
        self.quantum = 1

    def advance(self, dt):
        self.ns += round(dt*1e9)

    def monotonic_ns(self):
        return self.ns//self.quantum*self.quantum

    def monotonic(self):
        return self.monotonic_ns()*1e-9

    def perf_counter(self):
        return self.ns*1e-9


class MemoryCapture:
    """Exercise the real Field read, decode and stale checks without a data file."""
    def __init__(self, clock):
        self.clock = clock
        self.seq = 0
        self.data = b""

    def publish(self, age=0., **changes):
        self.seq += 1
        packet = sensors.example_snapshot(self.seq, self.clock.monotonic_ns()-round(age*1e9))
        packet.update(changes)
        self.data = json.dumps(packet, allow_nan=False).encode()

    def open(self, mode):
        assert mode == "rb"
        stream = BytesIO(self.data)
        stream.fileno = lambda: 0
        return stream

    def fstat(self, fd):
        return SimpleNamespace(st_size=len(self.data))


class Camera:
    """Clocked frames only. Rendering is covered separately in test_sim_camera."""
    def __init__(self):
        self.frame = None
        self.submissions = []
        self.error = ""

    def get(self):
        return self.frame

    def submit(self, pose):
        self.submissions.append(pose["seq"])
        return True

    def reset(self):
        self.frame = None

    def close(self):
        self.reset()


class HostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.clock = Clocks()
        cls.source = MemoryCapture(cls.clock)
        stack.enter_context(patch.object(host, "time", cls.clock))
        stack.enter_context(patch.object(host, "OFFSET", 0.))
        stack.enter_context(patch.object(sensors, "time", cls.clock))
        stack.enter_context(patch.object(sensors, "os", cls.source))
        stack.enter_context(patch.object(sensors, "TAKE", Path("no-USB-take-for-this-test")))
        with patch.object(host, "marks", return_value=dict(host.DEMO, calibrationId="example-only")):
            cls.st = host.Station(source="in-memory", stations="in-memory")
        stack.callback(cls.st.close)
        cls.st.field.path = cls.source
        cls.st.camera = Camera()

    def setUp(self):
        self.clock.quantum = 1
        self.clock.advance(1.)
        self.st.sim.reset()
        self.st.camera.reset()
        self.st.camera.submissions.clear()
        self.assertFalse(self.st.info()["hardwareOutput"])

    def tearDown(self):
        self.st.release(self.st.sid)

    def start(self, mode="ar"):
        self.session = self.st.start(mode)
        self.seq = 0
        self.assertTrue(self.session["pose"]["waitRelease"])
        return self.session

    def packet(self, *grips, dt=.02, **axes):
        self.clock.advance(dt)
        self.seq += 1
        # Deliberately useless client clock. Admission is based on server tickets.
        return dict(sample(self.seq, -1e3, *grips, **axes), registered=True, cameraFresh=True,
                    sid=self.session["sid"], ticket=self.session["ticket"])

    def submit(self, payload):
        previous = self.session
        self.session = self.st.step(payload)
        self.assertEqual(self.session["sid"], previous["sid"])
        self.assertNotEqual(self.session["ticket"], previous["ticket"])
        self.assertEqual(json.loads(host.dump(self.session)), self.session)
        return self.session["pose"]

    def send(self, *grips, **axes):
        return self.submit(self.packet(*grips, **axes))

    def check_wait(self, p):
        self.assertTrue(p["waitRelease"])
        self.assertEqual(p["active"], [False, False])
        self.assertEqual(p["target"], p["actual"])
        self.assertIsNone(p.get("bridge"))

    def test_one_hand_registration_loss_and_tracking_recovery(self):
        self.start()
        self.check_wait(self.send(1))
        home = self.send()
        self.assertEqual(self.send(1)["anchored"], [True, False])
        moved = self.send(1, dx=.003, trigger=.6, ry=.05, right_trigger=1.)
        self.assertAlmostEqual(moved["actual"][0][0] - home["actual"][0][0], .003, places=6)
        self.assertLess(moved["gaps"][0], 80.)
        self.assertEqual(moved["q"][1], home["q"][1])
        self.assertEqual(moved["gaps"][1], 80.)
        self.check_wait(self.submit(dict(self.packet(1, dx=.07), registered=False)))
        self.check_wait(self.send(1))
        self.send()
        anchored = self.send(0, 1, ry=-.1)
        self.assertEqual(anchored["q"], moved["q"])
        self.assertEqual(anchored["active"], [False, True])
        bad = self.packet(0, 1, ry=-.2)
        bad.pop("left")
        self.check_wait(self.submit(bad))
        self.assertEqual(self.st.last["q"], moved["q"])

    def test_coarse_host_tick_is_not_a_duplicate_controller_sample(self):
        self.clock.quantum = 15_625_000
        self.clock.ns = (self.clock.ns//self.clock.quantum+1)*self.clock.quantum
        self.start()
        self.send(dt=.008)
        self.assertEqual(self.send(1, dt=.008)["active"], [True, False])
        self.assertAlmostEqual(self.send(1, dt=.008, dx=.002)["lag"][0], 0.)

    def test_one_use_ticket_sequence_and_session_changes(self):
        self.start()
        raw = self.packet()
        self.submit(raw)
        before = self.send(1)
        old = self.packet(1, dx=.2)
        with self.assertRaises(ValueError):
            self.st.step(dict(old, ticket=raw["ticket"]))
        self.assertIsNone(self.st.sid)
        self.check_wait(self.st.last)
        self.assertEqual(self.st.last["q"], before["q"])
        self.start("field")
        sid = self.st.sid
        with self.assertRaises(ValueError):
            self.st.start("ar")
        with self.assertRaises(ValueError):
            self.st.step(old)
        self.st.release(old["sid"])
        self.assertEqual(self.st.sid, sid)
        self.source.publish()
        self.send()
        with self.assertRaises(ValueError):
            self.st.step(dict(self.packet(1), seq=1))
        self.check_wait(self.st.last)
        self.assertIsNone(self.st.sid)

    def test_interrupted_delivery_and_watchdog(self):
        self.start()
        self.send()
        self.send(1)
        moved = self.send(1, dx=.10, trigger=.7)
        with self.assertRaises(ValueError):
            self.st.step(self.packet(1, dx=.11, dt=.260))
        self.assertIsNone(self.st.sid)
        self.check_wait(self.st.last)
        self.assertEqual(self.st.last["q"], moved["q"])
        recovered = self.start()["pose"]
        for key in ("q", "gaps", "actual"):
            self.assertEqual(recovered[key], moved[key])
        self.check_wait(self.send(1))
        self.send()
        self.send(1)
        # No packet at all. Allow the station's independent 25 ms watcher to run.
        self.clock.advance(.26)
        deadline = time.perf_counter()+1.
        while self.st.sid and time.perf_counter() < deadline:
            time.sleep(.005)
        self.assertIsNone(self.st.sid)
        self.check_wait(self.st.last)

    def test_watchdog_discards_expired_field_before_input_timeout(self):
        self.start("field")
        self.source.publish(age=.15)
        self.send()
        row = self.send(1)
        self.assertTrue(row["bridge"]["preview"])
        self.clock.advance(.10)
        self.assertLess(self.clock.perf_counter()-self.st.fence, .25)
        self.assertGreater(self.clock.perf_counter(), row["bridge"]["expires"])
        deadline = time.perf_counter()+.5
        while self.st.last["bridge"] is not None and time.perf_counter()<deadline:
            time.sleep(.005)
        self.check_wait(self.st.last)
        self.assertEqual(self.st.last["force"], [None, None])
        self.assertFalse(self.st.last["tcpVerified"])

    def test_field_uses_real_parser_and_expires_without_replaying(self):
        self.start("field")
        self.source.publish()
        self.send()
        self.send(1)
        row = self.send(1, dx=.01, trigger=.5)
        self.assertTrue(row["example"])
        self.assertTrue(row["bridge"]["preview"])
        self.assertEqual(row["lag"], [10., 0.])
        self.assertEqual(row["gaps"], [None, None])
        self.assertEqual(row["force"][0][1], 6.)
        stale = self.send(1, dx=.05, dt=.20)
        self.check_wait(stale)
        self.assertFalse(stale["tcpVerified"])
        self.assertIsNone(stale["actual"])
        self.assertEqual(stale["force"], [None, None])
        with self.assertRaises(ValueError):
            self.st.read("field", 0)
        self.source.publish()
        self.check_wait(self.send(1, dx=.08))
        self.send()
        row = self.send(1, dx=.10)
        self.assertEqual(row["lag"], [0., 0.])
        self.assertTrue(row["bridge"]["left"]["anchored"])
        self.assertIsNone(self.send()["bridge"])
        self.source.publish(calibrationId="other-station")
        self.check_wait(self.send(1))

    def test_camera_must_be_from_current_session_and_fresh_on_both_ends(self):
        self.start("sim")
        self.check_wait(self.send())
        self.st.camera.frame = dict(t=self.st.first-.01)
        self.check_wait(self.send())
        self.st.camera.frame = dict(t=self.clock.monotonic())
        self.check_wait(self.submit(dict(self.packet(), cameraFresh=False)))
        home = self.send()
        self.assertEqual(self.send(1)["active"], [True, False])
        self.assertNotEqual(self.send(1, dx=.003)["q"], home["q"])
        self.st.camera.frame = dict(t=self.clock.monotonic()-.46)
        self.check_wait(self.send(1, dx=.1))
        self.assertTrue(self.st.camera.submissions)

    def test_browser_deadline_respects_ticket_and_oldest_wrist(self):
        self.start("field")
        self.source.publish()
        self.send(dt=.08)
        older = sensors.example_snapshot(0,self.clock.monotonic_ns()-20_000_000)
        self.source.publish(wrist=older['wrist'])
        row = self.send(1,dt=.04)
        self.assertAlmostEqual(self.session["remainingMs"],190.)
        self.assertAlmostEqual(row["bridge"]["expires"]-self.clock.perf_counter(),.19)
        self.clock.advance(.02)
        self.assertAlmostEqual(self.st.read("field",0)["meta"]["remainingMs"],170.)
        self.source.publish()
        self.send(1,dt=.06)
        self.assertAlmostEqual(self.session["remainingMs"],170.)

    def test_mislabeled_example_is_never_presented_as_a_measurement(self):
        self.start("field")
        self.source.publish(example=False)
        self.check_wait(self.send())
        with self.assertRaises(ValueError):
            self.st.read("field",0)


if __name__ == "__main__":
    unittest.main()
