"""Portable RGB-D playback and explicitly synthetic 05 sample tests."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import replay as rp
from . import sensors as s
from .intent import reference
from .test_sensors import HAS_TAKE


class Portable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Ensure the public sample doesn't depend on the private take.
        with patch.object(s, "Recording", side_effect=AssertionError("private source")):
            cls.sample = rp.Replay(None)
        cls.addClassCleanup(cls.sample.close)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)/"clip"

    def test_synthetic_fusion_contract(self):
        rec = self.sample
        self.assertTrue(rec.example)
        packet = rec.read(0)
        m = packet["meta"]
        self.assertEqual(m["source"], "replay")
        self.assertTrue(m["example"])
        self.assertFalse(m["tcpVerified"])
        self.assertEqual(m["force"], [None, None])
        self.assertTrue(all(packet["images"]))
        rp._pictures(packet["images"])
        self.assertGreater(len(packet["cloud"]), 0)
        self.assertFalse(rec.read(0, cloud=False)["cloud"])
        self.assertTrue(all(f > 0 for f in reference(m)["rawN"]))
        self.assertEqual(len(rec.read_depth(0)), 848*480*2)
        rays = np.frombuffer(rec.ray_bytes(), "<f4").reshape(480, 848, 2)
        np.testing.assert_allclose(rays[240, 424], [.5/m["K"][0][0], .5/m["K"][1][1]])
        m["q"][0][0] = 999
        self.assertNotEqual(rec.read(0)["meta"]["q"][0][0], 999)

    def test_subclip_roundtrip(self):
        src = self.sample
        rp.export(self.out, src, src, start=2, count=3)
        with self.assertRaises(FileExistsError):
            rp.export(self.out, src, src, count=1)
        with rp.Replay(self.out) as rec:
            self.assertEqual(rec.count, 3)
            self.assertEqual(rec.duration, src.times[5]-src.times[2])
            self.assertEqual(rec.index(-1.), 0)
            self.assertEqual(rec.index(rec.times[1]), 1)
            self.assertEqual(rec.index(rec.duration), 2)
            self.assertEqual(rec.ray_bytes(), src.ray_bytes())
            for i in range(3):
                a = rec.read(i)
                b = src.read(i+2)
                self.assertEqual(a["meta"], b["meta"])
                self.assertEqual(a["images"], b["images"])
                self.assertEqual(a["cloud"], b["cloud"])
                self.assertEqual(rec.read_depth(i), src.read_depth(i+2))
            for bad in (True, 1.75, -1, 3, "../"):
                with self.assertRaises(IndexError):
                    rec.read(bad)
        for method, args in ((rec.read, [1]), (rec.ray_bytes, []), (rec.read_depth, [1])):
            with self.assertRaises(ValueError):
                method(*args)

    def test_invalid_frame_and_index(self):
        rp.export(self.out, self.sample, self.sample, count=2)
        idx = self.out/"index.bin"
        info = json.loads(idx.read_bytes())
        for bad in (dict(times=[0, 0]), dict(times=[0, float("nan")]), dict(times=[]),
                    dict(example=False), dict(duration=0), dict(K=np.zeros((3, 3)).tolist())):
            idx.write_text(json.dumps({**info, **bad}), encoding="utf8")
            with self.assertRaises(ValueError):
                rp.Replay(self.out)
        idx.write_bytes(rp._dump(info))
        path = self.out/"000000.bin"
        buf = path.read_bytes()
        for bad in (buf[:-2], buf+b"x", buf[:3], rp.HEADER.pack(2**31, 0, 0, 0)+buf[16:],
                    (self.out/"000001.bin").read_bytes(), b"\x80\x04bad"):
            path.write_bytes(bad)
            with self.assertRaises(ValueError):
                rp.Replay(self.out)

    def test_untrusted_metadata_and_missing_wrist(self):
        src = self.sample
        packet = src.read(0, cloud=False)
        packet["images"][1] = None
        packet["meta"]["cameraDtMs"][2] = 26
        packet["meta"].update(tcpVerified=True, registered=True, force=[[1, 2, 3]]*2,
                              calibratedForce=[True]*2, site="unrelated-private-field")
        packet["meta"]["wrench"][1] = None
        with patch.object(src, "read", return_value=packet):
            rp.export(self.out, src, src, count=1)
        with rp.Replay(self.out) as rec:
            row = rec.read(0)
            m = row["meta"]
            self.assertFalse(row["complete"])
            self.assertIsNone(row["images"][1])
            self.assertIsNone(row["images"][2])
            self.assertIsNone(m["depth"][1])
            self.assertFalse(m["tcpVerified"])
            self.assertFalse(m["registered"])
            self.assertNotIn("site", m)
            self.assertIsNone(reference(m)["rawN"][1])
            self.assertEqual(m["force"], [None]*2)

    def test_failed_write_has_no_index(self):
        src = self.sample
        with patch.object(src, "read_depth", return_value=b""):
            with self.assertRaises(ValueError):
                rp.export(self.out, src, src, count=1)
        self.assertFalse((self.out/"index.bin").exists())


@unittest.skipUnless(HAS_TAKE, "Optional recording absent")
class LocalRoundTrip(unittest.TestCase):
    def test_original_data_agree_without_reencoding(self):
        from .depth import Depth
        with s.Recording() as src, Depth(src) as z, tempfile.TemporaryDirectory() as tmp:
            path = rp.export(Path(tmp)/"excerpt", src, z, start=1, count=2)
            with rp.Replay(path) as copy:
                self.assertFalse(copy.example)
                self.assertEqual(copy.ray_bytes(), z.ray_bytes())
                for i in range(2):
                    self.assertEqual(copy.read_depth(i), z.read(i+1))
                    a, b = src.read(i+1, False), copy.read(i, False)
                    self.assertEqual(a["images"], b["images"])
                    self.assertEqual(reference(a["meta"]), reference(b["meta"]))
                    self.assertFalse(b["meta"]["tcpVerified"])


if __name__ == "__main__":
    unittest.main()
