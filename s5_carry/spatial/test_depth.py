"""Synthetic texture contract tests, plus optional private recording checks."""
import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from . import depth
from .test_sensors import HAS_TAKE, _complete_row


def _sample():
    camera = dict(color=dict(K=[[400, 0, 424], [0, 400, 240], [0, 0, 1]], D=[0]*8),
                  T_color_from_depth=np.eye(4))
    rows = [dict(top_frame=0, top_cloud="key"), dict(top_frame=1, top_cloud="")]
    return SimpleNamespace(src=SimpleNamespace(CAMS={"top": camera}, SYNC=rows,
                                               SOURCE=Path("unused")))


class TextureContract(unittest.TestCase):
    def test_no_private_import_required(self):
        spec = importlib.util.spec_from_file_location("standalone_depth", depth.__file__)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with mod.Depth(_sample(), use_cache=False) as reader:
            data = reader.ray_bytes()
            self.assertIs(data, reader.ray_bytes())
            rays = np.frombuffer(data, "<f4").reshape(480, 848, 2)
            np.testing.assert_allclose(rays[240, 424], [0, 0])
            np.testing.assert_allclose(rays[40, 524], [.25, -.50])
            np.testing.assert_allclose(rays[479, 0], [-424/400, 239/400])

    def test_nearest_only_no_fill_and_missing_frame(self):
        # Background and foreground samples share one RGB pixel. One point
        # is shifted to another pixel. Behind-camera returns are discarded.
        xyz = np.array([[[0, 0, 2], [0, 0, .75], [.25, -.5, 1], [.1, .2, -2]]],
                       dtype=np.float32)
        blob = io.BytesIO()
        np.savez(blob, key=xyz)
        blob.seek(0)
        source = np.load(blob, allow_pickle=False)
        with patch.object(depth.np, "load", return_value=source) as load:
            with depth.Depth(_sample(), use_cache=False) as reader:
                data = reader.read(0)
                load.assert_called_once_with(Path("unused/top_xyz_m.npz"), allow_pickle=False)
                z = np.frombuffer(data, "<u2").reshape(480, 848)
                self.assertEqual(z[240, 424], 750)
                self.assertEqual(z[40, 524], 1000)
                self.assertEqual(np.count_nonzero(z), 2)
                self.assertIs(data, reader.read(np.int64(0)))
                self.assertEqual(reader.read(1), bytes(480*848*2))
                self.assertEqual(reader.read(0), data)
                for invalid in (False, -1, 2, .0):
                    with self.assertRaises(IndexError):
                        reader.read(invalid)
        with self.assertRaises(ValueError):
            reader.read(0)
        with self.assertRaises(ValueError):
            reader.ray_bytes()

    def test_wrong_sync_row(self):
        rec = _sample()
        rec.src.SYNC[0]["top_frame"] = "1"
        with depth.Depth(rec, use_cache=False) as reader:
            with self.assertRaises(ValueError):
                reader.read(0)


@unittest.skipUnless(HAS_TAKE, "Private take not installed")
class RecordedTextures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from .sensors import Recording
        cls.rec = Recording()
        cls.addClassCleanup(cls.rec.close)
        cls.mid = _complete_row(cls.rec)
        cls.reader = depth.Depth(cls.rec)
        cls.addClassCleanup(cls.reader.close)

    def test_full_resolution_matches_source_xyz(self):
        from ..real_1225 import depth_video
        with depth.Depth(self.rec, use_cache=False) as raw, np.load(
                self.rec.src.SOURCE / "top_xyz_m.npz", allow_pickle=False) as npz:
            indices = {0, self.mid, self.rec.count-1}
            indices.update(i for i, r in enumerate(self.rec.src.SYNC) if r["complete"] != "1")
            for i in sorted(indices):
                # Missing wrist data does not affect top camera samples.
                key = self.rec.src.SYNC[i]["top_cloud"]
                reference = depth_video.project(npz[key], "top")
                data = self.reader.read(i)
                self.assertEqual(raw.read(i), data)
                z = np.frombuffer(data, "<u2").reshape(480, 848)
                np.testing.assert_array_equal(z, np.rint(1000*reference))
                self.assertGreater(np.count_nonzero(z), z.size/2)
                self.assertGreater(np.count_nonzero(z == 0), 0)

    def test_optical_reprojection_and_cloud_agreement(self):
        record = self.rec.read(self.mid)
        meta = record["meta"]
        rays = np.frombuffer(self.reader.ray_bytes(), "<f4").reshape(480, 848, 2)
        optical = np.column_stack((rays.reshape(-1, 2), np.ones(480*848, dtype=np.float32)))
        uv = cv2.projectPoints(optical, np.zeros(3), np.zeros(3), np.asarray(meta["K"]),
                               np.asarray(meta["D"]))[0].reshape(-1, 2)
        np.testing.assert_allclose(uv, np.mgrid[:480, :848][::-1].reshape(2, -1).T,
                                   atol=.001, rtol=0)
        z = np.frombuffer(self.reader.read(self.mid), "<u2").reshape(480, 848) * .001
        cam = np.asarray(meta["top_T"])
        cloud = np.frombuffer(record["cloud"], "<f4").reshape(-1, 6)[:, :3]
        local = (cloud - cam[:3, 3]) @ cam[:3, :3]
        ij = cv2.projectPoints(local, np.zeros(3), np.zeros(3), np.asarray(meta["K"]),
                               np.asarray(meta["D"]))[0].reshape(-1, 2)
        u, v = np.rint(ij).astype(int).T
        points = optical.reshape(480, 848, 3)[v, u] * z[v, u, None]
        np.testing.assert_allclose(points, local, atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
