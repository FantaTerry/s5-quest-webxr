"""Offline source and field protocol checks, no connection to any device."""
import base64
import importlib.util
import json
from pathlib import Path
import tempfile
import time
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from . import sensors as s


class FieldTests(unittest.TestCase):
    stamp = 4_000_000_000

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "latest.json"
        self.src = s.Field(self.path)
        self.doc = s.example_snapshot(now_ns=self.stamp)

    def read(self, age_ms=0, **kw):
        self.path.write_text(json.dumps({**self.doc, **kw}), encoding="utf8")
        return self.src.read(self.stamp + int(age_ms * 1.e6))

    def test_field_pose_only(self):
        del self.doc["wrist"]
        out = self.read()
        self.assertEqual(out["images"], [None]*3)
        self.assertFalse(out["complete"])
        self.assertEqual(out["cloud"], b"")
        self.assertTrue(out["meta"]["tcpVerified"])
        self.assertEqual(out["meta"]["tcp"], self.doc["tcp"])
        self.assertEqual(out["meta"]["force"], [None, None])
        self.assertIsNone(out["meta"]["bodies"])
        json.dumps(out["meta"], allow_nan=False)

    def test_three_component_forces(self):
        out = self.read(4)
        self.assertTrue(out["meta"]["example"])
        self.assertAlmostEqual(out["meta"]["ageMs"], 4.)
        np.testing.assert_allclose(out["meta"]["force"], [[0.,6.,-2.],[0.,-6.,-2.]], atol=1.e-8)
        c = self.doc["wrist"][0]["calibration"]
        # Same known unloaded wrist transformed across independent yaw/pitch/roll.
        for a in ((0.,0.,0.),(.3,.1,-.4),(-2.,1.,2.5)):
            rot = Rotation.from_euler("xyz", a).as_matrix()
            sense = rot @ np.array(c["tcp_R_sensor"])
            raw = sense.T @ [0., 0., -9.80665] + c["biasN"]
            np.testing.assert_allclose(s.compensated_force(rot, [*raw, 0, 0, 0], c), [0]*3, atol=1.e-8)

    def test_force_gating(self):
        row = self.doc["wrist"][0]
        bad_cal = dict(row["calibration"], tcp_R_sensor=np.diag([1,1,-1]).tolist())
        for extra in (dict(ok=False), dict(quasiStatic=False), dict(calibration=None),
                      dict(calibration=bad_cal), dict(t_ns=self.stamp-26_000_000),
                      dict(wrench=[float("nan")]*6), dict(t_ns=self.stamp+1)):
            with self.subTest(extra=extra):
                self.src = s.Field(self.path)
                meta = self.read(wrist=[dict(row, **extra), self.doc["wrist"][1]])["meta"]
                self.assertIsNone(meta["force"][0])
                self.assertTrue(meta["calibratedForce"][1])
                json.dumps(meta, allow_nan=False)

    def test_unregistered_cannot_attach(self):
        for kw in (dict(tcpVerified=False), dict(tcpVerified=1), dict(calibrationId="")):
            self.src = s.Field(self.path)
            meta = self.read(**kw)["meta"]
            self.assertFalse(meta["registered"])
            self.assertEqual(meta["force"], [None,None])

    def test_stale_reorder_and_replacement(self):
        with self.assertRaises(ValueError):
            self.src.read()
        self.assertEqual(self.read(80)["i"], 0)
        self.assertEqual(self.read(99)["i"], 0)
        for age in (-1, 250, 251):
            with self.assertRaises(ValueError):
                self.read(age)
        with self.assertRaises(ValueError):
            self.read(seq=1)
        self.read(100, seq=1, t_ns=self.stamp+100_000_000)
        with self.assertRaises(ValueError):
            self.read(100, seq=1, t_ns=self.stamp+100_000_000, tcpVerified=False)
        with self.assertRaises(ValueError):
            self.read(101)
        self.assertEqual(self.read(160, seq=2, t_ns=self.stamp+150_000_000)["i"], 2)

    def test_bad_snapshot(self):
        for kw in (dict(rot=[np.eye(3).tolist(), np.diag([-1,1,1]).tolist()]),
                   dict(frame="left_base"), dict(tcp=[[0]*3,[0,0,float("nan")]]),
                   dict(t_ns="100"), dict(q=[0]*6), dict(seq=False), dict(cameras=[])):
            with self.subTest(kw=kw),self.assertRaises(ValueError):
                self.read(**kw)

    def test_optional_cameras(self):
        rgb = np.full((480,848,3), (70, 130, 180), np.uint8)
        depth = np.full((480,848), 900, np.uint16)
        top = dict(jpeg=base64.b64encode(cv2.imencode(".jpg",rgb)[1]).decode(),
                   depthPng=base64.b64encode(cv2.imencode(".png",depth)[1]).decode(),
                   aligned=True, calibrationId="fixture",
                   t_ns=self.stamp, depth_ns=self.stamp, topVerified=True,
                   K=[[500,0,424],[0,500,240],[0,0,1]], D=[0]*8, top_T=np.eye(4).tolist())
        out = self.read(cameras=[top]*3)
        self.assertTrue(out["complete"])
        self.assertTrue(out["meta"]["topVerified"])
        self.assertEqual(out["meta"]["depth"], [.9]*3)
        points = np.frombuffer(out["cloud"], "<f4").reshape(-1,6)
        self.assertGreater(len(points), 1000)
        np.testing.assert_allclose(points[:,2], .9, atol=1.e-6)
        np.testing.assert_allclose(points[0,3:] * 255, [180,130,70], atol=3)
        self.src = s.Field(self.path)
        missing = self.read(cameras=[dict(top, depth_ns=self.stamp-7_000_000),
                                     dict(top, t_ns=self.stamp-60_000_000), top])
        self.assertFalse(missing["complete"])
        self.assertFalse(missing["cloud"])
        self.assertEqual(missing["meta"]["depth"], [None,None,.9])
        self.assertIsNone(missing["images"][1])
        self.src = s.Field(self.path)
        unknown = self.read(cameras=[top]*3, tcpVerified=False)
        self.assertFalse(unknown["meta"]["topVerified"])
        self.assertFalse(unknown["cloud"])

    def test_full_snapshot_coherence_and_subchannel_expiry(self):
        # Known synthetic fiducial-sized colour patches, known measured depth,
        # CAD shoulder frame, and a known sensor sign/rotation. No real robot.
        self.src.prepare_model()
        scene = self.src._scene
        q = scene.home.copy()
        scene.fk(q)
        ids = [scene.left, scene.right]
        pose = np.eye(4)
        pose[:3, 3] = -np.mean(scene.d.xpos[[44, 60]], axis=0)
        rot = scene.d.xmat[ids].reshape(2,3,3)
        self.doc.update(q=q.reshape(2,6).tolist(), world_T_cad=pose.tolist(),
                        modelVerified=True, tcp=(scene.d.xpos[ids]+pose[:3, 3]).tolist(),
                        rot=rot.tolist(), cameras=[])
        for i, sensor in enumerate(self.doc["wrist"]):
            c = sensor["calibration"]
            R = rot[i] @ np.array(c["tcp_R_sensor"])
            sensor["wrench"][:3] = (R.T @ [0, 6-12*i, -2-9.80665] + c["biasN"]).tolist()
        self.doc["wrist"][1]["t_ns"] -= 24_000_000
        for i in range(3):
            bgr = np.full((480,848,3), (50+40*i,130,180), np.uint8)
            z = np.full((480,848), 900+50*i, np.uint16)
            stamp = self.stamp - i*7_000_000
            self.doc["cameras"].append(dict(
                t_ns=stamp, depth_ns=stamp, topVerified=i==0, calibrationId=f"sensor-test-{i}",
                aligned=True, K=[[430,0,424],[0,430,240],[0,0,1]], D=[0]*8,
                top_T=[[0,0,1,.1],[-1,0,0,0],[0,-1,0,.3],[0,0,0,1]],
                jpeg=base64.b64encode(cv2.imencode(".jpg",bgr)[1]).decode(),
                depthPng=base64.b64encode(cv2.imencode(".png",z)[1]).decode()))
        frame = self.read(12)
        self.assertTrue(frame["complete"])
        abc = np.frombuffer(frame["cloud"], "<f4").reshape(-1,6)
        np.testing.assert_allclose(abc[:, 0], 1., atol=1.e-6)
        self.assertEqual(frame["meta"]["depth"], [.9, .95, 1.])
        fk = np.reshape(frame["meta"]["bodies"], (32,4,4)).transpose(0,2,1)
        np.testing.assert_allclose(fk[[15,31],:3,3], frame["meta"]["tcp"], atol=1.e-6)
        np.testing.assert_allclose(frame["meta"]["force"], [[0.,6.,-2.],[0.,-6.,-2.]], atol=1.e-8)
        frame["meta"]["force"][0] = None
        # Reusing a packet never revives the expired sample or shares mutated metadata.
        self.assertIsNotNone(self.read(50)["meta"]["force"][0])
        self.assertIsNone(self.read(226)["meta"]["force"][1])
        stale = self.read(237)
        self.assertIsNone(stale["images"][2])
        self.assertIsNone(stale["meta"]["depth"][2])
        self.assertFalse(stale["complete"])
        self.assertTrue(stale["meta"]["registered"])
        with self.assertRaises(ValueError):
            self.read(250)

    def test_field_standalone_import(self):
        # Loading the file directly without a package context also catches
        # accidental eager imports from the private recording.
        spec = importlib.util.spec_from_file_location("isolated_sensors",s.__file__)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.path.write_text(json.dumps(self.doc), encoding="utf8")
        self.assertTrue(module.Field(self.path).read(self.stamp)["meta"]["registered"])


def _has_take():
    # A CSV alone is not a recording. The public checkout deliberately omits
    # the reader, optional YAML dependency, videos, scans and calibration.
    files = ["measured.py", "depth_video.py", "source/sync.csv", "source/left.csv",
             "source/right.csv", "source/intrinsics.yaml", "source/summary.json",
             "alignment.json", "model_check.json", "rgb_view/measurements.csv"]
    for name in s.CAMS:
        files.extend("source/"+name+suffix for suffix in (".mp4", "_frames.csv", "_xyz_m.npz"))
    return all((s.TAKE/p).is_file() for p in files) and importlib.util.find_spec("yaml") is not None


HAS_TAKE = _has_take()


def _complete_row(rec):
    choices = (i for i, row in enumerate(rec.src.SYNC) if row["complete"] == "1")
    return min(choices, key=lambda i: abs(i-rec.count//2))


@unittest.skipUnless(HAS_TAKE, "Private take not installed")
class RecordingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec = s.Recording()
        cls.addClassCleanup(cls.rec.close)
        cls.timing = json.loads((cls.rec.src.SOURCE/"summary.json").read_text("utf8"))["timing"]
        cls.mid = _complete_row(cls.rec)

    def test_timestamps(self):
        rec = self.rec
        self.assertEqual((rec.count, rec.duration), (len(rec.src.SYNC), self.timing["duration"]))
        self.assertEqual(rec.index(0), 0)
        self.assertEqual(rec.index(rec.times[self.mid]), self.mid)
        self.assertEqual(rec.index(rec.duration), rec.count-1)
        with self.assertRaises(IndexError):
            rec.read(-1)
        with self.assertRaises(ValueError):
            rec.index(float("nan"))

    def test_gaps_never_backfilled(self):
        gaps = [i for i, row in enumerate(self.rec.src.SYNC) if row["complete"] != "1"]
        self.assertTrue(gaps)
        for i in gaps:
            row = self.rec.src.SYNC[i]
            imgs = [bool(row[cam+"_frame"]) for cam in s.CAMS]
            depths = [bool(row[cam+"_cloud"]) for cam in s.CAMS]
            out = self.rec.read(i)
            self.assertFalse(out["complete"])
            self.assertEqual([bool(v) for v in out["images"]], imgs)
            self.assertEqual([d is not None for d in out["meta"]["depth"]], depths)
        self.assertEqual(self.rec.read(self.mid, cloud=False)["cloud"], b"")

    def test_measured_row_and_cloud_projection(self):
        out = self.rec.read(self.mid)
        src = self.rec.src
        row = src.SYNC[self.mid]
        self.assertTrue(out["complete"])
        m = out["meta"]
        self.assertFalse(m["registered"])
        self.assertFalse(m["topVerified"])
        self.assertEqual(m["force"], [None,None])
        self.assertEqual(m["cameraFrames"], [int(row[cam+"_frame"]) for cam in s.CAMS])
        self.assertEqual(len(m["bodies"]), 512)
        stamp = self.timing["start_mono_ns"] + int(row["t_ns"])
        for j, side in enumerate(s.SIDES):
            arm = src.ARMS[side]
            for key in ("q", "tcp", "ft"):
                k = min(range(len(arm)), key=lambda n: abs(int(arm[n][key+"_ns"])-stamp))
                self.assertEqual(m["channelMatch"][j][key]["sample"], k)
                if key == "q":
                    np.testing.assert_allclose(m["q"][j], src.Q[side][k])
                elif key == "tcp":
                    xyz = [float(arm[k][ax+"_mm"])/1000 for ax in "xyz"]
                    np.testing.assert_allclose(m["tcp"][j], xyz)
                elif (arm[k]["ft_rc"], arm[k]["ft_status"], arm[k]["ft_error"]) == ("0", "1", "0"):
                    wrench = [float(arm[k][name]) for name in ("fx", "fy", "fz", "tx", "ty", "tz")]
                    np.testing.assert_allclose(m["wrench"][j], wrench)
                else:
                    self.assertIsNone(m["wrench"][j])
        p = np.frombuffer(out["cloud"], "<f4").reshape(-1,6)
        self.assertTrue(np.isfinite(p).all() and len(p)>0)
        self.assertTrue(np.all((p[:,3:]>=0) & (p[:,3:]<=1)))
        cam = np.asarray(m["top_T"])
        optical = (p[:,:3] - cam[:3,3]) @ cam[:3,:3]
        proj = cv2.projectPoints(optical,np.zeros(3),np.zeros(3),np.asarray(m["K"]),
                                 np.asarray(m["D"]))[0].reshape(-1,2)
        np.testing.assert_allclose(proj, np.rint(proj/3)*3, atol=.01)
        # Independent match to the original video and original XYZ, not a JPEG or cached depth.
        from ..real_1225 import depth_video
        raw = self.rec.src.Recording()
        try:
            imgs, _ = raw.read(self.mid, ())
            fields = {}
            for j, cam in enumerate(s.CAMS):
                fields[cam] = depth_video.project(raw.npz[cam][row[cam+"_cloud"]], cam)
                self.assertEqual(tuple(m["pixels"][j]), depth_video.MARKS[cam])
                mm, _ = depth_video.sample(fields[cam], depth_video.MARKS[cam])
                self.assertAlmostEqual(m["depth"][j], mm/1000)
            z = fields["top"]
            x,y = np.rint(proj).astype(int).T
            np.testing.assert_allclose(optical[:,2],z[y,x],atol=.00051)
            np.testing.assert_allclose(p[:,3:]*255,imgs["top"][y,x],atol=.001)
        finally:
            raw.close()

    def test_complete_take(self):
        bad = []
        meta = self.rec.read(self.mid)["meta"]
        rays = s._rays(meta["K"], meta["D"])
        for i in range(self.rec.count):
            row = self.rec.read(i)
            if not row["complete"]:
                bad.append(i)
            self.assertEqual(len(row["cloud"]) % 24, 0)
            self.assertTrue(0 < len(row["cloud"])//24 <= len(rays[0]))
            self.assertEqual(row["meta"]["force"], [None,None])
            self.assertEqual(row["meta"]["gaps"], [None,None])
            self.assertEqual(len(row["meta"]["bodies"]),512)
        expected = [i for i, r in enumerate(self.rec.src.SYNC) if any(
            not r[name+key] for name in s.CAMS for key in ("_frame", "_cloud"))]
        self.assertEqual(bad, expected)


def benchmark():
    """Warm local Field.read timing. Fixture only; not sensing or network latency.

    Use three full-size recorded image/depth payloads for realistic decode cost
    and synthetic wrist vectors to exercise the conversion. Do not display it.
    """
    if not HAS_TAKE:
        print("Skipped benchmark: optional recording unavailable")
        return
    from ..real_1225.depth_video import project
    from ..real_1225 import measured
    with s.Recording() as rec:
        frame = rec.read(_complete_row(rec))
        row = measured.SYNC[frame["i"]]
    raw = measured.Recording()
    cameras = []
    try:
        for name, data in zip(s.CAMS, frame["images"]):
            z = np.rint(project(raw.npz[name][row[name+"_cloud"]], name)*1000).astype(np.uint16)
            png = cv2.imencode(".png", z, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1]
            cameras.append(dict(aligned=True, jpeg=base64.b64encode(data).decode(),
                depthPng=base64.b64encode(png).decode(), topVerified=True,
                calibrationId="example-benchmark", K=frame["meta"]["K"], D=frame["meta"]["D"],
                top_T=frame["meta"]["top_T"]))
    finally:
        raw.close()
    def percentiles(x):
        return np.percentile(x[5:], [50,95,100]).round(3).tolist()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"latest.json"
        field = s.Field(path)
        start = time.perf_counter()
        field.prepare_model()
        print("model warm-up ms", round((time.perf_counter()-start)*1000, 2))
        for mode in range(2):
            fresh, repeat = [], []
            for i in range(55):
                stamp = 1_000_000_000+i*33_333_333+mode*10_000_000_000
                doc = s.example_snapshot(i+mode*55, stamp)
                if mode:
                    for cam in cameras:
                        cam.update(t_ns=stamp, depth_ns=stamp)
                    doc.update(cameras=cameras, q=frame["meta"]["q"], modelVerified=True,
                               world_T_cad=np.eye(4).tolist())
                size = path.write_bytes(json.dumps(doc).encode())
                for j, stats in enumerate((fresh, repeat)):
                    start = time.perf_counter()
                    packet = field.read(stamp+(j+1)*1_000_000)
                    stats.append((time.perf_counter()-start)*1000)
                    assert packet["complete"] == bool(mode)
            print(["TCP + force", "TCP + force + FK + 3 RGB-D"][mode], size, "bytes",
                  "warm n=50 ms p50/p95/max", percentiles(fresh), "repeat", percentiles(repeat))


if __name__ == "__main__":
    import sys
    if "--benchmark" in sys.argv:
        benchmark()
    else:
        unittest.main()
