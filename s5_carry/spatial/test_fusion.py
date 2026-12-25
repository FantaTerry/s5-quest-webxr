"""The displayed capture owns measured data. Input controls a separate overlay."""
import json
import struct
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
from . import host,sensors
from .test_controls import sample
from .field_demo import snapshot_factory


class FusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.station=host.Station(replay='sample')
        cls.addClassCleanup(cls.station.close)

    def tearDown(self):
        self.station.release(self.station.sid)

    def test_portable_atlas_and_handoff(self):
        st=self.station
        info=st.info()
        self.assertTrue(info['fusion'] and info['sample'])
        self.assertFalse(info['hardwareOutput'] or info['recording'])
        self.assertEqual(len(st.rays()),848*480*8)
        first=st.read('fusion',0)
        second=st.read('fusion',.4)
        meta=second['meta']
        trace=host.encode(second)
        n,a,b,c=struct.unpack_from('<4I',trace)
        self.assertEqual(json.loads(trace[16:16+n])['meta']['reference'],meta['reference'])
        start=16+n+a+b+c
        start+=-start%4
        self.assertEqual(trace[start:],second['z16'])
        self.assertEqual(len(trace)-start,meta['zBytes'])
        self.assertTrue(all([a,b,c]))
        link=st.start('fusion')
        def send(i,row,grip,dx=0.,fresh=True):
            nonlocal link
            packet=sample(i,0.,grip,dx=dx,trigger=.7)
            link=st.step(dict(packet,sid=link['sid'],ticket=link['ticket'],row=row,cameraFresh=fresh))
            return link['pose']
        row=second['i']
        self.assertTrue(send(1,row,1.)['waitRelease'])
        send(2,row,0.)
        self.assertTrue(send(3,row,1.)['anchored'][0])
        desired=send(4,row,1.,dx=.08)
        self.assertEqual(desired['lag'],[80.,0.])
        self.assertEqual(desired['actual'],meta['reference']['actual'])
        self.assertEqual(desired['rawN'],meta['reference']['rawN'])
        self.assertEqual(desired['force'],[None,None])
        self.assertIsNone(desired['bridge'])
        for out in (send(5,first['i'],1.,.13),send(6,row,1.,.14),send(7,row,1.,fresh=False)):
            self.assertTrue(out['waitRelease'])
            self.assertFalse(any(out['active']))
            self.assertEqual(out['wanted'],[None,None])
        send(8,row,0.)
        self.assertEqual(send(9,row,1.,.18)['lag'],[0.,0.])
        st.release(link['sid'])
        self.assertIsNone(st.last['target'])
        self.assertFalse(any(st.last['active']))

    def test_live_calibration_and_expired_depth(self):
        build=snapshot_factory()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'fixture.local.json'
            src=sensors.Field(path)
            src.prepare_model()
            doc=build(1)
            path.write_bytes(host.dump(doc))
            t=doc['t_ns']
            p=src.read(t)
            self.assertTrue(p['meta']['example'] and p['meta']['topVerified'])
            self.assertEqual(len(p['z16']),848*480*2)
            np.testing.assert_allclose(p['meta']['reference']['force'],[[0,6,-2],[0,-6,-2]],atol=1.e-7)
            with self.assertRaises(ValueError):src.read(t+250_000_000)
            # Move the fixture clock past the previous frame even on hosts
            # whose monotonic counter advances only every 15.6 ms.
            with patch('time.monotonic_ns',return_value=t+300_000_000):
                doc=build(2)
            doc['cameras'][0]['depth_ns']-=8_000_000
            doc['wrist'][0]['quasiStatic']=False
            path.write_bytes(host.dump(doc))
            p=src.read(doc['t_ns'])
            self.assertFalse(p['z16'])
            self.assertNotIn('reference',p['meta'])
            self.assertIsNone(p['meta']['force'][0])
            self.assertTrue(p['images'][0])

    def test_atomic_replacement_permission_race_does_not_extend_old_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'fixture.local.json'
            path.write_bytes(host.dump(sensors.example_snapshot(1,1_000_000_000)))
            src=sensors.Field(path)
            with patch.object(Path,'open',side_effect=[PermissionError(),path.open('rb')]):
                self.assertEqual(src.read(1_100_000_000)['i'],1)
            with patch.object(Path,'open',side_effect=[PermissionError(),path.open('rb')]):
                with self.assertRaises(ValueError):src.read(1_250_000_000)
            with patch.object(Path,'open',side_effect=PermissionError()) as fn:
                with self.assertRaises(ValueError):src.read(1_125_000_000)
                self.assertEqual(fn.call_count,3)
