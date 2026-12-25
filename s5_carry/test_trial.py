"""Regression checks for the operator/control boundary. No real devices."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from quest_s5_lab.pilot import sample
from .usb_xr import Monitor, Session, tick
from .demo import script
from .trial import Trial


class CarryInput(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.session=Session(Path(tmp.name))
        self.addCleanup(self.session.stop)
        self.m=Monitor(Path(tmp.name))
        self.t=0.
        self.i=0

    def send(self,raw=None,dt=.02,view="fusion",age=20,mode="fixed",**kw):
        self.t+=dt
        self.i+=1
        raw=sample(grip=False) if raw is None else raw
        data=dict(raw,id=12,seq=self.i,record=True,mode=mode,view=view,independent=True,feed=age,**kw)
        self.assertTrue(self.m.receive(data))
        self.m.last=(self.t,*self.m.last[1:])
        tick(self.m,self.session,self.t)
        return json.loads(self.m.pose)

    def test_tracking_mark_and_rearm(self):
        self.send()
        raw=sample()
        self.assertTrue(self.send(raw)['gripped'])
        raw['right']['first']=True
        self.assertFalse(self.send(dict(right=raw['right']))['gripped'])
        raw['left']['pose'][2]-=.14
        self.assertFalse(self.send(raw)['gripped'])
        for side in raw.values():
            side['grip']=0.
        x=self.send(raw)
        for side in raw.values():
            side['grip']=1.
        y=self.send(raw)
        self.assertEqual(x['actual'],y['actual'])
        self.assertEqual(y['marks'],0)
        raw['right']['first']=False
        self.send(raw)
        raw['right']['first']=True
        self.assertEqual(self.send(raw)['marks'],1)

    def test_sequence_and_watchdog(self):
        self.send()
        raw=sample()
        x=self.send(raw)
        self.assertFalse(self.m.receive(dict(raw,id=12,seq=self.i)))
        self.t+=.26
        tick(self.m,self.session,self.t)
        self.assertFalse(self.m.stats['gripped'])
        self.assertEqual(self.m.stats['status'],'输入中断')
        raw['left']['pose'][1]+=.1
        y=self.send(raw)
        self.assertFalse(y["gripped"])
        self.assertEqual(y["actual"],x["actual"])

    def test_one_side_rotation_jaw_and_release(self):
        self.send()
        raw=sample()
        raw['right']['grip']=0.
        base=self.send(raw)
        r=self.session.tr.sim.r.copy()
        raw['left']['trigger']=.5
        raw['left']['pose'][1]+=.006
        raw['left']['pose'][4]=.02
        for _ in range(21):
            end=self.send(raw)
        self.assertEqual(end['activeHands'],[True,False])
        self.assertEqual(end['gaps'],[40,80])
        self.assertEqual(end['actual'][1],base['actual'][1])
        self.assertGreater(np.linalg.norm(self.session.tr.sim.r[0]-r[0]),.01)
        self.send()
        raw['left']['trigger']=0.
        raw['left']['pose'][1]+=.09
        blocked=self.send(raw)
        self.assertFalse(blocked["gripped"])
        self.assertTrue(blocked["shelf"]["need"][0])
        raw['left']['trigger']=.5
        ok=self.send(raw)
        self.assertTrue(ok["gripped"])
        self.assertEqual(ok['actual'],end['actual'])

    def test_no_truth_and_stale_camera(self):
        x=self.send()
        self.assertIsNone(x['task'])
        self.assertNotIn("audit",x)
        self.assertNotIn("support_n",str(x))
        self.assertEqual(x['feedback']['upN'],[0.,0.])
        self.send(sample())
        self.assertFalse(self.send(sample(),age=451)['gripped'])
        self.assertFalse(self.send(sample())['gripped'])
        self.assertIn('props',self.send(view='model')['task'])
        self.assertIsNone(self.send(view="cameras")["task"])

    def test_open_plate_uses_arm_spacing_only(self):
        self.assertEqual(self.session.tr.mode, "press")
        self.send(mode="press")
        raw=sample()
        for hand in raw.values():
            hand["trigger"]=1.
        start=self.send(raw,mode="press")
        raw["left"]["pose"][0]+=.003
        for _ in range(15):
            end=self.send(raw,mode="press")
        self.assertTrue(end["gripped"])
        self.assertNotEqual(start["actual"][0],end["actual"][0])
        self.assertEqual(end["gaps"],[80,80])
        self.assertEqual(self.session.tr.world.m.nu,0)
        self.assertEqual(self.session.tr.target["jaw_m"],[.08,.08])
        self.assertEqual(Trial("spread").world.m.nu,4)

    def test_unknown_feedback(self):
        tr=Trial('fixed',method='B',feedback=False)
        for i,(label,raw) in enumerate(script(tr.cell)):
            tr.advance(raw,i*.02,i)
            self.assertFalse(tr.coupled)
            if label=='lift':break
        self.assertGreater(min(tr.world.normal),1)
        self.assertEqual(tr.world.upward_reading(tr.feedback_enabled),[None,None])
        for k in ('touch','force_n'):
            self.assertEqual(tr.observe()[k],[None,None])

    def test_coupled_release_requires_both(self):
        from .cell import task
        for label,raw in script(task("fixed")):
            x=self.send(raw,method="B")
            if label=='lift':break
        self.assertTrue(x['feedback']['coupled'])
        raw['left']['grip']=0.
        raw['right']['pose'][2]-=.1
        y=self.send(raw,method="B")
        self.assertEqual(y['activeHands'],[False,False])
        self.assertFalse(y['gripped'])
        raw['left']['grip']=1.
        z=self.send(raw,method="B")
        self.assertTrue(z['gripped'])
        self.assertEqual(x['actual'],z['actual'])
        self.assertEqual(y['actual'],x['actual'])


if __name__=="__main__":
    unittest.main()
