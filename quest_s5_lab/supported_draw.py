"""Small offline shared-control check with the stock S5 gripper envelopes.

Local finite-force wrist slides, fixed orientation and finger opening. The
shelf always carries part of the weight. No lift, arm IK, or hardware here.
"""
from dataclasses import dataclass
from collections import deque
import json
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from kuavo5w_sim.modified_tools import tote
from .teach_model import Sim, JOINT_STEP
from .routes import OUT

DT=.002
# Upper tool camera faces up. Lower camera faces down. Both approach along +X.
LEVEL=np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
ORIENTATION=(LEVEL@np.diag([-1,-1,1]),LEVEL)
# Reference points relative to the visible front face and shelf deck.
# Use the shallow approach depths of sim_safety_demo_stock/stock_contact.py.
DEPTH=np.array([.018,.026])
TIP_Z=np.array([.170,-.010])
PRESS=np.array([-5.5,10.])
CLEAR_Z=np.array([.008,-.007])
LIMIT=35.
GAP=.016
TOP=.020


def vec(x):
    return " ".join(map(str,x))


def tool_setup(angle=0.):
    """World TCP rotations and position offsets for opposed horizontal yaw.

    At nonzero yaw we reference the leading pad of each PGI, keeping the
    *furthest* corner at DEPTH, not its centre. The stock pad occupies
    x=[-54,0], |y|=[30,44] mm before yaw. Centre its midline over a point
    6 mm into the upper lip, 13 mm under the bottom, when the pad reaches it.
    """
    if not np.isfinite(angle) or not 0. <= angle <= 90.:
        raise ValueError("Expected opposing wrist yaw in degrees from 0 to 90")
    if angle==0.:
        return np.array(ORIENTATION),np.zeros((2,3))
    signs=np.array([-1.,1.])
    rotations=Rotation.from_euler("z",angle*signs,degrees=True).as_matrix()@ORIENTATION
    s,c=np.sin(np.deg2rad(angle)),np.cos(np.deg2rad(angle))
    reach=np.clip((DEPTH-[.006,.013]-.007*s)/max(c,1e-12),0.,.054)
    offsets=np.zeros((2,3))
    offsets[:,0]=-.044*s
    offsets[:,1]=signs*(.037*c+reach*s)
    return rotations,offsets


def make_cell(sim,projection,mu,dt=DT,*,angle=0.):
    """Copy actual collision boxes in TCP coordinates, including both cameras."""
    sim.reset()
    sim.set_gaps([60.,60.])
    if sim._check(sim.q):
        raise ValueError("Check stock jaw geometry")
    s=sim.s
    rotations,_=tool_setup(angle)
    root=ET.Element("mujoco")
    ET.SubElement(root,"option",timestep=str(dt),gravity="0 0 -9.81",
                  integrator="implicitfast",cone="elliptic",impratio="20",iterations="60")
    ET.SubElement(ET.SubElement(root,"default"),"geom",type="box",friction=".22 .003 .0001",
                  solref=".006 1",solimp=".97 .995 .001")
    world=ET.SubElement(root,"worldbody")
    for name,p,size in [
        ("deck",[.20,0,-.01],[.40,1.72,.02]),
        ("roof",[.20,0,.17+TOP],[.40,1.72,.02]),
        ("left_stock",[.18,.54+GAP,.08],[.36,.54,.16]),
        ("right_stock",[.18,-.54-GAP,.08],[.36,.54,.16])]:
        ET.SubElement(world,"geom",name=name,pos=vec(p),size=vec(np.array(size)/2))
    box=ET.SubElement(world,"body",name="box")
    ET.SubElement(box,"freejoint")
    tote(box)
    box.set("pos",vec([.18-projection,0,.08]))
    # Keep the original tote's visual-only markings out of collision.
    motors=ET.SubElement(root,"actuator")
    for i,tip in enumerate((s.left,s.right)):
        hand=ET.SubElement(world,"body",name=f"hand{i}",quat=vec(
            np.roll(Rotation.from_matrix(rotations[i]).as_quat(),1)))
        ET.SubElement(hand,"inertial",mass="1.7",pos="0 0 -.07",diaginertia=".01 .01 .01")
        for a,axis in enumerate(np.eye(3)):
            name=f"slide{i}_{a}"
            ET.SubElement(hand,"joint",name=name,type="slide",axis=vec(rotations[i].T@axis))
            ET.SubElement(motors,"motor",joint=name,ctrllimited="true",ctrlrange=vec([-LIMIT,LIMIT]))
        rt=s.d.xmat[tip].reshape(3,3).T
        for gid in sim.tool_boxes[i]:
            name=s.m.geom(gid).name
            pos=rt@(s.d.geom_xpos[gid]-s.d.xpos[tip])
            rot=rt@s.d.geom_xmat[gid].reshape(3,3)
            attr={}
            if "_finger_" in name and name.endswith("_2"):
                # Explicit contact pair assumption, including the .12 slip control.
                attr=dict(priority="1",friction=vec([mu,.003,.0001]))
            ET.SubElement(hand,"geom",name=name,pos=vec(pos),size=vec(s.m.geom_size[gid]),
                          quat=vec(np.roll(Rotation.from_matrix(rot).as_quat(),1)),**attr)
    return mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))


@dataclass(frozen=True)
class Request:
    """Shared task input. Positive displacement pulls towards the operator."""
    pull: float
    engaged: bool=True


def schedule(stop,dt):
    def smooth(u):
        u=min(max(u,0.),1.)
        return u*u*(3.-2.*u)
    for i in range(1,round(5./dt)+1):
        t=round(i*dt,6)
        if t<=.8:
            yield "对位",smooth(t/.8),Request(0.)
        elif t<=1.6:
            yield "建立接触",smooth((t-.8)/.8),Request(0.)
        elif t<=2.7:
            yield "前抽",0.,Request(.030*smooth((t-1.6)/1.1))
        elif t<=3.3 or stop:
            yield "暂停",0.,Request(.030,False)
        elif t<=4.4:
            yield "继续",0.,Request(.030+.030*smooth((t-3.3)/1.1))
        else:
            yield "保持",0.,Request(.060,False)


class ContactReadout:
    def __init__(self,m):
        self.body=m.body("box").id
        self.hands=[m.body(f"hand{i}").id for i in range(2)]
        self.deck=m.geom("deck").id
        self.names=[m.geom(i).name or "箱壁" for i in range(m.ngeom)]
        self.f=np.empty(6)
        self.loaded_pads=set()

    def read(self,m,d):
        z=np.zeros(2)
        deck=0.
        illegal=[]
        for idx,c in enumerate(d.contact):
            if c.dist>0 or c.efc_address<0:
                continue
            a,b=c.geom1,c.geom2
            ba,bb=m.geom_bodyid[a],m.geom_bodyid[b]
            if self.body in (ba,bb):
                obj=b if ba==self.body else a
                mj.mj_contactForce(m,d,idx,self.f)
                vertical=(1. if bb==self.body else -1.)*(c.frame[2::3]@self.f[:3])
                if obj==self.deck:
                    deck+=vertical
                    continue
                name=self.names[obj]
                if "_finger_" in name and name.endswith("_2"):
                    z[self.hands.index(m.geom_bodyid[obj])]+=vertical
                    if abs(vertical)>.1:self.loaded_pads.add(name)
                    continue
            illegal.append([self.names[a],self.names[b]])
        return z,float(deck),illegal


def servo_step(m,d,target,press):
    """Apply wrist targets and signed vertical preloads for one physics step."""
    q=d.qpos[7:].reshape(2,3)
    dq=d.qvel[6:].reshape(2,3)
    effort=(target-q)*[2600,2200,2000]-dq*[105,100,100]
    effort+=d.qfrc_bias[6:].reshape(2,3)
    effort+=np.outer(press,[0,0,1])
    d.ctrl[:]=effort.ravel()
    mj.mj_step(m,d)


def run(sim,*,projection=.037,mu=.55,stop=False,dt=DT,poses=None,on_complete=None,
        angle=0.,box_poses=None,contact_y=0.):
    """Apply the same horizontal command with opposed vertical preloads."""
    if not 0<=projection<.18 or not 0<mu<=1. or dt not in (.001,.002):
        raise ValueError("Invalid projection or friction")
    report=dict(projection_mm=projection*1000,mu=mu,stop=stop,dt_ms=1000*dt,
                phase="接近检查",reason="",samples={},supported_draw=False)
    _,offsets=tool_setup(angle)
    if not np.isfinite(contact_y):
        raise ValueError("Invalid contact offset")
    offsets[:,1]+=contact_y
    if angle:report["yaw_deg"]=float(angle)
    if contact_y:report["contact_y_mm"]=float(contact_y*1000)
    # Protect the leading edge against the *lower* finger. Straight approach
    # only. No claim about methods that exploit a handle or another contact.
    reserve=projection-DEPTH[1]
    report["nominal_lower_tip_to_deck_mm"]=round(float(reserve*1000),3)
    if reserve<.002:
        report["reason"]="正面下指缺少进入箱底的空间"
        return report
    m=make_cell(sim,projection,mu,dt,angle=angle)
    d=mj.MjData(m)
    sensor=ContactReadout(m)
    initial=-projection+np.array([-.032,-.034])+offsets[:,0]
    seated=-projection+DEPTH+offsets[:,0]
    d.qpos[7:]=np.column_stack((initial,offsets[:,1],TIP_Z+CLEAR_Z)).ravel()
    mj.mj_forward(m,d)
    if d.ncon and sensor.read(m,d)[2]:
        raise ValueError("Initial contact outside the carton support")
    # At exactly zero gap the initial contact force may be zero. Let gravity
    # settle the free tote on the shelf before starting the approach clock.
    d.ctrl[:]=d.qfrc_bias[6:]
    mj.mj_step(m,d,nstep=round(.20/dt))
    if sensor.read(m,d)[1]<.9*1.4*9.81:
        raise ValueError("No initial shelf support")
    t0=d.time
    filtered=np.zeros(2)
    held=0.
    mismatch=0.
    # Preserve raw dropouts separately. Use a 20 ms observer for shelf
    # support AND an independent height test against leaving the shelf.
    loads=deque(maxlen=round(.020/dt))
    min_deck=raw_min=np.inf
    dropout=max_dropout=peak_rise=0.
    filter_gain=1-(1-.12)**(dt/DT)
    max_error=0.
    peak_drive=0.
    max_tilt=0.
    peak_drift=0.
    paused_at=None
    for i,(phase,u,request) in enumerate(schedule(stop,dt),1):
        report["phase"]=phase
        if request.engaged:
            held=request.pull
        x=initial+(seated-initial)*u if phase=="对位" else seated-held
        z=TIP_Z+CLEAR_Z if phase=="对位" else TIP_Z+CLEAR_Z*(1-u) if phase=="建立接触" else TIP_Z
        q=d.qpos[7:].reshape(2,3)
        target=np.column_stack((x,offsets[:,1],z))
        preload=0. if phase=="对位" else u if phase=="建立接触" else 1.
        servo_step(m,d,target,PRESS*preload)
        vertical,deck,illegal=sensor.read(m,d)
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise ArithmeticError("Numerical failure")
        if i%round(.020/dt)==0:
            if poses is not None:poses.append(q.copy())
            if box_poses is not None:box_poses.append(d.qpos[:7].copy())
        filtered+=filter_gain*(vertical-filtered)
        peak_drive=max(peak_drive,float(np.max(abs(d.actuator_force))))
        moved=.18-projection-d.qpos[0]
        tilt=2*np.degrees(np.arccos(np.clip(abs(d.qpos[3]),0,1)))
        max_tilt=max(max_tilt,tilt)
        err=abs(moved-held)
        raw_min=min(raw_min,deck)
        loads.append(deck)
        mean_deck=sum(loads)/len(loads)
        min_deck=min(min_deck,mean_deck)
        dropout=dropout+dt if deck<.5 else 0.
        max_dropout=max(dropout,max_dropout)
        peak_rise=max(peak_rise,d.qpos[2]-.08)
        if phase=="暂停":
            if paused_at is None:paused_at=moved
            peak_drift=max(peak_drift,abs(paused_at-moved))
        if phase not in ("对位","建立接触"):
            max_error=max(max_error,err)
            unreliable=filtered[0]>-2. or filtered[1]<4. or err>.005
            mismatch=mismatch+dt if unreliable else 0.
        report["samples"][phase]=dict(t_s=round(d.time-t0,3),request_mm=round(held*1000,2),
            box_mm=round(float(moved)*1000,3),hand_mm=np.round((seated-q[:,0])*1000,3).tolist(),
            load_z_N=filtered.round(3).tolist(),deck_N=round(mean_deck,3),angle_deg=round(float(tilt),4))
        if illegal:report["reason"]="意外接触 "+str(illegal[0])
        elif mean_deck<.5 or peak_rise>.0005:report["reason"]="层板承托不足"
        elif tilt>2.:report["reason"]="箱体转角超限"
        elif mismatch>=.04:report["reason"]="箱位滞后或接触不足，暂停"
        if report["reason"]:break
    report.update(min_deck_20ms_N=round(min_deck,3),peak_drive_N=round(peak_drive,3),
                  min_deck_raw_N=round(raw_min,3),max_low_support_ms=round(max_dropout*1000,2),
                  peak_center_rise_mm=round(float(peak_rise*1000),4),
                  peak_error_mm=round(max_error*1000,3),pause_drift_mm=round(peak_drift*1000,3),
                  peak_tilt_deg=round(float(max_tilt),4))
    report["supported_draw"]=bool(not report["reason"] and err<.003 and peak_drift<.002)
    if angle or contact_y:report["loaded_pads"]=sorted(sensor.loaded_pads)
    if on_complete is not None and report["supported_draw"]:
        on_complete(m,d)
    return report


CELL_ORIGIN=(.820,0.,1.120)
PRESEATED=(1.38837163,.54547636,-1.62252299,1.07704154,-1.75322103,-1.57080447,
           1.43077917,2.64512463,1.47731018,2.16075317,1.43077917,-1.57078943)


def check_arm_path(sim,poses,*,on_sample=None):
    """Independent reach screen. Never feed the IK solution back into physics."""
    # One pre-positioned left-above-right solution of the centre cell.
    seed=np.array(PRESEATED)
    sim.reset()
    start=sim.q.copy()
    sim.set_gaps([60.,60.])
    entry_reason=next((e for u in np.linspace(0.,1.,401) if (e:=sim._check(start+u*(seed-start)))),"")
    cause=sim._check(seed)
    if cause:
        raise RuntimeError(cause)
    sim._accept(seed)
    # Traverse samples backwards from seated to pre-approach, then forwards.
    goals=np.asarray(poses)+CELL_ORIGIN
    start_index=round(1.6/.020)-1
    min_sigma=np.inf
    steps=0
    for goal in np.concatenate([goals[start_index::-1],goals[1:]]):
        parts=[sim._arm(i,goal[i],ORIENTATION[i]) for i in (0,1)]
        if any(q is None for q in parts):
            cause="局部逆解失败"
            break
        q=np.concatenate(parts)
        cause=sim._check(q)
        if cause:break
        if max(abs(q-sim.q))>JOINT_STEP:
            cause="关节步长超限"
            break
        sim._accept(q)
        if np.max(abs(sim.p-goal))>1e-6 or np.max(abs(sim.r-ORIENTATION))>1e-6:
            cause="两腕未同步跟随"
            break
        min_sigma=min(min_sigma,sim.s.sigma(),sim.s.sigma(True))
        # The last reverse step reaches forward sample zero. Observe only
        # accepted forward samples, ignoring the IK initialization path.
        if on_sample is not None and steps>=start_index:
            on_sample(steps-start_index,sim)
        steps+=1
    return dict(scope="20 ms sampled wrist path, arm self-clearance only, no shelf or payload in IK",
                poses=len(goals),checks=steps,reason=cause,prepositioned_ok=not cause,
                min_sigma=round(min_sigma,5) if steps else None,reset_to_seed_straight_block=entry_reason)


def compare():
    sim=Sim()
    poses=[]
    trials={name:run(sim,**kw) for name,kw in [
        ("continue",dict(poses=poses)),("pause",dict(stop=True)),("flush",dict(projection=0.)),
        ("smaller_step",dict(dt=.001)),
        ("slip",dict(mu=.12))]}
    if trials["continue"]["supported_draw"]:
        trials["continue"]["reach"]=check_arm_path(sim,poses)
    return trials


if __name__=="__main__":
    report=dict(scope="local wrist simulation, no lift",mujoco=mj.__version__,cases=compare())
    OUT.mkdir(exist_ok=True)
    (OUT/"supported_draw.json").write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    for key,r in report["cases"].items():
        print(key,r["phase"],r["reason"],r["samples"].get(r["phase"]))
