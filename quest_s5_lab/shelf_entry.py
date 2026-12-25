"""Offline PGI approach from both S5 starts, followed by a contact-derived trace.

An IK endpoint is a candidate only. Replay the whole approach with the actual
finger opening, kinematic guards and shelf. No writes to a live pilot or robot.
"""
from dataclasses import dataclass
import json
import math

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from . import support_exchange, supported_draw
from .entry_clearance import RackGuard, origin, CELLS
from .routes import OUT
from .teach_model import Sim, PAIRS, JOINT_STEP, STEP_M, STEP_RAD


@dataclass
class ContactTrace:
    angle: float
    offset: float
    shift: float
    poses: np.ndarray
    boxes: np.ndarray
    rotations: np.ndarray
    summary: dict


def contact_trace(sim, angle, offset=0., shift=0.):
    """A translated copy at another rack cell is valid only for this same geometry."""
    poses,boxes=[],[]
    result=support_exchange.run(sim,angle=angle,contact_y=offset,unload=bool(shift),
                                shift=shift,poses=poses,box_poses=boxes)
    rotations,_=supported_draw.tool_setup(angle)
    poses,boxes=np.asarray(poses),np.asarray(boxes)
    if not len(poses) or boxes.shape!=(len(poses),7) or not np.isfinite(boxes).all():
        raise ValueError("Missing or invalid contact trace")
    info=dict(angle_deg=angle,contact_y_mm=round(offset*1000,2),shift_mm=round(shift*1000,2),
              ok=result["completed"],reason=result["reason"],phase=result["phase"],samples=len(poses),
              last_sample_s=round(len(poses)*.020,3),
              last_sample_pull_mm=round(float(.143-boxes[-1,0])*1000,3),
              peak_side_mm=round(float(abs(boxes[:,1]).max())*1000,3),
              peak_rotation_deg=round(float(np.max(2*np.rad2deg(np.arccos(np.clip(abs(boxes[:,3]),0,1))))),4))
    initial=result.get("initial_draw")
    if initial:
        info["first_draw_end"]=initial["samples"].get(initial["phase"])
        info["loaded_pads"]=initial.get("loaded_pads",[])
        if not initial["supported_draw"]:info["phase"]=initial["phase"]
    if result["completed"]:
        if len(poses)!=475:
            raise ValueError("Incomplete 9.5 s trace")
        info["exchange_drift_mm"]=result["exchange_drift_mm"]
        stages=[result,initial] if initial else [result]
        info["min_deck_20ms_N"]=min(v["min_deck_20ms_N"] for v in stages)
        info["raw_low_support_ms"]=max(v["max_low_support_ms"] for v in stages)
        info["support_stat_scope"]="both stages" if initial else "continuation"
    return ContactTrace(angle,offset,shift,poses,boxes,rotations,info)


def branch(s,q):
    """Changing one sign/region requires crossing a forbidden configuration."""
    s.fk(q)
    return (np.sign(q[[2,8]]).astype(int).tolist(),
            np.floor(q[[4,10]]/np.pi).astype(int).tolist(),
            [int(np.sign(np.linalg.det(s.jac(i)))) for i in (False,True)])


def candidate(sim,p,r,seed):
    """One Newton solve per arm. Failure does not prove unreachability."""
    s=sim.s
    q=seed.copy()
    for i,sl in enumerate(PAIRS):
        body=(s.left,s.right)[i]
        for _ in range(50):
            s.fk(q)
            e=np.r_[p[i]-s.d.xpos[body],
                    Rotation.from_matrix(r[i]@s.d.xmat[body].reshape(3,3).T).as_rotvec()]
            if e@e<1e-16:break
            try:
                v=np.linalg.solve(s.jac(bool(i)),e)
            except np.linalg.LinAlgError:
                return None,"左右"[i]+"臂逆解奇异"
            q[sl]+=v/max(1.,np.max(abs(v))/.45)
        else:
            return None,"左右"[i]+"臂局部逆解未收敛"
    # Choose the closest equivalent angle within the actual joint interval.
    canonical=seed+(q-seed+np.pi)%(2*np.pi)-np.pi
    options=canonical+np.array([0.,-2*np.pi,2*np.pi])[:,None]
    cost=np.where((options>=s.lo)&(options<=s.hi),abs(options-seed),np.inf)
    if not np.isfinite(cost.min(axis=0)).all():
        return None,"逆解超关节范围"
    q=options[cost.argmin(axis=0),np.arange(12)]
    if branch(s,q)!=branch(s,seed):
        return None,"肘部、腕部或雅可比分支不同"
    return q,""


def _interpolate(a,b):
    # 20 ms samples with zero velocity at ends. Check the actual Cartesian
    # step as well as the joint step in _motion, regardless of this schedule.
    n=max(1,math.ceil(1.5*np.linalg.norm(b-a)/.015))
    for u in np.arange(1,n+1)/n:
        yield a+(b-a)*(u*u*(3.-2.*u))


def _motion(sim, guard, offset, start, points, trace, record):
    """Check one complete candidate. Do not jump across a rejected sample."""
    s=sim.s
    out=[] if record else None
    stats=dict(entry_samples=0,contact_samples=0,min_sigma=np.inf,rack_mm=np.inf,
               aisle_mm=np.inf,peak_step_mm=0.,peak_turn_deg=0.,peak_joint_deg=0.)
    previous=None
    expected=branch(s,start)
    home_box=np.array([.143,0.,.080,1.,0.,0.,0.])
    phase="起点"

    def accept(q,mm,box=None,goal=None):
        nonlocal previous
        sim.set_gaps([mm,mm])
        if reason:=sim._check(q):return reason
        target=None if box is None else np.r_[box[:3]+offset,box[3:]]
        if reason:=guard.check(approach=box is None,target=target):return reason
        if branch(s,q)!=expected:return "关节分支跨越"
        sim._accept(q)
        if goal is not None and max(abs(sim.p-goal).max(),abs(sim.r-trace.rotations).max())>1e-6:
            return "接触轨迹跟踪误差"
        if previous is not None:
            old,p,r=previous
            step=np.linalg.norm(sim.p-p,axis=1).max()
            turn=Rotation.from_matrix(sim.r@r.transpose(0,2,1)).magnitude().max()
            joint=abs(q-old).max()
            if step>STEP_M+1e-8 or turn>STEP_RAD+1e-8 or joint>JOINT_STEP+1e-8:
                return "单步增量超限"
            stats["peak_step_mm"]=max(stats["peak_step_mm"],step*1000)
            stats["peak_turn_deg"]=max(stats["peak_turn_deg"],np.degrees(turn))
            stats["peak_joint_deg"]=max(stats["peak_joint_deg"],np.degrees(joint))
        stats["entry_samples" if box is None else "contact_samples"]+=1
        stats["rack_mm"]=min(stats["rack_mm"],guard.rack_mm)
        stats["aisle_mm"]=min(stats["aisle_mm"],guard.side_mm)
        stats["min_sigma"]=min(stats["min_sigma"],s.sigma(),s.sigma(True))
        previous=sim.q,sim.p,sim.r
        if record:
            out.append(dict(q=sim.q.tolist(),gap_mm=float(mm),phase=phase,
                            box=(home_box if box is None else box).tolist()))
        return ""

    def finish(reason):
        report={k:round(float(v),6) if np.isfinite(v) else None for k,v in stats.items()}
        report.update(phase=phase,reason=reason,ok=not reason,
                      entry_samples=stats["entry_samples"],contact_samples=stats["contact_samples"])
        return report,out

    for mm in np.linspace(80.,60.,11):
        if reason:=accept(start,mm):return finish(reason)
        phase="调节爪距"
    a=start
    for j,b in enumerate(points):
        phase="展开" if len(points)>1 and not j else "靠近"
        for q in _interpolate(a,b):
            if reason:=accept(q,60.):return finish(reason)
        a=b
    # The first local sample is still 30+ mm in front of the tote. The
    # preceding free approach must meet it without penetrating the stock.
    phase="接触试验"
    if not trace.summary["ok"]:
        return finish(trace.summary["reason"])
    for i,(goal,box) in enumerate(zip(trace.poses+offset,trace.boxes)):
        t=(i+1)*.020
        phase=("对位" if t<=.8 else "建立接触" if t<=1.6 else "前抽" if t<=2.7 else
               "暂停" if t<=3.3 else "继续" if t<=4.4 else
               "换位" if trace.shift and 5.<t<=7.8 else "保持" if t<=7.8 else
               "接续" if t<=8.9 else "稳定")
        parts=[sim._arm(k,goal[k],trace.rotations[k]) for k in (0,1)]
        if any(q is None for q in parts):return finish("跟随逆解失败")
        if reason:=accept(np.concatenate(parts),60.,box,goal):return finish(reason)
    return finish("")


def assess(sim,slot,trace,*,start="quest",record=False):
    if start not in ("quest","home"): raise ValueError(start)
    sim.reset()
    reset=sim.q.copy()
    q0=reset if start=="quest" else sim.s.home.copy()
    guard=RackGuard(sim,slot)
    offset=origin(slot)
    sim.set_gaps([60.,60.])
    goal=trace.poses[0]+offset
    end,problem=candidate(sim,goal,trace.rotations,reset)
    if not problem:
        problem=sim._check(end) or guard.check()
    base=dict(slot=list(slot),start=start,angle_deg=trace.angle,offset_mm=trace.offset*1000,
              shift_mm=trace.shift*1000,ok=False)
    if problem:
        return dict(base,phase="接近点",reason=problem),None
    paths=[("直达",[end])]
    if start=="home":
        paths.append(("经试操复位姿态",[reset,end]))
    failures=[]
    for route,points in paths:
        result,frames=_motion(sim,guard,offset,q0,points,trace,record)
        result={**base,**result,"route":route,"earlier_failures":failures.copy()}
        if result["ok"] or result["phase"] not in ("靠近","展开"):break
        failures.append(result["reason"])
    return result,frames if result["ok"] else None


def controls(sim):
    """Record branch evidence and two small contact sensitivity checks."""
    sim.reset()
    elbows={}
    for name,q in (("quest",sim.q),("home",sim.s.home),("preseated",np.array(supported_draw.PRESEATED))):
        v=q.copy()
        v[[2,8]]=0.
        sim.s.fk(v)
        elbows[name]=dict(q3_deg=np.degrees(q[[2,8]]).round(4).tolist(),
                          sigma_at_zero=[float(sim.s.sigma(i)) for i in (False,True)])
    fine=support_exchange.run(sim,angle=55,unload=False,shift=0.,dt=.001)
    slip=supported_draw.run(sim,angle=55,mu=.12)
    return dict(elbows=elbows,
                finer_55=dict(dt_ms=1,ok=fine["completed"],reason=fine["reason"],
                              final=fine["samples"].get("保持")),
                low_friction_55=dict(pad_mu=.12,ok=slip["supported_draw"],reason=slip["reason"],
                                     final=slip["samples"].get(slip["phase"])))


def compare():
    sim=Sim()
    # Reuse only the bench motion for identical cells. IK and the full rack
    # environment are recomputed in base coordinates for every candidate.
    inputs={str(a):contact_trace(sim,a) for a in (0,55,60,65)}
    inputs.update({name:contact_trace(sim,55,shift=y)
                   for name,y in (("shift_left",.035),("shift_right",-.035))})
    inputs.update({name:contact_trace(sim,60,offset=y)
                   for name,y in (("near_left",-.180),("near_right",.180))})
    rows=[]
    def check(slot,key,start="quest"):
        row,_=assess(sim,slot,inputs[key],start=start)
        rows.append(dict(case=key,**row))
    for slot in CELLS:
        for key in ("55","60"):
            check(slot,key)
        if slot[1]==1:
            for key in ("55","60"):
                check(slot,key,"home")
        else:
            check(slot,"near_left" if slot[1]==0 else "near_right")
    for key in ("0","65","shift_left","shift_right"):
        check((1,1),key)
    return dict(model=sim.s.hash,mujoco=mj.__version__,
                scope="Offline local wrist dynamics and 20 ms FK/IK samples only; no lift or base movement.",
                layout="slot = [level bottom to top, column left to right] indexed from 0",
                contact={k:v.summary for k,v in inputs.items()},checks=rows,controls=controls(sim))


if __name__=="__main__":
    data=compare()
    OUT.mkdir(exist_ok=True)
    (OUT/"shelf_entry.json").write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    for r in data["checks"]:
        print(r["slot"],r["start"],r["case"],r["route"] if r["ok"] else r["phase"]+" / "+r["reason"])
