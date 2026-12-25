"""Offline shelf contact test. Relocate the lower wrist with the upper target held.

Runs through the first collision to expose the loaded alternative's failure.
Never use this open-loop counterfactual as an online safety controller.
"""
import argparse
from collections import deque
import json

import mujoco as mj
import numpy as np

from . import supported_draw as draw
from .routes import OUT
from .teach_model import Sim


PROJECTION=.037
START=.060
EXTRA=.030
DRIFT=.002


def schedule(dt,unload,restore):
    """Matched clocks and Y commands. Only the lower Z and preload change."""
    for phase,duration in [("下移",.6),("横移",1.2),("复托",.6),("复核",.4),
                           ("接续",1.1),("保持",.6)]:
        n=round(duration/dt)
        for i in range(1,n+1):
            u=i/n
            s=u*u*(3.-2.*u)
            along=0. if phase=="下移" else s if phase=="横移" else 1.
            drop=0.
            if unload:
                if phase=="下移":drop=s
                elif phase=="横移" or not restore:drop=1.
                elif phase=="复托":drop=1.-s
            pull=START+EXTRA*(s if phase=="接续" else float(phase=="保持"))
            yield phase,along,drop,pull,i==n


def run(sim,*,unload=True,shift=.035,dt=draw.DT,poses=None,trace=None,restore=True,
        angle=0.,box_poses=None,contact_y=0.):
    """Sample both poses and box_poses at 20 ms. trace covers only the exchange.

    angle is the magnitude of each hand's opposing yaw in degrees. contact_y
    offsets both support points in metres, shift is relative to that offset.
    """
    if not np.isfinite(shift) or (not unload and not restore):
        raise ValueError("Invalid offset or recontact request")
    report=dict(unload=unload,restore=restore,shift_mm=round(shift*1000,4),dt_ms=dt*1000,
                samples={},first_drift_s=None,reason="",resumed=False,completed=False)
    _,offsets=draw.tool_setup(angle)
    offsets[:,1]+=contact_y
    if angle:report["yaw_deg"]=float(angle)
    if contact_y:report["contact_y_mm"]=float(contact_y*1000)

    def exchange(m,d):
        sensor=draw.ContactReadout(m)
        q=d.qpos[7:].reshape(2,3)
        entry=d.qpos[:3].copy()
        upper=q[0].copy()
        loads,deck,illegal=sensor.read(m,d)
        if illegal or deck<.5 or loads[0]>-2. or loads[1]<4.:
            report["reason"]="初始接触不可靠"
            return
        # Same 20 ms shelf window and ~16 ms wrist-load filter as the draw.
        shelf=deque(maxlen=round(.020/dt))
        gain=1-(1-.12)**(dt/draw.DT)
        peak_drift=upper_drift=peak_tilt=peak_rise=0.
        missing=stable=dropout=max_dropout=0.
        min_deck=min_raw=deck
        side_force=lower_peak=0.
        target_y=offsets[1,1]
        moved=.18-PROJECTION-entry[0]
        tilt=2*np.degrees(np.arccos(np.clip(abs(d.qpos[3]),0,1)))
        mean_deck=deck

        def sample(phase,t):
            return dict(phase=phase,t_s=round(t,3),box_mm=round(moved*1000,3),
                box_y_mm=round(d.qpos[1]*1000,4),angle_deg=round(tilt,4),
                box_xyz_mm=(d.qpos[:3]*1000).round(5).tolist(),
                box_wxyz=d.qpos[3:7].round(9).tolist(),hands_xyz_mm=(q*1000).round(5).tolist(),
                upper_y_mm=round(q[0,1]*1000,4),lower_y_mm=round(q[1,1]*1000,4),
                lower_z_mm=round(q[1,2]*1000,4),load_z_N=loads.round(3).tolist(),
                deck_N=round(mean_deck,3),target_y_mm=round(target_y*1000,3))

        report["samples"]["起点"]=sample("起点",0.)
        if trace is not None:trace.append(report["samples"]["起点"])
        for k,(phase,along,drop,pull,last) in enumerate(schedule(dt,unload,restore),1):
            t=k*dt
            moving=phase in ("接续","保持")
            if moving:report["resumed"]=True
            target_y=offsets[1,1]+shift*along
            target=np.column_stack((draw.DEPTH-PROJECTION-pull+offsets[:,0],[offsets[0,1],target_y],
                                    draw.TIP_Z+[0.,draw.CLEAR_Z[1]*drop]))
            draw.servo_step(m,d,target,draw.PRESS*[1.,1.-drop])
            if d.warning.number.any() or not np.isfinite(d.qpos).all():
                raise ArithmeticError("Numerical failure")
            vertical,deck,illegal=sensor.read(m,d)
            loads+=gain*(vertical-loads)
            shelf.append(deck)
            mean_deck=sum(shelf)/len(shelf)
            min_deck=min(min_deck,mean_deck)
            min_raw=min(min_raw,deck)
            dropout=dropout+dt if deck<.5 else 0.
            max_dropout=max(max_dropout,dropout)
            moved=.18-PROJECTION-d.qpos[0]
            tilt=2*np.degrees(np.arccos(np.clip(abs(d.qpos[3]),0,1)))
            peak_tilt=max(peak_tilt,tilt)
            peak_rise=max(peak_rise,d.qpos[2]-.08)
            if not moving:
                peak_drift=max(peak_drift,np.linalg.norm(d.qpos[:2]-entry[:2]))
                upper_drift=max(upper_drift,np.linalg.norm(q[0]-upper))
                if peak_drift>DRIFT and report["first_drift_s"] is None:
                    report["first_drift_s"]=round(t,3)
                if phase=="横移":
                    # Last three slide coordinates are world XYZ on the lower wrist.
                    side_force=max(side_force,abs(d.qfrc_constraint[-2]))
                if phase=="复托":lower_peak=max(lower_peak,vertical[1])
            reliable=loads[0]<=-2. and loads[1]>=4.
            bad=loads[0]>-2. or (moving and (not reliable or abs(moved-pull)>.005))
            missing=missing+dt if bad else 0.
            if phase=="复核":
                stable=stable+dt if reliable and abs(q[1,1]-target_y)<.002 else 0.
            # No online intervention is implied. The 2 mm drift event is logged
            # during the counterfactual and vetoes any subsequent pull.
            if illegal:report["reason"]="意外接触 "+str(illegal[0])
            elif mean_deck<.5 or peak_rise>.0005:report["reason"]="层板承托不足"
            elif tilt>2.:report["reason"]="箱体转角超限"
            elif missing>=.040:report["reason"]="箱位滞后或接触不足"
            elif unload and phase=="横移" and abs(loads[1])>.5:
                report["reason"]="下手未卸载"
            elif last and phase=="复核":
                if peak_drift>DRIFT:report["reason"]="换位时箱心漂移超限"
                elif stable<.040:report["reason"]="下手位置或承托未恢复"
            sampled=k%round(.020/dt)==0
            if poses is not None and sampled:poses.append(q.copy())
            if box_poses is not None and sampled:box_poses.append(d.qpos[:7].copy())
            if sampled or last or report["reason"]:
                label=phase
                if not unload and (phase in ("下移","复托") or (not shift and phase=="横移")):
                    label="原位等待" if not shift else "带载等待"
                point=sample(label,t)
                report["samples"][label]=point
                if trace is not None:trace.append(point)
            if report["reason"]:break
        if not report["reason"] and abs(moved-START-EXTRA)>.003:
            report["reason"]="未到达接续目标"
        if angle or contact_y:report["loaded_pads"]=sorted(sensor.loaded_pads)
        report.update(phase=phase,completed=not report["reason"],
            exchange_drift_mm=round(peak_drift*1000,4),upper_drift_mm=round(upper_drift*1000,4),
            peak_tilt_deg=round(peak_tilt,4),peak_rise_mm=round(peak_rise*1000,4),
            min_deck_20ms_N=round(min_deck,3),min_deck_raw_N=round(min_raw,3),
            max_low_support_ms=round(max_dropout*1000,2),
            slide_peak_abs_y_N=round(side_force,3),reload_peak_raw_N=round(lower_peak,3),
            extra_pull_mm=round((entry[0]-d.qpos[0])*1000,3) if report["resumed"] else None)

    initial=draw.run(sim,projection=PROJECTION,dt=dt,poses=poses,on_complete=exchange,
                     angle=angle,box_poses=box_poses,contact_y=contact_y)
    if angle or contact_y:report["initial_draw"]=initial
    if not initial["supported_draw"]:
        report.update(phase="前抽",reason=initial["reason"] or "未完成初始前抽")
    return report


def compare():
    sim=Sim()
    return {key:run(sim,**kw) for key,kw in [
        ("no_shift",dict(unload=False,shift=0.)),
        ("loaded",dict(unload=False)),("unload",{}),
        ("loaded_mirror",dict(unload=False,shift=-.035)),("unload_mirror",dict(shift=-.035)),
        ("loaded_1ms",dict(unload=False,dt=.001)),("unload_1ms",dict(dt=.001)),
        ("no_restore",dict(restore=False))]}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--angles",action="store_true",help="Three fixed opposing yaws with no lateral shift")
    args=parser.parse_args()
    if args.angles:
        arm=Sim()
        cases={str(a):run(arm,angle=a,shift=0.,unload=False) for a in (55,60,65)}
    else:cases=compare()
    report=dict(scope="finite-force wrist slides only, no lifting, no hardware",
                mujoco=mj.__version__,cases=cases)
    OUT.mkdir(exist_ok=True)
    (OUT/("angled_contacts.json" if args.angles else "support_exchange.json")).write_text(
        json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    for name,row in report["cases"].items():
        print(name,row["phase"],row["reason"],row["samples"].get(row["phase"]))
