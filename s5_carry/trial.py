"""A single causal input path for fixed-point rehearsal, live UI and replay."""
import numpy as np
from scipy.spatial.transform import Rotation

from quest_s5_lab.pilot import SIDES, raw_pose_is_valid, Trial as Pilot
from quest_s5_shelf.control import ShelfReference
from .bridge import make_controller
from .cell import task
from .kin import ArmPair
from .physics import World

XR=np.array([[0.,0.,-1.],[-1.,0.,0.],[0.,1.,0.]])


def hand(h):
    x=np.array(h["pose"])
    return dict(p=(XR@x[:3]).tolist(),
                R=(XR@Rotation.from_quat(x[3:]).as_matrix()@XR.T).tolist(),
                grip=h["grip"],trigger=h.get("trigger",0.),tracked=True)


class Trial(Pilot):
    def __init__(self,mode='fixed',method='direct',variant=0,independent=True,**options):
        self.method,self.variant,self.mode=method,variant,mode
        self.independent_requested=independent
        self.options=options
        self.reset_id=0
        self.case="center"
        self.front=True
        self.reset()

    def reset(self):
        self.reset_id+=1
        opt=self.options.copy()
        self.feedback_enabled=opt.pop('feedback',True)
        pose=opt.pop("pose","down")
        if self.mode in ("press","spread"):
            from .press import make_press
            self.cell=c=make_press(self.variant,self.mode,pose)
        else:
            self.cell=c=task(self.mode,self.variant,bare=opt.pop("bare",False))
        if self.mode=="press" and pose!="down":
            from .press_pose import PressPair,PRESS,TILTED
            self.sim=s=PressPair(c.fixtures).place(c.initial,PRESS if pose=="end" else TILTED)
        elif c.mode in ("squeeze","press","spread"):
            from .squeeze import DOWN
            self.sim=s=ArmPair(c.fixtures).place(c.initial,DOWN)
        else:
            self.sim=s=ArmPair(c.fixtures).place(c.initial)
        self.world=World(s,c,**opt)
        self.mapping=ShelfReference(s,self.independent_requested)
        self.mapping.suspend()
        cfg={"level":False,"auto":False} if c.mode in ("press","spread") else {"level":False} if c.mode=="squeeze" else {}
        if self.method=="C" and c.mode in ("fixed","long","shelf","plain"):
            # Only fixed furniture and nominal grasp geometry. No object pose,
            # task stage, route or release condition is passed to the mapping.
            from research.carry_baselines.preset import options
            cfg=options(c,"C")
        self.controller=make_controller(self.method,cfg)
        self.controller.reset(self.observe())
        self.coupled=False
        self.last_time=self.physics_at=None
        self.goal=self.raw_goal=self.target=self.command=self.task=self.box=None
        self.flags=[]
        self.diagnostic={}
        self.substeps=0
        self._panel("等待接管","画面恢复后双松再握")

    def observe(self):
        w,s=self.world,self.sim
        force=np.round(w.normal,2).tolist() if self.feedback_enabled else [None,None]
        return dict(t=float(w.d.time),p=s.p.tolist(),R=s.r.tolist(),q=s.q.reshape(2,6).tolist(),
                    jaw_m=(s.gaps*.001).tolist(),touch=[None if f is None else f>.8 for f in force],
                    force_n=force,valid=True)

    def _panel(self,state,hint):
        self.status=state
        self.shelf=dict(state=state,hint=hint,gaps=self.sim.gaps.round(1).tolist(),
                        requested=self.mapping.requested.round(1).tolist(),need=list(self.mapping.need))

    def _pending(self):
        info=getattr(self.controller,"info",{})
        if not self.coupled or "raw_mid" not in info:
            return ""
        remaining=1000*np.linalg.norm(info["raw_mid"]-self.sim.p.mean(0))
        return f"中点差 {remaining:.1f} mm，" if remaining>.05 else ""

    def environment(self):
        return dict(kind="shelf",props=self.world.props())

    def integrate(self,now):
        dt=0. if self.physics_at is None else now-self.physics_at
        self.physics_at=now
        if dt>1.e-6:
            s=self.sim
            gap=self.world.step(s,s.wanted,min(.05,dt))
            s.set_gaps(gap)
            s.s.fk(s.q)

    def _drive(self,raw,dt):
        s,m=self.sim,self.mapping
        p,r=self.raw_goal
        obs=self.observe()
        self.command=dict(t=obs["t"],active=list(m.active),hands=[hand(raw[k]) for k in SIDES],
                          p=p.tolist(),R=r.tolist(),jaw_m=(m.requested*.001).tolist())
        # Never synthesize a grasp. The optional research coupling changes
        # only the reference, not the object, the actuator or the score.
        if any(raw[k].get("regrip") for k in SIDES):
            self.controller.reset(obs)
        ref=self.controller.step(self.command,obs,dt)
        self.assist=ref.get("status","")
        if self.assist=="shared" and getattr(self.controller,"info",{}).get("rate",1.)<.99999:
            self.flags.append("协调限速")
        paired=bool(ref.get('coupled',False))
        if self.coupled and not paired:
            # Discard independent targets accumulated during coupled motion.
            for k in SIDES:
                raw[k]=dict(raw[k],regrip=True)
            self.raw_goal=m.update(*(raw[k] for k in SIDES),s.p,s.r)
            self.coupled=False
            return
        self.coupled=paired
        if paired and not all(m.active):
            return
        p,r,jaw=(np.asarray(ref[k],float) for k in ("p","R","jaw_m"))
        if (p.shape!=(2,3) or r.shape!=(2,3,3) or jaw.shape!=(2,) or
            not all(np.isfinite(x).all() for x in (p,r,jaw)) or (jaw<0).any() or (jaw>.080001).any()):
            m.suspend()
            self.controller.reset(obs)
            return
        enabled=np.asarray(m.continuing)
        self.goal=p,r
        self.target=dict(p=p.tolist(),R=r.tolist(),jaw_m=jaw.tolist())
        if not enabled.any():
            return
        # Check the entire proposed step at the new gap, preserve last drive
        # preload on release. Gaps are later overwritten by slider feedback.
        old=s.gaps.copy()
        prev=s.wanted.copy()
        step=min(5.,180.*dt)
        demand=np.where(enabled,prev+np.clip(jaw*1000-prev,-step,step),prev)
        s.set_gaps(demand)
        if s._check(s.q):
            self.diagnostic=dict(s.diagnostic)
        else:
            s.wanted=demand
        s.set_gaps(old)
        s.s.fk(s.q)
        if not self.diagnostic:
            q=s.q.copy()
            s.step(p,r,active=enabled)
            self.diagnostic=dict(s.diagnostic)
            if not self.diagnostic:
                s.set_gaps(demand)
                if s._check(s.q):
                    self.diagnostic=dict(s.diagnostic)
                    s.wanted=prev
                    s.set_gaps(old)
                    s.s.fk(q)
                    s._accept(q)
                s.set_gaps(old)
                s.s.fk(s.q)
        if np.max(abs(p-s.p))>.0001 or np.max(abs(r-s.r))>.0005:
            self.flags.append("跟随限步")

    def advance(self,raw,now,stamp=None,focused=True):
        self.assist=""
        if self.mode=="press":
            raw={k:dict(h,trigger=0.) for k,h in raw.items()}
        dt=.02 if self.last_time is None else now-self.last_time
        self.last_time=now
        self.goal=self.raw_goal=self.target=self.command=None
        self.flags,self.diagnostic,self.substeps=[],{},0
        valid=all(raw_pose_is_valid(raw.get(k,{}).get("pose",())) for k in SIDES)
        m,s=self.mapping,self.sim
        if not focused or not valid or dt>=.25 or dt<0:
            m.suspend()
            self.controller.reset(self.observe())
            self.coupled=False
        else:
            self.raw_goal=m.update(*(raw[k] for k in SIDES),s.p,s.r)
            if self.raw_goal is not None and dt>0:
                self._drive(dict(raw),min(dt,.05))
                self.substeps=1
            else:
                self.controller.reset(self.observe())
                self.coupled=False
        self.integrate(now)
        if m.wait_release:
            reason="画面未就绪" if not focused else "手柄跟踪中断" if not valid else "请松开两侧握"
            self._panel("暂停跟随",reason+"，恢复后双松再握")
        elif any(m.need):
            self._panel("等待接管","扳机匹配当前爪距后重新对齐")
        elif self.diagnostic:
            self._panel("受限 · "+self.diagnostic['cause'],"沿原路退回或松握重锚")
        elif self.coupled and not all(m.active):
            self._panel("双臂保持","双侧握住，右手控制共同移动")
        elif self.goal is None:
            self._panel("保持","握住要控制的一侧" if m.independent else "双握跟随")
        elif self.assist=="project":
            from .kin import _LABEL
            reasons=getattr(self.controller,"info",{}).get("limit",[])
            labels=dict(_LABEL,joint="关节",scale="步长")
            cause="、".join(labels.get(k,k) for k in reasons)
            self._panel("协调限步",cause+"受限，"+self._pending()+"反向或松握重锚")
        elif self.assist=="level":
            self._panel("对平辅助","按等高夹持面调整两侧高度")
        elif self.flags:
            self._panel("正在追赶",self._pending()+"松握可清除剩余目标")
        elif self.coupled:
            self._panel("双臂协调","右手控制中点和转动 · 仍需判断承托")
        else:
            self._panel("跟随","指垫受力不能确认已抓稳")

    def row(self,*args,**kwargs):
        row=super().row(*args,**kwargs)
        row.update(method=self.method,variant=self.variant,obs=self.observe(),target=self.target,
                   coupled=self.coupled,offline_audit=self.world.audit())
        return row
