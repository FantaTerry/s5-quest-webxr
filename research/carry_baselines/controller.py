"""Causal position-level teleoperation for s5_carry.bridge v1. SI, base frame.
No execution, rendering, knowledge of the path or access to free-body state.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from .feasible import Adapt,rigid_increment


def make_controller(mode, config=None):
    return Controller(mode, config or {})


def _polar(A):
    U,_,V=np.linalg.svd(A)
    return (U*[1,1,np.linalg.det(U@V)])@V


class Controller:
    def __init__(self,mode,config):
        self.mode=mode.upper()
        if self.mode not in ('A','B','C'):
            raise ValueError(mode)
        self.cfg=config.copy()
        self.gain=float(config.get('gain',1.))
        self.leader=int(config.get('leader',1))
        self.input=config.get('input','leader')
        self.adapt=Adapt(self.cfg) if config.get('project',self.mode=='C') else None
        self.level=config.get('level',self.mode=='C')
        self.reset(None)

    def reset(self,obs):
        self.pair=None
        self.shared=False
        self.corrected=False
        self.info={}

    def step(self,command,obs,dt):
        c=command
        self.info={}
        if not obs.get('valid',False) or not 0<dt<=.1 or not all(
                i.get('tracked',False) for i in c['hands']):
            self.reset(obs)
            return dict(p=obs['p'],R=obs['R'],jaw_m=obs['jaw_m'],coupled=False,status='invalid')
        active=np.array(c['active'],bool)
        jaws=np.asarray(c['jaw_m'])
        p,R=np.array(obs['p']),np.array(obs['R'])
        touch=obs.get('touch',[None,None])
        if 'shared' in c:
            self.shared=bool(c['shared'])
        elif self.cfg.get('jaw_switch',False):
            # Both triggers are an explicit operator mode request here.
            # Latching says nothing about whether the part is attached.
            if max(jaws)<=.026:self.shared=True
            if min(jaws)>=.035:self.shared=False
        elif self.cfg.get('auto',True) and touch is not None:
            if all(v is not None and bool(v) for v in touch):self.shared=True
            elif all(v is not None and not bool(v) for v in touch):self.shared=False
        mode=self.shared and self.mode!='A'
        if not mode:
            self.pair=None
            P=np.where(active[:,None],c['p'],p)
            U=np.where(active[:,None,None],c['R'],R)
            gap=np.where(active,jaws,obs['jaw_m'])
            status='independent'
            if self.level and all(active):
                # Contract: co-planar, horizontal grasp surfaces and vertical closure.
                # Only while entering closure, never across asymmetric operations.
                if min(jaws)>.073:self.corrected=False
                if (max(jaws)<.065 and max(jaws-np.array(obs['jaw_m']))<.0002
                    and min(abs(U[:,2,0]))>.98 and abs(P[0,2]-P[1,2])<=.016):
                    self.corrected=True
                if self.corrected and max(jaws)<.071:
                    ref=P[:,2].mean()
                    plane=self.cfg.get('seat_z')
                    if plane is not None and abs(plane-ref)<=.008:ref=plane
                    dz=ref-P[:,2]
                    P[:,2]+=np.clip(dz,-.008,.008)
                    # Rate limit the restoration before contact. Keep the jaws
                    # clear while a significant height error remains.
                    P[:,2]=p[:,2]+np.clip(P[:,2]-p[:,2],-.04*dt,.04*dt)
                    if abs(p[0,2]-p[1,2])>.001 and min(obs['jaw_m'])>.045:
                        gap=np.maximum(gap,.045)
                    self.info=dict(align_mm=1000*abs(dz[0]))
                    status='level'
            return dict(p=P.tolist(),R=U.tolist(),jaw_m=gap.tolist(),coupled=False,status=status)
        self.corrected=False
        if not all(active):
            self.pair=None
            return dict(p=obs['p'],R=obs['R'],jaw_m=obs['jaw_m'],coupled=True,status='hold')
        h=np.array([z['p'] for z in c['hands']])
        H=np.array([z['R'] for z in c['hands']])
        if not np.isfinite(h).all() or not np.isfinite(H).all():
            self.reset(obs)
            return dict(p=obs['p'],R=obs['R'],jaw_m=obs['jaw_m'],coupled=False,status='invalid')
        if self.pair is None:
            self.pair=h,H,p,R
            self.last_raw=np.zeros(3)
            self.trim=0.
            self.low=None
            self.offset_z=0.
            # At a regrip, expressed CAD x points along the approach
            # of the two stock forward grippers, y is left minus right.
            axis=p[0]-p[1]
            axis=axis/max(np.linalg.norm(axis),1.e-10)
            front=R[:,:,2].mean(0)
            up=np.cross(front,axis)
            up/=max(np.linalg.norm(up),1.e-10)
            self.base=np.column_stack([np.cross(axis,up),axis,up])
            if np.linalg.det(self.base)<.99:self.base=np.eye(3)
        a,A,b,B=self.pair
        V=H@A.transpose(0,2,1)
        if self.input=='pair':
            D=_polar(V.sum(0))
            shift=(h-a).mean(0)*self.gain
        else:
            D=V[self.leader]
            shift=(h-a)[self.leader]*self.gain
        # Optional command at a calibrated point v from the grasp midpoint.
        shift=shift+(np.eye(3)-D)@np.asarray(self.cfg.get('pivot',[0.,0.,0.]))
        if 'delta' in c:
            # Explicit centre-of-pair position and rotation increments since
            # engagement, used in the independent object-command diagnostic.
            shift=np.asarray(c['delta']['p'])
            D=np.asarray(c['delta']['R'])
        start=b.mean(0)
        raw=shift.copy()
        if self.cfg.get('planar',False):
            # Directional detent: under mostly horizontal increments
            # keep the previous virtual height; resume vertical on intent.
            dh=raw-self.last_raw
            if abs(dh[2])<=.2*np.linalg.norm(dh[:2]):
                self.trim+=dh[2]
            shift[2]-=self.trim
        if self.cfg.get('level_floor',False):
            # Optional one-sided horizontal hold. A deliberate, mostly
            # vertical gesture releases it without replaying lost depth.
            dh=raw-self.last_raw
            if abs(dh[2])<=.2*np.linalg.norm(dh[:2]):
                if self.low is None:
                    self.low=self.last_raw[2]+self.offset_z
                    # Only protect the authorised transit minimum, with no
                    # forced upward correction if already below the plane.
                    if 'min_transit_z' in self.cfg:
                        self.low=min(self.low,self.cfg['min_transit_z']-start[2])
            elif self.low is not None:
                self.offset_z=max(self.offset_z,self.low-self.last_raw[2])
                self.low=None
            shift[2]+=self.offset_z
            if self.low is not None:shift[2]=max(self.low,shift[2])
        self.last_raw=raw
        if 'ceiling' in self.cfg:
            cap=self.cfg['ceiling']
            if self.cfg.get('oriented',False):
                half=np.asarray(self.cfg['size'])/2
                bias=np.asarray(self.cfg['midpoint'])
                U=D@self.base
                cap+=half[2]-abs(U[2])@half+U[2]@bias-bias[2]
            shift[2]=min(shift[2],cap-start[2])
        local=b-start
        current=_polar((R@B.transpose(0,2,1)).sum(0))
        P,S,rate,reasons=rigid_increment(p.mean(0),current,start,local,D,shift,
                                         self.cfg,dt,self.adapt,obs.get('q'),self.base)
        self.info=dict(limit=list(reasons),rate=rate,raw_mid=(start+raw).tolist(),
                       command_angle=Rotation.from_matrix(D).as_rotvec().tolist())
        return dict(p=P.tolist(),R=(S@B).tolist(),jaw_m=jaws.tolist(),coupled=True,
                    status='project' if reasons else 'shared')
