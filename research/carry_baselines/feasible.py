"""Local 6-D motion projection offline. No simulator state or task labels."""
import itertools
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

CORNERS=np.asarray(list(itertools.product([-1.,1.],repeat=3)))
I=np.eye(3)

def skew(t):
    a,b,c=t
    return np.array([[0.,-c,b],[c,0.,-a],[-b,a,0.]])


def station(cell):
    """Compile only workcell CAD and part-to-hand calibration. No goals/poses."""
    return dict(size=cell.parts[0]['size'],midpoint=cell.offset.mean(0).tolist(),
                fixtures=[{k:f[k] for k in ('name','center','size')}
                          for f in cell.fixtures if f['name']!='floor'])


class Adapt:
    def __init__(self,cfg):
        self.cfg=cfg
        self.L=cfg.get('lever',.25)
        self.scene=None
        self.boxes=cfg.get('fixtures',[])
        if self.boxes:
            self.half=np.asarray(cfg['size'])*.5
            self.bias=np.asarray(cfg['midpoint'])
            self.obs=np.array([b['center'] for b in self.boxes])
            self.width=np.array([b['size'] for b in self.boxes])*.5

    def planes(self,c,P):
        """One separating normal per nearby static box. Linearize each corner.
        Axis aligned station boxes. P is estimated part->base orientation.
        """
        center=c-P@self.bias
        dr=center-self.obs
        overlap=(abs(dr)-self.width-abs(P)@self.half).max(1)
        align=self.cfg.get('tangent',True)
        reach=self.cfg.get('reach',.035 if align else .013)
        near=np.flatnonzero(overlap<reach)
        if not len(near):return
        cross=np.cross(I[:,None],P.T[None,:]).reshape(-1,3)
        length=np.linalg.norm(cross,axis=1)
        ok=length>1e-8
        axes=np.vstack((I,P.T,cross[ok]/length[ok,None]))
        support=abs(axes@P)@self.half
        lever=(CORNERS*self.half-self.bias)@P.T
        for j in near:
            gap=abs(axes@dr[j])-support-abs(axes)@self.width[j]
            k=gap.argmax()
            if gap[k]>reach:continue
            # Shelf convention: prefer gravity-axis separation where it is
            # already valid, even if another plane has more space. No lookahead.
            thin=int(self.width[j].argmin())
            if align=='thin' and 2*self.width[j,thin]<np.median(self.width[j]) and gap[thin]>=.0015-1.e-8:
                k=thin
            elif (align is True and gap[2]>=self.cfg.get('clearance',.0015)-1.e-8):
                k=2
            n=axes[k] if axes[k]@dr[j]>=0 else -axes[k]
            name=self.boxes[j]['name']
            # Allow seated support at the work surface.
            margin=0. if name=='rack_deck' and n[2]>.99 else self.cfg.get('clearance',.0015)
            b=(c-self.obs[j]+lever)@n-abs(n)@self.width[j]-margin
            yield name,-np.column_stack((np.tile(n,(8,1)),np.cross(lever,n)/self.L)),np.maximum(b,0.)

    def limit(self,d,theta,c,P,offsets,q,dt):
        L=self.L
        goal=np.r_[d,L*theta]
        rows=[]; caps=[]; why=[]
        if q is not None and self.cfg.get('kinematic',True):
            if self.scene is None:
                from quest_s5_lab.routes import Scene
                self.scene=Scene()
            m=self.scene
            q=np.array(q).ravel()
            m.fk(q)
            J=np.vstack([np.linalg.pinv(m.jac(bool(i)),rcond=1e-7)@
                         np.block([[I,-skew(o)/L],[np.zeros((3,3)),I/L]])
                         for i,o in enumerate(offsets)])
            v=self.cfg.get('qrate',np.pi)*dt
            rows.extend([J,-J])
            caps.extend([np.clip(m.hi-q,0,v),np.clip(q-m.lo,0,v)])
            why+=['joint']*24
        if self.boxes:
            for name,G,b in self.planes(c,P):
                rows.append(G);caps.append(b);why+=[name]*len(G)
        if not rows:return goal,()
        G=np.vstack(rows);b=np.concatenate(caps)
        violation=G@goal-b
        names=tuple(dict.fromkeys(why[i] for i in np.flatnonzero(violation>1.e-9)))
        if not names:return goal,()
        # Unit row scaling and millimetres for SLSQP. No new component
        # beyond the user's present objective. Zero is always a candidate.
        den=np.maximum(np.linalg.norm(G,axis=1),1.e-10)
        G=G/den[:,None];b=1000*b/den;g=1000*goal
        lo,hi=np.minimum(g,0),np.maximum(g,0)
        sol=minimize(lambda x:.5*((x-g)@(x-g)),np.zeros(6),jac=lambda x:x-g,
                     constraints=[dict(type='ineq',fun=lambda x:b-G@x,jac=lambda x:-G)],
                     bounds=list(zip(lo,hi)),method='SLSQP',options=dict(ftol=1.e-10,maxiter=45))
        if sol.success and np.max(G@sol.x-b)<1.e-6:return sol.x/1000,names
        use=G@g>1.e-10
        alpha=min(1.,float(np.min(b[use]/(G[use]@g[use]))))
        return alpha*goal,names+('scale',)


def rigid_increment(O,R,origin,local,D,delta,cfg,dt,project=None,q=None,base=I):
    """Input: measured midpoint, relative rotation, anchor midpoint, TCP offsets,
    desired relative rotation and translation since the same anchor. All SI."""
    offsets=local@R.T
    d=origin+delta-O
    theta=Rotation.from_matrix(D@R.T).as_rotvec()
    angle=np.linalg.norm(theta)
    distance=np.linalg.norm(d)+angle*np.linalg.norm(offsets,axis=1).max()
    s=min(1.,dt*cfg.get('speed',.175)/max(distance,1.e-12),
          dt*cfg.get('omega',.85)/max(angle,1.e-12))
    d=d*s;theta=theta*s
    reasons=()
    if project:
        inc,reasons=project.limit(d,theta,O,R@base,offsets,q,dt)
        d,theta=inc[:3],inc[3:]/project.L
    S=Rotation.from_rotvec(theta).as_matrix()@R
    return O+d+local@S.T,S,s,reasons
