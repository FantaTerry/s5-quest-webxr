"""Plain carton, common table and friction surfaces. No hardware geometry inferred."""
import numpy as np
from scipy.spatial.transform import Rotation
from .cell import Cell, box, yaw, WOOD
from .squeeze import make_squeeze, DOWN

WIDTH=.241
MASS=.50


class PressCell(Cell):
    @property
    def initial(self):
        s=self.offset.copy()
        s[:,1]=[1.,-1.]*(np.abs(s[:,1])+self.free)
        return self.start+s+[0.,0.,self.approach]


def make_press(variant=0,kind='press',pose='down'):
    if kind not in ('press','spread') or variant not in (0,1):
        raise ValueError('unknown workcell')
    # The historical data only constrain width and approximate mass.
    sign=1-2*variant
    a,b=np.array([.54,-sign*.15,.9]),np.array([.59,sign*.15,.9])
    size=[.18,WIDTH,.16]
    base=make_squeeze(variant)
    marks=[]
    for i in (-1,1):
        for j in (-1,1):
            for axis in (0,1):
                dim=np.array([.014,.014,.0008])
                dim[axis]=.05
                local=np.r_[(np.array(size[:2])/2+.012-dim[:2]/2)*[i,j],0.]
                marks.append(box("B",yaw(base.angle)@local+b-[0,0,.0795],dim,[.38,1.,.08],yaw(base.angle)))
    # Two 4 mm skins translate against springs in the load frame. Only
    # the core bears on the table. Air spaces allow wall motion, no overlap.
    parts=[box("body",[0,0,0],[size[0],WIDTH-.022,size[2]],WOOD)]
    for i,side in enumerate([1,-1]):
        parts.append(box(f'wall{i}',[0.,side*(WIDTH*.5-.002),0.],
                         [size[0],.004,.158],[.88,.43,.11]))
    edge,z=.054,.042
    if kind=='spread':
        edge=.044
    if pose=='end':
        edge,z=0.,.016
    elif pose=='edge':
        edge,z=.01/np.sqrt(2),.01
    half=WIDTH/2+edge-(.0024 if kind=='press' else 0.)
    offset=np.array([[0.,half,z],[0.,-half,z]])
    c=PressCell(kind,variant,a,b,offset,base.angle,base.fixtures,parts,marks,.82,MASS,.095,.10)
    c.free=.0324 if kind=='press' else .04
    c.pose=pose
    return c


def motion(c,method="direct",span_error_mm=0.,height_error_mm=0.,width=66.,partial=False,
           landing=.0003,pause=.6):
    """Synthetic operator. The live service never advances this sequence."""
    from .trial import SIDES,XR
    a,b,angle=c.start,c.end,c.angle
    spread=c.mode=='spread'
    up=np.array([0,0,c.rise])
    high=np.array([0,0,c.approach])
    # Horizontal approaches to the opposed fingertip/edge trials keep
    # the gripper bodies out of the box throughout the descent.
    narrow=14. if spread else 80.
    gap=width if spread else 80.
    final=b+[0,0,.020 if partial else landing]
    plan=[("ready",a+high,0.,80.,c.free,.36)]
    if spread:
        plan.append(("narrow",a+high,0.,narrow,c.free,.8))
    plan.extend([
        ("approach",a,0.,narrow,c.free,1.5),
        ("close",a,0.,narrow,0. if spread else .0034,1.),
        ("close",a,0.,gap,0.,1.),
        ("close",a,0.,gap,0.,.25),
        ("lift",a+up,0.,gap,0.,1.7),
        ("transfer",b+up,angle,gap,0.,4.8),
        ("lower",b+[0,0,.024],angle,gap,0.,1.5),
        ("lower",final,angle,gap,0.,1.5),
        ("lower",final,angle,gap,0.,pause),
        ("open",final,angle,narrow,0. if spread else .004,.95),
        ("open",final,angle,narrow,c.free,.95),
        ("retract",b+high,angle,narrow,c.free,1.6),
        ("rest",b+high,angle,narrow,c.free,.45)])
    last=plan[0]
    for label,center,deg,opening,expand,duration in plan:
        n=round(duration/.02)
        for j in range(1,n+1):
            f=j/n
            f=f*f*(3-2*f)
            p=last[1]+(center-last[1])*f
            r=yaw(last[2]+(deg-last[2])*f)
            request=last[3]+(opening-last[3])*f
            margin=last[4]+(expand-last[4])*f
            q=Rotation.from_matrix(XR.T@r@XR).as_quat().tolist()
            raw={}
            for i,k in enumerate(SIDES):
                ramp=f if label=='approach' else 0. if label in ('ready','narrow') else 1.
                bias=np.array([0.,margin+.001*span_error_mm*ramp,.001*height_error_mm*ramp])*(1-2*i)
                move=p+r@(c.offset[i]+bias)-c.initial[i]
                pose=([-.2+.4*i,1.2,-.4]+XR.T@move).tolist()+q
                raw[k]=dict(pose=pose,grip=float(label!='rest' and (label!='ready' or j>5)),
                            trigger=0. if request>=80 else .03+.94*(1-request/80.))
            yield label,raw
        last=label,center,deg,opening,expand,duration
