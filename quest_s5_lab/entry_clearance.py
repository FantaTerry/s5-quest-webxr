"""Discrete environment checks after Sim._check(q), in the S5 base frame.

The aisle, flat boards and stock boxes are the entire environment model.
Distances are conservative separation bounds at the current sample. A failed
bound rejects the candidate but is not proof of a physical collision.
"""
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .supported_draw import CELL_ORIGIN, GAP, TOP


CELLS = tuple((i,j) for i in range(3) for j in range(3))
PITCH = np.array([0., .540+GAP, .160+TOP+.020])
BOX = np.array([.360,.540,.160])
PROJECTION = .037
AISLE = .900
SIDE_MARGIN, RACK_MARGIN = .010, .002


def origin(slot):
    """Board top at the front, centred on the chosen cell. +Y points left."""
    level,col = slot
    if (level,col) not in CELLS:
        raise ValueError("Expected (level,column) in the 3 x 3 rack")
    return np.asarray(CELL_ORIGIN) + PITCH*[0,1-col,level-1]


def _obstacles(slot):
    for i in range(4):
        p = origin((0,1))+[.20,0.,i*PITCH[2]-.010]
        yield f"board{i}", p, np.array([.400,1.720,.020])
    for level,col in CELLS:
        if (level,col)!=slot:
            p = origin((level,col))+[.180,0.,.080]
            yield f"stock{level}{col}", p, BOX.copy()
    yield "target", origin(slot)+[.180-PROJECTION,0.,.080], BOX.copy()


def _box_gap(delta, rot, half, obstacle):
    """SAT refinement using the local bounding box and world-aligned stock."""
    eye=np.eye(3)
    cross=np.cross(eye[:,None],rot.T[None,:]).reshape(-1,3)
    lengths=np.linalg.norm(cross,axis=1)
    keep=lengths>1e-9
    axes=np.vstack((eye,rot.T,cross[keep]/lengths[keep,None]))
    return (abs(axes@delta)-abs(axes@rot)@half-abs(axes)@obstacle).max()


class RackGuard:
    """Read the latest FK without altering the model or simulation.

    Call check(approach=False) ONLY for an existing validated local contact
    trace. The local simulation checks all 24 PGI/camera boxes against the
    tote. With synchronized box poses, also require free space between the
    tote and every robot part except the working finger pads.
    """
    def __init__(self,sim,slot):
        self.obstacles=list(_obstacles(tuple(slot)))
        self.names,centers,sizes=zip(*self.obstacles)
        self.centers=np.array(centers)
        self.half=np.array(sizes)*.5
        # Sweep the target through a nominal 0..90 mm draw. Padding includes
        # 5 mm progress error and up to 2° rotation (12 mm corner excursion).
        # The accepted no-shift and +/-35 mm local traces drift <1 mm sideways.
        self.swept=self.centers.copy()
        self.swept[-1,0]-=.045
        self.swept_half=self.half.copy()
        self.swept_half[-1]+=[.045+.020,.030,.020]
        self.s=sim.s
        m=self.s.m
        self.ids=np.flatnonzero(m.geom_group==3)
        self.tools=np.isin(self.ids,np.ravel(sim.tool_boxes))
        self.pads=np.array(["_finger_" in m.geom(i).name and m.geom(i).name.endswith("_2")
                            for i in self.ids])
        if self.tools.sum()!=24 or self.pads.sum()!=4 or len(self.ids)!=47:
            raise ValueError("Recheck S5 and PGI collision geometry")
        self.offset=m.geom_aabb[self.ids,:3]
        self.radius=m.geom_aabb[self.ids,3:]
        self.mesh={}
        for k,gid in enumerate(self.ids):
            if m.geom_type[gid]==mj.mjtGeom.mjGEOM_MESH:
                j=m.geom_dataid[gid]
                i=m.mesh_vertadr[j]
                self.mesh[k]=m.mesh_vert[i:i+m.mesh_vertnum[j]].astype(float)
        self.side_mm=self.rack_mm=None

    def margin_mm(self):
        """Smallest unadjusted scene separation bound from the last check."""
        if self.side_mm is None:
            raise RuntimeError("Call check() at the current FK first")
        return min(self.side_mm,self.rack_mm)

    def check(self,approach=True,*,target=None):
        """Require 10 mm at the aisle and 2 mm at stock.

        In contact mode, target may supply the synchronized world-space
        box [xyz,wxyz]. Without it, use a conservative full draw envelope.
        """
        centers,half=(self.centers,self.half) if approach else (self.swept,self.swept_half)
        if target is not None:
            t=np.asarray(target,float)
            if (approach or t.shape!=(7,) or not np.isfinite(t).all()
                    or abs(np.linalg.norm(t[3:])-1.)>1e-5):
                raise ValueError("Expected a measured box pose in contact mode")
            centers,half=self.centers.copy(),self.half.copy()
            centers[-1]=t[:3]
            half[-1]=np.abs(Rotation.from_quat(np.roll(t[3:],-1)).as_matrix())@(BOX/2)
        d=self.s.d
        rot=d.geom_xmat[self.ids].reshape(-1,3,3)
        c=d.geom_xpos[self.ids]+np.einsum("ijk,ik->ij",rot,self.offset)
        h=np.einsum("ijk,ik->ij",abs(rot),self.radius)
        if not np.isfinite(c).all() or not np.isfinite(h).all():
            self.side_mm=self.rack_mm=-np.inf
            return "场地检查位姿无效"
        side=AISLE-abs(c[:,1])-h[:,1]
        for i in np.flatnonzero(side<SIDE_MARGIN):
            if i in self.mesh:
                y=self.mesh[i]@rot[i,1]+d.geom_xpos[self.ids[i],1]
                side[i]=AISLE-abs(y).max()
        self.side_mm=float(side.min()*1000)

        # Fast separating plane for ordinary entry samples in front of the rack.
        front=c[:,0]+h[:,0]
        dist=CELL_ORIGIN[0]-front.max()
        if approach:
            dist-=PROJECTION
        else:
            allowed=self.tools if target is None else self.pads
            dist=min(dist,centers[-1,0]-half[-1,0]-front[~allowed].max())
        if dist<RACK_MARGIN:
            delta=c[:,None]-centers
            gaps=(abs(delta)-h[:,None]-half).max(axis=2)
            if not approach:
                gaps[allowed,-1]=np.inf
            for i,j in np.argwhere(gaps<RACK_MARGIN):
                gaps[i,j]=_box_gap(delta[i,j],rot[i],self.radius[i],half[j])
            dist=gaps.min()
        self.rack_mm=float(dist*1000)
        if self.side_mm<1000*SIDE_MARGIN:
            return "通道余量不足"
        if self.rack_mm<1000*RACK_MARGIN:
            i,j=np.unravel_index(gaps.argmin(),gaps.shape)
            return f"货架余量不足 / {self.names[j]} / {self.s.m.geom(self.ids[i]).name}"
        return ""
