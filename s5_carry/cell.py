"""Nominal offline workcells. All values in metres. All payload primitives share ONE free joint."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation

from quest_s5_shelf.world import FIXTURES

BLUE = [.24,.44,.67]
WOOD = [.86,.39,.09]
GOLD = [1.,.74,.25]
FLOOR = [.83,.86,.9]


def box(name, center, size, color, rot=None):
    b = dict(name=name, center=list(center), size=list(size), color=list(color))
    if rot is not None:
        b['rotation'] = np.asarray(rot).tolist()
    return b


def yaw(deg):
    return Rotation.from_euler("z", deg, degrees=True).as_matrix()


@dataclass
class Cell:
    mode: str
    variant: int
    start: np.ndarray
    end: np.ndarray
    offset: np.ndarray
    angle: float
    fixtures: list
    parts: list
    marks: list
    deck: float
    mass: float
    approach: float
    rise: float

    @property
    def initial(self):
        return self.offset+self.start-[self.approach,0,0]


def task(mode='fixed', variant=0, bare=False):
    if mode in ("press","spread"):
        from .press import make_press
        return make_press(variant,mode)
    if mode=='squeeze' and variant in (0,1):
        from .squeeze import make_squeeze
        return make_squeeze(variant)
    if mode=='plain' and variant in (0,1):
        from .plain import make_plain
        return make_plain(variant)
    if mode not in ('fixed','long','shelf') or variant not in (0,1):
        raise ValueError('unknown workcell')
    s = 1-2*variant
    base = [box('floor',[.6,0,-.03],[4,4,.06],FLOOR)]
    angle=0.
    if mode=='shelf':
        # Same bay, box size, overhang and neighbours as shelf trial 01.
        base = [dict(b,center=(np.array(b['center'])+[.20,0,.02]).tolist())
                for b in FIXTURES if b['name']!='floor']+base
        start,end = [.89,-s*.11,1.], [.89,s*.11,1.]
        size = [.22,.18,.16]
        spacing, deck, mass, approach, rise = .136,.92,1.02,.111,.006
    elif mode=='fixed':
        # Layout 1 has two fully separated footprints.
        dy=.208 if variant else .074
        start,end = [.735,-s*dy,1.],[.829,s*dy,1.]
        size = [.16,.392,.16]
        spacing,deck,mass,approach,rise=.32,.92,.95,.09,.065
    else:
        start,end = [.72,-s*.074,1.],[.79,s*.074,1.]
        size = [.126,.72,.116]
        spacing,deck,mass,approach,rise=.46,.942,1.4,.085,.095
        angle=s*23.
    if mode!='shelf':
        base.append(box('rack_deck',[.818,0,deck-.022],[.61,1.04,.044],BLUE))
    # Pair of short horizontal tongues, explicitly part of the simulated
    # load. Standard tool geometry unchanged. X penetration of the pad
    # footprint along the flat is 40 mm, never through the back wall.
    parts=[box('body',[0.,0.,0.],size,WOOD)]
    offsets=[]
    dz=.022 if mode=='long' else 0.
    for i,d in enumerate((1,-1)):
        offsets.append([-size[0]/2-.006,d*spacing/2,dz])
        if not bare:
            parts.append(box('flange'+str(i),[-size[0]/2-.024,d*spacing/2,dz],
                             [.048,.038,.028],GOLD))
    # Painted corners of B. Display only, no physical effect.
    marks=[]
    for a in (-1,1):
        for b in (-1,1):
            for j in (0,1):
                dims=np.array([.014,.014,.0008])
                dims[j]=.054
                local=np.r_[(np.array(size[:2])*.5+.011-dims[:2]/2)*[a,b],0.]
                pos=yaw(angle)@local + [end[0],end[1],deck+.0005]
                marks.append(box('B',pos,dims,[.38,1.,.08],yaw(angle)))
    return Cell(mode,variant,np.array(start),np.array(end),np.array(offsets),angle,
                base,parts,marks,deck,mass,approach,rise)
