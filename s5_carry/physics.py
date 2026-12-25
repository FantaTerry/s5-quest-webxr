"""Six-DOF payload and driven parallel grippers. No attachment or state reset on contact."""
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation

def vec(v):
    return " ".join(map(str,v))

def quat(r):
    return Rotation.from_matrix(r).as_quat(scalar_first=True)

def build(sim, cell, force=32., friction=.85, stiffness=6000., damping=9.):
    static, parts, tools, drives=[],[],[],[]
    for b in cell.fixtures:
        static.append(f'<geom name="{b["name"]}" pos="{vec(b["center"])}" size="{vec(np.array(b["size"])/2)}" contype="1" conaffinity="0"/>')
    for j,b in enumerate(cell.parts):
        mass=cell.mass-.02*(len(cell.parts)-1) if not j else .02
        geom=f'<geom name="{b["name"]}" pos="{vec(b["center"])}" size="{vec(np.array(b["size"])/2)}" mass="{mass}" contype="2" conaffinity="5"/>'
        if b["name"].startswith("wall"):
            sign=-1 if j==1 else 1
            geom=f'<body><joint name="compression{j}" type="slide" axis="0 {sign} 0" range="-.0004 .006" stiffness="{stiffness}" damping="{damping}"/>{geom}</body>'
        parts.append(geom)
    for i, ids in enumerate(sim.tool_boxes):
        chunks=[[],[],[]]
        for gid in ids:
            g=sim.s.m.geom(gid)
            d=sim.s.d
            name=g.name
            local=sim.r[i].T@(d.geom_xpos[gid]-sim.p[i])
            group=0
            if "_finger_" in name and cell.mode!="press":
                group=1 if "_finger_left_" in name else 2
                local[0]-=(3-2*group)*sim.gaps[i]*.0005
            r=sim.r[i].T@d.geom_xmat[gid].reshape(3,3)
            chunks[group].append(f'<geom name="{name}" pos="{vec(local)}" quat="{vec(quat(r))}" size="{vec(g.size)}" friction="{friction} .003 .0001" contype="4" conaffinity="0"/>')
        tools.append(f'<body name="tool{i}" pos="{vec(sim.p[i])}" quat="{vec(quat(sim.r[i]))}" gravcomp="1"><freejoint name="tool{i}"/><inertial mass="100" pos="0 0 0" diaginertia="2 2 2"/>')
        tools.extend(chunks[0])
        if cell.mode=="press":
            # Both fingers fixed at their measured initial opening. No
            # moving jaw joint or actuator can provide the squeezing force.
            tools.append('</body>')
            continue
        for k in (1,2):
            name=f"jaw{i}_{k}"
            tools.append(f'<body gravcomp="1"><joint name="{name}" type="slide" axis="{3-2*k} 0 0" range="0 .04" damping="66"/><inertial mass=".075" pos="0 0 0" diaginertia=".0001 .0001 .0001"/>')
            tools.extend(chunks[k])
            tools.append('</body>')
            drives.append(f'<position joint="{name}" kp="28000" forcerange="{-force} {force}"/>')
        tools.append('</body>')
    model=mj.MjModel.from_xml_string(f"""<mujoco>
        <option timestep=".001" integrator="implicitfast" cone="elliptic" impratio="60" iterations="40" tolerance="1e-9"/>
        <default><geom type="box" friction=".48 .003 .0001" solref=".004 1" solimp=".93 .98 .001"/></default>
        <worldbody>{''.join(static)}
          <body name="load" pos="{vec(cell.start)}"><freejoint name="load"/>{''.join(parts)}</body>
          {''.join(tools)}
        </worldbody><actuator>{''.join(drives)}</actuator></mujoco>""")
    if friction<.48:
        # The default combination takes the higher of the two coefficients.
        # For a slick-wall contrast specify the pair coefficient on the pad.
        for j in range(model.ngeom):
            if "_finger_" in model.geom(j).name:
                model.geom_priority[j]=1
    return model


class World:
    def __init__(self, sim, cell, **kwargs):
        self.cell=cell
        self.m=m=build(sim,cell,**kwargs)
        self.d=d=mj.MjData(m)
        self.fixed=cell.mode=='press'
        self.fd=[] if self.fixed else np.array([m.joint(f"jaw{i}_{k}").qposadr[0] for i in range(2) for k in (1,2)])
        joints=[m.joint(f"tool{i}") for i in range(2)]
        self.tool=np.concatenate([j.qposadr[0]+np.arange(7) for j in joints])
        self.vel=np.concatenate([j.dofadr[0]+np.arange(6) for j in joints])
        self.obj=[m.geom(b['name']).id for b in cell.parts]
        if not self.fixed:
            d.qpos[self.fd]=d.ctrl[:]=np.repeat(sim.gaps*.0005,2)
        self.peak=0.
        self.bad=set()
        self.still=0.
        self.kinds=[]
        for j in range(m.ngeom):
            name=m.geom(j).name
            self.kinds.append((name, int(name.startswith('right_')) if name.startswith(('left_','right_')) else -1,
                               '_finger_' in name and name.endswith('_2')))
        self.w=np.empty(6)
        mj.mj_forward(m,d)
        self.sense()

    def step(self, sim, gaps, dt):
        m,d=self.m,self.d
        count=max(1,round(dt/.001))
        m.opt.timestep=h=dt/count
        if not self.fixed:
            d.ctrl[:]=np.repeat(np.asarray(gaps)*.0005,2)
        dest=d.qpos.copy()
        dest[self.tool]=np.column_stack((sim.p,quat(sim.r))).ravel()
        v=np.empty(m.nv)
        mj.mj_differentiatePos(m,v,dt,d.qpos,dest)
        ref=d.qpos.copy()
        for _ in range(count):
            # Drive TCP only. Four slider coordinates and all six object
            # freedoms are integrated by the solver, even on a failed grasp.
            d.qpos[self.tool]=ref[self.tool]
            d.qvel[self.vel]=v[self.vel]
            mj.mj_step(m,d)
            self.sense()
            self.still=(self.still+h if self.support>self.cell.mass*8 and not self.normal.any()
                        and np.linalg.norm(d.qvel[:3])<.003 and np.linalg.norm(d.qvel[3:6])<.035 else 0.)
            mj.mj_integratePos(m,ref,v,h)
        d.qpos[self.tool]=dest[self.tool]
        d.qvel[self.vel]=v[self.vel]
        mj.mj_forward(m,d)
        self.sense()
        return sim.gaps.copy() if self.fixed else np.clip(d.qpos[self.fd].reshape(2,2).sum(1)*1000,0,80)

    def sense(self):
        self.support=0.
        self.normal=np.zeros(2)
        self.vert=np.zeros(2)
        self.tool_up=np.zeros(2)
        self.wrist=np.zeros((2,3))
        for j,c in enumerate(self.d.contact):
            self.peak=max(self.peak,-c.dist)
            if c.geom1 in self.obj:
                other,sign=c.geom2,-1.
            else:
                other,sign=c.geom1,1.
            name,i,pad=self.kinds[other]
            mj.mj_contactForce(self.m,self.d,j,self.w)
            f=sign*self.w[:3]@c.frame.reshape(3,3)
            # Ideal tared reaction at each tool, including non-pad contacts.
            # A real wrist transducer would also see inertial and tare errors.
            if i>=0:
                self.tool_up[i]+=f[2]
            if name=='rack_deck':
                self.support+=f[2]
            elif pad:
                self.normal[i]+=self.w[0]
                self.vert[i]+=f[2]
                self.wrist[i]+=f
            else:
                self.bad.add(name)

    def upward_reading(self, enabled=True):
        """Display convention: arm acting upward is positive. No load identity."""
        return np.round(self.tool_up,2).tolist() if enabled else [None,None]

    def props(self):
        return self.cell.fixtures+self.cell.marks+[
            dict(b, center=self.d.geom_xpos[g].tolist(),rotation=self.d.geom_xmat[g].reshape(3,3).tolist())
            for b,g in zip(self.cell.parts,self.obj)]

    def audit(self):
        d=self.d
        r=d.geom_xmat[self.obj[0]].reshape(3,3)
        half=self.m.geom_size[self.obj[0]]
        report=dict(p=d.qpos[:3].tolist(),R=r.tolist(),support_n=float(self.support),
                    normal_n=self.normal.tolist(),vertical_n=self.vert.tolist(),force_xyz=self.wrist.tolist(),
                    height_m=float(d.qpos[2]-abs(r[2])@half-self.cell.deck),
                    rear_m=float(d.qpos[0]+abs(r[0])@half),stable=bool(self.still>=.25),
                    max_penetration_m=float(self.peak),unexpected=sorted(self.bad),
                    velocity=d.qvel[:6].tolist())
        if self.cell.mode in ('press','spread'):
            report.update(compression_m=d.qpos[7:9].tolist(),
                          width_m=float(.241-d.qpos[7]-d.qpos[8]))
        return report
