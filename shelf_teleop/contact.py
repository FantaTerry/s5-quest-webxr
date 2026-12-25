"""Offline two-bin pick-and-place contact cell for the stock dual PGI wrists.

Metres, seconds and newtons. World +X points into the shelf, +Y to the
operator's left. Cartesian wrists stand in for arm dynamics. Only the eight
wrist motors are actuated. The payload is a free joint throughout the task.
"""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from sim_safety_demo_dense.contact_trial import Configuration, geom, vector
from sim_safety_demo_stock.stock_contact import (
    Cell, DT, FLOOR, HALF, REINSERT_ANGLE, build_xml, smooth,
)


def scene(side_gap=.010, top_gap=.012, projection=.045, pitch=.220, source=-.110):
    """Two side-by-side bays with solid neighbors and a physical divider."""
    case = Configuration(side_gap, top_gap, projection)
    root = ET.fromstring(build_xml(case))
    world = root.find("worldbody")
    world.find("body[@name='payload']").set(
        "pos", vector((HALF[0] - projection, source, FLOOR + HALF[2])))
    mid = source + .5 * pitch
    divider = .5 * abs(pitch) - HALF[1] - side_gap
    if divider <= 0 or side_gap <= 0 or top_gap <= 0:
        raise ValueError("Check shelf pitch and gaps")
    for g in list(world.findall("geom")):
        name = g.get("name")
        if name.startswith("rack_post_"):
            world.remove(g)
        elif name.startswith("rack_"):
            pos = np.fromstring(g.get("pos"), sep=' ')
            size = np.fromstring(g.get("size"), sep=' ')
            pos[1], size[1] = mid, abs(pitch)/2 + 3*HALF[1] + side_gap
            g.set("pos", vector(pos))
            g.set("size", vector(size))
        elif name.startswith("neighbor_"):
            sign = 1 if name.endswith("_left") else -1
            y = mid + sign * (abs(pitch)/2 + 2*HALF[1] + side_gap)
            g.set("pos", vector((HALF[0], y, FLOOR+HALF[2])))
    half_height = HALF[2] + .5*top_gap
    geom(world, "rack_divider", (.147, mid, FLOOR + half_height),
         (.147, divider, half_height), (.33, .42, .62, 1.))
    return ET.tostring(root, encoding="unicode")


class Plant(Cell):
    """One 20 ms command per step. Tips are desired work-face positions.

    The upper wrist presses the top, the lower wrist supports the underside.
    Both stay force-regulated during shallow motion. The lower wrist changes
    to position control in flight, where the upper force loop compensates for
    measured pitch. Release means unloading these contacts.
    """

    def __init__(self, side_gap=.010, top_gap=.012, projection=.045,
                 pitch=.220, source=-.110):
        self.source = source
        self.goal = source + pitch
        self.pitch = pitch
        self.xml = scene(side_gap, top_gap, projection, pitch, source)
        super().__init__(Configuration(side_gap, top_gap, projection), self.xml)
        self.force = np.zeros(2)  # filtered vertical pad loads, both positive
        self.support = 0.
        self.phase = 'approach'
        self.message = ''
        self.failure = ''
        self.success = False
        self.aim = self._level(-projection, source, opened=True)
        self.tips = self.aim.copy()
        self.tips[:, 0] -= .060
        self.lift = self.angle = 0.
        self._stage = ''
        self._events = []
        self._elapsed = self._stable = 0.
        self._from = self.tips.copy()
        self._from_angle = 0.
        self._dz = np.zeros(2)
        self._press = 0.
        self._load = np.zeros(6)
        self._ready = 0
        self._payload_dof = self.m.joint("payload_free").dofadr[0]
        self._center = source
        self._ahead = -projection - .060
        self._stage_anchor = self.tips.copy()
        self._contact_loss = 0.
        self.min_clear_z = np.inf
        self.carried = False
        self.max_tilt = 0.
        self.peak = np.zeros(2)
        self._horizontal = self.targets(0., 0., 0., 0.)
        self._angled = self.targets(0., 0., 0., 0., REINSERT_ANGLE)
        self.d.qpos[self.qindices] = self._target()
        mj.mj_forward(self.m, self.d)
        self._state_size = mj.mj_stateSize(self.m, mj.mjtState.mjSTATE_INTEGRATION)

    @staticmethod
    def _level(front, y, opened=False):
        return np.array([[front+.018, y, FLOOR+2*HALF[2]+(.008 if opened else 0.)],
                         [front+.026, y, FLOOR-(.007 if opened else 0.)]])

    @property
    def box(self):
        return self.d.qpos[self.payload_q:self.payload_q+7].copy()

    @property
    def auto(self):
        return self.phase in ('clamp', 'exchange', 'land', 'release')

    @property
    def front(self):
        return self.d.qpos[self.payload_q] - HALF[0]

    def _target(self):
        if self.angle == 0.:
            b = self._horizontal
        elif self.angle == REINSERT_ANGLE:
            b = self._angled
        else:
            b = self.targets(0., 0., 0., 0., self.angle)
        q = b.copy()
        q[:, :3] += self.tips
        q[0, 2] -= self._dz[0]
        q[1, 2] += self._dz[1]
        return q

    _variables = ('phase', 'message', 'failure', 'success', 'lift', 'angle', 'support',
                  'force', 'tips', '_stage', '_events', '_elapsed', '_stable', '_from',
                  '_from_angle', '_dz', '_press', '_center', '_ahead', '_ready',
                  '_stage_anchor', '_contact_loss', 'min_clear_z',
                  'carried', 'max_tilt', 'peak')

    def save(self):
        vec = np.empty(self._state_size)
        mj.mj_getState(self.m, self.d, vec, mj.mjtState.mjSTATE_INTEGRATION)
        return vec, {k: v.copy() if isinstance(v, (np.ndarray, list)) else v
                     for k in self._variables for v in (getattr(self, k),)}

    def restore(self, saved):
        vec, state = saved
        for k, v in state.items():
            setattr(self, k, v.copy() if isinstance(v, (np.ndarray, list)) else v)
        mj.mj_setState(self.m, self.d, vec, mj.mjtState.mjSTATE_INTEGRATION)
        mj.mj_forward(self.m, self.d)

    def evidence(self):
        """Retain Cell's diagnostic API while using a separate wrench buffer."""
        readings, self.force = self.force, self._load
        try:
            return super().evidence()
        finally:
            self.force = readings

    def _sensors(self):
        upper = lower = deck = 0.
        for i, c in enumerate(self.d.contact):
            if c.dist > 0.:
                continue
            a, b = int(c.geom1), int(c.geom2)
            if a != self.payload and b != self.payload:
                self.failure = '意外接触 ' + self.names[a] + ' / ' + self.names[b]
                return
            obj = b if a == self.payload else a
            mj.mj_contactForce(self.m, self.d, i, self._load)
            fz = (1 if b == self.payload else -1) * (
                c.frame[2]*self._load[0]+c.frame[5]*self._load[1]+c.frame[8]*self._load[2])
            if obj == self.shelf and abs(c.frame[2]) > .95:
                deck += fz
            elif obj in self.fingers[0]:
                upper -= fz
            elif obj in self.fingers[1]:
                lower += fz
            else:
                self.failure = '箱体碰到 ' + self.names[obj]
                return
        self.support += .12*(deck-self.support)
        self.force[0] += .12*(max(0., upper)-self.force[0])
        self.force[1] += .12*(max(0., lower)-self.force[1])
        np.maximum(self.peak, (upper, lower), out=self.peak)
        if max(upper, lower) > 35.:
            self.failure = '接触力异常'

    def _schedule(self, phase, steps):
        self.phase = phase
        self._ready = 0
        self._events = list(steps)
        self._next()

    def _next(self):
        self._elapsed = self._stable = 0.
        self._from = self.tips.copy()
        self._from_angle = self.angle
        if self._stage == 'settle':
            # A press is a request to transfer support, never evidence of
            # readiness. Recheck after the servo has stopped pulling.
            x, y = self.front, self.box[1]
            if self.phase == 'release':
                valid = abs(x + self.case.projection) <= .005 and abs(y - self.goal) <= .005
                rollback = 'seat'
            else:
                bay = self.source if self.phase == 'exchange' else self.goal
                valid = (-.1051 <= x <= -.0999 and
                         abs(y-bay) <= min(.0051, self.case.side_gap-.002))
                rollback = 'draw' if self.phase == 'exchange' else 'carry'
            if not valid:
                self._stage, self._events, self.phase = '', [], rollback
                self._center = self.source if rollback == 'draw' else self.goal
                self.message = '停稳后位置有偏差，重新对齐再确认'
                return
            self._center, self._ahead = y, x
        if self._events:
            self._stage = self._events.pop(0)
            return

        self._stage = ''
        self.phase = {'clamp':'draw', 'exchange':'carry',
                      'land':'seat', 'release':'exit'}[self.phase]
        self._contact_loss = 0.
        self._stage_anchor = self.tips.copy()
        if self.phase == 'carry':
            self.lift = 0.

    def _start_exchange(self, land):
        if land:
            self._schedule('land', ('settle','land','lower','retract','unpitch','grip'))
        else:
            self._schedule('exchange', ('settle','unload','pitch','insert','touch','lift'))

    def _free(self, delta, trig):
        opening = self.phase == 'approach'
        goal = self.aim if opening else self._stage_anchor
        old = self.tips.copy()
        gap = self.case.side_gap
        margin = np.array([.004, min(gap-.001, .006), .004])
        self.tips[:] = np.clip(self.tips+delta, goal-[.105,.026,.005], goal+[.0035,.026,.010])
        self.tips[:,2] = np.clip(self.tips[:,2], goal[:,2]-[.005,.025], goal[:,2]+[.025,.004])
        if opening:
            aligned = np.all(np.abs(self.tips-goal) <= margin+1e-9)
            self._ready = self._ready + 1 if min(trig) >= .75 and aligned else 0
            if self._ready >= 5:
                self._center = self.source
                self._ahead = -self.case.projection
                self._schedule('clamp', ('align','grip'))
            elif self._ready:
                self.message = '保持双扳机压合'
            elif max(trig) >= .75:
                self.message = ('需要双侧扳机共同压合' if aligned
                                else '先把两侧指尖对准箱沿，再同时扣紧')
        if not self.message and np.max(np.abs(self.tips-old-delta)) > 1e-7:
            self.message = '已到进场边界'

    def _loaded(self, delta, trig, action):
        carry = self.phase == 'carry'
        pos = self.box[:3]
        wanted = -self.case.projection
        front = self.front
        if action and self.phase in ('draw','carry'):
            bay = self.goal if carry else self.source
            if not -.105 <= front <= -.100:
                self.message = '箱前沿应探出 100–105 mm'
            elif abs(pos[1]-bay) > min(.005, self.case.side_gap-.002):
                self.message = '请先对准货格中线'
            elif carry and self.lift > .0005:
                self.message = '请先降至运输基准高度'
            else:
                self._start_exchange(carry)
                return

        release = self.phase == 'seat' and max(trig) < .15
        ready = (release and self.carried and self.support > 1. and
                 abs(front-wanted) <= .005 and abs(pos[1]-self.goal) <= .005)
        self._ready = self._ready+1 if ready else 0
        if self._ready:
            self.message = '等待双侧卸压'
            if self._ready >= 5:
                self._schedule('release', ('settle','open'))
            return
        if release:
            self.message = '先推到目标深度并对中，再松开双扳机'

        # Workspace limits are in tip coordinates, with no reference windup.
        anchor = self._stage_anchor
        old = self.tips
        trial = old + delta
        gap = max(.003, self.case.side_gap-.004)
        if carry:
            shift = np.array([.018, .082])
            lane = min((self.source, self.goal), key=lambda y: abs(pos[1]-y))
            outside = front <= -.240 and max(old[:,0]-shift) <= -.240
            if outside:
                lo = min(self.source,self.goal)-.018
                hi = max(self.source,self.goal)+.018
            else:
                lo, hi = lane-gap, lane+gap
            trial[:,2] = np.clip(trial[:,2], anchor[:,2], anchor[:,2]+(.045 if outside else 0.))
            aligned = (abs(pos[1]-lane) <= gap + 1e-8 and
                       max(abs(trial[:,1]-lane)) <= gap + 1e-8)
            level = max(trial[:,2]-anchor[:,2]) <= .0005 and self.lift <= .0005
            out, back = -.271, -.097 if aligned and level else -.242
        else:
            shift = np.array([.018,.026])
            lo, hi = self._center-gap, self._center+gap
            # Keep nominal COM on the shelf until transfer is confirmed.
            out, back = -.108, wanted+.004
            trial[:,2] = anchor[:,2]

        trial[:,1] = np.clip(trial[:,1], lo, hi)
        trial[:,0] = np.clip(trial[:,0], out+shift, back+shift)
        trial = np.clip(trial, np.minimum(old, old+delta), np.maximum(old, old+delta))

        # Bound separation *without* towing a released controller. If a bound is
        # active, the closest pair must lie on it AND within each requested step.
        limits = (.002, .003, .001)
        limited = False
        for axis, bound in enumerate(limits):
            diff = (trial[0,axis]-anchor[0,axis]) - (trial[1,axis]-anchor[1,axis])
            if abs(diff) <= bound + 1e-12:
                continue
            limited = True
            offset = anchor[0,axis]-anchor[1,axis] + np.copysign(bound,diff)
            x, y = trial[:,axis]
            a, b = old[:,axis]
            low = max(min(a,x), min(b,y)+offset)
            high = min(max(a,x), max(b,y)+offset)
            first = max(low,min(high,(x+y+offset)/2))
            trial[:,axis] = [first, first-offset]

        error = np.max(np.abs(trial-old-delta), axis=0)
        self.tips = trial
        self.lift = float((trial[:,2]-anchor[:,2]).mean()) if carry else 0.
        if not self.message and max(error) > .00001:
            if limited:
                self.message = '双手偏差接近限值，请另一手跟上'
            elif not carry and error[2] > .00001:
                self.message = '层板承重，夹爪高度由压力控制'
            elif carry and not outside and max(error[1:]) > .00001:
                self.message = '箱尾出架后再升降和横移'
            elif carry and back < -.2 and error[0] > .00001:
                self.message = '回到基准高度并对中后推入'
            elif carry and error[2] > .00001:
                self.message = '已达升降边界'
            else:
                self.message = '已达货格边界，请查看箱体位置'
        if min(trig) < .15 and not self.message:
            self.message = '仍在承重，保持托力'

    def _ramp(self):
        stage = self._stage
        a = self._ahead
        target = self._level(a, self._center)
        angle = 0.
        if stage == 'settle':
            return
        if stage in ('align','open'):
            target = self._level(a, self._center, True)
        elif stage in ('unload','pitch','insert','lower','retract','unpitch'):
            target[1,2] -= .009
        if stage in ('pitch','insert','touch','lift','land','lower','retract'):
            angle = REINSERT_ANGLE
        if stage in ('insert','touch','lift','land','lower'):
            target[1,0] = a+.082
        if stage == 'lift':
            target[:,2] += [.0055,.0139]
        elif stage in ('touch','land'):
            target[1,2] += .0015
        ramp = self._times[stage]
        u = smooth(self._elapsed/ramp)
        self.tips[:] = self._from*(1-u)+target*u
        self.angle = self._from_angle*(1-u)+angle*u

    _times = {'align':.2, 'open':.5,'grip':.6,'settle':.22,'unload':.45,'pitch':.55,
              'insert':.64,'touch':.62,'lift':.85,'land':.74,'lower':.42,
              'retract':.64,'unpitch':.55}

    def _check(self):
        stage = self._stage
        corners = self.corners(self.box)
        z = corners[:,2].min()-FLOOR
        self.max_tilt = max(self.max_tilt, np.degrees(2*np.arcsin(min(1., np.linalg.norm(self.box[4:6])))))
        if z < -.005 or abs(self.box[3]) < .997:
            self.failure = self.failure or '箱体偏转或下坠'
        if self.phase == 'carry':
            self.min_clear_z = min(self.min_clear_z, z)
            if corners[:,0].max() < -.010:
                self.carried = True
        if self.phase in ('draw','seat','carry'):
            lost = self.force[0] < 1. or self.force[1] < 2.
            if self.phase == 'carry':
                lost = lost or (self.support > 1. or z < .0003)
            self._contact_loss = self._contact_loss+.02 if lost else 0.
            if self._contact_loss > .10:
                self.failure = self.failure or '持箱接触丢失'
        if self.phase == 'exit':
            done = (self.carried and self.support > 8. and self.force.max() < .2
                    and abs(self.front+self.case.projection) < .007
                    and abs(self.box[1]-self.goal)<.006 and abs(z)<.001
                    and np.linalg.norm(self.d.qvel[self._payload_dof:self._payload_dof+3]) < .003
                    and abs(self.box[3]) >= .99984  # rotation below ~2 degrees
                    and self.tips[:,0].max() <= -self.case.projection-.025
                    and self.d.xpos[self.mounts,0].max()+.16 < self.front-.015)
            self._stable = self._stable+.02 if done else 0.
            if self._stable >= .1:
                self.success = True
                self.phase = 'done'
        if not stage or self.failure:
            return
        ok = self._elapsed+1e-9 >= self._times[stage]
        if stage == 'settle':
            ok &= np.linalg.norm(self.d.qvel[self._payload_dof:self._payload_dof+3]) < .004
        elif stage in ('unload','lower','pitch','insert','retract','unpitch'):
            ok &= self.force[1] < .5 and self.support > 6.
        elif stage == 'grip':
            ok &= self.force[0] > 2. and self.force[1] > 4. and self.support > 1.
        elif stage == 'open':
            ok &= self.support > 8. and self.force.max() < .2
        elif stage == 'touch':
            ok &= self.force[1] > .6 and self.force[0] > 1.
        elif stage == 'lift':
            ok &= z > .001 and self.support < .4 and self.force[1] > 8.
        elif stage == 'land':
            ok &= self.support > 7.
        self._stable = self._stable+.02 if ok else 0.
        if self._stable >= .04:
            self._next()
        elif self._elapsed > self._times[stage]+1.:
            self.failure = '换托超时 ' + stage

    def _substep(self):
        stage = self._stage
        lift = self.phase == 'carry' or stage in ('touch','lift','land')
        load = self.phase in ('draw','seat') or stage in ('grip','settle')
        if stage == 'settle' and self.phase == 'land':
            lift, load = True, False
        upper, lower = None, None
        if lift:
            q = self.d.qpos[self.payload_q+3:self.payload_q+7]
            tilt = 2*(q[0]*q[2]-q[1]*q[3])
            upper = np.clip(5.+75*tilt,2.,10.)
        elif load:
            upper, lower = 3.+2.5*self._press, 6.+4*self._press
        elif stage in ('unload','pitch','insert','lower','retract','unpitch'):
            upper = .5
        for i, target in enumerate((upper,lower)):
            if target is None:
                self._dz[i] *= .97
            else:
                self._dz[i] = np.clip(self._dz[i]+DT*.009*(target-self.force[i]), -.006, .016)
        self.drive(self._target())
        mj.mj_step(self.m, self.d)
        self._sensors()

    def step(self, delta, trigger, action=False):
        if self.failure or self.success:
            return
        delta = np.asarray(delta, dtype=float)
        trigger = np.asarray(trigger, dtype=float)
        if (delta.shape != (2,3) or trigger.shape != (2,) or
                not np.isfinite(delta).all() or not np.isfinite(trigger).all() or
                np.max(np.abs(trigger)) > 1. or np.min(trigger) < 0.):
            raise ValueError("Expected two finite hand vectors and two pressures in [0, 1]")
        delta = np.clip(delta, -.0014, .0014)
        self.message = ''
        self._press += np.clip(max(.6, float(min(trigger)))-self._press, -.04, .04)
        if self.phase in ('approach','exit'):
            self._free(delta,trigger)
        elif not self.auto:
            self._loaded(delta,trigger,action)
        if self.auto:
            self._elapsed += .02
            self._ramp()
        for _ in range(round(.02 / DT)):
            self._substep()
            if self.failure:
                break
        # mj_step reports the contact forces just integrated. Bring all
        # body transforms forward to the accepted state for the arm IK.
        mj.mj_kinematics(self.m, self.d)
        self._check()
