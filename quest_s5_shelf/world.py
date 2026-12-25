"""Offline shelf dynamics. The robot supplies FK, never a payload target.

The two tools are prescribed moving obstacles, without arm drive dynamics.
The caller checks tools against the known rack. This solver handles only
contacts involving the free payload. Props are for the simulated sensors and
reference view. Audit data is privileged and belongs in offline logs only.
"""
import math
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from shelf_teleop.contact import DT, FLOOR, scene

FRONT = .625
_HANDS = ('left_', 'right_')


def _is_pad(name):
    return '_finger_' in name and name.endswith('_collision_2')


def _vec(values):
    return ' '.join(map(str, values))


def _triple(element, key):
    return np.fromstring(element.get(key), sep=' ')[:3]


def _rack():
    root = ET.fromstring(scene())
    root.remove(root.find('actuator'))
    world = root.find('worldbody')
    payload = world.find("body[@name='payload']")
    for body in world.findall('body'):
        if body is not payload:
            world.remove(body)
    # Static geometry uses the original rack coordinates translated to the
    # base frame. Its deck top remains at FLOOR. The original floor catches
    # falls at z=0. The payload's geom is local to its free body.
    for item in [*world.findall('geom'), payload]:
        item.set('pos', _vec(_triple(item, 'pos') + [FRONT, 0., 0.]))
    fixtures = []
    for g in world.findall('geom'):
        if g.get('type') != 'box' or any(k in g.attrib for k in
                ('quat', 'axisangle', 'euler', 'xyaxes', 'zaxis')):
            raise ValueError('Expected axis-aligned rack boxes')
        fixtures.append(dict(name=g.get('name'), center=_triple(g, 'pos').tolist(),
                             size=(2 * _triple(g, 'size')).tolist(),
                             color=_triple(g, 'rgba').tolist()))
    # Bit 1 is the rack. Bit 2 allows the payload to collide with tools.
    payload.find('geom').set('conaffinity', '3')
    return ET.tostring(root, encoding='unicode'), fixtures


_XML, FIXTURES = _rack()


def _model(source, ids):
    root = ET.fromstring(_XML)
    world = root.find('worldbody')
    for i in ids:
        g = source.geom(i)
        body = ET.SubElement(world, 'body', name=g.name, gravcomp='1')
        # Prescribed pose AND velocity are restored at every substep. Large
        # proxy inertia approximates a stiff moving surface in the contact
        # solve. These are not identified masses or measured grasp forces.
        ET.SubElement(body, 'freejoint')
        ET.SubElement(body, 'inertial', pos='0 0 0', mass='100', diaginertia='1 1 1')
        proxy = ET.SubElement(body, 'geom', name=g.name, type='box', size=_vec(g.size),
                              friction=_vec(g.friction), solref=_vec(g.solref),
                              solimp=_vec(g.solimp), contype='2', conaffinity='0')
        if _is_pad(g.name):
            # Uncalibrated compliance at the pad-box interface. The 05
            # kinematic collision settings are too stiff for two opposed
            # prescribed surfaces. Retain geometry and sliding friction.
            proxy.set('priority', '1')
            proxy.set('solref', '.020 1')
            proxy.set('solimp', '.5 .5 .001')
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


class World:
    def __init__(self, sim):
        self._ids = np.asarray(sim.tool_boxes, dtype=int).ravel()
        self.m = m = _model(sim.s.m, self._ids)
        self.d = d = mj.MjData(m)
        self._payload = m.geom('payload_box').id
        self._deck = m.geom('rack_deck').id
        # First free joint is the box. Only the following joints are driven.
        assert m.joint('payload_free').qposadr[0] == 0 and m.nq == 7 * (1 + len(self._ids))
        self._tools = d.qpos[7:].reshape(-1, 7)
        self._tools[:] = self._fk(sim)
        self._peak_mm = 0.
        self._stable_time = 0.
        self._unexpected = set()
        self._touched = set()
        self._peak_pad_n = np.zeros(2)
        self._wrench = np.empty(6)
        mj.mj_forward(m, d)
        self._record_contacts()

    def _fk(self, sim):
        d = sim.s.d
        rot = Rotation.from_matrix(d.geom_xmat[self._ids].reshape(-1, 3, 3))
        return np.column_stack((d.geom_xpos[self._ids], rot.as_quat(scalar_first=True)))

    def step(self, sim, dt):
        """Integrate one sample in seconds, including when the hands are idle."""
        if not math.isfinite(dt) or dt < 0:
            raise ValueError('Invalid shelf simulation interval')
        self._touched.clear()
        if dt == 0:
            return
        dt = min(.05, dt)
        m, d = self.m, self.d
        # A 20 ms sample taken as the difference of two monotonic timestamps
        # can exceed ten nominal steps by a fraction of a nanosecond.
        steps = max(1, math.ceil((dt - 1e-9) / DT))
        m.opt.timestep = h = dt / steps
        target = d.qpos.copy()
        target[7:] = self._fk(sim).ravel()
        velocity = np.empty(m.nv)
        # MuJoCo differentiates the quaternion along the short rotation.
        mj.mj_differentiatePos(m, velocity, dt, d.qpos, target)
        reference = d.qpos.copy()
        for _ in range(steps):
            d.qpos[7:] = reference[7:]
            d.qvel[6:] = velocity[6:]
            mj.mj_step(m, d)
            self._record_contacts(h)
            mj.mj_integratePos(m, reference, velocity, h)
        d.qpos[7:] = target[7:]
        d.qvel[6:] = velocity[6:]
        # Update transforms and contact forces at the accepted endpoint.
        mj.mj_forward(m, d)
        self._record_contacts()

    def props(self):
        g = self.m.geom(self._payload)
        return FIXTURES + [dict(name='payload', center=self.d.qpos[:3].tolist(),
                                size=(2 * g.size).tolist(), color=g.rgba[:3].tolist(),
                                rotation=self.d.geom_xmat[self._payload].reshape(3, 3).tolist())]

    def _other(self, contact):
        return contact.geom1 if contact.geom2 == self._payload else contact.geom2

    def _kind(self, other):
        if other == self._deck:
            return 'deck'
        name = self.m.geom(other).name
        if name == 'floor':
            return 'floor'
        if name.startswith(_HANDS):
            return 'pad' if _is_pad(name) else 'tool'
        return 'fixture'

    def _record_contacts(self, dt=0.):
        d = self.d
        only_deck = d.ncon > 0
        pad_n = [0., 0.]
        for i, c in enumerate(d.contact):
            self._peak_mm = max(self._peak_mm, -1000. * c.dist)
            other = self._other(c)
            name = self.m.geom(other).name
            self._touched.add(name)
            only_deck &= other == self._deck and abs(c.frame[2]) > .95
            if _is_pad(name):
                mj.mj_contactForce(self.m, d, i, self._wrench)
                pad_n[int(name.startswith('right_'))] += self._wrench[0]
            elif other != self._deck:
                self._unexpected.add(name)
        np.maximum(self._peak_pad_n, pad_n, out=self._peak_pad_n)
        # A box wedged against another body or held down by a tool cannot
        # count as resting independently. Require a continuous quiet interval.
        quiet = (only_deck and np.linalg.norm(d.qvel[:3]) < .003
                 and np.linalg.norm(d.qvel[3:6]) < .05)
        self._stable_time = self._stable_time + dt if quiet else 0.

    def _contacts(self):
        contacts = []
        support = 0.
        wrench = np.empty(6)
        for i, c in enumerate(self.d.contact):
            other = self._other(c)
            mj.mj_contactForce(self.m, self.d, i, wrench)
            # Positive z is the upward force on the box, irrespective of pair order.
            sign = 1. if c.geom2 == self._payload else -1.
            fz = float(sign * c.frame.reshape(3, 3)[:, 2] @ wrench[:3])
            if other == self._deck and abs(c.frame[2]) > .95:
                support += fz
            contacts.append(dict(other=self.m.geom(other).name, kind=self._kind(other),
                                 penetration_mm=max(0., -1000. * c.dist),
                                 normal_n=float(wrench[0]), vertical_n=fz))
        return contacts, support

    def audit(self):
        """Current physical evidence plus a history of transient violations."""
        d = self.d
        contacts, support = self._contacts()
        rotation = d.geom_xmat[self._payload].reshape(3, 3)
        rear = d.qpos[0] + abs(rotation[0]) @ self.m.geom_size[self._payload]
        unexpected = {c['other'] for c in contacts if c['kind'] not in ('deck', 'pad')}
        return dict(time_s=d.time, box_m=d.qpos[:3].tolist(), rotation=rotation.tolist(),
                    velocity_m_s=d.qvel[:3].tolist(), omega_rad_s=d.qvel[3:6].tolist(),
                    contacts=contacts, touched=sorted(self._touched), support_n=support,
                    stable=bool(self._stable_time >= .1 and support > 8.),
                    penetration_mm=max((c['penetration_mm'] for c in contacts), default=0.),
                    peak_penetration_mm=self._peak_mm, unexpected=sorted(unexpected),
                    peak_pad_normal_n=self._peak_pad_n.tolist(),
                    unexpected_ever=sorted(self._unexpected), off_shelf=bool(rear < FRONT),
                    dropped=bool(d.qpos[2] < FLOOR))
