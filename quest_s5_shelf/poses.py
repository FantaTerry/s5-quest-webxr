"""Nominal starting fixture for a simulation, not a detected box pose."""
import numpy as np

from quest_s5_lab.shelf_entry import candidate
from quest_s5_lab.supported_draw import tool_setup


def approach(angle=75., retreat=.060):
    """The leading pads approach the top and bottom of the right bay."""
    rotations, offsets = tool_setup(angle)
    nominal = np.array([[.598, -.110, 1.078], [.606, -.110, .883]])
    return nominal + offsets - [retreat, 0., 0.], rotations


def near(sim):
    """Start in free space. Neither fingers nor cargo are attached."""
    sim.reset()
    p, r = approach()
    q, reason = candidate(sim, p, r, sim.q)
    reason = reason or sim._check(q)
    if reason:
        raise ValueError(reason)
    sim._accept(q)
    return sim
