"""Opposed expansion against a plain box, simulation only.

The ordinary grippers descend OUTSIDE the side walls while narrowed.
Opening the two rails presses the *outer* face of one finger per gripper
against each wall. The existing model assigns the same friction to every
face and allows independent jaw sliders. Neither property is confirmed on
the physical tool. This is a conditional example, not a hardware recipe.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from .cell import BLUE, FLOOR, WOOD, Cell, box, yaw

# TCP local X is the opening axis, Z points toward the fingertips.
DOWN = np.array([[[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]]] * 2)


class SqueezeCell(Cell):
    @property
    def initial(self):
        # The operator begins with each tip 57 mm above the lid.
        return self.start + self.offset + [0., 0., self.approach]


def make_squeeze(variant=0):
    """Same body size and mass as fixed. No flanges. Different worktable."""
    if variant not in (0, 1):
        raise ValueError("unknown squeeze workcell")
    sign = 1-2*variant
    a = np.array([.54, -.215*sign, .90])
    b = np.array([.59, .215*sign, .90])
    angle = 15.*sign
    deck = .82
    fixtures = [box("floor", [.6, 0., -.03], [4., 4., .06], FLOOR),
                box("rack_deck", [.65, 0., deck-.022], [.59, 1.05, .044], BLUE)]
    parts = [box("body", [0., 0., 0.], [.16, .392, .16], WOOD)]
    rot = yaw(angle)
    marks = []
    for i in (-1, 1):
        for j in (-1, 1):
            for axis in (0, 1):
                dim = np.array([.012, .012, .0008])
                dim[axis] = .05
                local = np.r_[(np.array([.080, .196]) + .012 - dim[:2]/2)*[i,j], 0.]
                marks.append(box("B", rot@local + [b[0], b[1], deck+.0005],
                                 dim, [.38, 1., .08], rot))
    # Box half-width 196 mm + 14 mm finger thickness + nominal 30 mm rail.
    offset = np.array([[0., .240, .042], [0., -.240, .042]])
    return SqueezeCell("squeeze", variant, a, b, offset, angle,
                       fixtures, parts, marks, deck, .95, .095, .065)


def squeeze_script(c, method="direct", error=0., gap=66., single=False, *,
                   span_error_mm=0., soften=True, landing="standard"):
    """Nominal synthetic hand signals via the usual left/right controller path.

    Width means *requested opening*, so increasing it applies pressure.
    error adds opposing vertical offsets in mm, span_error_mm moves both
    hands outwards relative to nominal. No live object data is read.
    """
    from .trial import SIDES, XR
    if method not in ("direct", "A", "B", "C"):
        raise ValueError("Unknown controller")
    if landing not in ("standard", "late", "dwell"):
        raise ValueError("Unknown comparison")
    above = np.array([0., 0., c.approach])
    up = np.array([0., 0., c.rise])
    a, b, angle = c.start, c.end, c.angle
    # Reduce expansion during the last 13 mm of descent. The 0.6 mm
    # nominal height offset is a simulation adjustment for observed slip.
    final = b + [0., 0., .0006 if soften else 0.]
    plan = [
        ("ready", a+above, 0., 80., .32),
        ("narrow", a+above, 0., 14., .85),
        ("approach", a, 0., 14., 1.35),
        ("squeeze", a, 0., gap, .9),
        ("lift", a+up, 0., gap, 1.2),
        ("transfer", b+up, angle, gap, 4.6),
        ("lower", b+[0., 0., .013], angle, gap, 1.2),
        ("settle", final, angle, min(gap, 60.5) if soften else gap, .92),
        ("release", final, angle, 14., .82),
        ("retract", b+above, angle, 14., 1.4),
        ("open", b+above, angle, 80., .8),
        ("rest", b+above, angle, 80., .6),
    ]
    if landing != "standard":
        # Optional offline comparison only. The added dwell permits a
        # viscoelastic contact model to settle, without querying the deck
        # or reading article height. Its measured load transfer is checked
        # separately and is not guaranteed by timing the release.
        level = b + [0., 0., .0008]
        plan[7:9] = [
            ("settle", level, angle, gap, 1.2),
            *(([("settle", level, angle, gap, 1.4)]) if landing == "dwell" else []),
            ("settle", level, angle, min(gap, 58.), .7),
            ("release", level, angle, 14., .82),
        ]
    last = plan[0]
    for label, center, deg, width, duration in plan:
        n = round(duration/.02)
        for j in range(1, n+1):
            u = j/n
            u = u*u*(3.-2.*u)
            p = last[1] + (center-last[1])*u
            rot = yaw(last[2] + (deg-last[2])*u)
            opening = last[3] + (width-last[3])*u
            q = Rotation.from_matrix(XR.T @ rot @ XR).as_quat().tolist()
            ramp = 0. if label in ("ready", "narrow") else u if label=="approach" else 1.
            raw = {}
            for i, side in enumerate(SIDES):
                bias = np.array([0., span_error_mm, error]) * (.001*ramp*(1-2*i))
                move = p + rot@(c.offset[i]+bias) - c.initial[i]
                if method in ("B","C"):
                    # The leader commands translation of the wrist midpoint.
                    # Do not count the wrist's rotational lever arm twice.
                    move = p + rot@c.offset.mean(0) - c.initial.mean(0) + bias
                pose = ([-.2+.4*i, 1.2, -.4] + XR.T@move).tolist() + q
                enabled = label != "rest" and (label != "ready" or j>5)
                # Leave the opposite hand parked for the one-arm control.
                enabled = enabled and not (single and i == 1)
                trigger = 0. if opening>=80. or not enabled else .03+.94*(1.-opening/80.)
                raw[side] = dict(pose=pose, grip=float(enabled), trigger=float(trigger))
            yield label, raw
        last = label, center, deg, width, duration
