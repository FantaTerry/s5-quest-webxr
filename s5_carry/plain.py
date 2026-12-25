"""Bare rectangular strip with ends overhanging a simple central support.

No tongues, side handles, welds, support callbacks or special controllers.
The same stock PGI grippers and the common operator path are used throughout.
This is a nominal simulation fixture and load, not calibrated hardware.
"""
import numpy as np

from .cell import BLUE, FLOOR, WOOD, Cell, box, yaw


def make_plain(variant=0):
    """660 x 52 x 28 mm article, pinched vertically at both outer ends."""
    if variant not in (0, 1):
        raise ValueError("unknown plain fixture")
    sign = 1-2*variant
    start = np.array([.650, -.054*sign, 1.])
    end = np.array([.735, .054*sign, 1.])
    angle = 23.*sign
    height = .986
    fixtures = [
        box("floor", [.6, 0., -.03], [4., 4., .06], FLOOR),
        box("table", [.72, 0., .82], [.40, .96, .04], [.58, .64, .7]),
        box("rack_deck", [.72, 0., .913], [.40, .158, .146], BLUE),
    ]
    # Both 54 mm finger pads extend over the workpiece by 41 mm. The
    # lower fingers have to pass below the exposed ends before squeezing.
    offset = np.array([[.015, .25, 0.], [.015, -.25, 0.]])
    parts = [box("body", [0., 0., 0.], [.052, .66, .028], WOOD)]
    # Paint on the central support only, clipped inside its 158 mm width.
    marks = []
    rot = yaw(angle)
    for x, y, dx, dy in ((-.032, -.060*sign, .006, .12),
                         (.032, -.060*sign, .006, .12), (0., 0., .06, .005)):
        pos = rot @ [x, y, 0.] + [end[0], end[1], height+.0005]
        marks.append(box("B", pos, [dx, dy, .0008], [.08, .92, .57], rot))
    return Cell("plain", variant, start, end, offset, angle,
                fixtures, parts, marks, height, 1.24, .085, .085)


def plain_script(variant=0, method="direct", **kwargs):
    """Synthetic operator stream. The cell itself does not issue waypoints."""
    from .demo import script
    return script(make_plain(variant), method=method, **kwargs)
