"""Offline only. Map two independent Quest samples to unconstrained TCP goals.

No robot interface or SDK. Numerical inputs and outputs are in the base frame
after TeleopCore, in metres and 3x3 rotation matrices. This is a reference
generator, not a way of commanding an arm.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from XRToolKit.VR_safe.src.vr_safe_teleop.vr_safe_teleop.teleop_core import TeleopCore
from XRToolKit.VR_safe.src.vr_safe_teleop.vr_safe_teleop.xrt_adapter import BUTTON_INDEX


class PairReference:
    """Clutch at the measured TCP. Losing either controller suspends both."""

    def __init__(self, independent=False):
        # Keep distinct hand sources. No smoothing in this mapping comparison.
        self.bridge = TeleopCore(smooth_alpha=1.)
        self.independent = independent
        self.anchors = [None, None]
        self.continuing = (False, False)
        self.wait_release = False
        self.stopped = False

    @property
    def active(self):
        return tuple(anchor is not None for anchor in self.anchors)

    def suspend(self):
        self.wait_release = True
        self.anchors = [None, None]
        self.continuing = (False, False)

    def update(self, left, right, measured_p, measured_r):
        frame = self.bridge.update(left, right)
        grips = [frame.joy_buttons[BUTTON_INDEX[b]] for b in ("LG", "RG")]
        self.stopped |= frame.estop_pressed  # stop this entire offline recording
        if (self.stopped or not all(frame.tracked.values()) or self.bridge.dual_arm_mode
                or "dual_arm_disabled" in frame.events or None in frame.targets.values()):
            self.suspend()
            return None
        if not any(grips):
            self.wait_release = False
        if self.wait_release or (not self.independent and not all(grips)):
            grips = [False, False]
        # A release/repress may occur between two WebXR requests.
        regrip = [h.get("regrip") is True for h in (left, right)]
        if not self.independent and any(regrip):
            regrip = [True, True]
        self.continuing = tuple(bool(grip and was and not reset)
                                for grip, was, reset in zip(grips, self.active, regrip))
        if not any(grips):
            self.anchors = [None, None]
            return None
        pos, wxyz = zip(*(frame.targets[k] for k in ("left", "right")))
        p = np.asarray(pos)
        r = Rotation.from_quat(np.roll(wxyz, -1, axis=1)).as_matrix()
        target_p, target_r = np.array(measured_p, float), np.array(measured_r, float)
        for i, grip in enumerate(grips):
            if not grip:
                self.anchors[i] = None
            elif not self.continuing[i]:
                self.anchors[i] = p[i], r[i], target_p[i].copy(), target_r[i].copy()
            else:
                ph, rh, pt, rt = self.anchors[i]
                target_p[i] = pt + (p[i] - ph)
                target_r[i] = r[i] @ rh.T @ rt
        return target_p, target_r
