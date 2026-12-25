"""Interactive, unloaded kinematic preview. Never drives hardware or steps dynamics.

All public poses use metres and base-frame rotation matrices, left before right.
One call to step advances one display sample. Stop calling on clutch release.
"""
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .pair import CASES, FRAMES, LIMIT_MM, calibrate, pose
from .routes import GAP, Scene, ToolGaps


STEP_M = .005
STEP_RAD = np.deg2rad(2.)
JOINT_STEP = np.deg2rad(5.)
JAW_DEADZONE = .03  # symmetric trigger endpoints, fraction of full travel
JAW_RATE, JAW_STEP = 180., 5.   # mm/s, max mm per sample
PAIRS = (slice(0, 6), slice(6, 12))
SIDES = ("left","right")
PARTS = {"Link_00":"底座", "wrist_camera_bracket":"相机架", "wrist_camera_link":"腕相机",
         "gripper_adapter":"爪座", "gripper_body":"夹爪", "finger_left":"夹指", "finger_right":"夹指",
         "top_camera_link":"顶相机", "sensor_stem":"传感器支架", "control_cabinet":"电柜",
         "main_tower":"立柱", "load_deck":"平台", "amr_shell":"机身", "amr_lower_bumper":"底盘"}


def _part(name):
    """Keep the side separate so a self-contact need not repeat it twice."""
    for i, key in enumerate(SIDES):
        if name.startswith(key+"_"):
            leaf = name[len(key)+1:]
            if leaf.startswith("Link_0") and leaf!="Link_00":
                return i, leaf[-1]+"轴"
            return i, PARTS.get(leaf,"工具")
    return None, PARTS.get(name,"机身")


def shared_y(request, low, high):
    """Closest separation, then closest midpoint inside a bounded Y rectangle.

    Write the signed left and right Y as c+g/2 and c-g/2. Eliminate c to
    get the admissible interval for g. Requests may be asymmetric or reversed.
    """
    left, right = request
    c = (left+right)/2
    lo = max(c-LIMIT_MM/1000, low.mean())
    hi = min(c+LIMIT_MM/1000, high.mean())
    if lo > hi+1e-10:
        return None
    g_min = max(low[0]-high[1], 2*(low[0]-hi), 2*(lo-high[1]))
    g_max = min(high[0]-low[1], 2*(high[0]-lo), 2*(hi-low[1]))
    half = np.clip(left-right, g_min, g_max)/2
    mid = np.clip(c, max(lo, low[0]-half, low[1]+half),
                 min(hi, high[0]-half, high[1]+half))
    return np.array([mid+half, mid-half])


class Sim:
    def __init__(self):
        self.s = Scene()
        self.tables, limits = calibrate(self.s)
        a, b = (v["stop_abs_y_mm"] for v in limits)
        # Outer bounds denote the extent of this calibrated demonstration only.
        self.low = np.array([a, -max(self.tables[1])])/1000
        self.high = np.array([max(self.tables[0]), -b])/1000
        # Opposing fingers of one gripper share a rail. A 10 mm clearance
        # between them would preclude closure. Keep penetration checks.
        self.finger_pairs = {
            frozenset((self.s.m.geom(f"{side}_finger_left_collision_{i}").id,
                       self.s.m.geom(f"{side}_finger_right_collision_{j}").id))
            for side in ("left","right") for i in range(3) for j in range(3)}
        self.fingers = [[self.s.d.joint(f"{side}_finger_{finger}_joint").qpos
                         for finger in ("left","right")] for side in ("left","right")]
        m = self.s.m
        self.links = [[m.body(f"{side}_Link_0{i}").id for i in range(7)] for side in SIDES]
        # Same row-major order as ToolGaps, used to identify its limiting box pair.
        self.tool_boxes = [[i for i in range(m.ngeom) if m.geom_group[i]==3 and
                            m.geom_type[i]==mj.mjtGeom.mjGEOM_BOX and m.geom(i).name.startswith(side+"_")]
                           for side in SIDES]
        self.reset()

    def reset(self, case="center"):
        self.set_gaps([80.,80.])
        self.wanted = self.gaps.copy()
        q = pose(self.s, self.tables, CASES[case])
        reason = self._check(q)
        if reason:
            raise RuntimeError(reason)
        self._accept(q)

    def set_gaps(self, mm):
        mm = np.asarray(mm, dtype=float)
        if mm.shape != (2,) or not np.isfinite(mm).all() or np.any(mm<0) or np.any(mm>80):
            raise ValueError("Invalid finger opening")
        self.gaps = mm.copy()
        for gap, fingers in zip(mm, self.fingers):
            for finger in fingers:
                finger[0] = gap*.0005

    def jaws(self, values, dt, active, closed=0.):
        """Map triggers only on engaged sides. A scalar enables/disables both."""
        self.diagnostic = {}
        enabled = np.broadcast_to(np.asarray(active, dtype=bool), (2,))
        if not enabled.any():
            self.wanted = self.gaps.copy()
            return True
        trigger = np.asarray(values,dtype=float)
        if (trigger.shape!=(2,) or not np.isfinite(trigger).all() or not np.isfinite(dt)
                or np.any((trigger<0)|(trigger>1)) or not 0<=closed<=80):
            self.wanted = self.gaps.copy()
            self._stop("扳机输入无效","松开侧握，检查两侧扳机后重握")
            return False
        fraction = np.clip((trigger-JAW_DEADZONE)/(1-2*JAW_DEADZONE),0.,1.)
        self.wanted = 80. - fraction*(80.-closed)
        self.wanted[~enabled] = self.gaps[~enabled]
        step = min(JAW_STEP, max(0., dt)*JAW_RATE)
        if step==0. or np.max(abs(self.wanted-self.gaps)) < 1e-8:
            return True
        old = self.gaps.copy()
        self.set_gaps(old+np.clip(self.wanted-old,-step,step))
        if self._check(self.q):
            self.diagnostic["hint"] = "夹爪已停，回退扳机并移开标亮部位"
            self.set_gaps(old)
            self.wanted = old
            self._restore("")
            return False
        return True

    def _accept(self, q):
        # _check has already updated all renderer transforms via mj_fwdPosition.
        self.q = q.copy()
        ids = [self.s.left, self.s.right]
        self.p = self.s.d.xpos[ids].copy()
        self.r = self.s.d.xmat[ids].reshape(2, 3, 3).copy()

    def _restore(self, msg):
        self.s.fk(self.q)
        self.s.collision()
        return msg

    def _stop(self, cause, hint, bodies=(), **details):
        # Store the attempted pose's cause before restoring the accepted pose.
        # Keep measurements out of the label so a sustained block counts once.
        self.diagnostic = dict(cause=cause, hint=hint, bodies=[int(i) for i in bodies], **details)
        return cause

    def _quality_stop(self, i, q, reason):
        side = "左右"[i]+"臂"
        links = self.links[i]
        if reason=="wrist":
            return self._stop(side+"腕部受限 · 5轴","松开侧握重握，稍微转腕后再移动", [links[5]])
        if reason=="singular":
            return self._stop(side+"接近奇异","沿原路回退，换个角度再靠近",links[1:])
        sl = PAIRS[i]
        invalid = ~np.isfinite(q) | (q<self.s.lo[sl]) | (q>self.s.hi[sl])
        j = int(np.argmax(invalid))+1
        return self._stop(f"{side}{j}轴关节限位","沿原路回退，减小转腕幅度",[links[j]])

    def _contact_stop(self, ids, **details):
        m = self.s.m
        bodies = [int(m.geom_bodyid[k]) for k in ids]
        (a,u),(b,v) = [_part(m.body(k).name) for k in bodies]
        if a==b and a is not None:
            label = "左右"[a]+"臂"+u+"与"+v
            hint = "沿原路退回少许，再改变腕部朝向"
        else:
            label = (("" if a is None else "左右"[a])+u+"与"+
                     ("" if b is None else "左右"[b])+v)
            hint = "让两臂分开少许，再错开高度靠近" if None not in (a,b) else "让标亮部位远离机身"
        return self._stop(label+"间隙不足",hint,bodies,**details)

    def _check(self, q):
        self.diagnostic = {}
        s = self.s
        s.fk(q)
        for i, sl in enumerate(PAIRS):
            reason = s.quality(q[sl], bool(i))
            if reason:
                return self._quality_stop(i,q[sl],reason)
        hit = s.collision(self.finger_pairs)
        if hit:
            ids = tuple(s.m.geom(name).id for name in hit)
            gap = min(c.dist for c in s.d.contact if (c.geom1,c.geom2)==ids)
            return self._contact_stop(ids,gap_mm=round(float(gap)*1000,2))
        sat = ToolGaps(s)
        if sat.path([s.d.xpos[s.left]])[0] < GAP:
            # This is a lower bound, not an exact contact distance.
            bounds = (abs(sat.base)-sat.extent).max(axis=1)
            row = int(np.argmin(bounds))
            i,j = divmod(row,len(self.tool_boxes[1]))
            ids = self.tool_boxes[0][i], self.tool_boxes[1][j]
            return self._contact_stop(ids,gap_bound_mm=round(float(bounds[row])*1000,2))
        return ""

    def _axis(self, y, mode, active):
        if (np.max(abs(self.r-FRAMES)) > 1e-6 or
                np.max(abs(self.p[:, [0, 2]]-[.46, 1.04])) > 1e-6 or
                np.any(self.p[:, 1] < self.low-1e-6) or np.any(self.p[:, 1] > self.high+1e-6)):
            return self._stop("请复位后进入单轴对照","松开双侧握，复位后再左右移动")
        solo = np.clip(y, self.low, self.high)
        goal = solo if mode == "solo" else shared_y(y, self.low, self.high)
        if goal is None:
            return self._stop("中点超出可调范围，保持","双手一起往中间移，或松开侧握重握")
        diff = goal-self.p[:, 1]
        if mode == "share":
            delta = diff/max(1., np.max(abs(diff))/STEP_M)
        else:
            delta = np.clip(diff, -STEP_M, STEP_M)
        target = np.clip(self.p[:, 1]+delta, self.low, self.high)
        q = pose(self.s, self.tables, target*[1000., -1000.])
        # Even solving at the previous y can change the joint vector slightly.
        for i, sl in enumerate(PAIRS):
            if not active[i]:
                q[sl] = self.q[sl]
        reason = self._check(q)
        if reason:
            return self._restore(reason)
        if np.max(abs(q-self.q)) > JOINT_STEP:
            i,j = divmod(int(np.argmax(abs(q-self.q))),6)
            reason = self._stop(f"{'左右'[i]}臂{j+1}轴关节变化过大","回退后减速移动",[self.links[i][j+1]])
            return self._restore(reason)
        self._accept(q)
        if np.max(abs(goal-solo)) > 1e-6:
            if abs((goal-y)[0]-(goal-y)[1]) < 1e-6:
                return "双臂分担"
            return self._stop("已分担，间距仍受限","减少双手合拢或分开的幅度")
        if np.max(abs(solo-y)) > 1e-6:
            i = int(np.argmax(abs(solo-y)))
            cause = "达到单轴演示范围" if abs(y[i]) > .300 else "横向行程受限"
            direction = "左" if solo[i]>y[i] else "右"
            return self._stop("左右"[i]+"臂"+cause, f"{'左右'[i]}手向{direction}移，或松开侧握重握",
                              self.links[i][1:])
        return "沿轴跟随"

    def _arm(self, i, pos, rot):
        """Warm-start local IK on the current branch, reducing large steps."""
        sl = PAIRS[i]
        body = (self.s.left, self.s.right)[i]
        dp = pos-self.p[i]
        dr = Rotation.from_matrix(rot @ self.r[i].T).as_rotvec()
        scale = max(1., np.linalg.norm(dp)/STEP_M, np.linalg.norm(dr)/STEP_RAD)
        for fraction in (1., .25, .0625):
            q = self.q.copy()
            p = self.p[i]+dp*(fraction/scale)
            r = Rotation.from_rotvec(dr*(fraction/scale)).as_matrix() @ self.r[i]
            for _ in range(7):
                self.s.fk(q)
                current = self.s.d.xmat[body].reshape(3, 3)
                err = np.r_[p-self.s.d.xpos[body],
                            Rotation.from_matrix(r @ current.T).as_rotvec()]
                if err @ err < 1e-16:
                    return q[sl]
                try:
                    q[sl] += np.linalg.solve(self.s.jac(bool(i)), err)
                except np.linalg.LinAlgError:
                    break
                if np.max(abs(q[sl]-self.q[sl])) > JOINT_STEP:
                    break
        return None

    def _free(self, p, r, active):
        q = self.q.copy()
        failed = []
        for i, sl in enumerate(PAIRS):
            if not active[i]:
                continue
            arm = self._arm(i, p[i], r[i])
            if arm is None:
                failed.append(i)
            else:
                q[sl] = arm
        reason = self._check(q)
        if not reason:
            self._accept(q)
            if failed:
                label = "双" if len(failed)>1 else "左右"[failed[0]]
                return self._stop(label+"臂逆解受限","先沿原路退回，再减小转腕幅度",
                                  [link for side in failed for link in self.links[side][1:]])
            return "双臂跟随"
        # Do not arbitrarily choose one side when both independently work
        # but their combination fails. Keep the last valid pair in that case.
        diagnostic = self.diagnostic
        alternatives = []
        for sl in PAIRS:
            if np.max(abs(q[sl]-self.q[sl])) > 1e-9:
                single = self.q.copy()
                single[sl] = q[sl]
                if not self._check(single):
                    alternatives.append(single)
        if len(alternatives) == 1:
            self._check(alternatives[0])
            self._accept(alternatives[0])
            self.diagnostic = diagnostic
            return reason
        self.diagnostic = diagnostic
        return self._restore(reason)

    def step(self, p, r, mode, active=(True, True)):
        """Apply a new absolute target. No queue or background pursuit."""
        self.diagnostic = {}
        if mode not in ("free", "solo", "share"):
            raise ValueError(mode)
        if mode == "share" and not all(active):
            return "协同横移需双握"
        p, r = np.asarray(p, dtype=float), np.asarray(r, dtype=float)
        if (p.shape != (2, 3) or r.shape != (2, 3, 3)
                or not np.isfinite(p).all() or not np.isfinite(r).all()
                or np.max(abs(r @ r.transpose(0, 2, 1)-np.eye(3))) > 1e-4
                or np.min(np.linalg.det(r)) < .999):
            return self._stop("目标无效，保持","松开侧握，恢复双手跟踪后重握")
        if mode == "free":
            return self._free(p, r, active)
        return self._axis(p[:, 1], mode, active)
