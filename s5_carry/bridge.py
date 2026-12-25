"""Public carry contract v1. Run python -B -m s5_carry.bridge from workspace root.

Plain dicts, lists (left then right), SI. Robot common frame X forward,
Y left, Z up. R maps local vectors into common frame, row-major 3x3.
t = monotone simulation seconds. Missing measurements = None.
command["hands"] are absolute tracked poses transformed to common frame.
command["active"] is the granted clutch mask AFTER tracking and rearm gates.
command["p"], ["R"] are independently re-anchored operator targets (not
limited yet). jaw_m is the continuous trigger request after clutch handling.
obs p/R are measured TCPs, q is measured joint angles 2x6 rad. touch and
force_n are optional simulated gripper signals, NOT payload identification.
step returns dict p,R,jaw_m, optional coupled (bool), status (str).
No payload truth, task phase or planned waypoints in these dicts.
"""
from copy import deepcopy
import json


def examples():
    unit = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
    pos = [[.47, .18, 1.], [.47, -.18, 1.]]
    obs = dict(t=0., p=pos, R=[unit, unit], jaw_m=[.08, .08],
               q=[[0.]*6, [0.]*6], touch=[None, None], force_n=[None, None],
               valid=True)
    cmd = dict(t=0., p=pos, R=[unit, unit], jaw_m=[.08, .08],
               active=[True, True], hands=[
                   dict(p=p, R=unit, grip=1., trigger=0., tracked=True)
                   for p in pos])
    return deepcopy(cmd), deepcopy(obs), .02


class Direct:
    def reset(self, obs):
        pass

    def step(self, command, obs, dt):
        result = dict(coupled=False, status="direct")
        for k in ("p", "R", "jaw_m"):
            result[k] = [deepcopy(command[k][i] if enabled and obs["valid"] else obs[k][i])
                         for i, enabled in enumerate(command["active"])]
        return result


def make_controller(mode="direct", config=None):
    if mode == "direct":
        return Direct()
    if mode not in ("A", "B", "C"):
        raise ValueError(mode)
    from research.carry_baselines.controller import make_controller as make
    return make(mode, config or {})


if __name__ == "__main__":
    import sys
    command, obs, dt = examples()
    controller = make_controller(sys.argv[1] if len(sys.argv)>1 else "direct")
    controller.reset(obs)
    print(json.dumps(dict(command=command, obs=obs, dt=dt,
                          response=controller.step(command, obs, dt)),
                     default=lambda v: v.tolist(), ensure_ascii=False))
