"""Shared task names, controlled axes and small precision exercises."""
import numpy as np
from scipy.spatial.transform import Rotation

MODES = {"free":"自由跟手", "carry":"双臂搬箱", "gauge":"双件试夹",
         "turn":"双旋钮", "targets":"双点对准", "solo":"独立横移", "share":"协同横移"}
AXIAL = ("solo","share")
RULES = {
    "free":"左右各自跟手，位置和转腕都跟随",
    "carry":"工具朝向固定，夹住后两手一起平移",
    "gauge":"朝向固定，移动双手并分别调节爪距",
    "turn":"末端位置固定，向外转腕控制指针",
    "targets":"左右分别跟手，让青点进入各自的圆环",
    "solo":"只跟左右平移，前后、高度和朝向固定",
    "share":"只左右移动，一侧到限时另一侧可补位",
}

def setup(tr):
    tr.home_p=tr.sim.p.copy()
    tr.home_r=tr.sim.r.copy()
    if tr.mode=="turn":
        tr.task=dict(kind="turn",points=(tr.home_p+[.09,0,.04]).tolist(),
                     angles=[0.,0.],goal_deg=20.,done=False,hint="双腕各向外转 20°，位置不用动")
    if tr.mode=="gauge":
        tr.task=dict(kind="gauge",points=[[.51,.21,1.015],[.50,-.22,1.02]],
                     widths=[28.,52.],done=False,hint="先移到两枚样件，再调节爪距")

def constrain(tr):
    p,r=tr.goal
    if tr.mode=="gauge":
        tr.goal=p,tr.home_r.copy()
    if tr.mode=="turn":
        twist=Rotation.from_matrix(r @ tr.home_r.transpose(0,2,1)).as_rotvec()[:,0]
        tr.goal=tr.home_p.copy(),Rotation.from_euler("x",twist).as_matrix() @ tr.home_r

def update(tr,now):
    task=tr.task
    if tr.mode=="turn":
        rel=tr.sim.r @ tr.home_r.transpose(0,2,1)
        angles=Rotation.from_matrix(rel).as_rotvec()[:,0]*np.array([-1,1])*180/np.pi
        task["angles"]=angles.round(1).tolist()
        ok=np.abs(angles-task["goal_deg"])<=4.
        hint="向外转腕至 20°   左 %.0f°    右 %.0f°"%tuple(angles)
    else:
        dist=np.linalg.norm(tr.sim.p-np.asarray(task["points"]),axis=1)*1000
        task["errors_mm"]=dist.round(1).tolist()
        aligned=dist<=18.
        ok=aligned & (np.abs(tr.sim.gaps-task["widths"])<=5.)
        hint=("瞄准样件   左差 %.0f mm   右差 %.0f mm"%tuple(dist) if not aligned.all()
              else "扣紧减小开口，左爪调到 28 mm，右爪调到 52 mm")
    task["ok"]=ok.tolist()
    if task["done"]:
        return
    if ok.all():
        if tr.inside is None:
            tr.inside=now
        hint="已对准，稳住半秒"
        if now-tr.inside>=.5:
            task["done"]=True
            hint="完成！松开侧握，短按 B 重试或 Y 选任务"
    else:
        tr.inside=None
    task["hint"]=hint
