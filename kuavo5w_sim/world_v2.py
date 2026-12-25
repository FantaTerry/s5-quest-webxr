"""Official v62 geometry/IK and independent contact/vacuum payload physics.

This uses local kinematic control, not the official MPC/WBC. Neither task sets
payload pose after initialization; there is no payload weld or infinite suction.
"""
from copy import copy
from functools import lru_cache
import math
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from .robot_model import append_robot, RobotKinematics
from .task_assets import add_factory, add_bumper, add_cardboard_details, bumper_surface_x
from .vacuum import Vacuum

DT, SUBSTEPS = .01, 5
BOX_HALF = np.array([.13,.16,.12])
SOURCE = np.array([.65,0.,.87])
DESTINATION = np.array([.65,1.60,.87])


def _scene(task):
    root=ET.fromstring('''<mujoco model="Kuavo_v62_CUSTOM_KINEMATIC_DEMO">
    <compiler angle="radian"/><option timestep=".002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" iterations="70" impratio="100"/>
    <visual><global offwidth="1440" offheight="900"/><quality shadowsize="4096" offsamples="4"/><headlight diffuse=".30 .30 .30" ambient=".12 .12 .12" specular=".15 .15 .15"/><rgba haze=".80 .85 .89 1"/></visual>
    <default><geom solref=".02 1" solimp=".95 .99 .001" friction="1 .01 .001"/></default>
    <asset><texture name="grid" type="2d" builtin="checker" rgb1=".48 .52 .56" rgb2=".53 .57 .61" width="512" height="512"/><material name="floor_mat" texture="grid" texrepeat="14 14" texuniform="true" reflectance=".03"/></asset>
    <worldbody><light directional="true" pos="-3 -2 5" dir="1 .4 -1" diffuse=".55 .55 .55" ambient=".08 .08 .08"/><light pos="-3 -3 3" dir="1 1 -1" diffuse=".22 .22 .22" castshadow="false"/>
    <geom name="floor" type="plane" size="8 8 .1" material="floor_mat"/></worldbody><equality/></mujoco>''')
    world,asset=root.find('worldbody'),root.find('asset')
    add_factory(world,asset,task=task)
    if task=='box':
        body=ET.SubElement(world,'body',name='box',pos='.65 0 .87')
        ET.SubElement(body,'freejoint',name='box_free')
        ET.SubElement(body,'geom',name='payload',type='box',size='.13 .16 .12',mass='.5',rgba='.68 .45 .24 1')
        add_cardboard_details(body)
    else:
        add_bumper(world,asset,center=(.76,0.,.95))
    for side,sign in [('left',1),('right',-1)]:
        initial=f'.30 {sign*(.25 if task=="box" else .32)} .98'
        ET.SubElement(world,'body',name=f'{side}_target',mocap='true',pos=initial)
        body=ET.SubElement(world,'body',name=f'{side}_palm',pos=initial)
        ET.SubElement(body,'freejoint',name=f'{side}_tool_free')
        if task=='box':
            ET.SubElement(body,'geom',name=f'{side}_pad',type='box',size='.115 .025 .105',mass='.8',rgba='.14 .18 .22 1',friction='2 .01 .001',condim='4')
            ET.SubElement(body,'geom',type='box',size='.095 .005 .085',pos=f'0 {-sign*.026} 0',mass='0',contype='0',conaffinity='0',rgba='.18 .23 .26 1')
            ET.SubElement(body,'geom',type='capsule',size='.015',fromto='-.10 0 0 -.04 0 0',mass='0',contype='0',conaffinity='0',rgba='.24 .28 .32 1')
        else:
            ET.SubElement(body,'geom',name=f'{side}_pad',type='box',size='.016 .052 .105',pos='-.067 0 0',mass='.7',rgba='.18 .23 .28 1',contype='0',conaffinity='0')
            for j,z in enumerate([-.06,.06]):
                ET.SubElement(body,'geom',type='cylinder',size='.015 .032',pos=f'-.033 0 {z}',quat='.7071068 0 .7071068 0',mass='0',rgba='.52 .58 .61 1',contype='0',conaffinity='0')
                for k in range(3):
                    ET.SubElement(body,'geom',type='cylinder',size=f'{.021+k*.004} .006',pos=f'{-.026+k*.009} 0 {z}',quat='.7071068 0 .7071068 0',mass='0',rgba='.055 .065 .07 1',contype='0',conaffinity='0')
                ET.SubElement(body,'geom',name=f'{side}_seal_{j}',type='cylinder',size='.030 .003',pos=f'0 0 {z}',quat='.7071068 0 .7071068 0',mass='0',rgba='.16 .43 .55 1',contype='0',conaffinity='0')
                ET.SubElement(body,'geom',type='capsule',size='.004',fromto=f'-.08 .018 {z} -.11 .018 {z+.06}',mass='0',contype='0',conaffinity='0',rgba='.10 .48 .68 1')
        ET.SubElement(body,'site',name=f'{side}_tcp',size='.004',rgba='0 0 0 0')
        ET.SubElement(root.find('equality'),'weld',name=f'{side}_tool_follow',body1=f'{side}_target',body2=f'{side}_palm',solref='.015 1')
    assets=append_robot(root)
    return ET.tostring(root,encoding='unicode'),assets


@lru_cache(maxsize=2)
def _compiled(task):
    xml,assets=_scene(task)
    return mujoco.MjModel.from_xml_string(xml,assets=assets)


class World:
    model_factory = staticmethod(_compiled)

    def __init__(self,task='box'):
        if task not in ('box','bumper'): raise ValueError('Unknown simulation task')
        self.task=task
        self.model=copy(self.model_factory(task))
        self.data=mujoco.MjData(self.model)
        self.base=np.array([-.35,0.,0.])
        self.hand=np.array([.65,.98,.50]) if task=='box' else np.array([.57,1.08,.64])
        self.source=SOURCE.copy() if task=='box' else np.array([.76,0.,.95])
        self.destination=self.source+[0.,1.6,0.]
        self.payload_mass=float(self.model.body_mass[self.model.body('box').id])
        self.robot=RobotKinematics(self.model,self.data)
        self.robot_metrics={}
        self.kinematics_blocked=False
        self._valid_base=None
        self._valid_hand=None
        self.camera_view='overview'
        self.vacuum=None
        self.targets()
        mujoco.mj_forward(self.model,self.data)
        if task=='bumper':
            anchors=[[[bumper_surface_x(sign*.32,z),sign*.32,z] for z in [-.06,.06]] for sign in [1,-1]]
            self.vacuum=Vacuum(self.model,self.data,anchors)
        self.peak_z=self.box[2]

    def task_plan(self):
        x=.76+bumper_surface_x(.32,.06)
        return [('APPROACH',2.5,[0,0,0],[.57,1.08,.64]),('REACH',2.5,[0,0,0],[x,.95,.64]),
                ('GRASP',1.8,[0,0,0],[x,.95,.64]),('LIFT',2.5,[0,0,0],[x,1.20,.64]),
                ('CARRY',10.,[0,1.60,0],[x,1.20,.64]),('PLACE',2.8,[0,1.60,0],[x,.948,.64]),
                ('RELEASE',2.,[0,1.60,0],[x-.12,.948,.64]),('RETREAT',2.5,[-.32,1.60,0],[.52,1.10,.64]),
                ('VERIFY',1.,[-.32,1.60,0],[.52,1.10,.64])]

    @property
    def box(self): return self.data.xpos[self.model.body('box').id].copy()

    def targets(self):
        self.kinematics_blocked=False
        self._tool_targets()
        metrics=self.robot.update(self.base,self.tcps,tool=self.task)
        if (metrics['max_ik_error_m'] > .015 or not metrics['joint_limit_ok']) and self._valid_base is not None:
            self.kinematics_blocked=True
            error=metrics['max_ik_error_m']
            self.base[:]=self._valid_base
            self.hand[:]=self._valid_hand
            self._tool_targets()
            metrics=self.robot.update(self.base,self.tcps,tool=self.task,iterations=40)
            metrics['blocked_target_error_m']=error
        else:
            self._valid_base,self._valid_hand=self.base.copy(),self.hand.copy()
        self.robot_metrics={'robot':'official_v62','controller':'custom_kinematic_ik',**metrics}

    def _tool_targets(self):
        x,y,yaw=self.base
        c,s=math.cos(yaw),math.sin(yaw)
        rotation=np.array([[c,-s],[s,c]])
        q=np.array([math.cos(yaw/2),0,0,math.sin(yaw/2)])
        self.tcps=[]
        for side,sign in [('left',1),('right',-1)]:
            palm=np.r_[rotation@np.array([self.hand[0],sign*self.hand[2]/2])+[x,y],self.hand[1]]
            self.tcps.append(palm)
            idx=self.model.body(f'{side}_target').mocapid[0]
            self.data.mocap_pos[idx]=palm
            self.data.mocap_quat[idx]=q

    def step(self):
        self.targets()
        for _ in range(SUBSTEPS):
            self.robot.hold()
            self.data.qfrc_applied[:]=0.
            if self.vacuum: self.vacuum.step(.002)
            mujoco.mj_step(self.model,self.data)
            self.robot.hold()
        mujoco.mj_forward(self.model,self.data)
        self.peak_z=max(self.peak_z,float(self.box[2]))
        if self.vacuum:
            for side,i in [('left',0),('right',1)]:
                color=[.10,.72,.45,1] if self.vacuum.pressure[i]>=32 else [.90,.51,.10,1]
                for j in range(2): self.model.geom_rgba[self.model.geom(f'{side}_seal_{j}').id]=color

    def contacts(self):
        forces={'left':0.,'right':0.,'source':0.,'destination':0.}
        names={self.model.geom('left_pad').id:'left',self.model.geom('right_pad').id:'right'}
        for i in range(self.model.ngeom):
            name=self.model.geom(i).name or ''
            if name=='table_1' or name.startswith('table_1_support'): names[i]='source'
            elif name=='table_2' or name.startswith('table_2_support'): names[i]='destination'
        payload=self.model.body('box').id
        for i in range(self.data.ncon):
            contact=self.data.contact[i]; pair=[contact.geom1,contact.geom2]
            if self.model.geom_bodyid[pair[0]]==payload: other=pair[1]
            elif self.model.geom_bodyid[pair[1]]==payload: other=pair[0]
            else: continue
            if other in names:
                force=np.zeros(6); mujoco.mj_contactForce(self.model,self.data,i,force)
                forces[names[other]]+=float(force[0])
        return forces

    def render(self,renderer):
        camera=mujoco.MjvCamera()
        if self.camera_view=='tool':
            camera.lookat[:]=self.box; camera.distance,camera.azimuth,camera.elevation=2.1,-35,-12
        elif self.camera_view=='front':
            camera.lookat[:]=[.4,.8,.9]; camera.distance,camera.azimuth,camera.elevation=4.2,-72,-12
        else:
            camera.lookat[:]=[.35,.70,.85]; camera.distance,camera.azimuth,camera.elevation=4.4,-35,-20
        renderer.update_scene(self.data,camera)
        return renderer.render()
