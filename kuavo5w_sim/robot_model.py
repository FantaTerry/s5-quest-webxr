"""Official v62 meshes/joint tree, driven by a local kinematic demonstration.

No ROS controller, robot dynamics validation, hardware SDK or transmission.
Robot contact is intentionally disabled; the separate task tools/payload retain
their own contact physics. Robot qpos assignments never modify task bodies.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / 'vendor/official/repo/src/kuavo_assets/models/biped_s62'
SOURCE_COMMIT = 'fcdbf1fe61e04513593d4a89741e87a56edf5cd7'
TOOL_LENGTH = .10
MESH_CLEANING = {}


def clean_stl_geometry(data: bytes):
    """Remove exact duplicate/zero-area binary STL faces, preserving positions.

    The original vendor file is never rewritten. Vertex coordinates, units,
    transforms and retained triangle orientation remain byte-for-byte intact.
    Reverse-winding copies of the same three vertices count as duplicates.
    """
    if len(data) < 84:
        return data, {'format':'unchanged_unknown'}
    count = struct.unpack_from('<I',data,80)[0]
    if len(data) != 84+50*count:
        return data, {'format':'unchanged_nonbinary'}
    dtype = np.dtype([('normal','<f4',(3,)),('vertex','<f4',(3,3)),('attribute','<u2')])
    records = np.frombuffer(data,dtype=dtype,offset=84,count=count)
    vertices = records['vertex'].copy()
    vertices[vertices == 0] = 0  # canonicalize +/-0 only in comparison keys
    twice_area = np.cross(vertices[:,1]-vertices[:,0],vertices[:,2]-vertices[:,0])
    valid = np.isfinite(vertices).all(axis=(1,2)) & (np.einsum('ij,ij->i',twice_area,twice_area)>1e-28)
    candidates = np.flatnonzero(valid)
    canonical = vertices[candidates]
    order = np.lexsort((canonical[:,:,2],canonical[:,:,1],canonical[:,:,0]),axis=1)
    canonical = np.take_along_axis(canonical,order[:,:,None],axis=1)
    key = np.ascontiguousarray(canonical).reshape(-1,9).view(np.dtype((np.void,36))).ravel()
    _,first = np.unique(key,return_index=True)
    keep = np.sort(candidates[first])
    cleaned = data[:80] + struct.pack('<I',len(keep)) + records[keep].tobytes()
    return cleaned, {'format':'binary_stl','triangles_before':count,'triangles_after':len(keep),
                     'duplicate_faces_removed':int(len(candidates)-len(keep)),
                     'degenerate_faces_removed':int(count-len(candidates)),
                     'source_sha256':hashlib.sha256(data).hexdigest(),
                     'derived_sha256':hashlib.sha256(cleaned).hexdigest()}


@lru_cache(maxsize=1)
def _source_assets():
    original = ET.parse(MODEL_DIR / 'xml/biped_s62.xml').getroot()
    assets = {}
    for mesh in original.findall('./asset/mesh'):
        filename = mesh.get('file')
        assets[filename], MESH_CLEANING[filename] = clean_stl_geometry((MODEL_DIR/'meshes'/filename).read_bytes())
    return original, assets


def mesh_cleaning_report():
    _source_assets()
    return deepcopy(MESH_CLEANING)


def append_robot(root: ET.Element, prefix='kuavo_') -> dict[str, bytes]:
    """Append original visual mesh assets and 28-joint v62 kinematic hierarchy.

    Names are prefixed so task bodies/sites can keep independent names. Original
    local transforms, mesh scale, joint axes and limits are unchanged. Gravity
    compensation and zero robot contact are demonstration-only modifications.
    Native placeholder hand boxes are hidden; a 100 mm tool mount replaces them.
    """
    original, mesh_bytes = _source_assets()
    asset = root.find('asset')
    if asset is None:
        asset = ET.SubElement(root, 'asset')
    world = root.find('worldbody')
    if world is None:
        world = ET.SubElement(root, 'worldbody')
    assets = {}
    for mesh in original.findall('./asset/mesh'):
        copied = deepcopy(mesh)
        copied.set('name', prefix + copied.get('name'))
        key = prefix + copied.get('file')
        assets[key] = mesh_bytes[copied.get('file')]
        copied.set('file', key)
        asset.append(copied)
    robot = deepcopy(original.find('./worldbody/body'))
    robot.find('freejoint').set('name', 'root_free')
    for node in robot.iter():
        if node.get('name'):
            node.set('name', prefix + node.get('name'))
        if node.get('mesh'):
            node.set('mesh', prefix + node.get('mesh'))
        if node.tag == 'body':
            node.set('gravcomp', '1')
        if node.tag == 'geom':
            node.set('contype', '0')
            node.set('conaffinity', '0')
            if node.get('type') != 'mesh':
                node.set('rgba', '0 0 0 0')
            else:
                meshname = node.get('mesh','').removeprefix(prefix)
                if meshname.startswith('wheel_'):
                    node.set('rgba','.12 .15 .18 1')
                elif meshname == 'head_camera':
                    node.set('rgba','.06 .09 .12 1')
                elif meshname in ('torso','head_pitch','head_yaw'):
                    node.set('rgba','.85 .88 .91 1')
                elif node.get('rgba') == '1 1 1 1':
                    node.set('rgba','.76 .80 .84 1')
        if node.tag == 'site':
            node.set('rgba', '0 0 0 0')
    for letter in ('l','r'):
        ee = robot.find(f".//body[@name='{prefix}zarm_{letter}7_end_effector']")
        # The official end-effector z axis points back up the forearm. Tools
        # extend along -Z, 100 mm beyond this official flange.
        ET.SubElement(ee, 'geom', type='cylinder', size='.041 .015', pos='0 0 -.012',
                      rgba='.12 .16 .20 1', contype='0', conaffinity='0', mass='0')
        ET.SubElement(ee, 'geom', type='capsule', size='.024', fromto=f'0 0 -.025 0 0 -{TOOL_LENGTH}',
                      rgba='.27 .33 .39 1', contype='0', conaffinity='0', mass='0')
        ET.SubElement(ee, 'site', name=f'{prefix}{letter}_tool_tcp', pos=f'0 0 -{TOOL_LENGTH}', size='.003', rgba='0 0 0 0')
    world.append(robot)
    return assets


def _axis_quaternion(yaw):
    """local -Z -> world forward; local Y -> left, local X -> up."""
    a = yaw/2
    # yaw(z) * pitch(-pi/2)
    h = math.sqrt(.5)
    return np.array([math.cos(a)*h, math.sin(a)*h, -math.cos(a)*h, math.sin(a)*h])


class RobotKinematics:
    """Warm-started, joint-limited 6D IK for the merged official model.

    update() edits robot-owned qpos only; hold() reasserts those coordinates and
    zeros robot velocities after/before physics substeps. Payload/tool free joints
    are left untouched. This is a kinematic demonstrator, not MPC/WBC control.
    """
    def __init__(self, model, data, prefix='kuavo_'):
        self.model, self.data, self.prefix = model, data, prefix
        self.root_joint = model.joint(prefix+'root_free').id
        self.root_qadr = int(model.jnt_qposadr[self.root_joint])
        joints = [i for i in range(model.njnt) if model.joint(i).name.startswith(prefix)]
        self.robot_joints = np.array(joints, dtype=int)
        self.qadrs = []
        self.dofs = []
        for jid in joints:
            qadr, dadr = int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])
            free = model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE
            self.qadrs.extend(range(qadr, qadr+(7 if free else 1)))
            self.dofs.extend(range(dadr, dadr+(6 if free else 1)))
        self.qadrs, self.dofs = np.array(self.qadrs), np.array(self.dofs)
        self.arms = {}
        for side, letter, sign in [('left','l',1),('right','r',-1)]:
            jids = np.array([model.joint(f'{prefix}zarm_{letter}{i}_joint').id for i in range(1,8)])
            self.arms[side] = {'jids':jids,'qadr':model.jnt_qposadr[jids],
                               'dof':model.jnt_dofadr[jids],
                               'site':model.site(f'{prefix}{letter}_tool_tcp').id,
                               'body':model.body(f'{prefix}zarm_{letter}7_end_effector').id}
            data.qpos[self.arms[side]['qadr']] = [-.45, sign*.20, 0, -1.15, 0, 0, 0]
        self.jac_pos = np.zeros((3, model.nv))
        self.jac_rot = np.zeros((3, model.nv))
        self._target_qpos = data.qpos[self.qadrs].copy()
        self.metrics = {'max_ik_error_m':0., 'orientation_error_rad':0., 'joint_limit_ok':True}
        self._last_base = None
        self._wheel_angles = np.zeros(4)
        self._initialized = False
        self._torso_joints = [model.joint(prefix+name+'_joint').id for name in ('knee','leg','waist_pitch')]

    def hold(self):
        self.data.qpos[self.qadrs] = self._target_qpos
        self.data.qvel[self.dofs] = 0.
        self.data.qacc[self.dofs] = 0.

    def _solve(self, arm, target, quaternion, iterations):
        d = self.data
        positions, rotations = arm['qadr'], arm['dof']
        target = np.asarray(target, dtype=float)
        rotation_weight = .13
        error_rotation = np.zeros(3)
        for _ in range(iterations):
            mujoco.mj_fwdPosition(self.model,d)
            error_position = target - d.site_xpos[arm['site']]
            current_quaternion = d.xquat[arm['body']]
            mujoco.mju_subQuat(error_rotation, quaternion, current_quaternion)
            # mju_subQuat yields the rotation in the current/local frame.
            error_rotation[:] = d.xmat[arm['body']].reshape(3,3) @ error_rotation
            if np.linalg.norm(error_position) < .0008 and np.linalg.norm(error_rotation) < .015:
                break
            mujoco.mj_jacSite(self.model,d,self.jac_pos,self.jac_rot,arm['site'])
            jac = np.vstack((self.jac_pos[:,rotations], rotation_weight*self.jac_rot[:,rotations]))
            error = np.r_[error_position, rotation_weight*error_rotation]
            dq = jac.T @ np.linalg.solve(jac@jac.T + .00008*np.eye(6), error)
            d.qpos[positions] += np.clip(dq,-.075,.075)
            d.qpos[positions] = np.clip(d.qpos[positions], self.model.jnt_range[arm['jids'],0]+.00001,
                                      self.model.jnt_range[arm['jids'],1]-.00001)
        mujoco.mj_fwdPosition(self.model,d)
        mujoco.mju_subQuat(error_rotation, quaternion, d.xquat[arm['body']])
        return float(np.linalg.norm(target-d.site_xpos[arm['site']])), float(np.linalg.norm(error_rotation))

    def update(self, base, tcps, tool='box', iterations=None):
        """Update base [x,y,yaw] and world tool-center targets [left,right].

        The 100 mm flange-to-tool mount makes flange position about 100 mm
        behind each target. ``tool`` identifies task metadata; both use forward
        wrist axes. Returns error and joint-limit metrics for UI/audit.
        """
        base = np.asarray(base,dtype=float)
        tcps = np.asarray(tcps,dtype=float)
        if base.shape != (3,) or tcps.shape != (2,3) or not (np.isfinite(base).all() and np.isfinite(tcps).all()):
            raise ValueError('Robot base and tool target must be finite 3D values')
        self.hold()
        qadr = self.root_qadr
        self.data.qpos[qadr:qadr+3] = [base[0],base[1],0.]
        self.data.qpos[qadr+3:qadr+7] = [math.cos(base[2]/2),0,0,math.sin(base[2]/2)]
        # Extend the official folded lower-body linkage as the hands rise. The
        # coupled angles preserve an upright torso and remain in vendor limits.
        # This taught profile is geometry animation, not whole-body dynamics.
        extension = float(np.clip((float(tcps[:,2].mean())-.92)*.5,0.,.15))
        for jid, angle in zip(self._torso_joints,(extension,-2*extension,extension)):
            self.data.qpos[self.model.jnt_qposadr[jid]] = angle
        quaternion = _axis_quaternion(base[2])
        errors=[]
        counts = iterations if iterations is not None else (100 if not self._initialized else 6)
        for (side,arm),target in zip(self.arms.items(),tcps):
            errors.append(self._solve(arm,target,quaternion,counts))
        # Gaze toward the common workpiece without altering arm targets.
        head = self.model.body(self.prefix+'zhead_1_link').id
        center = tcps.mean(axis=0)
        height = float(self.data.xpos[head,2]-center[2])
        distance = max(.2,float(np.linalg.norm(center[:2]-self.data.xpos[head,:2])))
        pitch = math.atan2(height,distance)
        head_joint = self.model.joint(self.prefix+'zhead_2_joint').id
        self.data.qpos[self.model.jnt_qposadr[head_joint]] = np.clip(pitch,*self.model.jnt_range[head_joint])
        # Display wheel steering/spin from base displacement; this is a visual
        # rolling hint, not wheel-ground contact or drive dynamics validation.
        if self._last_base is not None:
            delta = base[:2]-self._last_base[:2]
            distance = float(np.linalg.norm(delta))
            if distance > 1e-9:
                steering = math.atan2(delta[1],delta[0])-base[2]
                for i,name in enumerate(('LF','RF','LB','RB')):
                    self.data.qpos[self.model.joint(self.prefix+name+'_wheel_yaw_joint').qposadr] = steering
                    self._wheel_angles[i] += distance/.13035
                    self.data.qpos[self.model.joint(self.prefix+name+'_wheel_pitch_joint').qposadr] = self._wheel_angles[i]
        self._last_base = base.copy()
        self._initialized = True
        limited = [j for j in self.robot_joints if self.model.jnt_limited[j]]
        within = all(self.model.jnt_range[j,0]-1e-8 <= self.data.qpos[self.model.jnt_qposadr[j]] <= self.model.jnt_range[j,1]+1e-8 for j in limited)
        self._target_qpos = self.data.qpos[self.qadrs].copy()
        self.hold()
        mujoco.mj_fwdPosition(self.model,self.data)
        self.metrics = {'max_ik_error_m':max(e[0] for e in errors), 'orientation_error_rad':max(e[1] for e in errors),
                        'joint_limit_ok':bool(within), 'left_ik_error_m':errors[0][0], 'right_ik_error_m':errors[1][0],
                        'source_commit':SOURCE_COMMIT, 'control':'local kinematic IK; NOT official controller',
                        'torso_extension_rad':extension, 'tool':tool}
        return self.metrics

