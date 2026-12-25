"""Three synchronized simulated RGB-D cameras for the Quest S5 pilot.

Only the renderer sees the task geometry. The cloud is reconstructed from
visible color and metric depth pixels. A simulation-only segmentation mask
removes the robot and background. No camera, CAD target poses or point
coordinates outside the visible surfaces are sent to the headset as geometry.

latest() returns an empty byte string until the first frame. Wire layout:
six little-endian uint32s (pose sequence, head tilt in degrees, JPEG length,
point count, image age in ms, cloud enabled), one padded 1152x216 JPEG strip
(head, left wrist, right wrist), then interleaved xyz float32 metres + RGBA8.
"""
import copy
from dataclasses import dataclass
import struct
import threading
import time

import cv2
import mujoco as mj
import numpy as np

from .routes import Scene


WIDTH, HEIGHT = 384, 216
CAMERAS = ("top_camera", "left_wrist_camera", "right_wrist_camera")
HEADER = struct.Struct("<6I")
POINT = np.dtype([("xyz", "<f4", 3), ("rgba", "u1", 4)])
MAX_POINTS = 3500
TABLE_Z = .84
# All added geoms share this single id, including table, grid and target.
# No part-specific or grasp labels enter the reconstruction.
WORKCELL = 10001


def _environment(scene, task):
    """Add visible props. Task outcome, user goals and control flags are unused."""
    blue, orange, mint = (.15,.49,.79), (1.,.64,.13), (.12,.86,.70)
    body, line = (.14,.21,.27), (.26,.37,.46)
    eye = np.eye(3).ravel()

    def add(p, size, color, kind=mj.mjtGeom.mjGEOM_BOX):
        g = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(g, kind, np.asarray(size)*.5, np.asarray(p,dtype=float),
                        eye, np.asarray((*color,1.),dtype=np.float32))
        g.segid, g.objid, g.objtype = scene.ngeom, WORKCELL, mj.mjtObj.mjOBJ_UNKNOWN
        g.specular = .05
        scene.ngeom += 1

    def rod(a,b,r,color):
        g = scene.geoms[scene.ngeom]
        add(a,[r]*3,color)
        mj.mjv_connector(g,mj.mjtGeom.mjGEOM_CAPSULE,r,np.asarray(a),np.asarray(b))

    add([.50,0,TABLE_Z-.012], [.70,1.10,.024],body)
    for n in range(-5,6):
        add([.50,n*.10,TABLE_Z+.0002],[.70,.002,.0003],line)
    for n in range(2,9):
        add([n*.10,0,TABLE_Z+.0002],[.002,1.10,.0003],line)
    if not task:
        return
    if "handles" in task:
        x,y,z = task["center"]
        dx,dy,dz = task["size"]
        u,v,w = task["goal"]
        add([x,y,z],[dx,dy,dz],blue)
        for sign in (-1,1):
            add([u+sign*dx/2,v,w-dz/2+.002],[.008,dy+.008,.004],mint)
            add([u,v+sign*dy/2,w-dz/2+.002],[dx,.008,.004],mint)
            add([x+sign*(dx/2-.007),y,z+dz/2],[.014,dy,.012],[.48,.73,.94])
        for p in task["handles"]:
            add(p,[.114,.026,.022],orange)
            for sign in (-1,1):
                add(np.asarray(p)+[sign*.049,0,-.021],[.015,.022,.046],blue)
    elif "points" in task:
        for i,mid in enumerate(task["points"]):
            p = np.asarray(mid,dtype=float)
            if task.get("kind")=="gauge":
                add(p,[.052,.001*task["widths"][i],.023],orange)
                h = p[2]-.0115-TABLE_Z
                add(p-[0,0,.0115+h/2],[.022,.022,h],blue)
            elif task.get("kind")=="turn":
                def radial(a,r):
                    a = np.radians(a)*(-1 if i else 1)
                    return p+[0,r*np.sin(a),r*np.cos(a)]
                for a in range(-45,45,5):
                    rod(radial(a,.072),radial(a+5,.072),.0028,line)
                rod(radial(task["goal_deg"],.053),radial(task["goal_deg"],.086),.004,orange)
                rod(p,radial(task["angles"][i],.068),.004,mint)
                add(p,[.018]*3,blue,mj.mjtGeom.mjGEOM_SPHERE)
            else:
                a = np.linspace(0,2*np.pi,17)
                for axis in (0,2):
                    ring = np.tile(p,(len(a),1))
                    ring[:,1] += .018*np.sin(a)
                    ring[:,axis] += .018*np.cos(a)
                    for start,end in zip(ring,ring[1:]):
                        rod(start,end,.0025,orange)


def _cloud_view(rgb, depth, seg, position, rotation, fovy):
    """Back-project only visible, finite sensor samples to the robot frame."""
    # OpenGL camera looks along -Z with +Y up. Pixel indices have +Y down.
    stride = 2
    pixels = seg[::stride,::stride,0] == WORKCELL
    rows, cols = np.nonzero(pixels)
    rows *= stride
    cols *= stride
    z = depth[rows,cols]
    good = (z>.015) & (z<2.)
    rows, cols, z = rows[good], cols[good], z[good]
    h,w = depth.shape
    f = .5*h/np.tan(np.radians(.5*fovy))
    rays = np.column_stack(((cols+.5-w*.5)/f,(h*.5-rows-.5)/f,-np.ones_like(z)))
    xyz = (rays*z[:,None]) @ rotation.T + position
    keep = ((xyz[:,0]>.05)&(xyz[:,0]<1.05)&(np.abs(xyz[:,1])<.65)&
            (xyz[:,2]>TABLE_Z-.03)&(xyz[:,2]<1.65))
    return xyz[keep], rgb[rows[keep],cols[keep]]


def _fuse(views):
    """One visible sample per occupied voxel. No inpainting of blind areas."""
    if not views:
        return b""
    xyz,c = (np.concatenate(items) for items in zip(*views))
    # Use a coarse support plane and keep the detail around raised parts.
    cell = np.where(xyz[:,2]<TABLE_Z+.003,.048,.006)
    voxels = np.floor(xyz/cell[:,None]).astype(np.int32)
    key = voxels[:,0]*1024**2 + voxels[:,1]*1024 + voxels[:,2]
    _, ids = np.unique(key,return_index=True)
    if len(ids)>MAX_POINTS:
        ids = ids[np.linspace(0,len(ids)-1,MAX_POINTS,dtype=int)]
    points = np.empty(len(ids),dtype=POINT)
    points["xyz"] = xyz[ids]
    points["rgba"][:,:3] = c[ids]
    points["rgba"][:,3] = 255
    return points.tobytes()


@dataclass(frozen=True)
class _Snapshot:
    q: np.ndarray
    gaps: np.ndarray
    task: dict | None
    seq: int
    tilt: int
    cloud: bool


class _Sensors:
    """Dedicated model, data and renderer. All GL operations stay on one thread."""
    def __init__(self):
        self.scene = s = Scene()
        m = s.m
        m.vis.global_.offwidth = WIDTH
        m.vis.global_.offheight = HEIGHT
        m.vis.quality.offsamples = 4
        m.vis.quality.shadowsize = 128
        self.fingers = np.array([[m.joint(f"{side}_finger_{f}_joint").qposadr[0]
                                  for f in ("left","right")] for side in ("left","right")])
        self.ids = [m.camera(name).id for name in CAMERAS]
        self.renderer = mj.Renderer(m,height=HEIGHT,width=WIDTH,max_geom=850)

    def close(self):
        self.renderer.close()

    def render(self, snapshot):
        s, renderer = self.scene, self.renderer
        d,m = s.d,s.m
        d.qpos[s.iq] = snapshot.q
        d.qpos[self.fingers] = snapshot.gaps[:,None]*.0005
        mj.mj_forward(m,d)
        if snapshot.tilt==53:
            # Hypothetical remount at unchanged optical centre. The next
            # mj_forward restores the native extrinsics for the 18° option.
            a = np.deg2rad(snapshot.tilt)
            c,v = np.cos(a),np.sin(a)
            d.cam_xmat[self.ids[0]] = [0,v,-c, -1,0,0, 0,c,v]
        images, clouds = [],[]
        for camera in self.ids:
            renderer.update_scene(d,camera=camera)
            renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
            _environment(renderer.scene,snapshot.task)
            image = renderer.render()
            images.append(image)
            if snapshot.cloud:
                renderer.enable_depth_rendering()
                depth = renderer.render()
                renderer.disable_depth_rendering()
                renderer.enable_segmentation_rendering()
                seg = renderer.render()
                renderer.disable_segmentation_rendering()
                clouds.append(_cloud_view(image,depth,seg,d.cam_xpos[camera],
                                          d.cam_xmat[camera].reshape(3,3),m.cam_fovy[camera]))
        bgr = cv2.cvtColor(np.concatenate(images,axis=1),cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg",bgr,[cv2.IMWRITE_JPEG_QUALITY,86])
        if not ok:
            raise RuntimeError("Camera strip encoding failed")
        jpeg = buf.tobytes()+b"\0"*(-buf.size%4)
        return jpeg,_fuse(clouds)


class CameraStream:
    """Latest pose in, latest camera frame out. No per-client render queues."""
    def __init__(self):
        self._cv = threading.Condition()
        self._pose = self._frame = self._worker = None
        self._demand_until = 0.
        self._closed = False
        self.error = ""

    def submit(self, q, gaps, task, seq, tilt=18, cloud=True):
        if tilt not in (18,53):
            raise ValueError("Camera tilt must be 18 or 53")
        snap = _Snapshot(np.array(q,copy=True),np.array(gaps,copy=True),copy.deepcopy(task),
                         int(seq),int(tilt),bool(cloud))
        with self._cv:
            old = self._pose
            if old and (old.tilt!=tilt or old.cloud!=snap.cloud):
                self._frame = None
            self._pose = snap
            self._cv.notify()

    def latest(self):
        with self._cv:
            if self._closed:
                return b""
            self._demand_until = time.monotonic()+2.
            if self._worker is None:
                self._worker = threading.Thread(target=self._run,name="S5 cameras",daemon=True)
                self._worker.start()
            self._cv.notify()
            f = self._frame
        if f is None:
            return b""
        snap, started, jpeg, points = f
        age = max(0,int((time.monotonic()-started)*1000))
        return HEADER.pack(snap.seq,snap.tilt,len(jpeg),len(points)//POINT.itemsize,
                           age,int(snap.cloud))+jpeg+points

    def _run(self):
        renderer = None
        next_frame = 0.
        try:
            while True:
                with self._cv:
                    while not self._closed:
                        now = time.monotonic()
                        if self._pose is None or now>=self._demand_until:
                            self._cv.wait()
                        elif now<next_frame:
                            self._cv.wait(next_frame-now)
                        else:
                            break
                    if self._closed:
                        return
                    snap = self._pose
                try:
                    if renderer is None:
                        renderer = _Sensors()
                        # Pick up any newer submission received during GL startup.
                        with self._cv:
                            snap = self._pose
                    started = time.monotonic()
                    jpeg, points = renderer.render(snap)
                    next_frame = started+1/18
                    with self._cv:
                        if (self._pose.tilt,self._pose.cloud)==(snap.tilt,snap.cloud):
                            self._frame = snap,started,jpeg,points
                        self.error = ""
                except Exception as exc:
                    self.error = f"{type(exc).__name__}: {exc}"
                    print("Camera preview:",self.error,flush=True)
                    if renderer is not None:
                        renderer.close()
                        renderer = None
                    next_frame = time.monotonic()+2.
        finally:
            if renderer is not None:
                renderer.close()

    def close(self):
        with self._cv:
            self._closed = True
            self._frame = None
            self._cv.notify_all()
        if self._worker is not None:
            self._worker.join(timeout=5)
