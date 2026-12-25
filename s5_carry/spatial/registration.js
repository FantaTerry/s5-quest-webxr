/* Offline XR registration. Points in metres, 4x4 matrices column-major,
 * poses [x,y,z,qx,qy,qz,qw]. A successful check only enables visualization.
 * No calibration is persisted or shared across reference spaces. */
(function (root) {
  "use strict";
  const degrees = 180 / Math.PI;
  const add = (a,b) => a.map((v,i) => v+b[i]);
  const sub = (a,b) => a.map((v,i) => v-b[i]);
  const scale = (a,s) => a.map(v => v*s);
  const dot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  const cross = (a,b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
  const length = a => Math.hypot(...a);
  const distance = (a,b) => length(sub(a,b));
  const angle = cosine => Math.acos(Math.max(-1,Math.min(1,cosine)))*degrees;
  const copy = arrays => arrays.map(p => p.slice());
  function vec(a,n) {
    if (!(Array.isArray(a) || ArrayBuffer.isView(a)) || a.length!==n ||
        !Array.from(a).every(Number.isFinite)) throw new TypeError("坐标缺失或无效");
    return Array.from(a);
  }
  function xyz(p) {
    return vec(p && typeof p==="object" && "x" in p ? [p.x,p.y,p.z] : p,3);
  }
  function unit(a) {
    const n=length(a);
    if (!Number.isFinite(n) || n<1e-10) throw new TypeError("方向无效");
    return scale(a,1/n);
  }
  function mul(a,b) {
    a=vec(a,16); b=vec(b,16);
    const out=new Array(16).fill(0);
    for (let j=0;j<4;j++) for (let k=0;k<4;k++) for (let i=0;i<4;i++)
      out[4*j+i]+=a[4*k+i]*b[4*j+k];
    return out;
  }
  function point(m,p) {
    const [x,y,z]=xyz(p);
    m=vec(m,16);
    return [0,1,2].map(i => m[i]*x+m[i+4]*y+m[i+8]*z+m[i+12]);
  }
  function matrix(p) {
    p=vec(p,7);
    const [x,y,z,w]=unit(p.slice(3));
    return [
      1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y), 0,
      2*(x*y-w*z), 1-2*(x*x+z*z), 2*(y*z+w*x), 0,
      2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y), 0,
      p[0],p[1],p[2],1
    ];
  }
  // Rotation input here alone is row-major: flat or three rows.
  function quat(r) {
    if (r && r.length===3) r=Array.from(r,row => vec(row,3)).flat();
    r=vec(r,9);
    const [a,b,c,d,e,f,g,h,i]=r;
    const row0=r.slice(0,3), row1=r.slice(3,6), row2=r.slice(6);
    if (Math.max(Math.abs(length(row0)-1),Math.abs(length(row1)-1),
                 Math.abs(dot(row0,row1)),distance(cross(row0,row1),row2))>.002)
      throw new TypeError("旋转矩阵无效");
    // Take the largest diagonal term to avoid dividing by a small quaternion
    // component, including half-turn rotations around arbitrary axes.
    const q=1+a+e+i, x=1+a-e-i, y=1+e-a-i, z=1+i-a-e;
    const max=Math.max(q,x,y,z);
    const v=unit(max===q ? [h-f,c-g,d-b,q] : max===x ? [x,b+d,c+g,h-f] :
                 max===y ? [b+d,y,f+h,c-g] : [c+g,f+h,z,d-b]);
    return v[3]<0 ? scale(v,-1) : v;
  }
  function pose(m,p) {
    const r=mul(m,matrix(p));
    return [...r.slice(12,15),...quat([r[0],r[4],r[8],r[1],r[5],r[9],r[2],r[6],r[10]])];
  }
  function inverse(m) {
    const r=[m[0],m[4],m[8],0,m[1],m[5],m[9],0,m[2],m[6],m[10],0,0,0,0,1];
    r.splice(12,3,...scale(point(r,m.slice(12,15)),-1));
    return r;
  }
  function basis([a,b,c]) {
    const ab=sub(b,a), ac=sub(c,a), n=cross(ab,ac);
    const sides=[length(ab),length(ac),distance(b,c)];
    if (Math.min(...sides)<.08 || length(n)/Math.max(...sides)<.06)
      throw new Error("前三点太近或近乎共线，请换用分散的固定标记");
    const u=unit(ab), w=unit(n);
    return {origin:scale(add(add(a,b),c),1/3), axes:[u,cross(w,u),w]};
  }
  function fit(from,to) {
    // Three points span a plane. Align oriented normals, then solve the
    // centred 2D orthogonal Procrustes problem in that plane, without scale.
    const src=basis(from), dst=basis(to);
    let co=0,si=0;
    for (let i=0;i<3;i++) {
      const [a,b]=src.axes.map(v=>dot(v,sub(from[i],src.origin)));
      const [x,y]=dst.axes.map(v=>dot(v,sub(to[i],dst.origin)));
      co+=a*x+b*y; si+=a*y-b*x;
    }
    const [c,s]=unit([co,si]), [u,v,w]=dst.axes;
    const rotated=[add(scale(u,c),scale(v,s)),sub(scale(v,c),scale(u,s)),w];
    const m=[];
    for(let j=0;j<3;j++) {
      for(let i=0;i<3;i++) m.push(rotated.reduce((t,axis,k) => t+axis[i]*src.axes[k][j],0));
      m.push(0);
    }
    m.push(0,0,0,1);
    m.splice(12,3,...sub(dst.origin,point(m,src.origin)));
    return m;
  }

  const FIRST="请记录第 1 个基准点";
  const LOST="追踪中断，恢复后请重新配准";
  const retry="，请从第 1 点重来";
  // Limits are for the quality of visual alignment only, in metres/degrees.
  const limits=Object.freeze({baseline:.08,minAngle:12,rayGap:.010,fit:.010,check:.015});
  class Session {
    constructor(robotMarks,{maxTiltDeg=null}={}) {
      this.tracked=true;
      this.maxTiltDeg=maxTiltDeg;
      try {
        if (!Array.isArray(robotMarks)||robotMarks.length!==4) throw new Error("需提供四个工位基准点");
        this.marks=Array.from(robotMarks,xyz);
        basis(this.marks);
        if (this.marks.slice(0,3).some(p=>distance(p,this.marks[3])<.05))
          throw new Error("第 4 点必须独立于前三点");
        if (maxTiltDeg!==null && !(Number.isFinite(maxTiltDeg)&&maxTiltDeg>=0&&maxTiltDeg<=180))
          throw new Error("倾角容差无效");
      } catch(e) { this.invalid=e.message; }
      this.reset();
    }
    reset(reason=FIRST) {
      this.points=[]; this.preview=[]; this.ray=null; this.transform=null;
      this.fitMm=null; this.checkMm=null; this.tiltDeg=null; this.rayGapMm=null;
      this.reason=this.invalid || (!this.tracked ? LOST : reason);
      return this.status();
    }
    updateTracking(valid) {
      if (valid!==true) { this.tracked=false; return this.reset(LOST); }
      if (!this.tracked) { this.tracked=true; return this.reset(); }
      return this.status();
    }
    status() {
      const ready=!!(this.tracked && !this.invalid && this.transform && this.points.length===4);
      return {ready, count:this.points.length, reason:this.reason, aiming:!!this.ray,
        rayGapMm:this.rayGapMm, tiltDeg:this.tiltDeg, fitMm:this.fitMm, checkMm:this.checkMm,
        errorMm:this.fitMm===null ? null : Math.max(this.fitMm,this.checkMm||0),
        recorded:copy(this.points), preview:copy(this.preview),
        xrFromRobot:ready ? this.transform.slice() : null, robotFromXR:ready ? inverse(this.transform) : null};
    }
    reject(reason) {
      // Keep diagnostic residuals but do not retain an unchecked transform.
      this.points=[]; this.preview=[]; this.ray=null; this.transform=null;
      this.reason=reason+retry;
      return this.status();
    }
    capture(xrXYZ) {
      if (this.invalid||!this.tracked) return this.status();
      let p;
      try { p=xyz(xrXYZ); }
      catch(e) { return this.reset(e.message+retry); }
      if (this.points.length===4) return this.status();
      this.ray=null;
      if (!this.points.length) this.fitMm=this.checkMm=this.tiltDeg=null;
      this.points.push(p);
      const n=this.points.length;
      if (n<3) {
        this.reason="请记录第 "+(n+1)+" 个基准点";
      } else if (n===3) {
        try {
          this.transform=fit(this.marks,this.points);
          this.preview=this.marks.map(mark=>point(this.transform,mark));
          this.fitMm=1000*Math.max(...this.points.map((q,i)=>distance(q,this.preview[i])));
          this.tiltDeg=angle(this.transform[9]); // Robot +Z compared with XR +Y.
          if (!(this.fitMm<=limits.fit*1000)) return this.reject("前三点拟合偏差超过 10 mm");
          if (this.maxTiltDeg!==null && !(this.tiltDeg<=this.maxTiltDeg))
            return this.reject("竖直方向不符，请核对点序及坐标系");
          this.reason="请记录第 4 个独立验证点";
        } catch(e) { return this.reject(e.message); }
      } else {
        this.checkMm=1000*distance(this.preview[3],p);
        if (!(this.checkMm<=limits.check*1000)) return this.reject("独立验证点偏差超过 15 mm");
        this.reason="配准通过";
      }
      return this.status();
    }
    // Two independent observations of one stationary mark. Rejected second
    // rays retain the first ray so a user can improve their viewing angle.
    aim(origin,direction) {
      if (this.invalid||!this.tracked) return this.status();
      let o,v;
      try { o=xyz(origin); v=unit(xyz(direction)); }
      catch(e) { return this.reset(e.message+retry); }
      if (this.points.length===4) return this.status();
      const n=this.points.length+1;
      this.rayGapMm=null;
      if (!this.ray) {
        this.ray={o,v};
        this.reason="第 "+n+" 点已取第一束，横移后再瞄同一点";
        return this.status();
      }
      const {o:a,v:u}=this.ray;
      const delta=sub(o,a), c=dot(u,v);
      if (length(delta)<limits.baseline || angle(Math.abs(c))<limits.minAngle) {
        this.reason="视差太小，请横移并重瞄第 "+n+" 点";
        return this.status();
      }
      const s=(dot(u,delta)-c*dot(v,delta))/(1-c*c);
      const t=(c*dot(u,delta)-dot(v,delta))/(1-c*c);
      if (!(s>0 && t>0)) {
        this.reason="射线未在前方相交，请重瞄第 "+n+" 点";
        return this.status();
      }
      const p=add(a,scale(u,s)), q=add(o,scale(v,t));
      this.rayGapMm=distance(p,q)*1000;
      if (!(this.rayGapMm<=limits.rayGap*1000)) {
        this.reason="两束射线相差超过 10 mm，请重瞄第 "+n+" 点";
        return this.status();
      }
      return this.capture(scale(add(p,q),.5));
    }
  }
  const api=Object.freeze({Session,point,pose,quat,matrix,mul,limits});
  if (typeof module!=="undefined" && module.exports) module.exports=api;
  else root.S5Registration=api;
})(globalThis);
