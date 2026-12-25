/* Colour and metric Z share one capture. Angular RGB is a depth-free
 * backdrop. Each measured pixel has its own projection in each eye. */
(function(root){
'use strict';
const {mul,point}=S5Registration;
const column=m=>m[0].flatMap((_,j)=>m.map(row=>row[j]));
function cameraView(t){
  const r=t.slice(0,3), p=r.map(row=>row[3]);
  return [...r.flatMap(row=>[row[0],row[1],row[2],0]),
    ...[0,1,2].map(i=>-r.reduce((s,row,k)=>s+p[k]*row[i],0)),1]
}
function desktop(t,{yaw,elev,range},sample=false){
  const y=Math.sin(yaw),c=Math.cos(yaw),e=Math.sin(elev),d=Math.cos(elev);
  // Fixed optical centre. A drag looks around without simulating translation.
  const pan=[c,-y*e,-y*d,0,0,d,-e,0,y,c*e,c*d,0,0,0,0,1];
  const f=(sample?1.79:2.05)/Math.max(.64,Math.min(1.44,range));
  return mul([f*9/16,0,0,0,0,-f,0,0,0,sample?.19:-.17,1.006,1,0,0,-.05015,0],mul(pan,cameraView(t)))
}
const vert=`#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
uniform mat4 optical;
uniform sampler2D rays;
uniform usampler2D depth;
uniform int layer;
uniform float scale;
uniform bool inspect;
out vec3 ray;
out vec2 uv;
void main(){
 if(layer==0){
   vec2 q=vec2((gl_VertexID&1)*2-1,(gl_VertexID>>1)*2-1);
   gl_Position=vec4(q,.9999,1.);
   mat4 inv=inverse(optical);
   vec4 a=inv*vec4(q,-1.,1.),b=inv*vec4(q,1.,1.);
   ray=b.xyz*a.w-a.xyz*b.w;
   return;
 }
 ivec2 p=ivec2(gl_VertexID%848, gl_VertexID/848);
 float z=float(texelFetch(depth,p,0).r)*.001;
 if(z<.15||z>4.5|| (inspect && ((p.x|p.y)&1)==1)){
   gl_Position=vec4(2.,2.,2.,1.);gl_PointSize=1.;return;
 }
 vec2 xy=texelFetch(rays,p,0).xy;
 ray=vec3(xy,1.);
 gl_Position=optical*vec4(ray*z,1.);
 uv=(vec2(p)+.5)/vec2(848.,480.);
 gl_PointSize=clamp(scale*(inspect?1.30:1.14)*z/max(.05,gl_Position.w),1.,8.);
}`;
const frag=`#version 300 es
precision highp float;
precision highp int;
uniform sampler2D photo;
uniform int layer;
uniform bool inspect;
uniform vec4 lens,d0,d1;
uniform float backdrop;
in vec3 ray;
in vec2 uv;
out vec4 color;
void main(){
 if(layer==0){
   if(ray.z<=0.)discard;
   vec2 p=ray.xy/ray.z;
   float r=dot(p,p);
   if(r>2.1)discard;
   float a=(1.+r*(d0.x+r*(d0.y+r*d1.x)))/(1.+r*(d1.y+r*(d1.z+r*d1.w)));
   vec2 v=p*a+2.*p.x*p.y*d0.zw+(vec2(r)+2.*p*p)*d0.wz;
   vec2 st=(v*lens.xy+lens.zw+.5)/vec2(848.,480.);
   if(any(lessThan(st,vec2(0.)))||any(greaterThan(st,vec2(1.)))) discard;
   float margin=min(min(st.x,1.-st.x),min(st.y,1.-st.y));
   color=vec4(mix(vec3(.024,.047,.068),texture(photo,st).rgb*backdrop,smoothstep(0.,.036,margin)),1.);
 }else{
   if(inspect&&length(gl_PointCoord-.5)>.5)discard;
   color=vec4(texture(photo,uv).rgb,1.);
 }
}`;
class DepthView{
  constructor(gl){
    this.gl=gl;this.vao=gl.createVertexArray();
    const pr=this.pr=gl.createProgram();
    for(const [type,text] of [[gl.VERTEX_SHADER,vert],[gl.FRAGMENT_SHADER,frag]]){
      const sh=gl.createShader(type);gl.shaderSource(sh,text);gl.compileShader(sh);
      if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(sh));
      gl.attachShader(pr,sh);gl.deleteShader(sh)
    }
    gl.linkProgram(pr);if(!gl.getProgramParameter(pr,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(pr));
    this.loc=Object.fromEntries(['layer','scale','optical','rays','photo','depth','inspect','lens','d0','d1','backdrop']
      .map(key=>[key,gl.getUniformLocation(pr,key)]));
    this.textures=[1,2,3].map(i=>{
      const t=gl.createTexture();gl.activeTexture(gl.TEXTURE0+i);gl.bindTexture(gl.TEXTURE_2D,t);
      for(const k of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,k,gl.CLAMP_TO_EDGE);
      for(const k of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,k,i===1?gl.LINEAR:gl.NEAREST);
      return t
    });
    gl.activeTexture(gl.TEXTURE0)
  }
  upload(s){
    const g=this.gl, p=s.frame;
    this.inspect=s.detail;
    if(p===this.frame&&this.table===s.rays)return;
    this.frame=p;
    g.activeTexture(g.TEXTURE1);
    g.texImage2D(g.TEXTURE_2D,0,g.RGBA,g.RGBA,g.UNSIGNED_BYTE,p.frames[0]);
    g.activeTexture(g.TEXTURE2);
    g.texImage2D(g.TEXTURE_2D,0,g.R16UI,848,480,0,g.RED_INTEGER,g.UNSIGNED_SHORT,p.z16);
    if(this.table!==s.rays){
      this.table=s.rays;g.activeTexture(g.TEXTURE3);
      g.texImage2D(g.TEXTURE_2D,0,g.RG32F,848,480,0,g.RG,g.FLOAT,s.rays)
    }
    g.activeTexture(g.TEXTURE0);
    this.T=column(p.meta.top_T);
    const k=p.meta.K;
    this.k=[k[0][0],k[1][1],k[0][2],k[1][2]];
    this.d=p.meta.D
  }
  draw(scene,viewport,xr){
    const g=this.gl,l=this.loc;
    g.useProgram(this.pr);g.bindVertexArray(this.vao);
    const m=mul(scene,this.T);
    g.uniformMatrix4fv(l.optical,false,m);
    g.uniform1i(l.photo,1);g.uniform1i(l.depth,2);g.uniform1i(l.rays,3);
    g.uniform4fv(l.lens,this.k);
    g.uniform4fv(l.d0,this.d.slice(0,4));g.uniform4fv(l.d1,this.d.slice(4,8));
    g.uniform1i(l.inspect,this.inspect?1:0);
    // No stereo depth for missing pixels. Suppress the flat surround
    // progressively when the viewer moves away from the camera origin.
    const lateral=Math.hypot(m[12],m[13],m[15]);
    g.uniform1f(l.backdrop,this.inspect?.03:xr?Math.max(.04,1-5*Math.max(0,lateral-.054)):1);
    g.uniform1f(l.scale,.5*viewport*Math.hypot(m[1],m[5],m[9])/this.k[1]);
    g.disable(g.DEPTH_TEST);g.uniform1i(l.layer,0);g.drawArrays(g.TRIANGLE_STRIP,0,4);
    g.enable(g.DEPTH_TEST);g.uniform1i(l.layer,1);g.drawArrays(g.POINTS,0,848*480)
  }
}
// Use this displayed frame's force, flanges and nominal references even
// when a later controller response is in flight. No playback drives an arm.
function paired(s){
  const p=s.frame,m=p?.meta,d=s.pose;
  if(!m?.reference)return {...s,pose:null};
  const a=m.reference,active=d?.active||[false,false];
  const lag=active.map((yes,i)=>yes&&d.target?1000*Math.hypot(...a.actual[i].slice(0,3).map((v,k)=>v-d.target[i][k])):0);
  return {...s,pose:{...d,...a,active,lag,gaps:[null,null],force:a.force||[null,null]}}
}
function badge(m,data,j){
  const xy=m.top_T, p=data.actual[j].slice(0,3);
  const right=xy.slice(0,3).map(row=>row[0]),down=xy.slice(0,3).map(row=>row[1]);
  const q=p.map((v,k)=>v+(j?1:-1)*.114*right[k]-.148*down[k]-.022*xy[k][2]);
  const b=q.map((v,k)=>v+.025*down[k]);
  return {p,q,b,matrix:[...right.map(v=>.099*v),0,...down.map(v=>-.0225*v),0,0,0,0,0,...q,1]}
}
let rayKey,fieldTable;
// Brown-Conrady inverse, matching the integer-centred colour pixels in
// sensors.Field. Compute once per lens, never reuse the archive's rays.
function fieldRays({K,D}){
  const key=JSON.stringify([K,D]);
  if(key===rayKey)return fieldTable;
  const table=new Float32Array(848*480*2);
  const [a,b,p,q,c,d,e,f]=D;
  for(let v=0,i=0;v<480;v++)for(let u=0;u<848;u++){
    const X=(u-K[0][2])/K[0][0],Y=(v-K[1][2])/K[1][1];
    let x=X,y=Y;
    for(let it=0;it<5;it++){
      const r=x*x+y*y,h=(1+r*(d+r*(e+r*f)))/(1+r*(a+r*(b+r*c)));
      const dx=2*p*x*y+q*(r+2*x*x),dy=p*(r+2*y*y)+2*q*x*y;
      x=h*(X-dx);y=h*(Y-dy)
    }
    if(!Number.isFinite(x+y))throw Error('无效相机参数');
    table[i++]=x;table[i++]=y
  }
  rayKey=key;fieldTable=table;return table
}
root.S5Fusion={DepthView,desktop,paired,badge,fieldRays};
})(globalThis);
