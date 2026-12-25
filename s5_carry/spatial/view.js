/* Standalone WebGL 2 stereo world and a small head-relative camera ribbon.
   Positions in metres in the common mid-shoulder frame. No camera motion is recorded. */
(function(){
"use strict";
const {mul,point,matrix}=S5Registration, C=['#67f2ce','#80c9ff'], TINT=[[.34,1,.8],[.33,.76,1]];
const I=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];
const add=(a,b)=>a.map((x,i)=>x+b[i]),sub=(a,b)=>a.map((x,i)=>x-b[i]),scale=(a,s)=>a.map(x=>x*s);
const unit=a=>scale(a,1/Math.max(1e-9,Math.hypot(...a)));
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const dot=(a,b)=>a.reduce((v,x,i)=>v+x*b[i],0);
function look(p,t){
  const z=unit(sub(p,t)),x=unit(cross([0,0,1],z)),y=cross(z,x);
  return [x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,-dot(p,x),-dot(p,y),-dot(p,z),1];
}
function perspective(){
  const f=1/Math.tan(.56);
  return [f*9/16,0,0,0,0,f,0,0,0,0,-1.006, -1,0,0,-.05015,0];
}
function stroke(c,points,color,w=2){
  c.beginPath();for(const p of points)c.lineTo(...p);c.strokeStyle=color;c.lineWidth=w;c.stroke();
}
function box(c,x,y,w,h,r,fill,stroke=null){
  c.beginPath();c.roundRect(x,y,w,h,r);if(fill){c.fillStyle=fill;c.fill()}
  if(stroke){c.strokeStyle=stroke;c.lineWidth=1.7;c.stroke()}
}
function txt(c,x,y,text,s=21,color='#eef6ff',align='left',weight=500){
  c.fillStyle=color;c.font=weight+' '+s+'px "Microsoft YaHei", sans-serif';c.textAlign=align;
  c.textBaseline='middle';c.fillText(text,x,y)
}
function circle(c,x,y,r,color,filled=false){
  c.beginPath();c.arc(x,y,r,0,Math.PI*2);
  if(filled){c.fillStyle=color;c.fill()}else{c.strokeStyle=color;c.lineWidth=2;c.stroke()}
}
function measure(c,packet,i,x,y,w,h){
  const {depth,pixels}=packet.meta,z=depth?.[i],p=pixels?.[i],color=i===0?'#fff':C[i-1];
  if(!p||!Number.isFinite(z))return;
  const a=x+w*(p[0]+.5)/848,b=y+h*(p[1]+.5)/480;
  const dx=Math.max(x+80,Math.min(x+w-80,a+(i===0?70:-42)));
  const dy=i?y+h-34:Math.max(94,b-157);
  const line=[[a,b+(i?15:-17)],[dx,dy+(i?-20:20)]];
  stroke(c,line,'#081521ac',4);stroke(c,line,color,1.5);
  circle(c,a,b,i?9:11,'#081521');circle(c,a,b,i?7:9,color);circle(c,a,b,3,color,true);
  box(c,dx-71,dy-20,142,40,18,'#061724ee',color+'85');
  txt(c,dx,dy+1,'深度 '+Math.round(z*100)+' cm',18,color,'center',650)
}
function camera(c,packet,i,x,y,w,h,reading=true){
  const im=packet?.frames?.[i],color=C[i-1];
  c.save();
  if(i){c.shadowColor='#03070b80';c.shadowBlur=16;box(c,x,y,w,h,18,'#0b1722');c.shadowBlur=0;c.clip()}
  if(im)c.drawImage(im,x,y,w,h);
  else{box(c,x,y,w,h,16,'#0c1926');txt(c,x+w/2,y+h/2,'画面不可用',22,'#ffcb8e','center')}
  if(im&&reading)measure(c,packet,i,x,y,w,h);
  if(i){
    box(c,x+11,y+11,104,40,13,'#04141fed');
    txt(c,x+63,y+31,i===1?'L   左腕':'R   右腕',20,color,'center',650);
    if(im&&reading&&packet.meta.source==='real-1225'&&!packet.meta.depth?.[i]){
      box(c,x+10,y+h-43,122,32,12,'#081420e8');txt(c,x+20,y+h-27,'深度缺帧',17,'#ffc285');
    }
  }
  c.restore();if(i)box(c,x,y,w,h,18,null,color+'dd')
}
function fusionHud(c,s){
  const p=s.frame,d=s.pose,cam=s.view==='video',sample=p?.meta.example,field=s.mode==='field';
  if(cam&&p)camera(c,p,0,0,0,1600,900);
  const veil=c.createLinearGradient(0,0,0,900);
  for(const [k,color] of [[0,'#030d19ad'],[.19,'#06121a00'],[.58,'#06121a00'],[1,'#020b17bc']])veil.addColorStop(k,color);
  c.fillStyle=veil;c.fillRect(0,0,1600,900);
  box(c,32,29,342,55,26,'#041523eb','#89b5cc70');
  circle(c,58,56,5,sample?'#ffc578':C[0],true);
  txt(c,76,57,(sample?'合成测试':field?'现场预览':'实机回放')+'   /   '+(cam?'三路视频':s.detail?'深度采样':'空间融合'),23,'#f2fbff','left',600);
  if(p){
    box(c,1308,29,260,55,26,'#041523eb');
    txt(c,1438,56,field?'已配对    #'+p.i:(s.playing?'播放':'暂停')+'   '+p.t.toFixed(2)+' s    #'+p.i,21,'#e6f6ff','center');
  }
  const msg=s.issue||(!p?'准备同步画面':d?.waitRelease?'请松开两侧握后重新接管':null);
  if(msg){
    box(c,489,29,622,55,26,'#051425f2','#fdd8a2b0');
    txt(c,800,56,msg,23,'#ffcf96','center',600)
  }
  if(p&&s.mini){
    for(const j of [0,1]){
      const x=j?1196:32,y=618;
      camera(c,p,j+1,x,y,372,210,false);
      const z=p.meta.depth?.[j+1];
      if(Number.isFinite(z)){
        const a=p.meta.pixels[j+1],u=x+372*(a[0]+.5)/848,v=y+210*(a[1]+.5)/480;
        circle(c,u,v,6,'#072031');circle(c,u,v,4,C[j]);circle(c,u,v,1.6,C[j],true);
        box(c,x+213,y+159,147,39,13,'#031421ed');
        txt(c,x+286,y+179,'深度 '+Math.round(z*100)+' cm',19,C[j],'center',600)
      }
      box(c,x,y+216,372,41,13,'#041420e8',C[j]+'50');
      const on=d?.active[j], gap=d?.wanted?.[j];
      const line=on?'偏移 '+Math.round(d.lag[j])+' mm    '+Math.round(d.twist[j])+'°    '+(gap==null?'重锚':'请求 '+Math.round(gap)+' mm'):
        (j?'右手':'左手')+'   /   松握';
      txt(c,x+186,y+237,line,19,on?'#ecd6ff':'#b5cdd9','center',600)
    }
  }
  const active=d?.active.some(Boolean);
  box(c,474,780,652,92,22,'#051522e8','#91bed657');
  if(active){
    const side=d.active.every(Boolean)?'双手':d.active[0]?'左手':'右手';
    txt(c,800,809,side+'目标预览    ·    松握清除    ·    无实机输出',23,'#e3c5ff','center',650)
  }else txt(c,800,809,'侧握预览目标    ·    扳机调爪距    ·    无实机输出',22,'#effaff','center',600);
  const quality=field?(sample?'合成腕力与相机':'静态补偿外力，缺测不显示箭头'):
    (sample?'模拟关节与腕力':'腕力未补偿')+'    /    工具位置估算';
  txt(c,800,847,quality+'    /    缺深度处仅有视频',19,'#b8cfe1','center')
}
function hud(canvas,s){
  const c=canvas.getContext('2d'),p=s.frame,cam=s.view==='video'&&!s.ar,ar=s.ar;
  c.clearRect(0,0,1600,900);
  if(s.mode==='fusion'||s.fusedField){fusionHud(c,s);return}
  if(cam&&p){
    camera(c,p,0,0,0,1600,900,false);
    const g=c.createLinearGradient(0,0,0,900);
    for(const [k,col] of [[0,'#04111eab'],[.24,'#04111e00'],[.6,'#04111e00'],[1,'#04111ec7']])g.addColorStop(k,col);
    c.fillStyle=g;c.fillRect(0,0,1600,900);
    measure(c,p,0,0,0,1600,900)
  }
  const data=s.pose, reg=s.reg, calibrating=ar&&!reg?.ready;
  const src=s.mode==='record'?'实机回放  ·  只读':s.mode==='sim'?(ar?'透视练习  ·  仿真':'双手练习  ·  仿真'):
      (data?.example||p?.meta.example||s.example?'合成测试  ·  仅预览':'现场反馈  ·  仅预览');
  if(s.mini!==false&&p&&!calibrating&&(cam||p.frames.some(Boolean))){
    if(cam){
      for(const j of [0,1])camera(c,p,1+j,290+j*557,607,464,262);
    }else{
      const size=ar?295:325;
      for(const j of [0,1])camera(c,p,1+j,j?1570-size:30,868-size*.566,size,size*.566,false);
      if(!ar)camera(c,p,0,643,684,314,178,false);
    }
  }
  if(!ar){
    box(c,30,26,274,50,24,'#081623e8','#65839480');
    circle(c,56,51,5,'#78edcc',true);txt(c,73,52,src,21);
    const line=p&&s.mode==='record'?p.t.toFixed(2)+' s     #'+String(p.i).padStart(3,'0'):
      s.mode==='field'?'无实机输出':'05   /   独立侧握';
    box(c,1330,26,240,50,24,'#081623e8');txt(c,1450,52,line,20,'#cde4f4','center');
  }
  if(calibrating){
    box(c,437,50,726,162,23,'#081522ee','#7099ac');
    txt(c,800,81,src+'    /    工位配准 '+reg.count+' / 4',23,C[0],'center',650);
    txt(c,800,125,reg.reason,29,'#fff','center',600);
    txt(c,800,172,'瞄准 '+s.markLabel+'    A 取点    ·    横移后再按 A    ·    B 重置',22,'#d7ebff','center');
    return
  }
  if(ar){
    box(c,465,40,670,54,22,'#081522ed');
    txt(c,800,67,src+'     独立点偏差 '+reg.checkMm.toFixed(1)+' mm     B 重新配准',21,C[0],'center')
  }
  if(!cam&&s.mode==='record'){
    box(c,402,27,796,48,18,'#081623eb');
    txt(c,800,51,'实测关节重建至法兰   ·   顶视点云单姿态估计   ·   腕力未补偿',22,'#d4e5f2','center')
  }
  if(data){
    for(const j of [0,1]){
      const x=ar?421+j*395:36+j*1184;
      const clocked=data.active[j], f=data.force?.[j],g=data.gaps?.[j],want=data.wanted?.[j];
      const state=clocked?(s.mode==='field'?'意图':'跟随'):data.waitRelease?'等待':'保持';
      const tail=Number.isFinite(g)?'爪距 '+g.toFixed(0)+' mm':f?'腕力 '+Math.hypot(...f).toFixed(1)+' N':'腕力未知';
      const note=clocked&&data.lag[j]!=null?'差 '+Math.round(data.lag[j])+' mm · '+Math.round(data.twist[j])+'°':'';
      const y=ar?561:105;
      box(c,x,y,345,clocked?83:49,17,'#061622e0',C[j]+'66');
      txt(c,x+17,y+25,(j?'右':'左')+'  '+state,22,C[j],'left',650);
      txt(c,x+326,y+25,tail,20,'#eff6fb','right');
      if(clocked)txt(c,x+17,y+60,note+(want==null?'':'   请求 '+Math.round(want)+' mm'),18);
    }
  }
  const signal=s.issue||(!p&&cam?(s.mode==='field'?'等待与末端同步的相机':'等待相机'):null);
  if(signal||data){
    const title=signal||data.status, hint=signal?'连接恢复后松开两侧握':data.hint;
    const warn=!!signal||['waiting','limited','blocked'].includes(data?.state);
    const y=ar?114:cam?80:27;
    box(c,445,y,710,86,22,'#071726ed',warn?'#ffcf8d8c':'#526981b0');
    txt(c,800,y+27,title?.slice(0,34),24,warn?'#ffcf8d':C[0],'center',650);
    txt(c,800,y+61,hint?.slice(0,38),19,'#d8e7f4','center')
  }
}
function geometry(s){
  const list=[];
  function tri(a,b,c,color){for(const v of [a,b,c])list.push(...v,...color)}
  function rod(a,b,r,color,tip=false){
    const d=unit(sub(b,a));if(Math.hypot(...d)<.1)return;
    const x=unit(cross(d,Math.abs(d[2])<.8?[0,0,1]:[0,1,0])),y=cross(d,x);
    const edge=t=>add(scale(x,r*Math.cos(t)),scale(y,r*Math.sin(t)));
    let e=edge(0);
    for(let i=1;i<=8;i++){
      const f=edge(i*Math.PI/4);
      if(tip)tri(add(a,e),add(a,f),b,color);
      else {tri(add(a,e),add(a,f),add(b,f),color);tri(add(a,e),add(b,f),add(b,e),color)}
      e=f
    }
  }
  const ball=(p,r,col)=>{for(const sign of [1,-1])rod(p,add(p,[0,0,sign*r]),r,col,true)};
  if(s.ar&&!s.reg.ready){
    for(const p of s.reg.recorded)ball(p,.009,TINT[0]);
    if(s.ray)rod(s.ray.o,add(s.ray.o,scale(s.ray.d,2.3)),.0015,[.97,.86,.5]);
    return new Float32Array(list)
  }
  if(s.ar)for(const p of s.marks)ball(p,.005,[.44,.74,.86]);
  const data=s.pose;
  if(!data?.actual)return new Float32Array(list);
  function jaws(pose,gap,col,r){
    if(!Number.isFinite(gap))return;
    const t=matrix(pose),a=point(t,[-gap/2000,0,0]),b=point(t,[gap/2000,0,0]);
    rod(a,b,r*.5,col);
    for(const sign of [-1,1]){
      const u=sign*gap/2000;
      rod(point(t,[u,-.016,0]),point(t,[u,.016,0]),r,col)
    }
  }
  for(const j of [0,1]){
    const color=TINT[j],a=data.actual[j],p=a.slice(0,3);
    if(s.mode==='fusion'||s.fusedField){
      const anchor=S5Fusion.badge(s.frame.meta,data,j);
      rod(p,anchor.b,.00165,[.035,.09,.14]);rod(p,anchor.b,.00115,color);
      const t=s.frame.meta.top_T;
      let prev;
      for(let k=0;k<=28;k++){
        const v=k*Math.PI/14,b=p.map((x,i)=>x+.016*(t[i][0]*Math.cos(v)+t[i][1]*Math.sin(v)));
        if(prev)rod(prev,b,.00135,color);prev=b
      }
    }
    ball(p,.007,color);jaws(a,data.gaps[j],color,.002);
    const f=data.force?.[j];
    if(f?.length===3&&f.every(Number.isFinite)&&Math.hypot(...f)>.1){
      const dir=unit(f),b=add(p,scale(dir,Math.min(.18,.025+.011*Math.hypot(...f))));
      const base=add(b,scale(dir,-.021));rod(p,base,.0038,[1,.69,.19]);rod(base,b,.010,[1,.77,.27],true)
    }
    if(!data.active[j]||!data.target?.[j])continue;
    const goal=data.target[j],q=goal.slice(0,3),purple=[.84,.63,1];
    jaws(goal,data.wanted[j],purple,.0018);
    const m=matrix(goal);
    if(s.mode==='fusion'||s.fusedField){
      const span=(data.wanted[j]??60)/2000;
      const local=v=>point(m,v);
      const ink=(u,v,r=.004)=>{rod(local(u),local(v),r+.0016,[.15,.06,.25]);rod(local(u),local(v),r,[.89,.69,1])};
      ink([-span,0,-.055],[span,0,-.055]);
      for(const x of [-span,span]){
        ink([x,0,-.055],[x,0,0]);ink([x,-.016,0],[x,.016,0]);
      }
      ink([0,0,-.055],[0,0,-.079],.008);
    }
    for(const k of [0,1,2]){
      const v=[0,0,0];v[k]=.024;rod(q,point(m,v),.0013,purple)
    }
    if(Math.hypot(...sub(q,p))>.003){rod(p,q,.0017,purple);ball(q,.005,purple)}
  }
  return new Float32Array(list)
}
class Renderer{
  constructor(canvas,xr=false){
    this.canvas=canvas;
    const gl=this.gl=canvas.getContext('webgl2',{alpha:true,antialias:true,xrCompatible:xr,depth:true,premultipliedAlpha:true});
    if(!gl)throw Error('需要 WebGL 2');
    const pr=this.prog=gl.createProgram();
    const shader=(t,src)=>{
      const sh=gl.createShader(t);gl.shaderSource(sh,'#version 300 es\n'+src);gl.compileShader(sh);
      if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(sh));
      gl.attachShader(pr,sh);gl.deleteShader(sh);
    };
    shader(gl.VERTEX_SHADER,
      'layout(location=0)in vec3 p; layout(location=1)in vec3 rgb;layout(location=2)in float id;layout(location=3)in vec3 n;'+
      'uniform int mode;uniform mat4 mvp,body[32];uniform float size;uniform bool crop;out vec3 v;out vec2 uv;'+
      'void main(){vec4 q=vec4(p,1.);v=rgb;uv=vec2(0.);if(mode==1){int i=int(id)-44;'+
      'if(crop && i%16>6){gl_Position=vec4(2.,2.,2.,1.);return;}q=body[i]*q;vec3 N=normalize(mat3(body[i])*n);'+
      'float light=.62+.38*max(dot(N,normalize(vec3(-.4,-.5,1.))),0.)+.14*max(dot(N,vec3(0.,1.,0.)),0.);v=light*rgb+vec3(.12)*pow(max(N.z,0.),14.);}'+
      'if(mode==3){uv=vec2(.5+.5*p.x,.5-.5*p.y);}gl_Position=mvp*q;gl_PointSize=clamp(size/max(.22,gl_Position.w),2.,18.);}'
    );
    shader(gl.FRAGMENT_SHADER,
      'precision highp float;uniform highp int mode;in vec3 v;in vec2 uv;uniform sampler2D sheet;out vec4 color;void main(){'+
      'if(mode==3){color=texture(sheet,uv);if(color.a<.005)discard;}else{if(mode==0&&length(gl_PointCoord-.5)>.5)discard;color=vec4(v,1.);}}'
    );
    gl.linkProgram(pr);
    if(!gl.getProgramParameter(pr,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(pr));
    gl.useProgram(pr);
    this.loc=Object.fromEntries(['mvp','size','mode','crop','body[0]'].map(k=>[k,gl.getUniformLocation(pr,k)]));
    this.cloud=this.buffer();this.art=this.buffer();this.arm=this.buffer(true);this.quad=this.buffer();
    this.quad.set(new Float32Array([-1,-1,0,0,0,0,1,-1,0,0,0,0,-1,1,0,0,0,0,1,1,0,0,0,0]));
    this.panel=document.createElement('canvas');this.panel.width=1600;this.panel.height=900;
    const texture=this.sheet=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,texture);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
    for(const axis of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,axis,gl.CLAMP_TO_EDGE);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL,true);
    gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
    this.badges=[0,1].map(()=>{
      const img=document.createElement('canvas');img.width=396;img.height=90;
      return {img,texture:gl.createTexture()}
    })
  }
  buffer(arm=false){
    const g=this.gl,v=g.createVertexArray(),b=g.createBuffer();
    g.bindVertexArray(v);g.bindBuffer(g.ARRAY_BUFFER,b);
    (arm?[1,7,0,4]:[0,3]).forEach((o,i)=>{
      g.enableVertexAttribArray(i);g.vertexAttribPointer(i,i===2?1:3,g.FLOAT,false,arm?40:24,4*o)
    });
    return {count:0,set(a){g.bindBuffer(g.ARRAY_BUFFER,b);g.bufferData(g.ARRAY_BUFFER,a,arm?g.STATIC_DRAW:g.DYNAMIC_DRAW);this.count=a.length/(arm?10:6)},
      draw(t){if(this.count){g.bindVertexArray(v);g.drawArrays(t,0,this.count)}}}
  }
  update(s,stamp=performance.now()){
    const gl=this.gl;
    const original=s;
    const fusedField=s.mode==='field'&&!s.ar&&s.view==='space'&&s.frame?.z16&&s.frame?.rays&&
                     s.frame.meta.topVerified&&s.frame.meta.reference&&s.pose?.tcpVerified;
    if(fusedField)s={...s,fusedField:true,rays:s.frame.rays};
    // /capture and /step are independent requests. A live image is usable
    // only near its TCP sample. Never draw a previous CAD pose under new force.
    if(s.mode==='field'&&s.frame&&!fusedField){
      const dt=1000*(s.frame.t-s.pose?.fieldTime);
      if(!Number.isFinite(dt)||Math.abs(dt)>25||
        s.frame.meta.cameraDtMs.some(v=>v!==null&&Math.abs(dt+v)>25)){
        s={...s,frame:null,dirty:!!this.seen||s.dirty}
      }
    }
    this.composite=!!((s.mode==='fusion'||fusedField)&&s.view==='space'&&s.frame?.frames[0]&&s.frame.z16&&s.rays);
    if(this.composite){
      this.depth??=new S5Fusion.DepthView(gl);this.depth.upload(s)
    }
    if(s.frame!==this.seen){this.seen=s.frame;this.cloud.set(s.frame?.cloud||new Float32Array(0));s.dirty=true}
    if(s.mode==='fusion'||fusedField)s=S5Fusion.paired(s);
    this.labels=!!(this.composite&&s.pose?.actual);
    if(this.labels)for(const j of [0,1]){
      const b=this.badges[j],vector=s.pose.force[j],f=fusedField?(vector?Math.hypot(...vector):null):s.pose.rawN[j];
      b.matrix=S5Fusion.badge(s.frame.meta,s.pose,j).matrix;
      const caption=(j?'R':'L')+(fusedField?'   外力   ':'   原始力   ')+(Number.isFinite(f)?f.toFixed(1)+' N':'未知');
      if(b.last===caption)continue;
      b.last=caption;const c=b.img.getContext('2d');
      c.clearRect(0,0,396,90);box(c,3,3,390,84,33,'#031420ed',C[j]);
      txt(c,198,47,caption,38,C[j],'center',650);
      gl.bindTexture(gl.TEXTURE_2D,b.texture);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
      gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,b.img);
    }
    gl.bindTexture(gl.TEXTURE_2D,this.sheet);
    const visible=s.ar||s.view==='space';
    if(visible)this.art.set(geometry(s));
    this.bodies=fusedField||['fusion','record'].includes(s.mode)?s.frame?.meta.bodies:s.pose?.bodies;
    this.arms=visible&&this.bodies?.length===512&&(!s.ar||s.mode==='sim'&&s.reg.ready);
    this.space=visible;
    if(this.arms){
      gl.uniformMatrix4fv(this.loc['body[0]'],false,this.bodies);gl.uniform1i(this.loc.crop,s.mode==='sim'?0:1)
    }
    if(s.dirty||this.hudTime==null||stamp-this.hudTime>=48){
      hud(this.panel,s);this.hudTime=stamp;original.dirty=false;
      gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,this.panel);
    }
  }
  clear(ar){
    const g=this.gl;g.clearColor(...(ar?[0,0,0,0]:[.026,.052,.083,1]));
    g.clear(g.COLOR_BUFFER_BIT|g.DEPTH_BUFFER_BIT)
  }
  draw(scene,screen,size=7,h=900,xr=false){
    const gl=this.gl,l=this.loc;
    gl.uniform1f(l.size,size);gl.disable(gl.BLEND);gl.enable(gl.DEPTH_TEST);
    if(this.space){
      if(this.composite){
        this.depth.draw(scene,h,xr);
        gl.useProgram(this.prog);
        // Keep the measured texture dominant. Depth inspection exposes
        // the entire reconstructed model and the residual registration error.
        gl.enable(gl.BLEND);gl.blendColor(0,0,0,this.depth.inspect?.88:.13);
        gl.blendFunc(gl.CONSTANT_ALPHA,gl.ONE_MINUS_CONSTANT_ALPHA);
      }
      gl.uniformMatrix4fv(l.mvp,false,scene);
      if(this.arms){gl.uniform1i(l.mode,1);this.arm.draw(gl.TRIANGLES)}
      if(this.composite){
        gl.disable(gl.BLEND);gl.disable(gl.DEPTH_TEST);
        gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA)
      }
      if(!this.ar&&!this.composite){gl.uniform1i(l.mode,0);this.cloud.draw(gl.POINTS)}
      gl.uniform1i(l.mode,2);this.art.draw(gl.TRIANGLES)
    }
    gl.enable(gl.BLEND);gl.disable(gl.DEPTH_TEST);
    if(this.labels)for(const b of this.badges){
      gl.bindTexture(gl.TEXTURE_2D,b.texture);
      gl.uniformMatrix4fv(l.mvp,false,mul(scene,b.matrix));gl.uniform1i(l.mode,3);
      this.quad.draw(gl.TRIANGLE_STRIP)
    }
    gl.bindTexture(gl.TEXTURE_2D,this.sheet);
    gl.uniformMatrix4fv(l.mvp,false,screen);gl.uniform1i(l.mode,3);this.quad.draw(gl.TRIANGLE_STRIP)
  }
  desktop(s){
    const g=this.gl;this.ar=false;g.bindFramebuffer(g.FRAMEBUFFER,null);g.viewport(0,0,1600,900);
    this.clear(false);this.update(s);
    if(this.composite){
      const orbit=s.mode==='field'?{...s.orbit,elev:s.orbit.elev-.64}:s.orbit;
      this.draw(S5Fusion.desktop(s.frame.meta.top_T,orbit,s.frame.meta.example),I);return
    }
    const {yaw,elev,range}=s.orbit,center=s.mode==='sim'?[.47,0,-.23]:[.78,0,-.29];
    const eye=add(center,scale([-Math.cos(yaw)*Math.cos(elev),Math.sin(yaw)*Math.cos(elev),Math.sin(elev)],range));
    this.draw(mul(perspective(),look(eye,center)),I,s.mode==='sim'?9:7)
  }
  xr(s,viewer,layer,anchor){
    this.ar=s.ar;
    const gl=this.gl;gl.bindFramebuffer(gl.FRAMEBUFFER,layer.framebuffer);
    this.clear(s.ar);this.update(s);
    // The heads-up strip is a finite binocular plane. Everything else uses
    // each eye's exact XRView pose, including translations after calibration.
    const panel=mul(viewer.transform.matrix,[.88,0,0,0,0,.495,0,0,0,0,1,0,0,-.02,-1.24,1]);
    for(const eye of viewer.views){
      const v=layer.getViewport(eye);gl.viewport(v.x,v.y,v.width,v.height);
      const vp=mul(eye.projectionMatrix,eye.transform.inverse.matrix);
      this.draw(mul(vp,anchor||I),mul(vp,panel),s.mode==='sim'?7:6,v.height,true)
    }
  }
}
window.SpatialRenderer=Renderer;
})();
