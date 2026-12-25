'use strict';
const $=id=>document.getElementById(id),regAPI=S5Registration;
const {point,pose,matrix,quat,mul}=regAPI;
const keys=new Set(),clock=()=>performance.now();
const state={ar:false,mode:'record',view:'video',dirty:true,playing:false,time:14.913,
  mini:true,issue:'',reg:null,frame:null,pose:null,epoch:0,until:0,expires:0};
const S=state, side=['left','right'];
const playback=()=>S.mode==='record'||S.mode==='fusion';
let cfg,desktop,immersive,session,mesh,ask,reading=false,live=null,seq=0,sending=false,
    generation=0,retryTime=0,gate=true,inputFence=0,oldKey={},base=null,register=null,
    released=[false,false],invalidEdge=true,lastPoll=-100,trigger=[0,0],lastGrips=[false,false];
function setIssue(msg){if(msg!==S.issue){S.issue=msg;S.dirty=true}}
function error(e){$('load').hidden=false;$('load').textContent=e.message||String(e)}
function clearFrame(){
  S.frame?.frames?.forEach(x=>x?.close());S.frame=null;S.until=0;S.dirty=true
}
function lose(){
  inputFence++;gate=true;S.pose=null;S.dirty=true;keys.clear();
  lastGrips=[false,false];released=[false,false];invalidEdge=true;
}
function releasePreview(j){
  // A release can race a reply. Revoke the request now, but retain the
  // independent measurement up to its existing (never renewed) deadline.
  const d=S.pose;
  if(!d?.actual||!d.preview&&S.mode!=='field'){S.pose=null;return}
  d.active[j]=false;d.target[j]=d.actual[j];d.wanted[j]=null;
  d.lag[j]=d.twist[j]=0;d.bridge=null;
  if(!d.active.some(Boolean)){d.state='idle';d.status='已松握';d.hint='侧握后重新对齐'}
  S.dirty=true
}
function resetOrbit(){S.orbit=S.mode==='fusion'?{yaw:0,elev:0,range:1}:{yaw:0,elev:S.mode==='sim'?.86:.64,range:S.mode==='sim'?.61:.84};S.dirty=true}
function selectView(v){
  if(S.ar)return;
  if(S.view!==v)lose();
  S.view=v;S.dirty=true;
  document.querySelectorAll('[data-view]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.view===v));
  $('reset').hidden=v!=='space'
  $('detail').hidden=v!=='space'||S.mode!=='fusion'
}
function detail(on){S.detail=on;$('detail').textContent=on?'恢复纹理':'查看深度';S.dirty=true}
function scrub(t){
  if(S.mode==='fusion'){endLink();S.epoch++;clearFrame()}
  seek(t)
}
function seek(t){
  S.time=Math.min(cfg.duration,Math.max(0,t));S.dirty=true;lastPoll=-999;
  $('time').value=S.time;$('stamp').textContent=S.time.toFixed(2)+' s';
}
function play(on){
  if(S.time>=cfg.duration-.001&&on)scrub(0);
  if(S.mode==='fusion'&&S.frame)S.until=on?clock()+300:Infinity;
  S.playing=on;S.zero=clock()*.001-S.time;$('play').textContent=on?'Ⅱ 暂停':'▶ 播放'
}
function change(mode){
  if(session)return;
  endLink();S.mode=mode;S.example=mode==='field'&&cfg.example;S.epoch++;clearFrame();resetOrbit();setIssue('');
  if(mode==='field'||mode==='fusion')trigger=[0,0];
  detail(false);
  selectView(mode==='record'?'video':'space');play(false);lastPoll=-999;S.mini=true;
  if(playback())seek(cfg.recording?14.913:0);
  $('player').hidden=!playback();
  $('ar').hidden=mode==='fusion';
  document.querySelector('[data-view=space]').textContent=mode==='fusion'?'融合视野':'立体视图';
  document.querySelectorAll('[data-mode]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.mode===mode));
  $('hint').textContent=mode==='record'?'采集时双臂静止。读数是相机深度。切换立体视图可拖动查看。':
    '按住 Z 左手、M 右手或空格双手　WASD 平移　E / Q 升降　J / L 转腕　F / R 合开';
  $('ar').textContent=mode==='field'?(cfg.example?'合成透视 AR':'现场透视 AR'):'透视练习 AR';
  if(mode==='fusion')$('hint').textContent='按住 Z 左手、M 右手或空格双手　WASD 平移　E / Q 升降　J / L 转腕　F / R 合开　·　只移动预览目标';
  $('load').hidden=true
}
async function post(path,p){
  const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(p),
    signal:AbortSignal.timeout(1100)});
  const reply=await r.json();if(!r.ok)throw Error(reply.error||'连接中断');return reply
}
function endLink(){
  generation++;lose();const previous=live;live=null;seq=0;retryTime=0;
  if(previous)post('/release',{sid:previous.sid}).catch(()=>{})
}
async function acquire(){
  if(live||sending||clock()<retryTime||S.mode==='record')return;
  const n=generation;sending=true;
  try{
    const r=await post('/start',{mode:S.ar&&S.mode!=='field'?'ar':S.mode});
    if(generation!==n){post('/release',{sid:r.sid}).catch(()=>{});return}
    live=r;gate=true;seq=0;S.pose=r.pose;S.expires=clock()+250;S.dirty=true;
    if(!session&&S.mode==='sim')trigger=r.pose.gaps.map(g=>g>=80?0:g<=0?1:.03+.94*(1-g/80))
  }catch(e){if(n===generation){setIssue(e.message);retryTime=clock()+350}}
  finally{sending=false}
}
async function step(packet){
  if(sending||!live)return;
  const n=generation,barrier=inputFence,started=clock();
  sending=true;
  try{
    const r=await post('/step',{...packet,seq:++seq,sid:live.sid,ticket:live.ticket});
    if(generation!==n||r.sid!==live?.sid)return;
    live=r;
    if(barrier!==inputFence)return;
    const deadline=started+r.remainingMs;
    if(!Number.isFinite(deadline)||deadline<=clock()){lose();setIssue('反馈已过期');return}
    S.expires=deadline;S.pose=r.pose;
    if(S.mode==='fusion'&&r.pose.waitRelease)S.dirty=true;
    if(S.mode==='field')S.example=cfg.example||r.pose.example;
    if(r.pose.waitRelease)gate=true
  }catch(e){
    if(n===generation){endLink();setIssue('输入中断，请松开双手');retryTime=clock()+110}
  }finally{sending=false}
}
async function poll(){
  const now=clock(),source=S.mode,epoch=S.epoch,requested=S.time;
  if(reading||now-lastPoll<31||source==='sim'&&S.ar)return;
  if(playback()&&!S.playing&&S.frame?.requested===requested)return;
  lastPoll=now;reading=true;
  try{
    const res=await fetch('/capture?source='+source+'&t='+requested,{cache:'no-store',signal:AbortSignal.timeout(800)});
    if(!res.ok)throw Error('无相机帧');
    const bytes=await res.arrayBuffer(),length=new Uint32Array(bytes,0,4);
    let idx=16+length[0];
    const packet=JSON.parse(new TextDecoder().decode(new Uint8Array(bytes,16,length[0])));
    const tasks=Array.from(length.slice(1),len=>{
      const a=idx;idx+=len;
      return len?createImageBitmap(new Blob([new Uint8Array(bytes,a,len)],{type:'image/jpeg'})):null
    });
    const start=(idx+3)&~3,depthBytes=packet.meta.zBytes||0;
    if(depthBytes&&depthBytes!==848*480*2)throw Error('深度尺寸有误');
    packet.cloud=new Float32Array(bytes,start,(bytes.byteLength-start-depthBytes)/4);
    if(depthBytes){
      packet.z16=new Uint16Array(bytes,bytes.byteLength-depthBytes);
      if(source==='field')packet.rays=S5Fusion.fieldRays(packet.meta)
    }
    packet.frames=await Promise.all(tasks);
    const expiry=source==='record'?Infinity:source==='fusion'?(S.playing?now+300:Infinity):now+(source==='sim'?450-packet.meta.ageMs:packet.meta.remainingMs);
    if(epoch!==S.epoch||clock()>=expiry||playback()&&!S.playing&&Math.abs(requested-S.time)>.01){
      packet.frames.forEach(im=>im?.close());return
    }
    if(source==='fusion'&&S.frame&&(packet.i<S.frame.i||packet.t-S.frame.t>.25)){lose()}
    packet.requested=requested;
    clearFrame();S.frame=packet;S.until=expiry;S.dirty=true;$('load').hidden=true;
  }catch(e){
    if(epoch===S.epoch&&source==='fusion'){clearFrame();lose();setIssue('回放中断，松开双手')}
    if(epoch===S.epoch&&source!=='record'&&clock()>=S.until)clearFrame();
    if(epoch===S.epoch&&source==='record'&&!S.frame)setIssue('实录暂不可用')
  }finally{reading=false}
}
let virtual=[0,1].map(j=>({x:.33,y:j?-.2:.2,z:-.17,yaw:0}));
function keyboard(dt){
  const on=k=>keys.has(k)?1:0;
  const out={};for(const [j,h] of virtual.entries()){
    const grip=on('Space')||on(j?'KeyM':'KeyZ');
    if(grip){
      h.x+=dt*.18*(on('KeyW')-on('KeyS'));h.y+=dt*.18*(on('KeyA')-on('KeyD'));
      h.z+=dt*.18*(on('KeyE')-on('KeyQ'));h.yaw+=dt*1.2*(on('KeyJ')-on('KeyL'));
      trigger[j]=Math.max(0,Math.min(1,trigger[j]+dt*(on('KeyF')-on('KeyR'))))
    }
    out[side[j]]={pose:[h.x,h.y,h.z,0,0,Math.sin(h.yaw/2),Math.cos(h.yaw/2)],grip,trigger:trigger[j]}
  }
  return out
}
function handle(pkt,tracking){
  const ready=!S.ar||S.reg?.ready;
  if(!live)acquire();
  if(S.pose&&clock()>S.expires){lose();setIssue('反馈中断，已取消目标')}
  if(S.frame&&S.until<clock())clearFrame();
  const cam=!!(S.ar||S.mode==='field'||S.frame&&S.until>clock()&&
    (S.mode!=='fusion'||S.frame.frames[0]&&S.frame.meta.reference&&S.rays&&(!S.playing||Math.abs(S.time-S.frame.t)<.3)));
  if(!cam&&S.mode!=='record')setIssue('等待三路相机，跟随暂停');
  else if(!tracking&&S.mode!=='record')setIssue('请恢复双手跟踪');
  else if(S.mode==='field'&&!S.pose?.tcpVerified&&ready)setIssue('等待同一工位的新鲜 TCP');
  else if(S.mode!=='record'&&!live)setIssue('连接中，请松开双手');
  else if(S.frame||S.mode!=='record')setIssue('');
  if(S.mode==='record')return;
  const ok=!!(tracking&&ready&&cam);
  if(!ok&&!gate){lose()}
  const loose=side.every(k=>pkt[k]?.grip<.4);
  if(gate&&ok&&loose&&!sending&&live)gate=false;
  const valid=ok&&!gate;
  // A release during an HTTP round trip must still terminate that clutch.
  for(const j of [0,1]){
    const pressed=!!(pkt[side[j]]?.grip>.5);
    if(lastGrips[j]&&!pressed){if(sending){released[j]=true;inputFence++}
      if(S.mode==='field'||S.mode==='fusion'||sending)releasePreview(j)}
    lastGrips[j]=pressed
  }
  if(!sending&&live){
    for(const j of [0,1]){
      if(released[j]&&pkt[side[j]])pkt[side[j]].grip=0;
      released[j]=false
    }
    step({...(valid?pkt:{}),valid,registered:ready,cameraFresh:cam,row:S.frame?.i})
  }
}
function headset(view){
  const m=view.transform.matrix,y=Math.atan2(m[8],m[10]),c=Math.cos(y),s=Math.sin(y);
  // XR maps right/up/back. Shoulder centre sits behind and below the initial eye.
  const fromTop=S.mode==='fusion'||S.mode==='field'&&S.frame?.meta.topVerified;
  const at=fromTop?S.frame?.meta.top_T?.slice(0,3).map(row=>row[3]):[.108,0,.186];
  if(!at)return null;
  const [x,left,z]=at;
  return [-s,0,-c,0,-c,0,s,0,0,1,0,0,m[12]+x*s+left*c,m[13]-z,m[14]+x*c-left*s,1]
}
function inverse(m){
  const a=[m[0],m[4],m[8],0,m[1],m[5],m[9],0,m[2],m[6],m[10],0,0,0,0,1];
  a.splice(12,3,...point(a,[-m[12],-m[13],-m[14]]));return a
}
function poseOf(m){
  return [m[12],m[13],m[14],...quat([m[0],m[4],m[8],m[1],m[5],m[9],m[2],m[6],m[10]])]
}
function invalidate(){
  if(live)endLink();else lose();
  base=null;S.ray=null;
  if(register)S.reg=register.reset('空间参考已重置，请从第 1 点开始')
}
function readXR(frame,ref,viewer){
  const held={},buttons={};let ray=null;
  for(const device of session.inputSources){
    const k=device.handedness,g=device.gamepad;
    if(!side.includes(k)||!g||device.hand||!device.gripSpace)continue;
    const sample=frame.getPose(device.gripSpace,ref);
    if(!sample||sample.emulatedPosition||!g.buttons[0]||!g.buttons[1])continue;
    const b=g.buttons;
    held[k]={pose:poseOf(sample.transform.matrix),grip:b[1].value,trigger:b[0].value};
    if(k==='right'){
      buttons.a=!!b[4]?.pressed;buttons.b=!!b[5]?.pressed;
      const r=device.targetRaySpace&&frame.getPose(device.targetRaySpace,ref);
      if(r&&!r.emulatedPosition){const m=r.transform.matrix;ray={o:[m[12],m[13],m[14]],d:[-m[8],-m[9],-m[10]]}}
    }else{buttons.x=!!b[4]?.pressed;buttons.y=!!b[5]?.pressed}
  }
  const visible=session.visibilityState==='visible'&&!!viewer;
  const tracked=!!(visible&&held.left&&held.right);
  const edge=k=>tracked&&!invalidEdge&&buttons[k]&&!oldKey[k];
  const loose=tracked&&side.every(k=>held[k].grip<.4);
  if(S.ar){
    S.ray=ray;S.reg=register.updateTracking(tracked);
    if(edge('b')){S.reg=register.reset();lose()}
    else if(loose&&edge('a')&&ray&&!S.reg.ready){S.reg=register.aim(ray.o,ray.d);S.dirty=true}
    S.markLabel=S.labels[Math.min(S.reg.count,3)];base=S.reg.xrFromRobot;
  }else{
    if(!base&&viewer)base=headset(viewer);
    if(edge('x'))selectView(S.view==='space'?'video':'space');
    if(edge('a')&&playback())play(!S.playing);
    if(edge('b')&&S.mode==='fusion')detail(!S.detail);
  }
  if(edge('y')){S.mini=!S.mini;S.dirty=true}
  oldKey=buttons;invalidEdge=!tracked;
  if(!tracked||!base){handle({},false);return}
  const transform=S.ar?S.reg.robotFromXR:inverse(base);
  for(const h of Object.values(held))h.pose=pose(transform,h.pose);
  handle(held,true);
}
function tick(){
  if(S.playing&&playback()){seek(clock()*.001-S.zero);if(S.time>=cfg.duration)play(false)}
  poll()
}
async function enter(ar){
  if(session||ask)return;
  ask=true;
  try{
    const sess=await navigator.xr.requestSession(ar?'immersive-ar':'immersive-vr');
    if(ar&&sess.environmentBlendMode!=='alpha-blend'){
      await sess.end();throw Error('当前环境不提供彩色透视，已取消 AR')
    }
    if(ar&&S.mode==='record')change('sim');
    endLink();session=sess;S.ar=ar;S.epoch++;clearFrame();base=null;S.mini=true;invalidEdge=true;
    if(ar){
      const marks=S.mode==='field'?cfg.marks:cfg.simulationMarks;
      S.marks=marks.points;S.labels=marks.labels;S.markLabel=marks.labels[0];
      register=new regAPI.Session(marks.points,{maxTiltDeg:15});S.reg=register.status();S.view='space'
    }
    sess.addEventListener('end',()=>{
      if(sess!==session)return;
      endLink();session=null;S.ar=false;register=null;S.reg=null;S.epoch++;base=null;
      immersive?.gl.getExtension('WEBGL_lose_context')?.loseContext();immersive=null;
      clearFrame();selectView(S.view);lastPoll=-999;S.dirty=true
    });
    sess.addEventListener('visibilitychange',invalidate);
    const ref=await sess.requestReferenceSpace('local');
    ref.addEventListener('reset',invalidate);
    const canvas=document.createElement('canvas');
    immersive=new SpatialRenderer(canvas,true);
    const gl=immersive.gl;
    if(gl.makeXRCompatible)await gl.makeXRCompatible();
    if(mesh)immersive.arm.set(mesh);
    const layer=new XRWebGLLayer(sess,gl,{alpha:ar,depth:true,antialias:true,framebufferScaleFactor:.95});
    sess.updateRenderState({baseLayer:layer,depthNear:.025,depthFar:8});
    function frame(t,f){
      if(session!==sess)return;
      try{
        const v=f.getViewerPose(ref);
        if(!v||v.emulatedPosition||sess.visibilityState!=='visible'){
          invalidate();gl.bindFramebuffer(gl.FRAMEBUFFER,layer.framebuffer);immersive.clear(ar)
        }else{
          tick();readXR(f,ref,v);immersive.xr(S,v,layer,base)
        }
      }catch(e){invalidate();error(e);sess.end();return}
      sess.requestAnimationFrame(frame)
    }
    sess.requestAnimationFrame(frame)
  }catch(e){if(session)await session.end();error(e)}
  finally{ask=false}
}
async function init(){
  cfg=await (await fetch('/info')).json();
  $('time').max=cfg.duration;
  if(cfg.sample)document.querySelector('[data-mode=fusion]').textContent='融合样例';
  if(cfg.example)document.querySelector('[data-mode=field]').textContent='合成测试';
  desktop=new SpatialRenderer($('scene'));
  const set=d=>change(d.dataset.mode);
  document.querySelectorAll('[data-mode]').forEach(b=>{
    b.hidden=b.dataset.mode==='fusion'?!cfg.fusion:b.dataset.mode==='field'?!cfg.field:b.dataset.mode==='record'&&!cfg.recording;b.onclick=()=>set(b)
  });
  document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>selectView(b.dataset.view));
  $('play').onclick=()=>play(!S.playing);$('time').oninput=()=>{play(false);scrub(+$('time').value)};
  $('detail').onclick=()=>detail(!S.detail);
  $('reset').onclick=resetOrbit;
  $('vr').onclick=()=>enter(false);$('ar').onclick=()=>enter(true);
  const [ar,vr]=await Promise.all(['immersive-ar','immersive-vr'].map(v=>navigator.xr?.isSessionSupported(v).catch(()=>false)||false));
  $('ar').disabled=!ar;$('vr').disabled=!vr;
  $('device').textContent=ar||vr?'WebXR 可用  ·  无实机输出':'桌面预览  ·  头显入口需 Quest 浏览器';
  change(cfg.field?'field':cfg.fusion?'fusion':cfg.recording?'record':'sim');
  const c=$('scene');
  let drag=null;
  c.onpointerdown=e=>{drag=[e.clientX,e.clientY];c.setPointerCapture(e.pointerId);c.focus()};
  c.onpointerup=c.onlostpointercapture=()=>drag=null;
  c.onpointermove=e=>{
    if(!drag||S.view!=='space')return;
    S.orbit.yaw+=(e.clientX-drag[0])*.004;
    S.orbit.elev=Math.min(1.48,Math.max(-1.2,S.orbit.elev+(e.clientY-drag[1])*.004));
    if(S.mode==='fusion'){
      S.orbit.elev=Math.max(-.36,Math.min(.36,S.orbit.elev));
      S.orbit.yaw=Math.max(-.48,Math.min(.48,S.orbit.yaw))
    }
    drag=[e.clientX,e.clientY];S.dirty=true
  };
  c.addEventListener('wheel',e=>{if(S.view==='space'){e.preventDefault();S.orbit.range=Math.max(.35,Math.min(2.8,S.orbit.range*Math.exp(.001*e.deltaY)));S.dirty=true}},{passive:false});
  window.onkeydown=e=>{
    if(session||S.mode==='record'||e.metaKey||e.ctrlKey||e.altKey)return;
    if(['KeyZ','KeyM','Space','KeyW','KeyS','KeyA','KeyD','KeyE','KeyQ','KeyJ','KeyL','KeyF','KeyR'].includes(e.code)){
      e.preventDefault();if(!e.repeat)keys.add(e.code)
    }
  };
  window.onkeyup=e=>keys.delete(e.code);
  let focused=true;
  window.addEventListener('focus',()=>{focused=true});
  window.addEventListener('blur',()=>{
    if(!session&&!ask){focused=false;endLink();setIssue('窗口失焦，点击画面恢复')}
  });
  document.addEventListener('visibilitychange',()=>{if(!session&&document.hidden)endLink()});
  window.addEventListener('pagehide',endLink);
  let last=0;
  function loop(t){
    const dt=Math.min(.045,(t-last)/1000);last=t;
    if(!session&&focused&&!document.hidden){
      tick();handle(keyboard(dt),true);desktop.desktop(S)
    }else if(!session&&!focused&&S.dirty){
      clearFrame();desktop.desktop(S)
    }
    requestAnimationFrame(loop)
  }
  requestAnimationFrame(loop);
  const r=await fetch('/mesh');if(!r.ok)throw Error('无法载入双臂模型');
  mesh=new Float32Array(await r.arrayBuffer());desktop.arm.set(mesh);
  if(immersive)immersive.arm.set(mesh);S.dirty=true
  if(cfg.fusion){
    const rays=await fetch('/rays');
    if(!rays.ok)throw Error('顶视内参不可用');
    S.rays=new Float32Array(await rays.arrayBuffer());
    if(S.rays.length!==848*480*2)throw Error('射线表尺寸有误');
    S.dirty=true
  }
}
init().catch(error);
