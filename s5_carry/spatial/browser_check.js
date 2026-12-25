'use strict';
const smoke={test:TEST,pass:false,scope:'headless Chrome / synthetic controllers / no physical HMD / no robot'};
const sendResult=()=>fetch('/report',{method:'POST',body:JSON.stringify(smoke)});
const wait=ms=>new Promise(r=>setTimeout(r,ms));
async function until(name,test,ms=9500){
  const start=performance.now();
  while(performance.now()-start<ms){if(test())return;await wait(22)}
  throw Error(name+' timeout: '+JSON.stringify({issue:state.issue,msg:document.getElementById('load').innerText,
    p:state.pose?.status,seq:state.pose?.seq,frame:state.frame?.i,reason:state.reg?.reason}))
}
window.addEventListener('error',e=>{smoke.error=e.message+' '+e.lineno});
window.addEventListener('unhandledrejection',e=>{smoke.error=String(e.reason)});
let xr,invalid=false,emulated=false,aimMat,eyeMatrix;
const fakeHands=['left','right'].map((s,i)=>({handedness:s,gripSpace:{i},targetRaySpace:{ray:true},gamepad:{buttons:Array.from({length:6},()=>({value:0,pressed:false}))}}));
const controller=[[.24,.19,-.23],[.24,-.19,-.23]];
const fromRobot=[0,0,-1,0,-1,0,0,0,0,1,0,0,0,-.186,.108,1];
function target(index,other){
  const a=[other?.22:-.22,-.22,-.035],b=point(fromRobot,S.marks[index]);
  const d=b.map((v,i)=>v-a[i]),n=Math.hypot(...d);aimMat=fromRobot.slice();
  aimMat.splice(8,3,...d.map(x=>-x/n));aimMat.splice(12,3,...a)
}
function dummySession(type){
  const xrAr=type==='immersive-ar';
  let cap=0;
  const a=.63,c=Math.cos(a),s=Math.sin(a);
  eyeMatrix=[1,0,0,0,0,c,-s,0,0,s,c,0,0,0,0,1];
  const f=1.10,projection=[f*840/740,0,0,0,0,f,0,0,0,0,-1.006,-1,0,0,-.05015,0];
  const eyes=[-.032,.032].map(offset=>{
    const m=eyeMatrix.slice();m[12]=offset;
    return {projectionMatrix:projection,transform:{inverse:{matrix:inverse(m)}},offset}
  });
  const viewer={transform:{matrix:eyeMatrix},views:eyes,get emulatedPosition(){return emulated}};
  const frame={getViewerPose:()=>viewer,getPose(p){
    if(invalid&&!p.ray&&p.i===0)return null;
    if(p.ray)return aimMat?{transform:{matrix:aimMat}}:null;
    const m=fromRobot.slice();m.splice(12,3,...point(m,controller[p.i]));return {transform:{matrix:m}}
  }};
  xr=Object.assign(new EventTarget(),{
    visibilityState:'visible',inputSources:fakeHands,environmentBlendMode:xrAr?'alpha-blend':'opaque',
    updateRenderState(){},requestReferenceSpace:async()=>new EventTarget(),
    requestAnimationFrame(fn){return requestAnimationFrame(t=>{fn(t,frame);cap++})},
    end(){this.dispatchEvent(new Event('end'));return Promise.resolve()}
  });
  return xr
}
Object.defineProperty(navigator,'xr',{value:{requestSession:async type=>dummySession(type),isSessionSupported:async()=>true}});
window.XRWebGLLayer=class{
  constructor(sess,gl){
    this.framebuffer=null;this.gl=gl;const node=gl.canvas;node.width=1480;node.height=840;
    node.style='position:fixed;left:0;top:0;width:1480px;height:840px;z-index:100;background:#283646';
    document.body.appendChild(node);
  }
  getViewport(eye){smoke.eyes=(smoke.eyes||0)+1;return {x:eye.offset<0?0:740,y:0,width:740,height:840}}
};
WebGL2RenderingContext.prototype.makeXRCompatible=null;
function assert(cond,msg){if(!cond)throw Error(msg)}
async function run(){
  await until('load',()=>!!mesh,18000);
  if(TEST==='lifecycle'){
    const send=(on,code)=>window.dispatchEvent(new KeyboardEvent(on?'keydown':'keyup',{code}));
    const ready=()=>S.pose?.state==='idle'&&desktop.composite&&desktop.labels;
    await until('ready',ready);
    send(true,'Space');await until('both hands',()=>S.pose?.active.every(Boolean));
    send(true,'KeyE');await until('lift',()=>S.pose?.lag.every(v=>v>40));send(false,'KeyE');
    $('detail').click();await until('points',()=>desktop.depth.inspect);
    $('detail').click();
    const previous=live.sid;
    scrub(.75);
    assert(S.pose===null&&!live,'scrub retained old pose');
    send(false,'Space');await until('new ticket',()=>ready()&&live.sid!==previous);
    assert(S.pose.lag.every(x=>x===0)&&!S.pose.active.some(Boolean),'request replayed');
    send(true,'KeyM');await until('right',()=>S.pose?.active[1]&&!S.pose.active[0]);
    send(true,'KeyA');await until('right intent',()=>S.pose?.lag[1]>35);
    send(false,'KeyA');send(false,'KeyM');
    await until('released',()=>ready()&&S.pose.lag.every(v=>v===0));
    play(true);const n=S.frame.i;
    await until('playing',()=>S.frame?.i>n+3);
    play(false);await wait(460);
    assert(ready()&&S.frame?.meta.example,'pause expired or changed provenance');
    assert(desktop.gl.getError()===0,'GL error');
    smoke.reanchorAfterSeek=true;smoke.both=true;smoke.pause=true
  }else if(TEST==='vector'){
    await until('live field RGB-D',()=>S.mode==='field'&&S.pose?.state==='idle'&&desktop.labels&&desktop.arms&&desktop.composite,14000);
    const ref=S.frame.meta.reference;
    assert(S.frame.meta.example&&ref.force.every(f=>Math.abs(Math.hypot(...f)-Math.sqrt(40))<.01),'bad fixture');
    for(const code of ['KeyZ','KeyD','KeyF'])window.dispatchEvent(new KeyboardEvent('keydown',{code}));
    await until('intent separate',()=>S.pose?.lag[0]>100);
    for(const code of ['KeyD','KeyF'])window.dispatchEvent(new KeyboardEvent('keyup',{code}));
    await wait(300);
    smoke.arrowN=ref.force.map(f=>Math.hypot(...f));smoke.leftMm=S.pose.lag[0];
    assert(desktop.labels&&desktop.composite&&S.pose.active[0]&&!S.pose.active[1]&&desktop.gl.getError()===0,'preview lost')
  }else if(['fusion','stereo','sample','sample_stereo'].includes(TEST)){
    if(TEST.endsWith('stereo'))await enter(false);
    const ready=()=>S.mode==='fusion'&&S.pose?.state==='idle'&&S.frame?.z16&&S.rays;
    await until('fusion',ready,15000);
    const init=S.frame, ref=init.meta.reference, renderer=immersive||desktop;
    assert(renderer.composite&&renderer.arms&&renderer.labels,'incomplete unified scene');
    assert(init.frames.every(f=>f?.width===848)&&init.z16.length===848*480,'missing full-resolution input');
    assert(init.meta.example===TEST.startsWith('sample'),'provenance');
    assert(ref.rawN.every(Number.isFinite)&&S.pose.force.every(v=>v===null),'force validity');
    smoke.validDepth=init.z16.reduce((s,z)=>s+(z>0),0);
    assert(smoke.validDepth>2000,'no usable depth');
    if(TEST.endsWith('stereo')){
      const b=fakeHands[0].gamepad.buttons;b[1].value=1;
      await until('XR grip',()=>S.pose?.active[0]);
      controller[0][0]+=.085;controller[0][1]-=.12;controller[0][2]+=.065;
      b[0].value=.56;
    }else{
      const keysDown=codes=>{for(const code of codes)window.dispatchEvent(new KeyboardEvent('keydown',{code}))};
      const keysUp=codes=>{for(const code of codes)window.dispatchEvent(new KeyboardEvent('keyup',{code}))};
      keysDown(['KeyZ']);await until('left grip',()=>S.pose?.active[0]);
      keysDown(['KeyD','KeyE','KeyF','KeyJ']);
      await until('shift',()=>S.pose?.lag[0]>105);
      keysUp(['KeyD','KeyE','KeyF','KeyJ']);
    }
    await until('preview',()=>S.pose?.lag[0]>95&&S.pose?.wanted[0]<70);
    await wait(240);
    assert(S.frame===init&&S.pose.active[0]&&!S.pose.active[1],'paused state or independent target');
    assert(S.pose.actual[0].every((v,i)=>Math.abs(v-ref.actual[0][i])<1e-7),'feedback driven by request');
    smoke.leftMm=S.pose.lag[0];smoke.rightMm=S.pose.lag[1];smoke.verifiedIndependent=true;
    if(TEST.endsWith('stereo'))assert(smoke.eyes>=4,'missing binocular render');
    assert(renderer.gl.getError()===0,'GL error')
  }else if(TEST==='record'||TEST==='space'){
    change('record');
    const docs=await Promise.all(['/guide.html','/marks.html'].map(url=>fetch(url).then(r=>r.text())));
    assert(docs[0].includes('现场反馈')&&docs[1].includes('220 mm'),'missing AR instructions');
    await until('read',()=>S.frame?.i===446);
    assert(S.frame.frames.every(f=>f.width===848),'three RGB');
    assert(S.frame.meta.force.every(f=>f===null)&&S.pose===null,'no invented feedback');
    const saved=S.frame.cloud.length/6;seek(10.442);
    await until('missing right',()=>S.frame?.i===312);
    assert(!S.frame.frames[2]&&!S.frame.complete,'missing replaced');
    seek(14.913);await until('return',()=>S.frame?.i===446);
    if(TEST==='space')selectView('space');
    smoke.cloud=saved;smoke.missing312=true;smoke.joints=S.frame.meta.q.flat().length;
    await wait(400);
    assert(desktop.gl.getError()===0,'GL error')
  }else{
    if(TEST!=='field')change('sim');
    if(TEST==='sim'||TEST==='vr'){
      if(TEST==='vr')await enter(false);
      await until('sim fresh',()=>S.pose?.state==='idle'&&S.frame?.complete,16000);
      const init=S.pose.actual.map(v=>v.slice());
      if(TEST==='sim')for(const code of ['KeyZ','KeyW','KeyF'])window.dispatchEvent(new KeyboardEvent('keydown',{code}));
      else fakeHands[0].gamepad.buttons[1].value=1;
      await until('grip',()=>S.pose?.active[0]);
      controller[0][0]+=.033;fakeHands[0].gamepad.buttons[0].value=.55;
      await until('motion',()=>S.pose?.actual[0][0]>init[0][0]+.009&&S.pose?.gaps[0]<79);
      smoke.leftMm=(S.pose.actual[0][0]-init[0][0])*1000;
      smoke.gap=S.pose.gaps[0];smoke.surfaces=S.frame.cloud.length/6;
      assert(!S.pose.active[1]&&Math.abs(S.pose.actual[1][0]-init[1][0])<.001,'cross-arm');
      if(TEST==='sim')for(const code of ['KeyZ','KeyW','KeyF'])window.dispatchEvent(new KeyboardEvent('keyup',{code}));
      else fakeHands[0].gamepad.buttons[1].value=0;
      await until('release',()=>S.pose?.state==='idle');await wait(150)
      if(TEST==='sim'){
        const saved=S.pose.gaps.slice();
        window.dispatchEvent(new Event('blur'));await wait(360);
        assert(!live&&!S.pose,'background tab reacquired control');
        window.dispatchEvent(new Event('focus'));
        await until('focus',()=>S.pose?.state==='idle'&&S.frame?.complete);
        assert(Math.abs(S.pose.gaps[0]-saved[0])<.01,'reconnect lost jaws');
        const g=(1-trigger[0])/.94-.03/.94;
        assert(Math.abs(80*g-saved[0])<.02,'keyboard trigger reset');
        smoke.blurReleased=true;await wait(180)
      }
    }else{
      await enter(true);
      await until('ar',()=>S.ar&&!!S.reg&&!invalidEdge);
      const press=async n=>{
        const b=fakeHands[1].gamepad.buttons[n];
        b.pressed=true;await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));
        b.pressed=false;await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))
      };
      const align=async()=>{
        for(let j=0;j<4;j++){
          for(const second of [false,true]){target(j,second);await press(4)}
          assert(S.reg.count===j+1,'rays '+j+' '+S.reg.reason)
        }
        assert(S.reg.ready,'not ready')
      };
      await align();smoke.checkMm=S.reg.checkMm;
      await until('pass',()=>S.pose?.state==='idle');
      if(TEST==='field'){
        assert(S.pose.force.every(f=>Math.abs(Math.hypot(...f)-Math.sqrt(40))<.01),'wrench display');
        smoke.force=S.pose.force
        const pose=S.pose, snapshot={...S,pose,dirty:true,frame:{t:pose.fieldTime-.080,
          meta:{cameraDtMs:[0,0,0]},frames:[null,null,null],cloud:new Float32Array(6)}};
        immersive.update(snapshot);
        assert(immersive.cloud.count===0,'old camera overlay retained');
        snapshot.frame.t=pose.fieldTime;
        immersive.update(snapshot);
        assert(immersive.cloud.count===1,'coherent frame suppressed');
        smoke.cameraGate=true
      }
      fakeHands[0].gamepad.buttons[1].value=1;
      await until('grip',()=>S.pose?.active[0]);
      controller[0][0]+=.024;
      await until('target',()=>S.pose?.active[0]&&(TEST==='field'?S.pose.lag[0]>18:S.pose.actual[0][0]>.50));
      smoke.actual=S.pose.actual[0].slice(0,3);smoke.target=S.pose.target[0].slice(0,3);
      assert(!S.pose.active[1],'right moved');
      invalid=true;await until('loss',()=>!S.reg.ready&&S.pose?.waitRelease&&!S.pose?.active[0]);
      smoke.lostRevoked=true;invalid=false;fakeHands[0].gamepad.buttons[1].value=0;
      await until('tracked',()=>!invalidEdge);await align();
      await until('recovered',()=>S.reg.ready&&S.pose?.state==='idle');smoke.recovered=true
      emulated=true;await until('viewer lost',()=>!S.reg.ready&&!S.pose);
      smoke.emulatedRevoked=true;emulated=false;
      await until('viewer tracked',()=>!invalidEdge);await align();
      await until('recovered again',()=>S.reg.ready&&S.pose?.state==='idle');
      if(TEST==='field'){
        fakeHands[0].gamepad.buttons[1].value=1;
        await until('resume',()=>S.pose?.active[0]);
        controller[0][1]-=.055;fakeHands[0].gamepad.buttons[0].value=.55;
        await until('request',()=>S.pose?.lag[0]>50&&S.pose?.wanted[0]<40);
        await wait(110)
      }
    }
    if(TEST!=='sim'){
      assert(smoke.eyes>=4,'no stereo output');assert(immersive.gl.getError()===0,'XR GL error')
    }
  }
  if(smoke.error)throw Error(smoke.error);
  smoke.pass=true
}
window.addEventListener('load',()=>{},false);
document.addEventListener('DOMContentLoaded',()=>run().catch(e=>{smoke.reason=e.message;smoke.stack=e.stack}).finally(sendResult));
