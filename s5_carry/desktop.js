"use strict";
// Keyboard samples use the same local controller frame and server as WebXR.
(()=>{
  const el=id=>document.getElementById(id), canvas=el("scene"), status=el("status");
  const views=["fusion","cameras","model"], sides=["left","right"];
  const setup=carrySetup(el,true);
  const ui=window.pilotUI={desktop:true,compact:false,exit:0,rtt:0,view:setup.view,tilt:setup.tilt};
  const lockConfig=locked=>{
    for(const id of ["mode","variant","method","independent","record"])el(id).disabled=locked;
  };
  const notes={
    fusion:"青色为模拟爪位，淡紫为控制目标，橙色为受限部件。点云留空处未观测到。",
    cameras:"上方为固定头部相机，下面为左右腕相机。请根据图像判断遮挡和接触。",
    model:"完整仿真仅供对照，包含相机看不到的几何。"
  };
  const layout=["ZWSADQEFR","MIKJLUOHY"];
  const caps=Array.from(document.querySelectorAll("kbd"));
  const code=key=>key==="空格"?"Space":key==="Esc"?"Escape":key==="Shift"?"ShiftLeft":"Key"+key;
  const bindings=new Set(caps.map(k=>code(k.textContent)));
  const layer={framebuffer:null,getViewport:()=>({x:0,y:0,width:canvas.width,height:canvas.height})};
  // One virtual eye from the pilot's entry viewpoint. The simulated cameras
  // remain fixed on the robot, including when the desktop projection changes.
  const c=Math.cos(.69),sn=Math.sin(.69),t=1.07;
  const pose={transform:{matrix:[1,0,0,0,0,c,-sn,0,0,sn,c,0,0,0,0,1]},views:[{
    eye:"left",projectionMatrix:new Float32Array([t*canvas.height/canvas.width,0,0,0,0,t,0,0,0,0,-1.007,-1,0,0,-.056,0]),
    transform:{inverse:{matrix:new Float32Array([1,0,0,0,0,c,sn,0,0,-sn,c,0,0,0,0,1])}}
  }]};
  const frame={getViewerPose:()=>pose};
  let run=null,focused=!document.hidden;
  const text=(id,value)=>{const e=el(id);if(e.textContent!==value)e.textContent=value};
  function show(phase,label,hint,warning=false){
    status.dataset.phase=phase;status.dataset.view=ui.view;
    status.classList.toggle("warn",warning);
    text("status",label);text("hint",hint);
  }
  function refreshTeach(){
    text("teachName",ui.teach?"示教参考 "+ui.teach:"示教参考关");
    el("teaching").hidden=!ui.teach;
    text("teachValue",run?.ready?teachReadout(run.packet,ui):"等待反馈");
  }
  el("teach").onclick=()=>{cycleTeach(ui);refreshTeach();el("teach").blur()};
  function display(p,ready){
    refreshTeach();
    const current=ready&&p;
    const wrist=carryWrist(current);
    text("wristLine",wrist.label);
    el("wristLine").classList.toggle("warn",wrist.down);
    const mm=d=>(1000*d).toFixed(1)+" mm";
    const separation=pair=>Math.hypot(...pair[0].map((v,j)=>v-pair[1][j]));
    text("handDist",current?mm(separation(run.hands.map(h=>h.pose.slice(0,3)))):"—");
    text("tcpDist",current?mm(separation(p.actual)):"—");
    if(current){
      const stat=p.saveError?"记录失败":p.limited?"记录已满":p.record?"记录中":p.allowed?"待记录":"记录关闭";
      text("feedInfo",carryStatus(p)+"　"+stat+" · 受阻 "+p.blocks+" · 标记 "+p.marks);
    }else text("feedInfo","手柄距为虚拟输入，末端距由关节反馈重建。");
    for(const [i,side] of sides.entries()){
      const h=p&&pilotHandState(p,i,true,ready);
      const name=el(side+"State");
      name.parentElement.dataset.active=String(!!h?.active);
      name.classList.toggle("warn",!!h?.alert);
      text(side+"State",h?h.text:"未接管");
      text(side+"Gap",current?p.gaps[i]+" mm":"—");
      text(side+"Force",current?carryForce(p,i):"接触未知");
      const sideTitle=i?"右臂":"左臂";
      if(current&&h.active){
        // Local readout only. No world coordinates or object estimates.
        const off=16*(i?31:15)+8;
        const heading=Math.hypot(p.bodies[off+1],p.bodies[off])>.05?off:off-8;
        const yaw=Math.atan2(p.bodies[heading+1],p.bodies[heading]);
        const origin=run.anchors[i]??={at:p.actual[i],yaw};
        const delta=p.actual[i].map((x,j)=>((x-origin.at[j])*1000).toFixed(1));
        const diff=yaw-origin.yaw;
        const angle=Number.isFinite(diff)?(Math.atan2(Math.sin(diff),Math.cos(diff))*180/Math.PI).toFixed(1)+"°":"—";
        text(side+"Delta",sideTitle+" 本次侧握　前 / 左 / 上　"+delta.join(" / ")+" mm　转向 "+angle);
      }else{
        if(run)run.anchors[i]=null;
        text(side+"Delta",sideTitle+" 本次侧握　—");
      }
      text(side+"Request",el("mode").value==="press"?"开度固定，扳机禁用":ready?h.match||"扳机 "+p.shelf.requested[i]+" mm":"扳机 —");
    }
    if(ready){
      const a=shelfPrompt(p);
      show("ready",a.state,a.hint,a.alert);
    }
  }
  function clearInput(s){
    s.keys.clear();s.resetAt=null;s.grips=[false,false];s.released=[false,false];
    for(const k of caps)k.classList.remove("on");
  }
  function pause(s){
    s.epoch++;s.ready=false;
    clearInput(s);
    display(s.packet,false);
    el("reset").disabled=true;
    show("waiting",focused?"等待画面":"窗口暂停","请松开所有按键，画面恢复后再按住侧握。",true);
  }
  function select(view){
    if(ui.view===view)return;
    ui.view=view;ui.feed=null;status.dataset.view=view;
    for(const b of document.querySelectorAll("[data-view]"))b.setAttribute("aria-pressed",String(b.dataset.view===view));
    if(run){
      pause(run);text("caption",notes[view]);
      // Hide the previous framebuffer immediately on leaving full simulation.
      canvas.style.visibility="hidden";
    }
  }
  for(const b of document.querySelectorAll("[data-view]"))b.onclick=()=>{select(b.dataset.view);b.blur()};
  const post=body=>fetch("/input",{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify(body),keepalive:!!body.exit,signal:AbortSignal.timeout(1200)});
  function stop(s,error=""){
    if(!s||s!==run)return;
    run=null;lockConfig(false);clearInput(s);cancelAnimationFrame(s.raf);
    if(s.seq)post({id:s.id,seq:++s.seq,desktop:true,spatial:true,exit:true,...s.config}).catch(()=>{});
    s.draw?.close();canvas.hidden=true;el("poster").hidden=false;
    el("start").disabled=false;el("reset").disabled=el("stop").disabled=true;
    display(null,false);text("age","头部 "+ui.tilt+"° · 左腕 · 右腕");text("caption","压板夹抱静态示意");
    show("idle",error?"未连接":"已结束",error||"点击开始，从未抓持状态进入。",!!error);
  }
  function hands(){
    return [-.2,.2].map(x=>({pose:[x,1.2,-.4,0,0,0,1],grip:0,trigger:0}));
  }
  const pressed=(s,key)=>Number(s.keys.has(code(key)));
  const grip=(s,i)=>!!(s.keys.has("Space")||pressed(s,layout[i][0]));
  // Common-frame (forward,left,up) to virtual WebXR (right,up,backward).
  const xr=([x,y,z])=>[-y,z,-x];
  function turn(p,dr){
    const a=Math.hypot(...dr);
    if(!a)return;
    const [x,y,z]=dr.map(t=>t*Math.sin(a*.5)/a),w=Math.cos(a*.5);
    const [u,v,r,b]=p.slice(3);
    p[3]=w*u+x*b+y*r-z*v;p[4]=w*v-x*r+y*b+z*u;
    p[5]=w*r+x*v-y*u+z*b;p[6]=w*b-x*u-y*v-z*r;
  }
  // Rotate around the two observed TCPs' midpoint. Only controller poses are
  // changed. The controller still decides whether each arm's step is allowed.
  function orbit(v,dr){
    const a=Math.hypot(...dr);
    if(!a)return [0,0,0];
    const k=dr.map(t=>t/a),dot=v.reduce((sum,x,j)=>sum+x*k[j],0);
    return v.map((x,i)=>{
      const j=(i+1)%3,m=(i+2)%3;
      return (x-k[i]*dot)*(Math.cos(a)-1)+(k[j]*v[m]-k[m]*v[j])*Math.sin(a);
    });
  }
  function sample(s,dt){
    const out={};
    const fixedOpening=s.config.mode==="press";
    ui.fine=!!(pressed(s,"V")||pressed(s,"N"));
    if(pressed(s,"N"))dt*=.02;
    else if(pressed(s,"V"))dt*=.1;
    const axis=(a,b)=>pressed(s,a)-pressed(s,b);
    const paired=!!s.keys.has("Space"),coupled=!!s.packet?.feedback?.coupled;
    const active=sides.map((_,i)=>s.ready&&grip(s,i)&&!s.released[i]&&s.grips[i]&&s.packet.activeHands[i]);
    const sync=paired&&active.every(Boolean);
    const tcp=s.packet?.actual;
    for(const [i,side] of sides.entries()){
      const h=s.hands[i],p=h.pose,on=s.ready&&grip(s,i);
      const regrip=on&&s.released[i],continuing=paired?sync:active[i];
      // Space mirrors the left keyboard cluster, including both trigger
      // requests. Outside Space, Z and M are distinct per-hand clutches.
      const [,f,b,l,r,u,d,close,open]=layout[paired?0:i];
      if(continuing){
        const x=axis(r,l),y=axis(u,d),z=axis(b,f);
        const delta=[0,0,0];
        if(s.keys.has("ShiftLeft")){
          const dr=[z,-x,y].map(t=>t*dt*.5/Math.max(1,Math.hypot(x,y,z)));
          turn(p,dr);
          if(sync&&!coupled){
            const offset=xr(tcp[i].map((t,j)=>(t-tcp[1-i][j])*.5));
            const rotation=orbit(offset,dr);
            for(let j=0;j<3;j++)delta[j]=rotation[j];
          }
        }else{
          const step=.065*dt;
          if(sync&&!coupled&&axis("C","G")){
            const towards=xr(tcp[1-i].map((t,j)=>t-tcp[i][j]));
            const distance=Math.max(.002,Math.hypot(...towards));
            const rate=fixedOpening ? .020*dt : step;
            for(let j=0;j<3;j++)delta[j]=towards[j]*rate*axis("C","G")/distance;
          }else{
            delta[0]=x*step;delta[1]=y*step;delta[2]=z*step;
          }
        }
        for(let j=0;j<3;j++)p[j]+=delta[j];
      }
      if(!fixedOpening&&s.ready&&(!on||continuing||s.packet.shelf.need[i])){
        h.trigger=Math.max(0,Math.min(1,h.trigger+axis(close,open)*dt*.6));
      }
      if(regrip) s.anchors[i]=null;
      h.grip=Number(on);s.grips[i]=on;s.released[i]=false;
      out[side]={...h,regrip};
    }
    out.right.first=!!(s.ready&&s.config.record&&pressed(s,"P"));
    return out;
  }
  async function send(s,valid,now){
    const dt=Math.min(.05,Math.max(0,(now-s.sent)/1000));
    s.sent=now;s.pending=true;
    const resetting=s.ready&&s.resetAt!==null&&now-s.resetAt<120&&!grip(s,0)&&!grip(s,1);
    s.resetAt=null;
    if(resetting){pause(s);s.hands=hands()}
    const epoch=s.epoch,input=sample(s,dt);
    input.right.second=resetting;
    try{
      const response=await post({...input,id:s.id,seq:++s.seq,...s.config,desktop:true,
        spatial:true,video:false,view:ui.view,tilt:ui.tilt,
        feed:ui.feed,waitCamera:!valid,ms:ui.rtt});
      if(!response.ok)throw Error("连接异常或已有其他试操，请结束后重试。");
      const p=await response.json();
      if(run!==s||epoch!==s.epoch)return;
      if(p.session!==s.id||p.modeId!==s.config.mode||p.method!==s.config.method||!p.shelf)throw Error("会话已改变，请确认没有其他试操。");
      ui.rtt=performance.now()-now;
      s.packet=p;s.draw.update(p);
      // Activation always requires a neutral, acknowledged sample with a
      // usable view. No interrupted key state can issue a delayed command.
      if(!s.ready&&valid&&focused&&!p.gripped&&ui.rtt<250&&p.view===ui.view)s.ready=true;
      display(p,s.ready);
      el("reset").disabled=!s.ready||!!p.gripped;
    }catch(e){stop(s,e.message)}
    finally{s.pending=false}
  }
  function tick(s){
    if(run!==s)return;
    const now=performance.now(),fresh=s.draw(frame,null);
    canvas.style.visibility="visible";
    const valid=fresh&&focused&&!document.hidden;
    if(s.ready&&(!valid||now-s.sent>=250))pause(s);
    text("age",ui.view==="model"?"完整几何 · 仅作对照":
      valid?"模拟相机 "+ui.feed+" ms　·　往返 "+Math.round(ui.rtt)+" ms":"等待模拟相机");
    if(!s.pending&&now-s.sent>=15)send(s,valid,now);
    s.raf=requestAnimationFrame(()=>tick(s));
  }
  for(const b of document.querySelectorAll("[data-view]"))b.setAttribute("aria-pressed",String(b.dataset.view===ui.view));
  el("start").onclick=async()=>{
    if(run)return;
    const config={mode:el("mode").value,variant:Number(el("variant").value),method:el("method").value,
                  independent:el("independent").checked,record:el("record").checked};
    const s=run={id:Date.now(),seq:0,epoch:0,hands:hands(),keys:new Set(),sent:-Infinity,anchors:[null,null],config};
    lockConfig(true);
    el("start").disabled=true;el("stop").disabled=false;
    show("loading","准备试操","正在检查本机服务和 WebGL 2。");
    try{
      const info=await (await fetch("/status",{cache:"no-store",signal:AbortSignal.timeout(1500)})).json();
      if(run!==s)return;
      if(info.version!=="carry-1")throw Error("请打开双臂协作搬运服务。");
      if(info.fresh)throw Error("已有试操正在使用本机服务，请先结束该会话。");
      ui.uid=s.id;ui.feed=null;ui.rtt=0;
      const draw=await startArms(null,canvas,false,layer);
      if(run!==s){draw.close();return}
      s.draw=draw;canvas.hidden=false;el("poster").hidden=true;
      text("caption",notes[ui.view]);pause(s);tick(s);
    }catch(e){stop(s,e.message)}
  };
  const reset=()=>{if(run?.ready&&!grip(run,0)&&!grip(run,1))run.resetAt=performance.now()};
  el("reset").onclick=()=>{reset();el("reset").blur()};
  el("stop").onclick=()=>stop(run);
  const normalize=e=>e.code==="ShiftRight"?"ShiftLeft":e.code;
  function key(e){
    const s=run,k=normalize(e),down=e.type==="keydown";
    if(!s||!bindings.has(k)||down&&(e.ctrlKey||e.metaKey||e.altKey))return;
    e.preventDefault();
    if(e.repeat)return;
    if(down&&k==="KeyT"){cycleTeach(ui);refreshTeach();return}
    if(down&&k==="Escape"){stop(s);return}
    if(down&&k==="KeyX"){select(views[(views.indexOf(ui.view)+1)%views.length]);return}
    if(!s.ready||!focused)return;
    if(down&&k==="KeyB")reset();
    if(down)s.keys.add(k);else s.keys.delete(k);
    for(const cap of caps)if(code(cap.textContent)===k)cap.classList.toggle("on",down);
    for(const i of [0,1])if(s.grips[i]&&!grip(s,i))s.released[i]=true;
  }
  addEventListener("keydown",key);addEventListener("keyup",key);
  function focus(on){
    focused=on&&!document.hidden;
    if(!focused&&run?.draw){
      const s=run;
      pause(s);
      // The browser may suspend animation frames as soon as the tab hides.
      post({id:s.id,seq:++s.seq,desktop:true,spatial:true,...s.config,view:ui.view,
        tilt:ui.tilt,waitCamera:true}).catch(()=>{});
    }
  }
  addEventListener("blur",()=>focus(false));addEventListener("focus",()=>focus(true));
  document.addEventListener("visibilitychange",()=>focus(!document.hidden&&document.hasFocus()));
  addEventListener("pagehide",()=>stop(run));
  canvas.addEventListener("webglcontextlost",()=>stop(run,"图形上下文中断，请刷新页面。"));
})();
