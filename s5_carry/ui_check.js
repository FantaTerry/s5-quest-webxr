// Only loaded by ui_check.py. Emulate an XR device in a temporary tab.
// Exercise the original page, JS controller sampling and rendering over HTTP.
"use strict";
(async()=>{
  const sleep=ms=>new Promise(r=>setTimeout(r,ms));
  const done=event=>fetch("/result",{method:"POST",body:event});
  const by=id=>document.getElementById(id);
  const mode=window.testMode;
  const set=(id,v)=>{by(id).value=v;by(id).dispatchEvent(new Event("change"))};
  const pose=async()=>await (await fetch("/pose")).json();
  const key=(letter,on)=>{
    const code=letter===" "?"Space":letter==="Shift"?"ShiftLeft":"Key"+letter;
    window.dispatchEvent(new KeyboardEvent(on?"keydown":"keyup",{code}));
  };
  const down=(...keys)=>keys.forEach(k=>key(k,true));
  const up=(...keys)=>keys.forEach(k=>key(k,false));
  const tap=k=>{down(k);up(k)};
  const assert=(v,msg)=>{if(!v)throw Error(msg)};
  const wristRows=[],snapshots={},wristCapture={};
  function captureWrist(){
    if(mode!=="xr-wrist"||!wristCapture.canvas||!wristRows.length)return;
    const label=wristRows.at(-1);
    const name=label.startsWith("下压")?"down":/左 \+[2-9]\.\d+　右 \+[2-9]\./.test(label)?"up":null;
    if(name&&!snapshots[name]){
      // Capture the rendered WebGL canvas before the browser clears it.
      snapshots[name]=new Promise(resolve=>wristCapture.canvas.toBlob(resolve,"image/png"));
    }
  }
  if(mode.includes("wrist")){
    // Observe strings actually drawn to the browser's camera and model panels.
    const text=CanvasRenderingContext2D.prototype.fillText;
    CanvasRenderingContext2D.prototype.fillText=function(s,...args){
      if(String(s).includes("模拟腕垂向"))wristRows.push(String(s));
      return text.call(this,s,...args);
    };
  }
  function checkWristDraw(packet){
    // Pure render tests only. Never inject this offscreen fixture into a live session.
    for(const [upN,expect,down] of [
        [[null,null],"左 未知　右 未知",false],
        [[-2,null],"左 -2.00　右 未知",false],
        [[1,-2],"左 +1.00　右 -2.00",false],
        [[1,-2.01],"左 +1.00　右 -2.01",true]]){
      const p={...packet, feedback:{...packet.feedback,upN}};
      for(const view of ["fusion","cameras","model"]){
        const ctx=document.createElement("canvas").getContext("2d");
        const ui={view,teach:"A",exit:0,tilt:53};
        const before=wristRows.length;
        const render=live=>view==="model"?drawPilotPanel(ctx,p,live,ui,true):
          drawCameraPanel(ctx,pilotScreen(view),p,live,ui,true);
        render(true);
        assert(wristRows.length===before+1&&wristRows.at(-1).includes(expect)&&
               wristRows.at(-1).startsWith("下压")===down,"wrist "+view+" "+upN);
        render(false);
        assert(wristRows.at(-1).includes("左 未知　右 未知"),"stale wrist reading");
      }
    }
    wristRows.length=0;
  }
  function verifyWrist(rows){
    const up=rows.find(s=>/左 \+[2-9]\.\d+　右 \+[2-9]\./.test(s));
    const down=rows.find(s=>s.startsWith("下压")&&s.includes("左 -")&&s.includes("右 -"));
    assert(up&&down,"missing upward/downward readings "+JSON.stringify([up,down]));
    return up+" / "+down;
  }
  async function desktop(){
    const info=by("status");
    const ready=()=>info.dataset.phase==="ready";
    const through=async(fn,label,ms=7000)=>{
      const end=performance.now()+ms;
      let p;
      do{
        p=await pose();
        if(ready()&&fn(p))return p;
        await sleep(15);
      }while(performance.now()<end);
      throw Error(label+" / "+info.textContent+" / "+by("hint").textContent+" / "+JSON.stringify([p.modeId,p.method,p.actual,p.gaps,p.feedback]));
    };
    const press=["press","press-keys","wrist","wrist-off"].includes(mode);
    if(press)assert(by("mode").value==="press"&&by("jawKeys").hidden,"default press");
    const task=press?"press":["long","shelf","plain","spread"].includes(mode)?mode:"fixed";
    const method=mode==="long"?"B":mode==="shelf"?"C":"direct";
    if(mode==="spread"){
      set("mode","plain");set("method","B");set("mode","spread");
      assert(by("method").value==="direct"&&!by("jawKeys").hidden&&
       Array.from(by("method").options).filter(o=>!o.disabled).map(o=>o.value).join(",")==="direct,A","spread methods");
    }
    set("mode",task);set("method",method);
    set("variant",mode==="shelf"?"1":"0");
    by("record").checked=mode==="desktop";
    by("start").click();
    const begin=await through(p=>p.modeId===task&&p.method===method,"initial");
    assert(!begin.task&&begin.shelf,"unexpected privileged scene");
    tap("T");
    await through(()=>by("teachValue").textContent.includes("示教点 A"),"reference A");
    if(mode==="wrist"||mode==="wrist-off"){
      checkWristDraw(begin);
      const box=by("wristLine");
      if(mode==="wrist-off"){
        assert(begin.feedback.upN.every(n=>n===null),"missing sensor");
        await through(()=>box.textContent.includes("左 未知　右 未知")&&!box.classList.contains("warn")
          &&wristRows.some(s=>s.includes("左 未知　右 未知")),"unknown wrist");
        return "ok wrist-off";
      }
      const logs=[];
      new MutationObserver(()=>logs.push(box.textContent)).observe(box,{childList:true});
      await pressTransfer(begin,through);
      verifyWrist(wristRows);
      return "ok wrist "+verifyWrist(logs);
    }
    if(mode==="carry")return keyboardTransfer(begin,through);
    if(mode==="press-keys")return pressTransfer(begin,through);
    down("Z","W");
    const moved=await through(p=>p.actual[0][0]>begin.actual[0][0]+.003,"left step");
    up("W");down("F");
    if(!press)await through(p=>p.gaps[0]<begin.gaps[0]-1,"left jaw");
    else{
      await sleep(190);
      assert((await pose()).gaps.every(g=>g===80),"keyboard changed fixed opening");
    }
    up("F","Z");
    const parked=await through(p=>!p.gripped,"release");
    assert(parked.actual[1].every((v,j)=>Math.abs(v-begin.actual[1][j])<.0002),"right changed");
    if(mode==="desktop"){
      down("P"); await through(p=>p.marks===1,"marker");up("P");
    }
    for(const view of ["cameras","model","fusion"]){
      tap("X");
      const p=await through(p=>p.view===view&&info.dataset.view===view,"switch "+view);
      assert((!!p.task)===(view==="model")&&!p.gripped,"view "+view);
    }
    const reset=async()=>{
      tap("B");
      const p=await through(p=>Math.abs(p.gaps[0]-begin.gaps[0])<.2&&p.actual[0].every((v,j)=>Math.abs(v-begin.actual[0][j])<.0002),"reset");
      await sleep(400);
      return p;
    };
    await reset();
    down(" ","W");
    await through(p=>p.actual.every((v,i)=>v[0]>begin.actual[i][0]+.003),"symmetric movement");
    up("W");
    down("F");
    if(!press)await through(p=>p.gaps.every((x,i)=>x<begin.gaps[i]-1),"symmetric closure");
    up("F");
    const opening=await pose(),dist=p=>Math.hypot(...p.actual[0].map((v,j)=>v-p.actual[1][j]));
    down("C");
    await through(p=>dist(p)<dist(opening)-.004,"inward");
    up("C");down("G");
    await through(p=>dist(p)>=dist(opening)-.001,"outward");
    up("G");
    const pivot=await pose();
    down("Shift","A");
    await through(p=>p.actual[0][0]<pivot.actual[0][0]-.001&&p.actual[1][0]>pivot.actual[1][0]+.001,"orbit");
    up("Shift","A");
    window.dispatchEvent(new Event("blur"));await sleep(300);
    window.dispatchEvent(new Event("focus"));
    const resumed=await through(p=>!p.gripped,"interruption");
    up(" ");await sleep(160);
    const final=await pose();
    assert(!final.gripped,"stale grip");
    await reset();
    return "ok "+task+" "+method;
  }
  async function pressTransfer(begin,through){
    const {push,move,lift,yaw}=window.testSteps;
    const phase=name=>fetch("/segment",{method:"POST",body:name});
    const center=(p,j)=>(p.actual[0][j]+p.actual[1][j])/2;
    const span=p=>Math.hypot(...p.actual[0].map((v,j)=>v-p.actual[1][j]));
    const rotation=p=>Math.atan2(p.actual[1][0]-p.actual[0][0],p.actual[0][1]-p.actual[1][1])*180/Math.PI;
    async function adjust(key,error,fast=.005,slow=.0003,shift=false){
      if(shift)down("Shift");
      down(key);
      await through(p=>error(p)<fast,key+" gross",12000);
      down("V");
      await through(p=>error(p)<slow,key+" trim");
      up("V",key,"Shift");
      await sleep(120);
    }
    const x=center(begin,0),y=center(begin,1),z=center(begin,2)-push;
    await phase("approach");down(" ");
    await through(p=>p.activeHands.every(Boolean),"grip");
    await adjust("E",p=>center(p,2)-z);
    await phase("close");
    const target=span(begin)-.065;
    await adjust("C",p=>span(p)-target,.005,.00008);
    assert((await pose()).feedback.touch.every(Boolean),"No contact");
    await phase("lift");
    await adjust("Q",p=>z+lift-center(p,2));
    tap("T");await phase("transfer");
    await adjust("A",p=>y+move[1]-center(p,1));
    await adjust("W",p=>x+move[0]-center(p,0));
    await adjust("A",p=>yaw-rotation(p),3,.05,true);
    await phase("lower");
    await adjust("E",p=>center(p,2)-z,.008,.0004);
    await phase("open");
    await adjust("G",p=>span(begin)-span(p));
    await phase("retract");
    await adjust("Q",p=>z+push-center(p,2));
    up(" ");await phase("rest");await sleep(850);
    return "ok press keyboard";
  }
  async function keyboardTransfer(begin,through){
    // Synthetic key events use the operator page. The check reads only the
    // normal TCP, measured fingers and public status, never the model view.
    const phase=name=>fetch("/segment",{method:"POST",body:name});
    const start=begin.actual[0],{push,move,lift}=window.testSteps;
    const go=async(axis,goal,keys,name)=>{
      const direction=Math.sign(goal-(await pose()).actual[0][axis]);
      const forward=direction>0?keys[0]:keys[1];
      const remain=p=>(goal-p.actual[0][axis])*direction;
      down(forward);
      await through(p=>remain(p)<.006,name);
      down("V");
      await through(p=>remain(p)<.0004,name+" trim");
      up(forward,"V");
      await sleep(135);
    };
    await phase("approach");
    down(" ");
    await through(p=>p.activeHands.every(Boolean),"clutch");
    await go(0,start[0]+push,"WS","approach");
    await phase("close");
    down("F");
    await through(p=>p.feedback.touch.every(Boolean)&&p.shelf.requested.every(g=>g<25.5),"engage");
    up("F");await sleep(220);
    await phase("lift");
    await go(2,start[2]+lift,"QE","lift");
    tap("T");await phase("transfer");
    await go(1,start[1]+move[1],"AD","left");
    await go(0,start[0]+push+move[0],"WS","forward");
    await phase("place");
    await go(2,start[2],"QE","down");
    await phase("open");
    down("R");
    await through(p=>p.gaps.every(g=>g>78.5),"release");
    up("R");await sleep(200);
    await phase("retreat");
    await go(0,start[0]+push+move[0]-.065,"WS","withdraw");
    up(" ");
    await phase("settle");await sleep(800);
    return "ok fixed keyboard";
  }
  if(!mode.startsWith("xr")){
    try{
      if(mode==="page"){
        await sleep(850);assert(document.images[0].naturalWidth>0&&by("mode").value==="press","poster and initial task");await done("ok page");
      }else await done(await desktop());
    }catch(e){await done("failed "+e.message)}
    return;
  }
  const buttons=()=>Array.from({length:6},()=>({value:0,pressed:false}));
  const sources=["left","right"].map((handedness,i)=>({
    handedness,gamepad:{buttons:buttons(),axes:[]},gripSpace:{
      transform:{position:{x:i ? .2 : -.2,y:1.2,z:-.4},orientation:{w:1,x:0,y:0,z:0}}}
  }));
  const both=(button,value)=>sources.forEach(s=>s.gamepad.buttons[button].value=value);
  const a=sources[1].gamepad.buttons[4], x=sources[0].gamepad.buttons[4];
  let held=null;
  const angle=.69,c=Math.cos(angle),sn=Math.sin(angle);
  const eye={transform:{matrix:[1,0,0,0,0,c,-sn,0,0,sn,c,0,0,0,0,1]},views:[{
    eye:"left", projectionMatrix:new Float32Array([.84,0,0,0,0,1.07,0,0,0,0,-1.007,-1,0,0,-.056,0]),
    transform:{inverse:{matrix:new Float32Array([1,0,0,0,0,c,sn,0,0,-sn,c,0,0,0,0,1])}}
  }]};
  const frame={getViewerPose:()=>eye,getPose:space=>held===space?null:space};
  const s=Object.assign(new EventTarget(),{
    updateRenderState(){},visibilityState:"visible",inputSources:sources,
    requestReferenceSpace:async()=>new EventTarget(),
    requestAnimationFrame:fn=>requestAnimationFrame(t=>{fn(t,frame);captureWrist()}),
    end(){this.dispatchEvent(new Event("end"))}
  });
  window.XRWebGLLayer=class{
    constructor(session,gl){
      this.framebuffer=null;wristCapture.canvas=gl.canvas;
      gl.canvas.width=1296;gl.canvas.height=1018;
      document.body.style.overflow="hidden";document.body.appendChild(gl.canvas);
      gl.canvas.style="position:fixed;inset:0;z-index:100";
    }
    getViewport(){return {x:0,y:0,width:1296,height:1018}}
  };
  WebGL2RenderingContext.prototype.makeXRCompatible=null;
  Object.defineProperty(navigator,"xr",{value:{requestSession:async()=>s,isSessionSupported:async()=>true}});
  let shown=null;
  const drawPanel=window.drawCameraPanel;
  window.drawCameraPanel=(ctx,layout,p,live,ui,ok)=>{
    drawPanel(ctx,layout,p,live,ui,ok);
    if(live&&ok&&p.shelf) shown={...p, hands:[0,1].map(i=>pilotHandState(p,i,live,ok).text)};
  };
  const until=async(fn,label)=>{
    const end=performance.now()+7000;
    while(performance.now()<end){
      if(shown&&fn(shown))return shown;
      await sleep(30);
    }
    throw Error(label+" / "+shown?.shelf?.state+" / "+shown?.hands+" / "+by("msg").textContent);
  };
  // A normal caller supplies only these controller fields. No synthetic
  // status, camera frames, FK or grasp flags are injected into the page.
  async function virtualTransfer(){
    const {mode:task,method,inputs}=window.testSteps;
    by("allow").checked=false;set("mode",task);set("method",method);
    by("go").click();
    await until(p=>p.modeId===task&&p.method===method&&p.shelf.state==="保持","start");
    if(mode==="xr-wrist")checkWristDraw(shown);
    const interval=25,start=performance.now();
    let segment="";
    while(true){
      const sample=Math.min(inputs.length-1,Math.floor((performance.now()-start)/interval));
      const [label,raw]=inputs[sample];
      if(label!==segment){
        segment=label;
        await fetch("/segment",{method:"POST",body:label});
      }
      for(const source of sources){
        const h=raw[source.handedness];
        const [x,y,z,i,j,k,w]=h.pose;
        source.gripSpace.transform={position:{x,y,z},orientation:{x:i,y:j,z:k,w}};
        source.gamepad.buttons[1].value=h.grip;
        source.gamepad.buttons[0].value=task==="press"?1:h.trigger;
      }
      if(sample===inputs.length-1)break;
      await new Promise(r=>requestAnimationFrame(r));
    }
    await sleep(650);
    await until(p=>!p.gripped&&!p.task&&p.shelf.state==="保持","exit");
    s.end();
    await until(()=>by("recap").textContent.includes("标记 0 次"),"session end");
    if(mode==="xr-wrist"){
      const readings=verifyWrist(wristRows);
      for(const id of ["up","down"]){
        const png=await snapshots[id];
        assert(png&&png.size>25000,"missing wrist image "+id);
        const response=await fetch("/wrist-"+id,{method:"POST",body:png});
        assert(response.ok,"wrist picture response");
      }
      return "ok xr-wrist "+readings;
    }
    return "ok "+task+" "+method;
  }
  try{
    if(mode!=="xr"){
      await done(await virtualTransfer());
      return;
    }
    by("allow").checked=true;set("mode","fixed");set("method","A");
    by("go").click();
    await until(p=>p.modeId==="fixed"&&p.method==="A"&&p.shelf.state==="保持","start");
    const choose=async(i,target,task)=>{
      const y=sources[0].gamepad.buttons[5],pad=sources[0].gamepad;
      y.pressed=true;
      await until(()=>window.pilotUI.menu===i,"open task menu");
      y.pressed=false;
      while(i!==target){
        pad.axes=[0,0,0,1];
        i=(i+1)%window.pilotUI.options.length;
        await until(()=>window.pilotUI.menu===i,"select task");
        pad.axes=[];await sleep(100);
      }
      a.pressed=true;
      await until(()=>window.pilotUI.menu==null,"confirm");
      a.pressed=false;
      await until(p=>p.modeId===task&&p.method==="A"&&p.shelf.state==="保持","task changed to "+task);
      assert(!shown.marks,"unexpected marker");
    };
    const index=mode=>window.pilotUI.options.findIndex(o=>o.id===mode);
    await choose(index("fixed"),index("squeeze"),"squeeze");
    await choose(index("squeeze"),index("press"),"press");
    both(0,1);both(1,1);
    const pressed=await until(p=>p.gripped&&p.gaps.every(g=>g===80),"locked opening");
    sources[1].gamepad.buttons[3].pressed=true;
    await until(()=>window.pilotUI.fine,"engage precision");
    sources[0].gripSpace.transform.position.z-=.02;
    const fine=await until(p=>p.actual[0][0]>pressed.actual[0][0]+.0015,"fine displacement");
    sources[1].gamepad.buttons[3].pressed=false;
    const released=await until(p=>!window.pilotUI.fine&&p.packet>=fine.packet+3,"release precision");
    assert(Math.abs(released.actual[0][0]-pressed.actual[0][0]-.002)<.0001,"precision jump");
    both(1,0);
    await until(p=>!p.gripped,"release");both(1,1);
    await until(p=>p.gripped&&p.gaps.every(g=>g===80),"no trigger matching");
    both(0,0);both(1,0);
    await until(p=>!p.gripped,"release");
    await choose(index("press"),index("spread"),"spread");
    assert(shown.method==="A"&&shown.modeId==="spread","spread task");
    await choose(index("spread"),index("long"),"long");
    both(1,1);
    await until(p=>p.hands.every(h=>h==="跟随"),"grip");
    both(0,.5);
    const matched=await until(p=>p.gaps.every(g=>Math.abs(g-40)<.2),"close");
    held=sources[1].gripSpace;
    a.pressed=true;
    await until(p=>!p.gripped&&p.hands.includes("未跟踪"),"tracking loss");
    both(1,0);both(0,0);held=null;
    await until(p=>p.shelf.state==="保持","released");
    both(1,1);
    const blocked=await until(p=>!p.gripped&&p.hands.every(h=>h==="待接管"),"takeover");
    sources[0].gripSpace.transform.position.z-=.09;
    await until(p=>p.packet>=blocked.packet+3,"blocked motion");
    both(0,.5);
    const resumed=await until(p=>p.hands.every(h=>h==="跟随"),"recover");
    if(resumed.marks||JSON.stringify(resumed.actual)!==JSON.stringify(matched.actual))
      throw Error("stale input replayed");
    a.pressed=false;await sleep(180);a.pressed=true;
    await until(p=>p.marks===1,"marker");a.pressed=false;
    x.pressed=true;
    await until(p=>p.view==="cameras"&&!p.gripped&&p.shelf.state==="暂停跟随","switch pause");
    x.pressed=false;both(1,0);
    await until(p=>p.view==="cameras"&&p.shelf.state==="保持","released after switch");
    sources[0].gamepad.buttons[3].pressed=true;
    await until(()=>window.pilotUI.teach==="A","reference");
    sources[0].gamepad.buttons[3].pressed=false;
    both(1,1);
    await until(p=>p.gripped&&p.marks===1,"new grip");
    await sleep(160);
    s.end();
    await until(()=>by("recap").textContent.includes("标记 1 次"),"session end");
    await done("ok xr");
  }catch(e){await done("failed "+e.message)}
})();
