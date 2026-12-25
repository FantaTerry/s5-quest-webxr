"use strict";
const el=id=>document.getElementById(id), msg=s=>{el("msg").textContent=s};
const ui=window.pilotUI={compact:false,exit:0,rtt:0,view:"fusion",tilt:53};
const views=["fusion","cameras","model"];
function selectView(view){
  ui.view=view;
  for(const b of document.querySelectorAll("[data-view]"))b.setAttribute("aria-pressed",String(b.dataset.view===view));
  el("viewnote").textContent={
    fusion:"立体双臂与相机深度点，配合三路原图。未观测到的区域留空。",
    cameras:"只看头部和两腕图像，保留操作状态。无额外立体模型。",
    model:"仅供对照。显示完整仿真几何，包括被遮挡的部分。"
  }[view];
}
for(const b of document.querySelectorAll("[data-view]"))b.onclick=()=>selectView(b.dataset.view);
selectView(ui.view);
carrySetup(el,false);
const menuHelp={
  press:"241 mm 箱，双臂聚拢夹抱。扳机禁用，右摇杆微调",
  spread:"同一 241 mm 箱，先合小、下探、靠拢，再张爪施压",
  fixed:"双爪夹紧金色凸缘，从 A 区转移到 B 区",
  squeeze:"392 mm 宽箱，先合小，再下探，张爪侧抱",
  plain:"用双爪夹住薄板两端，转向后放在支座上",
  long:"转动长件，对准摆放区域并撤手",
  shelf:"从一格取出，换到同层另一格"
};
const allTasks=Array.from(el("mode").options,e=>({
  id:e.value,label:e.textContent,help:menuHelp[e.value]
}));
el("video").checked=false;
let live=null, loading=false;
async function post(path,body){
  const res=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify(body),signal:AbortSignal.timeout(600)});
  if(!res.ok)throw new Error("HTTP "+res.status);
  return res;
}
const report=s=>post("/state",{event:String(s).slice(0,140)}).catch(()=>{});
async function refresh(){
  if(live||document.hidden)return;
  try{
    const stat=await (await fetch("/status",{cache:"no-store",signal:AbortSignal.timeout(1200)})).json();
    if(stat.version!=="carry-1")throw new Error("wrong version");
    el("online").textContent="●　仿真在线　 /　 MuJoCo";
  }catch(_){el("online").textContent="电脑未连接 · 请重新运行启动脚本"}
}
setInterval(refresh,2200); refresh();
(async()=>{
 const [ar,vr]=await Promise.all(["immersive-ar","immersive-vr"].map(
   type=>navigator.xr?navigator.xr.isSessionSupported(type).catch(()=>false):false));
 el("go").hidden=!vr;el("ar").hidden=!ar;
 msg(ar||vr?"双手柄就绪后，选择透视或 VR。":"电脑用键盘操作。沉浸模式请用 Quest 浏览器打开本页。");
 report("support ar="+ar+" vr="+vr);
})();
el("go").onclick=()=>enter(false);
el("ar").onclick=()=>enter(true);

async function enter(ar){
 if(live||loading)return;
 loading=true;
 const uid=Date.now(),allow=el("allow").checked,mode=el("mode").value;
 const method=el("method").value,variant=Number(el("variant").value);
 ui.options=allTasks.filter(o=>!["press","spread"].includes(o.id)||["direct","A"].includes(method));
 ui.fine=false;
 const video=el("video").checked,independent=el("independent").checked;
 ui.tilt=Number(el("tilt").value);ui.feed=null;ui.recent=null;ui.uid=uid;
 let session=null,draw=null,pending=null,sequence=0,exiting=false,failed=false,finishVideo=null;
 let current=mode,choose=null,disarm=true,accepted=[false,false],lastSend=-Infinity;
 const send=async data=>{
   const start=lastSend=performance.now();
   try{
     const response=await post("/input",{...data,id:uid,seq:++sequence,spatial:true,mode:current,variant,method,independent,record:allow,video,ms:ui.rtt,
       view:ui.view,tilt:ui.tilt,feed:ui.feed});
     if(live===session&&draw){
       const packet=await response.json();
       if(live===session&&packet.session===uid){
         draw.update(packet);
         accepted=packet.activeHands||[false,false];
         if(packet.modeId){
           current=packet.modeId;
           if(data.choose)choose=null;
           if(el("mode").value!==current){el("mode").value=current;el("mode").onchange()}
         }
       }
     }
     const ms=performance.now()-start;
     ui.rtt=ui.rtt ? .85*ui.rtt+.15*ms : ms;
   }catch(_){disarm=true;choose=null;msg("电脑连接中断，请检查设备连接。")}
 };
 try{
   const s=session=await navigator.xr.requestSession(ar?"immersive-ar":"immersive-vr");
   live=s;ui.exit=0;ui.rtt=0;ui.compact=false;ui.menu=null;ui.video="";window.handHint="";
   el("recap").textContent="";
   report(ar?"entered AR":"entered VR");
   s.addEventListener("end",async()=>{
     exiting=true;
     if(pending)await pending;
     if(finishVideo)await finishVideo();
     try{
       const res=await post("/input",{id:uid,spatial:true,independent,record:allow,exit:true});
       const last=await res.json();
       el("recap").textContent="本次结束   ·   受阻 "+last.blocks+" 段　/　标记 "+last.marks+" 次　"+ui.video;
     }catch(_){}
     live=null;loading=false;
     if(!failed){report("ended");msg("已退出。可在本页重新选择练习。")}
     refresh();
   },{once:true});
   const ref=await s.requestReferenceSpace("local");
   draw=await startArms(s,document.createElement("canvas"),ar);
   if(video)finishVideo=startPilotClip(uid,ui);
   let align=null,lastDiag="",latest=0,hold=null,wasX=false,shortB=false;
   const held=new Set(),released=new Set(),precision=new Map();
   // Fine mode scales *new* translations only. Releasing the stick cannot
   // replay the unscaled hand displacement. Each clutch has its own anchor.
   function scaleTranslation(side,sample,valid){
     if(!valid||sample.grip<=.5||current!=="press"){
       precision.delete(side);
       return;
     }
     const raw=sample.pose.slice(0,3);
     const prev=precision.get(side);
     const out=prev?raw.map((v,j)=>prev.out[j]+(v-prev.raw[j])*(ui.fine ? .1 : 1)):raw;
     precision.set(side,{raw,out});
     sample.pose.splice(0,3,...out);
   }
   let wasTeach=true,wasY=false,wasA=false,stickReady=true,suppressA=true,resetOK=false;
   function feedback(t,value){
     if(t-latest>1200||(value!==lastDiag&&t-latest>160)){
       report("XR "+value);lastDiag=value;latest=t;
     }
   }
   ref.addEventListener("reset",()=>{align=null;disarm=true;draw.recenter?.()});
   s.addEventListener("visibilitychange",()=>{disarm=true;hold=null;shortB=false;ui.exit=0;ui.menu=null;choose=null});
   function loop(t,f){
     if(live!==s||exiting)return;
     s.requestAnimationFrame(loop);
     try{
       const drawnView=ui.view;
       const fresh=draw(f,ref),viewer=f.getViewerPose(ref);
       const packet={},diag=[];
       let stick=0,teach=false,fine=false;
       const visible=s.visibilityState==="visible"&&!!viewer;
       align=draw.align;
       if(!align&&viewer){
         const m=viewer.transform.matrix,half=-Math.atan2(m[8],m[10])/2;
         align=[Math.sin(half),Math.cos(half)];
       }
       const [v,w]=align||[0,1],c=w*w-v*v,h=2*v*w;
       for(const src of s.inputSources){
         const side=src.handedness;
         const grip=src.gripSpace?f.getPose(src.gripSpace,ref):null;
         const reason=!src.gripSpace?"no-space":!src.gamepad?"no-pad":src.hand?"hand":!grip?"no-pose":grip.emulatedPosition?"emulated":"ok";
         diag.push(side+"/"+reason);
         if(!["left","right"].includes(side)||reason!=="ok")continue;
         const p=grip.transform.position,q=grip.transform.orientation,b=src.gamepad.buttons;
         if(side==="left")teach=!!b[3]?.pressed;
         if(side==="right")fine=!!b[3]?.pressed;
         const vStick=src.gamepad.axes?.[3]??src.gamepad.axes?.[1]??0;
         if(Math.abs(vStick)>Math.abs(stick))stick=vStick;
         packet[side]={pose:[c*p.x+h*p.z,p.y,-h*p.x+c*p.z,w*q.x+v*q.z,w*q.y+v*q.w,w*q.z-v*q.x,w*q.w-v*q.y],
           grip:b[1]?.value||0,trigger:current==="press"?0:b[0]?.value||0,first:!!b[4]?.pressed,second:!!b[5]?.pressed};
       }
       if(performance.now()-lastSend>=250)disarm=true;
       const loose=visible&&(packet.left?.grip||0)<.4&&(packet.right?.grip||0)<.4;
       if(visible&&packet.left?.first&&!wasX&&ui.menu==null){
         selectView(views[(views.indexOf(ui.view)+1)%views.length]);
       }
       wasX=!!packet.left?.first;
       const switching=drawnView!==ui.view;
       const interrupted=!fresh||!visible||!packet.left||!packet.right||switching||draw.waitCamera;
       if(!interrupted&&!disarm&&ui.menu==null&&teach&&!wasTeach)cycleTeach(ui);
       wasTeach=interrupted||disarm||teach;
       const controlOk=!interrupted&&!disarm&&ui.menu==null;
       ui.fine=current==="press"&&controlOk&&fine;
       for(const side of ["left","right"])scaleTranslation(side,packet[side],controlOk);
       // An absent controller is not a button-up event. A press straddling
       // a dropout, camera switch or re-grip must never become a later mark.
       const takingOver=["left","right"].some((side,i)=>packet[side]?.grip>.5 &&
          (!accepted[i]||!held.has(side)||released.has(side)));
       const y=!!packet.left?.second,a=!!packet.right?.first;
       if(interrupted||disarm){
         ui.menu=null;choose=null;shortB=false;resetOK=false;suppressA=true;
       }else if(!a)suppressA=false;
       else if(takingOver)suppressA=true;
       // Local-only exit works even when the host stops responding.
       const bDown=loose&&packet.right?.second;
       if(bDown){if(hold===null){hold=t;resetOK=!interrupted&&!disarm}}
       else{
         if(packet.right&&loose&&hold!==null&&resetOK)shortB=true;
         if(!packet.right||!loose)shortB=false;
         hold=null;
       }
       const since=hold;
       ui.exit=since===null?0:Math.min(1,(t-since)/1000);
       if(ui.exit>=1){exiting=true;s.end();return}
       if(!interrupted&&!disarm&&loose&&y&&!wasY){
         ui.menu=ui.menu==null?ui.options.findIndex(o=>o.id===current):null;
       }
       if(ui.menu!=null){
         if(Math.abs(stick)<.32)stickReady=true;
         if(stickReady&&Math.abs(stick)>.66){
           ui.menu=(ui.menu+ui.options.length+Math.sign(stick))%ui.options.length;
           stickReady=false;
         }
         if(a&&!suppressA&&!wasA&&loose&&packet.left){
           choose=ui.options[ui.menu].id;ui.menu=null;suppressA=true;
         }
         if(shortB){shortB=false;ui.menu=null}
       }
       wasY=y;wasA=a;
       if(packet.right&&suppressA)packet.right.first=false;
       if((ui.menu!=null||choose)&&packet.left&&packet.right){
         if(choose&&loose){
           packet.choose=choose;
           if(choose==="press")packet.left.trigger=packet.right.trigger=0;
         }
         if(!loose){ui.menu=null;choose=null;disarm=true}
       }
       // Even while waiting for a reply, retain a dropped frame or a brief
       // release. A re-grip must never bridge the intervening hand motion.
       if(pending){
         if(interrupted)disarm=true;
         else for(const side of held)if(packet[side].grip<=.5)released.add(side);
         return;
       }
       if(packet.right){
         packet.right.second=shortB;
         shortB=false;
       }
       window.handHint=(packet.left?"左 ✓":"左 —")+"    "+(packet.right?"右 ✓":"右 —");
       const waitCamera=visible&&(switching||draw.waitCamera);
       // An incomplete pair already stops the host. Forward the tracked hand
       // so the panel identifies which controller is missing.
       const valid=fresh&&visible&&!waitCamera&&(!disarm||!packet.left||!packet.right);
       held.clear();
       if(valid&&packet.left&&packet.right){
         for(const side of ["left","right"])if(packet[side].grip>.5){
           held.add(side);
           if(released.has(side))packet[side].regrip=true;
         }
       }
       released.clear();
       feedback(t,ui.view+" "+(ar?"AR ":"VR ")+(valid?(diag.join(" ")||"wait"):"pause"));
       disarm=false;
       pending=send(waitCamera?{...packet,waitCamera:true}:valid?packet:{}).finally(()=>{pending=null});
     }catch(e){
       failed=true;exiting=true;msg("显示中断 · "+e.message);report("draw "+e.message);s.end();
     }
   }
   s.requestAnimationFrame(loop);
 }catch(e){
   failed=true;loading=false;msg("未进入 · "+e.message);report(e.name+" "+e.message);
   if(session)Promise.resolve(session.end()).catch(()=>{});
 }
}
