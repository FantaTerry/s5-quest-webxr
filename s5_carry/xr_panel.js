"use strict";
// Shared startup, telemetry and clutch semantics for the two frontends.
// Only the model renderer at the end of this file consumes full scene props.
window.carrySetup=function(el,desktop){
  const controls=["mode","variant","independent","method","tilt"];
  let view="fusion",tilt=53;
  if(desktop){
    let saved;
    try{
      saved=JSON.parse(sessionStorage.getItem("carry.config"));
      sessionStorage.removeItem("carry.config");
    }catch(_){}
    if(saved){
      if(["fusion","cameras","model"].includes(saved.view))view=saved.view;
      if(saved.tilt==="18")tilt=18;
      for(const k of controls){
        const e=el(k);
        if(!e)continue;
        if(e.type==="checkbox")e.checked=saved[k]!==false;
        else if(Array.from(e.options).some(o=>o.value===saved[k]))e.value=saved[k];
      }
    }
  }else el("desk").addEventListener("click",()=>{
    const config={view:window.pilotUI.view};
    for(const k of controls)config[k]=el(k).type==="checkbox"?el(k).checked:el(k).value;
    try{sessionStorage.setItem("carry.config",JSON.stringify(config))}catch(_){}
  });
  function render(){
    const mode=el("mode").value, press=mode==="press";
    for(const option of el("method").options){
      option.disabled=(press||mode==="spread")&&["B","C"].includes(option.value);
    }
    if(el("method").selectedOptions[0]?.disabled)el("method").value="direct";
    const method=el("method").value;
    const reverse=el("variant").value==="1",solo=el("independent").checked;
    const shared=method==="B"||method==="C";
    const hints={
      press:"压板夹抱　241 mm 箱，PGI 固定张开 80 mm，扳机禁用。先下探到箱子两侧，再聚拢夹箱，搬到 B 区，放稳再分开、上撤。",
      spread:"对照 · 同箱张爪　与压板夹抱共用 241 mm 箱。先合小，再下探、双臂靠拢，张爪挤压侧壁。放稳后先合小，再分开上撤。",
      squeeze:"对照 · 宽箱张爪　392 mm 箱。先合小爪距，下探到箱子两侧，再张爪侧抱。放稳后合小松开，向上退出。",
      plain:"普通薄板　对准支座两端悬空的板边，转向后放在新标线处。",
      fixed:"对照 · 双凸缘箱　双手把工件从 A 区移到 B 区，放稳后松爪撤回。",
      long:"大件转运　抬离台面后调整方向，放到新区域，再松爪退出。",
      shelf:"货架换格　"+(reverse?"从左格取出，换到右格。":"从右格取出，换到左格。")+"先退出格口，再横移。"
    };
    el("variant").options[0].textContent=mode==="shelf"?"右格 → 左格":"标准布局";
    el("variant").options[1].textContent=mode==="shelf"?"左格 → 右格":mode==="fixed"?"分离布局":"反向布局";
    const methodHint=press?"使用直接跟手或 A，改变两臂间距来调节挤压。按住右摇杆微调。":
      mode==="spread"?"直接跟手或 A。先扣扳机收窄，松扳机张爪施压。":
      shared?(method==="C"&&mode!=="squeeze"?"双握合爪时辅助对平。":"")+"双侧接触后可联动。联动时需双握，右手控中点和转向，松一侧都停。":
      "两手分别控制同侧手臂的位置、朝向和连续爪距。";
    if(desktop){
      el("jawKeys").hidden=press;
      el("pairKeys").textContent=press?"双握，用左手键同步移动":"双握，用左手键同步移动和开合";
      el("gripHint").textContent=press?"聚拢时按住 V 减速或 N 微调。":"扳机按提示对齐。";
      for(const hand of ["left","right"])el(hand+"Request").textContent=press?"开度固定，扳机禁用":"扳机 —";
      el("graspHint").textContent=press?"双臂靠拢挤压普通箱。":["spread","squeeze"].includes(mode)?"用内指外侧面挤压箱壁。":mode==="plain"?"直接夹薄板两端。":"工件带双凸缘，分别对准两处金色凸缘。";
      el("modeHint").textContent=hints[mode]+(shared?"　"+methodHint:"");
      el("methodNote").textContent=shared?"联动时双握，右手主导":solo?"独立侧握　松哪边停哪边":"需双握　松任一侧都停";
    }else{
      el("triggerHint").textContent=press?"禁用 · 开度固定":"越紧越合";
      el("hint").textContent=hints[mode]+(press?"":["spread","squeeze"].includes(mode)?"用内指外侧面挤压。":mode==="plain"?"直接夹板端，无凸缘。":"模拟带双凸缘的工件，对准两处金色凸缘。");
      el("methodHelp").textContent=methodHint;
      el("gripkey").textContent=solo?"分别侧握":"同时侧握";
      el("gripnote").textContent=solo?"独立控制时松哪边停哪边，再握重新对齐。":"双手同时侧握才跟随，松开任意一侧即全停。";
    }
  }
  for(const k of controls)if(el(k))el(k).onchange=render;
  render();
  return {view,tilt};
};

// The optional A/B overlay uses fixed taught TCP references only. It never
// follows the object and is never selected by an inferred task phase.
window.cycleTeach=ui=>{
  ui.teach=ui.teach==="A"?"B":ui.teach==="B"?null:"A";
};
window.teachReadout=(p,ui)=>{
  const name=ui.teach;
  if(!name)return "";
  const dr=p?.feedback?.["to"+name+"mm"],angles=p?.feedback?.["yawTo"+name+"deg"];
  if(![0,1].every(i=>dr?.[i]?.length===3&&dr[i].every(Number.isFinite)))return "示教偏差未知";
  const val=t=>Math.abs(t)<.05?"0":t.toFixed(1);
  const side=i=>(i?"右 ":"左 ")+dr[i].map(val).join(" / ")+" · "+(Number.isFinite(angles?.[i])?val(angles[i])+"°":"—");
  return "到示教点 "+name+"　前 / 左 / 上 mm · 偏航　　"+side(0)+"　　 "+side(1);
};

window.carryForce=function(p,i){
  const touch=p?.feedback?.touch?.[i],force=p?.feedback?.forceN?.[i];
  const value=Number.isFinite(force)?force.toFixed(1)+" N":"—";
  const text=touch===true?"接触":touch===false?"未检出":"未知";
  return text+"  "+value;
};

// Display only. No support or release state is inferred from these readings.
window.carryWrist=function(p){
  const a=p?.feedback?.upN;
  const valid=i=>Number.isFinite(a?.[i]);
  const signed=i=>!valid(i)?"未知":Math.abs(a[i])<.005?"0.00":(a[i]>0?"+":"")+a[i].toFixed(2);
  const down=valid(0)&&valid(1)&&a[0]+a[1]<-1;
  const label=(down?"下压　":"")+"模拟腕垂向 N　左 "+signed(0)+"　右 "+signed(1);
  return {down,label};
};

window.carryStatus=function(p){
  const paired=p?.feedback?.coupled;
  const method=p?.method==="direct"?"直接":p?.method||"—";
  return method+" · "+(paired===true?"双握右手主导":paired===false?"分臂控制":"联动状态未知");
};

// Two projected models share the same live joint matrices as the user's arms.
// A small depth range keeps the auxiliary views inside their panel boundaries.
window.miniPose = function(first) {
  const yaw=first?0:Math.PI+.49, pitch=first?.71:.33;
  const c=Math.cos(yaw),s=Math.sin(yaw),v=Math.cos(pitch),w=Math.sin(pitch);
  const k=first?.201:.151, mid=first?[.225,0,1.235]:[.04,0,.84];
  const rows=[[.023*c*v,.023*s*v,-.023*w],[-k*s,k*c,0],[k*c*w,k*s*w,k*v]];
  const centre=[1.226,first?.621:-.621,1.61];
  const shift=rows.map((r,i)=>centre[i]-r.reduce((a,t,j)=>a+t*mid[j],0));
  return new Float32Array([rows[0][0],rows[1][0],rows[2][0],0,
    rows[0][1],rows[1][1],rows[2][1],0,rows[0][2],rows[1][2],rows[2][2],0,
    ...shift,1]);
};

// The host can pause both arms even when one or both side grips are held.
// Use its accepted input mask for all three views, never raw button pressure.
window.pilotHandState = function(p,i,live,ready=true){
  const tracked=!!(live&&p.control?.[i]?.tracked);
  const s=p.shelf,need=!!(s&&tracked&&ready&&s.need[i]);
  const active=!!(s&&tracked&&ready&&!need&&p.activeHands?.[i]);
  // A refused two-arm shelf step is rolled back as a pair. The orange
  // geometry still identifies which side caused the restriction.
  const limited=active&&!!p.diagnostic?.cause;
  const coupled=!!p.feedback?.coupled;
  const text=!live?"失联":!tracked?"未跟踪":!ready?"暂停":need?"待接管":
             limited?"受限":active?coupled?i?"主导":"联动":"跟随":"保持";
  let match="";
  if(p.modeId==="press")match="开度固定　扳机禁用";
  else if(s&&tracked&&ready&&!active){
    const requested=Math.round(10*s.requested[i])/10,goal=Math.round(10*s.gaps[i])/10;
    match=need?"扳机 "+requested+" mm　"+(requested>goal?"扣至":"松至")+" "+goal+" mm"
              :"扳机对应 "+requested+" mm";
  }
  return {tracked,active,text,match,alert:!tracked||!ready||need||limited};
};

// All views use the same control feedback. Never derive a grasp, support
// state or next action from the full scene, trigger value or jaw opening.
window.shelfPrompt=function(p){
  const s=p.shelf,d=p.diagnostic||{};
  if(!s)return {state:"等待控制状态",hint:"请先松开两侧 Grip",alert:true};
  const need=s.need.some(Boolean);
  let state=s.state,hint=s.hint;
  if(!need&&d.cause&&!state.includes(d.cause)&&!hint.includes(d.cause)){
    state+=" · "+d.cause;
  }
  if(p.modeId==="press"&&state==="跟随"&&!d.cause)hint="双臂聚拢夹抱，放稳再分开。接触无法单独证明承托";
  if(p.feedback?.coupled&&!need&&!d.cause&&["跟随","保持"].includes(state)){
    hint="已联动，双握后用右手平移和转动，任一松握都停";
  }
  return {state,hint,alert:need||!!d.cause||/等待|受限|限步|重握|暂停|中断|追赶/.test(state)};
};

window.drawPilotPanel = function(ctx,p,live,ui,ready=true) {
  const cyan="#68e7ca",fg="#f4f8ff",pale="#b6c7dc",warn="#ffc56b",bg="#0d1c2c";
  const rect=(x,y,w,h,c,r=18)=>{
    ctx.fillStyle=c;ctx.beginPath();ctx.roundRect(x,y,w,h,r);ctx.fill();
  };
  function line(x,y,label,size,color=fg,weight=550,width=1000) {
    ctx.fillStyle=color;ctx.textAlign="left";ctx.textBaseline="middle";
    ctx.font=weight+" "+size+"px system-ui, sans-serif";
    ctx.fillText(label,x,y,width);
  }
  ctx.clearRect(0,0,2048,512);
  if(!ui.compact){
    for(const [x,title] of [[0,"同向全臂"],[1580,"整机姿态"]]){
      rect(x,0,468,512,bg,26);rect(x+12,69,444,429,"#263c50",19);
      rect(x+27,24,9,28,cyan,3);line(x+53,39,title,33,fg,650);
      line(x+342,39,x?"斜前方":"俯视",25,pale);
      for(let i=0;i<7;i++)rect(x+37+i*65,470,3,i===3?16:7,"#587083",1);
    }
  }
  rect(484,0,1080,512,bg,26);
  if(ui.menu!=null&&live&&!ui.exit){
    line(520,43,"选择任务",39,cyan,750);
    line(803,43,"上下拨摇杆　 A 进入　 Y 返回",30,pale);
    for(const [i,opt] of ui.options.entries()){
      const y=102+i*58,sel=i===ui.menu;
      rect(510,y-25,1025,50,sel?"#327266":"#192f43",12);
      line(530,y,(sel?"›  ":"   ")+opt.label,29,sel?fg:cyan,650,270);
      line(820,y,opt.help,26,sel?fg:pale,500,690);
    }
    return;
  }
  line(517,48,"S5",46,cyan,800);
  line(605,48,p.mode,36,fg,650,218);
  if(ui.video)line(835,48,ui.video,26,"#ffc4ae",650,220);
  let saving=p.saveError?"写入失败":p.limited?"已达上限":p.record?"事件记录中":p.allowed?"待记录":"记录关闭";
  rect(1083,38,15,15,p.record?"#ff8177":pale,8);
  line(1110,48,saving,28,p.record?"#ffb1a6":pale,550,182);
  line(1320,48,"受阻 "+p.blocks+"   标记 "+p.marks,28,pale,550,216);
  const controls=p.control||[{},{}];
  for(let i=0;i<2;i++){
    const h=controls[i]||{},x=514+i*522;
    const {tracked:ok,active,text,match,alert}=pilotHandState(p,i,live,ready);
    rect(x,97,501,112,"#192f43");
    line(x+19,130,(i?"右臂":"左臂")+"  "+text,30,!ok||alert?warn:active?cyan:pale,650,202);
    line(x+240,130,live?(p.modeId==="press"?"固定 ":"爪距 ")+Math.round(p.gaps[i])+" mm":"爪距 —",29,fg,600,217);
    if(match){line(x+19,176,match,29,alert?warn:pale,650,462);continue}
    for(const [j,name,value] of [[0,"侧握",h.grip],[1,"扳机",h.trigger]]){
      const dx=x+19+j*234;
      line(dx,176,name,24,pale);rect(dx+65,169,148,13,"#344c5f",7);
      if(ok&&value>0)rect(dx+65,169,Math.max(4,Math.min(value,1)*148),13,j?warn:cyan,6);
    }
  }
  let {state:status,hint,alert}=shelfPrompt(p);
  if(!live){status="连接中断 · 请松开侧握";hint="检查连接，再松开双侧握后重握"}
  else if(ui.exit>0){status="继续按住，退出后回到浏览器";hint="松开 B 可取消"}
  else if(!ready){status="切换视图 · 暂停跟随";hint="画面恢复后，先松开双侧握再握"}
  line(520,255,status,39,!live||!ready||alert||ui.exit?warn:cyan,700,775);
  const dist=Math.hypot(...p.actual[0].map((q,i)=>q-p.actual[1][i]));
  line(1315,255,live?"间距 "+(1000*dist).toFixed(1)+" mm":"间距 —",29,pale,520,213);
  line(521,311,hint,30,pale,500,985);
  if(ui.teach&&live&&ready)line(521,345,teachReadout(p,ui),23,cyan,550,985);
  else rect(514,352,1020,2,"#344c5f",1);
  const buttons=ui.desktop?[["X","切视图"],["B","复位"],["Z","左握"],["M","右握"]]:
    [["X","切视图"],["Y","选任务"],["A","标记"],["B","复位"]];
  buttons.forEach(([key,name],i)=>{
    const x=519+174*i,h=controls[i>>1];
    const pressed=ui.desktop?i>=2&&controls[i-2]?.grip>.5:i%2?h?.two:h?.one;
    rect(x,377,45,45,pressed?cyan:"#365169",23);line(x+12,400,key,27,pressed?bg:fg,700);
    line(x+54,400,name,26,fg,560);
  });
  rect(1219,371,315,66,"#562e34",16);
  line(1242,404,ui.desktop?"Esc  结束试操":"长按 B  1 秒退出",31,"#ffd8d0",690,272);
  if(ui.exit>0)rect(1230,427,290*ui.exit,7,"#ffac84",3);
  const note=live&&ready?carryStatus(p)+(ui.fine?" 微调":"")+"　模拟法向　左 "+carryForce(p,0)+"　右 "+carryForce(p,1):"反馈未知";
  line(520,452,"完整仿真 · "+note,25,pale,500,996);
  const wrist=carryWrist(live&&ready?p:null);
  if(wrist.down)rect(513,470,785,38,"#733327",8);
  line(520,489,wrist.label,28,wrist.down?warn:pale,650,765);
  line(1343,489,"往返 "+Math.round(ui.rtt||0)+" ms",24,pale,520,185);
};

// Small operators' aids in robot coordinates. The box follows MuJoCo contact state.
window.drawPilotTask = function(out,task,tri,ball){
  if(!task)return;

  function cuboid(p,d,color,rotation){
    const corners=Array.from({length:8},(_,i)=>{
      const local=d.map((len,j)=>(i&(1<<j)?.5:-.5)*len);
      const v=rotation?rotation.map(row=>row.reduce((sum,m,k)=>sum+m*local[k],0)):local;
      return p.map((x,j)=>x+v[j]);
    });
    [[0,1,3,2],[4,5,7,6],[0,1,5,4],[2,3,7,6],[0,2,6,4],[1,3,7,5]].forEach(([a,b,c,f],i)=>{
      const col=color.map(v=>v*[.45,1,.64,.76,.88,.56][i]);
      tri(out,corners[a],corners[b],corners[c],col);
      tri(out,corners[a],corners[c],corners[f],col);
    });
  }
  for(const prop of task.props||[]) cuboid(prop.center,prop.size,prop.color,prop.rotation);
};
