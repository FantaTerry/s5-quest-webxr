"use strict";
// A triptych and a local point sample are derived from the same camera frame.
// No scene graph objects from the simulator are drawn in these two views.
window.pilotScreen=function(view){
  const big=view==="cameras",H=big?1420:702, W=2048;
  const frames=big?[[544,74,960,540],[32,658,976,549],[1040,658,976,549]]:
    [[704,86,640,360],[28,86,640,360],[1380,86,640,360]];
  const pitch=big?.51:.18, width=big?2.16:1.78, d=big?1.33:1.41;
  const co=Math.cos(pitch),sn=Math.sin(pitch),vertices=[];
  function plane(kind,x,y,w,h,left,right){
    const points=[[0,0],[1,0],[1,1],[0,1]];
    for(const i of [0,1,2,0,2,3]){
      const [u,v]=points[i],a=(.5-(x+w*u)/W)*width,b=(H*.5-y-h*v)*width/W;
      vertices.push(kind,.078+d*co+b*sn,a,1.49-d*sn+b*co,
        left+(right-left)*u,v,0,1,1,1);
    }
  }
  plane(-2,0,0,W,H,0,1);
  frames.forEach(([x,y,w,h],i)=>plane(-3,x,y,w,h,(i+.001)/3,(i+.999)/3));
  return {W,H,frames,big,vertices:new Float32Array(vertices)};
};

window.pilotSensors=function(gl,ui,cloud){
  let ended=false,controller,lastFrame=null,mode=null,startSeq=-1;
  const rgb=gl.createTexture();
  gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,rgb);
  for(const p of [gl.TEXTURE_MAG_FILTER,gl.TEXTURE_MIN_FILTER])gl.texParameteri(gl.TEXTURE_2D,p,gl.LINEAR);
  for(const p of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,p,gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,1,1,0,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array([24,43,57,255]));
  gl.activeTexture(gl.TEXTURE0);
  async function poll(){
    const t=performance.now();
    let image,delay=64;
    try{
      if(ended)return;
      if(ui.view==="model"||mode!==ui.view){delay=100;return}
      controller=new AbortController();
      const timer=setTimeout(()=>controller.abort(),1100);
      let buf;
      try{
        const res=await fetch("/sensors",{cache:"no-store",signal:controller.signal});
        if(!res.ok||res.status===204){delay=90;return}
        buf=await res.arrayBuffer();
      }finally{clearTimeout(timer)}
      if(buf.byteLength<24)return;
      const header=new DataView(buf);
      const [seq,tilt,size,n,age,isCloud]=[0,4,8,12,16,20].map(k=>header.getUint32(k,true));
      if(seq<startSeq||tilt!==ui.tilt||!!isCloud!==(ui.view==="fusion")||
         size+24+n*16!==buf.byteLength||size>1500000||n>40000)return;
      image=await createImageBitmap(new Blob([new Uint8Array(buf,24,size)],{type:"image/jpeg"}));
      if(ended||seq<startSeq||mode!==ui.view||!!isCloud!==(mode==="fusion"))return;
      const at=t-age;
      if(performance.now()-at>450)return;
      gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,rgb);
      gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,image);
      gl.activeTexture(gl.TEXTURE0);
      const points=new Float32Array(n*10);
      for(let i=0;i<n;i++){
        const k=10*i,off=24+size+16*i;
        points[k]=-4;
        for(let j=0;j<3;j++){
          points[k+1+j]=header.getFloat32(off+j*4,true);
          points[k+7+j]=header.getUint8(off+12+j)/255;
        }
      }
      cloud.load(points,gl.DYNAMIC_DRAW);
      lastFrame={at,seq,count:n};
    }catch(_){delay=180}
    finally{
      image?.close();
      if(!ended)setTimeout(poll,Math.max(4,delay-(performance.now()-t)));
    }
  }
  const update=data=>{
    if(mode!==ui.view||data.minCamera>startSeq||data.session!==ui.uid||data.view!==ui.view){
      mode=ui.view;startSeq=data.minCamera||0;lastFrame=null;
    }
    const age=lastFrame?performance.now()-lastFrame.at:Infinity;
    ui.feed=Number.isFinite(age)?Math.min(59999,Math.round(age)):null;
    const fresh=ui.feed!==null&&ui.feed<450;
    ui.npoints=fresh?lastFrame.count:0;
    return fresh;
  };
  setTimeout(poll,0);
  return {update,close(){ended=true;controller?.abort();gl.deleteTexture(rgb)}};
};

window.drawCameraPanel=function(ctx,layout,p,live,ui,ok){
  const {W,H,big,frames}=layout,fg="#eef6fc",aqua="#65edd6",soft="#b4cadd",warn="#ffc078";
  const type=(x,y,s,size=32,col=fg,width=1900,bold=560)=>{
    ctx.fillStyle=col;ctx.font=bold+" "+size+"px system-ui, sans-serif";
    ctx.textAlign="left";ctx.textBaseline="middle";ctx.fillText(s,x,y,width);
  };
  const box=(x,y,w,h,c,r=16)=>{
    ctx.fillStyle=c;ctx.beginPath();ctx.roundRect(x,y,w,h,r);ctx.fill()
  };
  ctx.clearRect(0,0,W,H);
  box(0,0,W,H,"#0d1c2b",30);
  const tag=big?"三路相机":"融合";
  type(32,40,tag+"  ·  "+p.mode+"  ·  "+(p.independent?"独立侧握":"需双握"),34,aqua,490,730);
  const controls=p.control||[{},{}], press=p.modeId==="press";
  const stat=p.saveError?"记录失败":p.limited?"记录达上限":p.record?"事件记录中":p.allowed?"准备记录":"记录关闭";
  const exit=ui.exit>0, advice=shelfPrompt(p);
  let line=advice.state, detail=advice.hint;
  if(!live){line="数据中断，松开侧握";detail="检查电脑连接，恢复后双松再重握"}
  else if(exit){line="继续按住 B 返回浏览器";detail="松开 B 可取消"}
  else if(!ok){line="等待模拟相机 · 暂停跟随";detail="画面恢复后，先松开双侧握再握紧。X 可切换视图"}
  const danger=!ok||!live||exit||advice.alert;
  for(const [i,[x,y,w,h]] of frames.entries()){
    box(x-5,y-5,w+10,h+10,"#365064",7);
    ctx.clearRect(x,y,w,h);
    if(!ok){box(x,y,w,h,"#152c40",2);type(x+48,y+h/2,"等待画面",32,soft)}
    const name=["头部   "+ui.tilt+"°"+(ui.tilt===53?" 假设":""),"左腕","右腕"][i];
    box(x+12,y+12,i===0?257:137,56,"rgba(11,25,40,.93)",9);
    type(x+32,y+41,name,31,fg,224,650);
  }
  const info=ok?"仿真 "+ui.feed+" ms":"相机未就绪";
  type(540,40,info+"　"+(ok&&live?carryStatus(p)+(ui.fine?" 微调":""):""),29,ok?soft:warn,570);
  type(1130,40,stat+"  ·  受阻 "+p.blocks+"  ·  标记 "+p.marks,29,p.record?"#ffbaac":soft,550);
  type(1735,40,ui.video||"仅仿真",30,soft,280);
  if(big){
    for(let i=0;i<2;i++){
      const h=controls[i]||{},x=i?1555:48;
      const {tracked,active,text,match,alert}=pilotHandState(p,i,live,ok);
      type(x,162,(i?"右臂":"左臂")+"   /   "+text,40,!tracked||alert?warn:active?aqua:soft,430);
      type(x,260,live?Math.round(p.gaps[i])+" mm":"—",68,fg,400,680);
      for(const [j,label,val] of [[0,"侧握",h.grip],[1,"扳机",h.trigger]]){
        if(j===1&&press){
          type(x,434,"开度固定 · 扳机禁用",34,soft,414);continue;
        }
        const y=350+j*84;type(x,y,label,32,soft);
        box(x+104,y-10,310,20,"#304758",7);
        if(tracked&&val>0)box(x+104,y-10,310*val,20,j?warn:aqua,7);
      }
      type(x,554,(press?"":match)||(i?ui.desktop?"Esc 结束":"长按 B 退出":"X 切换视图"),match?32:36,match&&alert?warn:soft,440,620);
    }
  }else{
    for(let i=0;i<2;i++){
      const h=controls[i]||{},x=i?1590:32;
      const {tracked,active,text,match,alert}=pilotHandState(p,i,live,ok);
      type(x,502,(i?"右":"左")+" · "+text,32,!tracked||alert?warn:active?aqua:soft,191);
      type(x+203,502,live?(press?"固定 ":"爪距 ")+Math.round(p.gaps[i])+" mm":"爪距 —",34,fg,225);
      if(match){type(x,550,match,30,alert?warn:soft,426,650);continue}
      box(x,546,419,12,"#355169",6);
      if(tracked&&h.trigger>0)box(x,546,419*h.trigger,12,warn,6);
    }
  }
  const mid=big?1265:497;
  type(big?48:526,mid,line,big?45:42,danger?warn:aqua,big?935:1020,680);
  type(big?1030:526,big?mid:mid+50,detail,32,fg,big?980:995);
  const reference=ui.teach&&live&&ok?teachReadout(p,ui):
    "仅仿真　"+(ui.desktop?"T 键":"按左摇杆")+" 可查看固定示教点偏差 · 示教点不随工件移动";
  type(34,H-98,reference,ui.teach?33:28,ui.teach?aqua:soft,1245,560);
  const wrist=carryWrist(live&&ok?p:null);
  if(wrist.down)box(1292,H-124,730,52,"#733327",9);
  type(1305,H-98,wrist.label,32,wrist.down?warn:soft,704,665);
  const shortcuts=ui.desktop?"X  切视图     B  复位     空格  双握     Esc  结束":
    "X  切视图     Y  任务     A  标记     B  复位     长按 B 退出";
  type(34,H-36,shortcuts,29,soft,760);
  const span=live&&ok?(1000*Math.hypot(...p.actual[0].map((v,i)=>v-p.actual[1][i]))).toFixed(1):"—";
  const feedback=live&&ok?"模拟法向　左 "+carryForce(p,0)+"　右 "+carryForce(p,1):"反馈未知";
  type(844,H-36,feedback,30,soft,835);
  type(1740,H-36,press?"臂距 "+span+" mm":"往返 "+Math.round(ui.rtt||0)+" ms",29,soft,280);
  if(exit)box(22,H-11,(W-44)*ui.exit,7,warn,2);
};

// Intent is shown in the same unscaled frame as the measured wrist. A green
// suggestion is emitted only by the independent probe, never extrapolated here.
window.drawPilotGuide=function(out,p,tri,ball){
  const d=p.desired,g=p.guide;
  if(!d)return;
  const lilac=[.83,.69,1],green=[.51,1,.28];
  const dist=(a,b)=>Math.hypot(...a.map((x,j)=>x-b[j]));
  const mix=(a,b,k)=>a.map((x,j)=>x+k*(b[j]-x));
  function stroke(a,b,c,r=.0015){
    for(let k=0;k<3;k++){
      const v=(u,n)=>u.map((x,j)=>j===k?x+n*r:x);
      tri(out,v(a,1),v(a,-1),v(b,-1),c);
      tri(out,v(a,1),v(b,-1),v(b,1),c);
    }
  }
  function outline(v,R,gap,c){
    const at=(x,y,z)=>v.map((t,k)=>t+x*R[k][0]+y*R[k][1]+z*R[k][2]);
    const h=Math.max(0,gap*.0005)+.002;
    stroke(at(-h,0,-.031),at(h,0,-.031),c);
    for(const s of [-1,1]){
      stroke(at(h*s,0,-.031),at(h*s,0,.008),c);
      stroke(at(h*s,-.012,.008),at(h*s,.012,.008),c);
    }
    stroke(at(0,0,-.031),at(0,0,-.045),c);
  }
  for(let i=0;i<2;i++){
    if(p.activeHands?.[i]===false)continue;
    const a=p.actual[i],b=d.p[i],off=16*(i?31:15);
    const trace=d.r[i].reduce((sum,row,j)=>sum+row.reduce((x,y,k)=>x+y*p.bodies[off+4*k+j],0),0);
    const error=dist(a,b);
    if(error>.008 || trace<1+2*Math.cos(Math.PI/36) || Math.abs(p.gaps[i]-d.gaps[i])>6){
      outline(b,d.r[i],d.gaps[i],lilac);
      const count=Math.min(36,Math.ceil(error/.015));
      for(let j=0;j<count;j++)stroke(mix(a,b,j/count),mix(a,b,(j+.43)/count),lilac,.001);
    }
    if(!g?.mask?.[i])continue;
    const f=g.feasible[i],links=g.links[i];
    stroke(a,f,green,.002);
    ball(out,f,.004,green);
    if(g.kind==="recover"||dist(f,b)>.012){
      outline(f,g.feasibleR[i],p.gaps[i],green);
      for(let j=3;j<links.length;j++)stroke(links[j-1],links[j],green,.00085);
    }
    if(g.kind==="recover"){
      const h=mix(f,a,.45),u=f.map((x,j)=>x-a[j]);
      const k=Math.abs(u[1])>Math.abs(u[2])?2:1;
      for(const s of [-1,1])stroke(f,h.map((x,j)=>j===k?x+s*.005:x),green,.0018);
    }
  }
};
