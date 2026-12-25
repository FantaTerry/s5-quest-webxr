// One silent clip of the virtual left eye. Draw to a private framebuffer.
// No passthrough, display capture, headset pose, audio or camera permissions.
window.startPilotClip=function(uid,ui){
  const side=832,duration=20000,headers={"X-Session":String(uid)};
  const pixels=new Uint8Array(side*side*4);
  let gl,fb,col,depth,pbo,fence,worker,encoding,upload,closing;
  let first=null,offset=0,next=0,waiting=0,sent=0,period=1000/12;
  const stats={gpu_fallback:0,jpeg_fallback:0,retries:0,failed:0,http_status:0,
               max_gpu_ms:0,max_jpeg_ms:0,max_send_ms:0};
  ui.video="跟随后录像";
  function measure(key,start){
    stats[key]=Math.max(stats[key],Math.round(performance.now()-start));
  }
  function allocate(g){
    gl=g;fb=g.createFramebuffer();g.bindFramebuffer(g.FRAMEBUFFER,fb);
    const attach=(format,point)=>{
      const rb=g.createRenderbuffer();g.bindRenderbuffer(g.RENDERBUFFER,rb);
      g.renderbufferStorage(g.RENDERBUFFER,format,side,side);
      g.framebufferRenderbuffer(g.FRAMEBUFFER,point,g.RENDERBUFFER,rb);
      return rb;
    };
    // Renderbuffers leave texture units 0 (HUD) and 1 (simulation feeds) alone.
    col=attach(g.RGBA8,g.COLOR_ATTACHMENT0);
    depth=attach(g.DEPTH_COMPONENT16,g.DEPTH_ATTACHMENT);
    g.bindRenderbuffer(g.RENDERBUFFER,null);
    if(g.checkFramebufferStatus(g.FRAMEBUFFER)!==g.FRAMEBUFFER_COMPLETE)throw Error("fbo");
    pbo=g.createBuffer();g.bindBuffer(g.PIXEL_PACK_BUFFER,pbo);
    g.bufferData(g.PIXEL_PACK_BUFFER,pixels.byteLength,g.STREAM_READ);
    g.bindBuffer(g.PIXEL_PACK_BUFFER,null);
  }
  function syncReadback(){
    stats.gpu_fallback=1;period=1000/6;
    if(fence)gl.deleteSync(fence);
    if(pbo)gl.deleteBuffer(pbo);
    pbo=fence=null;
  }

  // In an immersive session the page's idle tasks (including canvas.toBlob)
  // may be delayed. Prefer a worker, with a bounded synchronous fallback.
  function encoder(){
    let ctx,image;
    self.onmessage=async({data:{bytes,n}})=>{
      try{
        if(!ctx){
          ctx=new OffscreenCanvas(n,n).getContext("2d",{alpha:false});
          image=ctx.createImageData(n,n);
        }
        for(let y=0;y<n;y++){
          const i=(n-y-1)*n*4;
          image.data.set(bytes.subarray(i,i+n*4),y*n*4);
        }
        ctx.putImageData(image,0,0);
        const jpeg=quality=>ctx.canvas.convertToBlob({type:"image/jpeg",quality});
        let blob=await jpeg(.76);
        if(blob.size>85000)blob=await jpeg(.50);
        self.postMessage(blob);
      }catch(_){self.postMessage(null)}
    };
  }
  let ctx,image;
  function syncJpeg(){
    if(worker)worker.terminate();
    worker=null;stats.jpeg_fallback=1;period=1000/6;
    if(!encoding)return;
    try{
      if(!ctx){
        const canvas=document.createElement("canvas");
        canvas.width=canvas.height=side;
        ctx=canvas.getContext("2d",{alpha:false});
        image=ctx.createImageData(side,side);
      }
      for(let y=0;y<side;y++){
        const i=(side-y-1)*side*4;
        image.data.set(pixels.subarray(i,i+side*4),y*side*4);
      }
      ctx.putImageData(image,0,0);
      const url=ctx.canvas.toDataURL("image/jpeg",.65);
      const raw=atob(url.split(",")[1]),bytes=new Uint8Array(raw.length);
      for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);
      enqueue(bytes);
    }catch(_){stats.failed++;encoding=null}
  }
  function initEncoder(){
    try{
      const url=URL.createObjectURL(new Blob(["("+encoder.toString()+")()"],{type:"text/javascript"}));
      try{worker=new Worker(url)}finally{URL.revokeObjectURL(url)}
      worker.onmessage=e=>{
        if(!worker||closing||!encoding)return;
        if(e.data?.type==="image/jpeg")enqueue(e.data);
        else syncJpeg();
      };
      worker.onerror=e=>{e.preventDefault();if(!closing)syncJpeg()};
    }catch(_){syncJpeg()}
  }
  function encode(){
    encoding={t:offset,start:performance.now()};
    // Structured clone leaves pixels available for a watchdog retry.
    if(worker){
      try{worker.postMessage({bytes:pixels,n:side});return}catch(_){}
    }
    syncJpeg();
  }

  async function send(t,body){
    for(let attempt=0;attempt<2;attempt++){
      const started=performance.now();
      try{
        const r=await fetch("/eye",{method:"POST",body,signal:AbortSignal.timeout(sent?1800:5000),
            headers:{...headers,"X-Millis":String(t),"Content-Type":"image/jpeg"}});
        stats.http_status=r.status;
        if(!r.ok&&r.status<500)break;
        if(!r.ok)throw Error("write");
        const stage=await r.text();
        sent++;
        if(stage!=="recording")void close();
        return;
      }catch(_){
        if(attempt||closing||performance.now()-first>=duration)break;
        stats.retries++;
      }finally{measure("max_send_ms",started)}
    }
    stats.failed++;
  }
  function enqueue(body){
    const {t,start}=encoding;
    encoding=null;
    measure("max_jpeg_ms",start);
    // A single late upload drops that frame, never the entire recording.
    upload=send(t,body).finally(()=>{upload=null});
  }

  async function finish(){
    window.capturePilotEye=null;
    if(worker)worker.terminate();
    worker=encoding=null;
    if(gl){
      if(fence)gl.deleteSync(fence);
      if(pbo)gl.deleteBuffer(pbo);
      if(col)gl.deleteRenderbuffer(col);
      if(depth)gl.deleteRenderbuffer(depth);
      if(fb)gl.deleteFramebuffer(fb);
    }
    if(first===null){ui.video="未开始录像";return}
    ui.video="正在核验";
    try{
      if(upload)await upload;
      const r=await fetch("/eye/end",{method:"POST",signal:AbortSignal.timeout(3000),
                        headers:{...headers,"X-Eye-Stats":JSON.stringify(stats)}});
      if(!r.ok)throw Error("end");
      const result=await r.json();
      if(result.stage==="saved"&&result.received_frames>=60&&result.span_ms>=19000){
        ui.video="短片已验证";
        try{sessionStorage.setItem("s5-eye-v5","1")}catch(_){}
      }else{
        ui.video=result.received_frames?"录像不完整 · "+result.received_frames+" 帧":"录像失败";
      }
    }catch(_){ui.video="录像未核验"}
  }
  // A manual exit can overlap the automatic timer or the last upload.
  function close(){return closing||(closing=finish())}

  window.capturePilotEye=(g,layer,eye,renderEye,state)=>{
    if(closing||!eye||eye.eye==="right"||state.session!==uid)return;
    const now=performance.now();
    if(first===null){
      if(!state.gripped)return;
      first=now;initEncoder();
      const toggle=document.getElementById("video");
      if(toggle)toggle.checked=false;
    }
    const elapsed=Math.floor(now-first);
    if(elapsed>=duration){void close();return}
    ui.video="录制 "+Math.floor(elapsed/1000)+"s · "+sent+" 帧";
    if(upload)return;
    if(encoding){
      // Use XR frame time rather than relying on a background page timer.
      if(now-encoding.start>450)syncJpeg();
      return;
    }
    try{
      if(fence){
        const flag=g.clientWaitSync(fence,0,0);
        if(flag===g.TIMEOUT_EXPIRED&&now-waiting<180)return;
        measure("max_gpu_ms",waiting);
        if(flag===g.ALREADY_SIGNALED||flag===g.CONDITION_SATISFIED){
          g.deleteSync(fence);fence=null;
          g.bindBuffer(g.PIXEL_PACK_BUFFER,pbo);
          g.getBufferSubData(g.PIXEL_PACK_BUFFER,0,pixels);
          g.bindBuffer(g.PIXEL_PACK_BUFFER,null);
          encode();return;
        }
        syncReadback();
      }
      if(now<next)return;
      next=now+period;offset=elapsed;
      const vp=layer.getViewport(eye);
      const scale=side/Math.max(vp.width,vp.height);
      const width=Math.round(vp.width*scale),height=Math.round(vp.height*scale);
      if(!gl)allocate(g);
      g.bindFramebuffer(g.FRAMEBUFFER,fb);
      g.clearColor(.075,.12,.18,1);g.clear(g.COLOR_BUFFER_BIT|g.DEPTH_BUFFER_BIT);
      renderEye(eye,{x:(side-width)>>1,y:(side-height)>>1,width,height});
      if(pbo){
        g.bindBuffer(g.PIXEL_PACK_BUFFER,pbo);
        g.readPixels(0,0,side,side,g.RGBA,g.UNSIGNED_BYTE,0);
        g.bindBuffer(g.PIXEL_PACK_BUFFER,null);
        fence=g.fenceSync(g.SYNC_GPU_COMMANDS_COMPLETE,0);
        if(fence){waiting=now;g.flush();return}
        syncReadback();
      }
      g.readPixels(0,0,side,side,g.RGBA,g.UNSIGNED_BYTE,pixels);
      measure("max_gpu_ms",now);encode();
    }catch(_){
      if(pbo)syncReadback();
      else void close();
    }finally{
      g.bindBuffer(g.PIXEL_PACK_BUFFER,null);
      g.bindFramebuffer(g.FRAMEBUFFER,layer.framebuffer);
    }
  };
  return close;
};
