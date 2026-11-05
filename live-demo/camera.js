const el = id => document.getElementById(id);
const video = el("feed"), screen = el("screen"), ctx = screen.getContext("2d");
const snapshot = document.createElement("canvas"), snap = snapshot.getContext("2d");
let run = 0, stream = null;
const colors = {ball:"#ffbf47",hoop:"#99f77a",player:"#7dd1ff"};
function busy(active) {
  for (const id of ["connect","camera","start","sample"]) el(id).disabled = active;
  el("stop").disabled = !active;
}
function stop(message) {
  run++;
  if (stream) stream.getTracks().forEach(track=>track.stop());
  stream = null;
  video.pause(); video.srcObject = null; video.removeAttribute("src"); video.load();
  el("source").hidden = true;
  busy(false); el("status").textContent = message;
}
el("stop").onclick = () => stop("Stopped. Start again for a new session.");
el("connect").onclick = async () => {
  let permission;
  try {
    permission = await navigator.mediaDevices.getUserMedia({video:true,audio:false});
    const cameras=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==="videoinput");
    el("camera").replaceChildren(...cameras.map((d,i)=>new Option(d.label || `Camera ${i+1}`,d.deviceId)));
    const phone = cameras.find(d=>/iphone|continuity/i.test(d.label));
    if(phone) el("camera").value=phone.deviceId;
    el("status").textContent="Select your iPhone, then start the camera.";
  } catch(err) { el("status").textContent="Camera access failed. Allow camera access in the browser and macOS settings. "+err.message; }
  finally { if(permission) permission.getTracks().forEach(t=>t.stop()); }
};
async function post(path, options={}) {
  const response = await fetch(path,{method:"POST",...options});
  const data=await response.json();
  if(!response.ok) throw Error(data.error || response.statusText);
  return data;
}
// Some camera/browser combinations deliver decoded frames without reliable compositor callbacks.
// Use monotonic frame counts as a second signal. A ticking clock alone cannot prove a new camera frame.
function frameReader(isSample) {
  const started=performance.now();
  let lastCount=0, lastPresented=-1, lastMediaTime=-1, lastPlayTime=-1;
  return async function read() {
    let frame=null;
    if(video.requestVideoFrameCallback) {
      frame=await new Promise(resolve=>{
        const timer=setTimeout(()=>{video.cancelVideoFrameCallback(handle);resolve(null);},65);
        const handle=video.requestVideoFrameCallback((now,metadata)=>{clearTimeout(timer);resolve(metadata);});
      });
    } else {
      await new Promise(resolve=>setTimeout(resolve,32));
    }
    const quality=video.getVideoPlaybackQuality?.();
    const count=Math.max(video.webkitDecodedFrameCount || 0,
      quality ? (quality.totalVideoFrames || 0)-(quality.droppedVideoFrames || 0) : 0);
    const callbackAdvanced=frame && (frame.presentedFrames>lastPresented || frame.mediaTime>lastMediaTime);
    const fresh=count>lastCount || callbackAdvanced || (isSample && video.currentTime>lastPlayTime);
    lastCount=count;
    lastPlayTime=video.currentTime;
    if(frame){lastPresented=frame.presentedFrames;lastMediaTime=frame.mediaTime;}
    if(!fresh)return null;
    return isSample ? (frame?.mediaTime ?? video.currentTime) : (performance.now()-started)/1000;
  };
}
function draw(data) {
  ctx.drawImage(snapshot,0,0);
  ctx.font="bold 16px system-ui"; ctx.lineWidth=2;
  for(const [label,x,y,r,b] of data.boxes) {
    ctx.strokeStyle=ctx.fillStyle=colors[label] || "white"; ctx.strokeRect(x,y,r-x,b-y);
    ctx.fillText(label,x,Math.max(16,y-4));
  }
  ctx.fillStyle="#ffb449";
  for(const [,x,y] of data.trail){ctx.beginPath();ctx.arc(x,y,3,0,Math.PI*2);ctx.fill();}
  if(data.hoop){const [x,y,r,b]=data.hoop;ctx.strokeStyle="#fff";ctx.setLineDash([6,4]);ctx.strokeRect(x,y,r-x,b-y);ctx.setLineDash([]);}
  el("status").textContent=data.status;
  el("result").textContent=data.result;
  el("counts").textContent=`Made ${data.counts.made} · Missed ${data.counts.missed} · Insufficient ${data.counts.unknown}`;
}
async function start(sample) {
  const id=++run; busy(true);
  try {
    el("status").textContent="Opening feed…";
    el("source").hidden=false;
    el("source-label").textContent=sample ? "Source preview · practice sample" : "Source preview · opening camera";
    if(sample) video.src="/sample.mp4";
    else {
      if(!el("camera").value) throw Error("Choose Find cameras, then select the iPhone.");
      const acquired = await navigator.mediaDevices.getUserMedia({audio:false,video:{
        deviceId:{exact:el("camera").value},width:{ideal:1280},height:{ideal:720},frameRate:{ideal:30}}});
      if(id!==run){acquired.getTracks().forEach(t=>t.stop());return;}
      stream=acquired;video.srcObject=stream;
      const track=stream.getVideoTracks()[0];
      el("source-label").textContent="Source preview · "+track.label;
      track.onended=()=>{if(id===run)stop("macOS ended the camera session. Close other camera apps and select the iPhone again.");};
    }
    await video.play();
    if(id!==run)return;
    while(!video.videoWidth || !video.videoHeight) {
      el("status").textContent="Camera opened. Waiting for its first image…";
      await new Promise(resolve=>setTimeout(resolve,100));
      if(id!==run)return;
    }
    const {token,device}=await post("/start");
    if(id!==run)return;
    el("result").textContent="Waiting for first attempt";
    el("counts").textContent="Made 0 · Missed 0 · Insufficient 0";
    const sourceWidth=video.videoWidth, sourceHeight=video.videoHeight;
    const scale=Math.min(1,1280/Math.max(video.videoWidth,video.videoHeight));
    screen.width=snapshot.width=Math.round(video.videoWidth*scale);
    screen.height=snapshot.height=Math.round(video.videoHeight*scale);
    let last=-1, startTime=performance.now(), processed=0, waitingSince=null;
    const nextTime=frameReader(sample);
    while(id===run && !video.ended) {
      const time=await nextTime();
      if(id!==run)return;
      if(video.readyState<2 || time===null || stream?.getVideoTracks()[0]?.muted || video.paused){
        waitingSince ??= performance.now();
        if(performance.now()-waitingSince>1500)el("status").textContent=
          stream?.getVideoTracks()[0]?.muted ? "macOS has paused this camera. Resume Continuity Camera on the iPhone." :
          "Waiting for new video frames. Keep this tab visible. The session will resume automatically.";
        await new Promise(resolve=>setTimeout(resolve,8));continue;
      }
      waitingSince=null;
      if(Math.round(time*30)===last)continue;
      if(!sourceWidth || !sourceHeight || video.videoWidth!==sourceWidth || video.videoHeight!==sourceHeight)throw Error("Camera format changed. Restart the feed.");
      last=Math.round(time*30);
      snap.drawImage(video,0,0,snapshot.width,snapshot.height);
      const blob=await new Promise(resolve=>snapshot.toBlob(resolve,"image/jpeg",.90));
      if(id!==run)return;
      const slow=setTimeout(()=>{if(id===run)el("status").textContent="Camera frame received. Waiting for model inference on the laptop…";},1800);
      let data;
      try {
        data=await post("/frame",{headers:{"X-Session":token,"X-Time":String(time)},body:blob,
          signal:AbortSignal.timeout(30000)});
      } catch(err) {
        if(err.name==="TimeoutError")throw Error("Camera frame received, but the model timed out. Check Terminal, or relaunch with --device cpu.");
        throw err;
      } finally {clearTimeout(slow);}
      if(id!==run)return;
      draw(data);processed++;
      el("speed").textContent=`${device.toUpperCase()} · ${(processed*1000/(performance.now()-startTime)).toFixed(1)} processed fps · Orange dots show measured ball positions`;
    }
    if(id===run) stop("Sample finished. Totals count completed attempt windows.");
  } catch(err) {if(id===run)stop(err.message);}
}
el("start").onclick=()=>start(false);
el("sample").onclick=()=>start(true);
window.addEventListener("pagehide",()=>stop("Stopped."));
