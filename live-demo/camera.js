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
function nextCameraTime() {
  if (!video.requestVideoFrameCallback) {
    return new Promise(resolve=>setTimeout(()=>resolve(video.currentTime),32));
  }
  return new Promise(resolve=>{
    const timer=setTimeout(()=>{video.cancelVideoFrameCallback(handle);resolve(null);},500);
    const handle=video.requestVideoFrameCallback((now, frame)=>{
      clearTimeout(timer);resolve(frame.mediaTime);
    });
  });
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
    if(sample) video.src="/sample.mp4";
    else {
      if(!el("camera").value) throw Error("Choose Find cameras, then select the iPhone.");
      const acquired = await navigator.mediaDevices.getUserMedia({audio:false,video:{
        deviceId:{exact:el("camera").value},width:{ideal:1280},height:{ideal:720},frameRate:{ideal:30}}});
      if(id!==run){acquired.getTracks().forEach(t=>t.stop());return;}
      stream=acquired;video.srcObject=stream;
    }
    await video.play();
    if(id!==run)return;
    const {token,device}=await post("/start");
    if(id!==run)return;
    el("result").textContent="Waiting for first attempt";
    el("counts").textContent="Made 0 · Missed 0 · Insufficient 0";
    const sourceWidth=video.videoWidth, sourceHeight=video.videoHeight;
    const scale=Math.min(1,1280/Math.max(video.videoWidth,video.videoHeight));
    screen.width=snapshot.width=Math.round(video.videoWidth*scale);
    screen.height=snapshot.height=Math.round(video.videoHeight*scale);
    let last=-1, startTime=performance.now(), processed=0, lastNew=startTime;
    while(id===run && !video.ended) {
      const time=await nextCameraTime();
      if(id!==run)return;
      if(video.videoWidth!==sourceWidth || video.videoHeight!==sourceHeight)throw Error("Camera format changed. Restart the feed.");
      if(video.readyState<2 || time===null || Math.round(time*30)===last){
        if(performance.now()-lastNew>7000)throw Error("Camera feed stalled. Check the iPhone connection and restart.");
        await new Promise(resolve=>setTimeout(resolve,8));continue;
      }
      last=Math.round(time*30);lastNew=performance.now();
      snap.drawImage(video,0,0,snapshot.width,snapshot.height);
      const blob=await new Promise(resolve=>snapshot.toBlob(resolve,"image/jpeg",.90));
      if(id!==run)return;
      const data=await post("/frame",{headers:{"X-Session":token,"X-Time":String(time)},body:blob});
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
