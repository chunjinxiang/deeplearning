(function() {
const settings = window.CourtVisionLiveConfig || {};
const el = id => document.getElementById((settings.idPrefix || "") + id);
const video = el("feed"), screen = el("screen"), ctx = screen.getContext("2d");
const snapshot = document.createElement("canvas");
let frameSource = null;
let lastFrameTime = null; // stream time of the frame behind the latest result; display-only (latency panel)
let run = 0, stream = null, transport = null, stopping = null, active = false, selectionPaused = false, sampleSource = false, pausedMs = 0, pauseStarted = null;
const colors = {ball:"#ffbf47",hoop:"#99f77a",player:"#7dd1ff"};
function busy(value) {
  active = value;
  for (const id of ["connect","camera","model","start","sample"]) el(id).disabled = active;
  el("stop").disabled = !active;
  settings.onBusy?.(active);
}
async function stop(message) {
  if (stopping) return stopping;
  run++;
  frameSource?.close();frameSource=null;
  selectionPaused=false;
  if (stream) stream.getTracks().forEach(track=>track.stop());
  stream = null;
  video.pause(); video.srcObject = null; video.removeAttribute("src"); video.load();
  el("source").hidden = true;
  busy(true); el("stop").disabled = true;
  el("status").textContent = "Finishing pending attempts…";
  const current = transport;
  stopping = (async () => {
    try {
      const data = current ? await current.finish() : null;
      if (data) showResults(data);
      transport = null;
      busy(false);
      el("stop").textContent = "Stop";
      el("status").textContent = message + (data ? " Pending attempts closed; final totals shown." : "");
    } catch (err) {
      // Do not claim final totals or allow a new session until this is acknowledged.
      busy(true); el("stop").disabled = false;
      el("stop").textContent = "Retry finalising";
      el("status").textContent = "Could not finalise results. Keep the server running and retry. " + err.message;
      settings.onError?.(el("status").textContent);
    }
  })().finally(() => { stopping = null; });
  return stopping;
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
  const response = await fetch((settings.apiPrefix || "") + path,{method:"POST",...options});
  const data=await response.json();
  if(!response.ok) throw Error(data.error || response.statusText);
  return data;
}
function draw(data) {
  ctx.drawImage(snapshot,0,0);
  ctx.font="bold 16px system-ui"; ctx.lineWidth=2;
  for(const [label,x,y,r,b] of data.boxes) {
    ctx.strokeStyle=ctx.fillStyle=colors[label] || "white"; ctx.strokeRect(x,y,r-x,b-y);
    ctx.fillText(label,x,Math.max(16,y-4));
  }
  ctx.fillStyle="#62d5e8";
  for(const [,x,y] of data.recovery_trail || []){ctx.beginPath();ctx.arc(x,y,3,0,Math.PI*2);ctx.fill();}
  ctx.fillStyle="#ffb449";
  for(const [,x,y] of data.trail){ctx.beginPath();ctx.arc(x,y,3,0,Math.PI*2);ctx.fill();}
  if(data.hoop){const [x,y,r,b]=data.hoop;ctx.strokeStyle="#fff";ctx.setLineDash([6,4]);ctx.strokeRect(x,y,r-x,b-y);ctx.setLineDash([]);}
  settings.drawOverlay?.(ctx,data);
  showResults(data);
}
function showResults(data) {
  el("active-model").textContent = "Results model: " + data.model_label;
  el("status").textContent=data.status;
  el("result").textContent=data.result;
  el("counts").textContent=`Made ${data.counts.made} · Missed ${data.counts.missed} · Unknown ${data.counts.unknown}`;
  el("pending").textContent = `${data.pending} pending proposals${data.room_recovery ? ` · Room recovery: ${data.rejected_proposals} unsupported proposals rejected` : ""} · ${data.closed ? 'Final results' : 'Live results; duplicate entries may be reconciled'}`;
  CourtVisionSession.renderShotList(el("shots"), data, document);
  settings.onResults?.(data, {frameTime: lastFrameTime});
}
async function start(sample) {
  if (active || stopping || transport) return;
  const id=++run; selectionPaused=false;sampleSource=sample;pausedMs=0;pauseStarted=null;lastFrameTime=null;
  try {
    // Read intent at the click, before busy callbacks or async camera opening.
    // Checking only a field assembled by an older page cannot detect its omission.
    const roomControl=settings.idPrefix==='live-'?el('room-recovery'):null;
    if(settings.idPrefix==='live-' && (!roomControl || !el('room-mode')))
      throw Error('The room-mode controls are missing. Reload the updated dashboard before starting.');
    const selectedModel=el('model').value;
    const selectedOptions=JSON.parse(JSON.stringify(settings.startOptions?.(sample) || {}));
    if(roomControl && selectedOptions.form?.room_recovery!==roomControl.checked)
      throw Error('The checked room setting was not included correctly. Reload the updated dashboard; no session was started.');
    busy(true);
    el("status").textContent="Opening feed…";
    el("source").hidden=false;
    el("source-label").textContent=sample ? "Source preview · practice sample" : "Source preview · opening camera";
    if(sample){video.playbackRate=settings.sampleRate?.() || 1;video.src=settings.sampleUrl || "/sample.mp4";}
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
    if(sample){video.pause();video.currentTime=0;}
    el("status").textContent="Loading the selected model…";
    transport = CourtVisionSession.createSessionTransport(post);
    const current = transport;
    const startData=await current.begin(selectedModel,selectedOptions);
    const {device,model_label}=startData;
    if(id!==run)return;
    settings.onReset?.(model_label, sample, startData);
    if(sample){video.playbackRate=settings.sampleRate?.() || 1;await video.play();}
    if(id!==run)return;
    el("active-model").textContent="Results model: " + model_label;
    el("result").textContent="Waiting for first attempt";
    el("counts").textContent="Made 0 · Missed 0 · Unknown 0";
    el("shots").replaceChildren();
    el("pending").textContent="0 pending proposals";
    const sourceWidth=video.videoWidth, sourceHeight=video.videoHeight;
    const scale=Math.min(1,1280/Math.max(video.videoWidth,video.videoHeight));
    screen.width=snapshot.width=Math.round(video.videoWidth*scale);
    screen.height=snapshot.height=Math.round(video.videoHeight*scale);
    let last=-1, startTime=performance.now(), processed=0, waitingSince=null;
    const nextTime=frameSource=CourtVisionFrameBuffer.createFrameReader(video,snapshot,{isSample:sample});
    while(id===run && !video.ended) {
      if(selectionPaused){await new Promise(resolve=>setTimeout(resolve,30));continue;}
      const time=await nextTime();
      if(id!==run)return;
      if(selectionPaused)continue;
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
      const blob=await new Promise(resolve=>snapshot.toBlob(resolve,"image/jpeg",.90));
      if(id!==run)return;
      const slow=setTimeout(()=>{if(id===run)el("status").textContent="Camera frame received. Waiting for model inference on the laptop…";},1800);
      let data;
      try {
        data=await current.frame(time, blob);
      } catch(err) {
        if(err.name==="TimeoutError")throw Error("Camera frame received, but the model timed out. Check Terminal, or relaunch with --device cpu.");
        throw err;
      } finally {clearTimeout(slow);}
      if(id!==run)return;
      lastFrameTime=time;draw(data);processed++;
      el("speed").textContent=`${device.toUpperCase()} · ${(processed*1000/(Math.max(1,performance.now()-startTime-pausedMs))).toFixed(1)} processed fps · Orange: original track · Cyan: recovery track`;
    }
    if(id===run) await stop("Sample finished.");
  } catch(err) {
    if(id===run){
      // An incompatible page can fail before any camera/session opens. Do not
      // call its busy/reset hooks again while trying to report that failure.
      if(!active&&!transport){el('status').textContent=err.message;settings.onError?.(err.message);}
      else await stop(err.message);
    }
  }
}
el("start").onclick=()=>start(false);
el("sample").onclick=()=>start(true);
// Best effort on tab close; use Stop and wait for final totals before closing the page.
window.addEventListener("pagehide",()=>{ void stop("Stopped."); });

function describeModel() {
  el("model-info").textContent = el("model").value === "cnn"
    ? "Next session: 1D CNN learns local patterns in the ball trajectory. Frozen 3-seed ensemble, 3,366 parameters."
    : "Next session: GRU carries information along the ball trajectory. Frozen 3-seed ensemble, 3,558 parameters; default choice.";
}
el("model").onchange=describeModel;
describeModel();

window.CourtVisionLive = {
  stop, isActive: () => active,
  async pauseSelection(value) {
    if(!transport || stopping)return;
    if(value && !selectionPaused)pauseStarted=performance.now();
    if(!value && pauseStarted!==null){pausedMs+=performance.now()-pauseStarted;pauseStarted=null;}
    selectionPaused=value;
    if(sampleSource){if(value)video.pause();else await video.play();}
    if(value)await transport.waitForFrame();
  },
  async selectRegions(body){
    if(!transport || stopping)throw Error('Start the feed first.');
    return transport.selectRegions(body);
  },
  async calibrateCourt(body){
    if(!transport || stopping)throw Error('Start the feed first.');
    return transport.calibrateCourt(body);
  },
  async selectShooter(frame,person){
    if(!transport || stopping)throw Error('Start the feed first.');
    return transport.selectShooter(frame,person);
  }
};
})();
