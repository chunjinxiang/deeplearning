// One latest image, no request queue. Timestamp and pixels are captured together.
(function(root) {
function createFrameReader(video, target, {isSample=false, makeCanvas=()=>document.createElement("canvas"), now=()=>performance.now()}={}) {
  const latest=makeCanvas(), latestContext=latest.getContext("2d"), output=target.getContext("2d");
  latest.width=target.width; latest.height=target.height;
  const started=now();
  let closed=false, handle=null, revision=0, consumed=0, time=null, wake=null;
  let lastCount=0, lastPresented=-1, lastMediaTime=-1, lastPlayTime=-1;
  function count() {
    const quality=video.getVideoPlaybackQuality?.();
    return Math.max(video.webkitDecodedFrameCount || 0, quality ? (quality.totalVideoFrames || 0)-(quality.droppedVideoFrames || 0) : 0);
  }
  function capture(metadata=null) {
    if(closed || video.readyState<2 || video.paused || video.ended)return;
    const currentCount=count();
    const fresh=currentCount>lastCount || (metadata && (metadata.presentedFrames>lastPresented || metadata.mediaTime>lastMediaTime)) || (isSample && video.currentTime>lastPlayTime);
    if(!fresh)return;
    latestContext.drawImage(video,0,0,latest.width,latest.height);
    time=isSample ? (metadata?.mediaTime ?? video.currentTime) : (now()-started)/1000;
    revision++;lastCount=currentCount;lastPlayTime=video.currentTime;
    if(metadata){lastPresented=metadata.presentedFrames;lastMediaTime=metadata.mediaTime;}
    if(wake)wake();
  }
  function callback(_now,metadata) {
    if(closed)return;
    capture(metadata);
    handle=video.requestVideoFrameCallback(callback);
  }
  if(video.requestVideoFrameCallback)handle=video.requestVideoFrameCallback(callback);
  async function read() {
    if(closed)return null;
    if(revision===consumed) {
      await new Promise(resolve=>{
        const timer=setTimeout(()=>{wake=null;resolve();},video.requestVideoFrameCallback ? 65 : 32);
        wake=()=>{clearTimeout(timer);wake=null;resolve();};
      });
      // Continuity Camera can deliver decoded frames without compositor callbacks.
      if(revision===consumed)capture();
    }
    if(closed || revision===consumed)return null;
    output.drawImage(latest,0,0);consumed=revision;
    return time;
  }
  read.close=()=>{closed=true;if(handle!==null)video.cancelVideoFrameCallback?.(handle);if(wake)wake();};
  return read;
}
root.CourtVisionFrameBuffer={createFrameReader};
if(typeof module!=="undefined")module.exports={createFrameReader};
})(typeof window!=="undefined" ? window : globalThis);
