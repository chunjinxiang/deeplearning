/* Saved-pose display only. No inference, interpolation, tracking or score changes. */
function poseFrameAt(payload, seconds) {
  if(!payload || payload.status!=='available' || !payload.frames.length) return null;
  const frames=payload.frames;let lo=0,hi=frames.length;
  if(payload.timestamp_basis==='source_pts') {
    // VFR frames are displayed until the next PTS, never by average FPS.
    // Browsers round mediaTime to microseconds; only snap boundary equality.
    while(lo<hi){const mid=(lo+hi)>>1;if(frames[mid].time<=seconds+1e-6)lo=mid+1;else hi=mid;}
    const frame=frames[lo-1];
    return frame && seconds<frame.end_time-1e-6 ? frame:null;
  }
  while(lo<hi){const mid=(lo+hi)>>1;if(frames[mid].time<seconds)lo=mid+1;else hi=mid;}
  const options=[frames[lo-1],frames[lo]].filter(Boolean);
  const nearest=options.reduce((a,b)=>Math.abs(a.time-seconds)<=Math.abs(b.time-seconds)?a:b);
  return Math.abs(nearest.time-seconds)<=.51/payload.fps ? nearest:null;
}
function containedVideoRect(width,height,videoWidth,videoHeight) {
  if(!width || !height || !videoWidth || !videoHeight)return null;
  const scale=Math.min(width/videoWidth,height/videoHeight);
  return {x:(width-videoWidth*scale)/2,y:(height-videoHeight*scale)/2,
          width:videoWidth*scale,height:videoHeight*scale};
}

class PoseOverlay {
  constructor(video,canvas,status,frameLabel,toggle,rate) {
    Object.assign(this,{video,canvas,status,frameLabel,toggle,rate});
    this.active=false;this.payload=null;this.shot=null;this.sequence=0;this.cache=new Map();
    this.message='Select a shot to review its saved pose.';
    toggle.addEventListener('change',()=>this.draw());
    rate.addEventListener('change',()=>{if(this.active)video.playbackRate=Number(rate.value);});
    for(const event of ['seeked','loadedmetadata','pause','emptied'])video.addEventListener(event,()=>this.draw());
    video.addEventListener('seeking',()=>{this.presentedTime=null;this.clear('Seeking to the selected frame…');});
    video.addEventListener('timeupdate',()=>{
      if(!video.requestVideoFrameCallback || video.paused)this.draw();
    });
    new ResizeObserver(()=>this.draw()).observe(video);
  }
  setPage(active) {
    this.active=active;this.presentedTime=null;
    this.video.playbackRate=active?Number(this.rate.value):1;
    // Native video fullscreen/PiP excludes sibling canvas. Use the pose-view
    // expanded-view button instead, which contains both pixels and skeleton.
    if(active){this.video.setAttribute('controlsList','nofullscreen');this.video.disablePictureInPicture=true;}
    else{this.video.removeAttribute('controlsList');this.video.disablePictureInPicture=false;}
    if(active){this.load();this.schedule();}else{
      if(this.callback!=null)this.video.cancelVideoFrameCallback?.(this.callback);
      this.callback=null;this.clear();
    }
    this.draw();
  }
  setShot(shot) {
    this.shot=shot;this.sequence++;this.request?.abort();this.payload=null;
    this.message='Loading saved shooter keypoints…';this.clear();
    if(this.active)this.load();
  }
  async load() {
    if(!this.shot || !this.active)return;
    const id=this.shot.shot_id,sequence=++this.sequence;
    this.request?.abort();this.request=new AbortController();
    this.payload=null;this.message='Loading saved shooter keypoints…';this.draw();
    try{
      let payload=this.cache.get(id);
      if(!payload){
        const response=await fetch(this.shot.pose_url || `/api/shots/${encodeURIComponent(id)}/pose`,{signal:this.request.signal});
        if(!response.ok)throw Error('Pose overlay unavailable: saved evidence could not be verified.');
        payload=await response.json();
        if(payload.shot_id!==id)throw Error('Pose overlay withheld: shot identity mismatch.');
        this.cache.set(id,payload);
      }
      if(sequence!==this.sequence)return;
      this.payload=payload;
      this.message=payload.status==='available'?'Saved shooter skeleton ready.':`Overlay unavailable: ${payload.reason}`;
      this.draw();
    }catch(error){
      if(error.name==='AbortError' || sequence!==this.sequence)return;
      this.payload=null;this.message=error.message;this.draw();
    }
  }
  schedule() {
    if(!this.active || !this.video.requestVideoFrameCallback || this.callback!=null)return;
    this.callback=this.video.requestVideoFrameCallback((_,metadata)=>{
      this.callback=null;this.presentedTime=metadata.mediaTime;this.draw(metadata.mediaTime);this.schedule();
    });
  }
  clear(message='') {
    this.canvas.getContext('2d').clearRect(0,0,this.canvas.width,this.canvas.height);
    this.canvas.hidden=true;this.frameLabel.textContent='';
    if(message && this.active)this.status.textContent=message;
  }
  draw(seconds=this.presentedTime ?? this.video.currentTime) {
    if(!this.active){this.clear();return;}
    if(!this.toggle.checked){this.clear('Skeleton hidden. Saved feedback is unchanged.');return;}
    if(this.video.seeking){this.clear('Seeking to the selected frame…');return;}
    if(!this.payload || this.payload.status!=='available'){this.clear(this.message);return;}
    const frame=poseFrameAt(this.payload,seconds);
    if(!frame){this.clear('No saved skeleton at this time for the selected shot.');return;}
    const [sourceW,sourceH]=this.payload.source_size;
    if(this.video.videoHeight && Math.abs(sourceW/sourceH-this.video.videoWidth/this.video.videoHeight)>.01){
      this.clear('Overlay unavailable: video dimensions do not match the pose source.');return;
    }
    const width=this.video.clientWidth,height=this.video.clientHeight;
    const rect=containedVideoRect(width,height,this.video.videoWidth,this.video.videoHeight);
    if(!rect){this.clear('Waiting for the video frame…');return;}
    const ratio=window.devicePixelRatio||1;
    this.canvas.width=Math.round(width*ratio);this.canvas.height=Math.round(height*ratio);
    this.canvas.style.width=`${width}px`;this.canvas.style.height=`${height}px`;
    this.canvas.style.left=`${this.video.offsetLeft+this.video.clientLeft}px`;
    this.canvas.style.top=`${this.video.offsetTop+this.video.clientTop}px`;
    const ctx=this.canvas.getContext('2d');ctx.scale(ratio,ratio);
    const point=j=>j?[rect.x+j[0]*rect.width,rect.y+j[1]*rect.height]:null;
    const joints=frame.joints.map(point);let edges=0;
    ctx.lineCap='round';ctx.lineJoin='round';
    for(const [a,b] of this.payload.edges){
      if(!joints[a] || !joints[b])continue;
      const line=()=>{ctx.beginPath();ctx.moveTo(...joints[a]);ctx.lineTo(...joints[b]);ctx.stroke();};
      ctx.lineWidth=5;ctx.strokeStyle='#101113';line();
      ctx.lineWidth=2.5;ctx.strokeStyle='#ff963f';line();edges++;
    }
    const visible=joints.filter(Boolean);
    for(const [x,y] of visible){ctx.beginPath();ctx.arc(x,y,3.4,0,Math.PI*2);ctx.fillStyle='#74e7dc';ctx.fill();ctx.lineWidth=1.3;ctx.strokeStyle='#111820';ctx.stroke();}
    this.canvas.hidden=!visible.length;
    const label=this.payload.provenance==='regenerated'?'Re-extracted shooter skeleton':'Saved shooter skeleton';
    this.status.textContent=visible.length?`${label} · ${visible.length}/17 visible joints${edges?'':' · connections unavailable'}`:'Shooter joints unavailable in this frame.';
    this.frameLabel.textContent=`Source frame ${frame.frame} · ${(seconds-frame.time).toFixed(3)}s alignment offset`;
  }
}
if(typeof module!=='undefined')module.exports={poseFrameAt,containedVideoRect};
