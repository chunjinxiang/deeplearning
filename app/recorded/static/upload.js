/* Durable upload jobs. Canvas coordinates always refer to the original frame. */
(function() {
  const el=id=>document.getElementById(id), state={upload:null,frame:null,image:null,marks:{corners:[]},job:null,busy:false,profiles:[]};
  const canvas=el('upload-canvas'), ctx=canvas.getContext('2d');
  const status=message=>{el('upload-status').textContent=message;};
  async function api(url, options={}) {
    const response=await fetch(url,options), value=await response.json();
    if(!response.ok)throw Error(value.detail || value.error || 'Request failed. Check the server terminal.');
    return value;
  }
  const post=(url,value)=>api(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(value)});
  function guard(action){return async()=>{try{await action();}catch(error){status(error.message);}};}
  function busy(on){state.busy=on;el('upload-send').disabled=on;el('upload-analyse').disabled=on;el('upload-cancel').disabled=!on;}
  function draw() {
    if(!state.image)return;
    ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(state.image,0,0,canvas.width,canvas.height);
    ctx.lineWidth=Math.max(2,canvas.width/500);ctx.font=`${Math.max(16,canvas.width/65)}px sans-serif`;
    for(const [key,color] of [['basket','#ff963f'],['shooting','#74e7dc'],['shooter_box','#f4e563']]){
      const box=state.marks[key];if(!box)continue;
      ctx.strokeStyle=color;ctx.fillStyle=color;ctx.strokeRect(box[0],box[1],box[2]-box[0],box[3]-box[1]);ctx.fillText(key,box[0],Math.max(20,box[1]-5));
    }
    const corners=state.marks.corners;ctx.strokeStyle='#9af77e';ctx.fillStyle='#9af77e';ctx.beginPath();
    corners.forEach(([x,y],i)=>{if(i)ctx.lineTo(x,y);else ctx.moveTo(x,y);ctx.fillText('ABCD'[i],x+5,y-5);});
    if(corners.length===4)ctx.closePath();ctx.stroke();
    if(state.outline){  // preview: the calibrated paint projected back onto the frame
      ctx.save();ctx.setLineDash([10,7]);ctx.strokeStyle='#ffffff';ctx.shadowColor='#000';ctx.shadowBlur=3;
      for(const line of state.outline){ctx.beginPath();line.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.stroke();}
      ctx.restore();
    }
  }
  function invalidate(){state.outline=null;el('upload-calibration-confirm').checked=false;el('upload-calibration-confirm').disabled=true;}
  let anchor=null;
  function point(event){const b=canvas.getBoundingClientRect();return [Math.min(canvas.width-1,Math.max(0,(event.clientX-b.left)*canvas.width/b.width)),Math.min(canvas.height-1,Math.max(0,(event.clientY-b.top)*canvas.height/b.height))];}
  canvas.onpointerdown=event=>{
    if(!state.frame)return;
    const mark=el('upload-mark').value, p=point(event);
    if(mark==='corners'){if(state.marks.corners.length===4)state.marks.corners=[];state.marks.corners.push(p);invalidate();draw();return;}
    anchor=p;canvas.setPointerCapture(event.pointerId);
  };
  canvas.onpointerup=event=>{
    if(!anchor)return;
    const p=point(event);state.marks[el('upload-mark').value]=[Math.min(anchor[0],p[0]),Math.min(anchor[1],p[1]),Math.max(anchor[0],p[0]),Math.max(anchor[1],p[1])];anchor=null;invalidate();draw();
  };
  el('upload-clear').onclick=()=>{const key=el('upload-mark').value;if(key==='corners')state.marks.corners=[];else delete state.marks[key];invalidate();draw();};
  el('upload-apply-coordinates').onclick=guard(async()=>{
    const key=el('upload-mark').value, input=el('upload-coordinates').value;
    const value=key==='corners'?input.split(';').map(p=>p.split(',').map(Number)):input.split(',').map(Number);
    if((key==='corners'?(value.length!==4 || value.some(p=>p.length!==2)):value.length!==4) || value.flat().some(x=>!Number.isFinite(x)))throw Error('Enter four rectangle coordinates or four x,y corner pairs.');
    state.marks[key]=value;invalidate();draw();
  });
  async function frame() {
    const uploadId=state.upload.id, sequence=(state.frameSequence || 0)+1;state.frameSequence=sequence;
    el('upload-preview').pause();
    const row=await api(`/api/uploads/${state.upload.id}/frame?seconds=${el('upload-preview').currentTime}`);
    if(state.upload.id!==uploadId || state.frameSequence!==sequence)return;
    state.frame=row;state.marks={corners:[]};invalidate();
    const image=new Image();image.src='data:image/jpeg;base64,'+row.jpeg;await image.decode();state.image=image;
    if(state.upload.id!==uploadId || state.frameSequence!==sequence)return;
    canvas.width=state.upload.media.width;canvas.height=state.upload.media.height;draw();
    el('upload-frame-time').textContent=`Source frame ${row.index} · ${row.seconds.toFixed(3)}s. Mark the basket and shooting area; add shooter and court corners as needed. Shooter matching and court mapping start from this frame, so choose one near the start of the clip.`;
  }
  async function selectUpload(id) {
    state.upload=await api('/api/uploads/'+id);
    if(state.upload.state!=='ready')throw Error(state.upload.error || 'This upload is not ready.');
    el('upload-setup').hidden=false;el('upload-preview').src=`/api/uploads/${id}/media`;
    el('upload-preview').currentTime=0;await frame();
    status(`${state.upload.name} · ${state.upload.media.frame_count} frames · ${state.upload.media.variable_frame_rate?'variable':'constant'} frame intervals. Mark the setup frame before analysing.`);
  }
  el('upload-frame').onclick=guard(frame);
  el('upload-library').onchange=guard(async()=>{if(el('upload-library').value)await selectUpload(el('upload-library').value);});
  el('upload-runs').onchange=()=>{if(el('upload-runs').value)location.href=`/?run=${encodeURIComponent(el('upload-runs').value)}#shooting`;};
  async function refresh() {
    const [uploads,runs,profiles]=await Promise.all([api('/api/uploads'),api('/api/upload-runs'),api('/api/upload-profiles')]);
    state.profiles=profiles;
    for(const [id,rows,title,label] of [
      ['upload-library',uploads.filter(x=>x.state==='ready'),'Choose a prepared upload',x=>x.name],
      ['upload-runs',runs.filter(x=>x.state==='completed'),'Choose a completed run',x=>`${x.settings.model.toUpperCase()} · ${x.created} · ${x.id.slice(0,8)}`],
      ['upload-profile',profiles,'Enrol from this recording',x=>`${x.name} · ${x.hand} · ${x.count} references`]]){
      const select=el(id),previous=select.value;select.replaceChildren(new Option(title,''));rows.forEach(row=>select.add(new Option(label(row),row.id)));select.value=previous;
    }
    const unfinished=[...uploads.map(x=>({...x,kind:'uploads'})),...runs.map(x=>({...x,kind:'runs'}))].find(x=>['queued','preparing','running'].includes(x.state));
    if(unfinished&&!state.job){state.job=unfinished;busy(true);void poll();}
    const failures=[...uploads,...runs].filter(x=>['failed','interrupted','cancelled'].includes(x.state));
    if(failures.length&&!state.job)status(`${failures.length} stopped/failed jobs retained. Latest: ${failures.at(-1).error || failures.at(-1).state}. You can create another run from a prepared upload.`);
  }
  el('upload-refresh').onclick=guard(refresh);
  // A form scorer whose frozen fit or mapping is missing on this machine is disabled; the default keeps working.
  api('/api/live/scorers').then(data=>{const select=el('upload-scorer');if(!select)return;
    for(const s of data.scorers||[]){const option=[...(select.options||[])].find(o=>o.value===s.id);if(option){option.disabled=!s.available;option.title=s.message||'';}}
    if(select.selectedOptions?.[0]?.disabled)select.value=data.default||'v1-upper';}).catch(()=>{});
  el('upload-profile').onchange=()=>{
    const profile=state.profiles.find(x=>x.id===el('upload-profile').value);el('upload-compatible').checked=false;
    if(profile){el('upload-player').value=profile.player || profile.name;el('upload-camera').value=profile.camera_setup || '';el('upload-hand').value=profile.hand;}
  };
  function settings() {
    if(!state.frame)throw Error('Choose a prepared upload and setup frame.');
    return {...state.marks,setup_frame:state.frame.index,model:el('upload-model').value,
      pose_enabled:el('upload-pose').checked,court_enabled:el('upload-court').checked,scorer:el('upload-scorer')?.value||'v1-upper',...(el('upload-pose-only')?.checked?{pose_only_fallback:true}:{}),
      player:el('upload-player').value,camera_setup:el('upload-camera').value,hand:el('upload-hand').value,
      profile_id:el('upload-profile').value || null,confirm_compatibility:el('upload-compatible').checked,
      calibration_confirmed:el('upload-calibration-confirm').checked};
  }
  el('upload-court').onchange=()=>{el('upload-calibration').hidden=!el('upload-court').checked;invalidate();};
  el('upload-calibration-preview').onclick=guard(async()=>{
    if(!state.frame)throw Error('Choose a prepared upload and setup frame.');
    // Only the four corners are needed to preview; the rest of the setup is checked when analysis starts.
    const result=await post(`/api/uploads/${state.upload.id}/calibration`,{corners:state.marks.corners});
    state.outline=result.outline;draw();
    el('upload-calibration-confirm').disabled=false;status(result.status);
  });
  async function poll() {
    const job=state.job;if(!job)return;
    try{
      const route=job.kind==='uploads'?'uploads':'upload-runs', row=await api(`/api/${route}/${job.id}`);
      if(state.job!==job)return;
      status(`${row.stage || row.state}${row.frames?` · ${row.frames} frames processed`:''}${row.error?': '+row.error:''}`);
      if(row.fraction!=null)el('upload-progress').value=row.fraction;else el('upload-progress').removeAttribute('value');
      if(['ready','completed','failed','cancelled','interrupted'].includes(row.state)){
        state.job=null;busy(false);await refresh();
        if(row.state==='ready')await selectUpload(row.id);
        if(row.state==='completed')location.href=`/?run=${row.id}#shooting`;
        return;
      }
      setTimeout(poll,1000);
    }catch(error){status(error.message+' Refresh saved work to reconnect.');busy(false);state.job=null;}
  }
  el('upload-send').onclick=guard(async()=>{
    const file=el('upload-file').files[0];if(!file)throw Error('Choose an MP4 or MOV.');
    busy(true);status('Uploading original video…');
    const xhr=new XMLHttpRequest();state.xhr=xhr;xhr.open('POST','/api/uploads');xhr.setRequestHeader('X-Filename',encodeURIComponent(file.name));
    xhr.upload.onprogress=e=>{if(e.lengthComputable)el('upload-progress').value=e.loaded/e.total;};
    try{
      const job=await new Promise((resolve,reject)=>{xhr.onload=()=>{let row;try{row=JSON.parse(xhr.responseText);}catch{reject(Error('Server did not return an upload result.'));return;}xhr.status<300?resolve(row):reject(Error(row.detail || 'Upload failed.'));};xhr.onerror=()=>reject(Error('Upload connection lost. Try again.'));xhr.onabort=()=>reject(Error('Upload cancelled.'));xhr.send(file);});
      state.job={...job,kind:'uploads'};void poll();
    }catch(error){busy(false);throw error;}finally{state.xhr=null;}
  });
  el('upload-analyse').onclick=guard(async()=>{
    const job=await post('/api/upload-runs',{upload_id:state.upload.id,settings:settings()});
    state.job={...job,kind:'runs'};busy(true);void poll();
  });
  el('upload-cancel').onclick=guard(async()=>{
    if(state.xhr){state.xhr.abort();return;}
    if(state.job){const j=state.job;await post(`/api/${j.kind==='uploads'?'uploads':'upload-runs'}/${j.id}/cancel`,{});}
  });
  function enrolment() {
    const review=window.CourtVisionReview;if(!review?.data.run_id || review.data.practice_url){el('upload-enrolment').hidden=true;return;}
    const parent=el('upload-candidates');parent.replaceChildren();
    const rows=review.data.records.filter(x=>x.pose.eligible_reference);
    el('upload-enrolment').hidden=document.body.dataset.page!=='pose' || !rows.length;
    for(const row of rows){
      const label=document.createElement('label'),box=document.createElement('input');box.type='checkbox';box.value=row.shot_id;box.name='reference-shot';
      const index=review.data.records.indexOf(row), play=document.createElement('button');play.textContent=`Review shot ${index+1}`;play.onclick=()=>review.choose(index);
      label.append(box,document.createTextNode(` Shot ${index+1} `),play);parent.append(label);
    }
  }
  el('upload-save-profile').onclick=guard(async()=>{
    const ids=[...document.querySelectorAll('[name="reference-shot"]:checked')].map(x=>x.value);
    try{
      el('upload-save-profile').disabled=true;
      const result=await post(`/api/upload-runs/${window.CourtVisionReview.data.run_id}/profile`,{shot_ids:ids,reviewed:el('upload-reviewed').checked});
      el('upload-profile-status').textContent=`Saved ${result.name} with ${result.count} references. Select it when analysing later actions from this camera setup.`;await refresh();
    }catch(error){el('upload-profile-status').textContent=error.message;}finally{el('upload-save-profile').disabled=false;}
  });
  window.addEventListener('courtvision-review-ready',enrolment);
  window.addEventListener('hashchange',()=>{el('upload-enrolment').hidden=document.body.dataset.page!=='pose' || !window.CourtVisionReview?.data.run_id || !el('upload-candidates').children.length;});
  enrolment();void refresh().catch(error=>status(error.message));
})();
