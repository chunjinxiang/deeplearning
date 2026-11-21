/* Current-frame pose preview only; no invented joints, scores or shot associations. */
(function(root){
  const edges=[[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]];
  function visible(p){return Array.isArray(p)&&p.length===3&&p.every(Number.isFinite)&&p[2]>=.5&&p[0]>0&&p[1]>0;}
  function selectionMessage(pose,required){
    if(!required||!pose?.available)return '';
    return pose.selected_box?'Pose: shooter selected':'Pose not ready: use Select shooter before shooting';
  }
  function draw(ctx,pose,selectionRequired=false){
    if(!pose?.available)return;
    ctx.save();ctx.font='bold 16px system-ui';ctx.lineWidth=2;
    for(const person of pose.people || []){
      const [x,y,r,b]=person.box;ctx.strokeStyle=ctx.fillStyle='#f8b05c';
      ctx.strokeRect(x,y,r-x,b-y);ctx.fillText('Person '+person.id,x,Math.max(18,y-18));
    }
    if(pose.selected_box){const [x,y,r,b]=pose.selected_box;
      ctx.strokeStyle=ctx.fillStyle='#8ff5cb';ctx.lineWidth=3;ctx.strokeRect(x,y,r-x,b-y);
      ctx.fillText('SELECTED',x,Math.min(ctx.canvas.height-8,b+18));}
    const points=pose.keypoints || [];ctx.strokeStyle=ctx.fillStyle='#8ff5cb';ctx.lineWidth=3;
    for(const [a,b] of edges)if(visible(points[a])&&visible(points[b])){
      ctx.beginPath();ctx.moveTo(points[a][0],points[a][1]);ctx.lineTo(points[b][0],points[b][1]);ctx.stroke();}
    for(const p of points)if(visible(p)){ctx.beginPath();ctx.arc(p[0],p[1],4,0,Math.PI*2);ctx.fill();}
    const message=selectionMessage(pose,selectionRequired);
    if(message){
      ctx.font='bold 18px system-ui';
      ctx.fillStyle='rgba(20,20,20,0.9)';ctx.fillRect(8,8,Math.min(ctx.canvas.width-16,ctx.measureText(message).width+24),36);
      ctx.fillStyle=pose.selected_box?'#8ff5cb':'#ffb05c';ctx.fillText(message,20,32);
    }
    ctx.restore();
  }
  if(typeof module!=='undefined'&&module.exports)module.exports={visible,draw,selectionMessage};
  if(typeof document==='undefined')return;
  const el=id=>document.getElementById('live-pose-'+id);
  let pose=null,paused=false,closed=true,selecting=false;
  function render(){
    el('select').disabled=closed||!pose?.available||selecting;
    el('clear').disabled=closed||!pose?.selected_box||selecting;
    el('resume').hidden=!paused;el('resume').disabled=selecting;
    el('people').hidden=!paused;el('people').replaceChildren();
    el('status').textContent=paused?'Feed and shooting analysis paused. Choose a numbered person, then wait for the feed to resume before shooting.':pose?.status||'Skeleton preview is off.';
    if(paused){
      if(!pose?.people.length)el('status').textContent='No person boxes in this frame. Resume and wait until the shooter is visible.';
      for(const person of pose?.people||[]){const button=document.createElement('button');
        button.textContent='Person '+person.id;button.disabled=selecting;button.onclick=()=>choose(person.id);el('people').append(button);}
    }
  }
  async function pause(){await root.CourtVisionLive.pauseSelection(true);paused=true;render();}
  async function resume(){await root.CourtVisionLive.pauseSelection(false);paused=false;render();}
  async function choose(person){
    selecting=true;render();
    try{pose=await root.CourtVisionLive.selectShooter(pose.frame_id,person);await resume();}
    catch(error){el('status').textContent=error.message;}
    finally{selecting=false;el('select').disabled=closed||!pose?.available;el('clear').disabled=closed||!pose?.selected_box;
      el('resume').disabled=false;el('people').querySelectorAll('button').forEach(b=>b.disabled=false);}
  }
  el('select').onclick=pause;el('resume').onclick=resume;
  el('clear').onclick=async()=>{await pause();await choose(null);};
  root.CourtVisionPosePreview={draw,pause,
    reset(value){pose=value;paused=false;closed=false;selecting=false;render();},
    update(value,ended){if(value)pose=value;closed=!!ended;if(closed)paused=false;render();}
  };
  render();
})(typeof globalThis!=='undefined'?globalThis:this);
