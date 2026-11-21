/* Explicit, per-session regions in original submitted-image coordinates. */
(function(root){
  function rectangle(a,b){return [Math.min(a[0],b[0]),Math.min(a[1],b[1]),Math.max(a[0],b[0]),Math.max(a[1],b[1])];}
  function imagePoint(x,y,bounds,width,height){return [Math.max(0,Math.min(width,(x-bounds.left)*width/bounds.width)),Math.max(0,Math.min(height,(y-bounds.top)*height/bounds.height))];}
  if(typeof module!=='undefined')module.exports={rectangle,imagePoint};
  if(typeof document==='undefined')return;
  const el=id=>document.getElementById('live-regions-'+id),source=document.getElementById('live-screen');
  const room=document.getElementById('live-room-recovery');
  const mode=document.getElementById('live-room-mode');
  let active=false,confirmedRoom=null;
  function showMode(){
    const enabled=confirmedRoom===null?room.checked:confirmedRoom;
    const prefix=confirmedRoom===null?(active?'Requested':'Next session'):(active?'Active session':'Last session');
    mode.textContent=`${prefix}: Room recovery ${enabled?'ON · miniature setup':'OFF · standard court inputs'}${active&&confirmedRoom===null?' · waiting for server confirmation':''}`;
  }
  room.onchange=()=>{if(room.checked)el('enabled').checked=true;confirmedRoom=null;showMode();};
  el('enabled').onchange=()=>{
    if(room.checked&&!el('enabled').checked){
      el('enabled').checked=true;
      mode.textContent='Room recovery stays ON. Basket selection is required; turn room recovery off first to disable it.';
    }
  };
  const canvas=el('canvas'),ctx=canvas.getContext('2d'),base=document.createElement('canvas');
  let view=null,opening=false,editing=false,first=null,boxes={},stage='basket',sending=false;
  function outline(context,box,color,label){if(!box)return;context.save();context.strokeStyle=context.fillStyle=color;context.lineWidth=3;context.setLineDash([8,5]);context.strokeRect(box[0],box[1],box[2]-box[0],box[3]-box[1]);context.font='bold 16px system-ui';context.fillText(label,box[0]+5,Math.max(18,box[1]-5));context.restore();}
  function render(){
    ctx.drawImage(base,0,0);outline(ctx,boxes.shooting,'#61d5ed','SHOOTING AREA');outline(ctx,boxes.basket,'#ffad52','ACTIVE BASKET');
    if(first){ctx.fillStyle='white';ctx.beginPath();ctx.arc(...first,5,0,Math.PI*2);ctx.fill();}
    el('step').textContent=stage==='basket'?'1. Click two opposite corners around the rim and net, with a small margin. Exclude the support and other baskets.':'2. Click two opposite corners around the full shooting path: release, flight, basket and ending below it.';
    el('confirm').disabled=sending||!boxes.basket||!boxes.shooting;
    el('basket').disabled=el('shooting').disabled=el('reset').disabled=sending;
  }
  function syncInputs(){for(const name of ['basket','shooting'])for(let i=0;i<4;i++)el(name+'-'+i).value=boxes[name]?.[i]??'';}
  for(const name of ['basket','shooting'])for(let i=0;i<4;i++)el(name+'-'+i).oninput=()=>{
    const values=[0,1,2,3].map(j=>el(name+'-'+j).value);
    if(values.every(v=>v!==''))boxes[name]=values.map(Number);else delete boxes[name];first=null;render();
  };
  canvas.onclick=event=>{
    if(!editing||sending)return;
    const point=imagePoint(event.clientX,event.clientY,canvas.getBoundingClientRect(),canvas.width,canvas.height);
    if(!first)first=point;else {boxes[stage]=rectangle(first,point);first=null;if(stage==='basket')stage='shooting';syncInputs();}
    render();
  };
  for(const name of ['basket','shooting'])el(name).onclick=()=>{stage=name;first=null;render();};
  el('reset').onclick=()=>{boxes={};first=null;stage='basket';syncInputs();render();};
  el('confirm').onclick=async()=>{
    sending=true;render();
    try{
      const result=await root.CourtVisionLive.selectRegions({frame_id:view.frame_id,basket:boxes.basket,shooting:boxes.shooting,confirmed:true});
      view=result;editing=false;el('editor').hidden=true;update(result,false);await root.CourtVisionLive.pauseSelection(false);
    }catch(error){el('status').textContent=error.message;}finally{sending=false;render();}
  };
  el('cancel').onclick=()=>root.CourtVisionLive.stop('Setup cancelled. No shots were analysed.');
  async function begin(){
    if(opening||editing)return;opening=true;
    try{
      await root.CourtVisionLive.pauseSelection(true);
      if(!view?.pending)return;
      base.width=canvas.width=source.width;base.height=canvas.height=source.height;base.getContext('2d').drawImage(source,0,0);
      boxes={};first=null;stage='basket';editing=true;el('editor').hidden=false;syncInputs();render();el('editor').scrollIntoView({block:'center'});
    }catch(error){el('status').textContent=error.message;}finally{opening=false;}
  }
  function update(value,closed,session){
    if(session){confirmedRoom=!!session.room_recovery;if(closed)active=false;showMode();}
    if(value)view=value;if(!view)return;
    el('status').textContent=view.status+(view.enabled&&!view.pending?' Last frame filtered: '+Object.entries(view.rejected||{}).map(([k,v])=>v+' '+k).join(', ')+'.':'');
    if(closed){editing=false;el('editor').hidden=true;}
    else if(view.pending&&view.frame_id>0&&!opening&&!editing)void begin();
  }
  root.CourtVisionLiveRegions={update,
    options(){if(room.checked)el('enabled').checked=true;return {regions_enabled:el('enabled').checked,room_recovery:room.checked};},
    busy(value){if(value&&!active)confirmedRoom=null;active=value;el('enabled').disabled=room.disabled=active;showMode();},
    reset(data){confirmedRoom=data.room_recovery;showMode();view=data.regions;opening=editing=sending=false;boxes={};first=null;el('editor').hidden=true;update(view,false);},
    draw(context,data){if(data?.enabled&&!data.pending){outline(context,data.shooting,'#61d5ed','SHOOTING AREA');outline(context,data.basket,'#ffad52','ACTIVE BASKET');}}
  };
  showMode();
})(globalThis);
