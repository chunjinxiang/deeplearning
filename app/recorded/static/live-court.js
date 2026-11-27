/* Court mode is opt-in. Room mode has no calibration or invented court positions. */
(function(root){
 function mapEntries(events){return (events||[]).filter(e=>Array.isArray(e.xy)&&e.xy.length===2&&e.xy.every(Number.isFinite));}
 if(typeof module!=='undefined')module.exports={mapEntries};
 if(typeof document==='undefined')return;
 const el=id=>document.getElementById('live-court-'+id),source=document.getElementById('live-screen');
 const base=document.createElement('canvas');let view=null,active=false,sample=false,editing=false,points=[],preview=null,busy=false;
 const canvas=el('canvas'),ctx=canvas.getContext('2d');
 function settings(){el('hand-label').hidden=!el('enabled').checked;el('mode').textContent=el('enabled').checked?'Court mode · calibration required':'Room demo · court mapping off';if(!active)el('panel').hidden=!el('enabled').checked;}
 function drawEditor(){
  ctx.drawImage(base,0,0);ctx.font='bold 20px system-ui';ctx.lineWidth=3;ctx.strokeStyle=ctx.fillStyle='#ff9b46';
  points.forEach((p,i)=>{if(!p)return;ctx.beginPath();ctx.arc(p[0],p[1],6,0,Math.PI*2);ctx.fill();ctx.fillText('ABCD'[i],p[0]+10,p[1]-8);if(i&&points[i-1]){ctx.beginPath();ctx.moveTo(...points[i-1]);ctx.lineTo(...p);ctx.stroke();}});
  if(points.length===4&&points.every(Boolean)){ctx.beginPath();ctx.moveTo(...points[3]);ctx.lineTo(...points[0]);ctx.stroke();}
  if(preview?.outline){ctx.save();ctx.setLineDash([10,7]);ctx.lineWidth=2;ctx.strokeStyle='#ffffff';ctx.shadowColor='#000';ctx.shadowBlur=3;
   for(const line of preview.outline){ctx.beginPath();line.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.stroke();}ctx.restore();}
  el('step').textContent=preview?preview.status:`Mark corner ${'ABCD'[points.filter(Boolean).length]||'complete'}; preview and confirm before use.`;
  el('confirm').disabled=!preview||busy;
 }
 function inputs(){el('pixels').replaceChildren();for(let i=0;i<4;i++)for(let axis=0;axis<2;axis++){
  const label=document.createElement('label'),input=document.createElement('input');label.textContent='ABCD'[i]+' '+('xy'[axis]);input.type='number';input.step='0.1';input.setAttribute('aria-label',label.textContent);input.value=points[i]?.[axis]??'';
  input.onchange=()=>{points[i]??=[0,0];points[i][axis]=Number(input.value);preview=null;drawEditor();};label.append(input);el('pixels').append(label);
 }}
 canvas.onclick=event=>{if(!editing||busy||points.filter(Boolean).length>=4)return;const b=canvas.getBoundingClientRect();points.push([(event.clientX-b.left)*canvas.width/b.width,(event.clientY-b.top)*canvas.height/b.height]);preview=null;inputs();drawEditor();};
 async function begin(){
  if(!active||!view?.enabled)return;
  await root.CourtVisionLive.pauseSelection(true);editing=true;preview=null;points=[];
  base.width=canvas.width=source.width;base.height=canvas.height=source.height;base.getContext('2d').drawImage(source,0,0);
  el('editor').hidden=false;el('sample').hidden=!sample;inputs();drawEditor();
 }
 async function resume(){editing=false;preview=null;el('editor').hidden=true;await root.CourtVisionLive.pauseSelection(false);}
 el('calibrate').onclick=()=>begin().catch(e=>{el('status').textContent=e.message;});
 el('undo').onclick=()=>{points.pop();preview=null;inputs();drawEditor();};
 el('cancel').onclick=()=>resume().catch(e=>{el('status').textContent=e.message;});
 el('sample').onclick=async()=>{try{const response=await fetch('/api/live/court-sample');const data=await response.json();if(!response.ok)throw Error(data.error);points=data.points;preview=null;inputs();drawEditor();}catch(e){el('status').textContent=e.message;}};
 el('preview').onclick=async()=>{busy=true;try{preview=await root.CourtVisionLive.calibrateCourt({action:'preview',frame_id:view.frame_id,points});}catch(e){preview=null;el('status').textContent=e.message;}finally{busy=false;drawEditor();}};
 el('confirm').onclick=async()=>{busy=true;el('confirm').disabled=true;try{
  view=await root.CourtVisionLive.calibrateCourt({action:'confirm',preview_id:preview.preview_id,confirmed:true});editing=false;el('editor').hidden=true;update(view,false);
  await root.CourtVisionPosePreview.pause();
 }catch(e){el('status').textContent=e.message;}finally{busy=false;}};
 function update(value,closed){
  view=value;if(!view)return;el('panel').hidden=!view.enabled;el('status').textContent=view.status;
  el('calibrate').disabled=closed||!active||!view.enabled||view.frame_id==null;
  if(closed){editing=false;el('editor').hidden=true;}
  if(!view.enabled)return;
  root.drawHalfCourt(el('map'),false);el('map').querySelector('#dot')?.remove();
  const entries=mapEntries(view.events);el('coverage').textContent=`${entries.length} / ${view.total} attempts mapped; remaining locations withheld.`;
  for(const e of entries){const [x,y]=root.paintToCourt(e.xy),circle=document.createElementNS('http://www.w3.org/2000/svg','circle');circle.setAttribute('cx',x);circle.setAttribute('cy',y);circle.setAttribute('r',9);circle.setAttribute('fill',e.predicted==='made'?'#39c68e':e.predicted==='missed'?'#ff6e75':'#ffb449');circle.setAttribute('stroke','white');const title=document.createElementNS(circle.namespaceURI,'title');title.textContent=`Shot ${view.events.indexOf(e)+1}: ${e.predicted} — estimated location`;circle.append(title);el('map').append(circle);}
  el('rows').replaceChildren(...(view.events||[]).map((e,i)=>{const tr=document.createElement('tr');for(const text of [i+1,e.predicted,e.xy?`${e.extrapolated?'Outside paint support · ':''}${e.reason} (${e.position_seconds.toFixed(2)} s)` : e.reason]){const td=document.createElement('td');td.textContent=text;tr.append(td);}return tr;}));
 }
 el('enabled').onchange=settings;
 root.CourtVisionLiveCourt={begin,update,
  options(){const enabled=el('enabled').checked;if(enabled&&!document.getElementById('live-form-enabled').checked&&!el('hand').value)throw Error('Choose a shooting hand for court matching.');return {court_enabled:enabled,court_hand:el('hand').value};},
  busy(value){active=value;el('enabled').disabled=el('hand').disabled=value;el('calibrate').disabled=!value||!view?.enabled;},
  reset(data,isSample){sample=isSample;editing=false;points=[];preview=null;el('editor').hidden=true;update(data.court,false);}
 };settings();
})(globalThis);
