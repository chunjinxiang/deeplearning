/* Dashboard-only presentation. Capture, inference and session reconciliation are shared. */
(function(root) {
  function liveStatistics(counts) {
    const resolved=counts.made+counts.missed;
    return {attempts:resolved+counts.unknown,made:counts.made,missed:counts.missed,
      unknown:counts.unknown,resolved,percentage:resolved?100*counts.made/resolved:null};
  }
  // ---- Result timing (display only). Times are on the stream timeline the browser sends with
  // each frame (video time for the sample, seconds since the camera started for a live camera).
  function createResultTiming(){return {firstSeen:new Map(),pendingSince:null};}
  function updateResultTiming(state,data,frameTime){
    const now=Number.isFinite(frameTime)?frameTime:null,rows=[];
    for(const event of data.events||[]){
      if(!state.firstSeen.has(event.id))state.firstSeen.set(event.id,{time:now,onStop:!!event.terminal});
      const seen=state.firstSeen.get(event.id);
      const delay=seen.onStop||seen.time==null||!Number.isFinite(event.start_seconds)?null:Math.max(0,seen.time-event.start_seconds);
      rows.push({id:event.id,delay,onStop:seen.onStop});
    }
    if(data.pending>0&&!data.closed){if(state.pendingSince==null&&now!=null)state.pendingSince=now;}
    else state.pendingSince=null;
    const delays=rows.map(row=>row.delay).filter(Number.isFinite).sort((a,b)=>a-b),n=delays.length;
    const median=n?(n%2?delays[(n-1)/2]:(delays[n/2-1]+delays[n/2])/2):null;
    const last=rows.filter(row=>Number.isFinite(row.delay)).at(-1)?.delay??null;
    return {rows,waiting:state.pendingSince==null||now==null?null:Math.max(0,now-state.pendingSince),
            median,slowest:n?delays[n-1]:null,count:n,last,closed:!!data.closed};
  }
  if(typeof module!=='undefined' && module.exports) module.exports={liveStatistics,createResultTiming,updateResultTiming};
  if(typeof document==='undefined')return;
  const el=id=>document.getElementById(id);
  let mode=new URLSearchParams(location.search).has('run')?'upload':new URLSearchParams(location.search).get('mode')==='live'?'live':'recorded';
  let recordedAvailable=true, sample=false, started=false, initialSelection=false, initialCalibration=false;

  function renderStatistics(counts) {
    const s=liveStatistics(counts), parent=el('live-summary');parent.replaceChildren();
    const cards=[
      [s.attempts,'Detected attempts',`${s.unknown} unknown outcomes`,'attempts'],
      [s.made,'Predicted makes','Selected frozen model','made'],
      [s.missed,'Predicted misses','Selected frozen model','missed'],
      [s.percentage===null?'—':`${s.percentage.toFixed(1)}%`,'Predicted shooting %',`${s.made} / ${s.resolved} resolved attempts`,'percentage']
    ];
    for(const [value,label,detail,kind] of cards){
      const box=document.createElement('div');box.className='stat';box.dataset.kind=kind;
      const l=document.createElement('span');l.className='stat-label';l.textContent=label;
      const n=document.createElement('b');n.textContent=value;
      const d=document.createElement('small');d.textContent=detail;box.append(l,n,d);parent.append(box);
    }
  }
  let timing=createResultTiming();
  const TYPICAL_WAIT=6.5; // seconds: 3.5 s shot window + up to 3 s recovery wait (courtvision/live_recovery.py)
  function renderTiming(view){
    const box=el('live-latency');if(!box)return;
    let state='idle',message='No attempt in progress.';
    if(view.closed){state='done';message='Session finished · pending attempts closed.';}
    else if(view.waiting!=null){state='waiting';message=`Shot detected · waiting for the ball’s ending… ${view.waiting.toFixed(1)} s`;}
    else if(view.last!=null){state='done';message=`Last result appeared ${view.last.toFixed(1)} s after its shot window opened.`;}
    box.dataset.state=state;el('live-latency-state').textContent=message;
    el('live-latency-bar').style.width=view.waiting==null?'0%':`${Math.min(100,100*view.waiting/TYPICAL_WAIT).toFixed(0)}%`;
    el('live-latency-stats').textContent=view.count?
      `This session: median ${view.median.toFixed(1)} s · slowest ${view.slowest.toFixed(1)} s over ${view.count} result${view.count===1?'':'s'} (video time).`:
      'Each result’s delay is measured on this page and listed in Shot results.';
    const byId=new Map(view.rows.map(row=>[String(row.id),row]));
    for(const tr of el('live-shots')?.children||[]){
      const row=byId.get(String(tr.dataset.eventId)),td=document.createElement('td');td.className='delay';
      td.textContent=!row?'—':row.onStop?'on Stop':row.delay==null?'—':`+${row.delay.toFixed(1)} s`;tr.append(td);
    }
  }
  function sync() {
    const live=mode==='live' && document.body.dataset.page==='shooting';
    document.body.dataset.shootingMode=mode;
    el('live-workspace').hidden=!live;el('recorded-workspace').hidden=live;
    el('upload-workspace').hidden=mode!=='upload' || document.body.dataset.page!=='shooting';
    el('recorded-session-meta').hidden=live;el('live-session-meta').hidden=!live;
    el('session-kind').textContent=live?(started?(sample?'Sample replay · inference':'Live camera session'):'Live shooting · ready'):'Recorded session';
    el('footer-context').textContent=live?'Live pipeline · predictions are not ground truth':'Recorded review · predictions are not ground truth';
    el('error').hidden=live || !el('error').textContent;
    document.querySelectorAll('[data-shooting-mode]').forEach(button=>
      button.setAttribute('aria-pressed',String(button.dataset.shootingMode===mode)));
  }
  function finishHiddenSession() {
    if(root.CourtVisionLive?.isActive())void root.CourtVisionLive.stop('Stopped when leaving live shooting.');
  }
  root.CourtVisionDashboardLive={
    recordedAvailable(){recordedAvailable=true;sync();},
    navigate(page){
      if(!recordedAvailable && page!=='shooting'){location.hash='shooting';return;}
      if(page!=='shooting')finishHiddenSession();
      sync();
    },
    recordedUnavailable(message){
      recordedAvailable=false;mode='live';
      el('mode-recorded').disabled=true;
      el('live-recorded-note').textContent=message;
      el('live-recorded-note').hidden=false;
      document.querySelectorAll('[data-nav="pose"],[data-nav="court"]').forEach(link=>{
        link.setAttribute('aria-disabled','true');link.title='Recorded analysis assets are not included in this copy.';
        link.addEventListener('click',event=>{if(!recordedAvailable)event.preventDefault();});
      });
      if(document.body.dataset.page!=='shooting')location.hash='shooting';
      sync();
    }
  };
  document.querySelectorAll('[data-shooting-mode]').forEach(button=>button.onclick=()=>{
    if(button.dataset.shootingMode==='recorded' && new URLSearchParams(location.search).has('run')){location.href='/#shooting';return;}
    mode=button.dataset.shootingMode;
    if(mode==='live')el('video').pause();else finishHiddenSession();
    sync();
  });
  root.CourtVisionLiveConfig={
    idPrefix:'live-',apiPrefix:'/api/live',sampleUrl:'/api/live/sample.mp4',sampleRate(){return Number(el('live-sample-rate').value);},
    startOptions(sample){return {pose:el('live-pose-enabled').checked,form:{...root.CourtVisionLiveForm.options(sample),...root.CourtVisionLiveCourt.options(),...root.CourtVisionLiveRegions.options()}};},
    onBusy(active){el('live-sample-rate').disabled=active;el('live-pose-enabled').disabled=active;root.CourtVisionLiveForm.busy(active);root.CourtVisionLiveCourt.busy(active);root.CourtVisionLiveRegions.busy(active);},
    drawOverlay(ctx,data){root.CourtVisionPosePreview.draw(ctx,data.pose,!!data.feedback?.enabled||!!data.court?.enabled);root.CourtVisionLiveRegions.draw(ctx,data.regions);},
    onResults(data,meta){renderTiming(updateResultTiming(timing,data,meta?.frameTime));root.CourtVisionLiveRegions.update(data.regions,data.closed,data);root.CourtVisionLiveForm.update(data.feedback);root.CourtVisionLiveCourt.update(data.court,data.closed);root.CourtVisionPosePreview.update(data.pose,data.closed);if(!data.regions?.pending&&initialCalibration&&!data.closed&&data.court?.frame_id!=null){initialCalibration=false;initialSelection=false;void root.CourtVisionLiveCourt.begin();}if(!data.regions?.pending&&initialSelection&&!data.closed&&data.pose?.people?.length){initialSelection=false;void root.CourtVisionPosePreview.pause();}renderStatistics(data.counts);el('live-empty-history').hidden=data.events.length!==0;},
    onReset(label,isSample,startData){
      root.CourtVisionLiveRegions.reset(startData);initialCalibration=!!startData.court?.enabled;root.CourtVisionLiveCourt.reset(startData,isSample);initialSelection=!!startData.feedback?.enabled&&!!startData.pose?.available;root.CourtVisionPosePreview.reset(startData.pose);root.CourtVisionLiveForm.reset(startData);
      started=true;sample=isSample;timing=createResultTiming();renderTiming(updateResultTiming(timing,{events:[],pending:0},null));
      renderStatistics({made:0,missed:0,unknown:0});el('live-empty-history').hidden=false;
      el('live-source-kind').textContent=isSample?`Sample replay ${el('live-sample-rate').value}× · inference`:'Live camera · live inference';
      el('live-session-name').textContent=label;
      el('live-alert').hidden=true;sync();
    },
    onError(message){el('live-alert').textContent=message;el('live-alert').hidden=false;}
  };
  renderStatistics({made:0,missed:0,unknown:0});sync();
})(typeof globalThis!=='undefined'?globalThis:this);
