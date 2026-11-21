/* Dashboard-only presentation. Capture, inference and session reconciliation are shared. */
(function(root) {
  function liveStatistics(counts) {
    const resolved=counts.made+counts.missed;
    return {attempts:resolved+counts.unknown,made:counts.made,missed:counts.missed,
      unknown:counts.unknown,resolved,percentage:resolved?100*counts.made/resolved:null};
  }
  if(typeof module!=='undefined' && module.exports) module.exports={liveStatistics};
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
    onResults(data){root.CourtVisionLiveRegions.update(data.regions,data.closed,data);root.CourtVisionLiveForm.update(data.feedback);root.CourtVisionLiveCourt.update(data.court,data.closed);root.CourtVisionPosePreview.update(data.pose,data.closed);if(!data.regions?.pending&&initialCalibration&&!data.closed&&data.court?.frame_id!=null){initialCalibration=false;initialSelection=false;void root.CourtVisionLiveCourt.begin();}if(!data.regions?.pending&&initialSelection&&!data.closed&&data.pose?.people?.length){initialSelection=false;void root.CourtVisionPosePreview.pause();}renderStatistics(data.counts);el('live-empty-history').hidden=data.events.length!==0;},
    onReset(label,isSample,startData){
      root.CourtVisionLiveRegions.reset(startData);initialCalibration=!!startData.court?.enabled;root.CourtVisionLiveCourt.reset(startData,isSample);initialSelection=!!startData.feedback?.enabled&&!!startData.pose?.available;root.CourtVisionPosePreview.reset(startData.pose);root.CourtVisionLiveForm.reset(startData);
      started=true;sample=isSample;
      renderStatistics({made:0,missed:0,unknown:0});el('live-empty-history').hidden=false;
      el('live-source-kind').textContent=isSample?`Sample replay ${el('live-sample-rate').value}× · inference`:'Live camera · live inference';
      el('live-session-name').textContent=label;
      el('live-alert').hidden=true;sync();
    },
    onError(message){el('live-alert').textContent=message;el('live-alert').hidden=false;}
  };
  renderStatistics({made:0,missed:0,unknown:0});sync();
})(typeof globalThis!=='undefined'?globalThis:this);
