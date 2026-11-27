const $ = id => document.getElementById(id);
const video = $('video');
const poseOverlay=new PoseOverlay(video,$('pose-overlay'),$('pose-overlay-status'),$('pose-frame'),$('pose-toggle'),$('pose-speed'));
function expandPose(open) {
  const stage=$('video-stage');stage.classList.toggle('expanded',open);
  document.body.classList.toggle('pose-expanded',open);
  $('pose-close').hidden=!open;
  $('pose-fullscreen').setAttribute('aria-expanded',String(open));
  if(open) $('pose-close').focus();
  else $('pose-fullscreen').focus({preventScroll:true});
}
$('pose-fullscreen').onclick=()=>expandPose(true);
$('pose-close').onclick=()=>expandPose(false);
document.addEventListener('keydown',event=>{
  if(!$('video-stage').classList.contains('expanded'))return;
  if(event.key==='Escape'){event.preventDefault();expandPose(false);}
  if(event.key==='Tab'){
    // Keep keyboard focus inside the expanded video and its close control.
    const next=document.activeElement===$('pose-close')?video:$('pose-close');
    event.preventDefault();next.focus();
  }
});
let data, selected, number, followPlayback=false, activeFilter='all', mapKey='';
let courtView='markers', heatReferencePeak=0;
const isCourtPage=()=>document.body.dataset.page==='court';
function courtItems() {
  return courtFilter(shotsForMap(data.records,video.currentTime,$('court-scope').value==='all'),{
    outcome:activeFilter,location:$('court-location').value,region:$('court-region').value});
}
const pages = {
  shooting: ['Shooting analysis', 'Watch the action. Review the outcome. Find your spots.'],
  pose: ['Pose consultant', 'Review the selected shooter’s saved form feedback.'],
  court: ['Half-court & heatmap', 'Find your shooting spots. Explore patterns in the saved results.']
};
function navigate() {
  const page=Object.hasOwn(pages,location.hash.slice(1))?location.hash.slice(1):'shooting';
  document.body.dataset.page=page;
  document.querySelectorAll('[data-pages]').forEach(el=>{el.hidden=!el.dataset.pages.split(' ').includes(page);});
  document.querySelectorAll('[data-nav]').forEach(el=>{
    if(el.dataset.nav===page) el.setAttribute('aria-current','page'); else el.removeAttribute('aria-current');
  });
  $('page-title').textContent=pages[page][0]+'.';
  $('page-description').textContent=pages[page][1];
  document.title=`CourtVision · ${pages[page][0]}`;
  // Leaving the video page must not let hidden playback keep running.
  if(page==='court') video.pause();
  if(page!=='pose' && $('video-stage').classList.contains('expanded'))expandPose(false);
  poseOverlay.setPage(page==='pose');
  window.CourtVisionDashboardLive?.navigate(page);
  if(data){mapKey='';renderShots();updateMap();}
}
window.addEventListener('hashchange',navigate);
navigate();
function renderShots() {
  const scroll=$('shots').scrollTop;
  const focused=document.activeElement?.classList.contains('shot')?document.activeElement.dataset.index:null;
  $('shots').replaceChildren();
  const rows=isCourtPage()?courtItems():filterShots(data.records,activeFilter);
  for(const item of rows){
    const {row,index}=item, displayOutcome=item.outcome??row.shooting.outcome;
    const b=document.createElement('button');b.className='shot';b.dataset.index=index;
    b.setAttribute('aria-pressed',String(index+1===number));b.classList.toggle('active',index+1===number);
    b.setAttribute('aria-label',`Shot ${index+1}, predicted ${displayOutcome}, ${row.court.xy==null?'location unavailable':'location available'}`);
    const n=document.createElement('span');n.className='shot-number';n.textContent=String(index+1).padStart(2,'0');
    const main=document.createElement('span');main.className='shot-main';
    const name=document.createElement('b');name.textContent=`Shot ${index+1}`;
    const detail=document.createElement('small');detail.textContent=`${time(row.playback.start_seconds)}–${time(row.playback.end_seconds)} · ${row.court.xy==null?'Unmapped':'Located'}`;
    main.append(name,detail);
    const outcome=document.createElement('span');outcome.className=`outcome-pill ${displayOutcome}`;
    outcome.textContent=`${displayOutcome==='made'?'✓':displayOutcome==='missed'?'×':'○'} ${displayOutcome}`;
    b.append(n,main,outcome);b.onclick=()=>choose(index);$('shots').append(b);
  }
  $('shots').scrollTop=scroll;
  if(focused!=null) [...document.querySelectorAll('.shot')].find(b=>b.dataset.index===focused)?.focus({preventScroll:true});
  $('empty-shots').hidden=rows.length!==0;
  text('filter-status',`${rows.length} of ${data.records.length} shots · saved predictions${selected && !rows.some(s=>s.index+1===number)?' · selected shot is outside this view':''}`);
}
document.querySelectorAll('[data-filter]').forEach(button=>button.onclick=()=>{
  activeFilter=button.dataset.filter;
  document.querySelectorAll('[data-filter]').forEach(b=>b.setAttribute('aria-pressed',String(b===button)));
  if(data){renderShots();updateMap();}
});
const time = seconds => `${Math.floor(seconds/60)}:${String(Math.floor(seconds%60)).padStart(2,'0')}`;
const text = (id, value) => { $(id).textContent = value; };
function seek(seconds, play=false) {
  if (!data.media_available) return;
  const apply = () => { video.currentTime = Math.min(seconds, video.duration || seconds); if(play) video.play().catch(e=>text('playback-status',e.message)); };
  if(video.readyState >= 1) apply(); else video.addEventListener('loadedmetadata',apply,{once:true});
}
function choose(index, jump=true) {
  if(!data?.records[index])return;
  if(jump) followPlayback=false;
  selected = data.records[index]; number = index+1;
  poseOverlay.setShot(selected);
  const {shooting, shooter, pose, court, playback} = selected;
  renderShots();
  text('selection-label',`Shot ${number} selected`);
  text('shot-title',`Shot ${number} · Recorded attempt`);
  text('window',`${time(playback.start_seconds)}–${time(playback.end_seconds)}`);
  text('outcome',shooting.outcome.charAt(0).toUpperCase()+shooting.outcome.slice(1));
  $('outcome').dataset.outcome=shooting.outcome;
  text('decision',`Saved decision at ${playback.decision_seconds.toFixed(2)}s. No calibrated probability is available.`);
  text('shooter',shooter.player ? `${shooter.player} shirt` : (shooter.status==='not_processed'?'Not processed':'Identity unavailable'));
  const identityLabel = {user_confirmed:'Confirmed by you',annotation_assisted:'Annotation-assisted match',assistant_visual_review:'Assistant visual review of saved footage',
    selected_person_pose_only:'Pose-only estimate: no ball-to-hand evidence; the selected shooter was the only person in view'};
  text('identity',shooter.player ? `${identityLabel[shooter.identity_basis] || 'Estimated identity'}. ${shooter.release_frame==null?'Release unavailable.':`Release frame ${shooter.release_frame}.`}${shooter.track_id==null?' Court track not reliably linked.':''}` : (shooter.status==='not_processed'?'Shooter association has not been processed for this attempt.':'A reviewed player identity or reliable release association is unavailable.'));
  text('pose-scorer-tag',`${(pose.scorer_label || (pose.model||'').replace(/^Frozen /,'') || 'V1 upper - deep, default')} · provisional reference`);
  text('score',pose.consistency_score == null ? (pose.status==='not_processed'?'Not processed':'Score unavailable') : `${pose.consistency_score.toFixed(1)} / 100`);
  text('feedback',pose.feedback || 'No pose feedback available.');
  text('pose-phases',Object.entries(pose.phases || {}).map(([name,value])=>`${name}: ${value.toFixed(1)} / 100`).join(' · '));
  const joint=pose.largest_joint_difference;
  text('pose-joint',joint?`Largest joint difference: ${joint.name} ${joint.direction}, during ${joint.phase}.`:'');
  renderPostureCue(pose);
  text('pose-reason',pose.reason?.includes('runner-up') ? 'The original pose extraction could not reliably separate the two players. Confirming identity does not repair that extraction.' : (pose.reason || 'Provisional pose reference; review with the recorded action.'));
  const available = court.xy != null;
  const reviewedPosition = court.position_basis==='reviewed_pre_release_estimate';
  const preRelease = court.position_basis==='pre_release_stable_estimate' || reviewedPosition;
  const independentRelease = court.position_basis==='release_with_incomplete_form_window';
  text('location-status', available ? (reviewedPosition?'Reviewed pre-release estimate':preRelease?'Estimated pre-release position':court.status==='mapped_extrapolated'?'Estimated · outside paint':'Estimated release position') : (court.status==='not_processed'?'Not processed':'Location withheld'));
  text('coordinates', available ? `u = ${court.xy[0].toFixed(3)}, v = ${court.xy[1].toFixed(3)}${court.status==='mapped_extrapolated'?' · extrapolated beyond calibrated paint':''}${preRelease?`. ${reviewedPosition?'Visually reviewed':'Stable'} position at frame ${court.position_frame}, ${court.evidence.seconds_before_release.toFixed(2)}s before release. Estimated floor contact; not measured.`:''}${reviewedPosition?' Recorded review assistance; not an automatic live recovery.':''}${independentRelease?'. Release match verified separately; the longer form window is incomplete.':''}` : (court.status==='not_processed'?'Court mapping has not been processed for this attempt.':'A reliable ground-contact position at release is unavailable.'));
  $('release').disabled = !data.media_available || playback.release_seconds == null;
  if(data.run_id){
    text('shooter',shooter.player || 'Identity unavailable');
    text('identity',shooter.reason || 'No reliable shooter association.');
    if(!available)text('coordinates',court.reason);
    else text('coordinates',`u = ${court.xy[0].toFixed(3)}, v = ${court.xy[1].toFixed(3)}. ${court.reason}`);
    text('decision',`${shooting.reason}. Decision at ${playback.decision_seconds.toFixed(2)}s; no calibrated probability.`);
  }
  if(jump){video.pause();seek(playback.start_seconds);}
  text('playback-status',`Saved result for shot ${number} · not a live prediction.`);
  updateMap();
}
$('play').onclick = () => {followPlayback=false;seek(selected.playback.start_seconds,true);};
// ---- Posture feedback presentation (display only; the cue text comes from the saved pose record).
function reviewSlowly() {
  $('pose-speed').value='0.25';$('pose-speed').dispatchEvent(new Event('change'));
  followPlayback=false;seek(selected.playback.start_seconds,true);
}
function renderPostureCue(pose) {
  const cues=window.CourtVisionFormCues;if(!cues)return;
  const empty=pose.status==='not_processed'?'Pose feedback has not been processed for this shot.':
    'No posture cue for this shot: the shooter’s pose could not be scored reliably. The shooting result is unaffected.';
  const cue=cues.renderCueCard($('form-cue-card'),{sentence:pose.feedback,phases:pose.phases,top:pose.largest_joint_difference,
    empty,onReview:data?.media_available?reviewSlowly:null});
  text('shot-form-cue',cue?cues.plainCue(cue):(pose.feedback || 'No posture cue for this shot.'));
}
function renderFormTrends() {
  const cues=window.CourtVisionFormCues,list=$('form-trends-list');if(!cues||!list)return;
  const items=data.records.map((row,index)=>({index,sentence:row.pose?.feedback})).filter(item=>item.sentence);
  const groups=cues.summariseCues(items);list.replaceChildren();
  text('form-trends-count',`${items.length} of ${data.records.length} shots with a cue`);
  if(!groups.length){const p=document.createElement('p');p.className='small';p.textContent='No posture cues are available for this session.';list.append(p);return;}
  const top=groups[0].count;
  for(const group of groups.slice(0,6)){
    const row=document.createElement('div');row.className='trend-row';
    const head=document.createElement('div');head.className='trend-head';
    const name=document.createElement('b');name.textContent=`${group.joint[0].toUpperCase()}${group.joint.slice(1)} ${group.direction}`;
    const phases=document.createElement('span');phases.className='small';
    phases.textContent=Object.entries(group.phases).sort((a,b)=>b[1]-a[1]).map(([phase,count])=>`${phase} ×${count}`).join(' · ');
    head.append(name,phases);
    const bar=document.createElement('div');bar.className='trend-bar';bar.style.setProperty('--fill',`${100*group.count/top}%`);
    const count=document.createElement('span');count.className='trend-count';count.textContent=`${group.count} shot${group.count===1?'':'s'}`;bar.append(count);
    const shots=document.createElement('div');shots.className='trend-shots';
    for(const index of group.shots){const b=document.createElement('button');b.type='button';b.textContent=String(index+1);
      b.setAttribute('aria-label',`Review shot ${index+1}`);b.onclick=()=>choose(index);shots.append(b);}
    row.append(head,bar,shots);list.append(row);
  }
}
$('release').onclick = () => {followPlayback=false;video.pause();seek(selected.playback.release_seconds);};
$('play-all').onclick = () => {followPlayback=true;$('stop').checked=false;choose(0,false);seek(0,true);};
function updateMap() {
  if(!data) return;
  if(followPlayback){const elapsed=shotsAtTime(data.records,video.currentTime);const current=elapsed.length?elapsed.at(-1).index:0;if(current+1!==number){choose(current,false);return;}}
  const courtPage=isCourtPage(),showAll=courtPage?$('court-scope').value==='all':$('show-all').checked;
  const seen=courtPage?courtItems():shotsForMap(data.records,video.currentTime,showAll);
  const nextKey=JSON.stringify([courtPage,showAll,courtPage&&!showAll?Math.floor(video.currentTime):null,number,courtView,$('heat-markers').checked,activeFilter,$('court-location').value,$('court-region').value,seen.map(s=>[s.index,s.outcome])]);
  if(nextKey===mapKey) return;
  mapKey=nextKey;
  const heat=courtPage&&courtView==='heat';
  drawCourtHeat(seen,heatReferencePeak,heat);
  $('heat-legend').hidden=!heat;$('heat-marker-label').hidden=!heat;
  $('timeline-dots').hidden=heat&&!$('heat-markers').checked;
  // SVG does not consistently honour HTMLElement.hidden across browsers.
  $('timeline-dots').style.display=heat&&!$('heat-markers').checked?'none':'';
  text('map-title',courtPage?(heat?'Attempt density':'Half-court shot map'):'Shot map');
  if(courtPage){renderShots();renderCourtStats(seen,showAll);}
  else $('court-empty').hidden=true;
  text('map-mode',showAll?'All saved outcomes':'Following playback');
  const located=seen.filter(s=>hasCourtLocation(s.row)),plotted=seen.filter(s=>onCourtDiagram(s.row));
  text('timeline-count',`${seen.length} attempts · ${located.length} located · ${seen.length-located.length} location unavailable${plotted.length<located.length?` · ${located.length-plotted.length} outside diagram`:''}`);
  $('timeline-dots').replaceChildren();$('timeline-history').replaceChildren();
  for(const item of seen){
    const {row,index,outcome,timeBasis}=item;
    const button=document.createElement('button');button.className='history-shot';
    const basis=row.court.position_basis==='reviewed_pre_release_estimate'?' · reviewed':row.court.position_basis==='pre_release_stable_estimate'?' · pre-release':'';
    button.textContent=`${index+1} · ${outcome}${row.court.xy==null?' · no location':basis}`;
    button.title=`Shot ${index+1}: ${timeBasis}. ${row.court.reason || ''}`;
    button.classList.toggle('active',index+1===number);button.setAttribute('aria-pressed',String(index+1===number));
    button.onclick=()=>choose(index);$('timeline-history').append(button);
    if(!onCourtDiagram(row)) continue;
    const ns='http://www.w3.org/2000/svg';
    const group=document.createElementNS(ns,'g');
    const [x,y]=paintToCourt(row.court.xy);
    group.setAttribute('transform',`translate(${x},${y})`);
    group.setAttribute('role','button');group.setAttribute('tabindex','0');
    group.setAttribute('aria-label',`Shot ${index+1}: ${outcome}`);
    const dot=document.createElementNS(ns,outcome==='missed'?'rect':'circle');
    if(outcome==='missed'){dot.setAttribute('x','-10');dot.setAttribute('y','-10');dot.setAttribute('width','20');dot.setAttribute('height','20');dot.setAttribute('rx','2');dot.setAttribute('transform','rotate(45)');}
    else dot.setAttribute('r','12');
    dot.setAttribute('fill',outcome==='made'?'#64d9a2':outcome==='missed'?'#ff7b81':'#b6bbc4');
    dot.setAttribute('stroke',index+1===number?'#ff802f':'#121416');dot.setAttribute('stroke-width',index+1===number?'3':'1.5');
    const label=document.createElementNS(ns,'text');label.setAttribute('text-anchor','middle');label.setAttribute('dy','4');
    label.setAttribute('class','dot-label');label.textContent=index+1;
    const title=document.createElementNS(ns,'title');title.textContent=`Shot ${index+1}: ${outcome}${basis} (${row.court.status})`;
    group.append(dot,label,title);group.onclick=()=>choose(index);
    group.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();choose(index);}};
    $('timeline-dots').append(group);
  }
  // Dense clusters retain their exact coordinates. Draw the selected shot last.
  const dots=$('timeline-dots');
  const active=[...dots.children].find(g=>g.getAttribute('aria-label').startsWith(`Shot ${number}:`));
  if(active)dots.append(active);
}

function renderCourtStats(items,showAll) {
  const s=courtSummary(items);$('court-summary').replaceChildren();
  const stats=[
    [s.attempts,'Filtered attempts',`${s.unresolved} pending / unknown`,'attempts'],
    [s.mapped,'With a location',`${s.unmapped} unmapped in this view`,'attempts'],
    [s.made,'Predicted makes',`${s.missed} predicted misses`,'made'],
    [s.percentage==null?'—':`${s.percentage.toFixed(1)}%`,'Predicted shooting %',`${s.made} / ${s.made+s.missed} resolved attempts`,'percentage']
  ];
  for(const [value,label,detail,kind] of stats){
    const box=document.createElement('div');box.className='stat';box.dataset.kind=kind;
    const l=document.createElement('span');l.className='stat-label';l.textContent=label;
    const n=document.createElement('b');n.textContent=value;
    const d=document.createElement('small');d.textContent=detail;box.append(l,n,d);$('court-summary').append(box);
  }
  text('court-summary-note','Current time scope and filters apply to cards, map, region table and shot library. Percentages describe predictions, not model accuracy.');
  if(data.settings?.court_enabled===false)text('court-summary-note','Court mapping is disabled for this run. Attempts remain in shooting totals; no locations are inferred.');
  text('court-scope-note',showAll?'Whole recording · all saved outcomes. Use Made / Missed in the shot library to filter.':`Up to paused video time ${time(video.currentTime)} · outcomes stay pending until their decision. Resume or seek on Shooting analysis to advance.`);
  const empty=s.attempts===0?'No attempts match this view. Reset filters or change the time scope.':s.plotted===0?'No plottable locations in this view. Attempts remain in the library; no positions have been filled in.':null;
  $('court-empty').hidden=!empty;if(empty)text('court-empty',empty);
  $('court-regions').replaceChildren();
  for(const region of courtRegionSummary(items)){
    const tr=document.createElement('tr');tr.classList.toggle('no-attempts',region.attempts===0);
    const td=document.createElement('td'),button=document.createElement('button');
    button.textContent=region.label;button.setAttribute('aria-pressed',String($('court-region').value===region.id));
    button.onclick=()=>{$('court-region').value=$('court-region').value===region.id?'all':region.id;refreshCourt();};
    td.append(button);tr.append(td);
    for(const value of [region.attempts,region.made,region.missed,region.unresolved,region.percentage==null?'—':`${region.percentage.toFixed(1)}%`]){
      const cell=document.createElement('td');cell.textContent=value;tr.append(cell);
    }
    $('court-regions').append(tr);
  }
}
function refreshCourt(){if(data){mapKey='';updateMap();}}
for(const id of ['court-scope','court-location','court-region','heat-markers'])$(id).addEventListener('change',refreshCourt);
document.querySelectorAll('[data-court-view]').forEach(b=>b.onclick=()=>{
  courtView=b.dataset.courtView;
  document.querySelectorAll('[data-court-view]').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));
  refreshCourt();
});
$('court-reset').onclick=()=>{
  activeFilter='all';$('court-location').value='all';$('court-region').value='all';$('court-scope').value='all';
  document.querySelectorAll('[data-filter]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.filter==='all')));
  refreshCourt();
};
video.addEventListener('timeupdate',()=>{
  if(!selected) return;
  updateMap();
  const p=selected.playback, inside=video.currentTime >= p.start_seconds-.05 && video.currentTime <= p.end_seconds+.05;
  text('playback-status',inside?`Reviewing shot ${number} · ${video.currentTime.toFixed(2)}s`:`Playback outside shot ${number}'s window. Cards still refer to selected shot ${number}.`);
  if($('stop').checked && !video.paused && video.currentTime >= p.end_seconds) video.pause();
});
video.addEventListener('error',()=>{text('media-message','The browser could not play the review copy. Check the server terminal and try Edge or Chrome.');$('media-message').hidden=false;});
async function start(){
  const run=new URLSearchParams(location.search).get('run');
  const response=await fetch(run?`/api/upload-runs/${encodeURIComponent(run)}/results`:'/api/review');
  if(!run && response.status===503){
    window.CourtVisionDashboardLive.recordedUnavailable();
    return;
  }
  if(!response.ok){
    const failure=await response.json();
    throw Error(failure.detail || 'Could not load the recording. Reload to try again.');
  }
  data=await response.json();
  $('practice-link').hidden = !data.practice_url;
  if(run) data.records.forEach(row=>{row.pose_url=`/api/upload-runs/${encodeURIComponent(run)}/pose/${encodeURIComponent(row.shot_id)}`;});
  const label=data.model_label || 'Combined GRU';
  $('model-select').options[0].textContent=label;
  if(run)text('model-note','Model used for this saved run. Choose another model in upload setup to create a separate run.');
  heatReferencePeak=courtDensity(shotsForMap(data.records,0,true)).peak;
  const s=shootingSummary(data.records);
  const stats=[
    [s.attempts,'Total attempts',`${s.unknown} unknown outcomes`,'attempts'],
    [s.made,'Predicted makes',`${label} · saved results`,'made'],
    [s.missed,'Predicted misses',`${label} · saved results`,'missed'],
    [s.percentage==null?'—':`${s.percentage.toFixed(1)}%`,'Predicted shooting %',`${s.made} makes / ${s.resolved} resolved attempts`,'percentage']
  ];
  for(const [value,label,detail,kind] of stats){
    const box=document.createElement('div');box.className='stat';box.dataset.kind=kind;
    const l=document.createElement('span');l.className='stat-label';l.textContent=label;
    const n=document.createElement('b');n.textContent=value;
    const d=document.createElement('small');d.textContent=detail;box.append(l,n,d);$('summary').append(box);
  }
  text('stats-note','Whole-session saved predictions. Shooting % excludes unknown outcomes; this is not model accuracy.');
  text('coverage',`${data.summary.court_locations_available} / ${s.attempts} mapped`);
  text('coverage-note',`${data.summary.shooters_matched} shooters matched · ${data.summary.pose_feedback_available} pose feedback cards · ${data.summary.court_locations_available}/${s.attempts} court locations. ${data.coverage_breakdown?.added_visual_review_locations || 0} locations were added through recorded visual review; coverage is not automatic live accuracy.`);
  text('recording-name',data.source_name);
  text('count',`/ ${s.attempts}`);
  data.limitations.forEach(line=>{const li=document.createElement('li');li.textContent=line;$('limitations').append(li);});
  text('source',`Source: ${data.source_name} · SHA256 ${data.source_sha256}`);
  text('snapshot',`Saved combined results: ${data.snapshot_name} · ${data.snapshot_sha256}. Coverage counts above are not accuracy.`);
  if(data.media_available){video.src=data.media_url || '/media/review.mp4';$('play').disabled=!data.records.length;$('play-all').disabled=!data.records.length;}
  else{text('media-message','Playback copy missing. Run python -m app.recorded.prepare_media, then restart the app. Saved results remain viewable.');$('media-message').hidden=false;}
  renderFormTrends();
  choose(0);updateMap();
  if(!data.records.length){text('shot-title','No attempts detected');text('selection-label','No attempt selected');renderShots();}
  if(run){
    text('coverage-note',`${data.summary.shooters_matched} shooters matched · ${data.summary.pose_feedback_available} pose cards · ${data.summary.court_locations_available}/${s.attempts} locations. Coverage is not accuracy.`);
    window.CourtVisionDashboardLive?.recordedAvailable();
  }
  window.CourtVisionReview={data,choose};
  window.dispatchEvent(new Event('courtvision-review-ready'));
}
$('show-all').addEventListener('change',()=>updateMap());
video.addEventListener('seeked',updateMap);
document.addEventListener('DOMContentLoaded',()=>{
  start().catch(error=>{
    text('error',error.message);
    window.CourtVisionDashboardLive.recordedUnavailable();
  });
});
