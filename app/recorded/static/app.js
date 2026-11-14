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
const pages = {
  shooting: ['Shooting analysis', 'Watch the action. Review the outcome. Find your spots.'],
  pose: ['Pose consultant', 'Review the selected shooter’s saved form feedback.'],
  court: ['Court mapping', 'Explore recorded shot locations across the half-court.']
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
}
window.addEventListener('hashchange',navigate);
navigate();
function renderShots() {
  const scroll=$('shots').scrollTop;
  const focused=document.activeElement?.classList.contains('shot')?document.activeElement.dataset.index:null;
  $('shots').replaceChildren();
  const rows=filterShots(data.records,activeFilter);
  for(const {row,index} of rows){
    const b=document.createElement('button');b.className='shot';b.dataset.index=index;
    b.setAttribute('aria-pressed',String(index+1===number));b.classList.toggle('active',index+1===number);
    b.setAttribute('aria-label',`Shot ${index+1}, predicted ${row.shooting.outcome}, ${row.court.xy==null?'location unavailable':'location available'}`);
    const n=document.createElement('span');n.className='shot-number';n.textContent=String(index+1).padStart(2,'0');
    const main=document.createElement('span');main.className='shot-main';
    const name=document.createElement('b');name.textContent=`Shot ${index+1}`;
    const detail=document.createElement('small');detail.textContent=`${time(row.playback.start_seconds)}–${time(row.playback.end_seconds)} · ${row.court.xy==null?'Unmapped':'Located'}`;
    main.append(name,detail);
    const outcome=document.createElement('span');outcome.className=`outcome-pill ${row.shooting.outcome}`;
    outcome.textContent=`${row.shooting.outcome==='made'?'✓':row.shooting.outcome==='missed'?'×':'○'} ${row.shooting.outcome}`;
    b.append(n,main,outcome);b.onclick=()=>choose(index);$('shots').append(b);
  }
  $('shots').scrollTop=scroll;
  if(focused!=null) [...document.querySelectorAll('.shot')].find(b=>b.dataset.index===focused)?.focus({preventScroll:true});
  $('empty-shots').hidden=rows.length!==0;
  text('filter-status',`${rows.length} of ${data.records.length} shots · saved predictions${selected && activeFilter!=='all' && selected.shooting.outcome!==activeFilter?' · selected shot is outside this filter':''}`);
}
document.querySelectorAll('[data-filter]').forEach(button=>button.onclick=()=>{
  activeFilter=button.dataset.filter;
  document.querySelectorAll('[data-filter]').forEach(b=>b.setAttribute('aria-pressed',String(b===button)));
  if(data) renderShots();
});
const time = seconds => `${Math.floor(seconds/60)}:${String(Math.floor(seconds%60)).padStart(2,'0')}`;
const text = (id, value) => { $(id).textContent = value; };
function seek(seconds, play=false) {
  if (!data.media_available) return;
  const apply = () => { video.currentTime = Math.min(seconds, video.duration || seconds); if(play) video.play().catch(e=>text('playback-status',e.message)); };
  if(video.readyState >= 1) apply(); else video.addEventListener('loadedmetadata',apply,{once:true});
}
function choose(index, jump=true) {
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
  const identityLabel = {user_confirmed:'Confirmed by you',annotation_assisted:'Annotation-assisted match',assistant_visual_review:'Assistant visual review of saved footage'};
  text('identity',shooter.player ? `${identityLabel[shooter.identity_basis] || 'Estimated identity'}. ${shooter.release_frame==null?'Release unavailable.':`Release frame ${shooter.release_frame}.`}${shooter.track_id==null?' Court track not reliably linked.':''}` : (shooter.status==='not_processed'?'Shooter association has not been processed for this attempt.':'A reviewed player identity or reliable release association is unavailable.'));
  text('score',pose.consistency_score == null ? (pose.status==='not_processed'?'Not processed':'Score unavailable') : `${pose.consistency_score.toFixed(1)} / 100`);
  text('feedback',pose.feedback || 'No pose feedback available.');
  text('pose-reason',pose.reason?.includes('runner-up') ? 'The original pose extraction could not reliably separate the two players. Confirming identity does not repair that extraction.' : (pose.reason || 'Provisional pose reference; review with the recorded action.'));
  const available = court.xy != null;
  const reviewedPosition = court.position_basis==='reviewed_pre_release_estimate';
  const preRelease = court.position_basis==='pre_release_stable_estimate' || reviewedPosition;
  const independentRelease = court.position_basis==='release_with_incomplete_form_window';
  text('location-status', available ? (reviewedPosition?'Reviewed pre-release estimate':preRelease?'Estimated pre-release position':court.status==='mapped_extrapolated'?'Estimated · outside paint':'Estimated release position') : (court.status==='not_processed'?'Not processed':'Location withheld'));
  text('coordinates', available ? `u = ${court.xy[0].toFixed(3)}, v = ${court.xy[1].toFixed(3)}${court.status==='mapped_extrapolated'?' · extrapolated beyond calibrated paint':''}${preRelease?`. ${reviewedPosition?'Visually reviewed':'Stable'} position at frame ${court.position_frame}, ${court.evidence.seconds_before_release.toFixed(2)}s before release. Estimated floor contact; not measured.`:''}${reviewedPosition?' Recorded review assistance; not an automatic live recovery.':''}${independentRelease?'. Release match verified separately; the longer form window is incomplete.':''}` : (court.status==='not_processed'?'Court mapping has not been processed for this attempt.':'A reliable ground-contact position at release is unavailable.'));
  $('release').disabled = !data.media_available || playback.release_seconds == null;
  if(jump){video.pause();seek(playback.start_seconds);}
  text('playback-status',`Saved result for shot ${number} · not a live prediction.`);
  updateMap();
}
$('play').onclick = () => {followPlayback=false;seek(selected.playback.start_seconds,true);};
$('release').onclick = () => {followPlayback=false;video.pause();seek(selected.playback.release_seconds);};
$('play-all').onclick = () => {followPlayback=true;$('stop').checked=false;choose(0,false);seek(0,true);};
function updateMap() {
  if(!data) return;
  if(followPlayback){const elapsed=shotsAtTime(data.records,video.currentTime);const current=elapsed.length?elapsed.at(-1).index:0;if(current+1!==number){choose(current,false);return;}}
  const showAll=$('show-all').checked;
  const seen=shotsForMap(data.records,video.currentTime,showAll);
  const nextKey=JSON.stringify([showAll,number,seen.map(s=>[s.index,s.outcome])]);
  if(nextKey===mapKey) return;
  mapKey=nextKey;
  text('map-mode',showAll?'All saved outcomes':'Following playback');
  const located=seen.filter(s=>s.row.court.xy!=null);
  text('timeline-count',`${seen.length} attempts · ${located.length} located · ${seen.length-located.length} location unavailable`);
  $('timeline-dots').replaceChildren();$('timeline-history').replaceChildren();
  for(const item of seen){
    const {row,index,outcome,timeBasis}=item;
    const button=document.createElement('button');button.className='history-shot';
    const basis=row.court.position_basis==='reviewed_pre_release_estimate'?' · reviewed':row.court.position_basis==='pre_release_stable_estimate'?' · pre-release':'';
    button.textContent=`${index+1} · ${outcome}${row.court.xy==null?' · no location':basis}`;
    button.title=`Shot ${index+1}: ${timeBasis}. ${row.court.reason || ''}`;
    button.classList.toggle('active',index+1===number);button.setAttribute('aria-pressed',String(index+1===number));
    button.onclick=()=>choose(index);$('timeline-history').append(button);
    if(row.court.xy==null) continue;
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
}
video.addEventListener('timeupdate',()=>{
  if(!selected) return;
  updateMap();
  const p=selected.playback, inside=video.currentTime >= p.start_seconds-.05 && video.currentTime <= p.end_seconds+.05;
  text('playback-status',inside?`Reviewing shot ${number} · ${video.currentTime.toFixed(2)}s`:`Playback outside shot ${number}'s window. Cards still refer to selected shot ${number}.`);
  if($('stop').checked && !video.paused && video.currentTime >= p.end_seconds) video.pause();
});
video.addEventListener('error',()=>{text('media-message','The browser could not play the review copy. Check the server terminal and try Edge or Chrome.');$('media-message').hidden=false;});
async function start(){
  const response=await fetch('/api/review'); if(!response.ok) throw Error('Cannot load saved results. Check the server terminal.');
  data=await response.json();
  const s=shootingSummary(data.records);
  const stats=[
    [s.attempts,'Total attempts',`${s.unknown} unknown outcomes`,'attempts'],
    [s.made,'Predicted makes','Combined GRU · saved results','made'],
    [s.missed,'Predicted misses','Combined GRU · saved results','missed'],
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
  if(data.media_available){video.src='/media/review.mp4';$('play').disabled=false;$('play-all').disabled=false;}
  else{text('media-message','Playback copy missing. Run python -m app.recorded.prepare_media, then restart the app. Saved results remain viewable.');$('media-message').hidden=false;}
  choose(0);updateMap();
}
$('show-all').addEventListener('change',()=>updateMap());
video.addEventListener('seeked',updateMap);
start().catch(error=>{text('error',error.message);$('error').hidden=false;});
