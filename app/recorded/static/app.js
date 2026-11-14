const $ = id => document.getElementById(id);
const video = $('video');
let data, selected, number, followPlayback=false;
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
  const {shooting, shooter, pose, court, playback} = selected;
  document.querySelectorAll('.shot').forEach((b,i)=>{b.classList.toggle('active',i===index);b.setAttribute('aria-pressed',String(i===index));});
  text('shot-title',`Shot ${number} · Recorded attempt`);
  text('window',`${time(playback.start_seconds)}–${time(playback.end_seconds)}`);
  text('outcome',shooting.outcome.charAt(0).toUpperCase()+shooting.outcome.slice(1));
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
  $('dot').setAttribute('visibility',available?'visible':'hidden');
  if(available){const [x,y]=paintToCourt(court.xy);$('dot').setAttribute('cx',x);$('dot').setAttribute('cy',y);}
  $('release').disabled = !data.media_available || playback.release_seconds == null;
  if(jump){video.pause();seek(playback.start_seconds);}
  text('playback-status',`Cards refer to shot ${number}.`);
}
$('play').onclick = () => {followPlayback=false;seek(selected.playback.start_seconds,true);};
$('release').onclick = () => {followPlayback=false;video.pause();seek(selected.playback.release_seconds);};
$('play-all').onclick = () => {followPlayback=true;$('stop').checked=false;choose(0,false);seek(0,true);};
function updateMap() {
  if(!data) return;
  const seen=shotsAtTime(data.records,video.currentTime);
  const located=seen.filter(s=>s.row.court.xy!=null);
  text('timeline-count',`${seen.length} attempts · ${located.length} located · ${seen.length-located.length} location unavailable`);
  $('timeline-dots').replaceChildren();$('timeline-history').replaceChildren();
  for(const item of seen){
    const {row,index,outcome,timeBasis}=item;
    const button=document.createElement('button');button.className='history-shot';
    const basis=row.court.position_basis==='reviewed_pre_release_estimate'?' · reviewed':row.court.position_basis==='pre_release_stable_estimate'?' · pre-release':'';
    button.textContent=`${index+1} · ${outcome}${row.court.xy==null?' · no location':basis}`;
    button.title=`Shot ${index+1}: ${timeBasis}. ${row.court.reason || ''}`;
    button.onclick=()=>choose(index);$('timeline-history').append(button);
    if(row.court.xy==null) continue;
    const ns='http://www.w3.org/2000/svg';
    const group=document.createElementNS(ns,'g');
    const [x,y]=paintToCourt(row.court.xy);
    group.setAttribute('transform',`translate(${x},${y})`);
    group.setAttribute('role','button');group.setAttribute('tabindex','0');
    group.setAttribute('aria-label',`Shot ${index+1}: ${outcome}`);
    const dot=document.createElementNS(ns,'circle');dot.setAttribute('r','12');
    dot.setAttribute('fill',outcome==='made'?'#117c63':outcome==='missed'?'#bc5c22':'#687b88');
    dot.setAttribute('stroke','white');dot.setAttribute('stroke-width','1.5');
    const label=document.createElementNS(ns,'text');label.setAttribute('text-anchor','middle');label.setAttribute('dy','4');
    label.setAttribute('class','dot-label');label.textContent=index+1;
    const title=document.createElementNS(ns,'title');title.textContent=`Shot ${index+1}: ${outcome}${basis} (${row.court.status})`;
    group.append(dot,label,title);group.onclick=()=>choose(index);
    group.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();choose(index);}};
    $('timeline-dots').append(group);
  }
  if(followPlayback){const current=seen.length?seen.at(-1).index:0;if(current+1!==number)choose(current,false);}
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
  data=await response.json(); const s=data.summary;
  for(const [value,label] of [[s.attempts,'Saved shooting predictions'],[s.shooters_matched,'Shooters matched'],[s.pose_feedback_available,'Pose feedback cards'],[s.court_locations_available,'Court locations']]){
    const box=document.createElement('div');box.className='stat';const n=document.createElement('b');n.textContent=value;const l=document.createElement('span');l.textContent=label;box.append(n,l);$('summary').append(box);
  }
  if(data.coverage_breakdown?.added_visual_review_locations){
    const note=document.createElement('p');
    note.textContent=`Court locations include ${data.coverage_breakdown.added_visual_review_locations} added through recorded visual review. This count is not automatic live performance.`;
    $('summary').append(note);
  }
  text('count',s.attempts);
  data.records.forEach((row,i)=>{const b=document.createElement('button');b.className='shot';b.textContent=`Shot ${i+1}`;const outcome=document.createElement('strong');outcome.textContent=row.shooting.outcome;const note=document.createElement('small');note.textContent=row.pose.status==='not_processed'?'Shooting only':'Pose + court reviewed';b.append(outcome,note);b.onclick=()=>choose(i);$('shots').append(b);});
  data.limitations.forEach(line=>{const li=document.createElement('li');li.textContent=line;$('limitations').append(li);});
  text('source',`Source: ${data.source_name} · SHA256 ${data.source_sha256}`);
  text('snapshot',`Saved combined results: ${data.snapshot_name} · ${data.snapshot_sha256}. Coverage counts above are not accuracy.`);
  if(data.media_available){video.src='/media/review.mp4';$('play').disabled=false;$('play-all').disabled=false;}
  else{text('media-message','Playback copy missing. Run python -m app.recorded.prepare_media, then restart the app. Saved results remain viewable.');$('media-message').hidden=false;}
  choose(0);updateMap();
}
start().catch(error=>{text('error',error.message);$('error').hidden=false;});
