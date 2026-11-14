const $ = id => document.getElementById(id);
const video = $('video');
let data, selected, number;
const time = seconds => `${Math.floor(seconds/60)}:${String(Math.floor(seconds%60)).padStart(2,'0')}`;
const text = (id, value) => { $(id).textContent = value; };
function seek(seconds, play=false) {
  if (!data.media_available) return;
  const apply = () => { video.currentTime = Math.min(seconds, video.duration || seconds); if(play) video.play().catch(e=>text('playback-status',e.message)); };
  if(video.readyState >= 1) apply(); else video.addEventListener('loadedmetadata',apply,{once:true});
}
function choose(index, jump=true) {
  selected = data.records[index]; number = index+1;
  const {shooting, shooter, pose, court, playback} = selected;
  document.querySelectorAll('.shot').forEach((b,i)=>{b.classList.toggle('active',i===index);b.setAttribute('aria-pressed',String(i===index));});
  text('shot-title',`Shot ${number} · Recorded attempt`);
  text('window',`${time(playback.start_seconds)}–${time(playback.end_seconds)}`);
  text('outcome',shooting.outcome.charAt(0).toUpperCase()+shooting.outcome.slice(1));
  text('decision',`Saved decision at ${playback.decision_seconds.toFixed(2)}s. No calibrated probability is available.`);
  text('shooter',shooter.player ? `${shooter.player} shirt` : 'Not processed');
  const identityLabel = {user_confirmed:'Confirmed by you',annotation_assisted:'Annotation-assisted match'};
  text('identity',shooter.player ? `${identityLabel[shooter.identity_basis] || 'Estimated identity'}. Release frame ${shooter.release_frame}.` : 'Shooter association has not been processed for this attempt.');
  text('score',pose.consistency_score == null ? (pose.status==='not_processed'?'Not processed':'Score unavailable') : `${pose.consistency_score.toFixed(1)} / 100`);
  text('feedback',pose.feedback || 'No pose feedback available.');
  text('pose-reason',pose.reason?.includes('runner-up') ? 'The original pose extraction could not reliably separate the two players. Confirming identity does not repair that extraction.' : (pose.reason || 'Provisional pose reference; review with the recorded action.'));
  const available = court.xy != null;
  text('location-status', available ? (court.status==='mapped_extrapolated'?'Estimated · outside paint':'Estimated release position') : (court.status==='not_processed'?'Not processed':'Location withheld'));
  text('coordinates', available ? `u = ${court.xy[0].toFixed(3)}, v = ${court.xy[1].toFixed(3)}${court.status==='mapped_extrapolated'?' · extrapolated beyond calibrated paint':''}` : (court.status==='not_processed'?'Court mapping has not been processed for this attempt.':'A reliable ground-contact position at release is unavailable.'));
  $('dot').setAttribute('visibility',available?'visible':'hidden');
  if(available){$('dot').setAttribute('cx',65+190*court.xy[0]);$('dot').setAttribute('cy',30+150*court.xy[1]);}
  $('release').disabled = !data.media_available || playback.release_seconds == null;
  if(jump){video.pause();seek(playback.start_seconds);}
  text('playback-status',`Cards refer to shot ${number}.`);
}
$('play').onclick = () => seek(selected.playback.start_seconds,true);
$('release').onclick = () => {video.pause();seek(selected.playback.release_seconds);};
video.addEventListener('timeupdate',()=>{
  if(!selected) return;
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
  text('count',s.attempts);
  data.records.forEach((row,i)=>{const b=document.createElement('button');b.className='shot';b.textContent=`Shot ${i+1}`;const outcome=document.createElement('strong');outcome.textContent=row.shooting.outcome;const note=document.createElement('small');note.textContent=row.pose.status==='not_processed'?'Shooting only':'Pose + court reviewed';b.append(outcome,note);b.onclick=()=>choose(i);$('shots').append(b);});
  data.limitations.forEach(line=>{const li=document.createElement('li');li.textContent=line;$('limitations').append(li);});
  text('source',`Source: ${data.source_name} · SHA256 ${data.source_sha256}`);
  text('snapshot',`Saved combined results: ${data.snapshot_sha256}. Coverage counts above are not accuracy.`);
  if(data.media_available){video.src='/media/review.mp4';$('play').disabled=false;}
  else{text('media-message','Playback copy missing. Run python -m app.recorded.prepare_media, then restart the app. Saved results remain viewable.');$('media-message').hidden=false;}
  choose(0);
}
start().catch(error=>{text('error',error.message);$('error').hidden=false;});
