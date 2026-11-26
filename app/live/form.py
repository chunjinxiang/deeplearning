"""Live shot/selected-person association and existing frozen form feedback.

Outcomes are never modified. Profiles store reviewed references, not fitted weights.
"""
from collections import deque
from pathlib import Path
import hashlib,json,re,uuid
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
MIN_REFERENCES=10
MAX_REFERENCES=20


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ReferenceStore:
    def __init__(self,folder=None):self.folder=Path(folder or ROOT/'outputs/live_form_profiles_v1')
    def path(self,key):
        if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',key):raise ValueError('Invalid profile identifier.')
        return self.folder/key
    def list(self):
        if not self.folder.exists():return []
        items=[]
        for p in sorted(self.folder.glob('*.json')):
            info=json.loads(p.read_text(encoding='utf-8'))
            items.append({k:info[k] for k in ['id','name','hand','count','sample_only']})
        return items
    def load(self,key,source):
        p=self.path(key);info=json.loads(p.with_suffix('.json').read_text(encoding='utf-8'))
        if info['sample_only'] and source!='sample':raise ValueError('This profile belongs to the practice sample. Enrol your own camera profile.')
        if sha(p.with_suffix('.npz'))!=info['sha256']:raise ValueError(f'{p.with_suffix(".npz").name}: reference checksum mismatch; restore the matching JSON/NPZ pair from the original profile.')
        with np.load(p.with_suffix('.npz'),allow_pickle=False) as z:refs=z['references'].astype(float)
        if refs.ndim!=4 or refs.shape[1:]!=(48,17,3) or not MIN_REFERENCES<=len(refs)<=MAX_REFERENCES or not np.isfinite(refs).all():
            raise ValueError(f'{p.name}: profile needs 10–20 complete usable reference shots; record a new profile. Existing files are unchanged.')
        return info,refs
    def save(self,name,hand,windows,provenance,sample_only=False,key=None):
        if hand not in ['left','right'] or not isinstance(name,str) or not 1<=len(name.strip())<=60:raise ValueError('Enter a profile name and shooting hand.')
        refs=np.asarray(windows,float)
        if refs.ndim!=4 or refs.shape[1:]!=(48,17,3) or not MIN_REFERENCES<=len(refs)<=MAX_REFERENCES or not np.isfinite(refs).all():raise ValueError('Choose 10–20 usable reference shots.')
        key=key or 'profile_'+uuid.uuid4().hex
        p=self.path(key);self.folder.mkdir(parents=True,exist_ok=True)
        if p.with_suffix('.json').exists() or p.with_suffix('.npz').exists():raise ValueError('A saved profile is immutable; choose a new profile.')
        with p.with_suffix('.npz').open('xb') as stream:np.savez_compressed(stream,references=refs)
        info=dict(id=key,name=name.strip(),hand=hand,count=len(refs),sample_only=sample_only,
                  sha256=sha(p.with_suffix('.npz')),provenance=provenance,
                  note='User-reviewed reference motion, not a correctness label. No model fitting.')
        p.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
        return info


# The frozen form scorers a user can choose (pose_03 section 4: V1 upper is the default; V1 upper + A is the Deep option; A is the classical
# scorer). Each uses its own frozen fit and its own frozen 0-100 mapping; the pose model (stock Accurate at 1280 px) and the reference windows
# are the same for all three, so one profile works with every scorer. B2 stays for identity only.
SCORERS={'v1-upper':'V1 upper - deep, default','deep':'V1 upper + A - fusion','upper':'A - classical upper body'}
DEFAULT_SCORER='v1-upper'
SCORER_FILES={'v1-upper':('outputs/pose/models/frozen/v1-upper.pkl','data/pose/score_calibration_v1-upper.json'),
              'deep':('outputs/pose/models/frozen/v1-upper-plus-a.pkl','data/pose/score_calibration_fusion.json'),
              'upper':('outputs/pose/models/upper_final_a.pkl','data/pose/score_calibration_upper.json')}


def form_assets():
    return json.loads((ROOT/'app/live/form_assets.json').read_text())


def required_assets(scorer):
    """{file: sha256} a scorer needs: the shared assets (identity, legs, freeze record) plus its own fit and mapping."""
    assets=form_assets();own=set(SCORER_FILES[scorer]);others={f for files in SCORER_FILES.values() for f in files}-own
    return {name:expected for name,expected in assets.items() if name not in others}


def asset_problem(scorer):
    """None if every file the scorer needs is present and unchanged, otherwise a plain message."""
    for name,expected in required_assets(scorer).items():
        if not (ROOT/name).is_file():
            return (f'Missing frozen form asset: {name}. Extract the matching model assets into the project root.' if scorer==DEFAULT_SCORER else
                    f'{SCORERS[scorer]} is unavailable on this machine: missing {name}. {SCORERS[DEFAULT_SCORER]} still works.')
        if sha(ROOT/name)!=expected:
            return f'Changed frozen form asset: {name}. Check for a mixed asset version or JSON line-ending conversion; restore the exact frozen file. Do not edit its checksum.'
    return None


def scorer_status():
    """[{id, label, available, message}] for the scorer selects in live and upload mode."""
    out=[]
    for key,label in SCORERS.items():
        problem=asset_problem(key)
        out.append(dict(id=key,label=label,available=problem is None,message=problem or ''))
    return out


class FrozenFormRuntime:
    def __init__(self,device='cpu',scorer=DEFAULT_SCORER):
        if scorer not in SCORERS:raise ValueError('Choose a form scorer: '+', '.join(SCORERS.values())+'.')
        self.scorer,self.scorer_label=scorer,SCORERS[scorer]
        # Explicit existing files: never call any fit/rebuild/download fallback.
        problem=asset_problem(scorer)
        if problem:raise ValueError(problem)
        from app.pose.engine import frozen_scorer
        from courtvision.pose import live,deploy
        import pickle
        self.live=live
        if scorer=='upper':
            # The pose app's own A logic (app.pose.engine.Engine.build_scorer); its file was checked above, so it is never rebuilt.
            self.model,self.calibration=live.final_part('a'),live.load_score_calibration(live.UPPER_CALIBRATION_JSON)
        else:
            self.model,self.calibration=frozen_scorer(scorer,device=device)
        if self.model is None or self.calibration is None:raise ValueError(f'Frozen {self.scorer_label} scorer is unavailable.')
        with deploy.tensors_on(device):
            with (ROOT/'outputs/pose/models/b2_final.pkl').open('rb') as f:self.identity=pickle.load(f)
            with (ROOT/'outputs/pose/models/upper_final_lower.pkl').open('rb') as f:self.legs=pickle.load(f)
    def build(self,references):
        scorer=self.live.FormScorer(np.asarray(references),b2=self.model,calibration=self.calibration,
                                    legs=self.legs,identity=self.identity)
        if not np.isfinite(scorer.divisor) or scorer.divisor<=0 or not np.isfinite(scorer.typical_distance) or scorer.typical_distance<=0:
            raise ValueError('Reference shots do not have usable motion variation.')
        if not np.all(np.isfinite(scorer.loo_phases)) or np.any(np.median(scorer.loo_phases,axis=0)<=0):
            raise ValueError('Reference phase distances are degenerate; record distinct complete actions.')
        return scorer


POSE_ONLY_LABEL='pose-only estimate'
POSE_ONLY_RULE=('Optional, off by default. When the ball-to-hand chain fails, a shot is scored only if exactly one plausible person is in '
                'frame for the whole -1.0/+0.3 s window around release, that person is the selected shooter, and their pose shows a release '
                '(live_assoc.pose_release_in_window, real frame rate) inside the shot window. Scored only; never an enrolment reference.')


def one_person_in_view(history,segment,at):
    """True if every frame from 1.0 s before to 0.3 s after ``at`` has the selected shooter ``segment`` with a pose and exactly one person
    in view (``people``, counted by the pose preview). Frames recorded without a count never pass."""
    span=[r for r in history if at-1-1e-6<=r['time']<=at+.3+1e-6]
    return bool(span) and all(r['selection']==segment and r['raw'] is not None and r.get('people')==1 for r in span)


def sequence_for_event(history,event,positions,hand,fallback=False):
    """Release estimate + same-selection coverage + tracked ball near the shooting wrist.

    These association checks do not classify the outcome or move the release to fit a label. With ``fallback`` (the optional one-person
    switch, off by default), a shot whose ball-to-hand chain failed is matched as a "pose-only estimate" when ``one_person_in_view`` holds
    for the one selection that showed a release (POSE_ONLY_RULE); without it, nothing below changes.
    """
    from courtvision.pose import live,live_assoc
    start,end=event['start_seconds'],event['end_seconds']
    rows=[r for r in history if start-2<=r['time']<=end+.4]
    segments=sorted({r['selection'] for r in rows if r['selection'] is not None})
    matches=[];reasons=[];evidence_by_segment={};chain_failed=[]
    for segment in segments:
        group=[r for r in rows if r['selection']==segment and r['raw'] is not None]
        if len(group)<5:continue
        times=np.array([r['time'] for r in group]);raw=np.array([r['raw'] for r in group],float)
        # Release frame numbers from the stream's real frame rate, not an assumed 30 fps (live_assoc).
        at,why=live_assoc.pose_release_in_window(times,raw,start,end,hand)
        if at is None:reasons.append(why);continue
        wrist=9 if hand=='left' else 10
        if any('boxes' in row for row in group):
            from .matching import release_chain
            evidence=release_chain(group,positions,at,hand)
            if not evidence['ok']:reasons.append(evidence['reason']);chain_failed.append((segment,at,group,evidence['reason']));continue
            contacts=evidence['contact_ticks'];evidence_by_segment[segment]=evidence
            matches.append((segment,at,group,contacts))
        else:
            contacts=[]
            for r in group:
                if abs(r['time']-at)>.25:continue
                p=np.asarray(r['raw']);shoulder=p[[5,6],:2].mean(axis=0);hip=p[[11,12],:2].mean(axis=0)
                torso=float(np.linalg.norm(shoulder-hip))
                if torso<=1 or min(p[wrist,2],p[5,2],p[6,2],p[11,2],p[12,2])<.3:continue
                nearby=[(abs(t/30-r['time']),x,y,t) for t,x,y in positions if abs(t/30-r['time'])<=.08]
                if not nearby:continue
                _,x,y,t=min(nearby)
                if np.linalg.norm(p[wrist,:2]-[x,y])<=.8*torso:contacts.append(int(t))
            if len(set(contacts))<2:
                reasons.append('Tracked ball was not observed near the selected shooting hand.')
                chain_failed.append((segment,at,group,'Tracked ball was not observed near the selected shooting hand.'));continue
            matches.append((segment,at,group,sorted(set(contacts))))
    pose_only=None
    if fallback and not matches and len(chain_failed)==1 and one_person_in_view(history,chain_failed[0][0],chain_failed[0][1]):
        segment,at,group,why=chain_failed[0]
        matches=[(segment,at,group,[])];pose_only=why
    if len(matches)!=1:
        return dict(status='unmatched',reason=('More than one selection matches this shot.' if len(matches)>1 else
                    reasons[0] if reasons else 'No selected person with usable release evidence.'),window=None)
    segment,at,group,contacts=matches[0]
    info=dict(status='associated_estimate',selection_id=segment,release_seconds=at,contact_ticks=contacts,
              reason='Selected-person release estimate supported by tracked ball near the shooting hand.',window=None)
    if pose_only is not None:
        info.update(pose_only=True,match_basis='pose_only',label=POSE_ONLY_LABEL,
                    reason=f'Pose-only estimate: the ball-to-hand chain failed ({pose_only}); only the selected shooter was in view.')
    if segment in evidence_by_segment:
        info.update({k:v for k,v in evidence_by_segment[segment].items() if k!='ok'})
    # Keep the exact selection across the full training window. No filling across lost tracks/pauses.
    full=[r for r in history if at-1.05<=r['time']<=at+.35]
    if not full or full[0]['time']>at-1+1e-6 or full[-1]['time']<at+.3-1e-6:
        return dict(info,pose_reason='The full 1.0 s before / 0.3 s after release was not recorded.')
    if any(r['selection']!=segment or r['raw'] is None for r in full) or max(np.diff([r['time'] for r in full]),default=1)>.20+1e-6:
        return dict(info,pose_reason='Selection changed, pose disappeared, or frames were too sparse across the action.')
    times=np.array([r['time'] for r in full]);raw=np.array([r['raw'] for r in full],float)
    # Browser mediaTime is rounded to microseconds. Snap only already-validated
    # boundary equality so the shared interpolator does not produce a NaN endpoint.
    times[0]=min(times[0],at-1);times[-1]=max(times[-1],at+.3)
    window,why=live.shot_window(times,raw,at,hand)
    if window is None or not np.isfinite(window).all():return dict(info,pose_reason=why or 'Incomplete normalised pose window.')
    # normalise_2d mirrors left-hand shots and swaps joint indices to right-handed.
    core=[5,6,8,10,11,12]
    if np.mean(np.all(window[:,core,2]>=.3,axis=1))<.9:return dict(info,pose_reason='Too few confident upper-body and hip observations.')
    return dict(info,window=window,pose_reason='')


def explain(result):
    """Adds ``reason_category`` and a short ``hint`` for a rejected shot: selection lost, not enough pose coverage, release not found, or
    not enough ball-to-hand evidence. The original ``reason``/``pose_reason`` texts stay for compatibility."""
    from courtvision.pose import live_assoc
    raw=result.get('pose_reason') if result.get('status')=='associated_estimate' else result.get('reason')
    if result.get('card') is not None or not raw or raw.startswith('Usable reference candidate'):
        result.update(reason_category=None,hint=None);return result
    category,hint=live_assoc.reason_category(raw)
    result.update(reason_category=category,hint=hint)
    return result


class LiveFormFeedback:
    def __init__(self,enabled=False,name='Selected player',hand='right',runtime=None,profile=None,references=None,error=None,session_id=None,environment_warning=None,scorer=None,
                 pose_only_fallback=False):
        self.enabled=enabled;self.name=name;self.hand=hand;self.runtime=runtime;self.profile=profile;self.error=error
        self.pose_only_fallback=bool(pose_only_fallback)     # optional one-person fallback, off by default
        self.scorer_key=getattr(runtime,'scorer',None) or scorer or DEFAULT_SCORER;self.scorer_label=SCORERS.get(self.scorer_key,self.scorer_key)
        self.saved_profile=None
        self.environment_warning=environment_warning
        self.session_id=session_id;self.history=deque();self.cache={};self.windows={};self.current=[]
        self.scorer=runtime.build(references) if runtime is not None and references is not None else None
    def record(self,seconds,pose,boxes=None):
        if not self.enabled:return
        self.history.append(dict(time=float(seconds),selection=pose.selection_id if pose.selected is not None and pose.raw_keypoints is not None else None,
                                 raw=pose.raw_keypoints,boxes=list(boxes or []),box=pose.selected))
        if self.pose_only_fallback:self.history[-1]['people']=getattr(pose,'person_count',None)
        while self.history and self.history[0]['time']<seconds-30:self.history.popleft()
    def snapshot(self,events,raw_events=(),closed=False):
        if not self.enabled:return dict(enabled=False,events=[],status='Live form feedback is off.')
        raw_by_id={e['event_id']:e for e in raw_events};active=[]
        for event in events:
            key=(event['id'],event['start_seconds'],event['end_seconds'])
            if key not in self.cache:
                result=sequence_for_event(self.history,event,raw_by_id.get(event['id'],{}).get('positions',[]),self.hand,fallback=self.pose_only_fallback)
                window=result.pop('window');result.update(event_id=event['id'],start_seconds=event['start_seconds'],
                    shooter=self.name if result['status']=='associated_estimate' else None,profile_id=self.profile['id'] if self.profile else None,
                    eligible_reference=window is not None and self.profile is None and self.runtime is not None and not result.get('pose_only'),card=None)
                if window is not None:
                    self.windows[key]=window
                    if self.scorer is not None:
                        try:
                            card=self.scorer.score(window);card.pop('map',None)
                            # Refuse non-finite numbers before returning browser JSON.
                            card=json.loads(json.dumps(card,allow_nan=False));result['card']=card
                            result.update(scorer=self.scorer_key,scorer_label=self.scorer_label)
                        except Exception as exc:result['pose_reason']='Frozen form scoring unavailable: '+str(exc)
                    elif result.get('pose_only'):result['pose_reason']=self.error or 'Pose-only estimate: scored against a saved profile only; never used as a reference shot.'
                    else:result['pose_reason']=self.error or 'Usable reference candidate. After Stop, review and select this shot to build your profile; it is not scored against itself.'
                explain(result)
                self.cache[key]=result
            active.append(self.cache[key])
        self.current=active
        return dict(enabled=True,model=f'Frozen {self.scorer_label} + existing phase/joint feedback',profile=self.profile,
                    scorer=self.scorer_key,scorer_label=self.scorer_label,**({'pose_only_fallback':True,'pose_only_rule':POSE_ONLY_RULE} if self.pose_only_fallback else {}),
                    name=self.name,hand=self.hand,events=active,closed=closed,
                    min_references=MIN_REFERENCES,max_references=MAX_REFERENCES,
                    usable_references=sum(bool(row['eligible_reference']) for row in active),
                    environment_warning=self.environment_warning,model_label='Accurate',pose_imgsz=1280,
                    status=self.error or ('Consistency against '+self.profile['name'] if self.profile else 'Reference enrolment: Stop, review at least 10 usable shots, then save a profile.'))
    def save_profile(self,store,event_ids):
        if self.saved_profile is not None:raise ValueError('This enrolment was already saved. Start a new session.')
        if self.profile is not None:raise ValueError('Choose New reference profile before recording enrolment shots.')
        if not isinstance(event_ids,list) or any(type(i) is not int for i in event_ids) or len(set(event_ids))!=len(event_ids):raise ValueError('Choose distinct reference shots.')
        if not MIN_REFERENCES<=len(event_ids)<=MAX_REFERENCES:raise ValueError('Choose 10–20 usable reference shots.')
        rows={r['event_id']:r for r in self.current};windows=[];release_times=[]
        for i in event_ids:
            if i not in rows or not rows[i]['eligible_reference']:raise ValueError('A selected shot is no longer eligible.')
            matches=[w for key,w in self.windows.items() if key[0]==i and key[1]==rows[i]['start_seconds']]
            if len(matches)!=1:raise ValueError('Reference event was revised; review the final shot list.')
            at=rows[i]['release_seconds']
            if any(abs(at-other)<1.3 for other in release_times):raise ValueError('Reference windows overlap; choose separate shooting actions.')
            release_times.append(at);windows.append(matches[0])
        # Building only computes reference distances; fitted model parameters are untouched.
        if self.runtime is None:raise ValueError(self.error or 'Frozen form scorer unavailable.')
        self.runtime.build(windows)
        info=store.save(self.name,self.hand,windows,{'session_id':self.session_id,'event_ids':event_ids,
            'review':'User selected these final, matched shot windows after Stop.','detector_imgsz':1280})
        self.saved_profile=info
        return info
