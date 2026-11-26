/* Live form feedback panel: reference-profile enrolment, the per-shot history table and the latest posture cue.
   Reference profiles contain pose windows. Existing model weights never change. */
(function(root){
  if(typeof document==='undefined')return;
  const el=id=>document.getElementById('live-form-'+id);
  let token=null,view=null,active=false,saved=false;
  async function profiles(){
    const previous=el('profile').value;
    const response=await fetch('/api/live/profiles');if(!response.ok)throw Error('Could not load profiles.');
    const data=await response.json();el('profile').replaceChildren(new Option('New reference profile',''));
    for(const p of data.profiles)el('profile').append(new Option(`${p.name} · ${p.hand} · ${p.count} references${p.sample_only?' · sample only':''}`,p.id));
    el('profile').value=previous;
  }
  async function scorers(){
    // Disable a scorer whose frozen fit or mapping is missing on this machine; the default keeps working.
    const select=el('scorer');if(!select)return;
    const response=await fetch('/api/live/scorers');if(!response.ok)return;
    const data=await response.json();const notes=[];
    for(const s of data.scorers||[]){const option=[...(select.options||[])].find(o=>o.value===s.id);if(!option)continue;
      option.disabled=!s.available;option.title=s.message||'';if(!s.available)notes.push(s.message);}
    if(select.selectedOptions?.[0]?.disabled)select.value=data.default||'v1-upper';
    if(notes.length&&el('scorer-info'))el('scorer-info').textContent=notes.join(' ');
  }
  function controls(){
    for(const id of ['enabled','profile','name','hand','scorer','pose-only'])if(el(id))el(id).disabled=active;
    el('name').disabled=el('hand').disabled=active||!!el('profile').value;
    const selected=document.querySelectorAll('[data-form-reference]:checked').length;
    const minimum=view?.min_references||10,maximum=view?.max_references||20;
    const usable=view?.usable_references??(view?.events||[]).filter(row=>row.eligible_reference).length;
    el('count').hidden=!view?.enabled||!!view?.profile;
    el('count').textContent=`${usable} usable / ${minimum} needed · ${selected} selected${active?' · Review after Stop':` · Select ${minimum}–${maximum} separate shots`}`;
    el('save').disabled=active||!view?.closed||!!view?.profile||saved||selected<minimum||selected>maximum;
  }
  function update(value){
    view=value;el('status').textContent=value?.status||'Live form feedback is off.';
    el('model').textContent=value?.enabled?`${value.model_label||'Accurate'}, ${value.pose_imgsz||1280} px · Form scorer: ${value.scorer_label||'V1 upper - deep, default'} · Consistency with your reference motion, not a make probability.`:'';
    el('environment').textContent=value?.environment_warning||'';
    el('environment-panel').hidden=!value?.environment_warning;
    const checked=new Set([...document.querySelectorAll('[data-form-reference]:checked')].map(x=>x.value));
    el('rows').replaceChildren();
    for(const [index,row] of (value?.events||[]).entries()){
      const tr=document.createElement('tr');tr.dataset.eventId=row.event_id;
      const texts=[index+1,row.shooter?`${row.shooter} · ${row.pose_only?'pose-only estimate':'estimated release'} ${row.release_seconds.toFixed(2)} s`: 'Unmatched',row.card?`${Number(row.card.score).toFixed(0)}/100`:'—'];
      for(const text of texts){const td=document.createElement('td');td.textContent=text;tr.append(td);}
      const details=document.createElement('td');
      if(row.card){
        const sentence=document.createElement('div');sentence.textContent=row.card.sentence;details.append(sentence);
        if(row.scorer_label){const by=document.createElement('div');by.className='small';by.textContent=`Scored by: ${row.scorer_label}`;details.append(by);}
        const phases=document.createElement('div');phases.className='small';
        phases.textContent=Object.entries(row.card.phases||{}).map(([k,v])=>`${k}: ${Number(v).toFixed(0)}/100`).join(' · ');details.append(phases);
        if(row.card.top?.name){const joint=document.createElement('div');joint.className='small';
          joint.textContent=`Largest joint difference: ${row.card.top.name} · ${row.card.top.phase}`;details.append(joint);}
      }else if(row.reason_category&&row.reason_category!=='other'){
        const what=document.createElement('div');what.textContent=`${row.reason_category[0].toUpperCase()}${row.reason_category.slice(1)}: ${row.hint}`;details.append(what);
        const raw=document.createElement('div');raw.className='small';raw.textContent=row.pose_reason||row.reason;details.append(raw);
      }else details.textContent=row.pose_reason||row.reason;
      tr.append(details);
      const td=document.createElement('td');
      if(row.eligible_reference&&value.closed){const input=document.createElement('input');input.type='checkbox';input.dataset.formReference='';input.value=row.event_id;input.checked=checked.has(String(row.event_id));input.disabled=saved;input.setAttribute('aria-label','Use shot '+row.event_id+' as a reference');input.onchange=controls;td.append(input);}
      else td.textContent=row.eligible_reference?'Review after Stop':'—';
      tr.append(td);el('rows').append(tr);
    }
    renderLatest(value);
    controls();
  }
  function renderLatest(value){
    // Prominent card for the most recent posture cue; the table above keeps the full history.
    const latest=el('latest'),cues=root.CourtVisionFormCues;if(!latest||!cues)return;
    const rows=value?.events||[],scored=[...rows].reverse().find(row=>row.card);
    if(!value?.enabled){cues.renderCueCard(latest,{empty:'Posture feedback is off. Before Start, tick “Match shots and enable pose feedback”, choose a saved reference profile (or enrol 10 shots), then select the shooter.'});return;}
    if(scored){
      const index=rows.indexOf(scored)+1;
      cues.renderCueCard(latest,{title:`Shot ${index} · consistency ${Number(scored.card.score).toFixed(0)}/100`,
        sentence:scored.card.sentence,phases:scored.card.phases,top:scored.card.top});return;
    }
    const recent=rows.at(-1),usable=value.usable_references??rows.filter(row=>row.eligible_reference).length;
    cues.renderCueCard(latest,{empty:recent?`Shot ${rows.length}: no posture feedback yet. ${recent.hint||recent.pose_reason||recent.reason||''}`.trim():
      value.profile?'Waiting for the first matched shot from the selected shooter…':
      `Recording reference shots: ${usable} of ${value.min_references||10} usable so far. Cues start once a reviewed profile is saved and used.`});
  }
  el('profile').onchange=controls;
  el('save').onclick=async()=>{
    el('save').disabled=true;
    try{
      const ids=[...document.querySelectorAll('[data-form-reference]:checked')].map(x=>Number(x.value));
      const response=await fetch('/api/live/profile',{method:'POST',headers:{'X-Session':token,'Content-Type':'application/json'},body:JSON.stringify(ids)});
      const data=await response.json();if(!response.ok)throw Error(data.error||'Profile could not be saved.');
      saved=true;await profiles();el('profile').value=data.id;update(view);
      el('save-status').textContent=`Saved ${data.name} with ${data.count} references. Start a new session to get feedback against this profile.`;
    }catch(error){el('save-status').textContent=error.message;controls();}
  };
  root.CourtVisionLiveForm={
    options(sample){const enabled=el('enabled').checked;
      if(enabled&&!el('profile').value&&(!el('name').value.trim()||!el('hand').value))throw Error('Enter the player name and shooting hand, or select a saved profile.');
      return {enabled,source:sample?'sample':'camera',profile_id:el('profile').value,name:el('name').value.trim(),hand:el('hand').value,
              scorer:el('scorer')?.value||'v1-upper',...(el('pose-only')?.checked?{pose_only_fallback:true}:{})};},
    busy(value){active=value;controls();},
    reset(data){token=data.token;saved=false;el('save-status').textContent='';update(data.feedback);},update
  };
  profiles().catch(error=>{el('save-status').textContent=error.message;});scorers().catch(()=>{});controls();renderLatest(null);
})(globalThis);
