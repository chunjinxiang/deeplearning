/* Reference profiles contain pose windows. Existing model weights never change. */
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
  function controls(){
    for(const id of ['enabled','profile','name','hand'])el(id).disabled=active;
    el('name').disabled=el('hand').disabled=active||!!el('profile').value;
    el('save').disabled=active||!view?.closed||saved||document.querySelectorAll('[data-form-reference]:checked').length<5;
  }
  function update(value){
    view=value;el('status').textContent=value?.status||'Live form feedback is off.';
    const checked=new Set([...document.querySelectorAll('[data-form-reference]:checked')].map(x=>x.value));
    el('rows').replaceChildren();
    for(const [index,row] of (value?.events||[]).entries()){
      const tr=document.createElement('tr');tr.dataset.eventId=row.event_id;
      const details=row.card ? [row.card.sentence,...Object.entries(row.card.phases||{}).map(([k,v])=>`${k}: ${Number(v).toFixed(0)}/100`)].join(' · ') : row.pose_reason||row.reason;
      const texts=[index+1,row.shooter?`${row.shooter} · estimated release ${row.release_seconds.toFixed(2)} s`: 'Unmatched',row.card?Number(row.card.score).toFixed(1):'—',details];
      for(const text of texts){const td=document.createElement('td');td.textContent=text;tr.append(td);}
      const td=document.createElement('td');
      if(row.eligible_reference&&value.closed){const input=document.createElement('input');input.type='checkbox';input.dataset.formReference='';input.value=row.event_id;input.checked=checked.has(String(row.event_id));input.disabled=saved;input.setAttribute('aria-label','Use shot '+row.event_id+' as a reference');input.onchange=controls;td.append(input);}
      else td.textContent=row.eligible_reference?'Review after Stop':'—';
      tr.append(td);el('rows').append(tr);
    }
    controls();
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
      return {enabled,source:sample?'sample':'camera',profile_id:el('profile').value,name:el('name').value.trim(),hand:el('hand').value};},
    busy(value){active=value;controls();},
    reset(data){token=data.token;saved=false;el('save-status').textContent='';update(data.feedback);},update
  };
  profiles().catch(error=>{el('save-status').textContent=error.message;});controls();
})(globalThis);
