const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
function setup(){
  class Element{constructor(tag){this.tag=tag;this.children=[];this.dataset={};this.value='';this.checked=false;this.disabled=false;this.hidden=false;this.textContent='';}
    append(...items){this.children.push(...items);}replaceChildren(...items){this.children=items;}setAttribute(){}
  }
  const ids=['profile','enabled','name','hand','save','count','status','model','environment','environment-panel','rows','save-status','scorer','scorer-info','pose-only'];
  const elements=Object.fromEntries(ids.map(id=>['live-form-'+id,new Element(id)]));
  const document={getElementById:id=>elements[id],createElement:tag=>new Element(tag),querySelectorAll(){
    const found=[];function walk(e){if('formReference' in e.dataset&&e.checked)found.push(e);for(const c of e.children)walk(c);}walk(elements['live-form-rows']);return found;
  }};
  const context={document,Option:class extends Element{constructor(text,value){super('option');this.textContent=text;this.value=value;}},fetch:async()=>({ok:true,json:async()=>({profiles:[]})})};
  vm.runInNewContext(fs.readFileSync('app/recorded/static/live-form.js','utf8'),context);
  return {ui:context.CourtVisionLiveForm,el:id=>elements['live-form-'+id]};
}
const row=i=>({event_id:i,eligible_reference:true,shooter:'Player',release_seconds:1,pose_reason:'Usable reference candidate.'});
const view=n=>({enabled:true,closed:true,min_references:10,max_references:20,usable_references:n,events:Array.from({length:n},(_,i)=>row(i))});
test('save requires ten reviewed shots, Stop, and no more than twenty',()=>{
  const {ui,el}=setup();ui.update(view(21));const rows=el('rows').children;
  function select(n){rows.forEach((r,i)=>r.children[4].children[0].checked=i<n);rows[0].children[4].children[0].onchange();}
  select(9);assert.equal(el('save').disabled,true);select(10);assert.equal(el('save').disabled,false);
  assert.match(el('count').textContent,/21 usable \/ 10 needed · 10 selected/);
  ui.busy(true);assert.equal(el('save').disabled,true);ui.busy(false);select(21);assert.equal(el('save').disabled,true);
});
test('score, phases and joint are separate and use text-safe rendering',()=>{
  const {ui,el}=setup();const v=view(0);v.events=[{...row(1),eligible_reference:false,card:{score:74.6,sentence:'<img src=x>',phases:{release:70.4},top:{name:'shooting elbow',phase:'release'}}}];
  ui.update(v);const cells=el('rows').children[0].children;
  assert.equal(cells[2].textContent,'75/100');assert.equal(cells[3].children.length,3);
  assert.equal(cells[3].children[0].textContent,'<img src=x>');assert.equal(cells[3].children[1].textContent,'release: 70/100');
  assert.match(cells[3].children[2].textContent,/shooting elbow/);assert.match(el('model').textContent,/Accurate, 1280 px/);
});
test('environment details are visible only for a warning and enrolment resets',()=>{
  const {ui,el}=setup();ui.update({...view(4),environment_warning:'Version differs'});
  assert.equal(el('environment-panel').hidden,false);assert.equal(el('environment').textContent,'Version differs');
  ui.reset({token:'new',feedback:{enabled:false,events:[]}});
  assert.equal(el('environment-panel').hidden,true);assert.equal(el('count').hidden,true);assert.equal(el('save').disabled,true);
});
test('a rejected shot shows its plain category and hint, then the original reason',()=>{
  const {ui,el}=setup();const v=view(0);
  v.events=[{event_id:7,eligible_reference:false,shooter:null,status:'unmatched',reason:'Tracked ball was not observed near the selected shooting hand.',
    reason_category:'not enough ball-to-hand evidence',hint:'Keep one ball and the shooting hand in view.'}];
  ui.update(v);const details=el('rows').children[0].children[3];
  assert.equal(details.children[0].textContent,'Not enough ball-to-hand evidence: Keep one ball and the shooting hand in view.');
  assert.match(details.children[1].textContent,/Tracked ball was not observed/);
});
test('the form scorer choice goes into the start options, is locked while active, and each card names its scorer',()=>{
  const {ui,el}=setup();el('enabled').checked=true;el('name').value='Ann';el('hand').value='right';el('scorer').value='deep';
  assert.equal(ui.options(false).scorer,'deep');
  ui.busy(true);assert.equal(el('scorer').disabled,true);ui.busy(false);assert.equal(el('scorer').disabled,false);
  el('scorer').value='';assert.equal(ui.options(false).scorer,'v1-upper');
  const v=view(0);v.scorer_label='A - classical upper body';
  v.events=[{...row(1),eligible_reference:false,scorer_label:'A - classical upper body',card:{score:61,sentence:'Release: elbow higher',phases:{release:60}}}];
  ui.update(v);const cells=el('rows').children[0].children;
  assert.equal(cells[3].children[1].textContent,'Scored by: A - classical upper body');
  assert.match(el('model').textContent,/Form scorer: A - classical upper body/);
});
test('the pose-only switch is sent only when ticked, and a pose-only row says so',()=>{
  const {ui,el}=setup();el('enabled').checked=true;el('name').value='Ann';el('hand').value='right';
  assert.equal('pose_only_fallback' in ui.options(false),false);
  el('pose-only').checked=true;assert.equal(ui.options(false).pose_only_fallback,true);
  ui.busy(true);assert.equal(el('pose-only').disabled,true);ui.busy(false);
  const v=view(0);v.events=[{...row(1),eligible_reference:false,pose_only:true,release_seconds:2.5,card:null,pose_reason:'Pose-only estimate: scored against a saved profile only; never used as a reference shot.'}];
  ui.update(v);assert.match(el('rows').children[0].children[1].textContent,/pose-only estimate 2\.50 s/);
});
