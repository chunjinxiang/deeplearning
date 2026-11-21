const test=require('node:test'),assert=require('node:assert/strict');
const {rectangle,imagePoint}=require('../app/recorded/static/live-regions.js');
const {createSessionTransport}=require('../live-demo/session.js');
test('two opposite corners work in either direction and scale with displayed canvas',()=>{
 assert.deepEqual(rectangle([50,70],[10,20]),[10,20,50,70]);
 assert.deepEqual(imagePoint(250,125,{left:10,top:5,width:480,height:270},1280,720),[640,320]);
 assert.deepEqual(imagePoint(-1,999,{left:0,top:0,width:480,height:270},1280,720),[0,720]);
});
test('region selection carries session token and is refused after Stop',async()=>{
 const calls=[];const t=createSessionTransport(async(p,o)=>{calls.push([p,o]);return p==='/start'?{token:'abc',room_recovery:false}:{closed:p==='/stop'};});
 await t.begin('cnn',{form:{regions_enabled:true,room_recovery:false}});await t.selectRegions({confirmed:true});
 assert.equal(calls[1][0],'/regions');assert.equal(calls[1][1].headers['X-Session'],'abc');
 await t.finish();await assert.rejects(t.selectRegions({}),/finishing/);
});

test('Stop waits for an outstanding region confirmation',async()=>{
 let complete,stopped=false;
 const t=createSessionTransport((p)=>p==='/start'?Promise.resolve({token:'abc'}):p==='/regions'?new Promise(resolve=>{complete=resolve;}):(stopped=true,Promise.resolve({closed:true})));
 await t.begin();const selection=t.selectRegions({});const ending=t.finish();
 assert.equal(stopped,false);complete({pending:false});await selection;assert.equal((await ending).closed,true);assert.equal(stopped,true);
});

test('room recovery enables regions and cannot silently reset when regions are clicked',()=>{
 const fs=require('node:fs'),vm=require('node:vm'),elements=new Map();
 const element=id=>{if(!elements.has(id))elements.set(id,{checked:false,disabled:false,getContext:()=>({})});return elements.get(id);};
 const scope={document:{getElementById:element,createElement:()=>({getContext:()=>({})})}};
 vm.runInNewContext(fs.readFileSync(require.resolve('../app/recorded/static/live-regions.js'),'utf8'),scope);
 const room=element('live-room-recovery'),regions=element('live-regions-enabled');
 room.checked=true;room.onchange();assert.equal(regions.checked,true);
 assert.equal(scope.CourtVisionLiveRegions.options().room_recovery,true);
 scope.CourtVisionLiveRegions.busy(true);assert.equal(room.disabled,true);assert.equal(regions.disabled,true);
 scope.CourtVisionLiveRegions.busy(false);assert.equal(room.disabled,false);
 regions.checked=false;regions.onchange();assert.equal(room.checked,true);assert.equal(regions.checked,true);
 assert.match(element('live-room-mode').textContent,/stays ON/);
 assert.equal(scope.CourtVisionLiveRegions.options().room_recovery,true);
 room.checked=false;room.onchange();regions.checked=false;regions.onchange();
 assert.equal(scope.CourtVisionLiveRegions.options().room_recovery,false);
 assert.equal(scope.CourtVisionLiveRegions.options().regions_enabled,false);
 // A restored browser checkbox state must also enforce required regions.
 room.checked=true;regions.checked=false;
 assert.equal(scope.CourtVisionLiveRegions.options().regions_enabled,true);
 scope.CourtVisionLiveRegions.busy(true);
 scope.CourtVisionLiveRegions.reset({room_recovery:true,regions:{enabled:true,pending:true,frame_id:0,status:'Select regions'}});
 assert.match(element('live-room-mode').textContent,/Active session: Room recovery ON/);
 scope.CourtVisionLiveRegions.update(null,true,{room_recovery:true});
 assert.match(element('live-room-mode').textContent,/Last session: Room recovery ON/);
});

test('requested room mode must be acknowledged before any frame can be sent',async()=>{
 for(const acknowledged of [false,undefined]){
  const calls=[];
  const transport=createSessionTransport(async(path,options)=>{
   calls.push([path,options]);return path==='/start'?{token:'abc',room_recovery:acknowledged}:{closed:true};
  });
  await assert.rejects(transport.begin('cnn',{form:{room_recovery:true,regions_enabled:true}}),/did not confirm/);
  assert.equal(JSON.parse(calls[0][1].body).room_recovery,true);
  assert.equal(calls[0][1].headers['X-Room-Recovery'],'on');
  assert.throws(()=>transport.frame(0,'jpeg'),/unconfirmed/);
  await transport.finish();assert.deepEqual(calls.map(c=>c[0]),['/start','/stop']);
 }
});

test('a mixed page that omits the room setting is rejected before Start is sent',()=>{
 const transport=createSessionTransport(()=>{throw Error('Must not contact server');});
 for(const form of [{regions_enabled:true},{room_recovery:'true'},{room_recovery:null}])
   assert.throws(()=>transport.begin('cnn',{form}),/not included/);
});

test('acknowledged room or court mode reaches frame processing',async()=>{
 for(const room of [true,false]){
  const calls=[];
  const transport=createSessionTransport(async(path,options)=>{
   calls.push([path,options]);return path==='/start'?{token:'ok',room_recovery:room}:{closed:path==='/stop'};
  });
  await transport.begin('cnn',{form:{room_recovery:room,regions_enabled:room}});
  await transport.frame(0,'jpeg');await transport.finish();
  assert.deepEqual(calls.map(c=>c[0]),['/start','/frame','/stop']);
 }
});
