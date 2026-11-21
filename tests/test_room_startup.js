/* Exercise the actual capture controller plus transport, including stale settings. */
const test=require('node:test'),assert=require('node:assert/strict');
const fs=require('node:fs'),vm=require('node:vm');
const Session=require('../live-demo/session.js');

function page({room=true,missing=false,assembled=room,mutateBusy=false}={}){
  const elements=new Map(),calls=[];let opened=0;
  const element=id=>{
    if(missing&&id==='live-room-mode')return null;
    if(!elements.has(id))elements.set(id,{checked:id==='live-room-recovery'?room:false,value:'cnn',textContent:'',disabled:false,
      videoWidth:1280,videoHeight:720,ended:true,getContext:()=>({}),
      play:async()=>{opened++;},pause(){},load(){},removeAttribute(){},replaceChildren(){}});
    return elements.get(id);
  };
  const options={form:{regions_enabled:room,...(assembled===null?{}:{room_recovery:assembled})}};
  const context={window:{CourtVisionLiveConfig:{idPrefix:'live-',apiPrefix:'/api/live',
      startOptions:()=>options,onBusy:()=>{if(mutateBusy){element('live-room-recovery').checked=false;options.form.room_recovery=false;}}},
      addEventListener(){}},
    document:{getElementById:element,createElement:()=>element('canvas')},
    CourtVisionSession:Session,CourtVisionFrameBuffer:{createFrameReader:()=>Object.assign(async()=>0,{close(){}})},
    performance,setTimeout,clearTimeout,
    fetch:async(path,request)=>{
      calls.push([path,request]);
      const result=path.endsWith('/start')?{token:'abc',room_recovery:JSON.parse(request.body).room_recovery,device:'cpu',model_label:'CNN'}:
        {closed:true,model_label:'CNN',counts:{made:0,missed:0,unknown:0},events:[],pending:0};
      return {ok:true,json:async()=>result};
    }};
  vm.runInNewContext(fs.readFileSync(require.resolve('../live-demo/camera.js'),'utf8'),context);
  return {element,calls,opened:()=>opened,run:()=>element('live-sample').onclick()};
}

for(const room of [true,false])test(`checked intent ${room} reaches the real Start transport`,async()=>{
  const p=page({room});await p.run();
  assert.equal(p.opened(),2); // sample opening then replay
  assert.deepEqual(p.calls.map(c=>c[0]),['/api/live/start','/api/live/stop']);
  assert.equal(JSON.parse(p.calls[0][1].body).room_recovery,room);
  assert.equal(p.calls[0][1].headers['X-Room-Recovery'],room?'on':'off');
});

test('intent is copied before busy callbacks and asynchronous source opening',async()=>{
  const p=page({mutateBusy:true});await p.run();
  assert.equal(JSON.parse(p.calls[0][1].body).room_recovery,true);
  assert.equal(p.calls[0][1].headers['X-Room-Recovery'],'on');
});

for(const assembled of [null,false])test(`checked box with mixed settings ${assembled} cannot start OFF`,async()=>{
  const p=page({room:true,assembled});await p.run();
  assert.equal(p.opened(),0);assert.equal(p.calls.length,0);
  assert.match(p.element('live-status').textContent,/checked room setting/);
  assert.equal(p.element('live-start').disabled,false);
});

test('old HTML missing the mode banner stops before opening a feed',async()=>{
  const p=page({missing:true});await p.run();
  assert.equal(p.opened(),0);assert.equal(p.calls.length,0);
  assert.match(p.element('live-status').textContent,/controls are missing/);
});
