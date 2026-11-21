const test=require('node:test'),assert=require('node:assert/strict');
const {liveStatistics}=require('../app/recorded/static/dashboard-live.js');
test('live percentage excludes unknowns and includes them in attempts',()=>{
  assert.deepEqual(liveStatistics({made:3,missed:1,unknown:2}),{attempts:6,made:3,missed:1,unknown:2,resolved:4,percentage:75});
  assert.equal(liveStatistics({made:0,missed:0,unknown:2}).percentage,null);
  assert.equal(liveStatistics({made:0,missed:0,unknown:0}).percentage,null);
});
test('authoritative replacement changes statistics instead of accumulating another shot',()=>{
  const recovered=liveStatistics({made:1,missed:1,unknown:0});
  const primary=liveStatistics({made:0,missed:2,unknown:0});
  assert.equal(recovered.attempts,primary.attempts);assert.equal(primary.percentage,0);
});
const fs=require('node:fs'),vm=require('node:vm');
for(const prefix of ['', 'live-'])test(`leaving during source startup cancels ${prefix?'dashboard':'standalone'} before model loading`,async()=>{
  let release,requests=0;
  const opening=new Promise(resolve=>{release=resolve;});
  const elements=new Map();
  function element(id){
    if(!elements.has(id))elements.set(id,{value:'gru',textContent:'',disabled:false,checked:false,
      getContext:()=>({}),play:()=>opening,pause(){},load(){},removeAttribute(){},replaceChildren(){}});
    return elements.get(id);
  }
  const context={window:{CourtVisionLiveConfig:{idPrefix:prefix,startOptions:()=>({form:{room_recovery:false}})},addEventListener(){}},
    document:{getElementById:element,createElement:()=>element('canvas')},
    CourtVisionSession:{createSessionTransport(){requests++;throw Error('Must not load models after leaving.');}},
    setTimeout,clearTimeout};
  vm.runInNewContext(fs.readFileSync(require.resolve('../live-demo/camera.js'),'utf8'),context);
  const running=element(prefix+'sample').onclick();
  assert.equal(context.window.CourtVisionLive.isActive(),true);
  await context.window.CourtVisionLive.stop('Leaving live mode.');
  release();await running;
  assert.equal(context.window.CourtVisionLive.isActive(),false);
  assert.equal(requests,0);
  assert.equal(element(prefix+'start').disabled,false);
});
